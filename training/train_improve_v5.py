"""RF-DETR-M v5 trainer (Wise-IoU v3 Matcher+Loss + Val-only EMA Greedy Soup)."""

from __future__ import annotations

import json
import os
import signal
import tempfile
from pathlib import Path
from typing import Any, Callable

import yaml

from training import rfdetr_v5_wiou_patch as v5_patch
from training.epoch_logger import EpochLogger
from training.train_improve_v1 import (
    _export_tensorboard_logs,
    _latest_full_checkpoint,
    _make_model,
    _model_class,
    _sync_checkpoint,
    _training_kwargs,
    _validate_coco_class_mapping,
    _validate_dataset,
)
from training.train_improve_v4 import (
    _build_val_greedy_soup,
    _evaluate_val_coco_map,
    _extract_state_dict_matching,
    _install_val_ema_snapshot_collector,
)

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "v5" / "wiou_matcher_soup.yaml"
)


def _load_and_validate_v5_config(
    config_path: str | Path | None,
) -> tuple[dict[str, Any], dict[str, bool], bool, dict[str, Any]]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"v5 config not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Config at {path} must be a YAML mapping.")

    improvements = config.get("improvements")
    if not isinstance(improvements, dict):
        raise ValueError("v5 config must define an 'improvements' mapping.")
    for key in ("wiou_loss", "wiou_matcher", "ema_soup"):
        if type(improvements.get(key)) is not bool:
            raise ValueError(f"improvements.{key} must be explicitly true or false.")

    features = {
        "wiou_loss": bool(improvements["wiou_loss"]),
        "wiou_matcher": bool(improvements["wiou_matcher"]),
    }
    ema_soup = bool(improvements["ema_soup"])
    if not any(features.values()):
        raise ValueError(
            "At least one Wise-IoU feature (wiou_loss or wiou_matcher) must be enabled in v5."
        )

    alpha = float(improvements.get("wiou_alpha", v5_patch.DEFAULT_ALPHA))
    delta = float(improvements.get("wiou_delta", v5_patch.DEFAULT_DELTA))
    momentum = float(improvements.get("wiou_momentum", v5_patch.DEFAULT_MOMENTUM))
    soup_top_k = int(improvements.get("soup_top_k", 5))
    if alpha <= 1.0 or delta <= 0.0 or not (0.0 < momentum <= 1.0) or soup_top_k < 1:
        raise ValueError("Invalid v5 Wise-IoU / soup hyperparameters.")

    rfo = config.get("rfo", {})
    if rfo.get("enabled", False):
        raise ValueError("rfo.enabled must be false in v5 runs.")

    training = config.get("training", {})
    if (
        int(training.get("imgsz", 640)) != 640
        or int(training.get("patience", 10)) != 10
        or int(training.get("epochs", 80)) != 80
        or int(training.get("batch_size", 16)) != 16
    ):
        raise ValueError(
            "The comparison protocol requires imgsz=640, patience=10, epochs=80, batch_size=16."
        )

    params = {
        "alpha": alpha,
        "delta": delta,
        "momentum": momentum,
        "soup_top_k": soup_top_k,
    }
    return config, features, ema_soup, params


def train_rfdetr(
    dataset_dir: str | None = None,
    config_path: str | Path | None = None,
    commit_fn: Callable[[], None] | None = None,
    seed: int | None = None,
    probe: bool = False,
) -> str:
    """Train RF-DETR-M with v5 Wise-IoU v3 + optional Val-only EMA Soup."""
    config, features, ema_soup, params = _load_and_validate_v5_config(config_path)
    model_cfg = config.get("model", {})
    training = dict(config.get("training", {}))
    outputs = config.get("outputs", {})

    base_seed = int(training.get("seed", 42))
    effective_seed = int(seed) if seed is not None else base_seed
    training["seed"] = effective_seed
    seed_suffix = (
        f"_s{effective_seed}" if seed is not None and effective_seed != base_seed else ""
    )
    probe_suffix = "_probe" if probe else ""

    checkpoint_dir = Path(
        f"{outputs.get('checkpoint_dir', '/vol/checkpoints/rfdetr_v5')}{seed_suffix}{probe_suffix}"
    )
    logs_dir = Path(
        f"{outputs.get('log_dir', '/vol/logs/rfdetr_v5')}{seed_suffix}{probe_suffix}"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    resolved_dataset = _validate_dataset(
        dataset_dir
        or config.get("data", {}).get("dataset_dir")
        or "/vol/datasets/completed-project-5/coco"
    )
    _validate_coco_class_mapping(resolved_dataset)

    variant = str(model_cfg.get("variant", "RFDETRMedium"))
    resolution = int(training.get("imgsz", 640))
    pretrained = bool(model_cfg.get("pretrained", True))
    epochs = 1 if probe else int(training.get("epochs", 80))
    num_queries = int(model_cfg.get("num_queries", 300))

    epoch_logger = EpochLogger(
        log_file_path=str(logs_dir / "rfdetr_v5_epoch_logs.csv"),
        model_name="RF-DETR-v5",
        commit_fn=commit_fn,
    )

    main_pid = os.getpid()

    def handle_sigterm(signum: int, _frame: Any) -> None:
        if os.getpid() != main_pid:
            return
        print(f"\n[!] Received signal {signum}. Syncing v5 checkpoints...")
        _sync_checkpoint(checkpoint_dir)
        _export_tensorboard_logs(checkpoint_dir, epoch_logger)
        if commit_fn is not None:
            commit_fn()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_sigterm)

    get_snapshots: Callable[[], list[tuple[float, int, Path]]] | None = None
    restore_collector: Callable[[], None] | None = None
    try:
        v5_patch.install(
            features=features,
            alpha=params["alpha"],
            delta=params["delta"],
            momentum=params["momentum"],
        )
        if ema_soup and not probe:
            get_snapshots, restore_collector = _install_val_ema_snapshot_collector(
                checkpoint_dir, top_k=params["soup_top_k"]
            )

        model_class = _model_class(variant)
        model = _make_model(model_class, resolution, num_queries, pretrained)

        resume_enabled = False if probe else bool(training.get("resume", False))
        resume_checkpoint = (
            _latest_full_checkpoint(checkpoint_dir) if resume_enabled else None
        )
        if resume_enabled and resume_checkpoint is None:
            raise FileNotFoundError(
                "resume=true but no full training checkpoint (last.ckpt or "
                f"checkpoint_<epoch>.ckpt) exists in {checkpoint_dir}."
            )

        candidate = {
            "lr": float(training.get("lr", 1e-4)),
            "weight_decay": float(training.get("weight_decay", 1e-4)),
            "num_queries": num_queries,
            "batch_size": int(training.get("batch_size", 16)),
        }
        print(
            f"[*] Starting RF-DETR v5 ({variant}): features={features}, "
            f"ema_soup={ema_soup}, seed={effective_seed}, epochs={epochs}, "
            f"checkpoint_dir={checkpoint_dir}, probe={probe}"
        )
        model.train(
            **_training_kwargs(
                resolved_dataset,
                training,
                checkpoint_dir,
                candidate,
                epochs=epochs,
                resume_checkpoint=resume_checkpoint,
            )
        )
    finally:
        if restore_collector is not None:
            restore_collector()
        _sync_checkpoint(checkpoint_dir)
        _export_tensorboard_logs(checkpoint_dir, epoch_logger)
        if commit_fn is not None:
            commit_fn()
        v5_patch.uninstall()

    best_checkpoint = checkpoint_dir / "best.pth"
    if not best_checkpoint.is_file():
        raise FileNotFoundError(
            f"v5 training finished without a best checkpoint at {best_checkpoint}."
        )

    final_checkpoint = best_checkpoint
    if not probe and ema_soup and get_snapshots is not None:
        val_dir = Path(resolved_dataset) / "valid"
        snapshots = get_snapshots()
        soup_path, soup_val = _build_val_greedy_soup(
            model_class,
            resolution,
            snapshots,
            val_dir,
            checkpoint_dir / "best_soup.pth",
            anchor_checkpoint=best_checkpoint,
        )
        if soup_path is not None:
            final_checkpoint = soup_path
            (checkpoint_dir / "v5_val_summary.json").write_text(
                json.dumps(
                    {
                        "best_checkpoint": str(best_checkpoint),
                        "best_soup_checkpoint": str(soup_path),
                        "soup_val_map": soup_val,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            if commit_fn is not None:
                commit_fn()

    print(f"[+] RF-DETR v5 completed. Selected checkpoint: {final_checkpoint}")
    return str(final_checkpoint)


def build_soup_only_v5(
    dataset_dir: str | None = None,
    config_path: str | Path | None = None,
    commit_fn: Callable[[], None] | None = None,
    seed: int | None = None,
) -> str:
    """Build Val-only Greedy EMA Soup from existing v5 checkpoints without retraining."""
    import torch

    config, _, _, params = _load_and_validate_v5_config(config_path)
    model_cfg = config.get("model", {})
    training = dict(config.get("training", {}))
    outputs = config.get("outputs", {})

    base_seed = int(training.get("seed", 42))
    effective_seed = int(seed) if seed is not None else base_seed
    seed_suffix = (
        f"_s{effective_seed}" if seed is not None and effective_seed != base_seed else ""
    )

    checkpoint_dir = Path(
        f"{outputs.get('checkpoint_dir', '/vol/checkpoints/rfdetr_v5')}{seed_suffix}"
    )
    best_checkpoint = checkpoint_dir / "best.pth"
    if not best_checkpoint.is_file():
        raise FileNotFoundError(
            f"soup-only requires an existing best.pth at {best_checkpoint}."
        )

    resolved_dataset = _validate_dataset(
        dataset_dir
        or config.get("data", {}).get("dataset_dir")
        or "/vol/datasets/completed-project-5/coco"
    )
    _validate_coco_class_mapping(resolved_dataset)
    val_dir = Path(resolved_dataset) / "valid"

    variant = str(model_cfg.get("variant", "RFDETRMedium"))
    resolution = int(training.get("imgsz", 640))
    model_class = _model_class(variant)

    base_ckpt = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
    base_state = base_ckpt["model"]

    anchor_wrapper = model_class.from_checkpoint(
        str(best_checkpoint), resolution=resolution
    )
    anchor_val = _evaluate_val_coco_map(anchor_wrapper, val_dir)
    print(
        f"[SOUP-ONLY-V5] Anchor {best_checkpoint.name}: val_mAP50-95={anchor_val:.4f}",
        flush=True,
    )

    candidate_files: list[Path] = []
    snap_dir = checkpoint_dir / "ema_snapshots"
    if snap_dir.is_dir():
        candidate_files.extend(sorted(snap_dir.glob("ema_ep*.pth")))
    for fname in ("last_ema.pth", "checkpoint_best_regular.pth", "last.ckpt"):
        fpath = checkpoint_dir / fname
        if fpath.is_file():
            candidate_files.append(fpath)
    candidate_files.extend(sorted(checkpoint_dir.glob("checkpoint_*.ckpt")))

    seen_paths: set[Path] = set()
    ranked_candidates: list[tuple[float, str, Path]] = []
    with tempfile.TemporaryDirectory(prefix="v5-soup-cand-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, cand_path in enumerate(candidate_files):
            resolved_cand = cand_path.resolve()
            if resolved_cand in seen_paths or resolved_cand == best_checkpoint.resolve():
                continue
            seen_paths.add(resolved_cand)

            raw = torch.load(cand_path, map_location="cpu", weights_only=False)
            extracted = _extract_state_dict_matching(raw, base_state)
            if extracted is None:
                continue
            cand_state, src_tag = extracted
            if all(
                torch.equal(base_state[k], cand_state[k])
                for k in base_state
                if base_state[k].is_floating_point()
            ):
                continue

            cand_ckpt = dict(base_ckpt)
            cand_ckpt["model"] = cand_state
            cand_pth = tmp_root / f"cand_{idx:03d}.pth"
            torch.save(cand_ckpt, cand_pth)
            cand_wrapper = model_class.from_checkpoint(
                str(cand_pth), resolution=resolution
            )
            cand_val = _evaluate_val_coco_map(cand_wrapper, val_dir)
            label = f"{cand_path.name}[{src_tag}]"
            print(
                f"[SOUP-ONLY-V5] Candidate {label}: val_mAP50-95={cand_val:.4f}",
                flush=True,
            )
            ranked_candidates.append((cand_val, label, cand_pth))

        ranked_candidates.sort(key=lambda item: item[0], reverse=True)
        top_candidates = ranked_candidates[: params["soup_top_k"]]

        soup_state = {k: v.detach().clone() for k, v in base_state.items()}
        best_val = anchor_val
        kept: list[str] = ["best.pth"]

        for _, label, cand_pth in top_candidates:
            cand_ckpt = torch.load(cand_pth, map_location="cpu", weights_only=False)
            cand_state = cand_ckpt["model"]
            n = len(kept)
            trial_state: dict[str, Any] = {}
            for k, base_t in soup_state.items():
                cand_t = cand_state[k]
                if base_t.is_floating_point():
                    trial_state[k] = (
                        (base_t.float() * n + cand_t.float()) / (n + 1)
                    ).to(dtype=base_t.dtype)
                else:
                    trial_state[k] = base_t
            trial_ckpt = dict(base_ckpt)
            trial_ckpt["model"] = trial_state
            trial_pth = tmp_root / "trial_soup.pth"
            torch.save(trial_ckpt, trial_pth)
            trial_wrapper = model_class.from_checkpoint(
                str(trial_pth), resolution=resolution
            )
            trial_val = _evaluate_val_coco_map(trial_wrapper, val_dir)
            if trial_val > best_val:
                best_val = trial_val
                soup_state = trial_state
                kept.append(label)
                print(
                    f"[SOUP-ONLY-V5] Accepted {label}: val_mAP50-95 -> {best_val:.4f}",
                    flush=True,
                )

    out_soup_path = checkpoint_dir / "best_soup.pth"
    final_ckpt = dict(base_ckpt)
    final_ckpt["model"] = soup_state
    final_ckpt["v5_soup_epochs"] = kept
    final_ckpt["v5_soup_val_map"] = best_val
    torch.save(final_ckpt, out_soup_path)
    (checkpoint_dir / "v5_val_summary.json").write_text(
        json.dumps(
            {
                "mode": "soup_only_v5",
                "best_checkpoint": str(best_checkpoint),
                "anchor_val_map": anchor_val,
                "best_soup_checkpoint": str(out_soup_path),
                "soup_val_map": best_val,
                "soup_sources": kept,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if commit_fn is not None:
        commit_fn()
    print(
        f"[SOUP-ONLY-V5] Anchor best.pth val_mAP={anchor_val:.4f} -> "
        f"best_soup.pth val_mAP={best_val:.4f} "
        f"(delta={best_val - anchor_val:+.4f}, sources={kept})",
        flush=True,
    )
    return str(out_soup_path)


def smoke_test_v5(config_path: str | Path | None = None) -> None:
    """Verify v5 Wise-IoU v3 real SetCriterion + HungarianMatcher backward and 0-overhead params."""
    import inspect
    import torch
    from rfdetr.models.criterion import SetCriterion
    from rfdetr.models.lwdetr import build_criterion_and_postprocessors
    from rfdetr.utilities.tensors import NestedTensor

    config, features, _, params = _load_and_validate_v5_config(config_path)
    model_cfg = config.get("model", {})
    variant = str(model_cfg.get("variant", "RFDETRMedium"))
    num_queries = int(model_cfg.get("num_queries", 300))
    pretrained = bool(model_cfg.get("pretrained", True))

    print(
        f"[SMOKE-V5] SetCriterion.loss_boxes signature (pre-install): "
        f"{inspect.signature(SetCriterion.loss_boxes)}"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v5_patch.uninstall()

    v5_patch.install(
        features=features,
        alpha=params["alpha"],
        delta=params["delta"],
        momentum=params["momentum"],
    )
    try:
        model_class = _model_class(variant)
        model = _make_model(model_class, 640, num_queries, pretrained)
        core = (
            model.model.model
            if hasattr(model, "model") and hasattr(model.model, "model")
            else model
        )
        core.to(device).train()
        args = model.model.args

        total_params = sum(p.numel() for p in core.parameters())
        print(f"[SMOKE-V5] total_params={total_params:,} (+0 inference overhead)")

        criterion, _ = build_criterion_and_postprocessors(args)
        criterion.to(device).train()

        x = torch.randn(2, 3, 640, 640, device=device)
        samples = NestedTensor(x, torch.zeros((2, 640, 640), dtype=torch.bool, device=device))
        outputs = core(samples)
        targets = [
            {
                "boxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]], device=device),
                "labels": torch.tensor([1], dtype=torch.long, device=device),
            },
            {
                "boxes": torch.tensor([[0.4, 0.4, 0.25, 0.25]], device=device),
                "labels": torch.tensor([2], dtype=torch.long, device=device),
            },
        ]
        v5_patch.reset_matcher_call_count()
        loss_dict = criterion(outputs, targets)
        matcher_calls = v5_patch.get_matcher_call_count()
        if features["wiou_matcher"]:
            assert matcher_calls > 0, "Patched HungarianMatcher WIoU was not invoked!"
        assert "loss_giou" in loss_dict and torch.isfinite(loss_dict["loss_giou"])
        if features["wiou_loss"]:
            assert getattr(criterion, "_v5_iou_mean", 1.0) != 1.0, (
                "Running EMA _v5_iou_mean did not update!"
            )
        total_loss = sum(
            loss_dict[k] * criterion.weight_dict[k]
            for k in loss_dict
            if k in criterion.weight_dict
        )
        total_loss.backward()
        print(
            f"[SMOKE-V5] Real SetCriterion+Matcher PASS: matcher_calls={matcher_calls}, "
            f"loss_giou={float(loss_dict['loss_giou']):.4f}, "
            f"ema_l_iou={getattr(criterion, '_v5_iou_mean', 1.0):.4f}, "
            f"total_loss={float(total_loss):.4f}"
        )
    finally:
        v5_patch.uninstall()


if __name__ == "__main__":
    train_rfdetr()
