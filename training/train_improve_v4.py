"""RF-DETR-M v4 trainer (D-FINE FDR/FGL + GFLv2 DGQP/QAR + Val EMA Soup)."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import tempfile
from pathlib import Path
from typing import Any, Callable

import yaml

from training import rfdetr_v4_patch as v4_patch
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

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "v4" / "full.yaml"
)
DEFAULT_QAR_BETA_GRID = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)


def _load_and_validate_v4_config(
    config_path: str | Path | None,
) -> tuple[dict[str, Any], dict[str, bool], bool, dict[str, Any]]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"v4 config not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Config at {path} must be a YAML mapping.")

    improvements = config.get("improvements")
    if not isinstance(improvements, dict):
        raise ValueError("v4 config must define an 'improvements' mapping.")
    for key in ("fdr", "dgqp_qar", "ema_soup"):
        if type(improvements.get(key)) is not bool:
            raise ValueError(f"improvements.{key} must be explicitly true or false.")

    features = {
        "fdr": bool(improvements["fdr"]),
        "dgqp_qar": bool(improvements["dgqp_qar"]),
    }
    ema_soup = bool(improvements["ema_soup"])
    if not any(features.values()) and not ema_soup:
        raise ValueError(
            "At least one v4 improvement (fdr, dgqp_qar, or ema_soup) must be enabled."
        )

    fdr_bins = int(improvements.get("fdr_bins", v4_patch.DEFAULT_FDR_BINS))
    fdr_max_delta = float(
        improvements.get("fdr_max_delta", v4_patch.DEFAULT_FDR_MAX_DELTA)
    )
    fgl_weight = float(improvements.get("fgl_weight", v4_patch.DEFAULT_FGL_WEIGHT))
    quality_weight = float(
        improvements.get("quality_weight", v4_patch.DEFAULT_QUALITY_WEIGHT)
    )
    soup_top_k = int(improvements.get("soup_top_k", 5))
    if fdr_bins < 2 or fdr_max_delta <= 0.0 or soup_top_k < 1:
        raise ValueError("Invalid v4 numeric hyperparameters in improvements.")

    rfo = config.get("rfo", {})
    if rfo.get("enabled", False):
        raise ValueError("rfo.enabled must be false in v4 runs.")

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
        "fdr_bins": fdr_bins,
        "fdr_max_delta": fdr_max_delta,
        "fgl_weight": fgl_weight,
        "quality_weight": quality_weight,
        "soup_top_k": soup_top_k,
    }
    return config, features, ema_soup, params


def _resolve_v4_eval_config(
    config_path: str,
    best_checkpoint: str,
    dataset_dir: str,
    eval_profile: str | None = None,
    seed: int | None = None,
    remote_root: str = "/workspace",
) -> dict[str, Any]:
    """Resolve and patch the matching v4 common_evaluate JSON profile."""
    repo_root = Path(__file__).resolve().parents[1]
    stem = Path(config_path).stem
    profile_stem = "full_soup" if stem == "full" else stem

    candidates: list[Path] = []
    if eval_profile:
        raw = Path(eval_profile)
        candidates.append(raw)
        if eval_profile.startswith(f"{remote_root}/"):
            candidates.append(repo_root / eval_profile[len(remote_root) + 1 :])
    else:
        rel = Path("evaluation") / "profiles" / "v4" / f"{profile_stem}.json"
        candidates.append(Path(remote_root) / rel)
        candidates.append(repo_root / rel)

    profile_path = next((p for p in candidates if p.is_file()), None)
    if profile_path is None:
        searched = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            f"Could not find v4 evaluation profile for '{config_path}' (checked: {searched})."
        )

    with open(profile_path, "r", encoding="utf-8") as handle:
        eval_cfg = json.load(handle)

    models = eval_cfg.get("models", {})
    if "RFDETR_Medium" not in models:
        raise ValueError(f"Profile {profile_path} is missing models.RFDETR_Medium.")

    models["RFDETR_Medium"]["weights"] = best_checkpoint
    modal_settings = eval_cfg.setdefault("modal_settings", {})
    modal_settings["cloud_dataset_dir"] = dataset_dir
    seed_tag = f"_s{seed}" if seed is not None else ""
    modal_settings["cloud_output_dir"] = (
        f"/vol/runs/Common_COCO_Evaluation_Results/v4_{profile_stem}{seed_tag}"
    )
    return eval_cfg


def _evaluate_val_coco_map(
    model_wrapper: Any, val_dir: Path
) -> float:
    """Evaluate mAP@50-95 strictly on the validation split via pycocotools."""
    import contextlib
    import io
    import numpy as np
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ann_path = val_dir / "_annotations.coco.json"
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(ann_path))

    valid_cats = [
        c
        for c in coco_gt.dataset.get("categories", [])
        if c.get("name") != "19-8-BoSungAnhChoCacLopBiTh-v3zo"
    ]
    valid_cats.sort(key=lambda c: c["name"])
    idx_to_cat_id = {idx: int(cat["id"]) for idx, cat in enumerate(valid_cats)}
    valid_cat_ids = [int(cat["id"]) for cat in valid_cats]

    predictions: list[dict[str, Any]] = []
    img_ids = sorted(coco_gt.getImgIds())
    for img_id in img_ids:
        info = coco_gt.loadImgs([img_id])[0]
        img_path = val_dir / info["file_name"]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            out = model_wrapper.predict(rgb, threshold=0.0)
        boxes = np.asarray(out.xyxy)
        scores = np.asarray(out.confidence)
        labels = np.asarray(out.class_id).astype(int)
        order = np.argsort(-scores, kind="stable")[:100]
        for box, score, raw_label in zip(boxes[order], scores[order], labels[order]):
            cat_id = idx_to_cat_id.get(int(raw_label))
            if cat_id is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            predictions.append(
                {
                    "image_id": int(img_id),
                    "category_id": cat_id,
                    "bbox": [x1, y1, w, h],
                    "score": float(score),
                }
            )

    if not predictions:
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(predictions)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.catIds = valid_cat_ids
        coco_eval.params.imgIds = img_ids
        coco_eval.params.maxDets = [1, 10, 100]
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    return float(coco_eval.stats[0])


_EMA_SNAPSHOT_RE = re.compile(
    r"^ema_ep(\d+)_val([0-9]+(?:\.[0-9]+)?)\.pth$"
)


def _load_existing_ema_snapshots(
    snap_dir: Path,
) -> list[tuple[float, int, Path]]:
    """Reload existing Val EMA snapshots from disk (resume-safe)."""
    records: list[tuple[float, int, Path]] = []
    if not snap_dir.is_dir():
        return records
    for path in snap_dir.iterdir():
        if not path.is_file():
            continue
        match = _EMA_SNAPSHOT_RE.match(path.name)
        if match:
            epoch = int(match.group(1))
            val_score = float(match.group(2))
            records.append((val_score, epoch, path))
    records.sort(key=lambda item: item[0], reverse=True)
    return records


def _install_val_ema_snapshot_collector(
    checkpoint_dir: Path, top_k: int
) -> tuple[Callable[[], list[tuple[float, int, Path]]], Callable[[], None]]:
    """Capture top-k validation EMA snapshots at train_epoch_end (after callbacks)."""
    from rfdetr.training.module_model import RFDETRModelModule

    snap_dir = checkpoint_dir / "ema_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    orig_on_train_end = RFDETRModelModule.on_train_epoch_end
    records: list[tuple[float, int, Path]] = _load_existing_ema_snapshots(snap_dir)
    last_ema = checkpoint_dir / "last_ema.pth"
    last_seen_mtime: float | None = (
        last_ema.stat().st_mtime if last_ema.is_file() else None
    )

    def wrapped_on_train_end(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal last_seen_mtime
        result = orig_on_train_end(self, *args, **kwargs)
        if not last_ema.is_file():
            return result
        mtime = last_ema.stat().st_mtime
        if last_seen_mtime is not None and mtime == last_seen_mtime:
            return result

        metrics = getattr(getattr(self, "trainer", None), "callback_metrics", {}) or {}
        raw_score = metrics.get("val/mAP_50_95")
        if raw_score is None:
            raw_score = metrics.get("__rfdetr_effective_map__")
        epoch = int(getattr(self, "current_epoch", len(records)))
        if raw_score is None or float(raw_score) <= 0.0:
            print(
                f"[SOUP-SNAP] Skipping epoch {epoch}: no valid Val mAP50-95 metric found.",
                flush=True,
            )
            return result

        last_seen_mtime = mtime
        val_score = float(raw_score)
        dst = snap_dir / f"ema_ep{epoch:03d}_val{val_score:.6f}.pth"
        shutil.copy2(last_ema, dst)

        for idx in range(len(records) - 1, -1, -1):
            if records[idx][1] == epoch:
                _, _, old_path = records.pop(idx)
                if old_path != dst and old_path.is_file():
                    old_path.unlink()

        records.append((val_score, epoch, dst))
        records.sort(key=lambda item: item[0], reverse=True)
        while len(records) > top_k:
            _, _, dropped = records.pop()
            if dropped.is_file():
                dropped.unlink()
        print(
            f"[SOUP-SNAP] Saved {dst.name} (val_mAP={val_score:.4f}, kept={len(records)}).",
            flush=True,
        )
        return result

    RFDETRModelModule.on_train_epoch_end = wrapped_on_train_end

    def get_snapshots() -> list[tuple[float, int, Path]]:
        return list(records)

    def restore() -> None:
        RFDETRModelModule.on_train_epoch_end = orig_on_train_end

    return get_snapshots, restore


def _build_val_greedy_soup(
    model_class: Any,
    resolution: int,
    snapshots: list[tuple[float, int, Path]],
    val_dir: Path,
    out_soup_path: Path,
    anchor_checkpoint: Path | None = None,
) -> tuple[Path | None, float]:
    """Build greedy EMA weight soup (Wortsman et al., ICML 2022) strictly on Val."""
    import torch

    ordered = sorted(snapshots, key=lambda item: item[0], reverse=True)
    use_anchor = anchor_checkpoint is not None and anchor_checkpoint.is_file()
    if not ordered or (not use_anchor and len(ordered) < 2):
        return None, 0.0

    anchor_path = anchor_checkpoint if use_anchor else ordered[0][2]
    assert anchor_path is not None
    base_ckpt = torch.load(anchor_path, map_location="cpu", weights_only=False)
    soup_state = {k: v.detach().clone() for k, v in base_ckpt["model"].items()}
    wrapper = model_class.from_checkpoint(str(anchor_path), resolution=resolution)
    best_val = _evaluate_val_coco_map(wrapper, val_dir)
    kept: list[Any] = ["best" if use_anchor else ordered[0][1]]

    candidates = ordered if use_anchor else ordered[1:]
    for _, ep, snap_path in candidates:
        cand_ckpt = torch.load(snap_path, map_location="cpu", weights_only=False)
        if all(
            torch.equal(base_ckpt["model"][k], cand_ckpt["model"][k])
            for k in soup_state
            if soup_state[k].is_floating_point()
        ):
            continue
        n = len(kept)
        trial_state: dict[str, Any] = {}
        for k, base_t in soup_state.items():
            cand_t = cand_ckpt["model"][k]
            if base_t.is_floating_point():
                trial_state[k] = (base_t.float() * n + cand_t.float()) / (n + 1)
                trial_state[k] = trial_state[k].to(dtype=base_t.dtype)
            else:
                trial_state[k] = base_t
        tmp_ckpt = dict(base_ckpt)
        tmp_ckpt["model"] = trial_state
        tmp_path = out_soup_path.with_suffix(".tmp.pth")
        torch.save(tmp_ckpt, tmp_path)
        trial_wrapper = model_class.from_checkpoint(str(tmp_path), resolution=resolution)
        trial_val = _evaluate_val_coco_map(trial_wrapper, val_dir)
        if trial_val > best_val:
            best_val = trial_val
            soup_state = trial_state
            kept.append(ep)
            print(f"[SOUP] Accepted epoch {ep}: val mAP50-95 -> {best_val:.4f}", flush=True)
        if tmp_path.is_file():
            tmp_path.unlink()

    final_ckpt = dict(base_ckpt)
    final_ckpt["model"] = soup_state
    final_ckpt["v4_soup_epochs"] = kept
    torch.save(final_ckpt, out_soup_path)
    print(f"[SOUP] Saved {out_soup_path} (epochs={kept}, val_mAP={best_val:.4f})", flush=True)
    return out_soup_path, best_val


def _tune_qar_beta_on_val(
    model_class: Any,
    checkpoint_path: Path,
    resolution: int,
    val_dir: Path,
) -> float:
    """Sweep QAR exponent beta strictly on validation and record into checkpoint."""
    import torch

    v4_patch.set_qar_beta(0.0)
    wrapper = model_class.from_checkpoint(str(checkpoint_path), resolution=resolution)
    best_beta = 0.0
    best_val = _evaluate_val_coco_map(wrapper, val_dir)
    for beta in DEFAULT_QAR_BETA_GRID[1:]:
        v4_patch.set_qar_beta(beta)
        score = _evaluate_val_coco_map(wrapper, val_dir)
        if score > best_val:
            best_val = score
            best_beta = float(beta)
    v4_patch.set_qar_beta(best_beta)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt["v4_qar_beta"] = best_beta
    torch.save(ckpt, checkpoint_path)
    print(
        f"[QAR] Selected beta={best_beta:.2f} on val for {checkpoint_path.name} "
        f"(val_mAP={best_val:.4f})",
        flush=True,
    )
    return best_beta


def train_rfdetr(
    dataset_dir: str | None = None,
    config_path: str | Path | None = None,
    commit_fn: Callable[[], None] | None = None,
    seed: int | None = None,
    probe: bool = False,
) -> str:
    """Train RF-DETR-M with v4 modular patch under the locked repo protocol."""
    config, features, ema_soup, params = _load_and_validate_v4_config(config_path)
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
        f"{outputs.get('checkpoint_dir', '/vol/checkpoints/rfdetr_v4')}{seed_suffix}{probe_suffix}"
    )
    logs_dir = Path(
        f"{outputs.get('log_dir', '/vol/logs/rfdetr_v4')}{seed_suffix}{probe_suffix}"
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
        log_file_path=str(logs_dir / "rfdetr_v4_epoch_logs.csv"),
        model_name="RF-DETR-v4",
        commit_fn=commit_fn,
    )

    main_pid = os.getpid()

    def handle_sigterm(signum: int, _frame: Any) -> None:
        if os.getpid() != main_pid:
            return
        print(f"\n[!] Received signal {signum}. Syncing v4 checkpoints...")
        _sync_checkpoint(checkpoint_dir)
        _export_tensorboard_logs(checkpoint_dir, epoch_logger)
        if commit_fn is not None:
            commit_fn()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_sigterm)

    get_snapshots: Callable[[], list[tuple[float, int, Path]]] | None = None
    restore_collector: Callable[[], None] | None = None
    try:
        v4_patch.install(
            features=features,
            fdr_bins=params["fdr_bins"],
            fdr_max_delta=params["fdr_max_delta"],
            fgl_weight=params["fgl_weight"],
            quality_weight=params["quality_weight"],
            qar_beta=0.0,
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
            f"[*] Starting RF-DETR v4 ({variant}): features={features}, "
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
        v4_patch.uninstall()

    best_checkpoint = checkpoint_dir / "best.pth"
    if not best_checkpoint.is_file():
        raise FileNotFoundError(
            f"v4 training finished without a best checkpoint at {best_checkpoint}."
        )

    final_checkpoint = best_checkpoint
    if probe:
        v4_patch.install(
            features=features,
            fdr_bins=params["fdr_bins"],
            fdr_max_delta=params["fdr_max_delta"],
            fgl_weight=params["fgl_weight"],
            quality_weight=params["quality_weight"],
            qar_beta=0.0,
        )
        try:
            reloaded = model_class.from_checkpoint(
                str(best_checkpoint), resolution=resolution
            )
            reloaded_core = (
                reloaded.model.model
                if hasattr(reloaded, "model") and hasattr(reloaded.model, "model")
                else reloaded
            )
            v4_patch.verify_checkpoint_loaded(reloaded_core, str(best_checkpoint))
            print("[PROBE] Reloaded real best.pth and verified v4 weights: PASS")
        finally:
            v4_patch.uninstall()
    else:
        val_dir = Path(resolved_dataset) / "valid"
        v4_patch.install(
            features=features,
            fdr_bins=params["fdr_bins"],
            fdr_max_delta=params["fdr_max_delta"],
            fgl_weight=params["fgl_weight"],
            quality_weight=params["quality_weight"],
            qar_beta=0.0,
        )
        try:
            summary: dict[str, Any] = {"best_checkpoint": str(best_checkpoint)}
            if ema_soup and get_snapshots is not None:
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
                    summary["best_soup_checkpoint"] = str(soup_path)
                    summary["soup_val_map"] = soup_val
            if features["dgqp_qar"]:
                summary["best_single_qar_beta"] = _tune_qar_beta_on_val(
                    model_class, best_checkpoint, resolution, val_dir
                )
                if final_checkpoint != best_checkpoint:
                    summary["best_soup_qar_beta"] = _tune_qar_beta_on_val(
                        model_class, final_checkpoint, resolution, val_dir
                    )
            (checkpoint_dir / "v4_val_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            if commit_fn is not None:
                commit_fn()
        finally:
            v4_patch.uninstall()

    print(f"[+] RF-DETR v4 completed. Selected checkpoint: {final_checkpoint}")
    return str(final_checkpoint)


def _match_state_dict_to_base(
    candidate: Any, base_state: dict[str, Any]
) -> dict[str, Any] | None:
    if not isinstance(candidate, dict) or not candidate:
        return None
    base_keys = set(base_state.keys())
    for prefix in ("", "model.", "module.", "ema_model.", "model_ema."):
        remapped = {
            (k[len(prefix) :] if prefix and k.startswith(prefix) else k): v
            for k, v in candidate.items()
        }
        if set(remapped.keys()) == base_keys and all(
            hasattr(remapped[k], "shape")
            and hasattr(base_state[k], "shape")
            and tuple(remapped[k].shape) == tuple(base_state[k].shape)
            for k in base_keys
        ):
            return remapped
    return None


def _extract_state_dict_matching(
    raw_ckpt: Any, base_state: dict[str, Any]
) -> tuple[dict[str, Any], str] | None:
    """Extract a state_dict matching base_state (preferring EMA weights) from .pth/.ckpt."""
    if not isinstance(raw_ckpt, dict):
        return None

    matched = _match_state_dict_to_base(raw_ckpt.get("model"), base_state)
    if matched is not None:
        return matched, "model"

    callbacks = raw_ckpt.get("callbacks")
    if isinstance(callbacks, dict):
        for cb_name, cb_val in callbacks.items():
            if not isinstance(cb_val, dict):
                continue
            for sub_key in ("ema_state_dict", "model_ema", "state_dict"):
                matched = _match_state_dict_to_base(cb_val.get(sub_key), base_state)
                if matched is not None:
                    return matched, f"callback:{cb_name}:{sub_key}"
            matched = _match_state_dict_to_base(cb_val, base_state)
            if matched is not None:
                return matched, f"callback:{cb_name}"

    state_dict = raw_ckpt.get("state_dict")
    if isinstance(state_dict, dict):
        for tag, prefix in (
            ("state_dict:ema_model", "ema_model."),
            ("state_dict:model_ema", "model_ema."),
            ("state_dict:model", "model."),
        ):
            sub = {
                k[len(prefix) :]: v
                for k, v in state_dict.items()
                if k.startswith(prefix)
            }
            matched = _match_state_dict_to_base(sub, base_state)
            if matched is not None:
                return matched, tag
        matched = _match_state_dict_to_base(state_dict, base_state)
        if matched is not None:
            return matched, "state_dict"

    return None


def build_soup_only_v4(
    dataset_dir: str | None = None,
    config_path: str | Path | None = None,
    commit_fn: Callable[[], None] | None = None,
    seed: int | None = None,
) -> str:
    """Build Val-only Greedy EMA Soup from existing checkpoints without retraining."""
    import torch

    config, features, _, params = _load_and_validate_v4_config(config_path)
    model_cfg = config.get("model", {})
    training = dict(config.get("training", {}))
    outputs = config.get("outputs", {})

    base_seed = int(training.get("seed", 42))
    effective_seed = int(seed) if seed is not None else base_seed
    seed_suffix = (
        f"_s{effective_seed}" if seed is not None and effective_seed != base_seed else ""
    )

    checkpoint_dir = Path(
        f"{outputs.get('checkpoint_dir', '/vol/checkpoints/rfdetr_v4')}{seed_suffix}"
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

    v4_patch.install(
        features=features,
        fdr_bins=params["fdr_bins"],
        fdr_max_delta=params["fdr_max_delta"],
        fgl_weight=params["fgl_weight"],
        quality_weight=params["quality_weight"],
        qar_beta=0.0,
    )
    try:
        anchor_wrapper = model_class.from_checkpoint(
            str(best_checkpoint), resolution=resolution
        )
        anchor_val = _evaluate_val_coco_map(anchor_wrapper, val_dir)
        print(
            f"[SOUP-ONLY] Anchor {best_checkpoint.name}: val_mAP50-95={anchor_val:.4f}",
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
        with tempfile.TemporaryDirectory(prefix="v4-soup-cand-") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for idx, cand_path in enumerate(candidate_files):
                resolved_cand = cand_path.resolve()
                if resolved_cand in seen_paths or resolved_cand == best_checkpoint.resolve():
                    continue
                seen_paths.add(resolved_cand)

                raw = torch.load(cand_path, map_location="cpu", weights_only=False)
                extracted = _extract_state_dict_matching(raw, base_state)
                if extracted is None:
                    print(
                        f"[SOUP-ONLY] Skipping {cand_path.name}: no compatible state_dict.",
                        flush=True,
                    )
                    continue
                cand_state, src_tag = extracted
                if all(
                    torch.equal(base_state[k], cand_state[k])
                    for k in base_state
                    if base_state[k].is_floating_point()
                ):
                    print(
                        f"[SOUP-ONLY] Skipping {cand_path.name} ({src_tag}): identical to best.pth.",
                        flush=True,
                    )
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
                    f"[SOUP-ONLY] Candidate {label}: val_mAP50-95={cand_val:.4f}",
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
                        f"[SOUP-ONLY] Accepted {label}: val_mAP50-95 -> {best_val:.4f}",
                        flush=True,
                    )
                else:
                    print(
                        f"[SOUP-ONLY] Rejected {label}: val_mAP50-95={trial_val:.4f} <= {best_val:.4f}",
                        flush=True,
                    )

        out_soup_path = checkpoint_dir / "best_soup.pth"
        final_ckpt = dict(base_ckpt)
        final_ckpt["model"] = soup_state
        final_ckpt["v4_soup_epochs"] = kept
        final_ckpt["v4_soup_val_map"] = best_val
        torch.save(final_ckpt, out_soup_path)

        summary: dict[str, Any] = {
            "mode": "soup_only",
            "best_checkpoint": str(best_checkpoint),
            "anchor_val_map": anchor_val,
            "best_soup_checkpoint": str(out_soup_path),
            "soup_val_map": best_val,
            "soup_sources": kept,
        }
        if features["dgqp_qar"]:
            summary["best_soup_qar_beta"] = _tune_qar_beta_on_val(
                model_class, out_soup_path, resolution, val_dir
            )
        (checkpoint_dir / "v4_val_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        if commit_fn is not None:
            commit_fn()
        print(
            f"[SOUP-ONLY] Anchor best.pth val_mAP={anchor_val:.4f} -> "
            f"best_soup.pth val_mAP={best_val:.4f} "
            f"(delta={best_val - anchor_val:+.4f}, sources={kept})",
            flush=True,
        )
        return str(out_soup_path)
    finally:
        v4_patch.uninstall()


def smoke_test_v4(config_path: str | Path | None = None) -> None:
    """Verify v4 step-0 identity, optimizer LRs, real SetCriterion backward, QAR fusion, and checkpoint round-trip."""
    import importlib
    import inspect
    import torch
    from rfdetr.models.criterion import SetCriterion
    from rfdetr.models.lwdetr import build_criterion_and_postprocessors
    from rfdetr.utilities.tensors import NestedTensor

    config, features, _, params = _load_and_validate_v4_config(config_path)
    model_cfg = config.get("model", {})
    variant = str(model_cfg.get("variant", "RFDETRMedium"))
    num_queries = int(model_cfg.get("num_queries", 300))
    pretrained = bool(model_cfg.get("pretrained", True))

    print(
        f"[SMOKE] SetCriterion.loss_boxes signature (pre-install): "
        f"{inspect.signature(SetCriterion.loss_boxes)}"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(2, 3, 640, 640, device=device)

    v4_patch.uninstall()
    stock_cls = _model_class(variant)
    stock = _make_model(stock_cls, 640, num_queries, pretrained)
    stock_core = (
        stock.model.model
        if hasattr(stock, "model") and hasattr(stock.model, "model")
        else stock
    )
    stock_core.to(device).eval()
    with torch.no_grad():
        stock_out = stock_core(x)

    v4_patch.install(
        features=features,
        fdr_bins=params["fdr_bins"],
        fdr_max_delta=params["fdr_max_delta"],
        fgl_weight=params["fgl_weight"],
        quality_weight=params["quality_weight"],
        qar_beta=0.0,
    )
    try:
        model_class = _model_class(variant)
        model = _make_model(model_class, 640, num_queries, pretrained)
        core = (
            model.model.model
            if hasattr(model, "model") and hasattr(model.model, "model")
            else model
        )
        core.to(device)
        args = model.model.args

        base_params = sum(p.numel() for p in stock_core.parameters())
        v4_params = sum(p.numel() for p in core.parameters())
        print(f"[SMOKE] total_params={v4_params:,} (+{v4_params - base_params:,} v4 params)")

        core.eval()
        with torch.no_grad():
            patched_out = core(x)
        max_box_diff = float(
            (patched_out["pred_boxes"] - stock_out["pred_boxes"]).abs().max().item()
        )
        print(f"[SMOKE] Step-0 pred_boxes max_abs_diff={max_box_diff:.2e}")
        assert max_box_diff < 1e-5, f"Step-0 box equivalence failed: {max_box_diff}"

        lwdetr_mod = importlib.import_module("rfdetr.models.lwdetr")
        get_param_dict = getattr(lwdetr_mod, "get_param_dict", None)
        if get_param_dict is not None:
            param_groups = get_param_dict(args, core)
            head_lrs = {
                str(g.get("lr"))
                for g in param_groups
                for p in g.get("params", [])
                if any(
                    p is hp
                    for attr in ("v4_fdr_head", "v4_quality_head")
                    if hasattr(core, attr)
                    for hp in getattr(core, attr).parameters()
                )
            }
            print(f"[SMOKE] v4 head optimizer lr groups: {sorted(head_lrs)}")

        core.train()
        criterion, postprocess = build_criterion_and_postprocessors(args)
        criterion.to(device).train()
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
        loss_dict = criterion(outputs, targets)
        if features["fdr"]:
            assert "loss_v4_fgl" in loss_dict and torch.isfinite(loss_dict["loss_v4_fgl"])
        if features["dgqp_qar"]:
            assert "loss_v4_quality" in loss_dict and torch.isfinite(
                loss_dict["loss_v4_quality"]
            )
        total_loss = sum(
            loss_dict[k] * criterion.weight_dict[k]
            for k in loss_dict
            if k in criterion.weight_dict
        )
        total_loss.backward()

        for attr in ("v4_fdr_head", "v4_quality_head"):
            if hasattr(core, attr):
                for pname, param in getattr(core, attr).named_parameters():
                    assert param.grad is not None, f"Missing grad on {attr}.{pname}"
                    assert torch.isfinite(param.grad).all(), f"Non-finite grad on {attr}.{pname}"
        print(
            f"[SMOKE] Real SetCriterion forward/backward PASS: "
            f"total_loss={float(total_loss):.4f}"
        )

        if features["dgqp_qar"]:
            target_sizes = torch.tensor([[640, 640], [640, 640]], device=device)
            v4_patch.set_qar_beta(0.0)
            res0 = postprocess({k: v.detach() for k, v in outputs.items() if torch.is_tensor(v)}, target_sizes)
            v4_patch.set_qar_beta(0.30)
            res1 = postprocess({k: v.detach() for k, v in outputs.items() if torch.is_tensor(v)}, target_sizes)
            diff_scores = float((res0[0]["scores"] - res1[0]["scores"]).abs().max().item())
            assert diff_scores > 0.0, "QAR beta=0.30 did not affect PostProcess scores"
            v4_patch.set_qar_beta(0.0)
            print(f"[SMOKE] PostProcess QAR fusion PASS (max score delta={diff_scores:.4e})")

        if any(features.values()):
            with torch.no_grad():
                for attr in ("v4_fdr_head", "v4_quality_head"):
                    if hasattr(core, attr):
                        for p in getattr(core, attr).parameters():
                            p.add_(0.02)
            with tempfile.TemporaryDirectory(prefix="v4-smoke-") as tmp_dir:
                ckpt_path = Path(tmp_dir) / "smoke_best.pth"
                torch.save({"model": core.state_dict(), "args": args}, ckpt_path)
                reloaded = model_class.from_checkpoint(
                    str(ckpt_path), device=str(device), resolution=640
                )
                reloaded_core = (
                    reloaded.model.model
                    if hasattr(reloaded, "model") and hasattr(reloaded.model, "model")
                    else reloaded
                )
                v4_patch.verify_checkpoint_loaded(reloaded_core, str(ckpt_path))
                if features["fdr"]:
                    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    ckpt["model"]["v4_fdr_head.out_proj.weight"].zero_()
                    tampered_path = Path(tmp_dir) / "tampered.pth"
                    torch.save(ckpt, tampered_path)
                    tampered = model_class.from_checkpoint(
                        str(tampered_path), device=str(device), resolution=640
                    )
                    tampered_core = (
                        tampered.model.model
                        if hasattr(tampered, "model") and hasattr(tampered.model, "model")
                        else tampered
                    )
                    try:
                        v4_patch.verify_checkpoint_loaded(tampered_core, str(tampered_path))
                    except RuntimeError:
                        print("[SMOKE] Checkpoint round-trip + tamper detection: PASS")
                    else:
                        raise RuntimeError("verify_checkpoint_loaded did not reject zeroed out_proj!")
    finally:
        v4_patch.uninstall()


if __name__ == "__main__":
    train_rfdetr()
