"""RF-DETR-M v3 trainer (Post-Projector Lightweight ASPP + EIoU Loss)."""

from __future__ import annotations

import json
import os
import signal
import tempfile
from pathlib import Path
from typing import Any, Callable

import yaml

from training import rfdetr_v3_patch as v3_patch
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
    Path(__file__).resolve().parents[1] / "configs" / "v3" / "aspp_d3_6_12_eiou.yaml"
)


def _resolve_v3_eval_config(
    config_path: str,
    best_checkpoint: str,
    dataset_dir: str,
    eval_profile: str | None = None,
    seed: int | None = None,
    remote_root: str = "/workspace",
) -> dict[str, Any]:
    """Resolve and patch the matching v3 common_evaluate JSON profile."""
    repo_root = Path(__file__).resolve().parents[1]
    stem = Path(config_path).stem

    candidates: list[Path] = []
    if eval_profile:
        raw = Path(eval_profile)
        candidates.append(raw)
        if eval_profile.startswith(f"{remote_root}/"):
            candidates.append(repo_root / eval_profile[len(remote_root) + 1 :])
    else:
        rel = Path("evaluation") / "profiles" / "v3" / f"{stem}.json"
        candidates.append(Path(remote_root) / rel)
        candidates.append(repo_root / rel)

    profile_path = next((p for p in candidates if p.is_file()), None)
    if profile_path is None:
        searched = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            f"Could not find v3 evaluation profile for '{config_path}' (checked: {searched})."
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
        f"/vol/runs/Common_COCO_Evaluation_Results/v3_{stem}{seed_tag}"
    )
    return eval_cfg


def _load_and_validate_v3_config(
    config_path: str | Path | None,
) -> tuple[dict[str, Any], dict[str, bool], tuple[int, int, int], int]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"RF-DETR v3 config not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}

    improvements = config.get("improvements")
    if not isinstance(improvements, dict):
        raise ValueError("Config must contain an 'improvements' mapping.")

    for key in ("aspp", "eiou"):
        if type(improvements.get(key)) is not bool:
            raise ValueError(f"improvements.{key} must be explicitly true or false.")
    features = {"aspp": bool(improvements["aspp"]), "eiou": bool(improvements["eiou"])}
    if not any(features.values()):
        raise ValueError("At least one v3 improvement (aspp or eiou) must be enabled.")

    dilations = v3_patch.validate_aspp_dilations(improvements.get("aspp_dilations"))
    mid_channels = int(
        improvements.get("aspp_mid_channels", v3_patch.DEFAULT_ASPP_MID_CHANNELS)
    )
    if mid_channels <= 0:
        raise ValueError("improvements.aspp_mid_channels must be > 0.")

    rfo = config.get("rfo", {})
    if rfo.get("enabled", False):
        raise ValueError("rfo.enabled must be false in v3 runs.")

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

    return config, features, dilations, mid_channels


def train_rfdetr(
    dataset_dir: str | None = None,
    config_path: str | Path | None = None,
    commit_fn: Callable[[], None] | None = None,
    seed: int | None = None,
    probe: bool = False,
) -> str:
    """Train RF-DETR-M with v3 modular patch under the locked repo protocol."""
    config, features, dilations, mid_channels = _load_and_validate_v3_config(
        config_path
    )
    model_cfg = config.get("model", {})
    training = dict(config.get("training", {}))
    outputs = config.get("outputs", {})

    base_seed = int(training.get("seed", 42))
    effective_seed = int(seed) if seed is not None else base_seed
    training["seed"] = effective_seed
    seed_suffix = f"_s{effective_seed}" if seed is not None and effective_seed != base_seed else ""
    probe_suffix = "_probe" if probe else ""

    checkpoint_dir = Path(
        f"{outputs.get('checkpoint_dir', '/vol/checkpoints/rfdetr_v3')}{seed_suffix}{probe_suffix}"
    )
    logs_dir = Path(
        f"{outputs.get('log_dir', '/vol/logs/rfdetr_v3')}{seed_suffix}{probe_suffix}"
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
        log_file_path=str(logs_dir / "rfdetr_v3_epoch_logs.csv"),
        model_name="RF-DETR-v3",
        commit_fn=commit_fn,
    )

    main_pid = os.getpid()

    def handle_sigterm(signum: int, _frame: Any) -> None:
        if os.getpid() != main_pid:
            return
        print(f"\n[!] Received signal {signum}. Syncing v3 checkpoints...")
        _sync_checkpoint(checkpoint_dir)
        _export_tensorboard_logs(checkpoint_dir, epoch_logger)
        if commit_fn is not None:
            commit_fn()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_sigterm)

    try:
        v3_patch.install(
            features=features,
            aspp_dilations=dilations,
            aspp_mid_channels=mid_channels,
        )
        model_class = _model_class(variant)
        model = _make_model(model_class, resolution, num_queries, pretrained)

        resume_enabled = False if probe else bool(training.get("resume", False))
        resume_checkpoint = _latest_full_checkpoint(checkpoint_dir) if resume_enabled else None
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
            f"[*] Starting RF-DETR v3 ({variant}): features={features}, "
            f"dilations={dilations}, seed={effective_seed}, epochs={epochs}, "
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
        _sync_checkpoint(checkpoint_dir)
        _export_tensorboard_logs(checkpoint_dir, epoch_logger)
        if commit_fn is not None:
            commit_fn()
        v3_patch.uninstall()

    best_checkpoint = checkpoint_dir / "best.pth"
    if not best_checkpoint.is_file():
        raise FileNotFoundError(
            f"v3 training finished without a best checkpoint at {best_checkpoint}."
        )
    if probe:
        v3_patch.install(
            features=features,
            aspp_dilations=dilations,
            aspp_mid_channels=mid_channels,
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
            v3_patch.verify_checkpoint_loaded(reloaded_core, str(best_checkpoint))
            print("[PROBE] Reloaded real best.pth and verified v3 weights: PASS")
        finally:
            v3_patch.uninstall()
    print(f"[+] RF-DETR v3 completed. Best checkpoint: {best_checkpoint}")
    return str(best_checkpoint)


def smoke_test_v3(config_path: str | Path | None = None) -> None:
    """Verify rfdetr==1.11.2 SetCriterion, step-0 equivalence, optimizer groups, and checkpoint round-trip."""
    import importlib
    import inspect
    import torch
    from rfdetr.models.criterion import SetCriterion
    from rfdetr.models.lwdetr import build_criterion_and_postprocessors
    from rfdetr.utilities.tensors import NestedTensor

    config, features, dilations, mid_channels = _load_and_validate_v3_config(
        config_path
    )
    model_cfg = config.get("model", {})
    variant = str(model_cfg.get("variant", "RFDETRMedium"))
    num_queries = int(model_cfg.get("num_queries", 300))
    pretrained = bool(model_cfg.get("pretrained", True))

    print(
        f"[SMOKE] SetCriterion.loss_boxes signature (pre-install): "
        f"{inspect.signature(SetCriterion.loss_boxes)}"
    )
    try:
        v3_patch.install(
            features=features,
            aspp_dilations=dilations,
            aspp_mid_channels=mid_channels,
        )
        model_class = _model_class(variant)
        model = _make_model(model_class, 640, num_queries, pretrained)
        core = (
            model.model.model
            if hasattr(model, "model") and hasattr(model.model, "model")
            else model
        )
        args = model.model.args if hasattr(model, "model") else model.args
        device = next(core.parameters()).device
        core.train()

        if features["aspp"]:
            neck = core.backbone[0].feature_neck
            neck_params = sum(p.numel() for p in neck.parameters())
            total_params = sum(p.numel() for p in core.parameters())
            print(f"[SMOKE] total_params={total_params:,} (+{neck_params:,} v3 ASPP params)")

            x = torch.randn(1, 256, 40, 40, device=device)
            with torch.no_grad():
                out = neck([x])[0]
            assert torch.equal(out, x), "v3 ASPP step-0 output is not exact identity!"
            print("[SMOKE] ASPP step-0 exact identity: PASS")

            get_param_dict = None
            for mod_name in (
                "rfdetr.utilities.get_param_dicts",
                "rfdetr.util.get_param_dicts",
                "rfdetr.training.module_model",
            ):
                try:
                    mod = importlib.import_module(mod_name)
                    get_param_dict = getattr(mod, "get_param_dict", None) or getattr(
                        mod, "get_param_dicts", None
                    )
                    if get_param_dict is not None:
                        break
                except ImportError:
                    continue

            if get_param_dict is not None:
                param_groups = get_param_dict(args, core)
                neck_lrs = {
                    pg.get("lr")
                    for pg in param_groups
                    if any(
                        any(p is np for p in pg.get("params", ()))
                        for np in neck.parameters()
                    )
                }
                print(
                    f"[SMOKE] feature_neck optimizer lr groups: "
                    f"{sorted(str(v) for v in neck_lrs)}"
                )
            else:
                print("[SMOKE] get_param_dict helper not exposed in rfdetr 1.11.2; skipping LR group print.")

        criterion, _ = build_criterion_and_postprocessors(args)
        criterion = criterion.to(device)
        dummy_img = torch.randn(1, 3, 640, 640, device=device)
        dummy_mask = torch.zeros((1, 640, 640), dtype=torch.bool, device=device)
        dummy_targets = [
            {
                "boxes": torch.tensor([[0.5, 0.5, 0.3, 0.3], [0.25, 0.25, 0.15, 0.2]], device=device),
                "labels": torch.tensor([1, 2], dtype=torch.long, device=device),
            }
        ]
        outputs = core(NestedTensor(dummy_img, dummy_mask))
        losses = criterion(outputs, dummy_targets)
        assert "loss_giou" in losses and torch.isfinite(losses["loss_giou"]), (
            f"Invalid loss_giou in criterion output: {losses.get('loss_giou')}"
        )
        total_loss = sum(
            losses[k] * criterion.weight_dict[k]
            for k in losses
            if k in criterion.weight_dict
        )
        total_loss.backward()
        print(
            f"[SMOKE] Real SetCriterion forward/backward PASS: "
            f"loss_giou={losses['loss_giou'].item():.4f}, total_loss={total_loss.item():.4f}"
        )

        if features["aspp"]:
            for name, param in core.backbone[0].feature_neck.named_parameters():
                assert param.grad is not None and torch.isfinite(param.grad).all(), (
                    f"Missing or non-finite grad for {name}"
                )
            print("[SMOKE] All feature_neck params received finite grads: PASS")

            # Simulate trained out_proj weight and test checkpoint save -> reload -> tamper detection
            with torch.no_grad():
                core.backbone[0].feature_neck.aspp.out_proj.weight.add_(1e-3)
            with tempfile.TemporaryDirectory(prefix="v3-smoke-") as tmp_dir:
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
                v3_patch.verify_checkpoint_loaded(reloaded_core, str(ckpt_path))

                # Tamper test: zero out out_proj.weight and confirm verify_checkpoint_loaded fails
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                for k in list(ckpt["model"]):
                    if k.endswith("aspp.out_proj.weight"):
                        ckpt["model"][k].zero_()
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
                    v3_patch.verify_checkpoint_loaded(tampered_core, str(tampered_path))
                except RuntimeError:
                    print("[SMOKE] Checkpoint round-trip + tamper detection: PASS")
                else:
                    raise RuntimeError("verify_checkpoint_loaded did not reject zeroed out_proj!")
    finally:
        v3_patch.uninstall()


if __name__ == "__main__":
    train_rfdetr()
