"""Restore the RF-DETR v2 feature modules for faithful checkpoint inference."""

from __future__ import annotations

from typing import Any


def _checkpoint_model_state(checkpoint: Any) -> dict[str, Any]:
    import torch

    state: Any = checkpoint
    if isinstance(checkpoint, dict):
        candidate = checkpoint.get("model")
        if isinstance(candidate, torch.nn.Module):
            candidate = candidate.state_dict()
        if isinstance(candidate, dict):
            state = candidate
        elif isinstance(checkpoint.get("state_dict"), dict):
            state = checkpoint["state_dict"]
    if isinstance(state, torch.nn.Module):
        state = state.state_dict()
    if not isinstance(state, dict) or not state:
        raise ValueError("RF-DETR v2 checkpoint has no supported model state dictionary.")
    return state


def attach_v2_inference(
    model: Any,
    checkpoint_path: str,
    improvements: dict[str, Any],
) -> None:
    """Attach train-time feature modules and restore every learned v2 tensor.

    RF-DETR's public ``from_checkpoint`` builds the stock model. The v2
    checkpoint adds modules below its backbone, so those modules must be
    re-created from the training implementation and their checkpoint tensors
    explicitly restored before inference. Silently omitting any tensor is an
    error.
    """
    import torch
    from rfdetr.utilities.io import _safe_torch_load
    from train_model.train_improve_v2 import _attach_features

    expected_enabled = {"dqcd", "afpn", "aspp", "egm", "mfa"}
    if not expected_enabled.issubset(improvements) or not all(
        isinstance(improvements[name], bool) for name in expected_enabled
    ):
        raise ValueError(
            "v2 inference requires explicit boolean dqcd/afpn/aspp/egm/mfa settings."
        )
    if not any(improvements.values()):
        raise ValueError("The v2 inference profile enables no v2 techniques.")
    _attach_features(model, improvements)
    target_state = model.state_dict()
    expected_keys = {
        key for key in target_state
        if "improve_v2_" in key
    }
    if not expected_keys:
        raise RuntimeError("v2 modules were not attached to the RF-DETR model.")

    loaded_checkpoint = _safe_torch_load(checkpoint_path, trust=False)
    source_state = _checkpoint_model_state(loaded_checkpoint)
    normalized: dict[str, Any] = {}
    for raw_key, value in source_state.items():
        key = str(raw_key)
        candidates = [key]
        stripped = key
        while stripped.startswith(("model.", "module.")):
            stripped = stripped.split(".", 1)[1]
            candidates.append(stripped)
        for candidate in candidates:
            if candidate in expected_keys:
                normalized[candidate] = value
                break

    missing = sorted(expected_keys - normalized.keys())
    if missing:
        preview = ", ".join(missing[:8])
        raise RuntimeError(
            "The selected checkpoint is missing trained v2 feature weights; "
            f"refusing stock/partial inference ({len(missing)} missing: {preview})."
        )

    incompatible_shapes = [
        key for key in expected_keys
        if not isinstance(normalized[key], torch.Tensor)
        or tuple(normalized[key].shape) != tuple(target_state[key].shape)
    ]
    if incompatible_shapes:
        preview = ", ".join(incompatible_shapes[:8])
        raise RuntimeError(
            "Checkpoint v2 feature tensor shapes do not match the reconstructed "
            f"training architecture: {preview}."
        )

    result = model.load_state_dict(normalized, strict=False)
    unexpected_custom = [key for key in result.unexpected_keys if "improve_v2_" in key]
    missing_custom = [key for key in result.missing_keys if "improve_v2_" in key]
    if unexpected_custom or missing_custom:
        raise RuntimeError(
            "Failed to restore the complete v2 inference state; "
            f"missing={missing_custom[:8]}, unexpected={unexpected_custom[:8]}"
        )
    print(
        "[+] Restored RF-DETR v2 inference modules from checkpoint: "
        f"{len(expected_keys)} tensors; enabled="
        f"{', '.join(name for name in ('dqcd', 'afpn', 'aspp', 'egm', 'mfa') if improvements[name])}."
    )
