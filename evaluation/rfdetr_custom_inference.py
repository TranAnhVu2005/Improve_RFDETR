"""Inference adapter for the IQCM head in custom RF-DETR checkpoints."""

from typing import Any, Dict

def _get_core_model(model):
    import torch
    candidate = model
    for _ in range(3):
        if isinstance(candidate, torch.nn.Module):
            return candidate
        candidate = getattr(candidate, "model", None)
    raise RuntimeError("Could not locate the RF-DETR core torch module.")
def attach_iqcm(model, weights_path: str) -> None:
    """Restore IQCM's learned quality head and inference-time score calibration."""
    import torch
    from torch import nn
    from rfdetr.utilities.io import _safe_torch_load

    core_model = _get_core_model(model)
    transformer = getattr(core_model, "transformer", None)
    hidden_dim = getattr(transformer, "d_model", None)
    if transformer is None or not isinstance(hidden_dim, int):
        raise RuntimeError("IQCM requires an RF-DETR transformer with an integer d_model.")

    checkpoint = _safe_torch_load(weights_path, trust=False)
    state = checkpoint.get("model")
    if not isinstance(state, dict) and isinstance(checkpoint.get("state_dict"), dict):
        state = {}
        for key, value in checkpoint["state_dict"].items():
            if key.startswith("model."):
                key = key[len("model."):]
                if key.startswith("_orig_mod."):
                    key = key[len("_orig_mod."):]
                state[key] = value
    if not isinstance(state, dict):
        raise ValueError("IQCM checkpoint has no supported model state dictionary.")
    head_weight = state.get("improvement_heads.quality_head.weight")
    head_bias = state.get("improvement_heads.quality_head.bias")
    if not isinstance(head_weight, torch.Tensor) or not isinstance(head_bias, torch.Tensor):
        raise ValueError(
            "The selected checkpoint does not contain both learned IQCM quality-head tensors."
        )
    if tuple(head_weight.shape) != (1, hidden_dim) or tuple(head_bias.shape) != (1,):
        raise ValueError(
            "IQCM quality-head tensor shapes do not match the RF-DETR hidden dimension: "
            f"weight={tuple(head_weight.shape)}, bias={tuple(head_bias.shape)}, d_model={hidden_dim}."
        )
    if hasattr(core_model, "improvement_heads"):
        raise RuntimeError("RF-DETR already has improvement_heads; refusing to replace them.")

    heads = nn.Module()
    heads.add_module("quality_head", nn.Linear(hidden_dim, 1))
    with torch.no_grad():
        heads.quality_head.weight.copy_(head_weight.to(dtype=heads.quality_head.weight.dtype))
        heads.quality_head.bias.copy_(head_bias.to(dtype=heads.quality_head.bias.dtype))
    core_model.add_module("improvement_heads", heads)

    def capture_decoder_states(module, _inputs, result):
        if not isinstance(result, (tuple, list)) or not result:
            raise RuntimeError("IQCM expected RF-DETR transformer to return decoder states.")
        states = result[0]
        if not isinstance(states, torch.Tensor) or states.ndim != 4:
            raise RuntimeError(
                "IQCM expected decoder states shaped [layers, batch, queries, hidden_dim]."
            )
        module._improve_decoder_states = states
        return result

    transformer.register_forward_hook(capture_decoder_states)

    def calibrate_scores(module, _inputs, output):
        states = getattr(transformer, "_improve_decoder_states", None)
        transformer._improve_decoder_states = None
        if not isinstance(output, dict) or not isinstance(output.get("pred_logits"), torch.Tensor):
            raise RuntimeError("IQCM expected RF-DETR forward to return pred_logits.")
        if not isinstance(states, torch.Tensor):
            raise RuntimeError("IQCM decoder states were not captured during RF-DETR forward.")
        last_layer = states[-1]
        logits = output["pred_logits"]
        quality_logits = module.improvement_heads.quality_head(last_layer).squeeze(-1)
        if logits.shape[:2] != quality_logits.shape:
            raise RuntimeError(
                "IQCM quality predictions do not match RF-DETR prediction query dimensions."
            )
        quality = quality_logits.sigmoid().clamp(1e-6, 1 - 1e-6)
        calibrated = logits.sigmoid() * quality.unsqueeze(-1)
        output["pred_logits"] = torch.logit(calibrated.clamp(1e-6, 1 - 1e-6))
        return output

    core_model.register_forward_hook(calibrate_scores)
    print(
        f"[+] Restored IQCM quality head from checkpoint ({hidden_dim} hidden features); "
        "score calibration is enabled for inference."
    )
