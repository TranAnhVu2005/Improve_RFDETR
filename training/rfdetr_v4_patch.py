"""RF-DETR-M v4 modular patch: D-FINE FDR/FGL + GFLv2 DGQP/QAR.

Single source of truth shared between training (``training/train_improve_v4.py``)
and evaluation (``evaluation/common_evaluate.py``) so the trained and evaluated
graphs never diverge.

Paper References:
1. D-FINE (Peng et al., ICLR 2025, arXiv:2410.13842, Sec. 3.1-3.2, Eqs. 3-7):
   Fine-Grained Distribution Refinement (FDR) and Fine-Grained Localization (FGL)
   loss, modeling residual box-edge distributions over discrete bins to sharpen
   localization at high IoU (0.75-0.95).
2. GFLv2 (Li et al., CVPR 2021, arXiv:2006.04388, Sec. 3.2, Eqs. 2-4):
   Distribution-Guided Quality Predictor (DGQP) using top-k/mean edge
   distribution statistics to predict box localization quality, coupled with
   Quality-Aware Ranking (QAR) score fusion ``cls^(1-beta) * q^beta``.

Adaptations to RF-DETR-M (``rfdetr==1.11.2``):
- RF-DETR-M outputs a single P4 feature level and decodes boxes via 4-layer
  ``LWDETR.transformer`` + ``bbox_embed`` (cxcywh in [0, 1]).
- FDR attaches as a zero-initialized residual refinement head on the final
  decoder hidden states + stock ``pred_boxes``, guaranteeing exact step-0
  equivalence with the pretrained baseline.
- DGQP predicts per-query localization IoU logits (trained with BCE against
  detached pairwise IoU of refined boxes) and fuses into ``PostProcess.forward``
  when ``qar_beta > 0`` (with ``qar_beta`` selected strictly on validation).
"""

from __future__ import annotations

import inspect
from typing import Any

PATCH_ID = "rfdetr_m_v4_quality_refine_v1"
FEATURE_NAMES = ("fdr", "dgqp_qar")
DEFAULT_FEATURES: dict[str, bool] = {"fdr": True, "dgqp_qar": True}

DEFAULT_FDR_BINS = 16
DEFAULT_FDR_MAX_DELTA = 0.25
DEFAULT_FGL_WEIGHT = 0.05
DEFAULT_QUALITY_WEIGHT = 0.5
DEFAULT_QAR_BETA = 0.0
DEFAULT_DGQP_TOP_K = 4

ZERO_INIT_SUFFIXES: dict[str, tuple[str, ...]] = {
    "fdr": ("v4_fdr_head.out_proj.weight",),
    "dgqp_qar": (),
}

_INSTALLED_ATTR = "_v4_qr_installed"
_ORIGINALS_ATTR = "_v4_qr_originals"
_V3_CONFLICT_ATTR = "_v3_aspp_eiou_installed"

_STATE: dict[str, Any] = {
    "features": dict(DEFAULT_FEATURES),
    "fdr_bins": DEFAULT_FDR_BINS,
    "fdr_max_delta": DEFAULT_FDR_MAX_DELTA,
    "fgl_weight": DEFAULT_FGL_WEIGHT,
    "quality_weight": DEFAULT_QUALITY_WEIGHT,
    "qar_beta": DEFAULT_QAR_BETA,
}


def validate_features(features: dict[str, bool] | None) -> dict[str, bool]:
    """Validate strict boolean feature flags for v4 ablations (all-off allowed)."""
    if features is None:
        return dict(DEFAULT_FEATURES)
    if not isinstance(features, dict) or set(features) != set(FEATURE_NAMES):
        raise ValueError(
            f"v4 features must have exact keys {FEATURE_NAMES}, got {features!r}"
        )
    validated: dict[str, bool] = {}
    for name in FEATURE_NAMES:
        val = features[name]
        if type(val) is not bool:
            raise ValueError(f"v4 feature {name!r} must be bool, got {type(val).__name__}")
        validated[name] = val
    return validated


def set_qar_beta(beta: float) -> None:
    """Update active QAR score-fusion exponent (0.0 disables fusion)."""
    val = float(beta)
    if not 0.0 <= val <= 1.0:
        raise ValueError(f"qar_beta must be in [0.0, 1.0], got {beta!r}")
    _STATE["qar_beta"] = val


def _cxcywh_to_xyxy(boxes: Any) -> Any:
    cx, cy, w, h = boxes.unbind(-1)
    half_w = 0.5 * w
    half_h = 0.5 * h
    return boxes.new_tensor([]) if boxes.numel() == 0 else (
        __import__("torch").stack(
            [cx - half_w, cy - half_h, cx + half_w, cy + half_h], dim=-1
        )
    )


def _xyxy_to_cxcywh(boxes: Any) -> Any:
    import torch

    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(
        [0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, y2 - y1], dim=-1
    )


def _diag_iou_cxcywh(boxes1: Any, boxes2: Any) -> Any:
    """Pairwise IoU between aligned (N, 4) cxcywh boxes in fp32."""
    import torch

    b1 = boxes1.float()
    b2 = boxes2.float()
    x1_1, y1_1, x2_1, y2_1 = (
        b1[..., 0] - 0.5 * b1[..., 2],
        b1[..., 1] - 0.5 * b1[..., 3],
        b1[..., 0] + 0.5 * b1[..., 2],
        b1[..., 1] + 0.5 * b1[..., 3],
    )
    x1_2, y1_2, x2_2, y2_2 = (
        b2[..., 0] - 0.5 * b2[..., 2],
        b2[..., 1] - 0.5 * b2[..., 3],
        b2[..., 0] + 0.5 * b2[..., 2],
        b2[..., 1] + 0.5 * b2[..., 3],
    )
    inter_x1 = torch.maximum(x1_1, x1_2)
    inter_y1 = torch.maximum(y1_1, y1_2)
    inter_x2 = torch.minimum(x2_1, x2_2)
    inter_y2 = torch.minimum(y2_1, y2_2)
    inter = (inter_x2 - inter_x1).clamp(min=0.0) * (inter_y2 - inter_y1).clamp(min=0.0)
    area1 = (x2_1 - x1_1).clamp(min=0.0) * (y2_1 - y1_1).clamp(min=0.0)
    area2 = (x2_2 - x1_2).clamp(min=0.0) * (y2_2 - y1_2).clamp(min=0.0)
    union = (area1 + area2 - inter).clamp(min=1e-7)
    return (inter / union).clamp(0.0, 1.0)


def build_fdr_head(
    hidden_dim: int = 256,
    num_bins: int = DEFAULT_FDR_BINS,
    max_delta: float = DEFAULT_FDR_MAX_DELTA,
) -> Any:
    """Build zero-initialized D-FINE Fine-Grained Distribution Refinement head."""
    import torch
    from torch import nn

    if num_bins < 2:
        raise ValueError(f"fdr_bins must be >= 2, got {num_bins}")
    if max_delta <= 0.0:
        raise ValueError(f"fdr_max_delta must be > 0, got {max_delta}")

    class FDREdgeHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_bins = int(num_bins)
            self.max_delta = float(max_delta)
            self.proj = nn.Linear(hidden_dim, hidden_dim)
            self.norm = nn.LayerNorm(hidden_dim)
            self.act = nn.SiLU(inplace=True)
            self.out_proj = nn.Linear(hidden_dim, 4 * self.num_bins)
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
            self.register_buffer(
                "bin_centers",
                torch.linspace(-self.max_delta, self.max_delta, self.num_bins),
                persistent=False,
            )

        def forward(
            self, hidden_states: Any, stock_boxes_cxcywh: Any
        ) -> tuple[Any, Any, Any]:
            x = self.act(self.norm(self.proj(hidden_states)))
            logits = self.out_proj(x).view(
                *hidden_states.shape[:-1], 4, self.num_bins
            )
            probs = torch.softmax(logits.float(), dim=-1)
            centers = self.bin_centers.to(device=probs.device, dtype=probs.dtype)
            delta_ltrb = (probs * centers).sum(dim=-1)

            b = stock_boxes_cxcywh.float()
            cx, cy, w, h = b.unbind(-1)
            safe_w = w.clamp(min=1e-4)
            safe_h = h.clamp(min=1e-4)
            dl, dt, dr, db = delta_ltrb.unbind(-1)
            new_cx = cx + 0.5 * (dl + dr) * safe_w
            new_cy = cy + 0.5 * (dt + db) * safe_h
            new_w = (w + (dr - dl) * safe_w).clamp(min=1e-4)
            new_h = (h + (db - dt) * safe_h).clamp(min=1e-4)
            refined = torch.stack([new_cx, new_cy, new_w, new_h], dim=-1).to(
                dtype=stock_boxes_cxcywh.dtype
            )
            return refined, logits, probs

    return FDREdgeHead()


def build_dgqp_head(
    hidden_dim: int = 256,
    use_fdr_stats: bool = True,
    top_k: int = DEFAULT_DGQP_TOP_K,
) -> Any:
    """Build GFLv2 Distribution-Guided Quality Predictor head."""
    import torch
    from torch import nn

    class DGQPQualityHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.use_fdr_stats = bool(use_fdr_stats)
            self.top_k = int(top_k)
            self.feat_branch = nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.LayerNorm(64),
                nn.SiLU(inplace=True),
                nn.Linear(64, 1),
            )
            if self.use_fdr_stats:
                stat_dim = 4 * (self.top_k + 1)
                self.stat_branch = nn.Sequential(
                    nn.Linear(stat_dim, 64),
                    nn.SiLU(inplace=True),
                    nn.Linear(64, 1),
                )
            else:
                self.stat_branch = None

        def forward(
            self, hidden_states: Any, edge_probs: Any | None = None
        ) -> Any:
            q_logits = self.feat_branch(hidden_states).float()
            if self.stat_branch is not None and edge_probs is not None:
                k = min(self.top_k, edge_probs.shape[-1])
                top_probs, _ = torch.topk(edge_probs.float(), k=k, dim=-1)
                mean_probs = edge_probs.float().mean(dim=-1, keepdim=True)
                stats = torch.cat([top_probs, mean_probs], dim=-1).flatten(-2)
                q_logits = q_logits + self.stat_branch(stats)
            return q_logits

    return DGQPQualityHead()


def compute_fgl_loss(
    edge_logits: Any,
    stock_boxes_cxcywh: Any,
    target_boxes_cxcywh: Any,
    refined_boxes_cxcywh: Any,
    max_delta: float = DEFAULT_FDR_MAX_DELTA,
) -> Any:
    """Compute D-FINE Fine-Grained Localization (FGL) loss per matched box (fp32)."""
    import torch
    import torch.nn.functional as F

    if edge_logits.shape[0] == 0:
        return edge_logits.sum() * 0.0

    k = edge_logits.shape[-1]
    s = stock_boxes_cxcywh.detach().float()
    t = target_boxes_cxcywh.detach().float()
    sw = s[:, 2].clamp(min=1e-4)
    sh = s[:, 3].clamp(min=1e-4)
    sx1, sy1, sx2, sy2 = (
        s[:, 0] - 0.5 * sw,
        s[:, 1] - 0.5 * sh,
        s[:, 0] + 0.5 * sw,
        s[:, 1] + 0.5 * sh,
    )
    tx1, ty1, tx2, ty2 = (
        t[:, 0] - 0.5 * t[:, 2],
        t[:, 1] - 0.5 * t[:, 3],
        t[:, 0] + 0.5 * t[:, 2],
        t[:, 1] + 0.5 * t[:, 3],
    )
    target_delta = torch.stack(
        [
            (tx1 - sx1) / sw,
            (ty1 - sy1) / sh,
            (tx2 - sx2) / sw,
            (ty2 - sy2) / sh,
        ],
        dim=-1,
    ).clamp(-max_delta + 1e-6, max_delta - 1e-6)

    pos = (target_delta + max_delta) / (2.0 * max_delta) * (k - 1)
    left = pos.floor().long().clamp(0, k - 2)
    right = left + 1
    wl = right.float() - pos
    wr = 1.0 - wl

    log_p = F.log_softmax(edge_logits.float(), dim=-1)
    loss_left = -log_p.gather(-1, left.unsqueeze(-1)).squeeze(-1) * wl
    loss_right = -log_p.gather(-1, right.unsqueeze(-1)).squeeze(-1) * wr
    ce_per_box = (loss_left + loss_right).mean(dim=-1)

    iou_weight = _diag_iou_cxcywh(
        refined_boxes_cxcywh.detach(), target_boxes_cxcywh.detach()
    ).clamp(0.1, 1.0)
    return ce_per_box * iou_weight


def compute_quality_loss(
    quality_logits: Any,
    refined_boxes_cxcywh: Any,
    target_boxes_cxcywh: Any,
) -> Any:
    """Compute GFLv2 IoU quality BCE loss per matched box (fp32)."""
    import torch.nn.functional as F

    if quality_logits.shape[0] == 0:
        return quality_logits.sum() * 0.0
    target_iou = _diag_iou_cxcywh(
        refined_boxes_cxcywh.detach(), target_boxes_cxcywh.detach()
    )
    return F.binary_cross_entropy_with_logits(
        quality_logits.squeeze(-1).float(), target_iou, reduction="none"
    )


def fuse_qar_logits(
    pred_logits: Any,
    quality_logits: Any,
    beta: float,
) -> Any:
    """Fuse classification and quality probabilities: cls^(1-beta) * q^beta."""
    import torch

    if beta <= 0.0:
        return pred_logits
    cls_p = pred_logits.float().sigmoid().clamp(1e-6, 1.0 - 1e-6)
    q_p = quality_logits.float().sigmoid().clamp(1e-6, 1.0 - 1e-6)
    fused = (cls_p.pow(1.0 - beta) * q_p.pow(beta)).clamp(1e-6, 1.0 - 1e-6)
    return torch.logit(fused).to(dtype=pred_logits.dtype)


def install(
    features: dict[str, bool] | None = None,
    fdr_bins: int = DEFAULT_FDR_BINS,
    fdr_max_delta: float = DEFAULT_FDR_MAX_DELTA,
    fgl_weight: float = DEFAULT_FGL_WEIGHT,
    quality_weight: float = DEFAULT_QUALITY_WEIGHT,
    qar_beta: float = DEFAULT_QAR_BETA,
) -> None:
    """Install v4 FDR + DGQP/QAR hooks idempotently onto RF-DETR classes."""
    from rfdetr.models.backbone.backbone import Backbone
    from rfdetr.models.criterion import SetCriterion
    from rfdetr.models.lwdetr import LWDETR, PostProcess

    validated = validate_features(features)
    set_qar_beta(qar_beta)
    _STATE.update(
        {
            "features": validated,
            "fdr_bins": int(fdr_bins),
            "fdr_max_delta": float(fdr_max_delta),
            "fgl_weight": float(fgl_weight),
            "quality_weight": float(quality_weight),
        }
    )

    if getattr(Backbone, _V3_CONFLICT_ATTR, False):
        raise RuntimeError(
            "v3 patch is active; call rfdetr_v3_patch.uninstall() before installing v4."
        )

    if not any(validated.values()):
        uninstall()
        print(f"Installed {PATCH_ID} (all architecture features off: stock graph).", flush=True)
        return

    if not getattr(LWDETR, _INSTALLED_ATTR, False):
        lwdetr_originals = {
            "init": LWDETR.__init__,
            "load": LWDETR._load_from_state_dict,
            "forward": LWDETR.forward,
        }
        setattr(LWDETR, _ORIGINALS_ATTR, lwdetr_originals)

        def lwdetr_init(self: Any, *args: Any, **kwargs: Any) -> None:
            lwdetr_originals["init"](self, *args, **kwargs)
            active = _STATE["features"]
            hidden_dim = int(getattr(getattr(self, "transformer", None), "d_model", 256))
            if active["fdr"]:
                self.v4_fdr_head = build_fdr_head(
                    hidden_dim=hidden_dim,
                    num_bins=_STATE["fdr_bins"],
                    max_delta=_STATE["fdr_max_delta"],
                )
            if active["dgqp_qar"]:
                self.v4_quality_head = build_dgqp_head(
                    hidden_dim=hidden_dim,
                    use_fdr_stats=active["fdr"],
                )
            self._v4_last_hs = None
            self._v4_weights_loaded = False

            def _capture_hs(_module: Any, _inputs: Any, output: Any) -> None:
                hs = output[0] if isinstance(output, tuple) else output
                self._v4_last_hs = hs[-1] if hs.ndim == 4 else hs

            self.transformer.register_forward_hook(_capture_hs)

        def lwdetr_load(self: Any, state_dict: Any, prefix: str, *rest: Any) -> None:
            expected: set[str] = set()
            for attr_name in ("v4_fdr_head", "v4_quality_head"):
                sub = getattr(self, attr_name, None)
                if sub is not None:
                    sub_prefix = f"{prefix}{attr_name}."
                    expected.update(sub_prefix + k for k in sub.state_dict())
            present = {k for k in state_dict if k in expected}
            self._v4_weights_loaded = bool(expected) and present == expected
            if expected and not present:
                for attr_name in ("v4_fdr_head", "v4_quality_head"):
                    sub = getattr(self, attr_name, None)
                    if sub is not None:
                        sub_prefix = f"{prefix}{attr_name}."
                        for k, v in sub.state_dict().items():
                            state_dict[sub_prefix + k] = v.detach().clone()
            return lwdetr_originals["load"](self, state_dict, prefix, *rest)

        def lwdetr_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
            self._v4_last_hs = None
            outputs = lwdetr_originals["forward"](self, *args, **kwargs)
            hs_last = getattr(self, "_v4_last_hs", None)
            if hs_last is not None and isinstance(outputs, dict) and "pred_boxes" in outputs:
                active = _STATE["features"]
                stock_boxes = outputs["pred_boxes"]
                fdr_probs = None
                if active["fdr"] and hasattr(self, "v4_fdr_head"):
                    refined, fdr_logits, fdr_probs = self.v4_fdr_head(
                        hs_last, stock_boxes
                    )
                    outputs["pred_boxes"] = refined
                    if self.training:
                        outputs["v4_fdr_logits"] = fdr_logits
                        outputs["v4_stock_boxes"] = stock_boxes
                if active["dgqp_qar"] and hasattr(self, "v4_quality_head"):
                    outputs["v4_quality_logits"] = self.v4_quality_head(
                        hs_last.detach(),
                        fdr_probs.detach() if fdr_probs is not None else None,
                    )
            return outputs

        LWDETR.__init__ = lwdetr_init
        LWDETR._load_from_state_dict = lwdetr_load
        LWDETR.forward = lwdetr_forward
        setattr(LWDETR, _INSTALLED_ATTR, True)

    if not getattr(SetCriterion, _INSTALLED_ATTR, False):
        crit_originals = {
            "init": SetCriterion.__init__,
            "loss_boxes": SetCriterion.loss_boxes,
        }
        setattr(SetCriterion, _ORIGINALS_ATTR, crit_originals)
        orig_sig = inspect.signature(crit_originals["loss_boxes"])

        def crit_init(self: Any, *args: Any, **kwargs: Any) -> None:
            crit_originals["init"](self, *args, **kwargs)
            active = _STATE["features"]
            if active["fdr"]:
                self.weight_dict["loss_v4_fgl"] = float(_STATE["fgl_weight"])
            if active["dgqp_qar"]:
                self.weight_dict["loss_v4_quality"] = float(_STATE["quality_weight"])

        def crit_loss_boxes(self: Any, *args: Any, **kwargs: Any) -> Any:
            losses = crit_originals["loss_boxes"](self, *args, **kwargs)
            bound = orig_sig.bind(self, *args, **kwargs)
            bound.apply_defaults()
            outputs = bound.arguments["outputs"]
            targets = bound.arguments["targets"]
            indices = bound.arguments["indices"]
            num_boxes = bound.arguments.get("num_boxes")

            import torch

            idx = self._get_src_permutation_idx(indices)
            target_boxes = torch.cat(
                [t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0
            )
            denom = num_boxes if num_boxes is not None else max(1, target_boxes.shape[0])

            active = _STATE["features"]
            if active["fdr"] and "v4_fdr_logits" in outputs:
                fgl_per_box = compute_fgl_loss(
                    outputs["v4_fdr_logits"][idx],
                    outputs["v4_stock_boxes"][idx],
                    target_boxes,
                    outputs["pred_boxes"][idx],
                    max_delta=_STATE["fdr_max_delta"],
                )
                losses["loss_v4_fgl"] = fgl_per_box.sum() / denom
            if active["dgqp_qar"] and "v4_quality_logits" in outputs:
                q_per_box = compute_quality_loss(
                    outputs["v4_quality_logits"][idx],
                    outputs["pred_boxes"][idx],
                    target_boxes,
                )
                losses["loss_v4_quality"] = q_per_box.sum() / denom
            return losses

        SetCriterion.__init__ = crit_init
        SetCriterion.loss_boxes = crit_loss_boxes
        setattr(SetCriterion, _INSTALLED_ATTR, True)

    if not getattr(PostProcess, _INSTALLED_ATTR, False):
        orig_pp_forward = PostProcess.forward
        setattr(PostProcess, _ORIGINALS_ATTR, orig_pp_forward)

        def pp_forward(self: Any, outputs: Any, *args: Any, **kwargs: Any) -> Any:
            beta = float(_STATE["qar_beta"])
            if (
                _STATE["features"]["dgqp_qar"]
                and beta > 0.0
                and isinstance(outputs, dict)
                and "v4_quality_logits" in outputs
            ):
                outputs = dict(outputs)
                outputs["pred_logits"] = fuse_qar_logits(
                    outputs["pred_logits"], outputs["v4_quality_logits"], beta
                )
            return orig_pp_forward(self, outputs, *args, **kwargs)

        PostProcess.forward = pp_forward
        setattr(PostProcess, _INSTALLED_ATTR, True)

    print(
        f"Installed {PATCH_ID} with features={validated}, "
        f"fdr_bins={_STATE['fdr_bins']}, qar_beta={_STATE['qar_beta']}",
        flush=True,
    )


def uninstall() -> None:
    """Restore original RF-DETR classes patched by v4."""
    from rfdetr.models.criterion import SetCriterion
    from rfdetr.models.lwdetr import LWDETR, PostProcess

    if getattr(LWDETR, _INSTALLED_ATTR, False):
        originals = getattr(LWDETR, _ORIGINALS_ATTR)
        LWDETR.__init__ = originals["init"]
        LWDETR._load_from_state_dict = originals["load"]
        LWDETR.forward = originals["forward"]
        delattr(LWDETR, _ORIGINALS_ATTR)
        delattr(LWDETR, _INSTALLED_ATTR)

    if getattr(SetCriterion, _INSTALLED_ATTR, False):
        originals = getattr(SetCriterion, _ORIGINALS_ATTR)
        SetCriterion.__init__ = originals["init"]
        SetCriterion.loss_boxes = originals["loss_boxes"]
        delattr(SetCriterion, _ORIGINALS_ATTR)
        delattr(SetCriterion, _INSTALLED_ATTR)

    if getattr(PostProcess, _INSTALLED_ATTR, False):
        PostProcess.forward = getattr(PostProcess, _ORIGINALS_ATTR)
        delattr(PostProcess, _ORIGINALS_ATTR)
        delattr(PostProcess, _INSTALLED_ATTR)


def verify_checkpoint_loaded(core_model: Any, checkpoint_path: str) -> None:
    """Fail loudly if any v4 head tensor is missing, mismatched, or untrained."""
    active = _STATE["features"]
    if not any(active.values()):
        return

    import torch
    from rfdetr.utilities.io import _safe_torch_load

    if not getattr(core_model, "_v4_weights_loaded", False):
        raise RuntimeError(
            f"{checkpoint_path}: v4 quality-refine weights missing or incomplete."
        )

    ckpt = _safe_torch_load(checkpoint_path, trust=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    live = core_model.state_dict()

    prefixes = tuple(
        p
        for flag, p in (("fdr", "v4_fdr_head."), ("dgqp_qar", "v4_quality_head."))
        if active[flag]
    )
    live_keys = {k for k in live if k.startswith(prefixes)}
    ckpt_keys = {k for k in state if k.startswith(prefixes)}
    if live_keys != ckpt_keys:
        raise RuntimeError(
            f"v4 head keys differ: missing={sorted(live_keys - ckpt_keys)[:5]}, "
            f"unexpected={sorted(ckpt_keys - live_keys)[:5]}"
        )
    for key in ckpt_keys:
        if not torch.equal(live[key].detach().cpu().to(state[key].dtype), state[key]):
            raise RuntimeError(f"v4 tensor {key} was not loaded accurately.")
    if active["fdr"]:
        for suffix in ZERO_INIT_SUFFIXES["fdr"]:
            hits = [state[k] for k in ckpt_keys if k.endswith(suffix)]
            if not hits or all(float(t.abs().sum()) == 0.0 for t in hits):
                raise RuntimeError(
                    f"{checkpoint_path}: {suffix} is missing or still all zero."
                )
    print(f"[+] Verified v4 checkpoint tensors ({len(ckpt_keys)} keys).", flush=True)
