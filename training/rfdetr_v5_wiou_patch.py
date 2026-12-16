"""RF-DETR-M v5 modular patch: Wise-IoU v3 synchronized across Matcher & Loss.

Training-only algorithmic improvement with 0% inference overhead (0 extra
parameters, 0 extra GFLOPs, stock RF-DETR-Medium inference graph).

Paper Reference:
- Tong et al., "Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing
  Mechanism" (arXiv:2301.10051, Sec. 2.2 & Sec. 2.4, Eqs. 4-10):
  1. WIoU-v1 (Eqs. 4-5): Distance-attention ``R_WIoU = exp((d^2)/(wg^2+hg^2)^*)``
     with detached enclosing-box diagonal to avoid slow convergence.
  2. WIoU-v3 (Eqs. 9-10): Non-monotonic focusing factor
     ``r = beta / (delta * alpha^(beta - delta))`` with ``beta = L_IoU^* / mean(L_IoU)``
     to down-weight extreme outlier labels (common in manual annotations) and
     focus gradient on ordinary/medium-quality boxes (IoU 0.75-0.90).

Adaptations to RF-DETR-M (``rfdetr==1.11.2``):
- Synchronizes ``HungarianMatcher`` (replacing ``generalized_box_iou`` cost with
  ``-pairwise_wiou_v1_similarity``) and ``SetCriterion.loss_boxes`` (replacing
  ``loss_giou`` with WIoU-v3) so assignment and regression share one geometric
  objective, resolving the mismatch observed in v3 EIoU.
"""

from __future__ import annotations

import inspect
from typing import Any

PATCH_ID = "rfdetr_m_v5_wiou_v1"
FEATURE_NAMES = ("wiou_loss", "wiou_matcher")
DEFAULT_FEATURES: dict[str, bool] = {"wiou_loss": True, "wiou_matcher": True}

DEFAULT_ALPHA = 1.9
DEFAULT_DELTA = 3.0
DEFAULT_MOMENTUM = 0.01

_INSTALLED_ATTR = "_v5_wiou_installed"
_ORIGINALS_ATTR = "_v5_wiou_originals"
_CONFLICT_ATTRS = ("_v3_aspp_eiou_installed", "_v4_qr_installed")

_STATE: dict[str, Any] = {
    "features": dict(DEFAULT_FEATURES),
    "alpha": DEFAULT_ALPHA,
    "delta": DEFAULT_DELTA,
    "momentum": DEFAULT_MOMENTUM,
    "matcher_calls": 0,
}


def validate_features(features: dict[str, bool] | None) -> dict[str, bool]:
    """Validate strict boolean feature flags for v5 ablations."""
    if features is None:
        return dict(DEFAULT_FEATURES)
    if not isinstance(features, dict) or set(features) != set(FEATURE_NAMES):
        raise ValueError(
            f"v5 features must have exact keys {FEATURE_NAMES}, got {features!r}"
        )
    validated: dict[str, bool] = {}
    for name in FEATURE_NAMES:
        val = features[name]
        if type(val) is not bool:
            raise ValueError(f"v5 feature {name!r} must be bool, got {type(val).__name__}")
        validated[name] = val
    return validated


def get_matcher_call_count() -> int:
    """Return number of times patched matcher similarity was invoked."""
    return int(_STATE["matcher_calls"])


def reset_matcher_call_count() -> None:
    """Reset matcher invocation counter."""
    _STATE["matcher_calls"] = 0


def compute_wiou_v3_loss(
    src_boxes_cxcywh: Any,
    target_boxes_cxcywh: Any,
    iou_mean: float = 1.0,
    alpha: float = DEFAULT_ALPHA,
    delta: float = DEFAULT_DELTA,
) -> tuple[Any, float]:
    """Compute per-box Wise-IoU v3 loss in fp32 and return (loss_vec, batch_l_iou_mean)."""
    import torch

    if src_boxes_cxcywh.shape[0] == 0:
        return src_boxes_cxcywh.sum() * 0.0, float(iou_mean)

    s = src_boxes_cxcywh.float()
    t = target_boxes_cxcywh.float()

    s_cx, s_cy, s_w, s_h = s.unbind(-1)
    t_cx, t_cy, t_w, t_h = t.unbind(-1)
    s_w = s_w.clamp(min=1e-4)
    s_h = s_h.clamp(min=1e-4)
    t_w = t_w.clamp(min=1e-4)
    t_h = t_h.clamp(min=1e-4)

    sx1, sy1, sx2, sy2 = s_cx - 0.5 * s_w, s_cy - 0.5 * s_h, s_cx + 0.5 * s_w, s_cy + 0.5 * s_h
    tx1, ty1, tx2, ty2 = t_cx - 0.5 * t_w, t_cy - 0.5 * t_h, t_cx + 0.5 * t_w, t_cy + 0.5 * t_h

    inter_w = (torch.minimum(sx2, tx2) - torch.maximum(sx1, tx1)).clamp(min=0.0)
    inter_h = (torch.minimum(sy2, ty2) - torch.maximum(sy1, ty1)).clamp(min=0.0)
    inter = inter_w * inter_h
    union = (s_w * s_h + t_w * t_h - inter).clamp(min=1e-7)
    iou = (inter / union).clamp(0.0, 1.0)
    l_iou = (1.0 - iou).clamp(0.0, 1.0)

    wg = (torch.maximum(sx2, tx2) - torch.minimum(sx1, tx1)).clamp(min=1e-4)
    hg = (torch.maximum(sy2, ty2) - torch.minimum(sy1, ty1)).clamp(min=1e-4)
    dist_sq = (s_cx - t_cx) ** 2 + (s_cy - t_cy) ** 2
    enclose_sq = (wg**2 + hg**2).detach().clamp(min=1e-7)
    r_wiou = torch.exp((dist_sq / enclose_sq).clamp(0.0, 2.0))
    l_wiou_v1 = r_wiou * l_iou

    beta = (l_iou.detach() / max(float(iou_mean), 1e-4)).clamp(0.0, 10.0)
    r_focus = (beta / (float(delta) * (float(alpha) ** (beta - float(delta))))).clamp(
        0.1, 2.5
    )
    loss = r_focus * l_wiou_v1
    return loss, float(l_iou.detach().mean().item())


def pairwise_wiou_v1_similarity(boxes1_xyxy: Any, boxes2_xyxy: Any) -> Any:
    """Compute (N, M) pairwise WIoU-v1 similarity ``1 - L_WIoUv1`` for HungarianMatcher."""
    import torch

    if boxes1_xyxy.shape[0] == 0 or boxes2_xyxy.shape[0] == 0:
        return boxes1_xyxy.new_zeros((boxes1_xyxy.shape[0], boxes2_xyxy.shape[0]))

    b1 = boxes1_xyxy.float()
    b2 = boxes2_xyxy.float()

    x1_1, y1_1, x2_1, y2_1 = b1.unbind(-1)
    x1_2, y1_2, x2_2, y2_2 = b2.unbind(-1)

    inter_w = (torch.minimum(x2_1[:, None], x2_2[None, :]) - torch.maximum(x1_1[:, None], x1_2[None, :])).clamp(min=0.0)
    inter_h = (torch.minimum(y2_1[:, None], y2_2[None, :]) - torch.maximum(y1_1[:, None], y1_2[None, :])).clamp(min=0.0)
    inter = inter_w * inter_h

    area1 = (x2_1 - x1_1).clamp(min=0.0) * (y2_1 - y1_1).clamp(min=0.0)
    area2 = (x2_2 - x1_2).clamp(min=0.0) * (y2_2 - y1_2).clamp(min=0.0)
    union = (area1[:, None] + area2[None, :] - inter).clamp(min=1e-7)
    iou = (inter / union).clamp(0.0, 1.0)

    cx1 = 0.5 * (x1_1 + x2_1)
    cy1 = 0.5 * (y1_1 + y2_1)
    cx2 = 0.5 * (x1_2 + x2_2)
    cy2 = 0.5 * (y1_2 + y2_2)
    dist_sq = (cx1[:, None] - cx2[None, :]) ** 2 + (cy1[:, None] - cy2[None, :]) ** 2

    wg = (torch.maximum(x2_1[:, None], x2_2[None, :]) - torch.minimum(x1_1[:, None], x1_2[None, :])).clamp(min=1e-4)
    hg = (torch.maximum(y2_1[:, None], y2_2[None, :]) - torch.minimum(y1_1[:, None], y1_2[None, :])).clamp(min=1e-4)
    enclose_sq = (wg**2 + hg**2).detach().clamp(min=1e-7)
    r_wiou = torch.exp((dist_sq / enclose_sq).clamp(0.0, 2.0))

    sim = 1.0 - r_wiou * (1.0 - iou)
    return sim.to(dtype=boxes1_xyxy.dtype)


def install(
    features: dict[str, bool] | None = None,
    alpha: float = DEFAULT_ALPHA,
    delta: float = DEFAULT_DELTA,
    momentum: float = DEFAULT_MOMENTUM,
) -> None:
    """Install v5 Wise-IoU v3 hooks idempotently onto SetCriterion and HungarianMatcher."""
    from rfdetr.models import matcher as matcher_mod
    from rfdetr.models.backbone.backbone import Backbone
    from rfdetr.models.criterion import SetCriterion
    from rfdetr.models.lwdetr import LWDETR

    for cls in (Backbone, LWDETR):
        for attr in _CONFLICT_ATTRS:
            if getattr(cls, attr, False):
                raise RuntimeError(
                    f"Conflicting patch marker {attr} is active; uninstall it before installing v5."
                )

    validated = validate_features(features)
    _STATE.update(
        {
            "features": validated,
            "alpha": float(alpha),
            "delta": float(delta),
            "momentum": float(momentum),
            "matcher_calls": 0,
        }
    )

    if not any(validated.values()):
        uninstall()
        print(f"Installed {PATCH_ID} (all features off: stock graph).", flush=True)
        return

    if validated["wiou_loss"] and not getattr(SetCriterion, _INSTALLED_ATTR, False):
        orig_loss_boxes = SetCriterion.loss_boxes
        setattr(SetCriterion, _ORIGINALS_ATTR, orig_loss_boxes)
        orig_sig = inspect.signature(orig_loss_boxes)

        def wiou_loss_boxes(self: Any, *args: Any, **kwargs: Any) -> Any:
            losses = orig_loss_boxes(self, *args, **kwargs)
            if not _STATE["features"]["wiou_loss"]:
                return losses

            bound = orig_sig.bind(self, *args, **kwargs)
            bound.apply_defaults()
            outputs = bound.arguments["outputs"]
            targets = bound.arguments["targets"]
            indices = bound.arguments["indices"]
            num_boxes = bound.arguments.get("num_boxes")

            import torch

            idx = self._get_src_permutation_idx(indices)
            src_boxes = outputs["pred_boxes"][idx]
            target_boxes = torch.cat(
                [t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0
            )
            iou_mean = float(getattr(self, "_v5_iou_mean", 1.0))
            wiou_vec, batch_l_iou_mean = compute_wiou_v3_loss(
                src_boxes,
                target_boxes,
                iou_mean=iou_mean,
                alpha=_STATE["alpha"],
                delta=_STATE["delta"],
            )
            if self.training and src_boxes.shape[0] > 0:
                m = float(_STATE["momentum"])
                self._v5_iou_mean = (1.0 - m) * iou_mean + m * batch_l_iou_mean

            denom = num_boxes if num_boxes is not None else max(1, target_boxes.shape[0])
            losses["loss_giou"] = wiou_vec.sum() / denom
            return losses

        SetCriterion.loss_boxes = wiou_loss_boxes
        setattr(SetCriterion, _INSTALLED_ATTR, True)

    if validated["wiou_matcher"] and not getattr(matcher_mod, _INSTALLED_ATTR, False):
        orig_giou = matcher_mod.generalized_box_iou
        setattr(matcher_mod, _ORIGINALS_ATTR, orig_giou)

        def wiou_matcher_giou(boxes1: Any, boxes2: Any) -> Any:
            _STATE["matcher_calls"] = int(_STATE["matcher_calls"]) + 1
            return pairwise_wiou_v1_similarity(boxes1, boxes2)

        matcher_mod.generalized_box_iou = wiou_matcher_giou
        setattr(matcher_mod, _INSTALLED_ATTR, True)

    print(
        f"Installed {PATCH_ID} with features={validated}, "
        f"alpha={_STATE['alpha']}, delta={_STATE['delta']}, momentum={_STATE['momentum']}",
        flush=True,
    )


def uninstall() -> None:
    """Restore original SetCriterion and matcher functions patched by v5."""
    from rfdetr.models import matcher as matcher_mod
    from rfdetr.models.criterion import SetCriterion

    if getattr(SetCriterion, _INSTALLED_ATTR, False):
        SetCriterion.loss_boxes = getattr(SetCriterion, _ORIGINALS_ATTR)
        delattr(SetCriterion, _ORIGINALS_ATTR)
        delattr(SetCriterion, _INSTALLED_ATTR)

    if getattr(matcher_mod, _INSTALLED_ATTR, False):
        matcher_mod.generalized_box_iou = getattr(matcher_mod, _ORIGINALS_ATTR)
        delattr(matcher_mod, _ORIGINALS_ATTR)
        delattr(matcher_mod, _INSTALLED_ATTR)
