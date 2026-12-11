"""RF-DETR-M v3 architecture & loss patch: Post-Projector Lightweight ASPP + EIoU.

Single source of truth shared by ``training/train_improve_v3.py`` and
``evaluation/common_evaluate.py`` so the trained and evaluated graphs cannot drift.

References
----------
* ASPP - Liu et al., LD-DETR, Remote Sens. 2026, 18, 3486 (DOI: 10.3390/rs18203486),
  Sec. 2.2 / Eq. (2): five-branch spatial pyramid (1x1, 3x3 atrous with dilation rates,
  global average pooling) fused by 1x1 projection.
* EIoU - Hu et al., Lightweight Real-Time Debris Flow RF-DETR, Electronics 2026, 15, 2982
  (DOI: 10.3390/electronics15142982), Sec. 3.3 / Eq. (3):
  L_EIoU = 1 - IoU + rho^2(b, b_gt)/(w_c^2 + h_c^2) + rho^2(w, w_gt)/w_c^2 + rho^2(h, h_gt)/h_c^2.

Adaptations to RF-DETR-M (rfdetr==1.11.2, 640x640)
--------------------------------------------------
* RF-DETR-M outputs a single P4 projector level (stride 16, 40x40 at 640x640, 256 ch).
  Instead of attaching ASPP before the projector on raw DINOv2 taps, LightweightASPP is
  inserted *after* ``self.projector`` with zero-initialized output projection so step 0
  equals the pretrained RF-DETR-M baseline exactly (~0.51M params).
* Configurable ``aspp_dilations`` (default ``(3, 6, 12)`` for 40x40 multi-scale coverage;
  ``(6, 12, 18)`` also supported for direct comparison).
* GroupNorm + SiLU is used instead of BatchNorm for batch-16 / bf16 stability.
* EIoU replaces ``loss_giou`` inside ``SetCriterion.loss_boxes`` (keeping the ``loss_giou``
  dict key so all RF-DETR weight_dict coefficients apply with zero orphan keys and zero
  inference overhead).

This module is importable without torch: ``torch`` is imported lazily inside functions.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Dict, Iterable, Optional, Tuple

PATCH_ID = "rfdetr_m_v3_aspp_eiou_v1"
FEATURE_NAMES = ("aspp", "eiou")
DEFAULT_FEATURES: Dict[str, bool] = {"aspp": True, "eiou": True}
DEFAULT_ASPP_DILATIONS: Tuple[int, int, int] = (3, 6, 12)
DEFAULT_ASPP_MID_CHANNELS = 64
ZERO_INIT_SUFFIXES = {"aspp": ("aspp.out_proj.weight",)}

_BACKBONE_ORIGINALS_ATTR = "_v3_backbone_originals"
_BACKBONE_INSTALLED_ATTR = "_v3_backbone_installed"
_CRITERION_ORIGINALS_ATTR = "_v3_criterion_originals"
_CRITERION_INSTALLED_ATTR = "_v3_criterion_installed"
_OTHER_FAMILY_MARKERS = (
    ("Backbone", "_research_neck_installed"),
    ("LWDETR", "_dq_installed"),
)

_STATE: Dict[str, Any] = {
    "features": dict(DEFAULT_FEATURES),
    "aspp_dilations": DEFAULT_ASPP_DILATIONS,
    "aspp_mid_channels": DEFAULT_ASPP_MID_CHANNELS,
}


def validate_features(features: Optional[Dict[str, bool]] = None) -> Dict[str, bool]:
    if features is None:
        return dict(DEFAULT_FEATURES)
    if (
        not isinstance(features, dict)
        or set(features) != set(FEATURE_NAMES)
        or any(type(v) is not bool for v in features.values())
    ):
        raise ValueError(
            f"features must contain boolean values for exactly {FEATURE_NAMES}"
        )
    return dict(features)


def validate_aspp_dilations(
    dilations: Optional[Iterable[int]] = None,
) -> Tuple[int, int, int]:
    if dilations is None:
        return DEFAULT_ASPP_DILATIONS
    if isinstance(dilations, (str, bytes)):
        raise ValueError("aspp_dilations must be a sequence of 3 positive integers.")
    values = tuple(dilations)
    if len(values) != 3 or any(type(d) is not int or d <= 0 for d in values):
        raise ValueError(
            f"aspp_dilations must be exactly 3 positive integers, got {values!r}"
        )
    return values  # type: ignore[return-value]


def _group_norm(channels: int):
    from torch import nn

    return nn.GroupNorm(math.gcd(32, channels), channels)


def build_neck(
    channels: int = 256,
    features: Optional[Dict[str, bool]] = None,
    aspp_dilations: Optional[Iterable[int]] = None,
    aspp_mid_channels: int = DEFAULT_ASPP_MID_CHANNELS,
):
    """Build the post-projector research neck on CPU/GPU (unit-testable without rfdetr)."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    validated = validate_features(features)
    dilations = validate_aspp_dilations(aspp_dilations)
    mid = int(aspp_mid_channels)
    if mid <= 0:
        raise ValueError(f"aspp_mid_channels must be > 0, got {mid}")

    class LightweightASPP(nn.Module):
        def __init__(self, c: int, mid_ch: int, rates: Tuple[int, int, int]):
            super().__init__()
            self.branch1 = nn.Sequential(
                nn.Conv2d(c, mid_ch, kernel_size=1, bias=False),
                _group_norm(mid_ch),
                nn.SiLU(inplace=True),
            )
            self.atrous_branches = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(
                            c,
                            mid_ch,
                            kernel_size=3,
                            padding=rate,
                            dilation=rate,
                            bias=False,
                        ),
                        _group_norm(mid_ch),
                        nn.SiLU(inplace=True),
                    )
                    for rate in rates
                ]
            )
            self.pool_conv = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(c, mid_ch, kernel_size=1, bias=False),
                nn.SiLU(inplace=True),
            )
            self.fuse = nn.Sequential(
                nn.Conv2d(mid_ch * 5, mid_ch, kernel_size=1, bias=False),
                _group_norm(mid_ch),
                nn.SiLU(inplace=True),
            )
            self.out_proj = nn.Conv2d(mid_ch, c, kernel_size=1)
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, w = x.shape[-2:]
            feats = [self.branch1(x)]
            for branch in self.atrous_branches:
                feats.append(branch(x))
            pooled = F.interpolate(
                self.pool_conv(x), size=(h, w), mode="bilinear", align_corners=False
            )
            feats.append(pooled)
            fused = self.fuse(torch.cat(feats, dim=1))
            return x + self.out_proj(fused)

    class ResearchNeck(nn.Module):
        def __init__(self, c: int):
            super().__init__()
            if validated["aspp"]:
                self.aspp = LightweightASPP(c, mid, dilations)

        def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
            if not validated["aspp"]:
                return feats
            return [self.aspp(f) for f in feats]

    return ResearchNeck(channels)


def compute_eiou_loss(
    src_boxes,
    target_boxes,
    eps: float = 1e-6,
):
    """Compute per-box EIoU loss for aligned ``cxcywh`` boxes ``(N, 4)``.

    Uses fp32 internally for numerical stability under bf16 AMP.
    """
    import torch

    if src_boxes.numel() == 0:
        return src_boxes.sum() * 0.0

    b1 = src_boxes.float()
    b2 = target_boxes.float()

    cx1, cy1, w1, h1 = b1.unbind(-1)
    cx2, cy2, w2, h2 = b2.unbind(-1)
    w1 = w1.clamp(min=eps)
    h1 = h1.clamp(min=eps)
    w2 = w2.clamp(min=eps)
    h2 = h2.clamp(min=eps)

    x1_1, y1_1 = cx1 - 0.5 * w1, cy1 - 0.5 * h1
    x2_1, y2_1 = cx1 + 0.5 * w1, cy1 + 0.5 * h1
    x1_2, y1_2 = cx2 - 0.5 * w2, cy2 - 0.5 * h2
    x2_2, y2_2 = cx2 + 0.5 * w2, cy2 + 0.5 * h2

    inter_w = (torch.minimum(x2_1, x2_2) - torch.maximum(x1_1, x1_2)).clamp(min=0.0)
    inter_h = (torch.minimum(y2_1, y2_2) - torch.maximum(y1_1, y1_2)).clamp(min=0.0)
    inter = inter_w * inter_h

    area1 = w1 * h1
    area2 = w2 * h2
    union = (area1 + area2 - inter).clamp(min=eps)
    iou = inter / union

    enclose_x1 = torch.minimum(x1_1, x1_2)
    enclose_y1 = torch.minimum(y1_1, y1_2)
    enclose_x2 = torch.maximum(x2_1, x2_2)
    enclose_y2 = torch.maximum(y2_1, y2_2)
    c_w = (enclose_x2 - enclose_x1).clamp(min=eps)
    c_h = (enclose_y2 - enclose_y1).clamp(min=eps)
    c_w2 = c_w * c_w
    c_h2 = c_h * c_h

    rho2_center = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2
    rho2_w = (w1 - w2) ** 2
    rho2_h = (h1 - h2) ** 2

    loss = (
        1.0
        - iou
        + rho2_center / (c_w2 + c_h2 + eps)
        + rho2_w / (c_w2 + eps)
        + rho2_h / (c_h2 + eps)
    )
    return loss.to(src_boxes.dtype)


def _classes() -> Dict[str, Any]:
    from rfdetr.models.backbone.backbone import Backbone
    from rfdetr.models.criterion import SetCriterion
    from rfdetr.models.lwdetr import LWDETR

    return {"Backbone": Backbone, "SetCriterion": SetCriterion, "LWDETR": LWDETR}


def uninstall() -> None:
    """Restore any Backbone / SetCriterion methods patched by v3."""
    classes = _classes()
    Backbone = classes["Backbone"]
    SetCriterion = classes["SetCriterion"]

    bb_originals = getattr(Backbone, _BACKBONE_ORIGINALS_ATTR, None)
    if bb_originals is not None:
        for attr, fn in bb_originals.items():
            setattr(Backbone, attr, fn)
        delattr(Backbone, _BACKBONE_ORIGINALS_ATTR)
    setattr(Backbone, _BACKBONE_INSTALLED_ATTR, False)

    crit_originals = getattr(SetCriterion, _CRITERION_ORIGINALS_ATTR, None)
    if crit_originals is not None:
        for attr, fn in crit_originals.items():
            setattr(SetCriterion, attr, fn)
        delattr(SetCriterion, _CRITERION_ORIGINALS_ATTR)
    setattr(SetCriterion, _CRITERION_INSTALLED_ATTR, False)


def install(
    features: Optional[Dict[str, bool]] = None,
    aspp_dilations: Optional[Iterable[int]] = None,
    aspp_mid_channels: int = DEFAULT_ASPP_MID_CHANNELS,
) -> None:
    """Install v3 patches idempotently. Call BEFORE constructing RFDETRMedium."""
    import torch
    from rfdetr.utilities.tensors import NestedTensor

    validated = validate_features(features)
    dilations = validate_aspp_dilations(aspp_dilations)
    mid = int(aspp_mid_channels)

    classes = _classes()
    for cls_name, marker in _OTHER_FAMILY_MARKERS:
        if getattr(classes[cls_name], marker, False):
            raise RuntimeError(
                f"Another RF-DETR patch family is installed ({cls_name}.{marker}); "
                "uninstall it first."
            )

    uninstall()
    _STATE["features"] = validated
    _STATE["aspp_dilations"] = dilations
    _STATE["aspp_mid_channels"] = mid

    if not any(validated.values()):
        print(f"{PATCH_ID}: all features off -> unmodified RF-DETR-M", flush=True)
        return

    Backbone = classes["Backbone"]
    SetCriterion = classes["SetCriterion"]

    if validated["aspp"]:
        bb_originals = {
            attr: getattr(Backbone, attr)
            for attr in ("__init__", "_load_from_state_dict", "forward", "forward_export")
        }
        setattr(Backbone, _BACKBONE_ORIGINALS_ATTR, bb_originals)
        orig_init = bb_originals["__init__"]
        orig_load = bb_originals["_load_from_state_dict"]

        def backbone_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            out_ch = getattr(self, "num_channels", None)
            if isinstance(out_ch, (list, tuple)):
                out_ch = out_ch[-1]
            if not isinstance(out_ch, int):
                out_ch = int(kwargs.get("out_channels", 256))
            self.feature_neck = build_neck(
                channels=out_ch,
                features=validated,
                aspp_dilations=dilations,
                aspp_mid_channels=mid,
            )

        def backbone_load(
            self,
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        ):
            neck_prefix = prefix + "feature_neck."
            expected = {neck_prefix + k for k in self.feature_neck.state_dict()}
            present = {k for k in state_dict if k.startswith(neck_prefix)}
            self._research_weights_loaded = present == expected
            if not present:
                for k, v in self.feature_neck.state_dict().items():
                    state_dict[neck_prefix + k] = v.detach().clone()
            return orig_load(
                self,
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )

        def backbone_forward(self, tensor_list):
            raw = self.encoder(tensor_list.tensors)
            feats = self.feature_neck(self.projector(raw))
            no_padding = tensor_list.no_padding
            out = [
                NestedTensor(f, self._level_mask(tensor_list, f), no_padding)
                for f in feats
            ]
            cross = None
            if getattr(self, "cross_attn_projector", None) is not None:
                cross = [
                    NestedTensor(f, self._level_mask(tensor_list, f), no_padding)
                    for f in self.cross_attn_projector(raw)
                ]
            return out, cross

        def backbone_forward_export(self, tensors):
            raw = self.encoder(tensors)
            feats = self.feature_neck(self.projector(raw))
            masks = [
                torch.zeros(
                    (f.shape[0], *f.shape[-2:]), dtype=torch.bool, device=f.device
                )
                for f in feats
            ]
            cross = (
                list(self.cross_attn_projector(raw))
                if getattr(self, "cross_attn_projector", None) is not None
                else None
            )
            return feats, masks, cross

        Backbone.__init__ = backbone_init
        Backbone._load_from_state_dict = backbone_load
        Backbone.forward = backbone_forward
        Backbone.forward_export = backbone_forward_export
        setattr(Backbone, _BACKBONE_INSTALLED_ATTR, True)

    if validated["eiou"]:
        crit_originals = {"loss_boxes": SetCriterion.loss_boxes}
        setattr(SetCriterion, _CRITERION_ORIGINALS_ATTR, crit_originals)
        orig_loss_boxes = crit_originals["loss_boxes"]
        orig_sig = inspect.signature(orig_loss_boxes)

        def criterion_loss_boxes(self, *args, **kwargs):
            losses = orig_loss_boxes(self, *args, **kwargs)
            if "loss_giou" in losses:
                bound = orig_sig.bind(self, *args, **kwargs)
                bound.apply_defaults()
                outputs = bound.arguments["outputs"]
                targets = bound.arguments["targets"]
                indices = bound.arguments["indices"]
                num_boxes = bound.arguments.get("num_boxes")
                if len(targets) > 0:
                    idx = self._get_src_permutation_idx(indices)
                    src_boxes = outputs["pred_boxes"][idx]
                    target_boxes = torch.cat(
                        [t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0
                    )
                    denom = (
                        num_boxes
                        if num_boxes is not None
                        else max(1, target_boxes.shape[0])
                    )
                    losses["loss_giou"] = (
                        compute_eiou_loss(src_boxes, target_boxes).sum() / denom
                    )
            return losses

        SetCriterion.loss_boxes = criterion_loss_boxes
        setattr(SetCriterion, _CRITERION_INSTALLED_ATTR, True)

    print(
        f"Installed {PATCH_ID} with features={validated}, "
        f"aspp_dilations={dilations}, aspp_mid_channels={mid}",
        flush=True,
    )


def verify_checkpoint_loaded(core_model: Any, checkpoint_path: str) -> None:
    """Fail loudly if any v3 research neck tensor is missing, mismatched, or untrained."""
    if not _STATE["features"].get("aspp", False):
        return

    import torch
    from rfdetr.utilities.io import _safe_torch_load

    backbone = getattr(core_model, "backbone", None)
    if not backbone or not getattr(backbone[0], "_research_weights_loaded", False):
        raise RuntimeError(
            f"{checkpoint_path}: v3 feature_neck weights missing or incomplete."
        )

    ckpt = _safe_torch_load(checkpoint_path, trust=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    live = core_model.state_dict()

    live_keys = {k for k in live if ".feature_neck." in k}
    ckpt_keys = {k for k in state if ".feature_neck." in k}
    if live_keys != ckpt_keys:
        raise RuntimeError(
            f"v3 feature_neck keys differ: missing={sorted(live_keys - ckpt_keys)[:5]}, "
            f"unexpected={sorted(ckpt_keys - live_keys)[:5]}"
        )
    for key in ckpt_keys:
        if not torch.equal(live[key].detach().cpu().to(state[key].dtype), state[key]):
            raise RuntimeError(f"v3 research tensor {key} was not loaded accurately.")
    for suffix in ZERO_INIT_SUFFIXES["aspp"]:
        hits = [state[k] for k in ckpt_keys if k.endswith(suffix)]
        if not hits or all(float(t.abs().sum()) == 0.0 for t in hits):
            raise RuntimeError(
                f"{checkpoint_path}: {suffix} is missing or still all zero."
            )
    print(f"[+] Verified v3 checkpoint tensors ({len(ckpt_keys)} keys).", flush=True)
