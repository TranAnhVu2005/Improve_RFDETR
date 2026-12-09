"""RF-DETR v2 training with paper-based DQCD, AFPN, EGM, ASPP and MFA.

Integration notes:
* DQCD reuses the v1 implementation's explicitly documented fixed-temperature
  DAFD-off branch (tau=0.15).
* AFPN/EGM are adapted to the four same-resolution DINOv2 feature taps exposed
  by RF-DETR 1.11.2. The ordered taps serve as semantic levels; the existing
  RF-DETR projector remains responsible for spatial pyramid construction.
* ASPP is an explicit detection adaptation of the LD-DETR segmentation-head
  ASPP: it is applied to the AFPN P3 feature before RF-DETR's projector.
* MFA is applied after the projector to each feature tensor before the encoder.

The adaptation points above are recorded in config/rfdetr_improve_v2.yaml and
must not be described as exact reproduction of the papers' original datasets.
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from types import MethodType
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "config" / "rfdetr_improve_v2.yaml"
)


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel: int,
                 *, dilation: int = 1, groups: int = 1) -> None:
        padding = dilation * (kernel - 1) // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel, padding=padding,
                      dilation=dilation, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class AdaptiveSpatialFusion(nn.Module):
    """Per-location softmax fusion used by AFPN's progressive stages."""

    def __init__(self, channels: int, levels: int) -> None:
        super().__init__()
        compressed = 8
        self.weight_features = nn.ModuleList(
            ConvBNReLU(channels, compressed, 1) for _ in range(levels)
        )
        self.weight_logits = nn.Conv2d(compressed * levels, levels, 1)
        self.refine = ConvBNReLU(channels, channels, 3)

    def forward(self, *features: torch.Tensor) -> torch.Tensor:
        target_size = features[0].shape[-2:]
        aligned = [
            feature if feature.shape[-2:] == target_size else
            F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            for feature in features
        ]
        logits = self.weight_logits(torch.cat(
            [module(feature) for module, feature in zip(self.weight_features, aligned)], dim=1
        ))
        weights = logits.softmax(dim=1)
        fused = sum(feature * weights[:, i:i + 1] for i, feature in enumerate(aligned))
        return self.refine(fused)


class AsymptoticFeaturePyramid(nn.Module):
    """Progressively fuse four ViT taps with adaptive spatial fusion.

    RF-DETR's ViT taps share a spatial grid, unlike the CNN C2-C5 inputs in
    Bridge-RF-DETR. This is therefore the documented semantic-level adaptation.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.reduce = nn.ModuleList(nn.Conv2d(channels, channels, 1) for _ in range(4))
        self.pre = nn.ModuleList(ConvBNReLU(channels, channels, 1) for _ in range(4))
        self.fuse23 = AdaptiveSpatialFusion(channels, 2)
        self.fuse234 = AdaptiveSpatialFusion(channels, 3)
        self.fuse2345 = AdaptiveSpatialFusion(channels, 4)
        self.refine = nn.ModuleList(ConvBNReLU(channels, channels, 3) for _ in range(4))

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        if len(features) != 4 or any(feature.ndim != 4 for feature in features):
            raise RuntimeError(
                "AFPN requires exactly four [B,C,H,W] DINOv2 feature taps; "
                f"received {len(features)} taps. Check model.out_feature_indexes."
            )
        levels = [block(proj(feature)) for proj, block, feature in
                  zip(self.reduce, self.pre, features)]
        # Stage I: C2-C3, with an aligned output for each semantic level.
        p2_s1 = self.fuse23(levels[0], levels[1])
        p3_s1 = self.fuse23(levels[1], levels[0])
        # Stage II: progressively add C4 to the stage-I representations.
        p2_s2 = self.fuse234(p2_s1, p3_s1, levels[2])
        p3_s2 = self.fuse234(p3_s1, p2_s1, levels[2])
        p4_s2 = self.fuse234(levels[2], p3_s1, p2_s1)
        # Stage III: add deepest C5 and retain four outputs for the RF-DETR
        # projector's established input contract.
        outputs = [
            self.fuse2345(p2_s2, p3_s2, p4_s2, levels[3]),
            self.fuse2345(p3_s2, p2_s2, p4_s2, levels[3]),
            self.fuse2345(p4_s2, p3_s2, p2_s2, levels[3]),
            self.fuse2345(levels[3], p4_s2, p3_s2, p2_s2),
        ]
        return [refine(feature) for refine, feature in zip(self.refine, outputs)]


class AtrousSpatialPyramid(nn.Module):
    """Five-branch LD-DETR ASPP adapted to the detection feature stream."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.branches = nn.ModuleList([
            ConvBNReLU(channels, channels, 1),
            ConvBNReLU(channels, channels, 3, dilation=6),
            ConvBNReLU(channels, channels, 3, dilation=12),
            ConvBNReLU(channels, channels, 3, dilation=18),
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                ConvBNReLU(channels, channels, 1),
            ),
        ])
        self.project = ConvBNReLU(channels * 5, channels, 1)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        pooled = self.branches[4](feature)
        pooled = F.interpolate(pooled, size=feature.shape[-2:], mode="bilinear",
                               align_corners=False)
        return self.project(torch.cat(
            [self.branches[i](feature) for i in range(4)] + [pooled], dim=1
        ))


class EdgeGuidance(nn.Module):
    """Bridge-RF-DETR edge branch plus one feature-guidance injection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.edge_fusion = ConvBNReLU(channels * 3, channels, 3)
        self.edge_predictor = nn.Conv2d(channels, 1, 1)
        self.edge_to_feature = nn.Conv2d(1, channels, 1)
        self.depthwise = ConvBNReLU(channels * 2, channels * 2, 3,
                                    groups=channels * 2)
        self.pointwise = nn.Conv2d(channels * 2, channels, 1)
        self.last_edge_logits: torch.Tensor | None = None

    def forward(self, p2: torch.Tensor, p3: torch.Tensor,
                p4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        size = p3.shape[-2:]
        p2 = F.interpolate(p2, size=size, mode="bilinear", align_corners=False)
        p4 = F.interpolate(p4, size=size, mode="bilinear", align_corners=False)
        edge_feature = self.edge_fusion(torch.cat((p2, p3, p4), dim=1))
        edge_logits = self.edge_predictor(edge_feature)
        guidance = self.edge_to_feature(edge_logits.sigmoid())
        merged = torch.cat((p3, guidance), dim=1)
        enhanced = p3 + self.pointwise(self.depthwise(merged))
        self.last_edge_logits = edge_logits
        return enhanced, edge_logits


class MultiScaleFrequencyAwareAttention(nn.Module):
    """FMARS MFA's spatial multi-scale and low/high-pass construction."""

    def __init__(self, channels: int, scales: list[int], dropout: float = 0.15,
                 freq_alpha: float = 0.75, residual_init: float = 1e-3) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            ConvBNReLU(channels, channels, 2 * scale + 3) for scale in scales
        )
        self.freq_alpha = nn.Parameter(torch.tensor(float(freq_alpha)))
        self.gate = nn.Conv2d(channels, 1, 1)
        self.dropout = nn.Dropout2d(dropout)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_init)))

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        multi_scale = sum(branch(feature) for branch in self.branches) / len(self.branches)
        low = F.avg_pool2d(multi_scale, kernel_size=3, stride=1, padding=1)
        frequency = low + self.freq_alpha * (multi_scale - low)
        gated = frequency * self.gate(frequency).sigmoid()
        return feature + self.residual_scale * self.dropout(gated)


def _find_backbone(model: nn.Module) -> nn.Module:
    candidates = getattr(model, "backbone", None)
    if isinstance(candidates, (nn.ModuleList, nn.Sequential)) and len(candidates):
        backbone = candidates[0]
    elif isinstance(candidates, nn.Module):
        backbone = candidates
    else:
        raise RuntimeError("RF-DETR 1.11.2 model.backbone layout is unsupported.")
    if not isinstance(getattr(backbone, "encoder", None), nn.Module) or not isinstance(
        getattr(backbone, "projector", None), nn.Module
    ):
        raise RuntimeError("RF-DETR backbone must expose encoder and projector modules.")
    return backbone


def _attach_features(model: nn.Module, options: dict[str, Any]) -> None:
    backbone = _find_backbone(model)
    encoder = backbone.encoder
    options = dict(options)
    need_taps = any(options[name] for name in ("afpn", "aspp", "egm"))
    if need_taps:
        channels_raw = getattr(encoder, "_out_feature_channels", None)
        if not isinstance(channels_raw, (list, tuple)) or len(channels_raw) != 4:
            raise RuntimeError(
                "AFPN/ASPP/EGM require four DINOv2 taps; encoder did not expose four channels."
            )
        channels = int(channels_raw[-1])
        if any(int(channel) != channels for channel in channels_raw):
            raise RuntimeError("This RF-DETR ViT adaptation requires equal tap widths.")
        if options["afpn"]:
            backbone.add_module("improve_v2_afpn", AsymptoticFeaturePyramid(channels))
        if options["egm"]:
            backbone.add_module("improve_v2_egm", EdgeGuidance(channels))
        if options["aspp"]:
            backbone.add_module("improve_v2_aspp", AtrousSpatialPyramid(channels))

    if options["mfa"]:
        projector_out = int(
            backbone.projector.stages[0][0].cv2.conv.out_channels
        )
        backbone.add_module(
            "improve_v2_mfa",
            MultiScaleFrequencyAwareAttention(
                projector_out,
                scales=[int(value) for value in options["mfa_scales"]],
                dropout=float(options["mfa_dropout"]),
                freq_alpha=float(options["mfa_freq_alpha"]),
                residual_init=float(options["mfa_residual_init"]),
            ),
        )
    backbone.improve_v2_options = options
    backbone.improve_v2_images = None

    if need_taps:
        def feature_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if not isinstance(output, (list, tuple)) or len(output) != 4:
                raise RuntimeError("AFPN/ASPP/EGM expected four DINOv2 feature tensors.")
            levels = list(output)
            if options["afpn"]:
                levels = backbone.improve_v2_afpn(levels)
            if options["aspp"]:
                levels[1] = backbone.improve_v2_aspp(levels[1])
            if options["egm"]:
                p3, edge_logits = backbone.improve_v2_egm(
                    levels[0], levels[1], levels[2]
                )
                levels[1] = p3
                backbone.improve_v2_edge_logits = edge_logits
            return levels

        encoder.register_forward_hook(feature_hook)

    if options["mfa"]:
        def projector_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if not isinstance(output, (list, tuple)):
                raise RuntimeError("RF-DETR projector must return a list of feature maps.")
            return [backbone.improve_v2_mfa(feature) for feature in output]

        backbone.projector.register_forward_hook(projector_hook)

    if options["egm"]:
        original_forward = model.forward

        def forward_with_v2(self: nn.Module, samples: Any, *args: Any,
                            **kwargs: Any) -> Any:
            backbone.improve_v2_images = getattr(samples, "tensors", samples)
            result = original_forward(samples, *args, **kwargs)
            edge_logits = getattr(backbone, "improve_v2_edge_logits", None)
            if not isinstance(result, dict) or not isinstance(edge_logits, torch.Tensor):
                raise RuntimeError("RF-DETR v2 edge branch output was not produced.")
            result["improve_v2_edge_logits"] = edge_logits
            return result

        model.forward = MethodType(forward_with_v2, model)


def _make_edge_targets(images: torch.Tensor,
                       targets: list[dict[str, torch.Tensor]],
                       output_size: tuple[int, int]) -> torch.Tensor:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("EGM pseudo-edge supervision requires OpenCV.") from exc
    mean = images.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
    std = images.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
    rgb = ((images * std + mean).clamp(0, 1) * 255).byte().cpu().permute(0, 2, 3, 1).numpy()
    edge_maps = []
    height, width = images.shape[-2:]
    for image, target in zip(rgb, targets):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(smooth, 50, 150)
        allowed = torch.zeros((height, width), dtype=torch.bool)
        boxes = target["boxes"].detach().cpu()
        for box in boxes:
            cx, cy, bw, bh = box.tolist()
            x1 = max(0, min(width, math.floor((cx - bw / 2) * width)))
            y1 = max(0, min(height, math.floor((cy - bh / 2) * height)))
            x2 = max(0, min(width, math.ceil((cx + bw / 2) * width)))
            y2 = max(0, min(height, math.ceil((cy + bh / 2) * height)))
            allowed[y1:y2, x1:x2] = True
        edge = torch.from_numpy(edges > 0) & allowed
        edge_maps.append(edge.float()[None, None])
    maps = torch.cat(edge_maps, dim=0).to(device=images.device)
    return F.interpolate(maps, size=output_size, mode="nearest")


def _install(config: dict[str, Any]) -> None:
    """Install feature hooks alongside v1's verified DQCD criterion hooks."""
    from train_model import train_improve_v1 as v1

    module_model = importlib.import_module("rfdetr.training.module_model")
    if getattr(module_model, "_improve_v2_installed", False):
        module_model._improve_v2_config = config
        return

    original_attach = v1._attach_builder_hooks

    def attach_v2(options: Any, weights: dict[str, float]) -> None:
        original_attach(options, weights)
        current_model_builder = module_model.build_model_from_config
        current_criterion_builder = module_model.build_criterion_from_config

        def model_builder(model_config: Any, train_config: Any) -> nn.Module:
            model = current_model_builder(model_config, train_config)
            _attach_features(model, config["improvements"])
            module_model._improve_v2_backbone = _find_backbone(model)
            return model

        def criterion_builder(model_config: Any, train_config: Any) -> tuple[Any, Any]:
            criterion, postprocess = current_criterion_builder(model_config, train_config)
            if not config["improvements"]["egm"]:
                return criterion, postprocess
            criterion.weight_dict["loss_egm"] = float(config["improvements"]["egm_weight"])
            previous_forward = criterion.forward

            def criterion_forward(self: nn.Module, outputs: dict[str, Any],
                                  targets: list[dict[str, torch.Tensor]],
                                  *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
                losses = previous_forward(outputs, targets, *args, **kwargs)
                edge_logits = outputs.get("improve_v2_edge_logits")
                backbone = getattr(module_model, "_improve_v2_backbone", None)
                images = getattr(backbone, "improve_v2_images", None)
                if not isinstance(edge_logits, torch.Tensor):
                    raise RuntimeError("EGM edge logits are missing from model outputs.")
                # Model input is carried on the criterion by the model forward hook below.
                if not isinstance(images, torch.Tensor):
                    raise RuntimeError("EGM input images were not retained for target creation.")
                edge_targets = _make_edge_targets(images, targets, edge_logits.shape[-2:])
                losses["loss_egm"] = F.binary_cross_entropy_with_logits(edge_logits, edge_targets)
                return losses

            criterion.forward = MethodType(criterion_forward, criterion)
            return criterion, postprocess

        module_model.build_model_from_config = model_builder
        module_model.build_criterion_from_config = criterion_builder

    v1._attach_builder_hooks = attach_v2
    module_model._improve_v2_installed = True
    module_model._improve_v2_config = config


def train_rfdetr(dataset_dir: str | None = None,
                 config_path: str | Path | None = None,
                 commit_fn: Any = None) -> str:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    improvements = config.get("improvements", {})
    training = config.get("training", {})
    expected = ("dqcd", "afpn", "aspp", "egm", "mfa")
    for name in expected:
        if not isinstance(improvements.get(name), bool):
            raise ValueError(f"improvements.{name} must be explicitly true or false.")
    if not any(improvements[name] for name in expected):
        raise ValueError("At least one v2 improvement must be enabled.")
    scales = improvements.get("mfa_scales")
    if scales != [1, 2, 3]:
        raise ValueError("FMARS MFA scales must be [1, 2, 3] (5x5, 7x7, 9x9 branches).")
    for name, lower, upper in (("mfa_dropout", 0.0, 1.0),
                               ("mfa_freq_alpha", 0.0, math.inf),
                               ("mfa_residual_init", 0.0, math.inf)):
        value = float(improvements.get(name, -1))
        if not math.isfinite(value) or value < lower or value > upper:
            raise ValueError(f"improvements.{name} is outside its valid range.")
    if float(improvements.get("egm_weight", 0.1)) != 0.1:
        raise ValueError("Bridge-RF-DETR specifies lambda_edge=0.10 for edge BCE.")

    # v1 owns the checked RF-DETR 1.11.2 training, checkpoint syncing, dataset
    # validation, fixed protocol and DQCD implementation. All unrelated v1
    # techniques are required to remain explicitly false in this v2 config.
    for name in ("qar", "iqcm", "hifrm", "scu", "lue",
                 "weighted_tversky", "hard_negative_mining"):
        if improvements.get(name) is not False:
            raise ValueError(f"v2 requires improvements.{name}: false.")
    from train_model import train_improve_v1 as v1

    if bool(training.get("resume", False)):
        checkpoint_dir = Path(config.get("outputs", {}).get(
            "checkpoint_dir", "/vol/checkpoints/rfdetr_improve_v2_all5"
        ))
        resume_checkpoint = v1._latest_full_checkpoint(checkpoint_dir)
        if resume_checkpoint is None:
            raise FileNotFoundError(
                "resume=true but no full training checkpoint (last.ckpt or "
                f"checkpoint_<epoch>.ckpt) exists in {checkpoint_dir}. Verify the "
                "active Modal workspace/Volume before launching; this run is "
                "stopped here to prevent an unintended restart from pretrained weights."
            )
        print(f"[RESUME] Full training state found: {resume_checkpoint}")

    _install(config)
    train_v1 = v1.train_rfdetr
    return train_v1(dataset_dir=dataset_dir, config_path=path, commit_fn=commit_fn)
