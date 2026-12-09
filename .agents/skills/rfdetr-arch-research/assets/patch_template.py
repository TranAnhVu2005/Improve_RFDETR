"""RF-DETR-M + <TECHNIQUE> architecture patch for rfdetr==1.10.1.

Copy to the repo root as ``rfdetr_<name>_patch.py``, then replace every <...>.
Single source of truth: the Modal training script imports it, and common_evaluate.py loads
the same file, so the trained and the evaluated graph cannot drift.

References
----------
* <TECHNIQUE> - <Authors>, <Paper>, <Journal vol:article> (<DOI>), Sec. <x>, Eq. (<n>)-(<m>):
  <one-paragraph description of exactly what the paper specifies: layers, kernel sizes,
  constants, loss weights, schedules>.

Adaptations to RF-DETR-M (documented, deliberate)
-------------------------------------------------
* RF-DETR-M has a single detector level (P4, stride 16, 256 channels) and no separate
  encoder; <where this module attaches instead of where the paper puts it, and why>.
* The output projection is zero-initialised, so at step 0 the model equals the pretrained
  RF-DETR-M exactly.
* <any constant changed from the paper, and why>.

This module must stay importable without torch: torch is imported lazily inside install().
"""
from typing import Dict, Optional

PATCH_ID = "rfdetr_m_<name>_v1"
FEATURE_NAMES = ("<module_a>",)                 # one boolean flag per technique (ablations)
DEFAULT_FEATURES = {"<module_a>": True}

# Paper constants (cite equation numbers next to each one).
MODULE_A_CHANNELS = 64
# Parameter-name suffixes of the zero-initialised output layers, per feature. A trained
# checkpoint must have them non-zero (otherwise the branch never learned).
ZERO_INIT_SUFFIXES = {"<module_a>": ("module_a.out.weight",)}

_ORIGINALS_ATTR = "_<name>_originals"           # unique per patch family
_INSTALLED_ATTR = "_<name>_installed"
_OTHER_FAMILY_MARKERS = (                       # families that patch the same classes
    ("Backbone", "_research_neck_installed"),   # rfdetr_*_patch.py neck family
    ("LWDETR", "_dq_installed"),                # rfdetr_decoupled_quality_patch.py
)
_STATE: Dict = {"features": dict(DEFAULT_FEATURES)}


def validate_features(features: Optional[Dict[str, bool]] = None) -> Dict[str, bool]:
    if features is None:
        return dict(DEFAULT_FEATURES)
    if (not isinstance(features, dict) or set(features) != set(FEATURE_NAMES)
            or any(type(v) is not bool for v in features.values())):
        raise ValueError(f"features must contain boolean values for exactly {FEATURE_NAMES}")
    return dict(features)


def build_neck(channels: int = 256, features: Optional[Dict[str, bool]] = None):
    """Build the research neck alone (torch only, no rfdetr), so it is unit-testable on CPU:
    shapes, parameter count, and step-0 identity (``neck([x])[0] == x``)."""
    import math

    from torch import nn

    features = validate_features(features)

    def group_norm(c):
        return nn.GroupNorm(math.gcd(32, c), c)

    class ModuleA(nn.Module):
        """<Paper name> block, Eq. (<n>), as a zero-initialised residual on the P4 feature.

        For a MULTIPLICATIVE module (SE/CBAM/any gate), keep identity at step 0 with
        ``x * (1 + g * (gate - 0.5))`` with g = 0, or ``x * 2*sigmoid(z)`` with the layer that
        produces z zero-initialised. A plain sigmoid gate with zero weights gives 0.5·x.
        """

        def __init__(self, c, hidden=MODULE_A_CHANNELS):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(c, hidden, 3, padding=1, bias=False), group_norm(hidden), nn.SiLU(inplace=True))
            self.out = nn.Conv2d(hidden, c, 1)
            nn.init.zeros_(self.out.weight)      # step 0 == pretrained baseline
            nn.init.zeros_(self.out.bias)

        def forward(self, x):
            return x + self.out(self.body(x))

    class ResearchNeck(nn.Module):
        def __init__(self, c):
            super().__init__()
            if features["<module_a>"]:
                self.module_a = ModuleA(c)

        def forward(self, feats):
            out = []
            for f in feats:
                if features["<module_a>"]:
                    f = self.module_a(f)
                out.append(f)
            return out

    return ResearchNeck(channels)


def _classes():
    # Import only the classes this patch replaces; drop the rest for a neck-only patch.
    from rfdetr.models.backbone.backbone import Backbone
    from rfdetr.models.criterion import SetCriterion
    from rfdetr.models.lwdetr import LWDETR
    from rfdetr.training.module_model import RFDETRModelModule
    return {"Backbone": Backbone, "LWDETR": LWDETR, "SetCriterion": SetCriterion,
            "RFDETRModelModule": RFDETRModelModule}


# (class name, attribute) pairs this patch replaces. Keep the list minimal.
_PATCHED = (
    ("Backbone", "__init__"),
    ("Backbone", "_load_from_state_dict"),
    ("Backbone", "forward"),
    ("Backbone", "forward_export"),
)


def uninstall() -> None:
    """Restore every method this patch replaced (safe to call when nothing is installed)."""
    classes = _classes()
    holder = classes["Backbone"]
    originals = getattr(holder, _ORIGINALS_ATTR, None)
    if originals is None:
        return
    for (cls_name, attr), fn in originals.items():
        setattr(classes[cls_name], attr, fn)
    delattr(holder, _ORIGINALS_ATTR)
    setattr(holder, _INSTALLED_ATTR, False)


def install(features: Optional[Dict[str, bool]] = None) -> None:
    """Patch rfdetr==1.10.1 classes. Call BEFORE constructing any RF-DETR model."""
    import torch
    from rfdetr.utilities.tensors import NestedTensor

    features = validate_features(features)
    classes = _classes()
    for cls_name, marker in _OTHER_FAMILY_MARKERS:
        if getattr(classes[cls_name], marker, False):
            raise RuntimeError(f"Another RF-DETR patch family is installed ({cls_name}.{marker}); "
                               "uninstall it first or write one combined patch")
    uninstall()
    Backbone = classes["Backbone"]
    originals = {(c, a): getattr(classes[c], a) for c, a in _PATCHED}
    setattr(Backbone, _ORIGINALS_ATTR, originals)
    _STATE["features"] = features
    if not any(features.values()):
        setattr(Backbone, _INSTALLED_ATTR, False)
        print(f"{PATCH_ID}: all features off -> unmodified RF-DETR-M", flush=True)
        return

    orig_init = originals[("Backbone", "__init__")]
    orig_load = originals[("Backbone", "_load_from_state_dict")]

    def backbone_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.feature_neck = build_neck(kwargs.get("out_channels", 256), features)

    def backbone_load(self, state_dict, prefix, local_metadata, strict, missing_keys,
                      unexpected_keys, error_msgs):
        neck_prefix = prefix + "feature_neck."
        expected = {neck_prefix + k for k in self.feature_neck.state_dict()}
        present = {k for k in state_dict if k.startswith(neck_prefix)}
        self._research_weights_loaded = present == expected
        if not present:                         # stock COCO pretrain: keep this instance's init
            for k, v in self.feature_neck.state_dict().items():
                state_dict[neck_prefix + k] = v.detach().clone()
        return orig_load(self, state_dict, prefix, local_metadata, strict, missing_keys,
                         unexpected_keys, error_msgs)

    def backbone_forward(self, tensor_list):
        raw = self.encoder(tensor_list.tensors)
        feats = self.feature_neck(self.projector(raw))
        no_padding = tensor_list.no_padding
        out = [NestedTensor(f, self._level_mask(tensor_list, f), no_padding) for f in feats]
        cross = None
        if self.cross_attn_projector is not None:
            cross = [NestedTensor(f, self._level_mask(tensor_list, f), no_padding)
                     for f in self.cross_attn_projector(raw)]
        return out, cross

    def backbone_forward_export(self, tensors):
        raw = self.encoder(tensors)
        feats = self.feature_neck(self.projector(raw))
        masks = [torch.zeros((f.shape[0], *f.shape[-2:]), dtype=torch.bool, device=f.device) for f in feats]
        cross = list(self.cross_attn_projector(raw)) if self.cross_attn_projector is not None else None
        return feats, masks, cross

    Backbone.__init__ = backbone_init
    Backbone._load_from_state_dict = backbone_load
    Backbone.forward = backbone_forward
    Backbone.forward_export = backbone_forward_export
    setattr(Backbone, _INSTALLED_ATTR, True)
    print(f"Installed {PATCH_ID} with features={features}", flush=True)


def verify_checkpoint_loaded(core_model, checkpoint_path: str) -> None:
    """Fail loudly if a trained research checkpoint did not load every research tensor.

    RF-DETR loads with strict=False; with zero-init branches a silent miss evaluates the baseline.
    """
    import torch

    backbone = getattr(core_model, "backbone", None)
    if not backbone or not getattr(backbone[0], "_research_weights_loaded", False):
        raise RuntimeError(f"{checkpoint_path}: research neck keys missing or incomplete")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    live = core_model.state_dict()
    live_keys = {k for k in live if ".feature_neck." in k}
    ckpt_keys = {k for k in state if ".feature_neck." in k}
    if live_keys != ckpt_keys:   # e.g. evaluated with different feature flags than trained
        raise RuntimeError(f"feature_neck keys differ: missing {sorted(live_keys - ckpt_keys)[:5]}, "
                           f"unexpected {sorted(ckpt_keys - live_keys)[:5]}")
    for key in ckpt_keys:
        if not torch.equal(live[key].detach().cpu().to(state[key].dtype), state[key]):
            raise RuntimeError(f"Research tensor {key} was not loaded")
    for feature, suffixes in ZERO_INIT_SUFFIXES.items():
        if not _STATE["features"].get(feature):
            continue
        for suffix in suffixes:
            hits = [state[k] for k in ckpt_keys if k.endswith(suffix)]
            if not hits or all(float(t.abs().sum()) == 0.0 for t in hits):
                raise RuntimeError(f"{checkpoint_path}: {suffix} is missing or still all zero (untrained?)")
