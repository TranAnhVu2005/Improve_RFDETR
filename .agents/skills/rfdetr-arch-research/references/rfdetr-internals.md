# RF-DETR-M internals (rfdetr==1.10.1): where a module can attach

Values marked † come from `RFDETRMediumConfig` as remembered and are consistent with the
existing patches. Confirm them on Modal before relying on an exact number:
`python -c "from rfdetr.config import RFDETRMediumConfig as C; print(C())"`.

## Data path

```
image 640×640 (ImageNet mean/std)
  └─ Backbone (rfdetr.models.backbone.backbone.Backbone)
       ├─ self.encoder        DINOv2-small windowed, patch 16†, 2 windows†
       │                      returns 4 taps: blocks 3/6/9/12† (out_feature_indexes)
       ├─ self.projector      fuses taps -> ONE level P4 (stride 16, 40×40 at 640, 256 ch)
       │                      <-- neck patches insert `self.feature_neck` here
       └─ cross_attn_projector (None for M)
  └─ LWDETR (rfdetr.models.lwdetr.LWDETR)
       ├─ transformer (no separate encoder: decoder reads projector output directly)
       │     decoder: 4 layers†, two-stage proposals, deformable cross-attn
       │     forward hook result[0] = hidden states (L, B, Q, 256)   <-- DQCD taps here
       ├─ class_embed, bbox_embed (3-layer MLP, 4 outputs; lite_refpoint_refine + bbox_reparam)
       │                      <-- decoupled/quality head replaces bbox_embed
       └─ outputs: pred_logits (B,Q,C+1?), pred_boxes (B,Q,4 cxcywh normalised), aux_outputs
  └─ SetCriterion (rfdetr.models.criterion)
       matcher (Hungarian, group-aware), loss_labels (IA-BCE), loss_boxes (L1 + GIoU)
       <-- extra losses: add to weight_dict in __init__, compute in forward
  └─ PostProcess (rfdetr.models.postprocess)   top num_select=300 -> common_evaluate keeps top 100
       <-- score fusion (QAR) patches here
```

- **Single level.** Anything designed for P3–P5 (AFPN, multi-level fusion, small-object
  heads) has to be adapted to one 40×40 map, or has to add levels, which changes the
  decoder's input and breaks pretrained loading. Earlier AFPN work did this and did not pay off.
- **Query groups.** During training, Q = num_queries (300†) × group_detr (13†). The matcher
  takes `group_detr=self.group_detr`. At inference the extra groups are trimmed, so the head
  tensors shapes differ between training checkpoints and the live eval model (see
  `verify_checkpoint_loaded` in `rfdetr_decoupled_quality_patch.py`).
- **No small objects** in this dataset (AP_small = -1). Medium objects are the weak bucket.

## Patch points used so far

| Hook | Used by | Notes |
|---|---|---|
| `Backbone.__init__` | neck patches | add `self.feature_neck = ResearchNeck(out_channels)` |
| `Backbone._load_from_state_dict` | neck patches | inject neck keys from the instance when the checkpoint has none (COCO pretrain); set `_research_weights_loaded` |
| `Backbone.forward`, `forward_export` | neck patches | `feats = self.feature_neck(self.projector(self.encoder(x)))`; keep `_level_mask` and `NestedTensor` handling identical |
| `LWDETR.__init__` | decoupled | swap `bbox_embed`; requires `lite_refpoint_refine` and `bbox_reparam` |
| `LWDETR.forward` | DQCD, decoupled | forward hook on `self.transformer` to grab hidden states; add extra keys to `outputs` |
| `SetCriterion.__init__`/`forward`/`get_loss`/`loss_*` | DQCD, EIoU, quality | register new loss weight names in `weight_dict` |
| `PostProcess.forward` | QAR | score = class^(1-β)·quality^β |
| `RFDETRModelModule.on_train_epoch_start/end`, `training_step`, `on_validation_*` | all | epoch-aware warmup (`criterion._dqcd_epoch`), progress logs, EMA snapshots |

## Loss normalisation trap

RF-DETR's manual-optimisation path divides weighted losses by a global box count *after*
`SetCriterion.forward`. A loss that is already a mean (InfoNCE, an edge BCE) gets shrunk by
roughly the number of boxes unless you multiply it back:

```python
box_rescale = self.num_boxes_for_targets(outputs, targets) if num_boxes is not None else None
losses["loss_x"] = value * box_rescale if box_rescale is not None else value
```

Losses computed per matched box like L1/GIoU/EIoU (summed, then divided by `num_boxes`)
follow RF-DETR's own convention and need no rescale.

## Checkpoint loading trap

`RFDETRMedium.from_checkpoint` / `train()` load with `strict=False`. A typo in a research
key, or a branch that is not registered as a submodule, leaves that branch at its init
value with no error. With zero-init branches that means *silently evaluating the baseline*.
Every patch needs a verification step that fails loudly (see `references/patch-conventions.md`).

## Training loop facts

- `RFDETRMedium(resolution=640).train(...)` builds the model inside. The patch must be
  installed **before** construction.
- `early_stopping_use_ema=True`, `best_model_metric="map"`. The selected checkpoint is
  `checkpoint_best_ema.pth`.
- `lr_encoder` keeps RF-DETR's default (lower than `lr`). Which group a new module joins
  depends on its parameter name. A neck under `backbone.0.` may fall into the encoder/backbone
  group. Unverified here, so check it in the smoke test (patch-conventions item 7) rather
  than assume 1e-4.
- AMP is bf16 on A100. Guard new modules against overflow (the MFA block ends in
  `nan_to_num`, and GroupNorm is used instead of BatchNorm for batch-16 stability).
