# Conventions for `rfdetr_<name>_patch.py`

Start from `assets/patch_template.py`. The cleanest existing examples are
`rfdetr_aspp_mfa_dqcd_patch.py` (neck + loss) and `rfdetr_decoupled_quality_patch.py`
(head + loss + postprocess, with a proper `uninstall()`).

## Module contract

| Item | Why |
|---|---|
| `PATCH_ID = "rfdetr_m_<name>_v<k>"`. Bump `v` whenever trained weights become incompatible | `models_config.json` and `common_evaluate.py` route on it; the result JSON records it |
| Module docstring: paper refs (DOI, section, equation numbers), then "Adaptations to RF-DETR-M" | the paper's methods section is written from this |
| Constants at module top, no torch import at module level | the local Modal client imports the module to read constants |
| `FEATURE_NAMES`, `DEFAULT_FEATURES`, `validate_features()` requiring exactly those boolean keys | one file serves full model and every leave-one-out ablation; a typo must fail |
| `install(features=None, ...)` idempotent, `uninstall()` restores originals | `common_evaluate.py` evaluates several variants in one process |
| `verify_checkpoint_loaded(core_model, checkpoint_path)` | `strict=False` loading hides missing research weights |
| All-features-off == stock RF-DETR | gives a free sanity ablation and the step-0 check |

## Coexistence with other patches

Existing patch families store originals in different places:
- neck patches: `Backbone._research_neck_originals` (shared by `rfdetr_research_patch.py`,
  `rfdetr_four_module_patch.py`, `rfdetr_aspp_egm_dqcd_patch.py`, `rfdetr_aspp_mfa_dqcd_patch.py`).
  They also overwrite `LWDETR.forward` and `SetCriterion.*`.
- decoupled patch: `LWDETR._dq_originals`.

If two families are installed one after the other, the second one saves the *first one's*
methods as its "originals". A new patch should:
1. keep its originals under its own attribute (`_<name>_originals`);
2. in `install()`, refuse to run if another family's marker is active
   (`getattr(Backbone, "_research_neck_installed", False)`, `getattr(LWDETR, "_dq_installed", False)`),
   with a message that says to call that family's uninstall first;
3. set its own marker and clear it in `uninstall()`.

Combining two techniques from different families means writing one combined patch file,
not stacking two patches.

## Which structure is canonical

For **new** patches, use `assets/patch_template.py`: its own originals attribute, `install()`/
`uninstall()`, and a module-level `build_neck()`. The four older neck patches share the
`_research_neck_*` attributes and one `_install_research_architecture()` function. They are
legacy: read them for the maths, don't copy their install mechanics. The older patches don't
check for new families' markers, so the evaluator adapter must call the new patch's
`uninstall()` before installing any older one (and the reverse).

## Initialisation rules

- Residual branch: `out = x + zero_conv(f(x))` or a learnable scalar gain initialised to 0 or
  1e-3.
- Multiplicative branch (SE, CBAM, any sigmoid gate): a zero-weight sigmoid gives 0.5, not 1,
  so step 0 would halve the feature. Use `x * 2*sigmoid(z)` with the layer producing `z`
  zero-initialised, or `x * (1 + g*(gate - 0.5))` with `g = 0`. Check `neck([x])[0] == x` on CPU
  with `build_neck()`. A new head is initialised from the pretrained head where it can be (see
  `DecoupledBoxHead`, which copies the pretrained MLP into centre/size towers), and its new
  outputs are zero-initialised.
- New loss: start at 0 and warm up (DQCD: 0 before epoch 8, then linear over 5 epochs).
  Training a fresh loss from epoch 1 disturbs the pretrained queries before the matcher has
  settled.
- Normalisation: GroupNorm(gcd(32, C)) and SiLU, as in the existing blocks. Never BatchNorm
  in the neck: batch 16 with bf16 makes it unstable, and eval-mode statistics would differ.

## Checkpoint verification patterns

Neck-style (keys live under `backbone.0.feature_neck.`):

```python
def backbone_load(self, state_dict, prefix, *rest):
    neck_prefix = prefix + "feature_neck."
    expected = {neck_prefix + k for k in self.feature_neck.state_dict()}
    present = {k for k in state_dict if k.startswith(neck_prefix)}
    self._research_weights_loaded = present == expected
    if not present:                      # stock COCO pretrain: keep this instance's init
        for k, v in self.feature_neck.state_dict().items():
            state_dict[neck_prefix + k] = v.detach().clone()
    return original_backbone_load(self, state_dict, prefix, *rest)
```

The evaluator must then require `backbone[0]._research_weights_loaded is True` for a trained
checkpoint. Head-style: compare every tensor of the checkpoint with the live `state_dict()`
using `torch.equal`, and skip shape differences only for the group-trimmed query tensors (see
`rfdetr_decoupled_quality_patch.verify_checkpoint_loaded`).

## Smoke-test checklist (run on Modal, `smoke_test` function)

1. Install patch → build `RFDETRMedium(resolution=640)` from the COCO pretrain.
2. **Step-0 equivalence**: with zero-init branches, outputs on a fixed batch equal stock
   RF-DETR's (`torch.allclose(atol=1e-5)`; for 1e-3 gains, report the max abs difference).
3. One training forward + `loss.backward()`: every new parameter has a finite, non-None grad
   (zero-init output convs give non-zero grads on their weights even when the output is zero).
4. Every new loss key appears in the loss dict and is finite.
5. Save → `from_checkpoint` → `verify_checkpoint_loaded` passes; perturb one research tensor
   and check that verification fails.
6. Print parameter count delta and GFLOPs delta (the paper table needs them).
7. Print which optimizer param group the new parameters land in, and its lr. Modules under
   `backbone.0.feature_neck.` may be grouped with the encoder and get RF-DETR's lower
   `lr_encoder` instead of `lr`. Either way, record it in `experiment_config.json`.

Before Modal, run the CPU-only checks with `build_neck()` when torch is available somewhere
(Modal smoke test, Colab): output shape, step-0 identity, parameter count.
