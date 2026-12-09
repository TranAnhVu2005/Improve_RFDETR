---
name: rfdetr-arch-research
description: End-to-end workflow for improving the RF-DETR-M (`rfdetr==1.11.2`) object detector in this repository: diagnose the baseline, turn a technique from a paper (ASPP, EGM/edge, DQCD, MFA, AFPN, decoupled head, EIoU, quality head, QAR, etc.) into a modular patch/improvement, train it on Modal A100 (`train_model/modal_train.py`, 80 epochs, patience 10), score it only with `Common_Evaluate/common_evaluate.py` (`common-coco-v7-640-b1`), and decide whether the gain is real using paired bootstrap and multiple seeds. Use this skill whenever the user wants to add, modify, ablate, debug, train, evaluate, or compare an RF-DETR architecture or loss variant, register a model in `Common_Evaluate/common_evaluate.py` / `models_config*.json`, interpret mAP differences against the 0.8815 baseline, or write up results for the paper, including Vietnamese requests such as "cải tiến RF-DETR", "thêm module", "tối ưu kiến trúc", "chạy ablation", "so sánh với baseline".
---

# RF-DETR-M architecture research in this repo

This repo studies whether techniques from published detectors improve RF-DETR-M on a
32-class cooking-ingredient dataset (1,481 test images, 640×640). The baseline scores
**test mAP50-95 0.8815** under `common_evaluate.py`. Most attempts so far have landed within
±0.003 of it, which is about the size of the run-to-run noise. The hard part of this project
is therefore *knowing whether a change helped*, more than writing the change. Build every step
around that.

Reply to the user in the language they write in (usually Vietnamese). Keep code, identifiers
and file names in English.

## The workflow

Follow these stages in order. Skipping a stage is how earlier runs wasted A100 hours.
Do the stages the request covers, then say which ones come next and offer them. For example,
"plan + patch" stops after stage 3, and you list the Modal script and registration as next steps.

### 1. Diagnose before proposing

Look at where the baseline loses before choosing a technique. Saved predictions make this
free: no GPU needed.

- Run `scripts/compare_results.py` on the latest baseline and the best variant (see
  "Tools" below). Read per-class mAP50-95, AP_medium vs AP_large, mAP50 vs mAP75, precision vs
  recall.
- Current picture: mAP50 is ≈0.986 (saturated), so detection or recall is not the bottleneck.
  The gap is in **localization quality at high IoU** (mAP75 / mAP50-95) and in **medium objects**
  (AP_medium ≈0.75 vs AP_large ≈0.89). There are no small objects (AP_small = -1).
  Techniques that only add recall are unlikely to move mAP50-95. Techniques that sharpen
  boxes, rank by localization quality, or help medium objects can.
- State the hypothesis as: *"<module> should raise <metric> because the baseline fails at
  <observed weakness>; if it works, we expect <which classes/metrics> to move."* Writing that
  sentence down first makes the later analysis honest.

Read `docs/EXPERIMENT_LOG.md` and `references/experiment-log.md` before proposing anything. They list what was already tried, the numbers, and why each result came out that way. Don't re-propose a dead end without saying what is different this time.

### 2. Map the paper onto RF-DETR-M's real topology

Papers assume multi-level FPNs, separate encoders, or CNN backbones. RF-DETR-M has a DINOv2
backbone, **a single P4 level (stride 16, 256 ch)**, no separate encoder, and a 4-layer decoder
with `group_detr` query groups during training. Before coding, read
`references/rfdetr-internals.md` and write down:

- Where the module attaches (projector output, decoder hidden states, criterion, postprocess).
- Every deliberate adaptation from the paper, with its reason. These go into the patch
  module's docstring. Reviewers will ask, and the docstrings of existing patches are the
  model to follow.
- The step-0 behaviour. New residual branches must be **zero-initialised** (or scaled
  ~1e-3) so that the patched model at step 0 *is* the pretrained baseline. Gating modules
  need `2*sigmoid` or `1 + g·(…)` to start at identity. Random-init branches cost ~0.0005
  mAP in an earlier run, which is the whole effect size.

The source papers for the techniques so far are Markdown files in `papers/` (indexed in `papers/INDEX.md`). For a technique whose paper is not there, take the equations from the paper itself (arXiv or the DOI), not from memory, and cite section and equation numbers.

### 3. Write the patch module

One technique family = one file `rfdetr_<name>_patch.py`, which is the single source of truth
for both training and evaluation (so the trained and the evaluated graph cannot drift). Start
from `assets/patch_template.py` and read `references/patch-conventions.md`. The non-negotiables:

- Patch **classes** (RF-DETR's `train()` builds its own model internally), idempotently,
  saving the originals under a patch-specific attribute and providing `uninstall()`.
- Importable without torch (the local Modal client reads its constants).
- Feature flags dict validated exactly (`FEATURE_NAMES`), so ablations reuse one file.
- A strict `verify_checkpoint_loaded()`. RF-DETR loads with `strict=False`, so a missing
  research key silently evaluates a model with untrained branches.
- Any added loss must undo RF-DETR's division by the global box count if it is already
  normalised (see the DQCD code in `rfdetr_aspp_mfa_dqcd_patch.py`).

### 4. Train on Modal: smoke → probe → full

Use `train_model/modal_train.py` (with `config/*.yaml`) and follow `references/modal-training.md`.
The repo standard image pins `rfdetr[train,loggers]==1.11.2`, `torch==2.6.0`, `torchvision==0.21.0`,
and `transformers>=5.1` on Modal Volume `rfdetr-storage` (`/vol`). Keep the baseline recipe identical
unless the recipe *is* the experiment: 80 epochs max, early stopping patience 10, batch 16, lr 1e-4,
640 px, A100.

Run, and show the user the result of each step before the next:
1. `--smoke-test-only`: build, one forward/backward, save/load round-trip, step-0 equivalence.
2. `--probe --max-epochs 1`: the whole pipeline end-to-end on a short budget.
3. Full run with `modal run --detach ...`, then more seeds (`--seed 7`, `--seed 123`).

Training launches cost the user money. Give them the command, or ask before launching a
full or multi-seed run. Smoke tests and probes are cheap and fine to run when asked to.

All selection (best epoch, weight soup, score-fusion beta, thresholds) happens on the
**validation** split. The test split is touched only by `common_evaluate.py`.

### 5. Evaluate only with `Common_Evaluate/common_evaluate.py`

Test numbers for the paper come **only** from `Common_Evaluate/common_evaluate.py` under the repo's
standard protocol (`common-coco-v7-640-b1`): COCOeval, conf 0.0, max 100 detections, batch 1, 640
(operating point conf 0.55 / IoU 0.50). Never quote `rfdetr`'s own evaluator, training logs, or an
ad-hoc matcher as a test result. Register or configure the variant by following
`references/evaluation-protocol.md`, archive outputs under `experiments/`, and evaluate it in the
**same Modal call as the baseline** when comparing latency on the same GPU.

### 6. Decide whether it is real

Run both tools on the outputs:

- `scripts/compare_results.py`: refuses to compare across protocols, and prints the metric
  and per-class deltas.
- `scripts/paired_bootstrap.py`: gives a 95% CI for ΔmAP from resampling test images.

Also diff the variant's training config against the baseline's. Patience, loss
reweighting, weight soups and val-tuned score fusion are confounds. List them next to the
number. Then apply the decision rule in `references/statistics-and-claims.md`. In short: one seed with
|Δ| < 0.003 is **"no detectable difference"**, not "improvement". A claim needs ≥3 seeds per arm,
a mean gain larger than the seed spread, and a bootstrap CI that excludes 0. Report both
kinds of uncertainty, because they measure different things.

### 7. Record

Append the outcome to `docs/EXPERIMENT_LOG.md` (and `references/experiment-log.md`): run name,
config/patch id, flags, val and test mAP, Δ, CI, and one line on *why* you think it came out this
way. The next attempt depends on this.

## Tools

Run from the repo root. The local venv has pycocotools and numpy but **no torch**, so scripts
that need torch run on Modal.

```powershell
# Diagnose one model: N weakest classes, with mAP50 vs mAP50-95 gap (localization vs misses)
python -X utf8 .agents/skills/rfdetr-arch-research/scripts/compare_results.py `
  experiments/v1/scu_only/result_RFDETR_Medium.json --diagnose 8

# Metric + per-class delta table (first file = baseline); stops on protocol mismatch
python -X utf8 .agents/skills/rfdetr-arch-research/scripts/compare_results.py `
  <baseline_dir>/result_RFDETR_Medium.json <candidate_dir>/result_<NEW>.json --out <candidate_dir>/comparison.md

# Paired image-level bootstrap of ΔmAP50-95 and ΔmAP50 (~25 s per 300 resamples)
python -X utf8 .agents/skills/rfdetr-arch-research/scripts/paired_bootstrap.py `
  --gt <test_dir>/_annotations.coco.json `
  --baseline <baseline_dir>/RFDETR_Medium_coco_predictions.json.gz `
  --candidate <candidate_dir>/<NEW>_coco_predictions.json.gz --n-boot 2000 --out <candidate_dir>/paired_bootstrap.json
```

`paired_bootstrap.py` checks itself against COCOeval before resampling. If it reports a
mismatch, the prediction file is not from the same GT, so stop.

Related installed skills worth pulling in when the stage calls for it: `experimental-design`
(ablation layout), `statistical-analysis` / `statistical-power` (seed counts),
`scientific-visualization` (paper figures), `scientific-writing` and `peer-review` (write-up),
`paper-lookup` / `citation-management` (references), `arbor` (if the user wants a long
autonomous search over many variants).

## Reference files

| File | Read when |
|---|---|
| `references/experiment-log.md` | Always, before proposing a technique |
| `references/rfdetr-internals.md` | Designing where a module attaches; debugging shapes/losses |
| `references/patch-conventions.md` | Writing or reviewing a `rfdetr_*_patch.py` |
| `references/modal-training.md` | Writing a `modal_rfdetr_*.py`, launching runs, failures on Modal |
| `references/evaluation-protocol.md` | Registering a model in `common_evaluate.py`, running test eval |
| `references/statistics-and-claims.md` | Interpreting deltas, choosing seeds, wording claims |
| `assets/patch_template.py` | Starting a new patch module |
