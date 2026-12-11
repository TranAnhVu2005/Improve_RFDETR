---
trigger: always_on
---

# Project Rules (`TSV2026-122` — RF-DETR-M Improvement)

1. **Read First**: Always read `PROJECT_CONTEXT.md` and `AGENTS.md` before exploring or editing files. Load `.agents/skills/rfdetr-arch-research/SKILL.md` for any architecture, loss, training, evaluation, or statistical comparison task.
2. **Fixed Protocol**: `rfdetr==1.11.2`, `torch==2.6.0`, `torchvision==0.21.0`, `640x640`, `A100`, `max_epochs=80`, `patience=10`, 70/20/10 split (`10,353 / 2,976 / 1,481`), 32 classes (`beef`..`tomato`), evaluated ONLY via `evaluation/common_evaluate.py` (`common-coco-v7-640-b1`). Never mix `v7` and `v8` results.
3. **No Test Leakage & No Unapproved GPU Spend**: Never use the test split to pick epochs, thresholds, soups, or hyperparameters. Never launch paid/long Modal GPU runs without explicit user approval.
4. **Patch Discipline**: New modules must be YAML-boolean toggled, zero-initialized at step 0, rescale mean-reduced losses by `num_boxes`, and include strict `verify_checkpoint_loaded()` checks. Avoid proven dead ends (`AFPN`, `ASPP`, `MFA` on DINOv2, `HIFRM` with `gamma > 1`, `UFFR`, `DARM`).
5. **Statistical Honesty**: Never claim an improvement from 1 seed with `|ΔmAP50-95| < 0.003`. Claims require `>= 3` seeds per arm and paired bootstrap 95% CI excluding `0`. Never fabricate equations or benchmark numbers.
