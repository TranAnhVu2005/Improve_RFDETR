# Experiment log: RF-DETR-M variants

> **Canonical Repo Log (`common-coco-v7-640-b1`, `rfdetr==1.11.2`, 80 epochs, patience 10)**:
> All 17 completed runs in this repository (`experiments/v1/` and `experiments/v2/`) are recorded in [`docs/EXPERIMENT_LOG.md`](../../../docs/EXPERIMENT_LOG.md). Summary vs Baseline (`0.8815`):
> - **0/17** configurations beat `0.8815`. Top 3: `experiments/v1/scu_only` (`0.8791`), `experiments/v2/aspp_egm_mfa` (`0.8787`), `experiments/v1/dqcd_only` (`0.8784`).
> - `experiments/v1/all6` collapsed to `0.7817` (`-0.0998`).
> - All `AFPN` runs (`experiments/v2/*afpn*`) degraded `mAP50-95` (`0.8618–0.8717`) while inflating compute up to `99.68 GFLOPs` / `63.57M Params`.
>
> ---
>
> **Historical Reference Entries (Parallel `v8 / rfdetr 1.10.1` Branch — DO NOT mix protocol versions)**:

All test numbers are mAP50-95 from `common_evaluate.py` unless noted. Append new entries at
the bottom: date, run name, patch id + features, recipe deviations, val mAP, test mAP, Δ vs
baseline, bootstrap CI, seeds, one line on *why*.

## Baseline

- Run `rfdetr_m_baseline_a100_20260924_155035`, `modal_rfdetr_m_baseline.py`, seed 42.
  60 ep max, patience 10, batch 16, lr 1e-4, ReduceLROnPlateau, 640 px, A100-40GB.
- Checkpoint `models/RFDETR_Medium/best_rfdetr_m_baseline.pth`, SHA `499212a3…`.
  The run folder is gone from the volume. The recorded config is `BASELINE_RECORDED_CONFIG`.
- Test (v8): mAP50-95 **0.8815**, mAP50 0.9863, mAP75 0.9568, AP_M 0.7484, AP_L 0.8873,
  AR100 0.9169, P 0.9794 / R 0.9716 @ conf 0.55. Params 33.60 M, 39.09 GFLOPs.
- Only one seed exists.

## Source papers (PDFs in repo root)

| Technique | Paper | File |
|---|---|---|
| ASPP | Liu et al., LD-DETR, Remote Sens. 18:3486 | `remotesensing-18-03486.pdf` |
| EB/EGM edge branch | Bridge-RF-DETR | `s41598-026-*_reference.pdf` |
| DQCD query contrastive | Song et al., Spectral-DETR, J. Imaging 12:401 | `jimaging-12-00401-v2.pdf` |
| MFA | Li et al., Front. Mar. Sci. 13:1885615 | `fmars-13-1885615 (2).pdf` |
| Learnable fusion | brain-tumour detection paper | `s41598-026-*_reference.pdf` |

## Attempts

| Date | Variant (patch) | Test | Δ | Notes |
|---|---|---|---|---|
| 2026-10-18 | AFPN + EB/EGM + learnable fusion + ASPP (`afpn_edge_egm_learnable_fusion_aspp_v1`) | 0.8821 (v7) | +0.0006 | AFPN forced onto a single-level detector. `Results1_AFPN_Only_CommonV7_Matched/` |
| 2026-10 | AFPN only | 0.8814 (v7) | -0.0001 | `Results1_AFPN_Only_CommonV7_Matched/` |
| 2026-10 | **ASPP only** | **0.8843 (v7)** | **+0.0028** | `Results1_ASPP_Only_CommonV7_Matched/`. Single seed, but as large as the best decoupled v2 run, and never re-run with more seeds |
| 2026-10 | EGM only | 0.8821 (v7) | +0.0006 | `Results1_EGM_Only_CommonV7_Matched/` |
| 2026-11-07 | ASPP + EGM + DQCD + MFA, no AFPN (`aspp_egm_dqcd_mfa_no_afpn_v3`) | 0.8809 | -0.0005 | random-init branches scaled by sigmoid(-2), edge loss off. **Lesson: random init disturbs the pretrained graph; use zero-init residuals** |
| 2026-11-20 | ASPP + EGM (box-constrained Canny edge loss 0.10) + DQCD (`rfdetr_m_aspp_egm_dqcd_v1`), run `…_20261120_153010_760770` | 0.8820 | +0.0005 | zero-init residuals, step 0 = baseline; early stop at epoch 34; mAR100 -0.0011. Within single-seed noise |
| 2026-11-24 | ASPP + MFA + DQCD (`rfdetr_m_aspp_mfa_dqcd_v1`) | pending | | MFA as in the paper (256→256 5/7/9 convs, gain 1e-3), neck +10.8 M params; smoke + probe passed |
| 2026-09-18 | Decoupled head + EIoU + LQH + QAR (v1, `D:/NCKH/v1/used/modal_rfdetr_m_decoupled_eiou_h100.py`) | 0.8857 / 0.8860 (v7) | +0.004 | patience 14, class balance 0.5. Best result so far, but **follow-up recipe variants V2–V9 (eiou1, soft quality, classwise, recovery…; not seed repeats) gave 0.8801–0.8846 (v7)**: the val plateau (0.876–0.878, epochs 20–48) makes best-epoch selection a lottery |
| 2026-11-26 | Decoupled + EIoU + LQH + QAR v2 (`rfdetr_m_decoupled_eiou_lqh_qar_v2`), run `…_s42_a100_20261126_171438` | 0.8843 | +0.0028 | greedy soup of EMA epochs 52/41/47/31/53, val-selected β = 0.28; val 0.8795 vs 0.8762 best single epoch. Bootstrap 95% CI [-0.0007, +0.0056], p(Δ≤0) ≈ 0.06. AP_M +0.015, mAP75 -0.002, 16/32 classes up |

## Patterns so far

- **Stacking neck modules has not helped, but ASPP alone did, once (+0.0028, v7, 1 seed).**
  Every combination that included ASPP (with AFPN/EGM/DQCD/MFA) landed between -0.0005 and
  +0.0006. Possible readings: the other modules cancel ASPP's gain, or ASPP-only was a lucky
  seed. A cheap and informative next step is to re-run ASPP-only on 2 more seeds under v8.
  AFPN and EGM alone did nothing (≤ +0.0006).
- The baseline already has mAP50 ≈ 0.986, so the misses are not missing objects. They are
  imprecise boxes (mAP75, mAP50-95) and medium objects.
- **Localization-quality ideas (decoupled box head, EIoU, quality-aware ranking) give a
  consistently positive sign** (+0.001 to +0.004 across 9+ runs), and the gain shows up in
  AP_medium.
- **Selection noise is as large as the effects.** Weight averaging over the plateau (soup)
  helped on val (+0.003). Multi-seed evaluation is the missing piece.
- Untested directions consistent with the diagnosis: a stronger IoU-aware classification
  target (VFL-style; see `tests/test_rfdetr_vfl_ciou_droppath.py`, whose script
  `modal_rfdetr_m_vfl_ciou_droppath.py` is not in this checkout), box refinement for medium
  objects, higher input resolution (a protocol change, so it has to be reported as such),
  multi-seed baseline + soup for the baseline itself (to check whether soup alone explains the gain).

## 2026-11-28: quality-refine family (`rfdetr_m_quality_refine_v1`)

Diagnosis on the v8 test predictions (baseline vs decoupled v2, conf 0.55 / IoU 0.5):
- Only 45-47% of TPs reach IoU >= 0.95 (mean TP IoU 0.928/0.931). mAP50-95 is lost at IoU 0.8-0.95.
- FP at 0.55: about 50% are poor localisation, mostly part-of-object boxes, with median FP score 0.8.
  About 20-28% are background or probably unlabelled; the data is fixed, so those cannot be fixed. About 15-20% are wrong class (cucumber->bottlegourd).
- FN: 88% (98/111) are boxes found with IoU >= 0.5 but scored below 0.55. This is ranking/score, not missing detections.
- Hypothesis: D-FINE FDR/FGL edge-distribution refinement sharpens high-IoU boxes, which should raise mAP75, mAP50-95 and AP_M. GFLv2 DGQP quality from the edge distributions should push ambiguous part-boxes down in QAR, which should raise precision at 0.55.

Files: `rfdetr_quality_refine_patch.py`, `modal_rfdetr_m_quality_refine.py`, and `common_evaluate.py::evaluate_quality_refine`
(keys `RFDETR_M_Quality_Refine` and `RFDETR_M_Recipe_Control`).
- Ablations: full, full_aspp, no_fdr (= v2), no_dgqp, no_class_balance, native (the recipe control: stock graph with the same patience 14 and EMA soup).
- Smoke test: the step-0 logits are identical to stock and the boxes differ by at most 6e-8. Params +0.50 M (+1.12 M with ASPP). New params train at lr 1e-4. Tamper detection works.
- 2026-12-01: full run `rfdetr_m_quality_refine_s42_a100_20261128_065337` (seed 42, early stop at epoch 34, greedy soup of epochs 20/19/18/16/33, val-selected beta 0.32).
  - Val: mAP50-95 0.8822, against 0.8781 for the best single epoch and 0.8795 for v2.
  - Test (v8, protocol 0aa9fb4ee968, baseline re-scored 0.8815 in the same call): **0.8871 (+0.0056)**. Paired bootstrap 95% CI [+0.0018, +0.0094], 2000 resamples, p(Δ≤0) = 0.000.
  - Per-metric deltas: mAP50 +0.0023, mAP75 +0.0039, AP_M +0.0196, AP_L +0.0065, AR100 +0.0041. 23/32 classes improved.
  - At conf 0.55: P 0.9733 (-0.0061), R 0.9793 (+0.0077), F1 +0.0008. FPs went from 80 to 105, with duplicates rising from 6 to 14.
  - Cost: +0.50 M params, +0.21 GFLOPs, latency +2.9 ms (same call).
  - Verdict: promising, not established (1 seed). The recipe-control (native) run and more seeds are still missing.
  - Why it probably worked: the edge-distribution refinement lifted AP at every IoU and especially for medium objects. Precision fell because more boxes clear 0.55; with mAP-optimal beta the scores are not calibrated for the fixed threshold.

## 2026-12-02 — Native recipe control (quality-refine family, ablation `native`, seed 42)

Run `rfdetr_m_quality_refine_native_s42_a100_20261201_133324`: stock RF-DETR-M graph, patience 14, EMA greedy soup (epochs 43+46), beta 0. Val 0.8771 (best single epoch 0.8757); full model val 0.8822.

Test, common_evaluate `common-coco-v8-640-b1` / `0aa9fb4ee968`, 1481 images, evaluated in one call with the baseline and the full model:

| Model | mAP50-95 | mAP50 | mAP75 | AP_M | AR100 | P@0.55 | R@0.55 | Latency ms |
|---|---|---|---|---|---|---|---|---|
| Baseline | 0.8815 | 0.9863 | 0.9568 | 0.7484 | 0.9169 | 0.9794 | 0.9716 | 20.7 |
| Native (recipe only) | 0.8846 | 0.9880 | 0.9574 | 0.7806 | 0.9153 | 0.9769 | 0.9732 | 19.3 |
| Full (quality refine) | 0.8871 | 0.9886 | 0.9607 | 0.7680 | 0.9210 | 0.9733 | 0.9793 | 24.0 |

Paired bootstrap of mAP50-95 (2000 resamples, test images only):
- native vs baseline: +0.0031, CI [-0.0009, +0.0066], p 0.07. This is the recipe contribution.
- full vs native: +0.0026, CI [-0.0009, +0.0062], p 0.07. This is the architecture contribution.
- full vs baseline: +0.0056, CI [+0.0018, +0.0094], p 0.

Reading: the +0.0056 splits roughly in half between recipe (patience 14 + soup) and architecture. Neither half is significant on its own with one seed. The architecture gain sits in mAP75 (+0.0033 over native) and AR100 (+0.0057). The native model wins AP_M. Val overstated the architecture gap (+0.005 on val vs +0.0026 on test). Next: seeds 7 and 123 for both full and native.

## 2026-12-09 — Quality Refine `full`, seeds 7 and 123 (3 seeds in total)

Runs `rfdetr_m_quality_refine_s7_a100_20261208_152320` (soup 22/18/20/28/35, beta 0.28) and
`rfdetr_m_quality_refine_s123_a100_20261208_152739` (soup 24/23/18/22/20/16, beta 0.32). Same code and recipe as seed 42.
Test: `common-coco-v8-640-b1` / `df75f95b43af`, A100-SXM4-40GB, baseline re-scored 0.8815 in both calls.
Seed 42 was scored under `0aa9fb4ee968` (evaluator source hash differs; baseline accuracy identical).

| Seed | Val | mAP50-95 | Δ vs baseline | Bootstrap 95% CI (2000) | mAP75 | AP_M | AR100 | P@0.55 | R@0.55 |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.8822 | 0.8871 | +0.0056 | [+0.0018, +0.0094] | 0.9607 | 0.7680 | 0.9210 | 0.9733 | 0.9793 |
| 7 | 0.8821 | 0.8857 | +0.0042 | [+0.0011, +0.0077] | 0.9586 | 0.7652 | 0.9198 | 0.9730 | 0.9780 |
| 123 | 0.8821 | 0.8863 | +0.0048 | [+0.0015, +0.0078] | 0.9593 | 0.7645 | 0.9227 | 0.9706 | 0.9798 |
| Mean ± SD | | 0.8864 ± 0.0007 | +0.0049 | | 0.9595 | 0.7659 | 0.9212 | 0.9723 | 0.9790 |

Latency (`modal_latency_quality_refine.py`, 5 alternating rounds in one container, ratio of medians applied to the archived
22.5 ms baseline): seed 7 ×1.133 = 25.48 ms, seed 123 ×1.149 = 25.86 ms. Raw baseline latency on A100-SXM4-40GB ranges 17.7-29.6 ms
between Modal hosts, so never put a raw latency next to 22.5 ms. Requesting `A100-40GB` can still return an 80GB card.

Reading: the gain of architecture + recipe over the archived baseline repeats in every seed, but the baseline arm has one seed and
patience 10 without soup. Against the single native control (0.8846) the gaps are only +0.0026/+0.0011/+0.0017 (mean +0.0018), so the
architecture effect is not established. Next: `native` seeds 7 and 123. Precision at 0.55 drops in every seed; F1 is unchanged.
