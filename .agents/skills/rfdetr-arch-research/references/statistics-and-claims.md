# Is the gain real? Decision rules and wording

## Two separate sources of noise

1. **Training-seed noise**: retrain the same recipe and you get a different model. **There is
   no clean seed-SD estimate yet.** The decoupled V2–V9 runs (0.8801–0.8846, v7) were
   *different recipe variants* (eiou1, soft quality, classwise, recovery…), not seed repeats,
   so their spread is an upper-bound hint, not an SD. The validation plateau wobbles by
   ≈0.001 between epochs, so "best epoch" alone is partly luck. Until 3 seeds of one recipe
   exist, assume a seed SD of about 0.001–0.002 and say it is an assumption.
2. **Test-sample noise**: the 1,481 test images are one draw. The paired bootstrap
   (`scripts/paired_bootstrap.py`) measures this. For the decoupled v2 run (+0.0028) the 95% CI
   was about [-0.0007, +0.0056], so not significant from one seed even before seed noise.

The bootstrap does not see seed noise, and one seed does not see test-sample noise. A claim
needs both.

## Decision rule

| Evidence | Verdict | Wording |
|---|---|---|
| 1 seed, \|Δ\| < 0.003 | inconclusive | "no detectable difference from the baseline (Δ = +0.0005, single seed)" |
| 1 seed, Δ ≥ 0.003, bootstrap CI excludes 0 | promising, not established | "a single run improved by …; we did not test whether this holds across seeds" |
| ≥3 seeds per arm, mean Δ > 2 × pooled seed SD, and every seed's bootstrap CI or the pooled-prediction CI excludes 0 | improvement | "improves mAP50-95 by x ± s (mean ± SD over n seeds)" |
| Mean Δ < 0 or CI centred near 0 after 3 seeds | no improvement | report it as a negative result (still useful for the paper's ablation) |

Baseline seeds: right now only seed 42 of the baseline exists (run
`rfdetr_m_baseline_a100_20260924_155035`, patience 10). A multi-seed comparison needs baseline
seeds too (same script `modal_rfdetr_m_baseline.py`, `--seed 7`, `--seed 123`). Otherwise you
compare a seed distribution with a single point. Say this to the user before they spend 3
runs on the variant only. Match the variant's recipe: if the variant used patience 14, run the
baseline seeds with `--patience 14` too, or disclose the difference.

## Recipe confounds: check before attributing a gain to the architecture

Diff the variant's `experiment_config.json` against the baseline's (`BASELINE_RECORDED_CONFIG`
in `modal_rfdetr_m_aspp_egm_dqcd.py`). List every difference that is not the technique:
patience, epochs, lr or param groups, loss reweighting (class balance), weight averaging
or soup, score fusion tuned on val, resolution. Each one is a possible cause of Δ. Example:
decoupled v2 differs from the baseline in patience (14 vs 10), class-balanced IA-BCE, and a
validation-selected EMA soup that the baseline never got. Its +0.0028 cannot be credited to the
decoupled head until the baseline gets the same patience and soup. Put the confounds in the
reply and in the paper text. If they matter, propose the control run.

## Bootstrap settings

Use `--n-boot 300` for a quick look, and `--n-boot 2000` (the default) for any number that
goes into the paper or the experiment log. Record n-boot and seed with the CI.

For seed counts beyond 3, or a formal test across seeds (Welch t on per-seed mAP, or a
mixed model), use the `statistical-power` and `statistical-analysis` skills.

## Never

- Select anything (epoch, soup, beta, threshold, which seed to report) using the test split.
- Report the best of N seeds as "the" result. Report all seeds, or mean ± SD.
- Compare across protocol versions, or compare a variant evaluated today with a baseline
  result from a different `evaluator_source_sha256`.
- Call +0.0005 an improvement, whatever the per-class table looks like. With 32 classes,
  about half will go up by chance (the decoupled run improved 16/32).

## Ablation layout

For a model with k techniques, the minimal table is: baseline, full, and k leave-one-out
variants (`no_<x>`), same recipe and seeds. Use the feature flags of the single patch file.
Leave-one-out tests whether each part is needed. Add-one-in (baseline + one technique) tests
whether it helps alone. Pick based on the paper's claim, and use `experimental-design` if
the user wants a factorial design.

## Results paragraph template

Write paper text in English (international venue) unless the user asks otherwise. Explain it
to the user in their language. Skeleton, which works for positive, null and inconclusive results:

> Under the shared COCO protocol (<protocol name>, <N> test images, COCOeval, conf 0,
> ≤100 detections, 640×640), <variant> reached mAP50-95 <x> versus <baseline y> for the
> RF-DETR-M baseline (Δ = <±d>; paired image-level bootstrap 95% CI [<lo>, <hi>], <B>
> resamples; <n> training seed(s) per model). <Where the change shows up: AP_M, AP_L, mAP50,
> mAP75, AR100 — including metrics that fell>. <Recipe differences besides the architecture>.
> <Verdict sentence matching the decision rule: "We therefore observe no detectable
> difference" / "This single-seed gain is suggestive but not established" / "improves by …
> across n seeds">. <Cost: ΔParams, ΔGFLOPs, latency from the same evaluation call>.

## Reporting checklist for the paper

- Protocol name and id, test image count, evaluator (COCOeval), conf 0, max det 100, 640, batch 1.
- Per variant: mAP50-95, mAP50, mAP75, AP_M, AP_L, AR100, Params (M), GFLOPs (thop MACs/1e9),
  latency (ms, same-call A100), seeds, mean ± SD.
- The adaptations from each source paper (from the patch docstring).
- Negative results, stated plainly.
