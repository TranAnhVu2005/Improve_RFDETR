"""Paired image-level bootstrap of the COCO mAP difference between two detectors.

Both prediction files must come from common_evaluate.py on the same test split
(``<MODEL>_coco_predictions.json.gz`` next to ``result_<MODEL>.json``). COCOeval matching
is run once per model; each bootstrap replicate then re-accumulates precision with image
weights (how often each test image was drawn), which is exactly what COCOeval would give on
a test set that contains those duplicated images. The same draw is used for both models, so
the interval is for the *paired* difference.

Usage (repository root, local venv that has pycocotools + numpy):
  .venv_modal310/Scripts/python.exe -X utf8 .claude/skills/rfdetr-arch-research/scripts/paired_bootstrap.py \
      --gt dataset_v2/test/_annotations.coco.json \
      --baseline <dir>/RFDETR_Medium_coco_predictions.json.gz \
      --candidate <dir>/<NEW>_coco_predictions.json.gz \
      --n-boot 2000 --seed 0 --out <dir>/paired_bootstrap.json
"""
import argparse
import contextlib
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

MAX_DET = 100


def load_predictions(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("predictions", data.get("annotations", []))
    return data


def evaluate(coco_gt, predictions):
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(predictions) if predictions else COCO()
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [1, 10, MAX_DET]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev


def flatten(ev):
    """Per category: detection arrays in COCO's sorted order plus per-image GT counts."""
    p = ev.params
    img_index = {img_id: i for i, img_id in enumerate(p.imgIds)}
    n_area, n_img = len(p.areaRng), len(p.imgIds)
    area_all = 0  # p.areaRngLbl[0] == "all"
    per_cat = []
    for k, _cat in enumerate(p.catIds):
        entries = [ev.evalImgs[k * n_area * n_img + area_all * n_img + i] for i in range(n_img)]
        det_img, scores, dtm, dtig = [], [], [], []
        gt_count = np.zeros(n_img, dtype=np.int64)
        for e in entries:
            if e is None:
                continue
            i = img_index[e["image_id"]]
            gt_count[i] = int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0))
            s = np.asarray(e["dtScores"][:MAX_DET], dtype=np.float64)
            if s.size:
                det_img.append(np.full(s.size, i, dtype=np.int64))
                scores.append(s)
                dtm.append(np.asarray(e["dtMatches"])[:, :MAX_DET])
                dtig.append(np.asarray(e["dtIgnore"])[:, :MAX_DET])
        if det_img:
            det_img = np.concatenate(det_img)
            scores = np.concatenate(scores)
            order = np.argsort(-scores, kind="mergesort")
            dtm = np.concatenate(dtm, axis=1)[:, order]
            dtig = np.concatenate(dtig, axis=1)[:, order].astype(bool)
            det_img = det_img[order]
            tps = np.logical_and(dtm != 0, ~dtig)
            fps = np.logical_and(dtm == 0, ~dtig)
        else:
            t = len(p.iouThrs)
            det_img = np.zeros(0, dtype=np.int64)
            tps = fps = np.zeros((t, 0), dtype=bool)
        per_cat.append({"det_img": det_img, "tps": tps, "fps": fps, "gt_count": gt_count})
    return per_cat


def weighted_map(per_cat, weights, rec_thrs):
    """COCO AP (area=all, maxDet=100) per IoU threshold, averaged over categories with GT."""
    per_iou = []
    for cat in per_cat:
        npig = float(np.dot(cat["gt_count"], weights))
        if npig == 0:
            continue
        w = weights[cat["det_img"]].astype(np.float64)
        keep = w > 0
        t_count = cat["tps"].shape[0]
        q_all = np.zeros((t_count, len(rec_thrs)))
        if keep.any():
            w = w[keep]
            tp = np.cumsum(cat["tps"][:, keep] * w, axis=1)
            fp = np.cumsum(cat["fps"][:, keep] * w, axis=1)
            for t in range(t_count):
                rc = tp[t] / npig
                pr = tp[t] / (tp[t] + fp[t] + np.spacing(1))
                pr = np.maximum.accumulate(pr[::-1])[::-1]
                idx = np.searchsorted(rc, rec_thrs, side="left")
                valid = idx < pr.size
                q_all[t, valid] = pr[idx[valid]]
        per_iou.append(q_all.mean(axis=1))
    if not per_iou:
        return np.nan, np.nan
    per_iou = np.stack(per_iou)          # (K, T)
    return float(per_iou.mean()), float(per_iou[:, 0].mean())   # mAP50-95, mAP50


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, help="test _annotations.coco.json used by common_evaluate")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(args.gt)
    evals = {name: evaluate(coco_gt, load_predictions(path))
             for name, path in (("baseline", args.baseline), ("candidate", args.candidate))}
    for ev in evals.values():
        if list(ev.params.imgIds) != list(evals["baseline"].params.imgIds):
            raise SystemExit("image id sets differ between runs")
    rec_thrs = evals["baseline"].params.recThrs
    flat = {name: flatten(ev) for name, ev in evals.items()}
    n_img = len(evals["baseline"].params.imgIds)

    ones = np.ones(n_img, dtype=np.int64)
    point = {name: weighted_map(flat[name], ones, rec_thrs) for name in flat}
    for name, ev in evals.items():   # self-check against COCOeval itself
        if abs(point[name][0] - ev.stats[0]) > 1e-6 or abs(point[name][1] - ev.stats[1]) > 1e-6:
            raise SystemExit(f"re-accumulation mismatch for {name}: {point[name]} vs {ev.stats[:2]}")

    rng = np.random.default_rng(args.seed)
    deltas = np.empty((args.n_boot, 2))
    for b in range(args.n_boot):
        weights = np.bincount(rng.integers(0, n_img, n_img), minlength=n_img)
        base = weighted_map(flat["baseline"], weights, rec_thrs)
        cand = weighted_map(flat["candidate"], weights, rec_thrs)
        deltas[b] = (cand[0] - base[0], cand[1] - base[1])

    def summary(col, observed):
        d = deltas[:, col]
        lo, hi = np.percentile(d, [2.5, 97.5])
        return {"observed_delta": round(observed, 6), "boot_mean": round(float(d.mean()), 6),
                "ci95": [round(float(lo), 6), round(float(hi), 6)],
                "p_delta_le_0": round(float(np.mean(d <= 0)), 4)}

    report = {
        "n_images": n_img, "n_boot": args.n_boot, "seed": args.seed,
        "baseline": {"file": str(args.baseline), "mAP50_95": round(point["baseline"][0], 6),
                     "mAP50": round(point["baseline"][1], 6)},
        "candidate": {"file": str(args.candidate), "mAP50_95": round(point["candidate"][0], 6),
                      "mAP50": round(point["candidate"][1], 6)},
        "delta_mAP50_95": summary(0, point["candidate"][0] - point["baseline"][0]),
        "delta_mAP50": summary(1, point["candidate"][1] - point["baseline"][1]),
        "note": ("Test-image resampling only: it shows whether the gap is robust to which test images "
                 "were drawn. It does NOT capture training-seed variance; use multiple seeds for that."),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
