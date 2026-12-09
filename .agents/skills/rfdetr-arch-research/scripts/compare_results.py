"""Compare common_evaluate.py result_<MODEL>.json files under one protocol.

Refuses to compare files whose protocol differs (protocol name/id, annotation hash, image-id
hash, evaluator source hash), because a metric gap across protocols is not a model gap.
Prints a markdown table of headline metrics with deltas vs the first file (the baseline) and
the per-class mAP50-95 changes, largest first.

Usage:
  python -X utf8 .claude/skills/rfdetr-arch-research/scripts/compare_results.py \
      <dir>/result_RFDETR_Medium.json <dir>/result_<NEW>.json [more...] [--out report.md]
"""
import argparse
import json
import sys
from pathlib import Path

METRICS = ("mAP50_95", "mAP50", "mAP75", "AP_medium", "AP_large", "AR100",
           "Precision", "Recall", "F1", "Parameters", "GFLOPs", "Latency")
LOWER_IS_BETTER = {"Parameters", "GFLOPs", "Latency"}
PROTOCOL_KEYS = ("name", "protocol_id", "annotation_sha256", "image_ids_sha256",
                 "evaluator_source_sha256", "num_test_images")


def load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data["_path"] = str(path)
    return data


def protocol_signature(result):
    proto = result.get("protocol", {})
    return {key: proto.get(key) for key in PROTOCOL_KEYS}


def per_class(result):
    rows = result.get("per_class") or []
    out = {}
    if isinstance(rows, dict):
        rows = [dict(v, **{"Class Name": k}) for k, v in rows.items()]
    for row in rows:
        name = row.get("Class Name") or row.get("class_name") or row.get("name")
        value = row.get("mAP50-95", row.get("mAP50_95"))
        if name is not None and value is not None:
            out[name] = float(value)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="first file is the baseline")
    ap.add_argument("--out", default="")
    ap.add_argument("--allow-protocol-mismatch", action="store_true",
                    help="print anyway, flagged; never use the output as a paper claim")
    ap.add_argument("--diagnose", type=int, default=0, metavar="N",
                    help="single-file mode: list the N weakest classes by mAP50-95 with mAP50/recall")
    args = ap.parse_args(argv)
    if args.diagnose:
        r = load(args.results[0])
        rows = r.get("per_class") or []
        if isinstance(rows, dict):
            rows = [dict(v, **{"Class Name": k}) for k, v in rows.items()]
        rows = sorted(rows, key=lambda x: float(x.get("mAP50-95", x.get("mAP50_95", 1))))
        out = [f"`{r['model_key']}`: mAP50-95 {r['mAP50_95']}, mAP50 {r['mAP50']}, mAP75 {r.get('mAP75')}, "
               f"AP_M {r.get('AP_medium')}, AP_L {r.get('AP_large')}\n",
               "| Class | mAP50-95 | mAP50 | Recall | AR100 | gap50→50-95 |", "|---|---|---|---|---|---|"]
        for x in rows[:args.diagnose]:
            m, m50 = float(x.get("mAP50-95", x.get("mAP50_95"))), float(x.get("mAP50", 0))
            out.append(f"| {x.get('Class Name')} | {m:.4f} | {m50:.4f} | {x.get('Recall', '-')} | "
                       f"{x.get('AR100', '-')} | {m50 - m:.4f} |")
        out.append("\nLarge gap with high mAP50 = boxes found but loose (localization), "
                   "low mAP50 = missed/confused objects.")
        text = "\n".join(out)
        print(text)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        return 0
    if len(args.results) < 2:
        raise SystemExit("need a baseline and at least one candidate")

    results = [load(p) for p in args.results]
    base = results[0]
    lines = []
    mismatches = []
    for r in results[1:]:
        a, b = protocol_signature(base), protocol_signature(r)
        diff = [k for k in PROTOCOL_KEYS if a[k] != b[k]]
        if diff:
            mismatches.append((r["model_key"], diff))
    if mismatches:
        msg = "; ".join(f"{key}: {', '.join(d)}" for key, d in mismatches)
        if not args.allow_protocol_mismatch:
            raise SystemExit(f"protocol mismatch vs baseline -> {msg}")
        lines.append(f"> WARNING: protocol mismatch ({msg}). Not comparable for claims.\n")

    sig = protocol_signature(base)
    lines.append(f"Protocol `{sig['name']}` / `{str(sig['protocol_id'])[:12]}`, "
                 f"{sig['num_test_images']} test images. Baseline: `{base['model_key']}`.\n")
    header = "| Metric | " + " | ".join(r["model_key"] for r in results) + " |"
    lines += [header, "|" + "---|" * (len(results) + 1)]
    for m in METRICS:
        cells = []
        b = base.get(m)
        for i, r in enumerate(results):
            v = r.get(m)
            if v is None:
                cells.append("-")
            elif i == 0 or b is None:
                cells.append(f"{v:.4f}" if isinstance(v, float) else str(v))
            else:
                d = v - b
                better = (d < 0) if m in LOWER_IS_BETTER else (d > 0)
                sign = "+" if d >= 0 else ""
                mark = "" if abs(d) < 1e-12 else (" ▲" if better else " ▼")
                cells.append(f"{v:.4f} ({sign}{d:.4f}){mark}")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")

    base_pc = per_class(base)
    for r in results[1:]:
        pc = per_class(r)
        common = sorted(set(base_pc) & set(pc), key=lambda c: pc[c] - base_pc[c])
        if not common:
            continue
        lines.append(f"\n**Per-class mAP50-95 change, {r['model_key']} vs {base['model_key']}** "
                     f"(worst 5 / best 5)\n")
        lines.append("| Class | Baseline | Candidate | Delta |")
        lines.append("|---|---|---|---|")
        picks = common[:5] + [c for c in common[-5:] if c not in common[:5]]
        for c in picks:
            lines.append(f"| {c} | {base_pc[c]:.4f} | {pc[c]:.4f} | {pc[c] - base_pc[c]:+.4f} |")
        wins = sum(pc[c] > base_pc[c] for c in common)
        lines.append(f"\nClasses improved: {wins}/{len(common)}.")

    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
