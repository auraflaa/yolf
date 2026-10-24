"""
Lightweight benchmark CLI. Zero heavy dependencies — only numpy + stdlib.

Accepts pre-computed prediction JSON files (the raw pipeline output format)
or runs pipeline directly if torch/ultralytics are available.

Usage:
    # From pre-computed prediction files (lightweight — only numpy needed)
    python -m src.evaluation \\
        --dataset visdrone --data-dir /path/to/visdrone \\
        --predictions results_yolf.json results_yolf_a.json results_yolt.json

    # With optional output
    python -m src.evaluation \\
        --dataset visdrone --data-dir /path/to/visdrone \\
        --predictions results.json --output report.json --report-text report.txt

Prediction JSON format (matching pipeline output):
    {
        "img001.jpg": [
            {"bbox": [x, y, w, h], "label": "car", "score": "0.95"},
            {"bbox": [x, y, w, h], "label": "person", "score": "0.87"}
        ],
        ...
    }

Ground truth JSON format (matching dataset loader output):
    {
        "img001.jpg": [
            {"label": "car", "bbox": [x, y, w, h]}
        ],
        ...
    }
"""

import os
import sys
import json
import argparse

import numpy as np

from .ap import evaluate_ap, compute_map
from .report import EvalReport
from .size_metrics import compute_ap_by_size
from .pr_curve import compute_pr_curve


def _norm_predictions(raw_preds):
    """Normalize raw pipeline predictions to eval-ready format (score: str->float)."""
    norm = {}
    for fname, boxes in raw_preds.items():
        norm[fname] = {"bounding_boxes": []}
        for box in boxes:
            norm[fname]["bounding_boxes"].append({
                "label": box["label"],
                "bbox": box["bbox"],
                "score": float(box["score"]),
            })
    return norm


def _load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def _export_groundtruth(args):
    """Load a dataset and dump ground truth as JSON, then exit."""
    from .datasets import load_dataset
    print(f"Loading dataset '{args.dataset}' from: {args.data_dir}")
    ds = load_dataset(args.dataset, args.data_dir)
    gt = ds.load()
    print(f"  Extracted {len(gt)} images, {sum(len(v) for v in gt.values())} ground truth objects")
    print(f"  Classes: {ds.classes}")

    output_path = args.export_gt
    with open(output_path, "w") as f:
        json.dump(gt, f, indent=2)
    print(f"Ground truth written to: {output_path}")
    print(f"Testers can now use: python -m src.evaluation --groundtruth {output_path} --predictions ...")


def run_benchmark(args):
    print(f"Dataset: {args.dataset}")
    print(f"Data dir: {args.data_dir}")

    gt = None
    if args.groundtruth:
        print(f"Loading ground truth from: {args.groundtruth}")
        gt = _load_json(args.groundtruth)
    elif args.data_dir:
        from .datasets import load_dataset
        ds = load_dataset(args.dataset, args.data_dir)
        gt = ds.load()
        print(f"  Loaded {len(gt)} images, {sum(len(v) for v in gt.values())} ground truth objects")
        print(f"  Classes: {ds.classes}")
    else:
        print("ERROR: --data-dir or --groundtruth required")
        sys.exit(1)

    labels = set()
    for objs in gt.values():
        for obj in objs:
            labels.add(obj["label"])
    print(f"  Unique classes in GT: {sorted(labels)}")

    results = {}

    for pred_path in args.predictions:
        strategy_name = os.path.splitext(os.path.basename(pred_path))[0]
        print(f"\n--- {strategy_name} ---")

        raw_preds = _load_json(pred_path)
        preds = _norm_predictions(raw_preds)

        n_imgs = len(preds)
        n_preds = sum(len(v["bounding_boxes"]) for v in preds.values())
        print(f"  {n_imgs} images, {n_preds} predictions")

        common = set(preds.keys()) & set(gt.keys())
        if len(common) < len(gt):
            missing = len(gt) - len(common)
            print(f"  WARNING: {missing} GT images have no predictions (will count as FN)")

        if args.mode == "map":
            result = compute_map(preds, gt)
            results[strategy_name] = result
        else:
            ap, prec, rec, f1 = evaluate_ap(preds, gt, args.iou_threshold)
            results[strategy_name] = {
                "AP": ap,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }

        if args.size_metrics:
            size_aps = compute_ap_by_size(preds, gt, args.iou_threshold)
            results[strategy_name].update(size_aps)
            print(f"  AP_small:  {size_aps.get('AP_small', 0):.4f}")
            print(f"  AP_medium: {size_aps.get('AP_medium', 0):.4f}")
            print(f"  AP_large:  {size_aps.get('AP_large', 0):.4f}")

    print("\n" + "=" * 60)
    if args.mode == "map":
        print(f"{'Strategy':<20s} {'mAP':>8s} {'mAP@50':>8s} {'mAP@75':>8s}")
        print("-" * 60)
        for name, r in results.items():
            print(f"{name:<20s} {r['mAP']:8.4f} {r['mAP50']:8.4f} {r['mAP75']:8.4f}")
        print("-" * 60)

        if args.per_class:
            for name, r in results.items():
                print(f"\n--- {name} per-class ---")
                report = EvalReport(r)
                print(report.text_summary())
    else:
        print(f"{'Strategy':<20s} {'AP@N':>8s} {'Prec':>8s} {'Rec':>8s} {'F1':>8s}")
        print("-" * 60)
        for name, r in results.items():
            print(f"{name:<20s} {r['AP']:8.4f} {r['precision']:8.4f} "
                  f"{r['recall']:8.4f} {r['f1']:8.4f}")
        print("-" * 60)

    if args.output_json:
        serializable = {}
        for name, r in results.items():
            clean = {}
            for k, v in r.items():
                if isinstance(v, (np.floating, float)):
                    clean[k] = float(v)
                elif isinstance(v, (np.integer, int)):
                    clean[k] = int(v)
                else:
                    clean[k] = v
            serializable[name] = clean

        with open(args.output_json, "w") as f:
            json.dump(serializable, f, indent=2)
        print(f"\nResults written to: {args.output_json}")

    if args.output_text:
        with open(args.output_text, "w") as f:
            for name, r in results.items():
                f.write(f"=== {name} ===\n")
                if "mAP" in r:
                    f.write(f"mAP:    {r['mAP']:.4f}\n")
                    f.write(f"mAP@50: {r['mAP50']:.4f}\n")
                    f.write(f"mAP@75: {r['mAP75']:.4f}\n")
                else:
                    f.write(f"AP@{args.iou_threshold}: {r['AP']:.4f}\n")
                    f.write(f"Precision: {r['precision']:.4f}\n")
                    f.write(f"Recall:    {r['recall']:.4f}\n")
                    f.write(f"F1:        {r['f1']:.4f}\n")
                f.write("\n")
        print(f"Text report written to: {args.output_text}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Lightweight evaluation for YOLF/YOLF-A/YOLT detection results"
    )
    parser.add_argument("--dataset", type=str, default="visdrone",
                        choices=["visdrone", "dota", "xview", "tinyperson"],
                        help="Dataset name for loading ground truth (default: visdrone)")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Path to dataset root for loading ground truth via dataset loader")
    parser.add_argument("--groundtruth", type=str, default=None,
                        help="Path to pre-computed ground truth JSON file (alternative to --data-dir)")
    parser.add_argument("--export-gt", type=str, default=None,
                        help="Export ground truth JSON from --data-dir and exit (requires --data-dir)")
    parser.add_argument("--predictions", type=str, nargs="+", default=None,
                        help="Path(s) to prediction JSON file(s) from pipeline output")
    parser.add_argument("--mode", type=str, default="map", choices=["map", "ap"],
                        help="mAP across IoU [.50:.95] or AP at single threshold (default: map)")
    parser.add_argument("--iou-threshold", type=float, default=0.5,
                        help="IoU threshold for single-threshold AP mode (default: 0.5)")
    parser.add_argument("--size-metrics", action="store_true",
                        help="Compute AP by object size (small/medium/large)")
    parser.add_argument("--per-class", action="store_true",
                        help="Show per-class breakdown in output")
    parser.add_argument("--output-json", type=str, default=None,
                        help="Write results as JSON")
    parser.add_argument("--output-text", type=str, default=None,
                        help="Write results as text report")

    args = parser.parse_args()

    if args.export_gt:
        if not args.data_dir:
            print("ERROR: --data-dir required with --export-gt")
            sys.exit(1)
        _export_groundtruth(args)
        sys.exit(0)

    if not args.data_dir and not args.groundtruth:
        print("ERROR: Either --data-dir or --groundtruth must be provided")
        sys.exit(1)

    if not args.predictions:
        print("ERROR: --predictions required (unless --export-gt is used)")
        sys.exit(1)

    run_benchmark(args)


if __name__ == "__main__":
    main()
