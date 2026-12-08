#!/usr/bin/env python3
"""Merge batch_infer results.json from num_shards runs and recompute means."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import get_mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard_dirs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    merged = {}
    for d in args.shard_dirs:
        path = os.path.join(d, "results.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for k, v in data.items():
            if k in ("mean", "click_statistics", "per_round_statistics"):
                continue
            if isinstance(v, dict) and "IoU" in v:
                merged[k] = v

    out = {"mean": get_mean(merged)}
    out.update(merged)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    m = out["mean"]
    print("merged_samples", len(merged))
    print("mean_iou", m.get("mean_iou"), "mean_dice", m.get("mean_dice"))


if __name__ == "__main__":
    main()
