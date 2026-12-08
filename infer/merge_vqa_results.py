#!/usr/bin/env python3
"""Merge sharded VQA prediction jsonl files and write overall summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from vqa_metrics import score_records


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--shard_dirs", nargs="+", required=True)
    p.add_argument("--output_dir", required=True)
    return p.parse_args()


def read_jsonl(path: Path) -> List[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    by_id: Dict[str, dict] = {}
    for d in args.shard_dirs:
        rows = read_jsonl(Path(d) / "predictions.jsonl")
        for r in rows:
            by_id[r["id"]] = r

    merged = sorted(by_id.values(), key=lambda x: x["id"])
    pred_path = out / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = score_records(merged)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"merged_n={len(merged)}")
    print(json.dumps(summary, indent=2))
    print(f"wrote {pred_path}")


if __name__ == "__main__":
    main()
