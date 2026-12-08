#!/usr/bin/env python3
"""Pure MLLM VQA evaluation on VQA-RAD / PathVQA / SLAKE (mode A: no SAM / no clicks)."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from tqdm import tqdm

from mllm_engine import MLLMEngine
from vqa_data import DEFAULT_VQA_ROOT, iter_image, load_vqa_benchmarks, shard_samples
from vqa_metrics import extract_pred_answer, is_correct, score_records

SYSTEM_PROMPT = (
    "You are a medical visual question answering assistant. "
    "Answer the question about the medical image. "
    "Output only the final short answer. "
    "Do not use <think> or <action> tags. Do not explain."
)

USER_TEMPLATE = (
    "{question}\n\n"
    "Return only the answer. "
    "Prefer a single word or short phrase. "
    "For yes/no questions, reply with yes or no only. "
    "Do not write reasoning."
)


def parse_args():
    p = argparse.ArgumentParser(description="Batch medical VQA inference (pure MLLM)")
    p.add_argument("--vqa_root", type=str, default=str(DEFAULT_VQA_ROOT))
    p.add_argument(
        "--datasets",
        type=str,
        default="VQA-RAD,PathVQA,SLAKE",
        help="Comma-separated: VQA-RAD,PathVQA,SLAKE",
    )
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--slake_lang", type=str, default="en")
    p.add_argument("--mllm_path", type=str, required=True)
    p.add_argument("--results_dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="If >0, only first N samples after shard")
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no_resume", action="store_false", dest="resume")
    return p.parse_args()


def _pred_path(results_dir: Path) -> Path:
    return results_dir / "predictions.jsonl"


def _load_done_ids(path: Path) -> Set[str]:
    done = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                continue
    return done


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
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


def run_one(engine: MLLMEngine, sample: Dict[str, Any]) -> Dict[str, Any]:
    image = iter_image(sample)
    # Prefer path for SLAKE (avoids re-encode); else pass PIL
    image_arg = sample.get("image_path") or image
    question = sample["question"]
    user_prompt = USER_TEMPLATE.format(question=question)

    engine.init_session(SYSTEM_PROMPT)
    out = engine.chat(
        user_prompt=user_prompt,
        image_path=image_arg,
        is_first_turn=True,
        use_history=False,
    )
    raw = out.get("raw") or ""
    pred = extract_pred_answer(raw)
    gold = sample["answer"]
    row = {
        "id": sample["id"],
        "dataset": sample["dataset"],
        "split": sample["split"],
        "question": question,
        "answer": gold,
        "answer_type": sample.get("answer_type"),
        "pred_raw": raw,
        "pred_answer": pred,
        "correct": is_correct(pred, gold),
    }
    return row


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    pred_file = _pred_path(results_dir)

    ds_names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    samples = load_vqa_benchmarks(
        root=args.vqa_root,
        datasets=ds_names,
        split=args.split,
        slake_lang=args.slake_lang,
    )
    samples = shard_samples(samples, args.num_shards, args.shard_id)
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    done = _load_done_ids(pred_file) if args.resume else set()
    if not args.resume and pred_file.exists():
        pred_file.unlink()

    todo = [s for s in samples if s["id"] not in done]
    print(
        f"VQA eval: datasets={ds_names} split={args.split} "
        f"shard={args.shard_id}/{args.num_shards} "
        f"total_shard={len(samples)} done={len(done)} todo={len(todo)}"
    )
    meta = {
        "mllm_path": args.mllm_path,
        "datasets": ds_names,
        "split": args.split,
        "slake_lang": args.slake_lang,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "max_new_tokens": args.max_new_tokens,
    }
    (results_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if not todo:
        print("Nothing to do; scoring existing predictions.")
    else:
        engine = MLLMEngine(model_path=args.mllm_path, device=args.device)
        engine.gen_config.max_new_tokens = args.max_new_tokens

        t0 = time.time()
        for sample in tqdm(todo, desc=f"shard{args.shard_id}"):
            try:
                row = run_one(engine, sample)
            except Exception as e:
                row = {
                    "id": sample["id"],
                    "dataset": sample["dataset"],
                    "split": sample["split"],
                    "question": sample["question"],
                    "answer": sample["answer"],
                    "answer_type": sample.get("answer_type"),
                    "pred_raw": "",
                    "pred_answer": "",
                    "correct": False,
                    "error": repr(e),
                }
            _append_jsonl(pred_file, row)
        print(f"Finished {len(todo)} samples in {time.time() - t0:.1f}s")

    # score this shard's predictions (may be partial vs full benchmark)
    rows = _read_jsonl(pred_file)
    summary = score_records(rows)
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {pred_file} and {summary_path}")


if __name__ == "__main__":
    # Avoid tokenizer fork warnings in workers
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
