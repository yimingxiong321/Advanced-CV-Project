"""Answer normalization and accuracy for medical VQA (exact-match style)."""
from __future__ import annotations

import re
import string
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional


_ARTICLES = {"a", "an", "the"}
_PUNCT_TABLE = str.maketrans({c: " " for c in string.punctuation})


def normalize_answer(text: str) -> str:
    if text is None:
        return ""
    s = str(text).strip().lower()
    # drop residual think / action blocks if model leaks them
    s = re.sub(r"<think>.*?</think>", " ", s, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<action>.*?</action>", " ", s, flags=re.DOTALL | re.IGNORECASE)
    s = s.translate(_PUNCT_TABLE)
    toks = [t for t in s.split() if t and t not in _ARTICLES]
    s = " ".join(toks).strip()
    # common yes/no variants
    if s in {"y", "yes", "true", "correct"}:
        return "yes"
    if s in {"n", "no", "false", "incorrect"}:
        return "no"
    return s


def extract_pred_answer(raw: str) -> str:
    """Prefer free-form answer text after optional <think> block."""
    if raw is None:
        return ""
    text = str(raw).strip()
    m = re.search(r"<think>.*?</think>\s*(.*)$", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    else:
        # unclosed think: try explicit answer cue inside / after the draft
        cue = re.search(
            r"(?:final answer|answer)\s*[:：]\s*(.+)$",
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        if cue:
            text = cue.group(1).strip()
        else:
            # drop unfinished think draft rather than scoring the reasoning
            text = re.sub(r"^<think>.*", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    # strip leftover action blocks
    text = re.sub(r"<action>.*?</action>", " ", text, flags=re.DOTALL | re.IGNORECASE).strip()
    # take first non-empty line as answer (avoid long rambling)
    for line in text.splitlines():
        line = line.strip().strip('"').strip("'")
        if line and not line.lower().startswith("<think"):
            return line
    return text.strip()


def is_correct(pred: str, gold: str) -> bool:
    return normalize_answer(pred) == normalize_answer(gold)


def score_records(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """records need: dataset, answer, pred (or pred_answer), optional answer_type."""
    by_ds = defaultdict(lambda: {"n": 0, "correct": 0, "closed_n": 0, "closed_correct": 0, "open_n": 0, "open_correct": 0})
    total_n = total_c = 0
    for r in records:
        ds = r.get("dataset", "unknown")
        gold = r.get("answer", "")
        pred = r.get("pred_answer", r.get("pred", ""))
        ok = bool(r.get("correct")) if "correct" in r else is_correct(pred, gold)
        at = str(r.get("answer_type") or "").upper()
        closed = at in {"CLOSED", "YES/NO", "YESNO", "BINARY"} or normalize_answer(gold) in {"yes", "no"}

        bucket = by_ds[ds]
        bucket["n"] += 1
        bucket["correct"] += int(ok)
        if closed:
            bucket["closed_n"] += 1
            bucket["closed_correct"] += int(ok)
        else:
            bucket["open_n"] += 1
            bucket["open_correct"] += int(ok)
        total_n += 1
        total_c += int(ok)

    def _acc(c, n):
        return (c / n) if n else None

    per_dataset = {}
    for ds, b in sorted(by_ds.items()):
        per_dataset[ds] = {
            "n": b["n"],
            "accuracy": _acc(b["correct"], b["n"]),
            "closed_n": b["closed_n"],
            "closed_accuracy": _acc(b["closed_correct"], b["closed_n"]),
            "open_n": b["open_n"],
            "open_accuracy": _acc(b["open_correct"], b["open_n"]),
        }

    return {
        "n": total_n,
        "accuracy": _acc(total_c, total_n),
        "per_dataset": per_dataset,
    }
