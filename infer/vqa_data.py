"""Unified loaders for medical VQA benchmarks (pure MLLM eval, mode A)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from PIL import Image

DEFAULT_VQA_ROOT = Path("/share/home/huafuchen01/huangwei/XiongYiming/data/VQA")


def _as_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "P"):
        return img.convert("RGB")
    # PathVQA often ships CMYK
    return img.convert("RGB")


def _closed_like(answer: str, answer_type: Optional[str] = None) -> bool:
    if answer_type:
        t = str(answer_type).strip().upper()
        if t in {"CLOSED", "YES/NO", "YESNO", "BINARY"}:
            return True
        if t in {"OPEN", "FREE-FORM", "FREEFORM", "OTHER"}:
            return False
    a = (answer or "").strip().lower()
    return a in {"yes", "no", "y", "n"}


def load_vqa_rad(root: Path, split: str = "test") -> List[Dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(str(root / "VQA-RAD"))[split]
    out = []
    for i, ex in enumerate(ds):
        ans = str(ex["answer"]).strip()
        out.append(
            {
                "id": f"vqarad_{split}_{i}",
                "dataset": "VQA-RAD",
                "split": split,
                "question": str(ex["question"]).strip(),
                "answer": ans,
                "answer_type": "CLOSED" if _closed_like(ans) else "OPEN",
                "image": _as_rgb(ex["image"]),
                "image_path": None,
            }
        )
    return out


def load_path_vqa(root: Path, split: str = "test") -> List[Dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(str(root / "PathVQA"))[split]
    out = []
    for i, ex in enumerate(ds):
        ans = str(ex["answer"]).strip()
        out.append(
            {
                "id": f"pathvqa_{split}_{i}",
                "dataset": "PathVQA",
                "split": split,
                "question": str(ex["question"]).strip(),
                "answer": ans,
                "answer_type": "CLOSED" if _closed_like(ans) else "OPEN",
                "image": _as_rgb(ex["image"]),
                "image_path": None,
            }
        )
    return out


def load_slake(
    root: Path,
    split: str = "test",
    lang: str = "en",
) -> List[Dict[str, Any]]:
    path = root / "SLAKE" / f"{split}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    img_root = root / "SLAKE" / "imgs"
    out = []
    for i, ex in enumerate(data):
        if lang and ex.get("q_lang") != lang:
            continue
        img_name = ex["img_name"]
        img_path = img_root / img_name
        ans = str(ex.get("answer", "")).strip()
        at = ex.get("answer_type")
        out.append(
            {
                "id": f"slake_{split}_{ex.get('qid', i)}",
                "dataset": "SLAKE",
                "split": split,
                "question": str(ex["question"]).strip(),
                "answer": ans,
                "answer_type": str(at).upper() if at else ("CLOSED" if _closed_like(ans) else "OPEN"),
                "image": None,
                "image_path": str(img_path),
                "modality": ex.get("modality"),
                "location": ex.get("location"),
            }
        )
    return out


def load_vqa_benchmarks(
    root: Path | str = DEFAULT_VQA_ROOT,
    datasets: Optional[List[str]] = None,
    split: str = "test",
    slake_lang: str = "en",
) -> List[Dict[str, Any]]:
    root = Path(root)
    want = datasets or ["VQA-RAD", "PathVQA", "SLAKE"]
    samples: List[Dict[str, Any]] = []
    for name in want:
        key = name.strip().lower().replace("_", "-")
        if key in {"vqa-rad", "vqarad", "rad"}:
            samples.extend(load_vqa_rad(root, split=split))
        elif key in {"pathvqa", "path-vqa"}:
            samples.extend(load_path_vqa(root, split=split))
        elif key in {"slake"}:
            samples.extend(load_slake(root, split=split, lang=slake_lang))
        else:
            raise ValueError(f"Unknown VQA dataset: {name}")
    return samples


def shard_samples(samples: List[Dict[str, Any]], num_shards: int, shard_id: int) -> List[Dict[str, Any]]:
    if num_shards <= 1:
        return samples
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"shard_id {shard_id} out of range for num_shards={num_shards}")
    return [s for i, s in enumerate(samples) if i % num_shards == shard_id]


def iter_image(sample: Dict[str, Any]) -> Image.Image:
    if sample.get("image") is not None:
        return sample["image"]
    path = sample.get("image_path")
    if not path:
        raise FileNotFoundError(f"sample {sample.get('id')} has no image")
    return _as_rgb(Image.open(path))
