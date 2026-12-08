"""
Convert Angelou0516/BKAI-IGH_NeoPolyp (HuggingFace parquet) to UniBiomed-style layout
for IBISAgent batch inference.

Input:  HF dataset with columns image, mask, image_id, split, has_polyp
Output: {output_dir}/NeoPolyp/{split}.json, {split}/, {split}_mask/
"""
import argparse
import json
from pathlib import Path

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

DEFAULT_PROMPT = "colon polyp in endoscopy image"


def load_split(source: str, split: str):
    source_path = Path(source)
    if source_path.is_dir():
        data_dir = source_path / "data"
        if data_dir.is_dir():
            return load_dataset("parquet", data_dir=str(data_dir), split=split)
        return load_dataset(str(source_path), split=split)
    return load_dataset(source, split=split)


def convert(output_dir: str, split: str = "test", prompt: str = DEFAULT_PROMPT, source: str = "Angelou0516/BKAI-IGH_NeoPolyp"):
    dataset_root = Path(output_dir) / "NeoPolyp"
    image_dir = dataset_root / split
    mask_dir = dataset_root / f"{split}_mask"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    ds = load_split(source, split)
    annotations = []

    for idx, row in enumerate(tqdm(ds, desc=f"Converting {split}")):
        image_id = row["image_id"]
        file_name = f"{image_id}.png"
        mask_file = f"{image_id}_mask.png"

        image_path = image_dir / file_name
        mask_path = mask_dir / mask_file

        row["image"].convert("RGB").save(image_path)
        row["mask"].convert("L").save(mask_path)

        annotations.append({
            "id": idx,
            "split": split,
            "file_name": file_name,
            "mask_file": mask_file,
            "sentences": [{"sent": prompt}],
        })

    json_path = dataset_root / f"{split}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"annotations": annotations}, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(annotations)} samples to {dataset_root}")
    print(f"  JSON:  {json_path}")
    print(f"  Images: {image_dir}")
    print(f"  Masks:  {mask_dir}")


def main():
    parser = argparse.ArgumentParser(description="Convert HF NeoPolyp to UniBiomed format")
    parser.add_argument("--output_dir", type=str, required=True, help="UniBiomed root, e.g. data/UniBiomed")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--source", type=str, default="Angelou0516/BKAI-IGH_NeoPolyp",
                        help="HF repo id or local download path")
    args = parser.parse_args()
    convert(args.output_dir, args.split, args.prompt, args.source)


if __name__ == "__main__":
    main()
