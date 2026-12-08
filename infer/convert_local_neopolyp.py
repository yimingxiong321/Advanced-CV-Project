"""
Convert local HuggingFace NeoPolyp dataset (parquet) to UniBiomed-style layout.
Reads directly from local parquet files without using `datasets` library.
"""
import argparse
import json
import io
import sys
from pathlib import Path
from PIL import Image

DEFAULT_PROMPT = "colon polyp in endoscopy image"


def find_parquet_files(root: Path, split: str):
    """Find parquet files for a given split in the dataset directory."""
    candidates = []
    for path in root.rglob(f"{split}-*.parquet"):
        candidates.append(path)
    return sorted(candidates)


def read_parquet_with_fallback(path: Path):
    """Try multiple methods to read a parquet file."""
    # Method 1: pandas (best if available)
    try:
        import pandas as pd
        df = pd.read_parquet(path)
        return df
    except Exception as e1:
        print(f"[WARN] pandas read_parquet failed: {e1}", file=sys.stderr)

    # Method 2: pyarrow ParquetFile with options
    try:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        df = pf.read().to_pandas()
        return df
    except Exception as e2:
        print(f"[WARN] pyarrow ParquetFile failed: {e2}", file=sys.stderr)

    # Method 3: try with use_legacy_dataset=False
    try:
        import pyarrow.dataset as ds
        tbl = ds(path, format="parquet").to_table()
        return tbl.to_pandas()
    except Exception as e3:
        print(f"[WARN] pyarrow dataset failed: {e3}", file=sys.stderr)

    raise RuntimeError(f"Unable to read parquet file: {path}")


def convert(output_dir: str, split: str = "test", prompt: str = DEFAULT_PROMPT,
            source: str = None):
    dataset_root = Path(output_dir) / "NeoPolyp"
    image_dir = dataset_root / split
    mask_dir = dataset_root / f"{split}_mask"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    if source is None:
        # Try to find local HuggingFace dataset in parent dirs
        source_path = Path(output_dir)
        if not source_path.exists():
            raise FileNotFoundError(f"Source not specified and output_dir not found: {output_dir}")
        # Look for parquet files in snapshots
        data_root = source_path
    else:
        data_root = Path(source)

    parquet_files = find_parquet_files(data_root, split)
    if not parquet_files:
        raise FileNotFoundError(
            f"No parquet files found for split '{split}' under {data_root}"
        )

    print(f"Found {len(parquet_files)} parquet files for split '{split}':")
    for pf in parquet_files:
        print(f"  {pf}")

    all_annotations = []
    sample_idx = 0

    for pf_path in parquet_files:
        print(f"Reading {pf_path} ...")
        df = read_parquet_with_fallback(pf_path)

        for _, row in df.iterrows():
            # Extract fields
            image_id = str(row.get("image_id", sample_idx))
            if pd.isna(image_id):
                image_id = str(sample_idx)

            # Get image data
            image_data = row.get("image")
            mask_data = row.get("mask")

            if image_data is None or mask_data is None:
                print(f"[WARN] Skipping sample {sample_idx}: missing image or mask", file=sys.stderr)
                sample_idx += 1
                continue

            file_name = f"{image_id}.png"
            mask_file = f"{image_id}_mask.png"

            image_path = image_dir / file_name
            mask_path = mask_dir / mask_file

            # Save image
            if hasattr(image_data, "save"):
                image_data = image_data.convert("RGB")
                image_data.save(image_path)
            else:
                # It might be bytes
                img = Image.open(io.BytesIO(image_data)).convert("RGB")
                img.save(image_path)

            # Save mask
            if hasattr(mask_data, "save"):
                mask_data = mask_data.convert("L")
                mask_data.save(mask_path)
            else:
                msk = Image.open(io.BytesIO(mask_data)).convert("L")
                msk.save(mask_path)

            all_annotations.append({
                "id": sample_idx,
                "split": split,
                "file_name": file_name,
                "mask_file": mask_file,
                "sentences": [{"sent": prompt}],
            })
            sample_idx += 1

    json_path = dataset_root / f"{split}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"annotations": all_annotations}, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(all_annotations)} samples to {dataset_root}")
    print(f"  JSON:  {json_path}")
    print(f"  Images: {image_dir}")
    print(f"  Masks:  {mask_dir}")


def main():
    parser = argparse.ArgumentParser(description="Convert local NeoPolyp parquet to UniBiomed format")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="UniBiomed root, e.g. /path/to/data")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--source", type=str, default=None,
                        help="Directory containing the downloaded HF dataset (with parquet files)")
    args = parser.parse_args()

    import pandas as pd  # noqa: F401
    convert(args.output_dir, args.split, args.prompt, args.source)


if __name__ == "__main__":
    main()
