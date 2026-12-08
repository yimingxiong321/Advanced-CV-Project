# -*- coding: utf-8 -*-
"""
Batch inference on UniBiomed-style datasets (same format as MedSAM-Agent).

Expected dataset layout (standard):
  {data_root}/{dataset_name}/
    ├── test.json
    ├── test/
    └── test_mask/

MeCoVQA-G+ style (flat, use --flat_structure):
  {data_root}/{dataset_name}/
    ├── test.json
    ├── images/
    └── masks/
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np
import torch
import torch.multiprocessing as mp
from copy import deepcopy
from PIL import Image
from tqdm import tqdm

from inference_core import IBISAgentInference, mask_to_binary
from metrics import get_mean, get_metrics


def build_sample_output_dir(item, image_path, base_output_dir):
    img_base = os.path.splitext(os.path.basename(image_path))[0]
    sample_id = item.get("id")
    if sample_id is not None:
        folder_name = "{}_{}".format(img_base, sample_id)
    else:
        mask_base = os.path.splitext(os.path.basename(item.get("mask_file", "")))[0]
        folder_name = "{}_{}".format(img_base, mask_base) if mask_base else img_base
    return os.path.join(base_output_dir, "samples", folder_name)


def split_data(annotations, total_processes):
    chunk_size = len(annotations) // total_processes
    chunks = []
    for i in range(total_processes):
        start_idx = i * chunk_size
        end_idx = len(annotations) if i == total_processes - 1 else start_idx + chunk_size
        chunks.append(annotations[start_idx:end_idx])
    return chunks


def worker_process(rank, n_gpus, processes_per_gpu, annotations_chunk, args, return_dict):
    gpu_id = getattr(args, "gpu_id", rank // max(processes_per_gpu, 1))
    try:
        # Two copies of the 9B model do not fit if they allocate at the same time.
        time.sleep(rank * 60)
        torch.cuda.set_device(gpu_id)
        print("[Process {} @ GPU {}] handling {} samples".format(rank, gpu_id, len(annotations_chunk)))

        inferencer = IBISAgentInference(
            mllm_path=args.mllm_path,
            sam2_path=args.sam2_path,
            max_turns=args.max_turns,
            use_history=args.use_history,
            device="cuda:{}".format(gpu_id),
            init_point_offset_ratio=args.init_point_offset_ratio,
            init_bbox_offset_ratio=args.init_bbox_offset_ratio,
            seed=args.seed,
        )

        processed_count = 0
        failed_count = 0
        local_metrics = {}

        for each_item in tqdm(annotations_chunk, desc="Process {} @ GPU {}".format(rank, gpu_id), position=rank):
            try:
                if getattr(args, "flat_structure", False):
                    image_file = os.path.join(args.val_folder, "images", each_item["file_name"])
                    mask_path = os.path.join(args.val_folder, "masks", each_item["mask_file"])
                else:
                    image_file = os.path.join(args.val_folder, each_item["split"], each_item["file_name"])
                    mask_path = os.path.join(args.val_folder, each_item["split"] + "_mask", each_item["mask_file"])

                if not os.path.exists(image_file):
                    print("[GPU {}] Image not found: {}".format(rank, image_file))
                    failed_count += 1
                    continue
                if not os.path.exists(mask_path):
                    print("[GPU {}] Mask not found: {}".format(rank, mask_path))
                    failed_count += 1
                    continue

                gt_mask_pil = Image.open(mask_path).convert("L")
                prompt = each_item["sentences"][0]["sent"]

                sample_output_dir = None
                if args.save_intermediate:
                    sample_output_dir = build_sample_output_dir(each_item, image_file, args.output_dir)
                    os.makedirs(sample_output_dir, exist_ok=True)

                result = inferencer.run_single(
                    image_path=image_file,
                    prompt=prompt,
                    output_dir=sample_output_dir,
                    save_intermediate=args.save_intermediate,
                    gt_mask_pil=gt_mask_pil,
                )

                gt_binary = mask_to_binary(gt_mask_pil)
                if gt_binary.sum() == 0:
                    failed_count += 1
                    continue

                orig_h, orig_w = gt_mask_pil.size[::-1]
                pred_mask_pil = Image.fromarray((result["final_mask"] * 255).astype(np.uint8))
                pred_mask_resized = np.array(pred_mask_pil.resize((orig_w, orig_h), Image.LANCZOS)) > 0

                dice, iou = get_metrics(pred_mask_resized.astype(np.uint8), gt_binary)
                mask_name = each_item["mask_file"]
                local_metrics[mask_name] = {
                    "dice": dice,
                    "IoU": iou,
                    "exp": prompt,
                    "num_clicks": result["num_clicks"],
                    "per_round_metrics": result["per_round_metrics"],
                    "terminated": result["terminated"],
                }
                print("[GPU {}] {} - Dice: {:.4f}, IoU: {:.4f}".format(rank, os.path.basename(image_file), dice, iou))
                processed_count += 1
            except Exception as e:
                print("[GPU {}] Error processing sample: {}".format(rank, e))
                failed_count += 1

        return_dict[rank] = {
            "processed": processed_count,
            "failed": failed_count,
            "total": len(annotations_chunk),
            "metrics": local_metrics,
        }
        torch.cuda.empty_cache()
    except Exception as e:
        import traceback
        traceback.print_exc()
        return_dict[rank] = {"processed": 0, "failed": 0, "total": 0, "error": str(e)}


def aggregate_and_save(all_metrics, annotations, results_dir):
    mean_metrics = get_mean(all_metrics)
    final_results = {"mean": mean_metrics}
    final_results.update(all_metrics)

    click_counts = [m["num_clicks"] for m in all_metrics.values() if "num_clicks" in m]
    if click_counts:
        click_counter = Counter(click_counts)
        final_results["click_statistics"] = {
            "total_samples": len(click_counts),
            "mean_clicks": float(sum(click_counts) / len(click_counts)),
            "min_clicks": int(min(click_counts)),
            "max_clicks": int(max(click_counts)),
            "click_frequency": {str(k): int(v) for k, v in sorted(click_counter.items())},
        }

    per_round_ious = {}
    per_round_dices = {}
    for metrics in all_metrics.values():
        for round_metric in metrics.get("per_round_metrics", []):
            round_id = round_metric["round"]
            per_round_ious.setdefault(round_id, []).append(round_metric.get("iou", 0))
            per_round_dices.setdefault(round_id, []).append(round_metric.get("dice", 0))

    if per_round_ious:
        final_results["per_round_statistics"] = {
            str(round_id): {
                "mean_iou": float(sum(per_round_ious[round_id]) / len(per_round_ious[round_id])),
                "mean_dice": float(sum(per_round_dices[round_id]) / len(per_round_dices[round_id])),
                "num_samples": len(per_round_ious[round_id]),
            }
            for round_id in sorted(per_round_ious.keys())
        }

    os.makedirs(results_dir, exist_ok=True)
    results_json = os.path.join(results_dir, "results.json")
    with open(results_json, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=4, ensure_ascii=False)

    print("\nFinal evaluation results:")
    print("  Mean Class Dice: {:.4f}".format(mean_metrics.get('mean_class_dice', 0)))
    print("  Mean Class IoU:  {:.4f}".format(mean_metrics.get('mean_class_iou', 0)))
    print("  Mean Dice:       {:.4f}".format(mean_metrics.get('mean_dice', 0)))
    print("  Mean IoU:        {:.4f}".format(mean_metrics.get('mean_iou', 0)))
    print("\nResults saved to {}".format(results_json))
    return results_json


def main():
    parser = argparse.ArgumentParser(description="IBISAgent batch inference on UniBiomed-style datasets")
    parser.add_argument("--dataset_name", type=str, default="LiverUS")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--mllm_path", type=str, default="infer/models/mllm/qwen2_5vl-7b-RL")
    parser.add_argument("--sam2_path", type=str, default="infer/models/sam2/sam2_hiera_large.pt")
    parser.add_argument("--output_dir", type=str, default="./intermediate_result")
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--max_turns", type=int, default=20)
    parser.add_argument("--use_history", type=int, default=1)
    parser.add_argument("--save_intermediate", type=str, default="true")
    parser.add_argument("--n_gpus", type=int, default=1)
    parser.add_argument("--gpu_ids", type=str, default="",
                        help="Comma-separated GPU IDs to use, e.g. '2' or '2,3'. Overrides --n_gpus when set.")
    parser.add_argument("--processes_per_gpu", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=-1, help="Only run first N samples (-1 for all)")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--init_point_offset_ratio", type=float, default=0.0,
                        help="Offset ratio for initial point coords on first turn (0.2 = +/-20%% of image size)")
    parser.add_argument("--init_bbox_offset_ratio", type=float, default=0.0,
                        help="Offset ratio for initial bbox on first turn (0.2 = +/-20%% of image size)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for perturbation reproducibility")
    parser.add_argument("--flat_structure", action="store_true",
                        help="Use flat images/ and masks/ directories (MeCoVQA-G+ style) instead of split/split_mask.")
    args = parser.parse_args()

    args.use_history = bool(args.use_history)
    args.save_intermediate = args.save_intermediate.lower() in ("true", "1", "yes", "y")
    args.val_folder = os.path.join(args.data_root, args.dataset_name)

    json_file = os.path.join(args.val_folder, "{}.json".format(args.split))
    if not os.path.exists(json_file):
        raise FileNotFoundError("Dataset file not found: {}".format(json_file))

    with open(json_file, "r", encoding="utf-8") as f:
        annotations = json.load(f)["annotations"]

    if args.max_samples > 0:
        annotations = annotations[: args.max_samples]
        print("Limited to first {} samples (--max_samples={})".format(len(annotations), args.max_samples))
    if args.num_shards > 1:
        shards = split_data(annotations, args.num_shards)
        annotations = shards[args.shard_id]
        print("Shard {}/{}: {} samples".format(args.shard_id, args.num_shards, len(annotations)))

    print("=" * 80)
    print("IBISAgent Batch Inference")
    print("=" * 80)
    print("Dataset: {}".format(args.dataset_name))
    print("Split: {}".format(args.split))
    print("Samples: {}".format(len(annotations)))
    print("Data folder: {}".format(args.val_folder))

    start_time = time.time()
    if args.gpu_ids.strip():
        gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip()]
        n_gpus = len(gpu_ids)
    else:
        n_gpus = min(args.n_gpus, torch.cuda.device_count()) if torch.cuda.is_available() else 0
        gpu_ids = list(range(n_gpus))
    total_processes = max(1, n_gpus * args.processes_per_gpu)

    if total_processes == 1:
        worker_args = argparse.Namespace(**vars(args))
        worker_args.gpu_id = gpu_ids[0] if gpu_ids else 0
        return_dict = {}
        worker_process(0, 1, 1, annotations, worker_args, return_dict)
        all_metrics = return_dict[0].get("metrics", {})
        total_processed = return_dict[0].get("processed", 0)
    else:
        mp.set_start_method("spawn", force=True)
        data_chunks = split_data(annotations, total_processes)
        manager = mp.Manager()
        return_dict = manager.dict()
        processes = []
        for rank in range(total_processes):
            worker_args = argparse.Namespace(**vars(args))
            worker_args.gpu_id = gpu_ids[rank % len(gpu_ids)]
            p = mp.Process(
                target=worker_process,
                args=(rank, n_gpus, args.processes_per_gpu, data_chunks[rank], worker_args, return_dict),
            )
            p.start()
            processes.append(p)
        for p in processes:
            p.join()

        all_metrics = {}
        total_processed = 0
        for rank in range(total_processes):
            if rank in return_dict:
                all_metrics.update(return_dict[rank].get("metrics", {}))
                total_processed += return_dict[rank].get("processed", 0)

    elapsed = time.time() - start_time
    print("\nProcessed: {}/{}".format(total_processed, len(annotations)))
    print("Total time: {:.2f}s, avg/sample: {:.2f}s".format(elapsed, elapsed / max(len(annotations), 1)))

    if total_processed > 0 and all_metrics:
        aggregate_and_save(all_metrics, annotations, args.results_dir)
    else:
        print("No samples processed successfully, skip metric computation.")


if __name__ == "__main__":
    main()
