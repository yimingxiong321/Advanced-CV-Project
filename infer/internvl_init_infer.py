"""
InternVL2.5-8B Grounding + Qwen2.5-VL Refinement + SAM2

Pipeline:
  Turn-1  : InternVL2.5-8B visual grounding -> bbox center -> SAM2 initial mask
  Turn-2+ : Qwen2.5-VL refinement on mask overlay (Positive/Negative/Terminate)

Supported modes:
  --mode failed : Run only IoU=0 failed samples (ablation)
  --mode full   : Run full test set
"""

import argparse
import json
import os
import sys
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference_core import IBISAgentInference, overlay_mask, mask_to_binary, SYSTEM_PROMPT
from internvl_grounding_engine import InternVLGroundingEngine
from metrics import get_metrics


# ─────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────

def load_failed_samples(results_json_path, test_json_path, data_root, max_samples=-1):
    with open(results_json_path) as f:
        results = json.load(f)
    with open(test_json_path) as f:
        test_data = json.load(f)

    annotations = test_data.get("annotations", test_data)
    mask_to_ann = {}
    for ann in annotations:
        mf = ann.get("mask_file") or ann.get("mask_path", "")
        mask_to_ann[os.path.basename(mf)] = ann

    failed = []
    for key, val in results.items():
        if key in ("mean", "click_statistics", "per_round_statistics", "__summary__"):
            continue
        if val.get("IoU", 1.0) != 0.0:
            continue
        ann = mask_to_ann.get(os.path.basename(key))
        if ann is None:
            continue
        img_file  = ann.get("file_name") or ann.get("image_path", "")
        mask_file = ann.get("mask_file") or ann.get("mask_path", "")
        prompt    = val.get("exp", "")
        if not prompt and "sentences" in ann:
            prompt = ann["sentences"][0]["sent"]
        img_path  = img_file  if os.path.isabs(img_file)  else os.path.join(data_root, "images", img_file)
        mask_path = mask_file if os.path.isabs(mask_file) else os.path.join(data_root, "masks",  mask_file)
        if not os.path.exists(img_path) or not os.path.exists(mask_path):
            continue
        failed.append({"mask_key": key, "image_path": img_path,
                       "mask_path": mask_path, "prompt": prompt})

    if max_samples > 0:
        failed = failed[:max_samples]
    print(f"[load_failed_samples] {len(failed)} IoU=0 samples loaded")
    return failed


def load_full_samples(test_json_path, data_root, max_samples=-1):
    with open(test_json_path) as f:
        test_data = json.load(f)
    annotations = test_data.get("annotations", test_data)

    samples = []
    for ann in annotations:
        img_file  = ann.get("file_name") or ann.get("image_path", "")
        mask_file = ann.get("mask_file") or ann.get("mask_path", "")
        prompt    = ""
        if "sentences" in ann:
            prompt = ann["sentences"][0]["sent"]
        img_path  = img_file  if os.path.isabs(img_file)  else os.path.join(data_root, "images",  img_file)
        mask_path = mask_file if os.path.isabs(mask_file) else os.path.join(data_root, "masks",   mask_file)
        if not os.path.exists(img_path) or not os.path.exists(mask_path):
            continue
        samples.append({"mask_key": mask_file, "image_path": img_path,
                        "mask_path": mask_path, "prompt": prompt})

    if max_samples > 0:
        samples = samples[:max_samples]
    print(f"[load_full_samples] {len(samples)} samples loaded")
    return samples


# ─────────────────────────────────────────────
# Single-sample inference
# ─────────────────────────────────────────────

def run_single_internvl_init(inferencer, image_path, prompt, init_point,
                              output_dir=None, save_intermediate=False,
                              gt_mask_pil=None):
    """
    Turn-1: Initial positive click from external init_point (InternVL)
    Turn-2+: Qwen2.5-VL iterative refinement
    """
    original_image = Image.open(image_path).convert("RGB")
    inferencer.sam2.set_image(original_image)
    inferencer.mllm.init_session(SYSTEM_PROMPT)

    current_image_path = image_path
    action_history, per_round_metrics = [], []
    final_mask = np.zeros((original_image.size[1], original_image.size[0]), dtype=bool)
    num_clicks, terminated = 0, False
    record = {"image_path": image_path, "prompt": prompt,
              "init_point_source": "InternVL2.5-8B", "turns": []}
    gt_binary = mask_to_binary(gt_mask_pil) if gt_mask_pil is not None else None

    if save_intermediate and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        original_image.save(os.path.join(output_dir, "original_image.png"))
        if gt_mask_pil is not None:
            Image.fromarray(gt_binary * 255).save(os.path.join(output_dir, "gt_mask.png"))
            overlay_mask(original_image, gt_binary).save(os.path.join(output_dir, "gt_overlay.png"))

    for turn in range(1, inferencer.max_turns + 1):
        if turn == 1:
            coords, point_label = init_point, 1
            action_history.append(("Positive", coords))
            num_clicks += 1
            mask = inferencer.sam2.predict(coords, point_label)
            final_mask = mask > 0
            tr = {"turn": 1, "source": "InternVL2.5-8B",
                  "action_type": "Positive", "coords": list(coords),
                  "think": "[InternVL Grounding init]",
                  "action_raw": f"Positive Point ({coords[0]:.4f}, {coords[1]:.4f})"}
            if gt_binary is not None and gt_binary.sum() > 0:
                dice, iou = get_metrics(final_mask.astype(np.uint8), gt_binary)
                per_round_metrics.append({"round": 0, "operation": "Positive",
                                          "iou": iou, "dice": dice})
                tr["iou"], tr["dice"] = iou, dice
                print(f"    Turn 1 (InternVL): IoU={iou:.4f}, Dice={dice:.4f}")
            overlaid = overlay_mask(original_image, final_mask)
            if save_intermediate and output_dir:
                current_image_path = os.path.join(output_dir, "turn_1_state.png")
                overlaid.save(current_image_path)
                Image.fromarray((final_mask.astype(np.uint8) * 255)).save(
                    os.path.join(output_dir, "turn_1_pred_mask.png"))
            record["turns"].append(tr)
            continue

        response = inferencer.mllm.chat(user_prompt=prompt, image_path=current_image_path,
                                        is_first_turn=False, use_history=inferencer.use_history)
        tr = {"turn": turn, "think": response["think"],
              "action_raw": response["action_raw"],
              "action_type": response["action_type"], "coords": response["coords"]}

        if response["action_type"] == "Terminate":
            tr["terminated"] = True
            record["turns"].append(tr)
            terminated = True
            break
        if response["action_type"] is None or response["coords"] is None:
            tr["error"] = "failed_to_parse_action"
            record["turns"].append(tr)
            break

        point_label = 1 if response["action_type"] == "Positive" else 0
        coords = response["coords"]
        cur = (response["action_type"], coords)
        action_history.append(cur)
        num_clicks += 1
        if len(action_history) >= 3 and all(a == cur for a in action_history[-3:]):
            tr["error"] = "repeated_action"
            record["turns"].append(tr)
            break

        mask = inferencer.sam2.predict(coords, point_label)
        final_mask = mask > 0
        if gt_binary is not None and gt_binary.sum() > 0:
            dice, iou = get_metrics(final_mask.astype(np.uint8), gt_binary)
            per_round_metrics.append({"round": turn - 1, "operation": response["action_type"],
                                      "iou": iou, "dice": dice})
            tr["iou"], tr["dice"] = iou, dice

        overlaid = overlay_mask(original_image, final_mask)
        if save_intermediate and output_dir:
            current_image_path = os.path.join(output_dir, f"turn_{turn}_state.png")
            overlaid.save(current_image_path)
            Image.fromarray((final_mask.astype(np.uint8) * 255)).save(
                os.path.join(output_dir, f"turn_{turn}_pred_mask.png"))
        record["turns"].append(tr)

    if save_intermediate and output_dir:
        overlay_mask(original_image, final_mask).save(
            os.path.join(output_dir, "final_segmentation.png"))
        Image.fromarray((final_mask.astype(np.uint8) * 255)).save(
            os.path.join(output_dir, "final_pred_mask.png"))
        with open(os.path.join(output_dir, "inference_record.json"), "w") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)

    return {"final_mask": final_mask, "per_round_metrics": per_round_metrics,
            "num_clicks": num_clicks, "terminated": terminated}


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="InternVL2.5 grounding init + Qwen2.5-VL refinement + SAM2"
    )
    parser.add_argument("--mode", choices=["failed", "full"], default="failed",
                        help="failed=run only IoU=0 samples; full=run full test set")
    parser.add_argument("--results_json", default=None,
                        help="Path to baseline results.json (required when mode=failed)")
    parser.add_argument("--test_json",    required=True)
    parser.add_argument("--data_root",    required=True,
                        help="Dataset root directory (containing images/ and masks/)")
    parser.add_argument("--mllm_path",    required=True,
                        help="Path to Qwen2.5-VL weights (for refinement)")
    parser.add_argument("--internvl_path", required=True,
                        help="Path to InternVL2.5-8B weights (for Turn-1 grounding)")
    parser.add_argument("--sam2_path",    required=True)
    parser.add_argument("--output_dir",   default="./results_internvl_init")
    parser.add_argument("--max_samples",  type=int, default=-1)
    parser.add_argument("--max_turns",    type=int, default=10)
    parser.add_argument("--qwen_device",     type=str, default="cuda:0")
    parser.add_argument("--internvl_device", type=str, default="cuda:0")
    parser.add_argument("--no_save_intermediate", action="store_true")
    args = parser.parse_args()

    if args.mode == "failed" and args.results_json is None:
        parser.error("--results_json is required when --mode=failed")

    save_intermediate = not args.no_save_intermediate
    os.makedirs(args.output_dir, exist_ok=True)
    results_out       = os.path.join(args.output_dir, "results_internvl_init.json")
    grounding_log_path = os.path.join(args.output_dir, "grounding_log.json")

    if args.mode == "failed":
        samples = load_failed_samples(
            args.results_json, args.test_json, args.data_root, args.max_samples)
    else:
        samples = load_full_samples(args.test_json, args.data_root, args.max_samples)

    if not samples:
        print("No samples found. Exiting.")
        return

    print("\n[1/2] Loading InternVL2.5-8B (grounding) ...")
    grounding_engine = InternVLGroundingEngine(
        model_path=args.internvl_path, device=args.internvl_device)

    print("\n[2/2] Loading Qwen2.5-VL + SAM2 (refinement) ...")
    inferencer = IBISAgentInference(
        mllm_path=args.mllm_path, sam2_path=args.sam2_path,
        max_turns=args.max_turns, use_history=True, device=args.qwen_device)

    all_results, grounding_log = {}, []
    iou_list, dice_list = [], []

    for i, sample in enumerate(samples):
        mask_key   = sample["mask_key"]
        image_path = sample["image_path"]
        prompt     = sample["prompt"]
        print(f"\n[{i+1}/{len(samples)}] {os.path.basename(mask_key)}")
        print(f"  prompt: {prompt}")

        image_pil = Image.open(image_path).convert("RGB")

        try:
            init_point, predicted_bbox, raw_output = grounding_engine.localize(image_path, prompt)
        except Exception as e:
            print(f"  InternVL Grounding ERROR: {e}, fallback to image center")
            init_point, predicted_bbox, raw_output = (0.5, 0.5), [0.4, 0.4, 0.6, 0.6], ""

        print(f"  bbox={[f'{v:.3f}' for v in predicted_bbox]}  "
              f"center=({init_point[0]:.3f}, {init_point[1]:.3f})")
        grounding_log.append({"mask_key": mask_key, "prompt": prompt,
                               "bbox": predicted_bbox, "center": list(init_point),
                               "model_output": raw_output[:300]})

        gt_mask_pil    = Image.open(sample["mask_path"]).convert("L")
        sample_out_dir = None

        if save_intermediate:
            safe_name      = os.path.splitext(os.path.basename(mask_key))[0]
            sample_out_dir = os.path.join(args.output_dir, "samples", safe_name)
            os.makedirs(sample_out_dir, exist_ok=True)
            W, H = image_pil.size
            vis  = image_pil.copy()
            draw = ImageDraw.Draw(vis)
            x1, y1, x2, y2 = predicted_bbox
            draw.rectangle([int(x1*W), int(y1*H), int(x2*W), int(y2*H)],
                           outline="red", width=3)
            r = 6
            cx_px, cy_px = int(init_point[0]*W), int(init_point[1]*H)
            draw.ellipse([cx_px-r, cy_px-r, cx_px+r, cy_px+r], fill="red")
            vis.save(os.path.join(sample_out_dir, "grounding_result.png"))

        try:
            result = run_single_internvl_init(
                inferencer=inferencer, image_path=image_path, prompt=prompt,
                init_point=init_point, output_dir=sample_out_dir,
                save_intermediate=save_intermediate, gt_mask_pil=gt_mask_pil)
        except Exception as e:
            import traceback
            print(f"  Inference ERROR: {e}")
            traceback.print_exc()
            continue

        gt_binary = mask_to_binary(gt_mask_pil)
        if gt_binary.sum() == 0:
            continue

        orig_h, orig_w = gt_mask_pil.size[::-1]
        pred_pil     = Image.fromarray((result["final_mask"] * 255).astype(np.uint8))
        pred_resized = np.array(pred_pil.resize((orig_w, orig_h), Image.LANCZOS)) > 0
        dice, iou    = get_metrics(pred_resized.astype(np.uint8), gt_binary)

        print(f"  Final -> IoU={iou:.4f}, Dice={dice:.4f}")
        iou_list.append(iou)
        dice_list.append(dice)

        all_results[mask_key] = {
            "dice": dice, "IoU": iou, "exp": prompt,
            "num_clicks": result["num_clicks"],
            "per_round_metrics": result["per_round_metrics"],
            "terminated": result["terminated"],
            "grounding_bbox": predicted_bbox,
            "grounding_center": list(init_point),
        }

        if (i + 1) % 20 == 0:
            with open(results_out,       "w") as f: json.dump(all_results,   f, indent=2)
            with open(grounding_log_path, "w") as f: json.dump(grounding_log, f, indent=2)
            print(f"  [checkpoint] {i+1} results saved")

    n = len(iou_list)
    if n > 0:
        mean_iou  = float(np.mean(iou_list))
        mean_dice = float(np.mean(dice_list))
        n_improved = sum(1 for x in iou_list if x > 0.0)
        n_good     = sum(1 for x in iou_list if x > 0.5)
        baseline   = "0.0 (IoU=0 baseline)" if args.mode == "failed" else "N/A"
        print(f"\n{'='*60}")
        print(f"InternVL-Init on {n} samples (mode={args.mode}):")
        print(f"  Mean IoU  : {mean_iou:.4f}  (baseline {baseline})")
        print(f"  Mean Dice : {mean_dice:.4f}")
        if args.mode == "failed":
            print(f"  IoU>0     : {n_improved}/{n} ({100*n_improved/n:.1f}%)")
        print(f"  IoU>0.5   : {n_good}/{n} ({100*n_good/n:.1f}%)")
        print(f"{'='*60}")
        all_results["__summary__"] = {
            "n_samples": n, "mean_iou": mean_iou, "mean_dice": mean_dice,
            "n_improved": n_improved, "n_good_iou_50": n_good, "mode": args.mode,
        }

    with open(results_out,       "w") as f: json.dump(all_results,   f, indent=2)
    with open(grounding_log_path, "w") as f: json.dump(grounding_log, f, indent=2)
    print(f"\nResults   -> {results_out}")
    print(f"Grounding -> {grounding_log_path}")


if __name__ == "__main__":
    main()
