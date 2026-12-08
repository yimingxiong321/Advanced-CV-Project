"""
Qwen2.5-VL Grounding-based Turn-1 Initialization for IBISAgent

Pipeline:
  1. Load IoU=0 failed samples from results.json + test.json
  2. Ask Qwen2.5-VL to localize the target with a bounding box (grounding query)
  3. Use the bbox center as the forced Turn-1 click
  4. Continue with standard IBISAgent multi-turn refinement from Turn-2 onward
"""

import os
import sys
import json
import re
import argparse
import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference_core import IBISAgentInference, overlay_mask, mask_to_binary, SYSTEM_PROMPT
from metrics import get_metrics


# ──────────────────────────────────────────────
# Load IoU=0 failed samples
# ──────────────────────────────────────────────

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
        if key in ("mean", "click_statistics", "per_round_statistics"):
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
    print(f"[load_failed_samples] {len(failed)} IoU=0 samples")
    return failed


# ──────────────────────────────────────────────
# Qwen2.5-VL grounding → bbox center
# ──────────────────────────────────────────────

GROUNDING_SYSTEM = (
    "You are a medical image localization expert. "
    "Given a medical image and a target description, output the bounding box of the target "
    "in the format: bbox: [x1, y1, x2, y2] where all values are normalized to [0.0, 1.0] "
    "(0,0=top-left, 1,1=bottom-right). Output your best estimate even if uncertain."
)


def parse_bbox(text, image_size):
    """Parse normalized [x1,y1,x2,y2] from model output. Returns list or None."""
    W, H = image_size
    patterns = [
        r'bbox[:\s]+\[?\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)',
        r'<box>\s*\(?([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)\)?',
        r'\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]',
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            vals = [float(m.group(i)) for i in range(1, 5)]
            if max(vals) > 1.5:
                vals = [vals[0]/W, vals[1]/H, vals[2]/W, vals[3]/H]
            vals = [max(0.0, min(1.0, v)) for v in vals]
            if vals[2] > vals[0] and vals[3] > vals[1]:
                return vals
    return None


def grounding_query(mllm_engine, image_path, prompt, image_size):
    """
    Ask Qwen2.5-VL to localize target with a bounding box.
    Returns (cx_norm, cy_norm), raw_output_text, bbox_list.
    """
    from qwen_vl_utils import process_vision_info
    from transformers import GenerationConfig

    query = (
        f"Localize the following target in this medical image.\n"
        f"Target: {prompt}\n"
        f"Output format — bbox: [x1, y1, x2, y2]  (all values normalized 0.0~1.0)"
    )
    mllm_engine.init_session(GROUNDING_SYSTEM)
    mllm_engine.messages.append({
        "role": "user",
        "content": [
            {"type": "image", "image": image_path},
            {"type": "text",  "text": query},
        ],
    })

    text_in = mllm_engine.render_nothink_prompt(mllm_engine.messages)
    img_inputs, vid_inputs = process_vision_info(mllm_engine.messages)
    inputs = mllm_engine.processor(
        text=[text_in], images=img_inputs, videos=vid_inputs,
        padding=True, return_tensors="pt",
    ).to("cuda")

    gen_cfg = GenerationConfig(max_new_tokens=128, do_sample=False, pad_token_id=151643)
    with torch.inference_mode():
        gen_ids = mllm_engine.model.generate(**inputs, generation_config=gen_cfg)

    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen_ids)]
    raw   = mllm_engine.processor.batch_decode(trimmed, skip_special_tokens=False)[0]
    clean = mllm_engine.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    bbox = parse_bbox(raw, image_size) or parse_bbox(clean, image_size)
    if bbox is None:
        bbox = [0.35, 0.35, 0.65, 0.65]  # center fallback

    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    return (cx, cy), clean, bbox


# ──────────────────────────────────────────────
# Forced-init inference (monkey-patch)
# ──────────────────────────────────────────────

def _run_single_with_init_point(
    self, image_path, prompt, init_point,
    output_dir=None, save_intermediate=False, gt_mask_pil=None,
):
    """Turn-1 forced to init_point; Turn-2+ driven by MLLM as usual."""
    original_image = Image.open(image_path).convert("RGB")
    self.sam2.set_image(original_image)
    self.mllm.init_session(SYSTEM_PROMPT)

    current_image_path = image_path
    action_history, per_round_metrics = [], []
    final_mask = np.zeros((original_image.size[1], original_image.size[0]), dtype=bool)
    num_clicks, terminated = 0, False
    record = {"image_path": image_path, "prompt": prompt,
              "init_point_source": "Qwen_Grounding", "turns": []}
    gt_binary = mask_to_binary(gt_mask_pil) if gt_mask_pil is not None else None

    if save_intermediate and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        original_image.save(os.path.join(output_dir, "original_image.png"))
        if gt_mask_pil is not None:
            Image.fromarray(gt_binary * 255).save(os.path.join(output_dir, "gt_mask.png"))

    for turn in range(1, self.max_turns + 1):
        if turn == 1:
            coords, point_label = init_point, 1
            action_history.append(("Positive", coords))
            num_clicks += 1
            mask = self.sam2.predict(coords, point_label)
            final_mask = mask > 0
            tr = {"turn": 1, "source": "Qwen_Grounding",
                  "action_type": "Positive", "coords": list(coords),
                  "think": "[Grounding init]",
                  "action_raw": f"Positive Point ({coords[0]:.4f}, {coords[1]:.4f})"}
            if gt_binary is not None and gt_binary.sum() > 0:
                dice, iou = get_metrics(final_mask.astype(np.uint8), gt_binary)
                per_round_metrics.append({"round": 0, "operation": "Positive",
                                          "iou": iou, "dice": dice})
                tr["iou"], tr["dice"] = iou, dice
                print(f"    Turn 1 (Grounding): IoU={iou:.4f}, Dice={dice:.4f}")
            overlaid = overlay_mask(original_image, final_mask)
            if save_intermediate and output_dir:
                current_image_path = os.path.join(output_dir, "turn_1_state.png")
                overlaid.save(current_image_path)
                Image.fromarray((final_mask.astype(np.uint8) * 255)).save(
                    os.path.join(output_dir, "turn_1_pred_mask.png"))
            record["turns"].append(tr)
            continue

        response = self.mllm.chat(user_prompt=prompt, image_path=current_image_path,
                                  is_first_turn=False, use_history=self.use_history)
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

        mask = self.sam2.predict(coords, point_label)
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


IBISAgentInference.run_single_with_init_point = _run_single_with_init_point


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Qwen2.5-VL grounding-initialized IBISAgent on IoU=0 samples"
    )
    parser.add_argument("--results_json", required=True)
    parser.add_argument("--test_json",    required=True)
    parser.add_argument("--data_root",    required=True)
    parser.add_argument("--mllm_path",    required=True)
    parser.add_argument("--sam2_path",    required=True)
    parser.add_argument("--output_dir",   default="./results_grounding_init")
    parser.add_argument("--max_samples",  type=int, default=-1)
    parser.add_argument("--max_turns",    type=int, default=10)
    parser.add_argument("--device",       type=str, default=None)
    parser.add_argument("--no_save_intermediate", action="store_true")
    args = parser.parse_args()

    save_intermediate = not args.no_save_intermediate
    os.makedirs(args.output_dir, exist_ok=True)
    results_out  = os.path.join(args.output_dir, "results_grounding_init.json")
    grounding_out = os.path.join(args.output_dir, "grounding_log.json")

    failed_samples = load_failed_samples(
        args.results_json, args.test_json, args.data_root, args.max_samples
    )
    if not failed_samples:
        print("No IoU=0 samples found. Exiting.")
        return

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    inferencer = IBISAgentInference(
        mllm_path=args.mllm_path, sam2_path=args.sam2_path,
        max_turns=args.max_turns, use_history=True, device=device,
    )

    all_results, grounding_log = {}, []
    iou_list, dice_list = [], []

    for i, sample in enumerate(failed_samples):
        mask_key   = sample["mask_key"]
        image_path = sample["image_path"]
        prompt     = sample["prompt"]
        print(f"\n[{i+1}/{len(failed_samples)}] {os.path.basename(mask_key)}")
        print(f"  prompt: {prompt}")

        image_pil  = Image.open(image_path).convert("RGB")

        try:
            init_point, raw_output, predicted_bbox = grounding_query(
                inferencer.mllm, image_path, prompt, image_pil.size
            )
        except Exception as e:
            print(f"  Grounding ERROR: {e}, using image center")
            init_point, raw_output, predicted_bbox = (0.5, 0.5), "", [0.4, 0.4, 0.6, 0.6]

        print(f"  Grounding bbox={[f'{v:.3f}' for v in predicted_bbox]}  "
              f"center=({init_point[0]:.3f},{init_point[1]:.3f})")
        grounding_log.append({"mask_key": mask_key, "prompt": prompt,
                               "bbox": predicted_bbox, "center": list(init_point),
                               "model_output": raw_output[:300]})

        gt_mask_pil = Image.open(sample["mask_path"]).convert("L")

        sample_out_dir = None
        if save_intermediate:
            safe_name      = os.path.splitext(os.path.basename(mask_key))[0]
            sample_out_dir = os.path.join(args.output_dir, "samples", safe_name)
            os.makedirs(sample_out_dir, exist_ok=True)
            # Visualize grounding result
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
            result = inferencer.run_single_with_init_point(
                image_path=image_path, prompt=prompt, init_point=init_point,
                output_dir=sample_out_dir, save_intermediate=save_intermediate,
                gt_mask_pil=gt_mask_pil,
            )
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

        print(f"  Final → IoU={iou:.4f}, Dice={dice:.4f}")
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
            with open(results_out,  "w") as f: json.dump(all_results,   f, indent=2)
            with open(grounding_out, "w") as f: json.dump(grounding_log, f, indent=2)
            print(f"  [checkpoint] saved {i+1} results")

    n = len(iou_list)
    if n > 0:
        mean_iou  = float(np.mean(iou_list))
        mean_dice = float(np.mean(dice_list))
        n_improved = sum(1 for x in iou_list if x > 0.0)
        n_good     = sum(1 for x in iou_list if x > 0.5)
        print(f"\n{'='*55}")
        print(f"Grounding-Init on {n} previously IoU=0 samples:")
        print(f"  Mean IoU:               {mean_iou:.4f}  (baseline 0.0)")
        print(f"  Mean Dice:              {mean_dice:.4f}  (baseline 0.0)")
        print(f"  Any improvement (IoU>0): {n_improved}/{n} ({100*n_improved/n:.1f}%)")
        print(f"  Good result (IoU>0.5):   {n_good}/{n} ({100*n_good/n:.1f}%)")
        print(f"{'='*55}")
        all_results["__summary__"] = {
            "n_samples": n, "mean_iou": mean_iou, "mean_dice": mean_dice,
            "n_improved": n_improved, "n_good_iou_50": n_good,
        }

    with open(results_out,  "w") as f: json.dump(all_results,   f, indent=2)
    with open(grounding_out, "w") as f: json.dump(grounding_log, f, indent=2)
    print(f"Results   → {results_out}")
    print(f"Grounding → {grounding_out}")


if __name__ == "__main__":
    main()
