import json
import os
import shutil
import tempfile
import numpy as np
import random
from PIL import Image

from mllm_engine import MLLMEngine
from sam2_engine import SAM2Engine
from metrics import get_metrics

SYSTEM_PROMPT = (
    "You are a precise and expert medical segmentation agent. Your mission is to accurately segment a target object in a medical image through a series of interactive point placements. You will be given an image and an instruction. You must carefully analyze the image state. If there is no mask, it is an initialization step. Your goal is to place a Positive Point on a clear, representative part of the target object. If a semi-transparent green mask is present, it is a refinement step. Your goal is to improve its accuracy. Place a Positive Point on a region of the target that the mask has missed, or a Negative Point on an area the mask has incorrectly included.\nYour response must strictly follow this structure: first, your detailed reasoning within <think> tags, and then your single, decisive move within <action> tags. The only valid actions are Positive Point (x, y), Negative Point (x, y), or Terminate. All coordinates (x, y) must be normalized to a 0.0-1.0 scale and formatted to four decimal places, for example: Positive Point (0.5000, 0.2500). Only use Terminate when the mask perfectly aligns with the target boundary. If you Terminate, you must also append a final, concise summary in an <answer> tag."
)


def overlay_mask(image_pil: Image.Image, mask: np.ndarray, color=(34, 139, 34), alpha=0.4):
    img_np = np.array(image_pil).astype(np.float32)
    mask_indices = mask > 0

    overlay = img_np.copy()
    overlay[mask_indices, 0] = color[0]
    overlay[mask_indices, 1] = color[1]
    overlay[mask_indices, 2] = color[2]

    blended = img_np * (1 - alpha) + overlay * alpha
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def mask_to_binary(mask_pil: Image.Image):
    mask_np = np.array(mask_pil)
    if len(mask_np.shape) == 3:
        mask_np = mask_np[:, :, 0]
    return (mask_np > 0).astype(np.uint8)


class IBISAgentInference:
    def __init__(self, mllm_path, sam2_path, max_turns=20, use_history=True, device=None,
                 init_bbox_offset_ratio=0.0, init_point_offset_ratio=0.0, seed=None):
        self.max_turns = max_turns
        self.use_history = use_history
        self.device = device
        self.init_bbox_offset_ratio = init_bbox_offset_ratio
        self.init_point_offset_ratio = init_point_offset_ratio
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.mllm = MLLMEngine(mllm_path, device=device)
        self.sam2 = SAM2Engine(model_path=sam2_path, device=device)

    def _perturb_coords(self, coords, image_size):
        """
        Apply a random offset to normalized (x, y) coordinates.
        Offset = +/- ratio * image_size (independent random direction per image).
        """
        if self.init_point_offset_ratio <= 0:
            return coords
        w, h = image_size
        dx = random.uniform(-self.init_point_offset_ratio, self.init_point_offset_ratio)
        dy = random.uniform(-self.init_point_offset_ratio, self.init_point_offset_ratio)
        new_x = max(0.0, min(1.0, coords[0] + dx))
        new_y = max(0.0, min(1.0, coords[1] + dy))
        return (new_x, new_y)

    def _perturb_bbox(self, bbox, image_size):
        """
        Apply random offsets to the top-left/bottom-right corners of normalized [x1, y1, x2, y2].
        Offset = +/- ratio * image_size.
        """
        if self.init_bbox_offset_ratio <= 0:
            return bbox
        w, h = image_size
        x1, y1, x2, y2 = bbox
        dx = random.uniform(-self.init_bbox_offset_ratio, self.init_bbox_offset_ratio)
        dy = random.uniform(-self.init_bbox_offset_ratio, self.init_bbox_offset_ratio)
        new_x1 = max(0.0, min(1.0, x1 + dx))
        new_y1 = max(0.0, min(1.0, y1 + dy))
        new_x2 = max(0.0, min(1.0, x2 + dx))
        new_y2 = max(0.0, min(1.0, y2 + dy))
        return [new_x1, new_y1, new_x2, new_y2]

    def run_single(
        self,
        image_path,
        prompt,
        output_dir=None,
        save_intermediate=False,
        gt_mask_pil=None,
    ):
        original_image = Image.open(image_path).convert("RGB")
        self.sam2.set_image(original_image)
        self.mllm.init_session(SYSTEM_PROMPT)
        overlay_tmp = tempfile.mkdtemp(prefix="ibis_overlay_")
        try:
            return self._run_single_body(
                original_image, image_path, prompt, output_dir, save_intermediate,
                gt_mask_pil, overlay_tmp,
            )
        finally:
            shutil.rmtree(overlay_tmp, ignore_errors=True)

    def _run_single_body(
        self, original_image, image_path, prompt, output_dir, save_intermediate,
        gt_mask_pil, overlay_tmp,
    ):
        current_image_path = image_path
        current_image = original_image
        action_history = []
        per_round_metrics = []
        final_mask = np.zeros((original_image.size[1], original_image.size[0]), dtype=bool)
        num_clicks = 0
        terminated = False
        inference_record = {
            "image_path": image_path,
            "prompt": prompt,
            "turns": [],
        }

        gt_binary = mask_to_binary(gt_mask_pil) if gt_mask_pil is not None else None

        if save_intermediate and output_dir:
            os.makedirs(output_dir, exist_ok=True)
            original_image.save(os.path.join(output_dir, "original_image.png"))
            if gt_mask_pil is not None:
                Image.fromarray(gt_binary * 255).save(os.path.join(output_dir, "gt_mask.png"))
                overlay_mask(original_image, gt_binary).save(os.path.join(output_dir, "gt_overlay.png"))

        for turn in range(1, self.max_turns + 1):
            is_first_turn = turn == 1
            current_prompt = f"<image>{prompt}" if is_first_turn else prompt

            response = self.mllm.chat(
                user_prompt=current_prompt,
                image_path=current_image_path,
                is_first_turn=is_first_turn,
                use_history=self.use_history,
            )

            turn_record = {
                "turn": turn,
                "think": response["think"],
                "action_raw": response["action_raw"],
                "action_type": response["action_type"],
                "coords": response["coords"],
            }

            if response["action_type"] == "Terminate":
                terminated = True
                turn_record["terminated"] = True
                inference_record["turns"].append(turn_record)
                break

            if response["action_type"] is None or response["coords"] is None:
                turn_record["error"] = "failed_to_parse_action"
                inference_record["turns"].append(turn_record)
                break

            point_label = 1 if response["action_type"] == "Positive" else 0
            coords = response["coords"]

            # Apply perturbation to first-turn coords
            if is_first_turn and (self.init_point_offset_ratio > 0 or self.init_bbox_offset_ratio > 0):
                orig_coords_for_record = coords
                if isinstance(coords, list) and len(coords) == 4:
                    coords = self._perturb_bbox(coords, self.sam2.image_size)
                    turn_record["bbox_orig"] = orig_coords_for_record
                    turn_record["bbox_perturbed"] = coords
                else:
                    coords = self._perturb_coords(coords, self.sam2.image_size)
                    turn_record["coords_orig"] = orig_coords_for_record
                    turn_record["coords_perturbed"] = coords

            current_action = (response["action_type"], coords)
            action_history.append(current_action)
            num_clicks += 1

            if len(action_history) >= 3 and all(act == current_action for act in action_history[-3:]):
                turn_record["error"] = "repeated_action"
                inference_record["turns"].append(turn_record)
                break

            mask = self.sam2.predict(coords, point_label)
            final_mask = mask > 0

            if gt_binary is not None and gt_binary.sum() > 0:
                dice, iou = get_metrics(final_mask.astype(np.uint8), gt_binary)
                per_round_metrics.append({
                    "round": turn - 1,
                    "operation": response["action_type"],
                    "iou": iou,
                    "dice": dice,
                })
                turn_record["iou"] = iou
                turn_record["dice"] = dice

            overlaid_image = overlay_mask(original_image, final_mask)
            if save_intermediate and output_dir:
                current_image_path = os.path.join(output_dir, f"turn_{turn}_state.png")
                overlaid_image.save(current_image_path)
                pred_mask_path = os.path.join(output_dir, f"turn_{turn}_pred_mask.png")
                Image.fromarray((final_mask.astype(np.uint8) * 255)).save(pred_mask_path)
            else:
                current_image_path = os.path.join(overlay_tmp, f"turn_{turn}.png")
                overlaid_image.save(current_image_path)

            current_image = overlaid_image
            inference_record["turns"].append(turn_record)

        if save_intermediate and output_dir:
            overlay_mask(original_image, final_mask).save(os.path.join(output_dir, "final_segmentation.png"))
            Image.fromarray((final_mask.astype(np.uint8) * 255)).save(os.path.join(output_dir, "final_pred_mask.png"))
            with open(os.path.join(output_dir, "inference_record.json"), "w", encoding="utf-8") as f:
                json.dump(inference_record, f, indent=2, ensure_ascii=False)

        return {
            "final_mask": final_mask.astype(np.uint8),
            "num_clicks": num_clicks,
            "per_round_metrics": per_round_metrics,
            "terminated": terminated,
            "inference_record": inference_record,
        }
