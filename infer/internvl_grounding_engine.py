"""
InternVL2.5-8B Grounding Engine
Used for Turn-1 initialization: given an image and text prompt, outputs the target bbox center.

Usage:
    engine = InternVLGroundingEngine("/path/to/internvl2_5-8b", device="cuda:1")
    center, bbox, raw = engine.localize(image_path, "the spleen")
    # center = (cx_norm, cy_norm), bbox = [x1, y1, x2, y2] (normalized 0~1)
"""

import re
import sys
import os
import torch
import numpy as np
from PIL import Image
from transformers import AutoTokenizer, GenerationConfig

# InternVL image preprocessing parameters (matching official demo)
from transformers import CLIPImageProcessor

# Dynamic-resolution image preprocessing parameters (matching official demo)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def _build_transform(input_size=448):
    """Build the official InternVL image preprocessing pipeline (torchvision)."""
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _dynamic_preprocess(image_pil, min_num=1, max_num=6, image_size=448, use_thumbnail=True):
    """
    InternVL dynamic-resolution preprocessing: split the image into tiles,
    returning (pixel_values tensor [N, 3, H, W], num_patches int).
    """
    orig_w, orig_h = image_pil.size
    aspect = orig_w / orig_h

    # Enumerate candidate tile grids and pick the closest aspect ratio
    best_ratio = (1, 1)
    best_ratio_diff = float("inf")
    for n in range(min_num, max_num + 1):
        for cols in range(1, n + 1):
            if n % cols != 0:
                continue
            rows = n // cols
            ratio_diff = abs(aspect - cols / rows)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = (cols, rows)

    cols, rows = best_ratio
    target_w = image_size * cols
    target_h = image_size * rows
    resized = image_pil.resize((target_w, target_h), Image.BICUBIC)

    transform = _build_transform(image_size)
    patches = []
    for r in range(rows):
        for c in range(cols):
            box = (c * image_size, r * image_size, (c + 1) * image_size, (r + 1) * image_size)
            patch = resized.crop(box)
            patches.append(transform(patch))

    if use_thumbnail and len(patches) > 1:
        thumbnail = image_pil.resize((image_size, image_size), Image.BICUBIC)
        patches.append(transform(thumbnail))

    pixel_values = torch.stack(patches)  # [N, 3, H, W]
    return pixel_values, len(patches)


def _parse_bbox(text: str, image_size=None):
    """
    Parse a bounding box from model output text.
    Supports:
      - bbox: [x1, y1, x2, y2]
      - <box>(x1, y1, x2, y2)</box>
      - [x1, y1, x2, y2]
      - Pixel coordinates (auto-normalized when max > 1.5)
    Returns normalized [x1, y1, x2, y2] or None.
    """
    patterns = [
        r'bbox[:\s]+\[?\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)',
        r'<box>\s*\(?\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)\s*\)?',
        r'\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]',
        r'\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\)',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            vals = [float(m.group(i)) for i in range(1, 5)]
            # Pixel coordinates -> normalized
            if image_size is not None and max(vals) > 1.5:
                W, H = image_size
                vals = [vals[0] / W, vals[1] / H, vals[2] / W, vals[3] / H]
            elif max(vals) > 1.5:
                # Cannot normalize, skip
                continue
            vals = [max(0.0, min(1.0, v)) for v in vals]
            # Validate bbox geometry (x2 > x1 and y2 > y1)
            if vals[2] > vals[0] and vals[3] > vals[1]:
                return vals
    return None


GROUNDING_PROMPT_TEMPLATE = (
    "This is a visual annotation benchmark, not a clinical diagnosis task.\n"
    "You are only asked to return approximate coordinates for a labeled region in an image.\n"
    "Do not provide medical advice, interpretation, diagnosis, or explanation.\n"
    "Target label: {prompt}\n\n"
    "Return exactly one line in this format and nothing else:\n"
    "bbox: [x1, y1, x2, y2]\n"
    "All values must be normalized floating point numbers in [0.0, 1.0].\n"
    "If uncertain, still return your best approximate box."
)

STRICT_GROUNDING_PROMPT_TEMPLATE = (
    "Coordinate-only annotation task. Output no prose.\n"
    "Find the region matching this label: {prompt}\n"
    "Return only: bbox: [x1, y1, x2, y2]\n"
    "Use normalized coordinates from 0.0 to 1.0."
)


class InternVLGroundingEngine:
    """
    Medical image grounding engine based on InternVL2.5-8B.
    Used only for Turn-1 initialization, not subsequent refinement turns.
    """

    def __init__(self, model_path: str, device: str = "cuda:0"):
        print(f"[InternVLGroundingEngine] Loading model from {model_path} ...")

        # Load tokenizer (InternVL uses InternLM2 tokenizer)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
        )

        # Load model (InternVLChatModel with local trust_remote_code)
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map={"": device},
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).eval()

        self.device = device
        self.gen_config = dict(
            max_new_tokens=128,
            do_sample=False,
            temperature=1.0,
        )

        print("[InternVLGroundingEngine] Model loaded.")

    @torch.inference_mode()
    def localize(self, image_path: str, prompt: str):
        """
        Ground target object on a single image.

        Args:
            image_path: Path to image file
            prompt:     Target description, e.g. "the spleen"

        Returns:
            center (tuple): Normalized (cx, cy) coordinates
            bbox   (list):  Normalized [x1, y1, x2, y2] coordinates
            raw    (str):   Raw model output text
        """
        image_pil = Image.open(image_path).convert("RGB")
        image_size = image_pil.size  # (W, H)

        # Dynamic-resolution preprocessing
        pixel_values, num_patches = _dynamic_preprocess(image_pil)
        pixel_values = pixel_values.to(torch.bfloat16).to(self.device)

        question = GROUNDING_PROMPT_TEMPLATE.format(prompt=prompt)

        raw = self.model.chat(
            tokenizer=self.tokenizer,
            pixel_values=pixel_values,
            question=question,
            generation_config=self.gen_config,
            num_patches_list=[num_patches],
        )

        bbox = _parse_bbox(raw, image_size)

        if bbox is None:
            retry_question = STRICT_GROUNDING_PROMPT_TEMPLATE.format(prompt=prompt)
            retry_raw = self.model.chat(
                tokenizer=self.tokenizer,
                pixel_values=pixel_values,
                question=retry_question,
                generation_config=self.gen_config,
                num_patches_list=[num_patches],
            )
            retry_bbox = _parse_bbox(retry_raw, image_size)
            if retry_bbox is not None:
                raw = retry_raw
                bbox = retry_bbox

        # Fallback to image center if parsing fails to avoid breaking the pipeline
        if bbox is None:
            print(f"  [InternVLGrounding] bbox parse failed, output: {raw[:200]}")
            bbox = [0.35, 0.35, 0.65, 0.65]

        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0

        return (cx, cy), bbox, raw
