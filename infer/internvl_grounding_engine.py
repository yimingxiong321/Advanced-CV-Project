"""
InternVL2.5-8B Grounding Engine
用于 IBISAgent Turn-1 初始化：给定图像 + 文字描述，输出目标 bbox 中心点坐标。

调用方式：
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

# InternVL 用 CLIPImageProcessor 处理图像
from transformers import CLIPImageProcessor

# 动态分辨率图像预处理参数（与官方 demo 一致）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def _build_transform(input_size=448):
    """构建 InternVL 官方的图像预处理 pipeline（torchvision）。"""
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
    InternVL 动态分辨率预处理：将图像切分为多个 tile，
    返回 (pixel_values tensor [N, 3, H, W], num_patches int)。
    """
    orig_w, orig_h = image_pil.size
    aspect = orig_w / orig_h

    # 枚举可能的 tile 排列，选择最接近原始宽高比的方案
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
    从模型输出文本中解析 bbox。
    支持以下格式：
      - bbox: [x1, y1, x2, y2]
      - <box>(x1, y1, x2, y2)</box>
      - [x1, y1, x2, y2]
      - 像素坐标（max > 1.5 时自动归一化）
    返回归一化的 [x1, y1, x2, y2] 或 None。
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
            # 像素坐标 → 归一化
            if image_size is not None and max(vals) > 1.5:
                W, H = image_size
                vals = [vals[0] / W, vals[1] / H, vals[2] / W, vals[3] / H]
            elif max(vals) > 1.5:
                # 无法归一化，跳过
                continue
            vals = [max(0.0, min(1.0, v)) for v in vals]
            # 检查 bbox 合法性（右下 > 左上）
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
    基于 InternVL2.5-8B 的医学图像定位引擎。
    仅用于 Turn-1 初始化，不参与后续精细化对话。
    """

    def __init__(self, model_path: str, device: str = "cuda:0"):
        print(f"[InternVLGroundingEngine] Loading model from {model_path} ...")

        # 加载 tokenizer（InternVL 使用 InternLM2 的 tokenizer）
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
        )

        # 加载模型（使用本地 trust_remote_code 加载 InternVLChatModel）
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
        对单张图像做目标定位。

        Args:
            image_path: 图像文件路径
            prompt:     目标描述，如 "the spleen"

        Returns:
            center (tuple): (cx, cy) 归一化坐标
            bbox   (list):  [x1, y1, x2, y2] 归一化坐标
            raw    (str):   模型原始输出文本
        """
        image_pil = Image.open(image_path).convert("RGB")
        image_size = image_pil.size  # (W, H)

        # 动态分辨率预处理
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

        # 解析失败时回退到图像中央，避免 pipeline 中断
        if bbox is None:
            print(f"  [InternVLGrounding] bbox parse failed, output: {raw[:200]}")
            bbox = [0.35, 0.35, 0.65, 0.65]

        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0

        return (cx, cy), bbox, raw
