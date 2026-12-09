import json
import os
import re

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoProcessor, GenerationConfig, Qwen2_5_VLForConditionalGeneration

Qwen3_5ForConditionalGeneration = None


def _qwen35_cls():
    """Import Qwen3.5 lazily so Qwen2.5 runs do not pull that class in."""
    global Qwen3_5ForConditionalGeneration
    if Qwen3_5ForConditionalGeneration is not None:
        return Qwen3_5ForConditionalGeneration
    try:
        from transformers import Qwen3_5ForConditionalGeneration as model_cls
    except ImportError:
        return None
    Qwen3_5ForConditionalGeneration = model_cls
    return model_cls


def _resolve_model_paths(model_path: str):
    adapter_cfg_path = os.path.join(model_path, "adapter_config.json")
    if os.path.isfile(adapter_cfg_path):
        with open(adapter_cfg_path, encoding="utf-8") as f:
            adapter_cfg = json.load(f)
        base_path = adapter_cfg["base_model_name_or_path"]
        return base_path, model_path, True
    return model_path, None, False


def _load_causal_vl_model(base_path: str, device: str):
    config = AutoConfig.from_pretrained(base_path, trust_remote_code=True)
    arch = (config.architectures or [""])[0]
    if "Qwen3_5" in arch or getattr(config, "model_type", "") == "qwen3_5":
        model_cls = _qwen35_cls()
        if model_cls is None:
            raise ImportError(
                "Qwen3.5 requires transformers>=5.8; use env lf-qwen35 for inference."
            )
    else:
        model_cls = Qwen2_5_VLForConditionalGeneration

    return model_cls.from_pretrained(
        base_path,
        torch_dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
        trust_remote_code=True,
    )


class MLLMEngine:
    def __init__(self, model_path="qwen2_5vl-7b-RL", device=None):
        self.device = device or "cuda:0"
        base_path, adapter_path, is_lora = _resolve_model_paths(model_path)
        if is_lora:
            print(f"[MLLMEngine] Loading base {base_path} + LoRA {adapter_path} on {self.device}...")
            model = _load_causal_vl_model(base_path, self.device)
            self.model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
            self.model.eval()
            processor_path = adapter_path if os.path.isfile(
                os.path.join(adapter_path, "processor_config.json")
            ) else base_path
            self.processor = AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)
        else:
            print(f"[MLLMEngine] Loading model from {model_path} on {self.device}...")
            self.model = _load_causal_vl_model(model_path, self.device)
            self.model.eval()
            self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

        pad_id = getattr(self.processor, "tokenizer", None)
        pad_token_id = pad_id.pad_token_id if pad_id is not None else 151643
        if pad_token_id is None and pad_id is not None:
            pad_token_id = pad_id.eos_token_id

        self.gen_config = GenerationConfig(
            max_new_tokens=512,
            do_sample=False,
            temperature=1.0,
            num_return_sequences=1,
            pad_token_id=pad_token_id,
        )
        self.messages = []
        self.system_prompt = ""
        print("[MLLMEngine] Model loaded successfully.")

    def init_session(self, system_prompt):
        """Initialize a multi-turn conversation session."""
        self.system_prompt = system_prompt
        self.messages = []
        if system_prompt:
            self.messages.append({
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}]
            })

    def chat(self, user_prompt=None, image_path=None, is_first_turn=True, use_history=True):
        """
        Run one conversation turn.
        On Turn 1, pass user_prompt and the initial image_path.
        On subsequent turns, pass only the updated image_path (with mask overlay) as an observation.
        use_history: Whether to keep conversation history (default True). If False, keep only System Prompt + current User Prompt.
        """
        from qwen_vl_utils import process_vision_info

        if not use_history:
            self.messages = []
            if self.system_prompt:
                self.messages.append({
                    "role": "system",
                    "content": [{"type": "text", "text": self.system_prompt}]
                })

        if is_first_turn:
            content = []
            if image_path:
                content.append({"type": "image", "image": image_path})
            if user_prompt:
                content.append({"type": "text", "text": user_prompt})
            self.messages.append({"role": "user", "content": content})
        else:
            content = []
            if image_path:
                content.append({"type": "image", "image": image_path})

            refinement_prompt = f'<image>This is a refinement step. User\'s original query: "{user_prompt}". Do you think the image with semi-transparent green mask need further segmentation? If so, please use point action; otherwise, use Terminate action.'
            content.append({"type": "text", "text": refinement_prompt})
            self.messages.append({"role": "user", "content": content})

        text = self.render_nothink_prompt(self.messages)
        image_inputs, video_inputs = process_vision_info(self.messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        generated_ids = self.model.generate(
            **inputs,
            generation_config=self.gen_config
        )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        self.messages.append({"role": "assistant", "content": [{"type": "text", "text": output_text}]})

        return self.parse_output(output_text)

    def render_nothink_prompt(self, messages):
        """Stop where qwen3_5_nothink stops: right after <|im_start|>assistant.

        The model jinja otherwise opens a native think block. SFT never inserts
        that block; the short <think> in the answer is ordinary target text.
        """
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for suffix in ("<think>\n\n</think>\n\n", "<think>\n"):
            if text.endswith(suffix):
                return text[: -len(suffix)]
        return text

    def parse_output(self, text):
        """Parse <think> and <action> tags from the model output."""
        think_match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
        action_match = re.search(r"<action>(.*?)</action>", text, re.DOTALL)

        think_content = think_match.group(1).strip() if think_match else ""
        action_content = action_match.group(1).strip() if action_match else ""

        action_type = None
        coords = None

        if "Terminate" in action_content:
            action_type = "Terminate"
        elif "Positive Point" in action_content:
            action_type = "Positive"
            coords_match = re.search(r"\(([\d.]+),\s*([\d.]+)\)", action_content)
            if coords_match:
                coords = (float(coords_match.group(1)), float(coords_match.group(2)))
        elif "Negative Point" in action_content:
            action_type = "Negative"
            coords_match = re.search(r"\(([\d.]+),\s*([\d.]+)\)", action_content)
            if coords_match:
                coords = (float(coords_match.group(1)), float(coords_match.group(2)))

        return {
            "raw": text,
            "think": think_content,
            "action_raw": action_content,
            "action_type": action_type,
            "coords": coords
        }
