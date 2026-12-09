import os
import torch
import numpy as np
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

MEDSAM2_CONFIG = "/share/home/huafuchen01/huangwei/YuHuang/IBISAgent-main/infer/sam2/configs/sam2.1/sam2.1_hiera_t.yaml"


def _load_medsam2(ckpt_path, device):
    """MedSAM2_latest.pt is SAM 2.1 Hiera-T, not SAM2 Hiera-L."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(MEDSAM2_CONFIG)
    OmegaConf.set_struct(cfg, False)
    model = instantiate(cfg.model, _recursive_=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if len(missing) > 20:
        raise RuntimeError("MedSAM2 checkpoint does not match sam2.1_hiera_t: %d missing keys" % len(missing))
    print("[SAM2Engine] MedSAM2 loaded, missing %d, unexpected %d" % (len(missing), len(unexpected)))
    model = model.to(device)
    model.eval()
    return model


class SAM2Engine:
    def __init__(self, model_path="facebook/sam2-hiera-large", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[SAM2Engine] Loading SAM2 model from {model_path} to {self.device}...")
        if os.path.isfile(model_path) and "medsam" in os.path.basename(model_path).lower():
            sam_model = _load_medsam2(model_path, self.device)
            self.predictor = SAM2ImagePredictor(sam_model, device=self.device)
        elif os.path.isfile(model_path):
            sam_model = build_sam2(
                config_file="configs/sam2/sam2_hiera_l.yaml",
                ckpt_path=model_path,
                device=self.device,
            )
            self.predictor = SAM2ImagePredictor(sam_model, device=self.device)
        else:
            self.predictor = SAM2ImagePredictor.from_pretrained(model_path, device=self.device)
        self.reset()
        print("[SAM2Engine] Model loaded successfully.")

    def reset(self):
        """Reset state, clearing click history and masks."""
        self.click_history = []  
        self.previous_low_res_mask = None
        self.previous_scores = None
        self.image_size = None

    def set_image(self, image_pil: Image.Image):
        """Set the input image and compute image embeddings."""
        self.reset()
        self.image_size = image_pil.size  
        print(f"[SAM2Engine] Computing image embeddings (size: {self.image_size})...")
        self.predictor.set_image(image_pil)
        print("[SAM2Engine] Image embeddings computed.")
        
    def _autocast_enabled(self):
        return str(self.device).startswith("cuda")

    def predict(self, point_coords, point_label):
        """
        Predict a mask from a new click coordinate and label.
        Args:
            point_coords: Normalized (x, y) coordinates in [0.0, 1.0].
            point_label: 1 for positive click, 0 for negative click.
        Returns:
            Best 2D binary mask array (H, W).
        """
        abs_x = int(point_coords[0] * self.image_size[0])
        abs_y = int(point_coords[1] * self.image_size[1])
        
        self.click_history.append(([abs_x, abs_y], point_label))
        
        all_coords = np.array([c[0] for c in self.click_history], dtype=np.float32)
        all_labels = np.array([c[1] for c in self.click_history], dtype=np.int32)
        
        mask_input = None
        if self.previous_low_res_mask is not None and self.previous_scores is not None:
            best_idx = np.argmax(self.previous_scores)
            mask_input = self.previous_low_res_mask[best_idx][None, :, :]
            
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self._autocast_enabled()):
            masks, scores, low_res_masks = self.predictor.predict(
                point_coords=all_coords,
                point_labels=all_labels,
                mask_input=mask_input,
                multimask_output=True
            )
            
        self.previous_low_res_mask = low_res_masks
        self.previous_scores = scores
        
        best_mask_idx = np.argmax(scores)
        best_mask = masks[best_mask_idx]
        
        return best_mask

    def predict_box(self, box_coords):
        """
        Use a normalized bbox [x1, y1, x2, y2] as the initial SAM2 prompt.
        Returns the best 2D binary mask array (H, W).
        """
        x1, y1, x2, y2 = box_coords
        width, height = self.image_size
        box = np.array([
            max(0.0, min(1.0, x1)) * width,
            max(0.0, min(1.0, y1)) * height,
            max(0.0, min(1.0, x2)) * width,
            max(0.0, min(1.0, y2)) * height,
        ], dtype=np.float32)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self._autocast_enabled()):
            masks, scores, low_res_masks = self.predictor.predict(
                box=box,
                multimask_output=True,
            )

        self.previous_low_res_mask = low_res_masks
        self.previous_scores = scores
        best_mask_idx = np.argmax(scores)
        return masks[best_mask_idx]
