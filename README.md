# MedSegAgent — Inference Code & Evaluation Dataset

Point-based interactive medical image segmentation agent combining **Qwen3.5-VL-9B** (LoRA fine-tuned) with frozen **MedSAM2**.

## Structure

- `infer/inference_core.py` — Core multi-turn point-and-stop inference loop.
- `infer/mllm_engine.py` — Vision-language model client (vLLM OpenAI-compatible API).
- `infer/sam2_engine.py` — Frozen MedSAM2 mask predictor wrapper.
- `infer/multi_turn.py` — Multi-turn dialogue & green mask overlay state management.
- `infer/metrics.py` — Dice and IoU evaluation metrics.
- `infer/batch_infer.py` — Batched inference runner.
- `infer/eval/` / `infer/holdout_eval/` — Evaluation benchmark runner (`benchmark.py`, vLLM server launch scripts, and chat template).
- `infer/audit_training_cot.py`, `infer/cot_rule_audit_full.py` — Trajectory & CoT quality audit scripts.
- `holdout1600/` — 1,600-image in-domain test set and MedSegAgent inference records:
  - `holdout1600/images/` — 1,565 unique test images across 9 modalities.
  - `holdout1600/masks/` — 1,600 ground-truth binary masks.
  - `holdout1600/predictions/` — Saved predicted masks.
  - `holdout1600/medsegagent_results_1600.json` — Per-sample inference trajectories, coordinates, CoT rationales, and Dice/IoU scores.
