# BiomedParse Initialization for Interactive Medical Segmentation

## 1. Overview
This module evaluates replacing Turn-1 point/box initialization with **BiomedParse / R2-Seg** visual priors to provide stronger initial masks, bounding boxes, or center points for multi-turn SAM2 refinement.

## 2. Pipeline (`biomedparse_init_ibis_infer.py`)
1. **Failure Filtering**: Loads an existing `results.json` and filters failed cases (`IoU = 0`) for targeted evaluation.
2. **Prompt Normalization**: Converts natural-language queries (e.g., `"segment the pancreas"`) into normalized medical entity labels (e.g., `["pancreas"]`).
3. **Category Filtering (`--compatible_only`)**: Optionally retains well-defined anatomical organs.
4. **BiomedParse Inference**: Produces 2D probability maps for each candidate label.
5. **Component Scoring**: Binarizes at `0.5`, extracts the largest connected component, and scores candidates by mean probability, area ratio, and boundary penalty.
6. **Turn-1 Mask Generation**: Converts the best candidate into a Turn-1 mask via `--init_mode`.
7. **Evaluation**: Computes IoU and Dice against ground truth and saves visualizations and JSON metrics.

## 3. Supported Turn-1 Modes (`--init_mode`)
- `biomed_mask`: Directly uses the top connected component from BiomedParse as the Turn-1 mask (no SAM2 required).
- `sam_box`: Extracts the component bounding box (with slight padding) as a box prompt for SAM2.
- `sam_point`: Uses the component center point as a positive point prompt for SAM2.

## 4. Outputs (`--output_dir`)
- `results_biomedparse_init.json`: Per-sample Turn-1 IoU/Dice, center points, bounding boxes, and `__summary__` aggregate metrics.
- `samples/`: Intermediate visualizations (`biomedparse_init_prob.png`, `biomedparse_selected_mask.png`, `turn_1_state.png`).
- `gt_audit/`: Ground-truth vs. prediction audit logs for low-IoU cases.
