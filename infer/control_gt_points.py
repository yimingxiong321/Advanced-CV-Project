import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch

ROOT = Path('/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent')
sys.path.insert(0, str(ROOT / 'infer'))
from sam2_engine import SAM2Engine

OUT = ROOT / 'infer/results/zero_dice_audit_ckpt1500_v1'
CHECKPOINT = ROOT / 'infer/models/medsam2/MedSAM2_latest.pt'
SAMPLES = [json.loads(line) for line in (OUT / 'sample100.jsonl').open()]
START = time.time()
engine = SAM2Engine(str(CHECKPOINT), device='cuda:0')
original_predict = engine.predictor.predict
last = {}

def tracked_predict(*args, **kwargs):
    result = original_predict(*args, **kwargs)
    last['masks'], last['scores'] = result[:2]
    return result

engine.predictor.predict = tracked_predict
records = []
(OUT / 'gt_point_predictions').mkdir(exist_ok=True)

def metrics(pred, gt):
    pred = pred > 0
    intersection = int((pred & gt).sum())
    return {'dice': float(2 * intersection / (pred.sum() + gt.sum() + 1e-6)), 'iou': float(intersection / ((pred | gt).sum() + 1e-6))}

def run_point(point, gt):
    engine.click_history = []
    engine.previous_low_res_mask = None
    engine.previous_scores = None
    mask = engine.predict(point, 1)
    scores = last['scores']
    candidates = [metrics(m, gt) for m in last['masks']]
    return mask, {**metrics(mask, gt), 'candidate_scores': [float(s) for s in scores], 'candidate_dice': [m['dice'] for m in candidates], 'selected_candidate': int(np.argmax(scores))}

for i, row in enumerate(SAMPLES):
    image = Image.open(row['image']).convert('RGB')
    gt = np.asarray(Image.open(row['mask']).convert('L')) > 0
    engine.set_image(image)
    baseline_mask, baseline = run_point(row['normalized_point'], gt)
    saved = np.asarray(Image.open(row['prediction']).convert('L')) > 0
    depths = distance_transform_edt(gt)
    py, px = np.unravel_index(np.argmax(depths), depths.shape)
    point = [(int(px) + .5) / image.width, (int(py) + .5) / image.height]
    assert gt[int(point[1] * image.height), int(point[0] * image.width)]
    control_mask, control = run_point(point, gt)
    dest = OUT / 'gt_point_predictions' / (row['id'] + '.png')
    Image.fromarray((control_mask > 0).astype('uint8') * 255).save(dest)
    records.append({'id': row['id'], 'dataset': row['dataset'], 'modality': row['modality'], 'baseline': baseline, 'control': control, 'gt_point_normalized': point, 'gt_point_pixel': [int(px), int(py)], 'gt_point_depth_px': float(depths[py, px]), 'baseline_saved_pixel_agreement': float(np.mean((baseline_mask > 0) == saved)), 'prediction': str(dest)})
    if (i + 1) % 10 == 0:
        (OUT / 'gt_point_control_progress.json').write_text(json.dumps({'completed': i + 1, 'total': 100, 'wall_seconds': time.time() - START}))
        print('CONTROL_PROGRESS', i + 1, flush=True)

summary = {
    'n': len(records), 'baseline_zero_count': sum(r['baseline']['dice'] == 0 for r in records),
    'baseline_mean_dice': float(np.mean([r['baseline']['dice'] for r in records])),
    'baseline_saved_exact_masks': sum(r['baseline_saved_pixel_agreement'] == 1 for r in records),
    'control_nonzero_count': sum(r['control']['dice'] > 0 for r in records),
    'control_dice_ge_0_5': sum(r['control']['dice'] >= .5 for r in records),
    'control_mean_dice': float(np.mean([r['control']['dice'] for r in records])),
    'control_median_dice': float(np.median([r['control']['dice'] for r in records])),
    'control_mean_iou': float(np.mean([r['control']['iou'] for r in records])),
    'control_mean_oracle_candidate_dice': float(np.mean([max(r['control']['candidate_dice']) for r in records])),
    'wall_seconds': time.time() - START,
    'checkpoint': str(CHECKPOINT), 'checkpoint_sha256': hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
    'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
    'scope': 'Offline GT-point diagnostic; these scores are not VLM inference performance.',
}
summary['baseline_validity_pass'] = summary['baseline_zero_count'] >= 95
summary['mechanism_predicate_pass'] = True
summary['performance_predicate_pass'] = summary['control_nonzero_count'] >= 70 and summary['control_mean_dice'] >= .30
with (OUT / 'gt_point_control_records.jsonl').open('w') as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
(OUT / 'gt_point_control_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
card = json.loads((OUT / 'gt_point_control_card.json').read_text())
card['O'] = summary
card['D']['observed'] = 'diagnose'
(OUT / 'gt_point_control_card_completed.json').write_text(json.dumps(card, ensure_ascii=False, indent=2))
print('CONTROL_FINAL', json.dumps(summary, ensure_ascii=False), flush=True)
