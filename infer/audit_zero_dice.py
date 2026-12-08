import collections
import hashlib
import json
import math
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

ROOT = Path('/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent')
SOURCE = ROOT / 'infer/results/qwen3_5vl-9b-lora-iou004-allclicks/holdout2000-rest1500-ckpt1500-a100-c8'
OUT = ROOT / 'infer/results/zero_dice_audit_ckpt1500_v1'
OUT.mkdir(exist_ok=True)
results = json.loads((SOURCE / 'results.json').read_text())
records = []
for index, case in enumerate(results.values()):
    with Image.open(case['image']) as im:
        w, h = im.size
    gt = np.asarray(Image.open(case['mask']).convert('L')) > 0
    pred = np.asarray(Image.open(case['prediction_path']).convert('L')) > 0
    assert gt.shape == pred.shape == (h, w)
    intersection = int((gt & pred).sum())
    dice = 2 * intersection / (gt.sum() + pred.sum() + 1e-6)
    assert abs(dice - case['dice']) < 1e-8
    turns = case['record']['turns']
    first = next((t for t in turns if t.get('coords') is not None), None)
    assert first
    x, y = first['coords']
    coords = {
        'actual': (int(x * w), int(y * h)),
        'round_w_minus_1': (round(x * (w - 1)), round(y * (h - 1))),
        'swap_xy': (int(y * w), int(x * h)),
        'flip_x': (int((1 - x) * w), int(y * h)),
        'flip_y': (int(x * w), int((1 - y) * h)),
        'flip_both': (int((1 - x) * w), int((1 - y) * h)),
    }
    hits = {name: bool(gt[py, px]) if 0 <= px < w and 0 <= py < h else False for name, (px, py) in coords.items()}
    px, py = coords['actual']
    in_bounds = 0 <= px < w and 0 <= py < h
    ys, xs = np.nonzero(gt)
    assert len(xs)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    distance = 0.
    if not hits['actual'] and case['dice'] == 0:
        distances = distance_transform_edt(~gt)
        distance = float(distances[min(max(py, 0), h - 1), min(max(px, 0), w - 1)])
    if case['dice'] == 0:
        if first['action_type'] != 'Positive':
            category = 'initial_negative_point'
        elif not in_bounds:
            category = 'invalid_coordinate'
        elif not hits['actual']:
            category = 'first_point_outside_gt'
        elif not pred.any():
            category = 'point_inside_gt_but_empty_prediction'
        else:
            category = 'point_inside_gt_but_disjoint_prediction'
    else:
        category = 'nonzero_final_dice'
    record = {
        'id': case['id'], 'dataset': case['group'], 'modality': case['modality'],
        'image': case['image'], 'mask': case['mask'], 'prediction': case['prediction_path'],
        'prompt': case['prompt'], 'image_size': [w, h], 'normalized_point': [x, y],
        'pixel_point': [px, py], 'first_action': first['action_type'],
        'first_dice': first.get('dice'), 'final_dice': case['dice'],
        'clicks': case['clicks'], 'terminated': case['terminated'], 'status': case['status'],
        'gt_pixels': int(gt.sum()), 'prediction_pixels': int(pred.sum()),
        'gt_area_fraction': float(gt.mean()), 'gt_bbox': bbox,
        'point_in_gt_bbox': bbox[0] <= px <= bbox[2] and bbox[1] <= py <= bbox[3],
        'point_in_prediction': bool(pred[py, px]) if in_bounds else False,
        'coordinate_transform_hits': hits, 'distance_to_gt_px': distance,
        'distance_to_gt_diagonal_fraction': distance / math.hypot(w, h),
        'category': category,
        'initial_reasoning': first.get('think'),
        'termination_reasoning': turns[-1].get('think') if turns[-1].get('action_type') == 'Terminate' else None,
    }
    records.append(record)
    if (index + 1) % 250 == 0:
        print('audited', index + 1, flush=True)

zero = [r for r in records if r['final_dice'] == 0]
groups = collections.defaultdict(list)
for row in zero:
    groups[row['dataset']].append(row)
# Hamilton apportionment gives a reproducible sample proportional to each
# dataset's zero-Dice count, without letting filesystem ordering choose cases.
quotas = {name: int(len(rows) * 100 / len(zero)) for name, rows in groups.items()}
for name in sorted(groups, key=lambda n: (-(len(groups[n]) * 100 / len(zero) - quotas[n]), n))[:100 - sum(quotas.values())]:
    quotas[name] += 1
rng = random.Random(20261111)
sample = []
for name in sorted(groups):
    sample.extend(rng.sample(sorted(groups[name], key=lambda r: r['id']), quotas[name]))
assert len(sample) == 100

def summarize(rows):
    n = len(rows)
    return {
        'n': n,
        'categories': dict(collections.Counter(r['category'] for r in rows)),
        'first_point_hits_gt': sum(r['coordinate_transform_hits']['actual'] for r in rows),
        'empty_predictions': sum(r['prediction_pixels'] == 0 for r in rows),
        'point_in_prediction': sum(r['point_in_prediction'] for r in rows),
        'zero_cases_terminated': sum(r['final_dice'] == 0 and r['terminated'] for r in rows),
        'transform_hit_counts': {k: sum(r['coordinate_transform_hits'][k] for r in rows) for k in coords},
        'median_gt_area_fraction': float(np.median([r['gt_area_fraction'] for r in rows])),
        'median_distance_to_gt_px': float(np.median([r['distance_to_gt_px'] for r in rows])),
    }

report = {'scope': 'All 1500 newly evaluated cases have full action traces; the original 500 are not included in this pixel-level audit.', 'source': str(SOURCE), 'coordinate_mapping': 'int(x * width), int(y * height), exactly as SAM2Engine.predict', 'all': summarize(records), 'zero': summarize(zero), 'sample100': summarize(sample), 'sample100_dataset_counts': quotas, 'by_dataset': {name: {'all_cases': sum(r['dataset'] == name for r in records), **summarize(rows)} for name, rows in groups.items()}}
(OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
for name, rows in [('all1500', records), ('zero_cases', zero), ('sample100', sample)]:
    with (OUT / (name + '.jsonl')).open('w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

# Diagnostic thumbnails: cyan GT, magenta saved prediction, yellow cross at
# the exact pixel passed to SAM. Individual full-resolution images stay intact.
thumb_dir = OUT / 'sample100_views'
thumb_dir.mkdir(exist_ok=True)
for row in sample:
    rgb = np.asarray(Image.open(row['image']).convert('RGB')).astype(float)
    gt = np.asarray(Image.open(row['mask']).convert('L')) > 0
    pred = np.asarray(Image.open(row['prediction']).convert('L')) > 0
    rgb[gt] = .55 * rgb[gt] + .45 * np.array([0, 230, 240])
    rgb[pred] = .55 * rgb[pred] + .45 * np.array([240, 0, 220])
    im = Image.fromarray(rgb.astype('uint8'))
    draw = ImageDraw.Draw(im)
    x, y = row['pixel_point']
    radius = max(5, im.width // 70)
    draw.line((x-radius,y,x+radius,y),fill='yellow',width=max(2,im.width//250))
    draw.line((x,y-radius,x,y+radius),fill='yellow',width=max(2,im.width//250))
    im.thumbnail((300, 300))
    card = Image.new('RGB', (320, 365), 'white')
    card.paste(im, ((320-im.width)//2, 60))
    d = ImageDraw.Draw(card)
    d.text((8,5), row['id'][:48],fill='black')
    d.text((8,20), row['prompt'][:48],fill='black')
    d.text((8,35), 'GT cyan | pred magenta | click yellow',fill='black')
    card.save(thumb_dir / (row['id'] + '.jpg'), quality=90)

print(json.dumps({k:v for k,v in report.items() if k!='by_dataset'}, ensure_ascii=False, indent=2), flush=True)
