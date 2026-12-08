"""Audit CoT text without changing accepted trajectories, actions or masks."""
import collections
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image, ImageDraw

BASE = Path('/share/home/huafuchen01/huangwei/XiongYiming')
DATA = BASE / 'MCTS/sft-data-full-iou004/sft_all_clicks_camus_fixed_v1'
TEACHER = BASE / 'MCTS/sft-data-full-iou004/cot_qwen38_effort_probe'
OUT = BASE / 'IBISAgent/IBISAgent/infer/results/cot_quality_audit_v1'
OUT.mkdir(exist_ok=True)

def dataset(image):
    parts = image.split('BiomedParseData/')[-1].split('/')
    if parts[0] == 'MSD':
        return 'MSD-' + parts[1]
    if parts[0] == 'amos22':
        return 'amos22-' + parts[1]
    return parts[0]

def category(query):
    if re.search(r'\b(left|right) kidney\b', query, re.I):
        return 'kidney_laterality'
    if re.search(r'tumou?r|neoplasm|edema|lesion', query, re.I):
        return 'lesion'
    if re.search(r'aorta|cava|adrenal|pancreas|esophagus|duodenum', query, re.I):
        return 'small_structure'
    return None

def text_flags(query, text, point, first):
    flags = []
    if re.search(r'\bCT\b', query) and re.search(r'\bMRI\b|magnetic resonance', text, re.I):
        flags.append('modality_mri_in_ct_query')
    if re.search(r'\bMRI\b', query) and re.search(r'\bCT\b|computed tomography', text, re.I):
        flags.append('modality_ct_in_mri_query')
    if re.search(r'ultrasound|sonograph|ultrasonogram', query, re.I) and re.search(r'\bMRI\b|\bCT\b|magnetic resonance', text, re.I):
        flags.append('modality_ct_mri_in_ultrasound_query')
    if first and re.search(r'(?:current|existing|green) mask (?:covers|extends|captures|includes|is |has )|mask currently (?:covers|extends|includes)', text, re.I):
        flags.append('possible_mask_description_before_first_click')
    if re.search(r'ground truth|\boracle\b|false positive|false negative|\bIoU\b', text, re.I):
        flags.append('privileged_teacher_information')
    if point:
        # Candidate flags only: explicit image-side claims may describe another
        # structure. Require image review before treating them as actual errors.
        for match in re.finditer(r'(?:(?:upper|lower|top|bottom)[ -])?(left|right)(?:[ -]hand)?(?:[ -](?:side|half|portion|part|region|quadrant))?\s+of\s+(?:the\s+)?(?:image|frame|field|view)', text, re.I):
            side = match.group(1).lower()
            if (side == 'left' and point[0] >= .60) or (side == 'right' and point[0] <= .40):
                flags.append('possible_screen_side_contradiction:' + match.group(0))
        coordinate_mentions = re.findall(r'\(\s*(0\.\d+)\s*,\s*(0\.\d+)\s*\)', text)
        if any(abs(float(x)-point[0]) > .001 or abs(float(y)-point[1]) > .001 for x,y in coordinate_mentions):
            flags.append('different_coordinate_in_rationale')
    return flags

counts = collections.Counter()
flag_counts = collections.Counter()
first_rows = []
flagged = []
termination_counts = collections.Counter()
for index, line in enumerate((DATA / 'train.jsonl').open()):
    row = json.loads(line)
    query = next(m['value'] for m in row['conversations'] if m['from'] == 'human')
    answer = row['conversations'][-1]['value']
    think = re.search(r'<think>(.*?)</think>', answer, re.S)
    text = think.group(1).strip() if think else ''
    action_match = re.search(r'<action>(.*?)</action>', answer, re.S)
    action = action_match.group(1).strip() if action_match else ''
    point_match = re.search(r'Point\s*\(([^,]+),\s*([^\)]+)\)', action)
    point = [float(v) for v in point_match.groups()] if point_match else None
    first = len(row['images']) == 1
    counts['rows'] += 1
    counts['first_turn_rows'] += first
    counts['terminate_rows'] += action == 'Terminate'
    flags = text_flags(query, text, point, first)
    flag_counts.update(set(flags))
    item = {'id': hashlib.sha256((row['images'][0]+query).encode()).hexdigest()[:20], 'train_line_1based': index+1, 'dataset': dataset(row['images'][0]), 'image': row['images'][0], 'query': query, 'reasoning': text, 'answer': answer, 'action': action, 'point': point, 'first_turn': first, 'flags': flags, 'category': category(query)}
    if first:
        first_rows.append(item)
    if flags:
        flagged.append(item)
    if action == 'Terminate':
        for label, pattern in [('minor_mismatch_negligible',r'clinically insignificant|negligible|minor imperfection|minor irregular|minor mismatch'),('another_click_not_helpful',r'another single point|further refinement unnecessary|another point would not|no further refinement')]:
            termination_counts[label] += bool(re.search(pattern,text,re.I))

rng = random.Random(20261111)
sample = []
for cat, number in [('small_structure',40),('kidney_laterality',30),('lesion',30)]:
    rows = [r for r in first_rows if r['category'] == cat]
    by_ds = collections.defaultdict(list)
    for r in rows:
        by_ds[r['dataset']].append(r)
    quotas = {ds:int(len(v)*number/len(rows)) for ds,v in by_ds.items()}
    for ds in sorted(by_ds,key=lambda ds:(-(len(by_ds[ds])*number/len(rows)-quotas[ds]),ds))[:number-sum(quotas.values())]:
        quotas[ds]+=1
    for ds in sorted(by_ds):
        sample.extend(rng.sample(sorted(by_ds[ds],key=lambda r:r['id']),quotas[ds]))
assert len(sample)==100

# Add up to 30 targeted image-side candidates to establish concrete examples;
# keep these separate from the random sample and do not use them for prevalence.
targeted = [r for r in first_rows if any(f.startswith('possible_screen_side_contradiction') for f in r['flags']) and r['category']]
targeted = sorted(targeted,key=lambda r:r['id'])[:30]
review = {r['id']:r for r in sample+targeted}
folder_indexes = {}

def source_record(row):
    image = Path(row['image'])
    name = row['dataset']
    folders = [name, name+'-train']
    # Radiography first-level names do not preserve subdataset; not sampled here.
    candidates = []
    for folder in folders:
        path = TEACHER/'ct_nothink'/folder
        if not path.exists():
            continue
        if folder not in folder_indexes:
            mapping=collections.defaultdict(list)
            for f in path.glob('*.json'):
                mapping[f.name.split('__',1)[0]].append(f)
            folder_indexes[folder]=mapping
        candidates.extend(folder_indexes[folder].get(image.stem,[]))
    target=re.sub(r'^<image>Segment:\s*','',row['query']).strip().rstrip('.')
    for f in candidates:
        obj=json.loads(f.read_text())
        if obj['image']==row['image'] and obj['target'].strip().rstrip('.')==target:
            return obj,f
    raise ValueError('No teacher source for '+row['query']+' '+row['image'])

(OUT/'review_views').mkdir(exist_ok=True)
for i,row in enumerate(review.values()):
    try:
        teacher,path=source_record(row)
        row['teacher_source']=str(path)
        row['mask']=teacher['mask_file']
        row['trajectory']=teacher['traj_json']
        # The GT and click are references for explanation review, not targets
        # of this audit. Accepted trajectory records are never modified.
        gt=np.asarray(Image.open(row['mask']).convert('L'))>0
        raw=Image.open(row['image']).convert('RGB');w,h=raw.size
        ys,xs=np.nonzero(gt)
        row['gt_bbox']=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]
        row['gt_centroid_normalized']=[float(xs.mean()/w),float(ys.mean()/h)]
        row['image_exif_orientation']=raw.getexif().get(274)
        rgb=np.asarray(raw).astype(float);rgb[gt]=.55*rgb[gt]+.45*np.array([0,230,240]);im=Image.fromarray(rgb.astype('uint8'));draw=ImageDraw.Draw(im);x=int(row['point'][0]*w);y=int(row['point'][1]*h);radius=max(6,w//65);draw.line((x-radius,y,x+radius,y),fill='yellow',width=max(2,w//250));draw.line((x,y-radius,x,y+radius),fill='yellow',width=max(2,w//250));im.thumbnail((360,360));card=Image.new('RGB',(380,420),'white');card.paste(im,((380-im.width)//2,55));d=ImageDraw.Draw(card);d.text((7,4),row['id']+' | '+row['dataset'],fill='black');d.text((7,20),row['query'].replace('<image>Segment: ','')[:60],fill='black');d.text((7,36),'GT cyan | accepted teacher click yellow',fill='black');card.save(OUT/'review_views'/(row['id']+'.jpg'),quality=93)
    except Exception as exc:
        row['source_lookup_error']=repr(exc)
    if (i+1)%20==0:print('review_prepared',i+1,flush=True)

report={'dataset':str(DATA),'scope':'Last teacher reply per training row; first-turn sample 40 small structure / 30 kidney laterality / 30 lesion, seed 20261111. Fixed trajectories and actions; no source samples edited.','counts':dict(counts),'text_screening_candidates_not_verified_errors':dict(flag_counts),'terminate_phrase_counts':dict(termination_counts),'candidate_first_turns_by_category':dict(collections.Counter(r['category'] for r in first_rows if r['category'])),'random_sample_n':100,'targeted_screen_side_review_n':len(targeted),'review_lookup_failures':[r['source_lookup_error'] for r in review.values() if 'source_lookup_error'in r]}
(OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
for name,rows in [('random_sample100',sample),('targeted_screen_side',targeted),('review_all',list(review.values())),('text_flagged_all',flagged)]:
    with (OUT/(name+'.jsonl')).open('w') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
