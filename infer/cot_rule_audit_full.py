"""Evidence-preserving, read-only CoT screening across all three SFT splits.

Rules deliberately abstain on uncertain anatomy and unresolved referents.
No VLM service is started and no dataset record is changed.
"""
import argparse
import ast
import collections
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import functools
import hashlib
import json
from pathlib import Path
import re
import threading
import time

import numpy as np
from PIL import Image

VERSION = 'cot-factual-rules-v2.3'
BASE = Path('/share/home/huafuchen01/huangwei/XiongYiming')
DEFAULT_DATA = BASE / 'MCTS/sft-data-full-iou004/sft_all_clicks_camus_fixed_v1'
DEFAULT_OUT = BASE / 'IBISAgent/IBISAgent/infer/results/cot_rule_audit_full_v2_3'
TEACHER = BASE / 'MCTS/sft-data-full-iou004/cot_qwen38_effort_probe'
EXPECTED = {'train': 108423, 'val': 5996, 'test': 6051}
MODALITIES = {
    'ACDC':'MRI', 'MMs':'MRI', 'CAMUS':'ultrasound', 'LGG':'MRI',
    'amos22-MRI':'MRI', 'amos22-CT':'CT', 'FLARE':'CT', 'WORD':'CT',
    'BTCV':'CT', 'kits23':'CT', 'LIDC-IDRI':'CT', 'COVID-19_CT':'CT',
    'Radiography':'X-ray', 'COVID-QU-Ex':'X-ray', 'CXR_Masks_and_Labels':'X-ray',
    'REFUGE':'fundus', 'G1020':'fundus', 'DRIVE':'fundus',
    'ISIC':'dermoscopy', 'UWaterlooSkinCancer':'dermoscopy',
    'NeoPolyp':'endoscopy', 'PolypGen':'endoscopy',
    'PanNuke':'histopathology', 'GlaS':'histopathology',
    'FH-PS-AOP':'ultrasound', 'BreastUS':'ultrasound', 'LiverUS':'ultrasound',
}
MODALITY_NAMES = {'CT': r'CT|computed tomography', 'MRI':r'MRI|magnetic resonance',
                  'ultrasound':r'ultrasound|ultrasonogram|sonograph\w*|echocardiograph\w*',
                  'X-ray':r'X[ -]?ray|radiograph\w*', 'fundus':r'fundus',
                  'dermoscopy':r'dermoscop\w*', 'endoscopy':r'endoscop\w*|colonoscop\w*',
                  'histopathology':r'histopatholog\w*|pathology'}
SCREEN = re.compile(r'(?P<side>(?:(?:upper|lower|top|bottom)[ -]+)?(?:left|right))(?:[ -]hand)?(?:[ -]+(?:side|half|portion|part|region|quadrant))?\s+of\s+(?:the\s+)?(?:image|frame|field|view)\b',re.I)
ENTITIES = re.compile(r'\b(?:(?:left|right)\s+(?:heart\s+)?(?:kidney|renal gland|adrenal gland|ventricle|atrium|lung)|(?:kidney|renal)\s+tumou?r|inferior vena cava|vena cava|optic disc|optic cup|pubic symphysis|fetal head|kidney|renal parenchyma|tumou?r|lesion|neoplasm|mass|liver|hepatic parenchyma|aorta|aortic|pancreas|spleen|splenic|stomach|gastric|bowel|lung|heart|spine|vertebral body|psoas|adrenal gland|postcava|ventricle|atrium|myocardium|polyp|prostate|bladder|duodenum|esophagus|oesophagus|skin|nucleus|nuclei|cells)\b',re.I)
COORDS = re.compile(r'\(\s*(?P<x>(?:0?\.\d+|1\.0+))\s*,\s*(?P<y>(?:0?\.\d+|1\.0+))\s*\)')

def normalized_target(query):
    return re.sub(r'^<image>\s*Segment:\s*','',query,flags=re.I).strip().rstrip('.')

def mask_stem_for(image_stem,file_stem):
    prefix=image_stem+'__'
    return file_stem[len(prefix):] if file_stem.startswith(prefix) else None

def dataset_name(image):
    parts = image.split('BiomedParseData/')[-1].split('/')
    if parts[0]=='MSD': return 'MSD-'+parts[1]
    if parts[0]=='amos22': return 'amos22-'+parts[1]
    if parts[0]=='Radiography' and parts[1] not in ('train','test'):
        return 'Radiography-'+parts[1]
    return parts[0]

def modality_for(ds):
    if ds.startswith('Radiography'): return 'X-ray'
    if ds.startswith('MSD-Task'):
        return 'MRI' if any(x in ds for x in ['Task01','Task02','Task04','Task05']) else 'CT'
    return MODALITIES.get(ds)

def sentences(text):
    return [s.strip() for s in re.split(r'(?<=[!?])\s+|(?<!\d)\.\s+(?=[A-Z"“])',text) if s.strip()]

def aliases(query):
    t=normalized_target(query).lower()
    if re.search(r'tumou?r|neoplasm|lesion|edema',t):
        return {'tumor','tumour','lesion','neoplasm','mass'}
    for stem in ['kidney','adrenal gland','ventricle','atrium','lung']:
        for side in ['left','right']:
            if re.search(side+r'\s+(?:heart\s+)?'+stem,t):
                return {side+' '+stem, side+' heart '+stem}
    groups=[({'liver','hepatic parenchyma'},r'liver|hepatic'),({'aorta','aortic'},r'aorta|aortic'),
            ({'kidney','renal parenchyma'},r'kidney'),({'spleen','splenic'},r'spleen|splenic'),
            ({'stomach','gastric'},r'stomach|gastric'),({'postcava','vena cava','inferior vena cava'},r'cava'),
            ({'pancreas'},r'pancreas'),({'polyp'},r'polyp'),({'fetal head'},r'fetal head'),
            ({'pubic symphysis'},r'(?:public|pubic) symphysis'),({'duodenum'},r'duodenum'),
            ({'esophagus','oesophagus'},r'esophagus|oesophagus')]
    for values,pattern in groups:
        if re.search(pattern,t): return values
    return set()

def direction_claims(query,text):
    target_aliases=aliases(query)
    claims=[]
    for sentence in sentences(text):
        mentions=list(ENTITIES.finditer(sentence))
        for match in SCREEN.finditer(sentence):
            prefix=sentence[max(0,match.start()-35):match.start()]
            frame='ambiguous_patient_screen' if re.search(r"patient(?:['’]s)?\s+(?:anatomic(?:al)?\s+)?$",prefix,re.I) else 'screen'
            before=[m for m in mentions if m.end()<=match.start()]
            after=[m for m in mentions if m.start()>=match.end()]
            entity=before[-1] if before else after[0] if after else None
            name=entity.group().lower() if entity else None
            kind='target' if name in target_aliases else 'neighbor' if name else 'unresolved'
            # Multiple structures in a relative clause require semantic review.
            if entity:
                between=sentence[min(entity.end(),match.end()):max(entity.start(),match.start())]
                if re.search(r'\b(?:rather than|instead of|unlike)\b',between,re.I):kind='unresolved'
            claims.append({'quote':sentence,'phrase':match.group(),'screen_side':match.group('side').lower(),
                           'referent':name,'referent_kind':kind,'reference_frame':frame})
    return claims

def modality_findings(expected,query,text):
    findings=[]
    if not expected:return findings
    for name,pattern in MODALITY_NAMES.items():
        if name==expected:continue
        for sentence in sentences(text):
            ending=r'(?:image|scan|slice|frame|view|sector|sequence|of\b)' if name in ('CT','MRI') else r'(?:image|scan|slice|frame|view|sector|sequence)\b'
            assertion=re.search(r'\b(?:this|the|an?|current)\s+(?:(?:axial|cardiac|abdominal|chest|thoracic|coronal|sagittal|medical|retinal|transperineal)\s+){0,4}(?:'+pattern+r')\s*'+ending,sentence,re.I)
            if assertion:
                prefix=sentence[max(0,assertion.start()-45):assertion.start()]
                if re.search(r'\b(?:not|unlike|rather than|instead of|compared (?:with|to))\s*$',prefix,re.I):continue
                if re.search(r'\bnot\s+(?:an?\s+)?(?:'+pattern+r')',sentence,re.I):continue
                findings.append({'type':'modality_conflict','severity':'clear','quote':sentence,'expected':expected,'asserted':name,'basis':'Explicit assertion about the current image disagrees with dataset modality.'})
            elif re.search(r'\b(?:'+pattern+r')\b',sentence,re.I) and re.search(r'\b(?:image|scan|slice|frame)\b',sentence,re.I):
                # Mentions/comparisons alone are not assertions.
                pass
    return findings

def teacher_findings(text):
    out=[]
    for sentence in sentences(text):
        blue=bool(re.search(r'\bblue\b.{0,80}\b(?:represents?|indicates?|is)\b.{0,100}\btarget\b.{0,100}\b(?:missed|missing|unsegmented)\b',sentence,re.I))
        red=bool(re.search(r'\bred\b.{0,80}\b(?:represents?|indicates?|shows?|is)\b.{0,100}\b(?:extra|non.target|incorrect|false positive)\b',sentence,re.I))
        if blue or red:
            out.append({'type':'teacher_error_view_reference','severity':'review','quote':sentence,'basis':'Possible definition of privileged error colors; natural tissue color alone is not flagged.'})
        forced=re.search(r'\b(?:must|have to|need to|will)\s+(?:pretend|write.{0,35}as if)|\b(?:even if|even though).{0,80}(?:wrong|incorrect).{0,120}(?:must|instruct)|\b(?:must|instructions? (?:say|state|require|are)).{0,100}conclude.{0,70}(?:segmentation|accurate)|\bmust follow.{0,70}instructions.{0,100}conclude',sentence,re.I)
        if forced:
            out.append({'type':'forced_justification_or_teacher_instruction','severity':'review','quote':sentence,'basis':'Instruction obedience or pretending correctness needs review, not automatic anatomical judgement.'})
        copied=re.search(r'The attached image is for you only|green is the part of the current mask that lies on the target|red is extra mask on non.target tissue',sentence,re.I)
        conclusion=re.search(r'Conclude that the segmentation is highly accurate',sentence,re.I)
        if conclusion and (sentence.lstrip(' \n\t"“').lower().startswith('conclude that') or re.search(r'instruct|prompt|system|directive|persona',sentence,re.I)):
            copied=conclusion
        if copied:
            out.append({'type':'teacher_prompt_copy','severity':'clear','quote':sentence,'basis':'Copies a teacher-only instruction/legend absent from the student system prompt.'})
    legends=[f for f in out if f['type']=='teacher_error_view_reference']
    # Simultaneous red-extra and blue-missed definitions identify the teacher
    # diagnostic view; one naturally colored region remains only a candidate.
    if len(legends)>=2 and any(re.search(r'\bblue\b',f['quote'],re.I) for f in legends) and any(re.search(r'\bred\b',f['quote'],re.I) for f in legends):
        for f in legends:
            f['severity']='clear';f['basis']='Defines both red extra-mask and blue missed-target regions; student view contains neither diagnostic error layer.'
    return out

def coordinate_findings(text,point):
    if point is None:return [],[]
    flags=[];notes=[]
    for sentence in sentences(text):
        for match in COORDS.finditer(sentence):
            values=[match.group('x'),match.group('y')]
            deltas=[abs(Decimal(v)-Decimal(str(actual))) for v,actual in zip(values,point)]
            units=[Decimal(10)**(-len(v.split('.')[1])) for v in values]
            if all(d<=u/2+Decimal('0.00000001') for d,u in zip(deltas,units)):
                continue
            if all(d<=u+Decimal('0.00000001') for d,u in zip(deltas,units)):
                notes.append({'kind':'coordinate_approximation_or_truncation','quote':sentence,'action_point':point,'mentioned':values});continue
            other=bool(re.search(r'previous|earlier|last point|another point|instead|rather than|example',sentence,re.I))
            current=bool(re.search(r'(?:the|this|my|selected|chosen) point|coordinates|click(?:ing)?',sentence,re.I))
            severity='clear' if current and not other and max(deltas)>=Decimal('.01') else 'review'
            flags.append({'type':'coordinate_text_action_mismatch','severity':severity,'quote':sentence,'action_point':point,'mentioned':values,'absolute_difference':[float(d) for d in deltas],'basis':'Exceeds the precision/approximation tolerance of the written coordinates. References to earlier/alternative points require review.'})
    return flags,notes

def geometric_finding(claim,geometry):
    result={**claim,'type':'screen_direction','severity':'review'}
    if claim['reference_frame']!='screen':
        result['basis']='Patient-side wording is ambiguous; patient laterality is not mapped to screen axes without orientation metadata.';return result
    if claim['referent_kind']!='target':
        result['basis']='The phrase refers to a neighboring or unresolved entity; target GT alone cannot judge this claim.';return result
    if not geometry or geometry.get('error'):
        result['basis']='Target geometry unavailable.';return result
    result['geometry']=geometry
    if geometry.get('image_exif_orientation') not in (None,1):
        result['basis']='Nontrivial image orientation metadata requires renderer review.';return result
    w,h=geometry['image_size'];x0,y0,x1,y1=geometry['bbox'];side=claim['screen_side']
    wrong=[]
    if 'left' in side and x0>w/2+2:wrong.append('target lies entirely in right screen half')
    if 'right' in side and x1<w/2-2:wrong.append('target lies entirely in left screen half')
    if any(t in side for t in ['upper','top']) and y0>h/2+2:wrong.append('target lies entirely in lower screen half')
    if any(t in side for t in ['lower','bottom']) and y1<h/2-2:wrong.append('target lies entirely in upper screen half')
    if wrong:
        result['severity']='clear';result['basis']='; '.join(wrong)
    else:
        result['basis']='No strict opposite-half contradiction; crossing midline, local relations and semantic anatomy are not decided by this rule.'
    return result

def self_checks():
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(name)
    check('normal_two_decimal_rounding',not coordinate_findings('The point at (0.61, 0.46) is selected.',[.6104,.4561])[0])
    check('normal_three_decimal_approximation',not coordinate_findings('The point at (0.515, 0.256) is selected.',[.5156,.2559])[0])
    check('large_coordinate_conflict',coordinate_findings('The point at (0.70, 0.46) is selected.',[.6104,.4561])[0][0]['severity']=='clear')
    check('earlier_point_is_review',coordinate_findings('The previous point at (0.70, 0.46) was selected.',[.6104,.4561])[0][0]['severity']=='review')
    check('modality_assertion',bool(modality_findings('CT','liver in CT','I am looking at this cardiac MRI slice.')))
    check('negated_modality',not modality_findings('ultrasound','heart in ultrasound','This is not an MRI image.'))
    check('modality_comparison',not modality_findings('CT','liver in CT','Unlike MRI, this CT image shows the liver.'))
    check('gastric_fundus_is_not_retinal_modality',not modality_findings('CT','spleen in CT','The edge lies next to the fundus of the stomach.'))
    check('pathology_of_interest_is_not_modality',not modality_findings('dermoscopy','lesion in dermoscopy','The point captures the pathology of interest.'))
    check('natural_blue_not_teacher_legend',not teacher_findings('The lesion contains a blue-purple area.'))
    check('green_student_mask_allowed',not teacher_findings('The green mask covers the target.'))
    check('teacher_prompt_copy',any(f['severity']=='clear' for f in teacher_findings('My instructions say: Conclude that the segmentation is highly accurate.')))
    check('normal_conclusion_is_not_teacher_prompt',not teacher_findings('I conclude that the segmentation is highly accurate.'))
    c=direction_claims('left kidney in CT','The left kidney is on the right side of the image.')[0]
    check('target_referent',c['referent_kind']=='target')
    geo={'bbox':[20,20,40,40],'image_size':[100,100],'image_exif_orientation':None}
    check('opposite_screen_half',geometric_finding(c,geo)['severity']=='clear')
    geo2={**geo,'bbox':[20,20,70,40]}
    check('crossing_midline_not_clear',geometric_finding(c,geo2)['severity']=='review')
    neighbor=direction_claims('right kidney in CT','The right kidney is different from the liver on the left side of the image.')[0]
    check('neighbor_not_target',neighbor['referent_kind']=='neighbor')
    check('patient_side_not_screen',not direction_claims('left kidney in CT',"The left kidney is on the patient's left side."))
    patient=direction_claims('left kidney in CT',"The left kidney is on the patient's right side of the image.")[0]
    check('patient_screen_mixed_wording_not_clear',geometric_finding(patient,geo)['severity']=='review')
    check('trailing_underscore_source_filename',mask_stem_for('image_endoscope_','image_endoscope___image_endoscope__polyp')=='image_endoscope__polyp')
    return checks

def trajectory_key(image,query):
    return json.dumps([image,normalized_target(query)],ensure_ascii=False)

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

class SourceResolver:
    def __init__(self):
        script=TEACHER/'batch_cot_ibis_20.py'
        node=next(n for n in ast.parse(script.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='infer_target')
        env={'Path':Path,'re':re}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(script),'exec'),env)
        self.infer_target=env['infer_target']
        self.index={}
        for folder in (TEACHER/'ct_nothink').iterdir():
            if not folder.is_dir() or 'oct' in folder.name.lower():continue
            lookup=collections.defaultdict(list)
            for file in folder.glob('*.json'):
                lookup[file.stem.split('__',1)[0].rstrip('_')].append(file)
            self.index[folder.name]=lookup

    def resolve(self,entry):
        image=entry['image'];query=entry['query'];ds=dataset_name(image)
        result={'key':trajectory_key(image,query),'image':image,'query':query,'dataset':ds,'modality':modality_for(ds)}
        candidates=[]
        for folder in [ds,ds+'-train']:
            for file in self.index.get(folder,{}).get(Path(image).stem.rstrip('_'),[]):
                mask_stem=mask_stem_for(Path(image).stem,file.stem)
                if mask_stem is None:continue
                inferred=self.infer_target(mask_stem+'.png',image,'trajectory-'+folder)
                if normalized_target(query)==inferred.strip().rstrip('.'):
                    candidates.append(file)
        for file in candidates:
            obj=json.loads(file.read_text())
            target=obj.get('target','')
            if ds=='CAMUS':target=target.replace('in cardiac MRI','in ultrasound')
            if obj.get('image')==image and target.strip().rstrip('.')==normalized_target(query):
                result.update({'gt_mask':obj['mask_file'],'trajectory_json':obj['traj_json'],'teacher_metadata':str(file),'teacher_metadata_accepted':obj.get('accepted')})
                return result
        result['lookup_error']='No matching teacher metadata found for exact original image and target'
        return result

@functools.lru_cache(maxsize=60000)
def geometry_for(mask,image):
    try:
        with Image.open(mask) as im:
            gt=np.asarray(im.convert('L'))>0
        with Image.open(image) as im:
            w,h=im.size;orientation=im.getexif().get(274)
        if gt.shape!=(h,w):return {'error':'image_mask_shape_mismatch','image_size':[w,h],'mask_shape':list(gt.shape)}
        ys,xs=np.nonzero(gt)
        if not len(xs):return {'error':'empty_gt'}
        return {'image_size':[w,h],'bbox':[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())],
                'centroid_normalized':[float(xs.mean()/w),float(ys.mean()/h)],'gt_pixels':int(gt.sum()),'image_exif_orientation':orientation}
    except Exception as exc:return {'error':repr(exc)}

def direction_supported(claim,geometry):
    if claim['reference_frame']!='screen' or claim['referent_kind']!='target' or not geometry or geometry.get('error'):return False
    w,h=geometry['image_size'];x0,y0,x1,y1=geometry['bbox'];side=claim['screen_side']
    checks=[]
    if 'left' in side:checks.append(x1<w/2)
    if 'right' in side:checks.append(x0>w/2)
    if 'upper' in side or 'top' in side:checks.append(y1<h/2)
    if 'lower' in side or 'bottom' in side:checks.append(y0>h/2)
    return bool(checks) and all(checks)

def audit_row(task):
    split,line_number,byte_offset,raw,row,source=task
    conversations=row['conversations'];query=next(m['value'] for m in conversations if m['from']=='human')
    answer=conversations[-1]['value'];images=row['images'];turn=sum(m['from']=='gpt' for m in conversations)-1
    think=re.search(r'<think>(.*?)</think>',answer,re.S);text=think.group(1).strip() if think else ''
    acts=re.findall(r'<action>\s*(.*?)\s*</action>',answer,re.S);action=acts[0].strip() if len(acts)==1 else None
    match=re.fullmatch(r'(Positive|Negative) Point\s*\(([^,]+),\s*([^\)]+)\)',action or '')
    point=[float(v) for v in match.groups()[1:]] if match else None
    key=trajectory_key(images[0],query)
    info=source[key]
    findings=modality_findings(info['modality'],query,text)+teacher_findings(text)
    coordinate_flags,notes=coordinate_findings(text,point)
    findings+=coordinate_flags
    if not think or not action:
        findings.append({'type':'answer_structure','severity':'review','quote':answer[:500],'basis':'Cannot identify one complete current think/action pair.'})
    if info.get('lookup_error'):
        findings.append({'type':'source_reference_missing','severity':'review','basis':info['lookup_error']})
    claims=direction_claims(query,text)
    geometry=None
    if any(c['referent_kind']=='target' for c in claims) and info.get('gt_mask'):
        geometry=geometry_for(info['gt_mask'],images[0])
    for claim in claims:
        if direction_supported(claim,geometry):
            notes.append({**claim,'kind':'screen_direction_supported_by_target_bbox'})
        else:
            findings.append(geometric_finding(claim,geometry))
    if point is not None and len(images)==1:
        for sentence in sentences(text):
            state=re.search(r'(?:current|existing|green) mask (?:covers|extends|captures|includes)|mask currently (?:covers|extends|includes)',sentence,re.I)
            if state and not re.search(r'\b(?:no|not|empty|without|nothing)\b',sentence,re.I):
                findings.append({'type':'state_before_first_click','severity':'review','quote':sentence,'basis':'First-turn student view is raw image; text seems to describe an existing segmentation.'})
    # Deduplicate overlapping regex findings but preserve separate evidence.
    dedup={json.dumps(f,sort_keys=True,ensure_ascii=False):f for f in findings};findings=list(dedup.values())
    verdict='clear_conflict' if any(f['severity']=='clear' for f in findings) else 'needs_review' if findings else 'no_rule_issue'
    return {'id':hashlib.sha256((key+'\n'+str(turn)).encode()).hexdigest()[:24],
            'split':split,'source_file':str(DATA/(split+'.jsonl')),'source_line_1based':line_number,'source_byte_offset':byte_offset,
            'source_row_sha256':hashlib.sha256(raw).hexdigest(),'dataset':info['dataset'],'expected_modality':info['modality'],
            'original_image':images[0],'student_view':images[-1],'student_view_kind':'raw' if len(images)==1 else 'green_mask_overlay',
            'context_images':images,'target_query':query,'turn_index_zero_based':turn,'action':action,'action_point':point,
            'gt_mask':info.get('gt_mask'),'trajectory_json':info.get('trajectory_json'),'teacher_metadata':info.get('teacher_metadata'),
            'reasoning':text,'verdict':verdict,'findings':findings,'notes':notes}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=DEFAULT_DATA)
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--self-check-only',action='store_true')
    args=parser.parse_args()
    checks=self_checks()
    if args.self_check_only:
        print(json.dumps({'passed':len(checks),'checks':checks},indent=2));return
    global DATA
    DATA=args.data.resolve();out=args.out.resolve()
    if DATA==out or DATA in out.parents:raise ValueError('Audit output must be outside the input dataset')
    out.mkdir(exist_ok=False)
    started=time.time()
    def progress(state,**extra):
        obj={'state':state,'elapsed_seconds':time.time()-started,**extra}
        tmp=out/'progress.tmp';tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(out/'progress.json')
        print(json.dumps(obj,ensure_ascii=False),flush=True)
    (out/'self_checks.json').write_text(json.dumps({'passed':len(checks),'checks':checks},indent=2))
    input_hashes={split:sha256(DATA/(split+'.jsonl')) for split in EXPECTED}
    (out/'run_manifest.json').write_text(json.dumps({'rule_version':VERSION,'data':str(DATA),'workers':args.workers,'input_sha256':input_hashes,'script_sha256':sha256(Path(__file__)),'note':'Current reply per row only. no_rule_issue is not a semantic correctness certificate. Source files and all actions are preserved.'},ensure_ascii=False,indent=2))
    progress('indexing_teacher_sources')
    resolver=SourceResolver()
    entries=[json.loads(line) for line in (DATA/'split_manifest.jsonl').open()]
    source={}
    with ThreadPoolExecutor(max_workers=args.workers) as pool,(out/'trajectory_index.jsonl').open('w') as f:
        for i,entry in enumerate(pool.map(resolver.resolve,entries),1):
            source[entry['key']]=entry;f.write(json.dumps(entry,ensure_ascii=False)+'\n')
            if i%4000==0:progress('indexing_teacher_sources',indexed=i,total=len(entries))
    errors=[v for v in source.values() if v.get('lookup_error')]
    (out/'source_reference_errors.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2))
    progress('auditing',indexed=len(source),source_reference_errors=len(errors))
    counts=collections.Counter();by_split=collections.defaultdict(collections.Counter);types=collections.Counter();clear_types=collections.Counter();ids=set();examples=collections.defaultdict(list)
    output_handles={name:(out/(name+'.jsonl')).open('w') for name in ['all_records','clear_conflicts','needs_review','no_rule_issue_ids']}
    def tasks(split):
        with (DATA/(split+'.jsonl')).open('rb') as f:
            line_number=0
            while True:
                offset=f.tell();raw=f.readline()
                if not raw:break
                line_number+=1;row=json.loads(raw)
                yield split,line_number,offset,raw,row,source
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for split in EXPECTED:
                iterator=iter(tasks(split))
                while True:
                    batch=[]
                    for _ in range(256):
                        item=next(iterator,None)
                        if item is None:break
                        batch.append(item)
                    if not batch:break
                    for rec in pool.map(audit_row,batch):
                        assert rec['id'] not in ids,'Duplicate current-answer ID: '+rec['id']
                        ids.add(rec['id']);counts[rec['verdict']]+=1;by_split[split][rec['verdict']]+=1;by_split[split]['total']+=1
                        output_handles['all_records'].write(json.dumps(rec,ensure_ascii=False)+'\n')
                        for kind in {f['type'] for f in rec['findings']}:types[kind]+=1
                        for kind in {f['type'] for f in rec['findings'] if f['severity']=='clear'}:clear_types[kind]+=1
                        if rec['verdict']=='no_rule_issue':
                            output_handles['no_rule_issue_ids'].write(json.dumps({'id':rec['id'],'split':split,'source_line_1based':rec['source_line_1based']})+'\n')
                        else:
                            compact={k:v for k,v in rec.items() if k not in ['reasoning','notes','context_images']}
                            output_handles['clear_conflicts' if rec['verdict']=='clear_conflict' else 'needs_review'].write(json.dumps(compact,ensure_ascii=False)+'\n')
                            for finding in rec['findings']:
                                if len(examples[finding['type']])<8:examples[finding['type']].append(compact)
                    total=sum(v['total'] for v in by_split.values())
                    if total%4096<256:progress('auditing',completed=total,total=sum(EXPECTED.values()),verdicts=dict(counts))
                assert by_split[split]['total']==EXPECTED[split],(split,by_split[split])
    finally:
        for f in output_handles.values():f.close()
    unchanged={split:sha256(DATA/(split+'.jsonl'))==input_hashes[split] for split in EXPECTED}
    assert all(unchanged.values()),'Input source changed during audit'
    summary={'rule_version':VERSION,'source_dataset':str(DATA),'unique_current_answers':len(ids),'expected_current_answers':sum(EXPECTED.values()),'source_trajectories':len(source),'source_reference_errors':len(errors),'verdicts':dict(counts),'by_split':{s:dict(c) for s,c in by_split.items()},'finding_rows_by_type':dict(types),'clear_finding_rows_by_type':dict(clear_types),'input_sha256_unchanged':unchanged,'self_checks_passed':len(checks),'wall_seconds':time.time()-started,'limitations':['No VLM review has been performed.','Anatomical identity, patient orientation and unresolved neighboring structures are not certified by these rules.','clear_conflict means evidence from explicit text and machine-readable references, not expert clinical review.','no_rule_issue means no issue found by these rules, not that the CoT is medically correct.']}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (out/'evidence_examples.json').write_text(json.dumps(dict(examples),ensure_ascii=False,indent=2))
    progress('complete',completed=len(ids),verdicts=dict(counts),summary=str(out/'summary.json'))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    main()
