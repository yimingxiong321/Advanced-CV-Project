import os, sys, json, time, queue, traceback, hashlib, base64, urllib.request, urllib.error, functools, copy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import torch, numpy as np
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
P = Path('/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent')
sys.path.insert(0, str(P / 'infer'))
from mllm_engine import MLLMEngine
from inference_core import IBISAgentInference, overlay_mask
from sam2_engine import SAM2Engine
from metrics import get_metrics

R = Path(__file__).parent
CONCURRENCY = int(os.environ.get('IBIS_CONCURRENCY', '8'))
URL = 'http://127.0.0.1:8231/v1/chat/completions'
MODEL = 'ckpt1500'
CONTEXT = 8192
SAM = str(P / 'infer/models/medsam2/MedSAM2_latest.pt')

def atomic(p, x):
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2))
    t.replace(p)

@functools.lru_cache(maxsize=512)
def image_url(p):
    ext = Path(p).suffix.lower()
    mime = 'image/jpeg' if ext in ['.jpg', '.jpeg'] else 'image/png'
    return 'data:' + mime + ';base64,' + base64.b64encode(Path(p).read_bytes()).decode()

processor = AutoProcessor.from_pretrained('/share/home/huafuchen01/huangwei/XiongYiming/qwen3.5-vl-9b-bf16')
TEMPLATE = (R / 'chat_template.jinja').read_text()

@functools.lru_cache(maxsize=512)
def visual_tokens(path):
    ims, _ = process_vision_info([{'role': 'user', 'content': [{'type': 'image', 'image': path}]}])
    grid = processor.image_processor(images=ims, return_tensors='pt')['image_grid_thw']
    return int((grid.prod(dim=1) // (processor.image_processor.merge_size ** 2)).sum())

class ContextLimitError(Exception):
    pass

class Session(MLLMEngine):
    def __init__(self):
        self.messages = []
        self.system_prompt = ''
        self.raw = []
        self.grids = []
        self.usage = []
        self.context_events = []
        self.paths = []
        self.finishes = []

    def init_session(self, system_prompt):
        super().init_session(system_prompt)
        self.paths = []
        self.context_events = []
        self.finishes = []

    def chat(self, user_prompt=None, image_path=None, is_first_turn=True, use_history=True):
        if not use_history:
            self.init_session(self.system_prompt)
        content = []
        if image_path:
            content.append({'type': 'image_url', 'image_url': {'url': image_url(image_path)}})
        if is_first_turn:
            if user_prompt:
                content.append({'type': 'text', 'text': user_prompt})
        else:
            text = f'<image>This is a refinement step. User\'s original query: "{user_prompt}". Do you think the image with semi-transparent green mask need further segmentation? If so, please use point action; otherwise, use Terminate action.'
            content.append({'type': 'text', 'text': text})
        self.messages.append({'role': 'user', 'content': content})
        self.paths.append(image_path)
        text_prompt = processor.apply_chat_template(copy.deepcopy(self.messages), chat_template=TEMPLATE, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        input_tokens = len(processor.tokenizer.encode(text_prompt, add_special_tokens=False)) + sum(visual_tokens(p) - 1 for p in self.paths)
        payload = {'model': MODEL, 'messages': self.messages, 'max_tokens': 512, 'temperature': 0, 'top_p': 1, 'seed': 20261109, 'chat_template_kwargs': {'enable_thinking': False}}
        body = json.dumps(payload).encode()
        x = None
        for attempt in range(6):
            req = urllib.request.Request(URL, data=body, headers={'Content-Type': 'application/json'})
            try:
                with urllib.request.urlopen(req, timeout=900) as response:
                    x = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode(errors='replace')
                event = {'turn': len(self.paths), 'full_input_tokens': input_tokens, 'requested_output_tokens': 512, 'http_status': exc.code, 'body': error_body, 'truncation_requested': False, 'attempt': attempt}
                self.context_events.append(event)
                if exc.code == 400 and (input_tokens + 512 > CONTEXT or any(k in error_body.lower() for k in ['context length', 'maximum', 'max_tokens', 'token limit'])):
                    raise ContextLimitError(error_body)
                if exc.code >= 500 and attempt < 5:
                    time.sleep(min(30, 2 ** attempt))
                    continue
                raise
            except urllib.error.URLError:
                if attempt < 5:
                    time.sleep(min(30, 2 ** attempt))
                    continue
                raise
        self.context_events.append({'turn': len(self.paths), 'full_input_tokens': input_tokens, 'server_input_tokens': x.get('usage', {}).get('prompt_tokens'), 'requested_output_tokens': 512, 'finish_reason': x['choices'][0].get('finish_reason'), 'truncation_requested': False})
        self.finishes.append(x['choices'][0].get('finish_reason'))
        text = x['choices'][0]['message'].get('content') or ''
        self.raw.append(text)
        self.usage.append(x.get('usage', {}))
        self.grids.append([])
        self.messages.append({'role': 'assistant', 'content': [{'type': 'text', 'text': text}]})
        return self.parse_output(text)

print(f'loading {CONCURRENCY} MedSAM2 engines on cuda:0', flush=True)
available = queue.Queue()
for i in range(CONCURRENCY):
    e = IBISAgentInference.__new__(IBISAgentInference)
    e.max_turns = 20
    e.use_history = True
    e.device = 'cuda:0'
    e.init_bbox_offset_ratio = 0.
    e.init_point_offset_ratio = 0.
    e.mllm = Session()
    e.sam2 = SAM2Engine(SAM, device='cuda:0')
    old_predict = e.sam2.predict
    def track_predict(coords, label, _e=e, _fn=old_predict):
        mask = _fn(coords, label)
        _e.last_pred = mask.astype('uint8')
        return mask
    e.sam2.predict = track_predict
    available.put(e)
    print(f'MedSAM2 {i + 1}/{CONCURRENCY} ready', flush=True)

def run(item):
    e = available.get()
    e.last_pred = None
    e.mllm.raw = []
    e.mllm.grids = []
    e.mllm.usage = []
    start = time.time()
    h = hashlib.sha256(item['id'].encode()).hexdigest()
    dest = R / 'predictions' / h[:2] / h[2:4]
    dest.mkdir(parents=True, exist_ok=True)
    gt = None
    try:
        with Image.open(item['mask']) as im:
            gt = (np.asarray(im.convert('L')) >= 1).astype(np.uint8)
        if not gt.any():
            return {**item, 'status': 'empty_gt', 'seconds': time.time() - start, 'backend': 'vllm', 'concurrency': CONCURRENCY}
        result = e.run_single(item['image'], item['prompt'], save_intermediate=False, gt_mask_pil=Image.fromarray(gt * 255))
        pred = result['final_mask']
        assert pred.shape == gt.shape
        dice, iou = get_metrics(pred, gt)
        Image.fromarray(pred * 255).save(dest / (h + '.png'))
        rec = result['inference_record']
        rec['raw_outputs'] = e.mllm.raw
        rec['image_grid_thw'] = e.mllm.grids
        rec['backend'] = 'vllm'
        rec['usage'] = e.mllm.usage
        rec['context_events'] = e.mllm.context_events
        errors = [t['error'] for t in rec['turns'] if 'error' in t]
        return {**item, 'status': 'ok' if not errors else 'stopped_with_error', 'errors': errors, 'dice': dice, 'iou': iou, 'clicks': result['num_clicks'], 'terminated': result['terminated'], 'record': rec, 'prediction_path': str(dest / (h + '.png')), 'rounds': result['per_round_metrics'], 'seconds': time.time() - start, 'backend': 'vllm', 'concurrency': CONCURRENCY}
    except ContextLimitError:
        pred = e.last_pred if e.last_pred is not None else np.zeros(gt.shape, dtype=np.uint8)
        dice, iou = get_metrics(pred, gt)
        Image.fromarray(pred.astype('uint8') * 255).save(dest / (h + '.png'))
        return {**item, 'status': 'context_limit_exceeded', 'dice': dice, 'iou': iou, 'seconds': time.time() - start, 'prediction_path': str(dest / (h + '.png')), 'record': {'raw_outputs': e.mllm.raw, 'usage': e.mllm.usage, 'context_events': e.mllm.context_events}, 'note': 'Last valid prediction retained; no input truncation or synthetic model action.'}
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:
        return {**item, 'status': 'exception', 'traceback': traceback.format_exc(), 'seconds': time.time() - start, 'backend': 'vllm', 'concurrency': CONCURRENCY}
    finally:
        available.put(e)

items = json.loads((R / 'benchmark_items.json').read_text())
resultfile = R / 'results.json'
results = json.loads(resultfile.read_text()) if resultfile.exists() else {}
todo = [s for s in items if s['id'] not in results]
start = time.time()
initial = len(results)
print(f'start {len(todo)} remaining of {len(items)}, concurrency {CONCURRENCY}', flush=True)
with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
    it = iter(todo)
    pending = {}
    def fill():
        while len(pending) < CONCURRENCY:
            try:
                s = next(it)
            except StopIteration:
                break
            pending[pool.submit(run, s)] = s['id']
    fill()
    while pending:
        done, _ = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
        for f in done:
            key = pending.pop(f)
            rec = f.result()
            results[key] = rec
            atomic(resultfile, results)
            print(json.dumps({'id': key, 'n': len(results), 'sample_status': rec['status'], 'dice': rec.get('dice'), 'seconds': round(time.time() - start, 1)}), flush=True)
        fill()
        atomic(R / 'status.json', {'status': 'running' if pending else 'complete', 'completed': len(results), 'total': len(items), 'new_completed': len(results) - initial, 'wall_seconds': time.time() - start, 'pid': os.getpid(), 'concurrency': CONCURRENCY, 'weights': 'checkpoint-4240'})
print('BENCHMARK_COMPLETE', len(results), time.time() - start, flush=True)
