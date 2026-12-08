import argparse,json,os,re,sys
from dataclasses import asdict,dataclass
import cv2,numpy as np,torch
from PIL import Image,ImageDraw
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from inference_core import mask_to_binary,overlay_mask
from metrics import get_metrics
from sam2_engine import SAM2Engine

@dataclass
class Cand:
    prompt:str; score:float; area:int; area_ratio:float; mean_prob:float; max_prob:float; bbox:list; center:list; edge:float

RULES=[
(r"\bleft\s+kidney\b",["left kidney"]),(r"\bright\s+kidney\b",["right kidney"]),(r"\bkidneys?\b",["left kidney","right kidney","kidney"]),
(r"\burinary\s+bladder\b|\bbladder\b",["urinary bladder","bladder"]),(r"\bliver\b",["liver"]),(r"\bspleen\b",["spleen"]),
(r"\bstomach\b",["stomach"]),(r"\bpancreas\b|\bpancreatic\b",["pancreas"]),(r"\bleft\s+lung\b",["left lung"]),
(r"\bright\s+lung\b",["right lung"]),(r"\blungs?\b",["lung","left lung","right lung"]),(r"\bpulmonary\b",["lung","left lung","right lung"]),
(r"\bheart\b|\bcardiac\b",["heart"]),(r"\baorta\b",["aorta"]),(r"\bcolon\b",["colon"]),
(r"\bsmall\s+bowel\b|\bsmall\s+intestine\b",["small bowel","intestine","bowel"]),
(r"\blarge\s+bowel\b|\blarge\s+intestine\b",["large bowel","colon","bowel"]),
(r"\bbowel\b|\bintestine\b|\bintestinal\b",["bowel","intestine","small bowel","colon"]),
(r"\bspinal\s+cord\b",["spinal cord"]),(r"\bvertebra\b|\bvertebrae\b|\bspine\b",["vertebra","spine"])]
LES=["lesion","tumor","tumour","mass","abnormality","nodule"]
COMPATIBLE_PROMPTS={"left kidney","right kidney","kidney","urinary bladder","bladder","liver","spleen","stomach","pancreas","left lung","right lung","lung","aorta"}
INCOMPATIBLE_TEXT_PATTERNS=[
    r"\bvertebra\b|\bvertebrae\b|\bspine\b|\bspinal\s+cord\b",
    r"\bheart\b|\bcardiac\b|\bmyocardium\b|\batrium\b|\bventricle\b",
    r"\bpulmonary\s+artery\b|\bairway\b|\btrachea\b",
    r"\blower\s+lobe\b|\bupper\s+lobe\b|\bmiddle\s+lobe\b|\blobe\b",
    r"\bsmall\s+bowel\b|\blarge\s+bowel\b|\bbowel\b|\bintestine\b|\bcolon\b",
    r"\blesion\b|\btumou?r\b|\bmass\b|\bnodule\b|\babnormal",
]

def norm_prompt(p,inc_les=False):
    t=p.lower().replace("_"," ").replace("-"," "); out=[]
    for pat,ps in RULES:
        if re.search(pat,t): out+=ps
    if inc_les and re.search(r"\blesion\b|\btumou?r\b|\bmass\b|\bnodule\b|\babnormal",t): out+=LES
    seen=set(); ret=[]
    for x in out:
        if x not in seen: seen.add(x); ret.append(x)
    return ret

def is_compatible_sample(prompt,biomed_prompts):
    t=prompt.lower().replace("_"," ").replace("-"," ")
    if any(re.search(pat,t) for pat in INCOMPATIBLE_TEXT_PATTERNS): return False
    return bool(biomed_prompts) and all(p in COMPATIBLE_PROMPTS for p in biomed_prompts)

def load_samples(res_p,test_p,root,max_n,inc_les,all_targets,compatible_only):
    res=json.load(open(res_p)); td=json.load(open(test_p)); anns=td.get("annotations",td)
    m2a={os.path.basename(a.get("mask_file") or a.get("mask_path","")):a for a in anns}
    out=[]; rejected=0
    for k,v in res.items():
        if k in ("mean","click_statistics","per_round_statistics","__summary__") or v.get("IoU",1.0)!=0.0: continue
        a=m2a.get(os.path.basename(k))
        if not a: continue
        p=v.get("exp","") or (a.get("sentences",[{}])[0].get("sent","") if a.get("sentences") else "")
        bps=norm_prompt(p,inc_les)
        if compatible_only and not is_compatible_sample(p,bps):
            rejected+=1; continue
        if not bps:
            if not all_targets: continue
            bps=[p]
        img=a.get("file_name") or a.get("image_path",""); msk=a.get("mask_file") or a.get("mask_path","")
        img=img if os.path.isabs(img) else os.path.join(root,"images",img)
        msk=msk if os.path.isabs(msk) else os.path.join(root,"masks",msk)
        if os.path.exists(img) and os.path.exists(msk): out.append({"mask_key":k,"image_path":img,"mask_path":msk,"prompt":p,"biomed_prompts":bps})
        if max_n>0 and len(out)>=max_n: break
    print(f"[load_samples] {len(out)} selected, {rejected} rejected_by_compatible_filter"); return out

def largest(prob,thr):
    bw=(prob>=thr).astype(np.uint8)
    if bw.sum()==0: return None,None
    n,lab,st,_=cv2.connectedComponentsWithStats(bw,8)
    if n<=1: return None,None
    best=int(np.argmax(st[1:,cv2.CC_STAT_AREA])+1); x,y,w,h,a=[int(st[best,i]) for i in range(5)]
    return (lab==best).astype(np.uint8),(x,y,w,h,a)

def score(p,prob,thr,min_ar,max_ar):
    comp,st=largest(prob,thr)
    if comp is None: return None
    H,W=prob.shape[:2]; x,y,w,h,a=st; ar=a/float(W*H); upper=min(max_ar,0.08) if p in LES else max_ar
    if ar<min_ar or ar>upper: return None
    vals=prob[comp>0]; mp=float(vals.mean()) if vals.size else 0.0; xp=float(vals.max()) if vals.size else 0.0
    touches=int(x<=1)+int(y<=1)+int(x+w>=W-2)+int(y+h>=H-2); edge=touches/4.0
    sc=float(mp*np.sqrt(ar)*(1-0.35*edge))
    return Cand(p,sc,a,float(ar),mp,xp,[x/W,y/H,(x+w)/W,(y+h)/H],[(x+w/2)/W,(y+h/2)/H],float(edge))

def expand(b,r):
    x1,y1,x2,y2=b; dx=(x2-x1)*r; dy=(y2-y1)*r
    return [float(max(0,x1-dx)),float(max(0,y1-dy)),float(min(1,x2+dx)),float(min(1,y2+dy))]

def draw(image,b,c,out):
    W,H=image.size; im=image.copy(); d=ImageDraw.Draw(im)
    d.rectangle([int(b[0]*W),int(b[1]*H),int(b[2]*W),int(b[3]*H)],outline="red",width=3)
    x,y=int(c[0]*W),int(c[1]*H); d.ellipse([x-5,y-5,x+5,y+5],fill="red"); im.save(out)

def build_seg(root,dev):
    root=os.path.abspath(root)
    for p in [root,os.path.join(root,"detectron2-xyz-main")]:
        if p not in sys.path: sys.path.insert(0,p)
    from tta_pipeline.biomedparse_inference import BiomedParseSegmenter
    from tta_pipeline.config import BiomedParseConfig
    cfg=BiomedParseConfig(config_files=[os.path.join(root,"configs/biomedparse_inference.yaml")],weights_path=os.path.join(root,"pretrained/biomedparse_v1.pt"),device=dev,tta_aggregation="max")
    return BiomedParseSegmenter(cfg)

def summarize(ious,dices,skipped):
    return {"n_samples":len(ious),"skipped":skipped,"mean_iou":float(np.mean(ious)),"mean_dice":float(np.mean(dices)),"iou_gt_0":int(sum(x>0 for x in ious)),"iou_gt_0_1":int(sum(x>0.1 for x in ious)),"iou_gt_0_5":int(sum(x>0.5 for x in ious))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--results_json",required=True); ap.add_argument("--test_json",required=True); ap.add_argument("--data_root",required=True); ap.add_argument("--sam2_path",default="")
    ap.add_argument("--r2seg_root",default="/share/home/huafuchen01/zl/R2Seg-main"); ap.add_argument("--output_dir",default="./results_biomedparse_init"); ap.add_argument("--device",default="cuda:2")
    ap.add_argument("--max_samples",type=int,default=50); ap.add_argument("--threshold",type=float,default=0.5); ap.add_argument("--min_area_ratio",type=float,default=0.00005); ap.add_argument("--max_area_ratio",type=float,default=0.45); ap.add_argument("--bbox_expand",type=float,default=0.08)
    ap.add_argument("--init_mode",choices=["biomed_mask","sam_box","sam_point"],default="biomed_mask"); ap.add_argument("--compatible_only",action="store_true")
    ap.add_argument("--include_lesions",action="store_true"); ap.add_argument("--all_targets",action="store_true"); ap.add_argument("--no_save_intermediate",action="store_true"); args=ap.parse_args()
    if args.device.startswith("cuda"): torch.cuda.set_device(torch.device(args.device))
    if args.init_mode in ("sam_box","sam_point") and not args.sam2_path: raise ValueError("--sam2_path is required for sam_box or sam_point")
    os.makedirs(args.output_dir,exist_ok=True); samples=load_samples(args.results_json,args.test_json,args.data_root,args.max_samples,args.include_lesions,args.all_targets,args.compatible_only)
    seg=build_seg(args.r2seg_root,args.device); sam=SAM2Engine(args.sam2_path,args.device) if args.init_mode in ("sam_box","sam_point") else None
    results={}; logs=[]; ious=[]; dices=[]; skipped=0; save=not args.no_save_intermediate
    for i,s in enumerate(samples):
        print(f"\n[{i+1}/{len(samples)}] {os.path.basename(s['mask_key'])}\n  prompt: {s['prompt']}\n  biomed prompts: {s['biomed_prompts']}")
        img=Image.open(s["image_path"]).convert("RGB"); gt=mask_to_binary(Image.open(s["mask_path"]).convert("L"))
        try: probs=seg.segment(img,prompts=s["biomed_prompts"],rois=None,enable_tta=False)
        except Exception as e: print(f"  BiomedParse ERROR: {e}"); skipped+=1; continue
        cs=[score(p,m,args.threshold,args.min_area_ratio,args.max_area_ratio) for p,m in probs.items()]; cs=[c for c in cs if c]
        if not cs: print("  No valid component"); skipped+=1; continue
        cs.sort(key=lambda x:x.score,reverse=True); best=cs[0]; bbox=expand(best.bbox,args.bbox_expand)
        comp,_=largest(probs[best.prompt],args.threshold)
        if comp is None: print("  No selected component"); skipped+=1; continue
        print(f"  best={best.prompt} score={best.score:.5f} area={best.area_ratio:.4f} bbox={[round(v,3) for v in bbox]}")
        od=None
        if save:
            od=os.path.join(args.output_dir,"samples",os.path.splitext(os.path.basename(s["mask_key"]))[0]); os.makedirs(od,exist_ok=True); draw(img,bbox,best.center,os.path.join(od,"biomedparse_init_bbox.png"))
            Image.fromarray((np.clip(probs[best.prompt],0,1)*255).astype(np.uint8)).save(os.path.join(od,"biomedparse_init_prob.png")); Image.fromarray(((probs[best.prompt]>=args.threshold).astype(np.uint8)*255)).save(os.path.join(od,"biomedparse_threshold_mask.png")); Image.fromarray((comp*255).astype(np.uint8)).save(os.path.join(od,"biomedparse_selected_mask.png"))
        try:
            if args.init_mode=="biomed_mask": pred=comp>0
            elif args.init_mode=="sam_point": sam.set_image(img); pred=sam.predict(best.center,1)>0
            else: sam.set_image(img); pred=sam.predict_box(bbox)>0
        except Exception as e: print(f"  Inference ERROR: {e}"); skipped+=1; continue
        dice,iou=get_metrics(pred.astype(np.uint8),gt); print(f"  Turn-1({args.init_mode}) → IoU={iou:.4f}, Dice={dice:.4f}")
        if save and od: Image.fromarray((pred.astype(np.uint8)*255)).save(os.path.join(od,"turn_1_pred_mask.png")); overlay_mask(img,pred).save(os.path.join(od,"turn_1_state.png")); Image.fromarray(gt*255).save(os.path.join(od,"gt_mask.png"))
        item={"exp":s["prompt"],"turn1_IoU":iou,"turn1_dice":dice,"init_mode":args.init_mode,"biomed_prompts":s["biomed_prompts"],"best":asdict(best),"init_bbox":bbox,"init_center":best.center}; results[s["mask_key"]]=item; logs.append(item); ious.append(iou); dices.append(dice)
    if ious:
        summ=summarize(ious,dices,skipped); summ["init_mode"]=args.init_mode; summ["compatible_only"]=args.compatible_only; results["__summary__"]=summ
        print("\n"+"="*60); print(summ); print("="*60)
    json.dump(results,open(os.path.join(args.output_dir,"results_biomedparse_init.json"),"w"),indent=2,ensure_ascii=False); json.dump(logs,open(os.path.join(args.output_dir,"biomedparse_init_log.json"),"w"),indent=2,ensure_ascii=False)
if __name__=="__main__": main()
