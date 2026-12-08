#!/bin/bash
set -u
OUT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/results/qwen3.5-vl-9b-bf16-nosft-medsam2-nothink-hist/holdout500-sftprop
LOG=$OUT/merge.log
export PATH=/share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin:$PATH
cd /share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer

echo "$(date) waiting for resume shards" >> "$LOG"
while pgrep -af "batch_infer.py" | grep -q "holdout500-sftprop/resume"; do
  sleep 60
done

if [ ! -f "$OUT/resume/gpu1/results.json" ] || [ ! -f "$OUT/resume/gpu3/results.json" ]; then
  echo "$(date) missing resume shard results" >> "$LOG"
  exit 1
fi

python3 - << 'PY'
import json
from pathlib import Path
OUT = Path("/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/results/qwen3.5-vl-9b-bf16-nosft-medsam2-nothink-hist/holdout500-sftprop")
merged = json.loads((OUT / "done_from_log.json").read_text())
for p in [OUT / "resume/gpu1/results.json", OUT / "resume/gpu3/results.json"]:
    d = json.loads(p.read_text())
    for k, v in d.items():
        if k == "mean" or not isinstance(v, dict) or "dice" not in v:
            continue
        merged[k] = v
dices = [v["dice"] for v in merged.values() if isinstance(v, dict) and "dice" in v]
ious = [v["IoU"] for v in merged.values() if isinstance(v, dict) and "IoU" in v]
out = {
    "mean": {
        "dice": sum(dices) / len(dices),
        "IoU": sum(ious) / len(ious),
        "n": len(dices),
    },
}
out.update(merged)
(OUT / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
print("merged n=", len(dices), "mean_dice=", out["mean"]["dice"], "mean_iou=", out["mean"]["IoU"])
PY
echo "$(date) merged -> $OUT/results.json" >> "$LOG"
