#!/bin/bash
D=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/results/qwen3.5-vl-9b-bf16-nosft/corrected-remaining-681525-a100-8seq/ckpt3500_context8192_same200
echo "now: $(date)"
echo "=== status.json ==="
cat "$D/status.json" 2>&1
echo
echo "=== experiment.json ==="
cat "$D/experiment.json" 2>&1
echo
echo "=== pid files ==="
echo "server.pid: $(cat "$D/server.pid" 2>&1)"
echo "benchmark.pid: $(cat "$D/benchmark.pid" 2>&1)"
echo
echo "=== file mtimes ==="
ls -la --time-style=long-iso "$D"/server.log "$D"/benchmark.log "$D"/results.json "$D"/status.json 2>&1
echo
echo "=== benchmark.log tail ==="
tail -20 "$D/benchmark.log" 2>&1
echo
echo "=== server.log tail ==="
tail -20 "$D/server.log" 2>&1
echo
echo "=== process tree ==="
for p in $(cat "$D/server.pid" 2>/dev/null) $(cat "$D/benchmark.pid" 2>/dev/null) 126411 126599; do
  ps -o pid,ppid,user,etime,stat,pcpu,rss,args -p "$p" 2>/dev/null | tail -1
done
echo
echo "=== who else on gpu1 ==="
nvidia-smi -i 1 --query-compute-apps=pid,used_memory --format=csv,noheader
echo
echo "=== gpu util samples ==="
for i in 1 2 3; do nvidia-smi -i 1 --query-gpu=utilization.gpu,memory.used --format=csv,noheader; sleep 2; done
