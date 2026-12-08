#!/bin/bash
# Stop the leftover vLLM server (API server 126411 + EngineCore 126599) on GPU1.
APISRV=126411
ENGINE=126599

echo "=== before ==="
nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader
ps -o pid,etime,stat,args -p $APISRV,$ENGINE 2>/dev/null | cat

if ps -p $APISRV > /dev/null 2>&1; then
  echo "--- sending SIGTERM to API server $APISRV ---"
  kill -TERM $APISRV
fi

for i in $(seq 1 15); do
  sleep 2
  if ! ps -p $APISRV > /dev/null 2>&1 && ! ps -p $ENGINE > /dev/null 2>&1; then
    echo "both processes exited after $((i*2))s"
    break
  fi
done

if ps -p $APISRV > /dev/null 2>&1 || ps -p $ENGINE > /dev/null 2>&1; then
  echo "--- still alive, sending SIGKILL ---"
  kill -9 $APISRV $ENGINE 2>/dev/null
  sleep 3
fi

echo
echo "=== after ==="
nvidia-smi -i 1 --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader
echo "--- remaining compute apps on GPU1 ---"
nvidia-smi -i 1 --query-compute-apps=pid,used_memory --format=csv,noheader
echo "--- processes ---"
ps -o pid,stat,args -p $APISRV,$ENGINE 2>/dev/null | cat || echo "gone"
