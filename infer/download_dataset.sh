#!/bin/bash
# Download a SMALL subset of UniBiomed for IBISAgent evaluation.
# Full repo is ~246GB. This script only downloads test split of small 2D datasets.
#
# Recommended (~5-15 GB total for 3 datasets test split):
#   LiverUS, BreastUS, NeoPolyp
#
# Avoid (very large): MedTrinity, MSD, BTCV, KiTS2023, Flare22, RadGenome

set -euo pipefail

LOCAL_DIR="${1:-/share/home/huafuchen01/huangwei/XiongYiming/data/UniBiomed}"
SPLIT="${2:-test}"
DATASETS="${3:-LiverUS,BreastUS,NeoPolyp}"

echo "=========================================="
echo "UniBiomed Partial Download"
echo "=========================================="
echo "Local dir:  $LOCAL_DIR"
echo "Split:      $SPLIT"
echo "Datasets:   $DATASETS"
echo "=========================================="

mkdir -p "$LOCAL_DIR"

IFS=',' read -r -a DATASET_ARR <<< "$DATASETS"

PATTERNS=""
for ds in "${DATASET_ARR[@]}"; do
    ds="$(echo "$ds" | xargs)"
    PATTERNS="${PATTERNS} ${ds}/${SPLIT}.json ${ds}/${SPLIT}/* ${ds}/${SPLIT}_mask/*"
done

if command -v hf >/dev/null 2>&1; then
    CMD=(hf download Luffy503/UniBiomed --repo-type dataset --local-dir "$LOCAL_DIR")
    for p in $PATTERNS; do
        CMD+=(--include "$p")
    done
    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
else
    python3 - "$LOCAL_DIR" $PATTERNS <<'PY'
import sys
from huggingface_hub import snapshot_download

local_dir = sys.argv[1]
patterns = sys.argv[2:]
print("Downloading patterns:", patterns)
snapshot_download(
    repo_id="Luffy503/UniBiomed",
    repo_type="dataset",
    local_dir=local_dir,
    allow_patterns=patterns,
)
print("Done:", local_dir)
PY
fi

echo ""
echo "Verify downloaded datasets:"
for ds in "${DATASET_ARR[@]}"; do
    ds="$(echo "$ds" | xargs)"
    json_file="${LOCAL_DIR}/${ds}/${SPLIT}.json"
    if [ -f "$json_file" ]; then
        n=$(python3 -c "import json; print(len(json.load(open('${json_file}'))['annotations']))")
        echo "  OK  ${ds}: ${n} samples"
    else
        echo "  MISSING  ${json_file}"
    fi
done

echo ""
echo "Next step:"
echo "  bash infer/run_batch_inference.sh -r ${LOCAL_DIR} -d \"${DATASETS}\" -s ${SPLIT}"
