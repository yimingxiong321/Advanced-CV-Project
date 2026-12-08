#!/bin/bash
# IBISAgent batch inference on UniBiomed-style datasets (same format as MedSAM-Agent)

MLLM_PATH="${PROJECT_ROOT}/models/mllm/qwen2_5vl-7b-RL"
SAM2_PATH="${PROJECT_ROOT}/models/sam2/sam2_hiera_large.pt"

# UniBiomed dataset root (same as MedSAM-Agent DATA_ROOT)
DATA_ROOT="/share/home/huafuchen01/huangwei/XiongYiming/data/UniBiomed"
# Small 2D datasets only (~5-15GB test split total). Avoid BTCV/KiTS/MSD/MedTrinity.
DATASETS=("NeoPolyp")
SPLIT="test"
MAX_SAMPLES=-1   # e.g. 50 for quick smoke test; -1 for full test split

MAX_TURNS=20
USE_HISTORY=0
SAVE_INTERMEDIATE="true"

N_GPUS=1
PROCESSES_PER_GPU=1

expand_datasets() {
    local input_datasets=("$@")
    local expanded=()
    local split_folders=("train" "test" "val" "train_mask" "test_mask" "val_mask")

    for dataset in "${input_datasets[@]}"; do
        if [[ "$dataset" == */* ]]; then
            expanded+=("$dataset")
            continue
        fi

        local dataset_path="${DATA_ROOT}/${dataset}"
        if [ ! -d "$dataset_path" ]; then
            echo "[WARN] Dataset directory not found, using as-is: ${dataset}" >&2
            expanded+=("$dataset")
            continue
        fi

        local discovered=()
        while IFS= read -r -d '' sub_dir; do
            local sub_name=$(basename "$sub_dir")
            if [[ "$sub_name" == "__pycache__" || "$sub_name" == .* ]]; then
                continue
            fi

            local is_split=false
            for split in "${split_folders[@]}"; do
                if [[ "$sub_name" == "$split" ]]; then
                    is_split=true
                    break
                fi
            done
            if [ "$is_split" = true ]; then
                continue
            fi

            local has_splits=false
            for split in "train" "test" "val"; do
                if [ -d "${sub_dir}/${split}" ]; then
                    has_splits=true
                    break
                fi
            done
            if [ "$has_splits" = true ]; then
                discovered+=("$sub_name")
            fi
        done < <(find "$dataset_path" -mindepth 1 -maxdepth 1 -type d -print0 2>/dev/null | sort -z)

        if [ ${#discovered[@]} -gt 0 ]; then
            for sub_name in "${discovered[@]}"; do
                expanded+=("${dataset}/${sub_name}")
            done
        else
            expanded+=("$dataset")
        fi
    done

    printf '%s\n' "${expanded[@]}"
}

usage() {
    echo "Usage: $0 [OPTIONS]"
    echo "  -d, --datasets   Comma-separated dataset list (default: ${DATASETS[*]})"
    echo "  -s, --split      Dataset split (default: $SPLIT)"
    echo "  -r, --data-root  Dataset root directory"
    echo "  -n, --max-samples  Only run first N samples per dataset (-1 for all)"
    echo "  --init-point-offset  Offset ratio for initial point (default: 0.0, e.g. 0.2 for 20%%)"
    echo "  --init-bbox-offset   Offset ratio for initial bbox (default: 0.0, e.g. 0.2 for 20%%)"
    echo "  --seed           Random seed for perturbation reproducibility"
    echo "  --n-gpus         Number of GPUs (default: $N_GPUS)"
    echo "  --processes-per-gpu  Processes per GPU (default: $PROCESSES_PER_GPU)"
    echo "  -h, --help       Show help"
}

INIT_POINT_OFFSET=0.0
INIT_BBOX_OFFSET=0.0
SEED=

while [[ $# -gt 0 ]]; do
    case $1 in
        -d|--datasets)
            IFS=',' read -r -a DATASETS <<< "$2"
            shift 2
            ;;
        -s|--split)
            SPLIT="$2"
            shift 2
            ;;
        -r|--data-root)
            DATA_ROOT="$2"
            shift 2
            ;;
        -n|--max-samples)
            MAX_SAMPLES="$2"
            shift 2
            ;;
        --init-point-offset)
            INIT_POINT_OFFSET="$2"
            shift 2
            ;;
        --init-bbox-offset)
            INIT_BBOX_OFFSET="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --n-gpus)
            N_GPUS="$2"
            shift 2
            ;;
        --processes-per-gpu)
            PROCESSES_PER_GPU="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${SCRIPT_DIR}"

mapfile -t DATASETS < <(expand_datasets "${DATASETS[@]}")
MODEL_NAME=$(basename "$MLLM_PATH")

echo "=========================================="
echo "IBISAgent Batch Inference"
echo "=========================================="
echo "MLLM: $MLLM_PATH"
echo "SAM2: $SAM2_PATH"
echo "Data root: $DATA_ROOT"
echo "Datasets: ${DATASETS[*]}"
echo "Split: $SPLIT"
echo "=========================================="

TOTAL_START_TIME=$(date +%s)

for DATASET_NAME in "${DATASETS[@]}"; do
    PERTURB_SUFFIX=""
    if [[ "$INIT_POINT_OFFSET" != "0.0" || "$INIT_BBOX_OFFSET" != "0.0" ]]; then
        PERTURB_SUFFIX="_pt${INIT_POINT_OFFSET}_bx${INIT_BBOX_OFFSET}"
        [ -n "$SEED" ] && PERTURB_SUFFIX="${PERTURB_SUFFIX}_s${SEED}"
    fi
    OUTPUT_DIR="./intermediate_result/${MODEL_NAME}/${DATASET_NAME}${PERTURB_SUFFIX}"
    RESULTS_DIR="./results/${MODEL_NAME}/${DATASET_NAME}${PERTURB_SUFFIX}"
    RESULTS_FILE="${RESULTS_DIR}/results.json"

    mkdir -p "$OUTPUT_DIR" "$RESULTS_DIR"

    if [ -f "$RESULTS_FILE" ]; then
        echo "Results already exist, skipping: $RESULTS_FILE"
        continue
    fi

    LOG_FILE="${RESULTS_DIR}/inference.log"
    echo "Running $DATASET_NAME, log: $LOG_FILE"

    /share/home/huafuchen01/anaconda3/envs/ibisagent/bin/python3 batch_infer.py \
        --dataset_name "$DATASET_NAME" \
        --split "$SPLIT" \
        --data_root "$DATA_ROOT" \
        --mllm_path "$MLLM_PATH" \
        --sam2_path "$SAM2_PATH" \
        --output_dir "$OUTPUT_DIR" \
        --results_dir "$RESULTS_DIR" \
        --max_turns "$MAX_TURNS" \
        --use_history "$USE_HISTORY" \
        --save_intermediate "$SAVE_INTERMEDIATE" \
        --n_gpus "$N_GPUS" \
        --processes_per_gpu "$PROCESSES_PER_GPU" \
        --max_samples "$MAX_SAMPLES" \
        --init_point_offset_ratio "$INIT_POINT_OFFSET" \
        --init_bbox_offset_ratio "$INIT_BBOX_OFFSET" \
        $([ -n "$SEED" ] && echo "--seed $SEED") \
        2>&1 | tee "$LOG_FILE"
done

TOTAL_END_TIME=$(date +%s)
echo "All done. Total time: $((TOTAL_END_TIME - TOTAL_START_TIME))s"
