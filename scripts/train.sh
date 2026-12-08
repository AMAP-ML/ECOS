#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

METHOD="ecos"
TASK="physics"
MODEL="Qwen/Qwen3-1.7B"
SEED=42
NUM_GPUS="${NUM_GPUS:-}"
OUTPUT_DIR=""
RUN_EVAL=1
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --method) METHOD="$2"; shift 2 ;;
    --task) TASK="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --num_gpus) NUM_GPUS="$2"; shift 2 ;;
    --output_dir) OUTPUT_DIR="$2"; shift 2 ;;
    --no_eval) RUN_EVAL=0; shift ;;
    --dry_run) RUN_EVAL=0; EXTRA+=("$1"); shift ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

if [[ -z "$NUM_GPUS" ]]; then
  NUM_GPUS="$(python -c 'import torch; print(max(torch.cuda.device_count(), 1))')"
fi
MODEL_KEY="$(basename "${MODEL%/}" | tr '[:upper:]' '[:lower:]')"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/${METHOD}/${MODEL_KEY}/${TASK}/seed${SEED}}"

torchrun --nproc_per_node "$NUM_GPUS" --master_port "${MASTER_PORT:-29500}" -m ecos.train \
  --method "$METHOD" --task "$TASK" --model "$MODEL" --seed "$SEED" --output_dir "$OUTPUT_DIR" \
  ${EXTRA[@]+"${EXTRA[@]}"}

if [[ "$RUN_EVAL" == "1" ]]; then
  CKPT="$(python -c 'from transformers.trainer_utils import get_last_checkpoint; import sys; print(get_last_checkpoint(sys.argv[1]) or "")' "$OUTPUT_DIR")"
  if [[ -z "$CKPT" ]]; then
    echo "No checkpoint found in $OUTPUT_DIR" >&2
    exit 1
  fi
  DATA_ROOT="$(python -c 'from pathlib import Path; import sys, yaml; print(yaml.safe_load(Path(sys.argv[1]).read_text())["data_root"])' "$OUTPUT_DIR/run_config.yaml")"
  bash "$ROOT/scripts/eval.sh" --model_path "$CKPT" --task "$TASK" --data_root "$DATA_ROOT" --output_dir "$OUTPUT_DIR/eval" --tp_size "$NUM_GPUS"
fi
