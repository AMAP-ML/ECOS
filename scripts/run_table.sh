#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

METHOD="${1:-ecos}"
MODEL="${2:-Qwen/Qwen3-1.7B}"
TASKS=(chemistry tooluse biology material physics)
SEEDS=(42 43 44)

for task in "${TASKS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    bash "$ROOT/scripts/train.sh" --method "$METHOD" --model "$MODEL" --task "$task" --seed "$seed"
  done
done

python - "$ROOT/outputs/$METHOD/$(basename "${MODEL%/}" | tr '[:upper:]' '[:lower:]')" <<'PY'
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
for task_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    scores = [
        json.loads(f.read_text())["accuracy"] * 100
        for f in sorted(task_dir.glob("seed*/eval/eval_results.json"))
    ]
    if scores:
        sd = statistics.stdev(scores) if len(scores) > 1 else 0.0
        print(f"{task_dir.name:10s} mean={statistics.mean(scores):.1f} std={sd:.1f} n={len(scores)}")
PY
