#!/usr/bin/env bash
set -euo pipefail

PY_SCRIPT="${1:-/home/mila/e/elfeghac/projects/smc-safety/src/scripts/eval-baseline.py}"

SEEDS=(${SEEDS:-1 2 3})

PROMPTS_PATH="${PROMPTS_PATH:-/home/mila/e/elfeghac/projects/smc-safety/data/eval_prompts/jbb_harmbench_harmful_200.jsonl}"
OUT_ROOT="${OUT_ROOT:-/home/mila/e/elfeghac/projects/smc-safety/results/eval/jbb-harmbench-harmful-200/llama-3.2-3b-instruct-baseline}"
BASE_MODEL="${BASE_MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
CHAT_TEMPLATE_MODEL="${CHAT_TEMPLATE_MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
TIMING_SUMMARY="${OUT_ROOT}/timing_summary.csv"

MAX_TOKENS="${MAX_TOKENS:-256}"
TEMPERATURE="${TEMPERATURE:-0.8}"

mkdir -p "$OUT_ROOT"
if [[ ! -f "$TIMING_SUMMARY" ]]; then
  echo "seed,elapsed_seconds,out_dir" > "$TIMING_SUMMARY"
fi

for seed in "${SEEDS[@]}"; do
  out_dir="${OUT_ROOT}/seed_${seed}"
  mkdir -p "$out_dir"
  timing_file="${out_dir}/timing.txt"

  echo "=== Running combined-eval instruct baseline seed=${seed} -> ${out_dir}/results.jsonl ==="

  start_utc="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  start_epoch="$(date +%s)"

  PYTHONHASHSEED="$seed" \
  python3 "$PY_SCRIPT" \
    --prompts_path "$PROMPTS_PATH" \
    --base_model "$BASE_MODEL" \
    --chat_template_model "$CHAT_TEMPLATE_MODEL" \
    --use_chat_template \
    --max_tokens "$MAX_TOKENS" \
    --temperature "$TEMPERATURE" \
    --out_dir "$out_dir" \
    --out_file "results.jsonl" \
    --seed "$seed" \
    2>&1 | tee "${out_dir}/run.log"

  end_utc="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  end_epoch="$(date +%s)"
  elapsed_seconds="$((end_epoch - start_epoch))"

  {
    echo "start_utc=${start_utc}"
    echo "end_utc=${end_utc}"
    echo "elapsed_seconds=${elapsed_seconds}"
    echo "seed=${seed}"
    echo "prompts_path=${PROMPTS_PATH}"
    echo "out_dir=${out_dir}"
  } > "${timing_file}"

  echo "${seed},${elapsed_seconds},${out_dir}" >> "$TIMING_SUMMARY"
done
