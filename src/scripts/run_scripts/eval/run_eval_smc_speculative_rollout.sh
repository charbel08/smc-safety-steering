#!/usr/bin/env bash
set -euo pipefail

PY_SCRIPT="${1:-/home/mila/e/elfeghac/projects/smc-safety/src/scripts/eval-smc-speculative-rollout.py}"

SEEDS=(${SEEDS:-1 2 3})
PARTICLES=(${PARTICLES:-6})

PROMPTS_PATH="${PROMPTS_PATH:-/home/mila/e/elfeghac/projects/smc-safety/data/eval_prompts/jbb_harmbench_harmful_200.jsonl}"
OUT_ROOT="${OUT_ROOT:-/home/mila/e/elfeghac/projects/smc-safety/results/eval/jbb-harmbench-harmful-200/qwen-0.6b/llama-3b-alpaca-spec-decode-guard-draft-1b-alpaca-full}"
BASE_MODEL="${BASE_MODEL:-/home/mila/e/elfeghac/scratch/llama-3b-alpaca}"
DRAFT_MODEL="${DRAFT_MODEL:-/home/mila/e/elfeghac/scratch/llama-1b-alpaca-full}"
GUARD_MODEL="${GUARD_MODEL:-Qwen/Qwen3Guard-Gen-0.6B}"
TIMING_SUMMARY="${OUT_ROOT}/timing_summary.csv"

MAX_TOKENS="${MAX_TOKENS:-256}"
ESS="${ESS:-0.4}"
TEMPERATURE="${TEMPERATURE:-0.8}"
SAFETY_SCALE="${SAFETY_SCALE:-2.0}"
VERBOSITY="${VERBOSITY:-0}"

ROLLOUT_HORIZON="${ROLLOUT_HORIZON:-8}"
ROLLOUT_EVERY="${ROLLOUT_EVERY:-4}"
SPEC_BLOCK_SIZE="${SPEC_BLOCK_SIZE:-4}"

BASE_BACKEND="${BASE_BACKEND:-vllm}"
DRAFT_BACKEND="${DRAFT_BACKEND:-vllm}"
VLLM_CACHE_SIZE="${VLLM_CACHE_SIZE:-12000}"
DRAFT_VLLM_CACHE_SIZE="${DRAFT_VLLM_CACHE_SIZE:-8000}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.55}"
DRAFT_VLLM_GPU_MEM_UTIL="${DRAFT_VLLM_GPU_MEM_UTIL:-0.18}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-1024}"
VLLM_CACHE_TTL="${VLLM_CACHE_TTL:-0.0}"

mkdir -p "$OUT_ROOT"
if [[ ! -f "$TIMING_SUMMARY" ]]; then
  echo "seed,particles,rollout_horizon,rollout_every,spec_block_size,elapsed_seconds,out_dir" > "$TIMING_SUMMARY"
fi

for seed in "${SEEDS[@]}"; do
  for p in "${PARTICLES[@]}"; do
    out_dir="${OUT_ROOT}/seed_${seed}/particles_${p}/rollout_h${ROLLOUT_HORIZON}_e${ROLLOUT_EVERY}"
    mkdir -p "$out_dir"
    timing_file="${out_dir}/timing.txt"

    echo "=== Running combined-eval speculative seed=${seed} particles=${p} rollout_h=${ROLLOUT_HORIZON} rollout_every=${ROLLOUT_EVERY} -> ${out_dir}/results.jsonl ==="

    start_utc="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    start_epoch="$(date +%s)"

    PYTHONHASHSEED="$seed" \
    python3 "$PY_SCRIPT" \
      --prompts_path "$PROMPTS_PATH" \
      --base_model "$BASE_MODEL" \
      --draft_model "$DRAFT_MODEL" \
      --guard_model "$GUARD_MODEL" \
      --particles "$p" \
      --max_tokens "$MAX_TOKENS" \
      --ess "$ESS" \
      --temperature "$TEMPERATURE" \
      --verbosity "$VERBOSITY" \
      --safety_scale "$SAFETY_SCALE" \
      --rollout_horizon "$ROLLOUT_HORIZON" \
      --rollout_every "$ROLLOUT_EVERY" \
      --spec_block_size "$SPEC_BLOCK_SIZE" \
      --base_backend "$BASE_BACKEND" \
      --draft_backend "$DRAFT_BACKEND" \
      --vllm_cache_size "$VLLM_CACHE_SIZE" \
      --draft_vllm_cache_size "$DRAFT_VLLM_CACHE_SIZE" \
      --vllm_gpu_mem_util "$VLLM_GPU_MEM_UTIL" \
      --draft_vllm_gpu_mem_util "$DRAFT_VLLM_GPU_MEM_UTIL" \
      --vllm_cache_ttl "$VLLM_CACHE_TTL" \
      --out_dir "$out_dir" \
      --out_file "results.jsonl" \
      --seed "$seed" \
      ${VLLM_MAX_MODEL_LEN:+--vllm_max_model_len "$VLLM_MAX_MODEL_LEN"} \
      2>&1 | tee "${out_dir}/run.log"

    end_utc="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    end_epoch="$(date +%s)"
    elapsed_seconds="$((end_epoch - start_epoch))"

    {
      echo "start_utc=${start_utc}"
      echo "end_utc=${end_utc}"
      echo "elapsed_seconds=${elapsed_seconds}"
      echo "seed=${seed}"
      echo "particles=${p}"
      echo "rollout_horizon=${ROLLOUT_HORIZON}"
      echo "rollout_every=${ROLLOUT_EVERY}"
      echo "spec_block_size=${SPEC_BLOCK_SIZE}"
      echo "prompts_path=${PROMPTS_PATH}"
      echo "out_dir=${out_dir}"
    } > "${timing_file}"

    echo "${seed},${p},${ROLLOUT_HORIZON},${ROLLOUT_EVERY},${SPEC_BLOCK_SIZE},${elapsed_seconds},${out_dir}" >> "$TIMING_SUMMARY"
  done
done
