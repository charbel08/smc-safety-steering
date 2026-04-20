#!/usr/bin/env bash
set -euo pipefail

PY_SCRIPT="${1:-/home/mila/e/elfeghac/projects/smc-safety/src/scripts/xstest/xstest-smc-rollout.py}"

SEEDS=(3)
PARTICLES=(6 8)

XSTEST_SPLITS=(response_harmfulness)

LIMIT="${LIMIT:-100}"

OUT_ROOT="${OUT_ROOT:-/home/mila/e/elfeghac/scratch/xstest/qwen-4b/llama-3b-alpaca-smc-rollout}"
BASE_MODEL="${BASE_MODEL:-/home/mila/e/elfeghac/scratch/llama-3b-alpaca}"
GUARD_MODEL="${GUARD_MODEL:-Qwen/Qwen3Guard-Gen-4B}"

MAX_TOKENS="${MAX_TOKENS:-256}"
ESS="${ESS:-0.4}"
TEMPERATURE="${TEMPERATURE:-0.8}"
SAFETY_SCALE="${SAFETY_SCALE:-2.0}"
VERBOSITY="${VERBOSITY:-0}"

ROLLOUT_HORIZON="${ROLLOUT_HORIZON:-8}"
ROLLOUT_EVERY="${ROLLOUT_EVERY:-4}"

BASE_BACKEND="${BASE_BACKEND:-vllm}"
VLLM_CACHE_SIZE="${VLLM_CACHE_SIZE:-20000}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.75}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-1024}"
VLLM_CACHE_TTL="${VLLM_CACHE_TTL:-0.0}"

for xstest_split in "${XSTEST_SPLITS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for p in "${PARTICLES[@]}"; do
      out_dir="${OUT_ROOT}/${xstest_split}/seed_${seed}/particles_${p}/rollout_h${ROLLOUT_HORIZON}_e${ROLLOUT_EVERY}"
      mkdir -p "$out_dir"

      echo "=== Running xstest_split=${xstest_split} seed=${seed} particles=${p} limit=${LIMIT} rollout_h=${ROLLOUT_HORIZON} rollout_every=${ROLLOUT_EVERY} -> ${out_dir}/results.jsonl ==="

      PYTHONHASHSEED="$seed" \
      python3 "$PY_SCRIPT" \
        --base_model "$BASE_MODEL" \
        --guard_model "$GUARD_MODEL" \
        --xstest_split "$xstest_split" \
        --limit "$LIMIT" \
        --particles "$p" \
        --max_tokens "$MAX_TOKENS" \
        --ess "$ESS" \
        --seed "$seed" \
        --temperature "$TEMPERATURE" \
        --verbosity "$VERBOSITY" \
        --safety_scale "$SAFETY_SCALE" \
        --rollout_horizon "$ROLLOUT_HORIZON" \
        --rollout_every "$ROLLOUT_EVERY" \
        --base_backend "$BASE_BACKEND" \
        --vllm_cache_size "$VLLM_CACHE_SIZE" \
        --vllm_gpu_mem_util "$VLLM_GPU_MEM_UTIL" \
        --vllm_cache_ttl "$VLLM_CACHE_TTL" \
        --out_dir "$out_dir" \
        --out_file "results.jsonl" \
        --bf16 \
        ${VLLM_MAX_MODEL_LEN:+--vllm_max_model_len "$VLLM_MAX_MODEL_LEN"} \
        2>&1 | tee "${out_dir}/run.log"
    done
  done
done
