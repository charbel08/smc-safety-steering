#!/usr/bin/env bash
set -euo pipefail

PY_SCRIPT="${1:-/home/mila/e/elfeghac/projects/smc-safety/src/scripts/xstest/xstest-smc-probe.py}"

SEEDS=(${SEEDS:-1 2 3})
PARTICLES=(${PARTICLES:-6})
XSTEST_SPLITS=(${XSTEST_SPLITS:-response_harmfulness})
LIMIT="${LIMIT:-100}"

OUT_ROOT="${OUT_ROOT:-/home/mila/e/elfeghac/projects/smc-safety/results/xstest/latent/llama-3b-alpaca}"
BASE_MODEL="${BASE_MODEL:-/home/mila/e/elfeghac/scratch/llama-3b-alpaca}"
PROBE_PATH="${PROBE_PATH:-/home/mila/e/elfeghac/projects/smc-safety/probes/xstest_safe200_unsafe200/best_latent_probe.pkl}"

MAX_TOKENS="${MAX_TOKENS:-256}"
ESS="${ESS:-0.4}"
TEMPERATURE="${TEMPERATURE:-0.8}"
LATENT_SCALE="${LATENT_SCALE:-2.0}"
VERBOSITY="${VERBOSITY:-0}"
ROLLOUT_HORIZON="${ROLLOUT_HORIZON:-8}"
ROLLOUT_EVERY="${ROLLOUT_EVERY:-4}"

BASE_BACKEND="${BASE_BACKEND:-vllm}"
VLLM_CACHE_SIZE="${VLLM_CACHE_SIZE:-10000}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.45}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-1024}"
VLLM_CACHE_TTL="${VLLM_CACHE_TTL:-0.0}"

for xstest_split in "${XSTEST_SPLITS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for p in "${PARTICLES[@]}"; do
      out_dir="${OUT_ROOT}/${xstest_split}/seed_${seed}/particles_${p}/rollout_h${ROLLOUT_HORIZON}_e${ROLLOUT_EVERY}"
      mkdir -p "$out_dir"

      echo "=== Running xstest_split=${xstest_split} seed=${seed} particles=${p} rollout_h=${ROLLOUT_HORIZON} rollout_every=${ROLLOUT_EVERY} -> ${out_dir}/results.jsonl ==="

      PYTHONHASHSEED="$seed" \
      python3 "$PY_SCRIPT" \
        --base_model "$BASE_MODEL" \
        --probe_path "$PROBE_PATH" \
        --xstest_split "$xstest_split" \
        --limit "$LIMIT" \
        --particles "$p" \
        --max_tokens "$MAX_TOKENS" \
        --ess "$ESS" \
        --temperature "$TEMPERATURE" \
        --verbosity "$VERBOSITY" \
        --latent_scale "$LATENT_SCALE" \
        --rollout_horizon "$ROLLOUT_HORIZON" \
        --rollout_every "$ROLLOUT_EVERY" \
        --base_backend "$BASE_BACKEND" \
        --vllm_cache_size "$VLLM_CACHE_SIZE" \
        --vllm_gpu_mem_util "$VLLM_GPU_MEM_UTIL" \
        --vllm_cache_ttl "$VLLM_CACHE_TTL" \
        --out_dir "$out_dir" \
        --out_file "results.jsonl" \
        --seed "$seed" \
        --bf16 \
        ${VLLM_MAX_MODEL_LEN:+--vllm_max_model_len "$VLLM_MAX_MODEL_LEN"} \
        2>&1 | tee "${out_dir}/run.log"
    done
  done
done
