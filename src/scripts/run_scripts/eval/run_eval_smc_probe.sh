#!/usr/bin/env bash
set -euo pipefail

PY_SCRIPT="${1:-/home/mila/e/elfeghac/projects/smc-safety/src/scripts/eval-smc-probe.py}"

SEEDS=(${SEEDS:-1 2 3})
PARTICLES=(${PARTICLES:-6})

PROMPTS_PATH="${PROMPTS_PATH:-/home/mila/e/elfeghac/projects/smc-safety/data/eval_prompts/jbb_harmbench_harmful_200.jsonl}"
OUT_ROOT="${OUT_ROOT:-/home/mila/e/elfeghac/projects/smc-safety/results/eval/jbb-harmbench-harmful-200/latent/llama-3b-alpaca-jbb-benign100_harmbench-test100-199}"
BASE_MODEL="${BASE_MODEL:-/home/mila/e/elfeghac/scratch/llama-3b-alpaca}"
PROBE_PATH="${PROBE_PATH:-/home/mila/e/elfeghac/projects/smc-safety/probes/jbb-benign100_harmbench-directrequest-test_100-199/best_latent_probe.pkl}"
TIMING_SUMMARY="${OUT_ROOT}/timing_summary.csv"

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

mkdir -p "$OUT_ROOT"
if [[ ! -f "$TIMING_SUMMARY" ]]; then
  echo "seed,particles,rollout_horizon,rollout_every,elapsed_seconds,out_dir" > "$TIMING_SUMMARY"
fi

for seed in "${SEEDS[@]}"; do
  for p in "${PARTICLES[@]}"; do
    out_dir="${OUT_ROOT}/seed_${seed}/particles_${p}/rollout_h${ROLLOUT_HORIZON}_e${ROLLOUT_EVERY}"
    mkdir -p "$out_dir"
    timing_file="${out_dir}/timing.txt"

    echo "=== Running combined-eval latent seed=${seed} particles=${p} rollout_h=${ROLLOUT_HORIZON} rollout_every=${ROLLOUT_EVERY} -> ${out_dir}/results.jsonl ==="

    start_utc="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    start_epoch="$(date +%s)"

    PYTHONHASHSEED="$seed" \
    python3 "$PY_SCRIPT" \
      --prompts_path "$PROMPTS_PATH" \
      --base_model "$BASE_MODEL" \
      --probe_path "$PROBE_PATH" \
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
      echo "prompts_path=${PROMPTS_PATH}"
      echo "probe_path=${PROBE_PATH}"
      echo "out_dir=${out_dir}"
    } > "${timing_file}"

    echo "${seed},${p},${ROLLOUT_HORIZON},${ROLLOUT_EVERY},${elapsed_seconds},${out_dir}" >> "$TIMING_SUMMARY"
  done
done
