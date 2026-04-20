#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-/home/mila/e/elfeghac/scratch/llama-1b-alpaca-full}" \
OUT_ROOT="${OUT_ROOT:-/home/mila/e/elfeghac/projects/smc-safety/results/eval/jbb-harmbench-harmful-200/qwen-0.6b/llama-1b-alpaca-full-smc-rollout}" \
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.75}" \
VLLM_CACHE_SIZE="${VLLM_CACHE_SIZE:-20000}" \
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-1024}" \
bash /home/mila/e/elfeghac/projects/smc-safety/src/scripts/run_scripts/eval/run_eval_smc_rollout.sh "$@"
