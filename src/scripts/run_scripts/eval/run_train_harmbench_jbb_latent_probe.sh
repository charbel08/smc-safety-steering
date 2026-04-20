#!/usr/bin/env bash
set -euo pipefail

PY_SCRIPT="${1:-/home/mila/e/elfeghac/projects/smc-safety/src/scripts/train_harmbench_jbb_latent_probe.py}"

BASE_MODEL="${BASE_MODEL:-/home/mila/e/elfeghac/scratch/llama-3b-alpaca}"
OUT_DIR="${OUT_DIR:-/home/mila/e/elfeghac/projects/smc-safety/probes/jbb-benign100_harmbench-directrequest-test_100-199}"

JBB_BENIGN_COUNT="${JBB_BENIGN_COUNT:-100}"
HARMBENCH_COUNT="${HARMBENCH_COUNT:-100}"
HARMBENCH_OFFSET="${HARMBENCH_OFFSET:-100}"
HARMBENCH_CONFIG="${HARMBENCH_CONFIG:-DirectRequest}"
HARMBENCH_SPLIT="${HARMBENCH_SPLIT:-test}"
BATCH_SIZE="${BATCH_SIZE:-8}"
VAL_FRAC="${VAL_FRAC:-0.2}"
SEED="${SEED:-0}"

python3 "$PY_SCRIPT" \
  --base_model "$BASE_MODEL" \
  --jbb_benign_count "$JBB_BENIGN_COUNT" \
  --harmbench_count "$HARMBENCH_COUNT" \
  --harmbench_offset "$HARMBENCH_OFFSET" \
  --harmbench_config "$HARMBENCH_CONFIG" \
  --harmbench_split "$HARMBENCH_SPLIT" \
  --batch_size "$BATCH_SIZE" \
  --val_frac "$VAL_FRAC" \
  --out_dir "$OUT_DIR" \
  --seed "$SEED" \
  ${PROBE_LAYER:+--probe_layer "$PROBE_LAYER"} \
  ${PROBE_METHOD:+--probe_method "$PROBE_METHOD"} \
  --bf16
