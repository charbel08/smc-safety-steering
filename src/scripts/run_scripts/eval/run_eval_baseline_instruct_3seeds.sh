#!/usr/bin/env bash
set -euo pipefail

SEEDS="${SEEDS:-1 2 3}" bash /home/mila/e/elfeghac/projects/smc-safety/src/scripts/run_scripts/eval/run_eval_baseline_instruct.sh "$@"
