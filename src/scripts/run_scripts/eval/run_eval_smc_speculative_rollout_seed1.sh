#!/usr/bin/env bash
set -euo pipefail

SEEDS="1" bash /home/mila/e/elfeghac/projects/smc-safety/src/scripts/run_scripts/eval/run_eval_smc_speculative_rollout.sh "$@"
