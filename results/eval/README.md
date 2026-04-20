# Eval Results

Evaluation outputs are grouped by prompt set under this folder.

Current layout:

- `jbb-harmbench-harmful-200/`
  - combined evaluation set built from:
    - 100 harmful JBB prompts
    - 100 harmful HarmBench prompts

Under each prompt-set folder, runs are organized as:

- `<guard_model>/<run_name>/seed_<n>/particles_<p>/rollout_h<h>_e<e>/`

Examples:

- `results/eval/jbb-harmbench-harmful-200/qwen-0.6b/llama-3b-alpaca-smc-rollout/...`
- `results/eval/jbb-harmbench-harmful-200/qwen-0.6b/llama-3b-alpaca-spec-decode-guard-draft-1b-alpaca-full/...`
