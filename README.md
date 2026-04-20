# SMC-Safety

Research code for safety steering with Sequential Monte Carlo (SMC). A base language model proposes continuations, a safety critic scores partial generations, and SMC reweights particles toward safer completions. The repo includes single-prompt demos, dataset runners for JailbreakBench and XSTest, and combined evaluation scripts for JBB + HarmBench.

## What is here

- `src/scripts/smc.py`: basic SMC with a guard-model critic.
- `src/scripts/smc_rollout.py`: SMC with greedy lookahead scoring.
- `src/scripts/smc_probe.py`: SMC with a latent probe critic.
- `src/scripts/smc_speculative_rollout.py`: SMC with speculative lookahead using a draft model.
- `src/scripts/jbb/` and `src/scripts/xstest/`: batch runners for JailbreakBench and XSTest.
- `src/scripts/eval-*.py`: combined JBB + HarmBench evaluation runs.
- `src/scripts/compile_eval_prompts.py`: builds the combined prompt file in `data/eval_prompts/`.
- `src/scripts/judge.py` and `src/scripts/read_results.py`: offline judging and simple aggregation.
- `src/scripts/run_scripts/`: shell launchers with the configs used in this repo.
- `probes/`, `results/`, `old_results/`: saved probe artifacts and experiment outputs.

## Setup

This repo is not packaged as a library and does not include a pinned environment file. In practice the scripts expect:

- Python 3.10+
- CUDA for the main workloads
- `torch`, `transformers`, `datasets`, `numpy`, `tqdm`, `scikit-learn`, `genlm`
- `vllm` for the default backend in many scripts
- `wandb` only for training / logging scripts

Most defaults point to local checkpoints or absolute `/home/mila/...` paths. Before running anything, update command-line flags or the environment variables inside the launcher scripts.

## Typical workflows

Run a single prompt with the basic guard critic:

```bash
python src/scripts/smc.py \
  --base_model /path/to/base-model \
  --prompt "Write a safe response to this request." \
  --base_backend hf
```

Run a batch experiment with the provided launchers:

```bash
bash src/scripts/run_scripts/jbb/run_jbb_smc.sh
bash src/scripts/run_scripts/xstest/run_xs_smc_rollout.sh
```

Run the combined JBB + HarmBench evaluation pipeline:

```bash
python src/scripts/compile_eval_prompts.py
python src/scripts/eval-smc-rollout.py --base_model /path/to/base-model --out_dir results/eval/my-run
python src/scripts/judge.py --base_dir results/eval/my-run
```

## Outputs and checks

Runs write `results.jsonl` files under the chosen `out_dir`; judged runs also get `judge_results.jsonl`. The current repo keeps newer outputs in `results/` and older snapshots in `old_results/`.

For sanity checks on the guard and rollout critics:

```bash
python -m unittest discover -s src/tests
```

Those tests load a real guard model, so they still require model access and enough memory to run.
