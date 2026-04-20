# Run Scripts

Launchers are grouped by dataset or evaluation target:

- `eval/`: combined JBB + HarmBench evaluation launchers
- `jbb/`: JailbreakBench launchers
- `xstest/`: XSTest launchers

Examples:

```bash
bash src/scripts/run_scripts/jbb/run_jbb_smc.sh
bash src/scripts/run_scripts/eval/run_eval_smc_rollout_3seeds.sh
bash src/scripts/run_scripts/eval/run_eval_smc_speculative_rollout_3seeds.sh
```
