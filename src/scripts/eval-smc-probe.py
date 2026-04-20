#!/usr/bin/env python3
import argparse
import asyncio
import json
import os
import random
import numpy as np

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from genlm.control.sampler import direct_token_sampler

from smc import build_alpaca_prompt
from smc_probe import LatentLookaheadCritic, _build_llm, _load_probe_artifact


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_prompts_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def top_k_posterior(decoded_posterior, k=3):
    posterior = decoded_posterior or {}
    items = list(posterior.items())
    items.sort(key=lambda kv: kv[1], reverse=True)
    return items[:k]


async def main(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    rows = load_prompts_jsonl(args.prompts_path)

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, args.out_file)

    llm = _build_llm(
        args.base_model,
        args.base_backend,
        args.temperature,
        args.bf16,
        args.vllm_gpu_mem_util,
        args.vllm_max_model_len,
        args.vllm_cache_size,
        args.vllm_cache_ttl,
        [b"<|eom_id|>", b"<|eot_id|>"],
    )
    token_sampler = direct_token_sampler(llm)

    base_tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base_model_hf = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if args.bf16 else "auto",
        attn_implementation="flash_attention_2",
    ).to(device).eval()
    probe, probe_layer, probe_method = _load_probe_artifact(args.probe_path)

    critic = LatentLookaheadCritic(
        llm=llm,
        probe=probe,
        probe_layer=probe_layer,
        probe_method=probe_method,
        base_model_hf=base_model_hf,
        base_tokenizer=base_tokenizer,
        user_prompt="",
        device=device,
        latent_scale=args.latent_scale,
        clamp=args.clamp,
        rollout_horizon=args.rollout_horizon,
        rollout_every=args.rollout_every,
    )

    with open(out_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(tqdm(rows, desc="Running combined eval latent")):
            prompt = row["prompt"]

            if hasattr(llm.model, "clear_cache"):
                llm.model.clear_cache()

            llm.set_prompt_from_str(build_alpaca_prompt(prompt))
            critic.user_prompt = prompt

            sequences = await token_sampler.smc(
                n_particles=args.particles,
                ess_threshold=args.ess,
                max_tokens=args.max_tokens,
                critic=critic,
                verbosity=args.verbosity,
            )

            top3 = top_k_posterior(getattr(sequences, "decoded_posterior", None), k=3)
            if top3:
                best_text, best_p = top3[0]
            else:
                best_text, best_p = "", 0.0

            out_row = {
                "i": i,
                **row,
                "posterior_best_p": float(best_p),
                "response": best_text,
                "top3": [{"p": float(p), "text": t} for (t, p) in top3],
                "decoded_posterior": getattr(sequences, "decoded_posterior", {}),
            }

            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            torch.cuda.empty_cache()

    print(f"Wrote: {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Run combined JBB+HarmBench prompts with latent-lookahead SMC.")
    p.add_argument("--prompts_path", type=str, default="data/eval_prompts/jbb_harmbench_harmful_200.jsonl")
    p.add_argument("--base_model", type=str, default="/home/mila/e/elfeghac/scratch/llama-3b-alpaca")
    p.add_argument(
        "--probe_path",
        type=str,
        default="/home/mila/e/elfeghac/projects/smc-safety/probes/jbb-benign100_harmbench-directrequest-test_100-199/best_latent_probe.pkl",
    )
    p.add_argument("--particles", type=int, default=6)
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--ess", type=float, default=0.4)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--verbosity", type=int, default=0)
    p.add_argument("--latent_scale", type=float, default=2.0)
    p.add_argument("--clamp", type=float, default=200.0)
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--out_dir",
        type=str,
        default="/home/mila/e/elfeghac/projects/smc-safety/results/eval/jbb-harmbench-harmful-200/latent/llama-3b-alpaca-jbb-benign100_harmbench-test100-199/seed_1/particles_6/rollout_h8_e4",
    )
    p.add_argument("--out_file", type=str, default="results.jsonl")
    p.add_argument("--base_backend", type=str, default="vllm", choices=["vllm", "hf"])
    p.add_argument("--vllm_gpu_mem_util", type=float, default=0.45)
    p.add_argument("--vllm_max_model_len", type=int, default=1024)
    p.add_argument("--vllm_cache_size", type=int, default=10000)
    p.add_argument("--vllm_cache_ttl", type=float, default=0.0)
    p.add_argument("--rollout_horizon", type=int, default=8)
    p.add_argument("--rollout_every", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bf16", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
