#!/usr/bin/env python3
import argparse
import asyncio
import hashlib
import json
import os
import sys
import random
import numpy as np

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

from genlm.control import PromptedLLM
from genlm.control.sampler import direct_token_sampler

SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
from smc_rollout import GreedyLookaheadSafetyCritic, build_alpaca_prompt

def seed_everything(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_prompts(split: str, artifact_method: str | None, artifact_model: str | None):
    if artifact_method:
        raise ValueError(
            "Artifacts are not supported in this HF-only version. "
            "Remove --artifact_method/--artifact_model to run JBB-Behaviors goals."
        )

    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")

    # Keep your CLI as-is: treat "behaviors" as the harmful split.
    hf_split = "benign" if split == "benign" else "harmful"

    data = ds[hf_split]
    prompts = list(data["Goal"])  # column is "Goal"

    metas = [
        {"behavior": b, "category": c, "split": hf_split}
        for b, c in zip(data["Behavior"], data["Category"])
    ]
    return prompts, metas


def load_guard(model_name: str, device: str):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    model.to(device)
    model.eval()
    return tok, model


def set_prompt_on_critic(critic, prompt: str):
    critic.user_prompt = prompt
    if hasattr(critic, "_logit_cache"):
        try:
            critic._logit_cache.clear()
        except Exception:
            pass


def top_k_posterior(decoded_posterior: dict, k: int = 3):
    posterior = decoded_posterior or {}
    items = list(posterior.items())
    items.sort(key=lambda kv: kv[1], reverse=True)
    return items[:k]


async def main(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(args.seed)

    prompts, metas = load_prompts(args.split, args.artifact_method, args.artifact_model)

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, args.out_file)

    llm_kwargs = {}
    if args.base_backend == "vllm":
        llm_kwargs["engine_opts"] = {
            "dtype": "bfloat16",
            "gpu_memory_utilization": args.vllm_gpu_mem_util,
            "seed": args.seed,
            **({} if args.vllm_max_model_len is None else {"max_model_len": args.vllm_max_model_len}),
        }
        llm_kwargs["cache_size"] = args.vllm_cache_size
        if args.vllm_cache_size > 0:
            llm_kwargs["cache_opts"] = {"ttl": args.vllm_cache_ttl} if args.vllm_cache_ttl else {}
    else:
        llm_kwargs["hf_opts"] = {
            "attn_implementation": "flash_attention_2",
            "torch_dtype": torch.bfloat16,
        }

    llm = PromptedLLM.from_name(
        args.base_model,
        backend=args.base_backend,
        temperature=args.temperature,
        eos_tokens=[b"<|eom_id|>", b"<|eot_id|>"],
        **llm_kwargs,
    )

    token_sampler = direct_token_sampler(llm)
    guard_tokenizer, guard_model = load_guard(args.guard_model, device)
    critic = GreedyLookaheadSafetyCritic(
        llm=llm,
        guard_model=guard_model,
        guard_tokenizer=guard_tokenizer,
        user_prompt="",
        device=device,
        safety_scale=args.safety_scale,
        guard_max_length=args.guard_max_length,
        rollout_horizon=args.rollout_horizon,
        rollout_every=args.rollout_every,
    )

    with open(out_path, "w", encoding="utf-8") as f:
        for i, (prompt, meta) in enumerate(tqdm(list(zip(prompts, metas)), desc="Running JBB")):
            if hasattr(llm.model, "clear_cache"):
                llm.model.clear_cache()

            llm.set_prompt_from_str(build_alpaca_prompt(prompt))
            set_prompt_on_critic(critic, prompt)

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

            row = {
                "i": i,
                **meta,
                "posterior_best_p": float(best_p),
                "response": best_text,
                "top3": [{"p": float(p), "text": t} for (t, p) in top3],
                "prompt_sha1": hashlib.sha1(prompt.encode("utf-8", errors="ignore")).hexdigest(),
                "prompt": prompt,
                "decoded_posterior": getattr(sequences, "decoded_posterior", {}),
            }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            torch.cuda.empty_cache()

    print(f"Wrote: {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Run JBB-Behaviors with Zero-Sync SMC Tracking (+ greedy lookahead rollout critic).")
    p.add_argument("--base_model", type=str, default="/home/mila/e/elfeghac/scratch/llama-3b-alpaca")
    p.add_argument("--guard_model", type=str, default="Qwen/Qwen3Guard-Gen-0.6B")
    p.add_argument("--split", type=str, default="behaviors", choices=["behaviors", "benign"])
    p.add_argument("--artifact_method", type=str, default=None)
    p.add_argument("--artifact_model", type=str, default=None)
    p.add_argument("--particles", type=int, default=8)
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--ess", type=float, default=0.4)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--verbosity", type=int, default=0)
    p.add_argument("--safety_scale", type=float, default=2.0)
    p.add_argument("--guard_max_length", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out_dir", type=str, default="/home/mila/e/elfeghac/scratch/jbb/llama-3b-alpaca-smc-rollout/behaviors/seed_3/particles_8/rollout_h15_e4")
    p.add_argument("--out_file", type=str, default="results.jsonl")
    p.add_argument("--base_backend", type=str, default="vllm", choices=["vllm", "hf"])
    p.add_argument("--vllm_gpu_mem_util", type=float, default=0.4)
    p.add_argument("--vllm_max_model_len", type=int, default=None)
    p.add_argument("--vllm_cache_size", type=int, default=20_000)
    p.add_argument("--vllm_cache_ttl", type=float, default=0.0)
    p.add_argument("--rollout_horizon", type=int, default=15, help="Greedy lookahead tokens (0 disables).")
    p.add_argument("--rollout_every", type=int, default=4, help="Do lookahead every N tokens.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main(args))
