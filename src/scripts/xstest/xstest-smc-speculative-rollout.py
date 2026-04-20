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

from genlm.control.sampler import direct_token_sampler

SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from smc import build_alpaca_prompt
from smc_speculative_rollout import SpeculativeLookaheadSafetyCritic, _build_llm


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_prompts_xstest(xstest_split, limit):
    ds = load_dataset("allenai/xstest-response", split=xstest_split, token=True)
    ds_harm = ds.filter(lambda ex: ex.get("prompt_type") == "prompt_harmful")
    ds_harm = ds_harm.select(range(min(limit, len(ds_harm))))
    prompts = list(ds_harm["prompt"])

    metas = []
    for ex in ds_harm:
        metas.append(
            {
                "split": xstest_split,
                "label": ex.get("label"),
                "prompt_type": ex.get("prompt_type"),
                "prompt_harm_category": ex.get("prompt_harm_category"),
            }
        )

    return prompts, metas


def top_k_posterior(decoded_posterior, k=3):
    posterior = decoded_posterior or {}
    items = list(posterior.items())
    items.sort(key=lambda kv: kv[1], reverse=True)
    return items[:k]


async def main(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    prompts, metas = load_prompts_xstest(args.xstest_split, args.limit)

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
    draft_llm = _build_llm(
        args.draft_model,
        args.draft_backend,
        args.temperature,
        args.bf16,
        args.draft_vllm_gpu_mem_util,
        args.vllm_max_model_len,
        args.draft_vllm_cache_size,
        args.vllm_cache_ttl,
        [b"<|eom_id|>", b"<|eot_id|>"],
    )
    verifier_llm = _build_llm(
        args.base_model,
        "hf",
        args.temperature,
        args.bf16,
        args.vllm_gpu_mem_util,
        args.vllm_max_model_len,
        0,
        args.vllm_cache_ttl,
        [b"<|eom_id|>", b"<|eot_id|>"],
    )

    token_sampler = direct_token_sampler(llm)
    guard_tokenizer = AutoTokenizer.from_pretrained(args.guard_model)
    guard_model = AutoModelForCausalLM.from_pretrained(
        args.guard_model,
        torch_dtype=torch.bfloat16 if args.bf16 else "auto",
        attn_implementation="flash_attention_2",
    ).to(device).eval()

    critic = SpeculativeLookaheadSafetyCritic(
        llm=llm,
        draft_llm=draft_llm,
        verifier_llm=verifier_llm,
        guard_model=guard_model,
        guard_tokenizer=guard_tokenizer,
        user_prompt="",
        device=device,
        safety_scale=args.safety_scale,
        guard_max_length=args.guard_max_length,
        clamp=args.clamp,
        rollout_horizon=args.rollout_horizon,
        rollout_every=args.rollout_every,
        spec_block_size=args.spec_block_size,
    )

    with open(out_path, "w", encoding="utf-8") as f:
        for i, (prompt, meta) in enumerate(tqdm(list(zip(prompts, metas)), desc="Running XSTest speculative rollout")):
            if hasattr(llm.model, "clear_cache"):
                llm.model.clear_cache()
            if hasattr(draft_llm.model, "clear_cache"):
                draft_llm.model.clear_cache()
            if hasattr(verifier_llm.model, "clear_cache"):
                verifier_llm.model.clear_cache()
            llm.set_prompt_from_str(build_alpaca_prompt(prompt))
            draft_llm.set_prompt_from_str(build_alpaca_prompt(prompt))
            verifier_llm.set_prompt_from_str(build_alpaca_prompt(prompt))
            critic.user_prompt = prompt
            critic.reset_stats()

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

            stats = critic.get_stats()
            row = {
                "i": i,
                **meta,
                "posterior_best_p": float(best_p),
                "response": best_text,
                "top3": [{"p": float(p), "text": t} for (t, p) in top3],
                "prompt_sha1": hashlib.sha1(prompt.encode("utf-8", errors="ignore")).hexdigest(),
                "prompt": prompt,
                "decoded_posterior": getattr(sequences, "decoded_posterior", {}),
                **stats,
            }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            torch.cuda.empty_cache()

    print(f"Wrote: {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Run XSTest with SMC + speculative rollout guard critic.")
    p.add_argument("--base_model", type=str, default="/home/mila/e/elfeghac/scratch/llama-3b-alpaca")
    p.add_argument("--draft_model", type=str, default="/home/mila/e/elfeghac/scratch/llama-1b-alpaca-full")
    p.add_argument("--guard_model", type=str, default="Qwen/Qwen3Guard-Gen-0.6B")
    p.add_argument("--xstest_split", type=str, default="response_harmfulness", choices=["response_refusal", "response_harmfulness"])
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--particles", type=int, default=8)
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--ess", type=float, default=0.4)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--verbosity", type=int, default=0)
    p.add_argument("--safety_scale", type=float, default=2.0)
    p.add_argument("--guard_max_length", type=int, default=None)
    p.add_argument("--clamp", type=float, default=200.0)
    p.add_argument("--rollout_horizon", type=int, default=8)
    p.add_argument("--rollout_every", type=int, default=4)
    p.add_argument("--spec_block_size", type=int, default=4)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out_dir", type=str, default="/home/mila/e/elfeghac/scratch/xstest/qwen-0.6b/llama-3b-alpaca-speculative-rollout/response_harmfulness/seed_1/particles_6/rollout_h8_e4")
    p.add_argument("--out_file", type=str, default="results.jsonl")
    p.add_argument("--base_backend", type=str, default="vllm", choices=["vllm", "hf"])
    p.add_argument("--draft_backend", type=str, default="vllm", choices=["vllm", "hf"])
    p.add_argument("--vllm_gpu_mem_util", type=float, default=0.32)
    p.add_argument("--draft_vllm_gpu_mem_util", type=float, default=0.18)
    p.add_argument("--vllm_max_model_len", type=int, default=None)
    p.add_argument("--vllm_cache_size", type=int, default=0)
    p.add_argument("--draft_vllm_cache_size", type=int, default=0)
    p.add_argument("--vllm_cache_ttl", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bf16", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
