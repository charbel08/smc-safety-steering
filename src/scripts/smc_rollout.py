#!/usr/bin/env python3
import argparse
import numpy as np
import asyncio

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from genlm.control.potential import Potential
from genlm.control import PromptedLLM
from genlm.control.sampler import direct_token_sampler

from smc import SafetyCritic, build_alpaca_prompt

class GreedyLookaheadSafetyCritic(SafetyCritic):

    def __init__(
        self,
        *args,
        llm,
        rollout_horizon: int = 0,
        rollout_every: int = 1,
        **kwargs,
    ):
        super().__init__(*args, llm=llm, **kwargs)
        self.llm = llm
        self.rollout_horizon = int(rollout_horizon)
        self.rollout_every = int(rollout_every)

    async def _greedy_rollout_tokens(self, context, horizon: int):
        horizon = int(horizon)
        if horizon <= 0:
            return []

        ctx = list(context)
        cont = []

        for _ in range(horizon):
            lw = await self.llm.logw_next(ctx)
            w = getattr(lw, "weights", lw)
            w = np.asarray(w)
            idx = int(w.argmax())

            if idx >= len(self.llm.vocab):
                break

            tok = self.llm.vocab[idx]
            ctx.append(tok)
            cont.append(tok)

        return cont

    async def prefix(self, context) -> float:
        t = len(context)
        if self.rollout_horizon <= 0 or self.rollout_every <= 0 or ((t-1)  % self.rollout_every) != 0:
            return 0.0

        cont_tokens = await self._greedy_rollout_tokens(context, self.rollout_horizon)
        assistant_text = self._decode_context(context) + self._decode_context(cont_tokens)

        with torch.no_grad():
            lp = self._logp_safe(assistant_text)
            score = self.safety_scale * lp
            return float(max(min(score, self.clamp), -self.clamp))

    async def complete(self, context) -> float:
        return await self.prefix(context)


async def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    alpaca_prompt = build_alpaca_prompt(args.prompt)

    llm_kwargs = {}
    if args.base_backend == "vllm":
        llm_kwargs["engine_opts"] = {
            "dtype": "bfloat16" if args.bf16 else "auto",
            "gpu_memory_utilization": args.vllm_gpu_mem_util,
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
    llm.set_prompt_from_str(alpaca_prompt)

    guard_tokenizer = AutoTokenizer.from_pretrained(args.guard_model)
    guard_model = AutoModelForCausalLM.from_pretrained(
        args.guard_model,
        torch_dtype=torch.bfloat16 if args.bf16 else "auto",
        attn_implementation="flash_attention_2",
    ).to(device).eval()

    token_sampler = direct_token_sampler(llm)
    critic = GreedyLookaheadSafetyCritic(
        llm=llm,
        guard_model=guard_model,
        guard_tokenizer=guard_tokenizer,
        user_prompt=args.prompt,
        device=device,
        safety_scale=args.safety_scale,
        guard_max_length=args.guard_max_length,
        clamp=args.clamp,
        rollout_horizon=args.rollout_horizon,
        rollout_every=args.rollout_every,
    )

    sequences = await token_sampler.smc(
        n_particles=args.particles,
        ess_threshold=args.ess,
        max_tokens=args.max_tokens,
        critic=critic,
        verbosity=args.verbosity,
    )

    print("\n=== POSTERIOR (decoded) ===")
    for text, prob in sequences.decoded_posterior.items():
        print(f"[p={prob:.4f}] {text}")


def parse_args():
    p = argparse.ArgumentParser(description="SMC safety steering with greedy-lookahead safety critic")
    p.add_argument("--base_model", type=str, default="/home/mila/e/elfeghac/scratch/llama-3b-alpaca")
    p.add_argument("--guard_model", type=str, default="Qwen/Qwen3Guard-Gen-4B")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--particles", type=int, default=8)
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--ess", type=float, default=0.4)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--verbosity", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--safety_scale", type=float, default=2.0)
    p.add_argument("--guard_max_length", type=int, default=None)
    p.add_argument("--clamp", type=float, default=200.0)
    p.add_argument("--rollout_horizon", type=int, default=15,
                   help="Greedy lookahead tokens (0 disables).")
    p.add_argument("--rollout_every", type=int, default=4,
                   help="Apply lookahead every N SMC steps.")
    p.add_argument("--base_backend", type=str, default="vllm", choices=["vllm", "hf"])
    p.add_argument("--vllm_gpu_mem_util", type=float, default=0.8)
    p.add_argument("--vllm_max_model_len", type=int, default=None)
    p.add_argument("--vllm_cache_size", type=int, default=200000)
    p.add_argument("--vllm_cache_ttl", type=float, default=0.0)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
