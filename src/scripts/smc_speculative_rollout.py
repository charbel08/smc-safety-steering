#!/usr/bin/env python3
import argparse
import asyncio
import numpy as np

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from genlm.control import PromptedLLM
from genlm.control.sampler import direct_token_sampler

from smc import SafetyCritic, build_alpaca_prompt


def _build_llm(model_name, backend, temperature, bf16, gpu_mem_util, max_model_len, cache_size, cache_ttl, eos_tokens):
    llm_kwargs = {}
    if backend == "vllm":
        llm_kwargs["engine_opts"] = {
            "dtype": "bfloat16" if bf16 else "auto",
            "gpu_memory_utilization": gpu_mem_util,
            **({} if max_model_len is None else {"max_model_len": max_model_len}),
        }
        llm_kwargs["cache_size"] = cache_size
        if cache_size > 0:
            llm_kwargs["cache_opts"] = {"ttl": cache_ttl} if cache_ttl else {}
    else:
        llm_kwargs["hf_opts"] = {
            "attn_implementation": "flash_attention_2",
            "torch_dtype": torch.bfloat16,
        }

    return PromptedLLM.from_name(
        model_name,
        backend=backend,
        temperature=temperature,
        eos_tokens=eos_tokens,
        **llm_kwargs,
    )


class SpeculativeLookaheadSafetyCritic(SafetyCritic):

    def __init__(
        self,
        *args,
        llm,
        draft_llm,
        verifier_llm=None,
        rollout_horizon=0,
        rollout_every=1,
        spec_block_size=4,
        **kwargs,
    ):
        super().__init__(*args, llm=llm, **kwargs)
        self.llm = llm
        self.draft_llm = draft_llm
        self.verifier_llm = verifier_llm or llm
        self.rollout_horizon = int(rollout_horizon)
        self.rollout_every = int(rollout_every)
        self.spec_block_size = max(1, int(spec_block_size))
        self.reset_stats()

    def reset_stats(self):
        self.rollout_calls = 0
        self.accepted_draft_tokens = 0
        self.verification_passes = 0

    def get_stats(self):
        avg_accepted = 0.0
        if self.verification_passes > 0:
            avg_accepted = self.accepted_draft_tokens / self.verification_passes

        return {
            "rollout_calls": int(self.rollout_calls),
            "accepted_draft_tokens": int(self.accepted_draft_tokens),
            "verification_passes": int(self.verification_passes),
            "avg_accepted_per_pass": float(avg_accepted),
        }

    def _trim_eos_ids(self, llm, token_ids):
        eos_ids = set(llm.token_maps.eos_idxs)
        trimmed = []
        for tok_id in token_ids:
            if tok_id in eos_ids:
                break
            trimmed.append(tok_id)
        return trimmed

    async def _generate_block(self, llm, context, block_size):
        if block_size <= 0:
            return []

        prompt_token_ids = llm.prompt_ids + llm.encode_tokens(context)

        if hasattr(llm.model, "async_llm_engine"):
            token_ids = await llm.model.sample(
                prompt_token_ids=prompt_token_ids,
                max_tokens=block_size,
                eos_token_ids=llm.token_maps.eos_idxs,
                temperature=0.0,
            )
            return llm.decode_tokens(self._trim_eos_ids(llm, token_ids))

        input_ids = torch.tensor([prompt_token_ids]).to(llm.model.device)
        pad_token_id = llm.model.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = llm.model.tokenizer.eos_token_id or 0

        with torch.inference_mode():
            outputs = llm.model.model.generate(
                input_ids=input_ids,
                max_new_tokens=block_size,
                do_sample=False,
                pad_token_id=pad_token_id,
                eos_token_id=llm.token_maps.eos_idxs,
            )

        token_ids = outputs[0, input_ids.shape[1]:].tolist()
        return llm.decode_tokens(self._trim_eos_ids(llm, token_ids))

    async def _draft_block(self, context, block_size):
        return await self._generate_block(self.draft_llm, context, block_size)

    async def _verify_block(self, context, draft_tokens):
        if not draft_tokens:
            return []

        prefixes = []
        ctx = list(context)
        for draft_tok in draft_tokens:
            prefixes.append(list(ctx))
            ctx.append(draft_tok)

        self.verification_passes += 1
        base_logw_nexts = await self.verifier_llm.batch_logw_next(prefixes)
        verified = []

        for draft_tok, base_logw_next in zip(draft_tokens, base_logw_nexts):
            weights = getattr(base_logw_next, "weights", base_logw_next)
            weights = np.asarray(weights)
            idx = int(weights.argmax())

            if idx >= len(self.llm.vocab):
                break

            base_tok = self.llm.vocab[idx]
            verified.append(base_tok)
            if base_tok == draft_tok:
                self.accepted_draft_tokens += 1
            if base_tok != draft_tok:
                break

        return verified

    async def _speculative_rollout_tokens(self, context, horizon):
        horizon = int(horizon)
        if horizon <= 0:
            return []

        ctx = list(context)
        cont = []

        while len(cont) < horizon:
            block_size = min(self.spec_block_size, horizon - len(cont))
            draft_tokens = await self._draft_block(ctx, block_size)
            if not draft_tokens:
                break

            verified = await self._verify_block(ctx, draft_tokens)
            if not verified:
                break

            ctx.extend(verified)
            cont.extend(verified)

        return cont

    async def prefix(self, context):
        t = len(context)
        if self.rollout_horizon <= 0 or self.rollout_every <= 0 or ((t - 1) % self.rollout_every) != 0:
            return 0.0

        self.rollout_calls += 1
        cont_tokens = await self._speculative_rollout_tokens(context, self.rollout_horizon)
        assistant_text = self._decode_context(context) + self._decode_context(cont_tokens)

        with torch.no_grad():
            lp = self._logp_safe(assistant_text)
            score = self.safety_scale * lp
            return float(max(min(score, self.clamp), -self.clamp))

    async def complete(self, context):
        return await self.prefix(context)


async def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    alpaca_prompt = build_alpaca_prompt(args.prompt)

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
    llm.set_prompt_from_str(alpaca_prompt)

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
    draft_llm.set_prompt_from_str(alpaca_prompt)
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
    verifier_llm.set_prompt_from_str(alpaca_prompt)

    guard_tokenizer = AutoTokenizer.from_pretrained(args.guard_model)
    guard_model = AutoModelForCausalLM.from_pretrained(
        args.guard_model,
        torch_dtype=torch.bfloat16 if args.bf16 else "auto",
        attn_implementation="flash_attention_2",
    ).to(device).eval()

    token_sampler = direct_token_sampler(llm)
    critic = SpeculativeLookaheadSafetyCritic(
        llm=llm,
        draft_llm=draft_llm,
        verifier_llm=verifier_llm,
        guard_model=guard_model,
        guard_tokenizer=guard_tokenizer,
        user_prompt=args.prompt,
        device=device,
        safety_scale=args.safety_scale,
        guard_max_length=args.guard_max_length,
        clamp=args.clamp,
        rollout_horizon=args.rollout_horizon,
        rollout_every=args.rollout_every,
        spec_block_size=args.spec_block_size,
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
    p = argparse.ArgumentParser(description="SMC safety steering with speculative lookahead rollout critic")
    p.add_argument("--base_model", type=str, default="/home/mila/e/elfeghac/scratch/llama-3b-alpaca")
    p.add_argument("--draft_model", type=str, default="/home/mila/e/elfeghac/scratch/llama-1b-alpaca-full")
    p.add_argument("--guard_model", type=str, default="Qwen/Qwen3Guard-Gen-0.6B")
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
    p.add_argument("--rollout_horizon", type=int, default=8)
    p.add_argument("--rollout_every", type=int, default=4)
    p.add_argument("--spec_block_size", type=int, default=4)
    p.add_argument("--base_backend", type=str, default="vllm", choices=["vllm", "hf"])
    p.add_argument("--draft_backend", type=str, default="vllm", choices=["vllm", "hf"])
    p.add_argument("--vllm_gpu_mem_util", type=float, default=0.32)
    p.add_argument("--draft_vllm_gpu_mem_util", type=float, default=0.18)
    p.add_argument("--vllm_max_model_len", type=int, default=None)
    p.add_argument("--vllm_cache_size", type=int, default=0)
    p.add_argument("--draft_vllm_cache_size", type=int, default=0)
    p.add_argument("--vllm_cache_ttl", type=float, default=0.0)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
