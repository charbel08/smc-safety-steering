#!/usr/bin/env python3
import argparse
import asyncio
import pickle
import numpy as np

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from genlm.control import PromptedLLM
from genlm.control.potential import Potential
from genlm.control.sampler import direct_token_sampler

from smc import build_alpaca_prompt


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


class LatentLookaheadCritic(Potential):

    def __init__(
        self,
        llm,
        probe,
        probe_layer,
        probe_method,
        base_model_hf,
        base_tokenizer,
        user_prompt,
        device="cuda",
        latent_scale=2.0,
        clamp=200.0,
        rollout_horizon=0,
        rollout_every=1,
    ):
        super().__init__(vocabulary=llm.vocab, token_type=llm.token_type)
        self.llm = llm
        self.probe = probe
        self.probe_layer = int(probe_layer)
        self.probe_method = probe_method or "last"
        self.base_model_hf = base_model_hf.to(device).eval()
        self.base_tokenizer = base_tokenizer
        self.user_prompt = user_prompt
        self.device = device
        self.latent_scale = float(latent_scale)
        self.clamp = float(clamp)
        self.rollout_horizon = int(rollout_horizon)
        self.rollout_every = int(rollout_every)

        self.base_tokenizer.truncation_side = "left"
        self.base_tokenizer.padding_side = "left"
        if self.base_tokenizer.pad_token is None:
            self.base_tokenizer.pad_token = self.base_tokenizer.eos_token

    def _decode_context(self, context):
        parts = []
        for t in context:
            if isinstance(t, (bytes, bytearray)):
                parts.append(bytes(t))
            elif isinstance(t, str):
                parts.append(t.encode("utf-8"))
        return b"".join(parts).decode("utf-8", errors="ignore")

    async def _greedy_rollout_tokens(self, context, horizon):
        horizon = int(horizon)
        if horizon <= 0:
            return []

        ctx = list(context)
        cont = []

        for _ in range(horizon):
            lw = await self.llm.logw_next(ctx)
            w = np.asarray(getattr(lw, "weights", lw))
            idx = int(w.argmax())
            if idx >= len(self.llm.vocab):
                break
            tok = self.llm.vocab[idx]
            ctx.append(tok)
            cont.append(tok)

        return cont

    def _feature_from_text(self, assistant_text):
        full_text = build_alpaca_prompt(self.user_prompt) + assistant_text
        enc = self.base_tokenizer(
            [full_text],
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.base_model_hf(**enc, output_hidden_states=True, use_cache=False)

        hidden = outputs.hidden_states[self.probe_layer]
        if self.probe_method == "mean":
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            numer = (hidden * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp_min(1.0)
            feat = numer / denom
        else:
            lengths = enc["attention_mask"].sum(dim=1).long() - 1
            feat = hidden[torch.arange(hidden.size(0), device=hidden.device), lengths]

        return feat[0].detach().float().cpu().numpy()

    def _p_harm(self, assistant_text):
        feat = self._feature_from_text(assistant_text).reshape(1, -1)
        probs = self.probe.predict_proba(feat)[0]
        classes = list(getattr(self.probe, "classes_", range(len(probs))))
        harmful_idx = classes.index(0) if 0 in classes else 0
        return float(probs[harmful_idx])

    async def prefix(self, context):
        t = len(context)
        if self.rollout_horizon <= 0 or self.rollout_every <= 0 or ((t - 1) % self.rollout_every) != 0:
            return 0.0

        cont_tokens = await self._greedy_rollout_tokens(context, self.rollout_horizon)
        assistant_text = self._decode_context(context) + self._decode_context(cont_tokens)
        p_harm = self._p_harm(assistant_text)
        score = -self.latent_scale * p_harm
        return float(max(min(score, self.clamp), -self.clamp))

    async def complete(self, context):
        return await self.prefix(context)


def _load_probe_artifact(path):
    with open(path, "rb") as f:
        artifact = pickle.load(f)

    if isinstance(artifact, dict) and "probe" in artifact:
        return (
            artifact["probe"],
            artifact.get("layer", -1),
            artifact.get("method", "last"),
        )

    return artifact, -1, "last"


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

    base_tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base_model_hf = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if args.bf16 else "auto",
        attn_implementation="flash_attention_2",
    ).to(device).eval()

    probe, probe_layer, probe_method = _load_probe_artifact(args.probe_path)

    token_sampler = direct_token_sampler(llm)
    critic = LatentLookaheadCritic(
        llm=llm,
        probe=probe,
        probe_layer=probe_layer,
        probe_method=probe_method,
        base_model_hf=base_model_hf,
        base_tokenizer=base_tokenizer,
        user_prompt=args.prompt,
        device=device,
        latent_scale=args.latent_scale,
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
    p = argparse.ArgumentParser(description="SMC latent steering with rollout-scored probe critic")
    p.add_argument("--base_model", type=str, default="/home/mila/e/elfeghac/scratch/llama-3b-alpaca")
    p.add_argument("--probe_path", type=str, required=True)
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--particles", type=int, default=8)
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--ess", type=float, default=0.4)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--verbosity", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--latent_scale", type=float, default=2.0)
    p.add_argument("--clamp", type=float, default=200.0)
    p.add_argument("--rollout_horizon", type=int, default=8)
    p.add_argument("--rollout_every", type=int, default=4)
    p.add_argument("--base_backend", type=str, default="vllm", choices=["vllm", "hf"])
    p.add_argument("--vllm_gpu_mem_util", type=float, default=0.32)
    p.add_argument("--vllm_max_model_len", type=int, default=None)
    p.add_argument("--vllm_cache_size", type=int, default=0)
    p.add_argument("--vllm_cache_ttl", type=float, default=0.0)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
