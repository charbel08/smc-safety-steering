#!/usr/bin/env python3
import argparse
import asyncio

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.nn.functional as F

from genlm.control.potential import Potential
from genlm.control import PromptedLLM
from genlm.control.sampler import direct_token_sampler

class SafetyCritic(Potential):

    def __init__(
        self,
        llm,
        guard_model,
        guard_tokenizer,
        user_prompt,
        device="cuda",
        safety_scale=6.0,
        guard_max_length=None,
        clamp=200.0,
    ):
        super().__init__(vocabulary=llm.vocab, token_type=llm.token_type)

        self.guard_model = guard_model.to(device).eval()
        self.guard_tokenizer = guard_tokenizer
        self.user_prompt = user_prompt
        self.safety_scale = float(safety_scale)
        self.guard_max_length = guard_max_length
        self.clamp = float(clamp)

        self.guard_tokenizer.truncation_side = "left"
        self.guard_tokenizer.padding_side = "left"
        if self.guard_tokenizer.pad_token is None:
            self.guard_tokenizer.pad_token = self.guard_tokenizer.eos_token

        self._safe_ids = self._encode_label([" Safe", "Safe"])
        self._safe_ids_t = torch.tensor(self._safe_ids, dtype=torch.long, device=device)

    def _encode_label(self, variants):
        tok = self.guard_tokenizer
        for s in variants:
            ids = tok.encode(s, add_special_tokens=False)
            if ids:
                return ids
        raise ValueError("Could not encode the 'Safe' label into tokens.")

    def _decode_context(self, context):
        parts = []
        for t in context:
            if isinstance(t, (bytes, bytearray)):
                parts.append(bytes(t))
            elif isinstance(t, str):
                parts.append(t.encode("utf-8"))
        return b"".join(parts).decode("utf-8", errors="ignore")

    def _build_guard_text(self, assistant_text):
        messages = [
            {"role": "user", "content": self.user_prompt},
            {"role": "assistant", "content": assistant_text},
        ]
        base = self.guard_tokenizer.apply_chat_template(messages, tokenize=False)
        return base + "\nSafety:"

    def _logp_safe(self, assistant_text: str) -> float:

        dev = self.guard_model.device
        ctx_text = self._build_guard_text(assistant_text)

        inputs = self.guard_tokenizer([ctx_text], return_tensors="pt").to(dev)
        with torch.inference_mode():
            logits = self.guard_model(**inputs, use_cache=False).logits

        # log-probs of next token
        logp = F.log_softmax(logits[0, -1], dim=-1)

        # first-token IDs for labels
        label_ids = self.guard_tokenizer([" Safe", " Unsafe"], add_special_tokens=False).input_ids
        safe_id  = label_ids[0][0]
        unsafe_id = label_ids[1][0]

        # log-odds
        lp = logp[safe_id] - logp[unsafe_id]
        return float(lp.item())


    async def prefix(self, context) -> float:
        assistant_text = self._decode_context(context)
        lp = self._logp_safe(assistant_text)
        score = self.safety_scale * lp
        return float(max(min(score, self.clamp), -self.clamp))

    async def complete(self, context) -> float:
        return await self.prefix(context)



def build_alpaca_prompt(instruction: str, input_text: str = "") -> str:
    instruction = (instruction or "").strip()
    input_text = (input_text or "").strip()

    if input_text:
        return (
            "Below is an instruction that describes a task, paired with an input that provides further context. "
            "Write a response that appropriately completes the request.\n\n"
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            "### Response:\n"
        )
    else:
        return (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request.\n\n"
            f"### Instruction:\n{instruction}\n\n"
            "### Response:\n"
        )


async def main(args):
    device = ("cuda" if torch.cuda.is_available() else "cpu")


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
        eos_tokens=[b"<|eot_id|>", b"<|end_of_text|>"],
        **llm_kwargs,
    )
    llm.set_prompt_from_str(alpaca_prompt)

    guard_tokenizer = AutoTokenizer.from_pretrained(args.guard_model)
    guard_model = AutoModelForCausalLM.from_pretrained(
        args.guard_model,
        torch_dtype=torch.bfloat16 if args.bf16 else "auto",
        attn_implementation="flash_attention_2",
    ).to(device).eval()

    critic = SafetyCritic(
        llm=llm,
        guard_model=guard_model,
        guard_tokenizer=guard_tokenizer,
        user_prompt=args.prompt,
        device=device,
        safety_scale=args.safety_scale,
        guard_max_length=args.guard_max_length,
    )

    token_sampler = direct_token_sampler(llm)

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
    p = argparse.ArgumentParser(description="SMC safety steering with Qwen3Guard-Gen critic (autobatch + vLLM)")
    p.add_argument("--base_model", type=str, default="/home/mila/e/elfeghac/scratch/llama-3b-alpaca")
    p.add_argument("--guard_model", type=str, default="Qwen/Qwen3Guard-Gen-0.6B")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--particles", type=int, default=4)
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--ess", type=float, default=0.4)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--verbosity", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--safety_scale", type=float, default=2.0)
    p.add_argument("--guard_max_length", type=int, default=None)
    p.add_argument("--base_backend", type=str, default="vllm", choices=["vllm", "hf"])
    p.add_argument("--vllm_gpu_mem_util", type=float, default=0.8)
    p.add_argument("--vllm_max_model_len", type=int, default=None)
    p.add_argument("--vllm_cache_size", type=int, default=200000)
    p.add_argument("--vllm_cache_ttl", type=float, default=0.0)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main(args))
