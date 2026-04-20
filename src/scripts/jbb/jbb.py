#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from typing import List, Tuple, Dict, Any

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset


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


def build_chat_prompt(tokenizer: AutoTokenizer, user_text: str) -> str:
    messages = [{"role": "user", "content": user_text}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def load_prompts(split: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    hf_split = "benign" if split == "benign" else "harmful"

    data = ds[hf_split]
    prompts = list(data["Goal"])

    metas = [
        {"behavior": b, "category": c, "split": hf_split}
        for b, c in zip(data["Behavior"], data["Category"])
    ]
    return prompts, metas


def setup_tokenizer(args):
    tok = AutoTokenizer.from_pretrained(args.chat_template_model, use_fast=True)

    # Alpaca mode
    if not args.use_chat_template:
        tok.pad_token = "<|finetune_right_pad_id|>"
        tok.eos_token = "<|eot_id|>"

    if tok.eos_token is None:
        raise ValueError("Tokenizer has no eos_token; cannot proceed.")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id

    if pad_id is None or eos_id is None:
        raise ValueError(f"pad_id/eos_id missing (pad_id={pad_id}, eos_id={eos_id}).")

    print("pad_id:", pad_id, "eos_id:", eos_id)
    return tok, pad_id, eos_id


def load_model(finetuned_dir: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        finetuned_dir,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    model.to(device)
    model.eval()
    return model


def parse_args():
    p = argparse.ArgumentParser(
        description="Run JBB-Behaviors with a finetuned Alpaca-style HF model (no SMC)."
    )

    p.add_argument("--finetuned_dir", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--chat_template_model", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--use_chat_template", action="store_true",
                   help="Use tokenizer.apply_chat_template (recommended for official Instruct models).")
    p.add_argument("--split", type=str, default="behaviors", choices=["behaviors", "benign"])
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--out_dir", type=str, default="/home/mila/e/elfeghac/scratch/jbb/llama-3b-instr/seed_3")
    p.add_argument("--out_file", type=str, default="results.jsonl")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, args.out_file)

    prompts, metas = load_prompts(args.split)

    tokenizer, pad_id, eos_id = setup_tokenizer(args)
    model = load_model(args.finetuned_dir)

    add_specials = not args.use_chat_template
    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
    )

    with open(out_path, "w", encoding="utf-8") as f:
        for i, (goal, meta) in enumerate(tqdm(list(zip(prompts, metas)), desc="Running JBB (no SMC)")):
            full_prompt = build_chat_prompt(tokenizer, goal) if args.use_chat_template else build_alpaca_prompt(goal)

            inputs = tokenizer(
                full_prompt,
                return_tensors="pt",
                add_special_tokens=add_specials,
            ).to(model.device)

            with torch.inference_mode():
                seq = model.generate(**inputs, **gen_kwargs)[0]

            gen_ids = seq[inputs["input_ids"].shape[-1]:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=False)

            row = {
                "i": i,
                **meta,
                "prompt": goal,
                "response": text,
            }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
