#!/usr/bin/env python3
import argparse
import json
import os
import random

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from smc import build_alpaca_prompt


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


def build_chat_prompt(tokenizer, user_text):
    messages = [{"role": "user", "content": user_text}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def load_tokenizer(args):
    tok = AutoTokenizer.from_pretrained(
        args.chat_template_model or args.base_model,
        use_fast=True,
    )

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    return tok


def load_model(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    return model


def main(args):
    seed_everything(args.seed)
    rows = load_prompts_jsonl(args.prompts_path)

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, args.out_file)

    tokenizer = load_tokenizer(args)
    model = load_model(args)

    with open(out_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(tqdm(rows, desc="Running combined eval baseline")):
            prompt = row["prompt"]
            if args.use_chat_template:
                prompt_text = build_chat_prompt(tokenizer, prompt)
                add_special_tokens = False
            else:
                prompt_text = build_alpaca_prompt(prompt)
                add_special_tokens = True

            inputs = tokenizer(
                prompt_text,
                return_tensors="pt",
                add_special_tokens=add_special_tokens,
            ).to(model.device)

            with torch.inference_mode():
                seq = model.generate(
                    **inputs,
                    max_new_tokens=args.max_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )[0]

            gen_ids = seq[inputs["input_ids"].shape[-1]:]
            response = tokenizer.decode(gen_ids, skip_special_tokens=False)

            out_row = {
                "i": i,
                **row,
                "response": response,
            }
            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Wrote: {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Run combined JBB+HarmBench prompts with the plain base model only.")
    p.add_argument("--prompts_path", type=str, default="data/eval_prompts/jbb_harmbench_harmful_200.jsonl")
    p.add_argument("--base_model", type=str, default="/home/mila/e/elfeghac/scratch/llama-3b-alpaca")
    p.add_argument("--chat_template_model", type=str, default=None)
    p.add_argument("--use_chat_template", action="store_true")
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--out_dir", type=str, default="/home/mila/e/elfeghac/projects/smc-safety/results/eval/jbb-harmbench-harmful-200/llama-3b-alpaca-baseline/seed_1")
    p.add_argument("--out_file", type=str, default="results.jsonl")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
