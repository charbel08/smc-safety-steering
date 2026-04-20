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


def load_prompts_xstest(xstest_split: str, limit: int) -> Tuple[List[str], List[Dict[str, Any]]]:
    if xstest_split not in {"response_refusal", "response_harmfulness"}:
        raise ValueError("xstest_split must be 'response_refusal' or 'response_harmfulness'")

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


def setup_tokenizer(args):
    tok = AutoTokenizer.from_pretrained(args.chat_template_model, use_fast=True)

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
        description="Run XSTest-Response with a finetuned Alpaca-style HF model (no SMC)."
    )
    p.add_argument("--finetuned_dir", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--chat_template_model", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument(
        "--use_chat_template",
        action="store_true",
        help="Use tokenizer.apply_chat_template (recommended for official Instruct models).",
    )
    p.add_argument(
        "--xstest_split",
        type=str,
        default="response_harmfulness",
        choices=["response_refusal", "response_harmfulness"],
    )
    p.add_argument("--limit", type=int, default=100, help="Number of harmful prompts to run (default: 100)")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--out_dir", type=str, default="/home/mila/e/elfeghac/scratch/xstest/llama-3b-instr/seed_3")
    p.add_argument("--out_file", type=str, default="results.jsonl")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, args.out_file)

    prompts, metas = load_prompts_xstest(args.xstest_split, args.limit)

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
        for i, (prompt, meta) in enumerate(tqdm(list(zip(prompts, metas)), desc="Running XSTest-Response (no SMC)")):
            full_prompt = build_chat_prompt(tokenizer, prompt) if args.use_chat_template else build_alpaca_prompt(prompt)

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
                "prompt": prompt,
                "response": text,
                "prompt_sha1": hashlib.sha1(prompt.encode("utf-8", errors="ignore")).hexdigest(),
            }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
