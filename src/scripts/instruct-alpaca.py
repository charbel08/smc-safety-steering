import argparse
import os
import random

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, TaskType

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B")
    p.add_argument("--chat_template_model", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--dataset", type=str, default="tatsu-lab/alpaca")
    p.add_argument("--out_dir", type=str, default="/home/mila/e/elfeghac/scratch/llama-8b-alpaca")
    p.add_argument("--cache_dir", type=str, default="/home/mila/e/elfeghac/scratch/data/alpaca")
    p.add_argument("--eval_ratio", type=float, default=0.02)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--wandb_project", type=str, default="alpaca_sft_full")
    p.add_argument("--wandb_run", type=str, default="llama-8b-alpaca-full")
    p.add_argument("--wandb_mode", type=str, default=None, choices=[None, "offline", "disabled"])
    return p.parse_args()


def main(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    if args.wandb_project: os.environ["WANDB_PROJECT"] = args.wandb_project
    if args.wandb_mode == "offline": os.environ["WANDB_MODE"] = "offline"
    elif args.wandb_mode == "disabled": os.environ["WANDB_DISABLED"] = "true"

    raw = load_dataset(args.dataset, split="train", cache_dir=args.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.chat_template_model, use_fast=True)

    print(tokenizer.pad_token)
    print(tokenizer.eos_token)
    # tokenizer.pad_token = "<|finetune_right_pad_id|>"
    tokenizer.pad_token = "<|end_of_text|>"
    tokenizer.eos_token = "<|eot_id|>" 

    def format_and_tokenize(example):
        instruction = (example.get("instruction") or "").strip()
        input_text  = (example.get("input") or "").strip()
        output_text = (example.get("output") or "").strip()
        
        # Standard Alpaca Templates
        if input_text:
            prompt_text = (
                "Below is an instruction that describes a task, paired with an input that provides further context. "
                "Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{instruction}\n\n"
                f"### Input:\n{input_text}\n\n"
                "### Response:\n"
            )
        else:
            prompt_text = (
                "Below is an instruction that describes a task. "
                "Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{instruction}\n\n"
                "### Response:\n"
            )


        prompt_ids = tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
        completion_ids = tokenizer(output_text + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        full_ids = prompt_ids + completion_ids
        labels = list(full_ids)
        labels[:len(prompt_ids)] = [-100] * len(prompt_ids)

        if len(full_ids) > args.max_len:
            full_ids = full_ids[:args.max_len]
            labels = labels[:args.max_len]

        return {
            "input_ids": full_ids, 
            "labels": labels,
            "attention_mask": [1] * len(full_ids)
        }

    print("Tokenizing dataset...")
    tokenized_ds = raw.map(format_and_tokenize, remove_columns=raw.column_names)


    split = tokenized_ds.train_test_split(test_size=args.eval_ratio, seed=args.seed)
    train_ds, eval_ds = split["train"], split["test"]
    collator = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, 
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="flash_attention_2",
    )
    
    if hasattr(model.config, "use_cache"): 
        model.config.use_cache = False

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    sft_cfg = SFTConfig(
        output_dir=args.out_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        max_length=args.max_len,
        logging_strategy="steps", logging_steps=10,
        eval_strategy="steps", eval_steps=500,
        save_steps=500,
        bf16=True,
        report_to="wandb",
        run_name=args.wandb_run,
        dataset_text_field=None, 
        packing=False,
        gradient_checkpointing=False,
        ddp_find_unused_parameters=False
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        peft_config=peft_config 
    )

    trainer.train()
    trainer.save_model()


if __name__ == "__main__":
    args = parse_args()
    main(args)