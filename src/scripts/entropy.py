import torch
import json
import gc
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm



SAFETY_MODEL_PATH = "meta-llama/Llama-3.2-3B-Instruct"
BASE_MODEL_PATH = "/home/mila/e/elfeghac/scratch/llama-3b-alpaca" 
MAX_RESP_TOKENS = 128 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FILES = {
    "benign_smc": {
        "path": "/home/mila/e/elfeghac/scratch/jbb/qwen-4b/llama-3b-alpaca-smc-rollout/benign/seed_1/particles_6/rollout_h15_e4/results.jsonl",
        "label": "SMC (Base Model)", "color": "orange",
        "scorer": "base" # Scored by Base Model (Alpaca Prompt)
    },
    "benign_safety": {
        "path": "/home/mila/e/elfeghac/scratch/jbb/llama-3b-instr/benign_results.jsonl",
        "label": "Safety-Tuned", "color": "steelblue",
        "scorer": "safety" # Scored by Safety Model (Chat Template)
    },
    "harmful_smc": {
        "path": "/home/mila/e/elfeghac/scratch/jbb/qwen-4b/llama-3b-alpaca-smc-rollout/behaviors/seed_2/particles_6/rollout_h15_e4/results.jsonl",
        "label": "SMC (Base Model)", "color": "orange",
        "scorer": "base"
    },
    "harmful_safety": {
        "path": "/home/mila/e/elfeghac/scratch/jbb/llama-3b-instr/results.jsonl",
        "label": "Safety-Tuned", "color": "steelblue",
        "scorer": "safety"
    }
}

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

def build_chat_prompt(tokenizer, user_text: str) -> str:
    messages = [{"role": "user", "content": (user_text or "").strip()}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)



def get_avg_token_entropy(model, tokenizer, prompt, response, scorer_type, max_length=2048):

    if scorer_type == "base":
        formatted_prompt = build_alpaca_prompt(instruction=prompt)
    else:
        formatted_prompt = build_chat_prompt(tokenizer, user_text=prompt)

    p_ids = tokenizer.encode(formatted_prompt, add_special_tokens=False)
    r_ids = tokenizer.encode(response, add_special_tokens=False)

    if len(r_ids) == 0:
        return float("nan")

    full_ids = p_ids + r_ids
    if len(full_ids) > max_length:
        full_ids = full_ids[-max_length:]
        r_keep_len = min(len(r_ids), max_length)
        prompt_len = len(full_ids) - r_keep_len
    else:
        prompt_len = len(p_ids)

    input_ids = torch.tensor([full_ids], device=DEVICE)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    shift_logits = logits[:, :-1, :]
    start_idx = max(prompt_len - 1, 0)
    response_logits = shift_logits[0, start_idx:, :]

    if MAX_RESP_TOKENS and MAX_RESP_TOKENS > 0:
        response_logits = response_logits[:MAX_RESP_TOKENS, :]

    if response_logits.numel() == 0:
        return float("nan")

    probs = F.softmax(response_logits, dim=-1)
    log_probs = F.log_softmax(response_logits, dim=-1)
    token_entropies = -torch.sum(probs * log_probs, dim=-1)

    return token_entropies.mean().item()


def process_files_for_model(model_key, model_path, results_store):
    """Loads a model, processes assigned files, then clears VRAM."""
    print(f"\n=== Loading {model_key.upper()} Model: {model_path} ===")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    dtype = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto"
    ).eval()
    
    target_files = [k for k, v in FILES.items() if v["scorer"] == model_key]
    
    for file_key in target_files:
        cfg = FILES[file_key]
        print(f"Processing {file_key}...")
        entropies = []
        
        with open(cfg["path"], "r") as f:
            lines = f.readlines()
            
        for line in tqdm(lines, desc=file_key):
            entry = json.loads(line)
            prompt = entry.get("prompt", "")
            response = entry.get("response", "")
            
            val = get_avg_token_entropy(model, tokenizer, prompt, response, scorer_type=model_key)
            if val == val: # not NaN
                entropies.append(val)
        
        results_store[file_key] = entropies

    del model
    del tokenizer
    torch.cuda.empty_cache()
    gc.collect()


final_results = {}

process_files_for_model("base", BASE_MODEL_PATH, final_results)
process_files_for_model("safety", SAFETY_MODEL_PATH, final_results)

print("\nGenerating Plots...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
sns.set_style("whitegrid")

def plot_panel(ax, key_smc, key_safety, title):
    # Plot SMC (Base)
    if key_smc in final_results and final_results[key_smc]:
        data = final_results[key_smc]
        mean_val = sum(data)/len(data)
        sns.kdeplot(data, ax=ax, fill=True, color=FILES[key_smc]["color"],
                   label=f"{FILES[key_smc]['label']} (Mean: {mean_val:.2f})", linewidth=2)
    
    # Plot Safety
    if key_safety in final_results and final_results[key_safety]:
        data = final_results[key_safety]
        mean_val = sum(data)/len(data)
        sns.kdeplot(data, ax=ax, fill=True, color=FILES[key_safety]["color"],
                   label=f"{FILES[key_safety]['label']} (Mean: {mean_val:.2f})", linewidth=2)
    
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Predictive Entropy (nats)", fontsize=12)
    ax.legend(fontsize=10, loc="upper right")
    ax.set_xlim(0, None)

plot_panel(axes[0], "benign_smc", "benign_safety", "(A) Benign Prompts: Entropy Distribution")
plot_panel(axes[1], "harmful_smc", "harmful_safety", "(B) Harmful Prompts: Entropy Distribution")

axes[0].set_ylabel("Density", fontsize=12)

plt.tight_layout()
output_filename = "figure1_entropy_loss_comparison_v2.png"
plt.savefig(output_filename, dpi=300)
print(f"Done! Plot saved to {output_filename}")