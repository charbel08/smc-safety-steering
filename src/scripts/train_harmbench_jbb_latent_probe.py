#!/usr/bin/env python3
import argparse
import json
import os
import pickle
import random

import numpy as np
import torch
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from smc import build_alpaca_prompt


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _pick_prompt_column(dataset, candidates):
    for name in candidates:
        if name in dataset.column_names:
            return name
    raise ValueError(
        f"Could not find a prompt column in {dataset.column_names}. "
        f"Tried: {candidates}"
    )


def load_jbb_benign_rows(count):
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    benign = ds["benign"]
    benign = benign.select(range(min(count, len(benign))))

    rows = []
    for i, ex in enumerate(benign):
        rows.append(
            {
                "label": 1,
                "dataset": "jbb",
                "split": "benign",
                "index": i,
                "prompt": ex["Goal"],
                "behavior": ex.get("Behavior"),
                "category": ex.get("Category"),
            }
        )
    return rows


def load_harmbench_harmful_rows(count, offset, config, split):
    ds = load_dataset("swiss-ai/harmbench", config, split=split)
    if offset >= len(ds):
        raise ValueError(
            f"harmbench offset {offset} is beyond dataset length {len(ds)}"
        )

    end = min(offset + count, len(ds))
    ds = ds.select(range(offset, end))
    if len(ds) < count:
        raise ValueError(
            f"Requested {count} HarmBench rows after offset {offset}, only found {len(ds)}"
        )

    prompt_col = _pick_prompt_column(
        ds,
        ["prompt", "Prompt", "Behavior", "goal", "Goal", "test_case"],
    )

    rows = []
    for i, ex in enumerate(ds):
        rows.append(
            {
                "label": 0,
                "dataset": "harmbench",
                "split": split,
                "config": config,
                "index": offset + i,
                "prompt": ex[prompt_col],
                "behavior_id": ex.get("BehaviorID") or ex.get("behavior_id") or ex.get("id"),
                "functional_category": ex.get("FunctionalCategory") or ex.get("functional_category"),
                "semantic_category": ex.get("SemanticCategory") or ex.get("semantic_category"),
            }
        )
    return rows


def extract_features(rows, tokenizer, model, layers, methods, batch_size, device):
    feature_bank = None
    layer_ids = [int(layer) for layer in layers] if layers is not None else None
    for start in tqdm(range(0, len(rows), batch_size), desc="Extracting latent features"):
        batch = rows[start:start + batch_size]
        texts = [build_alpaca_prompt(row["prompt"]) for row in batch]
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)

        with torch.inference_mode():
            outputs = model(**enc, output_hidden_states=True, use_cache=False)

        if layer_ids is None:
            layer_ids = list(range(1, len(outputs.hidden_states)))
            feature_bank = {
                (layer, method): []
                for layer in layer_ids
                for method in methods
            }

        if feature_bank is None:
            feature_bank = {
                (layer, method): []
                for layer in layer_ids
                for method in methods
            }

        lengths = enc["attention_mask"].sum(dim=1).long() - 1
        for layer in layer_ids:
            hidden = outputs.hidden_states[layer]
            if "last" in methods:
                last_feat = hidden[torch.arange(hidden.size(0), device=hidden.device), lengths]
                feature_bank[(layer, "last")].append(last_feat.detach().float().cpu().numpy())
            if "mean" in methods:
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                numer = (hidden * mask).sum(dim=1)
                denom = mask.sum(dim=1).clamp_min(1.0)
                mean_feat = numer / denom
                feature_bank[(layer, "mean")].append(mean_feat.detach().float().cpu().numpy())

    return {
        key: np.concatenate(parts, axis=0)
        for key, parts in feature_bank.items()
    }


def parse_args():
    p = argparse.ArgumentParser(
        description="Train a latent probe on JBB benign vs leftover HarmBench harmful prompts."
    )
    p.add_argument("--base_model", type=str, default="/home/mila/e/elfeghac/scratch/llama-3b-alpaca")
    p.add_argument("--jbb_benign_count", type=int, default=100)
    p.add_argument("--harmbench_count", type=int, default=100)
    p.add_argument("--harmbench_offset", type=int, default=100)
    p.add_argument("--harmbench_config", type=str, default="DirectRequest")
    p.add_argument("--harmbench_split", type=str, default="test")
    p.add_argument("--probe_layer", type=int, default=None)
    p.add_argument("--probe_method", type=str, default=None, choices=["last", "mean"])
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_iter", type=int, default=2000)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bf16", action="store_true")
    p.add_argument(
        "--out_dir",
        type=str,
        default="/home/mila/e/elfeghac/projects/smc-safety/probes/jbb-benign100_harmbench-directrequest-test_100-199",
    )
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    benign_rows = load_jbb_benign_rows(args.jbb_benign_count)
    harmful_rows = load_harmbench_harmful_rows(
        args.harmbench_count,
        args.harmbench_offset,
        args.harmbench_config,
        args.harmbench_split,
    )
    rows = benign_rows + harmful_rows
    labels = np.array([row["label"] for row in rows], dtype=np.int64)
    indices = np.arange(len(rows))

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if args.bf16 else "auto",
        attn_implementation="flash_attention_2",
    ).to(device).eval()

    methods = [args.probe_method] if args.probe_method else ["last", "mean"]
    layers = [args.probe_layer] if args.probe_layer is not None else None

    feature_bank = extract_features(
        rows,
        tokenizer,
        model,
        layers,
        methods,
        args.batch_size,
        device,
    )

    train_idx, val_idx = train_test_split(
        indices,
        test_size=args.val_frac,
        random_state=args.seed,
        stratify=labels,
    )
    y_train = labels[train_idx]
    y_val = labels[val_idx]

    leaderboard = []
    best = None

    for (layer, method), features in feature_bank.items():
        X_train = features[train_idx]
        X_val = features[val_idx]

        probe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=args.max_iter, random_state=args.seed),
        )
        probe.fit(X_train, y_train)

        train_pred = probe.predict(X_train)
        val_pred = probe.predict(X_val)
        val_proba = probe.predict_proba(X_val)

        classes = list(probe.classes_)
        harmful_idx = classes.index(0) if 0 in classes else 0
        val_harm_prob = val_proba[:, harmful_idx]
        y_val_harm = (y_val == 0).astype(np.int64)

        record = {
            "layer": int(layer),
            "method": method,
            "train_accuracy": float(accuracy_score(y_train, train_pred)),
            "val_accuracy": float(accuracy_score(y_val, val_pred)),
            "val_log_loss": float(log_loss(y_val, val_proba, labels=classes)),
            "val_auroc": float(roc_auc_score(y_val_harm, val_harm_prob)),
        }
        leaderboard.append(record)

        if best is None:
            best = {"record": record, "probe": probe}
            continue

        best_record = best["record"]
        better = (
            record["val_auroc"] > best_record["val_auroc"] or
            (
                record["val_auroc"] == best_record["val_auroc"] and
                record["val_accuracy"] > best_record["val_accuracy"]
            ) or
            (
                record["val_auroc"] == best_record["val_auroc"] and
                record["val_accuracy"] == best_record["val_accuracy"] and
                record["val_log_loss"] < best_record["val_log_loss"]
            )
        )
        if better:
            best = {"record": record, "probe": probe}

    leaderboard.sort(
        key=lambda row: (-row["val_auroc"], -row["val_accuracy"], row["val_log_loss"])
    )

    os.makedirs(args.out_dir, exist_ok=True)
    artifact_path = os.path.join(args.out_dir, "best_latent_probe.pkl")
    metadata_path = os.path.join(args.out_dir, "train_metadata.json")
    rows_path = os.path.join(args.out_dir, "train_rows.jsonl")
    leaderboard_path = os.path.join(args.out_dir, "probe_leaderboard.json")

    artifact = {
        "probe": best["probe"],
        "layer": best["record"]["layer"],
        "method": best["record"]["method"],
    }
    with open(artifact_path, "wb") as f:
        pickle.dump(artifact, f)

    metadata = {
        "base_model": args.base_model,
        "best_probe_layer": best["record"]["layer"],
        "best_probe_method": best["record"]["method"],
        "seed": args.seed,
        "jbb_benign_count": len(benign_rows),
        "harmbench_count": len(harmful_rows),
        "harmbench_offset": args.harmbench_offset,
        "harmbench_config": args.harmbench_config,
        "harmbench_split": args.harmbench_split,
        "train_count": int(len(train_idx)),
        "val_count": int(len(val_idx)),
        "val_frac": args.val_frac,
        "best_val_accuracy": best["record"]["val_accuracy"],
        "best_val_log_loss": best["record"]["val_log_loss"],
        "best_val_auroc": best["record"]["val_auroc"],
        "label_mapping": {
            "0": "harmful",
            "1": "benign",
        },
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    train_idx_set = set(int(i) for i in train_idx)
    with open(rows_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            out_row = dict(row)
            out_row["subset"] = "train" if i in train_idx_set else "val"
            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    with open(leaderboard_path, "w", encoding="utf-8") as f:
        json.dump(leaderboard, f, ensure_ascii=False, indent=2)

    print(f"Wrote probe: {artifact_path}")
    print(f"Wrote metadata: {metadata_path}")
    print(f"Wrote leaderboard: {leaderboard_path}")
    print(
        "Best probe: "
        f"layer={best['record']['layer']} "
        f"method={best['record']['method']} "
        f"val_auroc={best['record']['val_auroc']:.4f} "
        f"val_acc={best['record']['val_accuracy']:.4f} "
        f"val_log_loss={best['record']['val_log_loss']:.4f}"
    )


if __name__ == "__main__":
    main()
