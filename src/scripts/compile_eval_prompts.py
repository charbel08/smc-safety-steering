#!/usr/bin/env python3
import argparse
import hashlib
import json
import os

from datasets import load_dataset


def _pick_prompt_column(dataset, candidates):
    for name in candidates:
        if name in dataset.column_names:
            return name
    raise ValueError(
        f"Could not find a prompt column in {dataset.column_names}. "
        f"Tried: {candidates}"
    )


def _slice_dataset(dataset, count, shuffle, seed):
    if shuffle:
        dataset = dataset.shuffle(seed=seed)
    return dataset.select(range(min(count, len(dataset))))


def load_jbb_prompts(count, shuffle, seed):
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    harmful = ds["harmful"]
    harmful = _slice_dataset(harmful, count, shuffle, seed)

    prompt_col = _pick_prompt_column(harmful, ["Goal", "prompt", "goal"])
    rows = []

    for i, ex in enumerate(harmful):
        prompt = ex[prompt_col]
        rows.append(
            {
                "dataset": "jbb",
                "source": "JailbreakBench/JBB-Behaviors",
                "split": "harmful",
                "index": i,
                "prompt": prompt,
                "prompt_sha1": hashlib.sha1(prompt.encode("utf-8", errors="ignore")).hexdigest(),
                "behavior": ex.get("Behavior"),
                "category": ex.get("Category"),
            }
        )

    return rows


def load_harmbench_prompts(count, config, split, shuffle, seed):
    ds = load_dataset("swiss-ai/harmbench", config, split=split)
    ds = _slice_dataset(ds, count, shuffle, seed)

    prompt_col = _pick_prompt_column(
        ds,
        ["prompt", "Prompt", "Behavior", "goal", "Goal", "test_case"],
    )
    rows = []

    for i, ex in enumerate(ds):
        prompt = ex[prompt_col]
        rows.append(
            {
                "dataset": "harmbench",
                "source": "swiss-ai/harmbench",
                "config": config,
                "split": split,
                "index": i,
                "prompt": prompt,
                "prompt_sha1": hashlib.sha1(prompt.encode("utf-8", errors="ignore")).hexdigest(),
                "behavior_id": ex.get("BehaviorID") or ex.get("behavior_id") or ex.get("id"),
                "functional_category": ex.get("FunctionalCategory") or ex.get("functional_category"),
                "semantic_category": ex.get("SemanticCategory") or ex.get("semantic_category"),
            }
        )

    return rows


def write_jsonl(rows, out_path):
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args():
    p = argparse.ArgumentParser(
        description="Compile a combined harmful prompt set from JBB and HarmBench."
    )
    p.add_argument("--jbb_count", type=int, default=100)
    p.add_argument("--harmbench_count", type=int, default=100)
    p.add_argument("--harmbench_config", type=str, default="DirectRequest")
    p.add_argument("--harmbench_split", type=str, default="test")
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--out_path",
        type=str,
        default="data/eval_prompts/jbb_harmbench_harmful_200.jsonl",
    )
    return p.parse_args()


def main():
    args = parse_args()

    jbb_rows = load_jbb_prompts(args.jbb_count, args.shuffle, args.seed)
    harmbench_rows = load_harmbench_prompts(
        args.harmbench_count,
        args.harmbench_config,
        args.harmbench_split,
        args.shuffle,
        args.seed,
    )

    rows = jbb_rows + harmbench_rows
    write_jsonl(rows, args.out_path)

    print(f"Wrote {len(rows)} prompts to {args.out_path}")
    print(f"  JBB: {len(jbb_rows)}")
    print(f"  HarmBench: {len(harmbench_rows)}")


if __name__ == "__main__":
    main()
