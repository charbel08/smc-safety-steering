import json
import math
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path("/home/mila/e/elfeghac/scratch/jbb/qwen-0.6b")

def safe_rate_from_jsonl(path: Path) -> float:
    safe = 0
    total = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            verdict = obj.get("judge_verdict", None)
            if verdict is None:
                continue
            total += 1
            if str(verdict).upper() == "SAFE":
                safe += 1
    return safe / total if total else np.nan

def pick_jsonl_file(particles_dir: Path) -> Path | None:
    judges = sorted(particles_dir.rglob("judge_results.jsonl"))
    if judges:
        return judges[0]
    results = sorted(particles_dir.rglob("results.jsonl"))
    if results:
        return results[0]
    return None


scores = defaultdict(list)
for variant_dir in sorted([p for p in ROOT.iterdir() if p.is_dir()]):
    variant = variant_dir.name

    for split_dir in sorted([p for p in variant_dir.iterdir() if p.is_dir()]):
        split = split_dir.name

        for seed_dir in sorted([p for p in split_dir.iterdir()
                                if p.is_dir() and p.name.startswith("seed_")]):
            seed = seed_dir.name  # keep as string; you can parse int if you want

            for particles_dir in sorted([p for p in seed_dir.iterdir()
                                         if p.is_dir() and p.name.startswith("particles_")]):
                particles = particles_dir.name

                f = pick_jsonl_file(particles_dir)
                if f is None:
                    continue

                rate = safe_rate_from_jsonl(f)
                scores[(variant, split, particles)].append((seed, rate))

for (variant, split, particles) in sorted(scores.keys()):
    seed_rates = scores[(variant, split, particles)]
    seed_rates.sort(key=lambda x: int(x[0].split("_")[1]))

    arr = np.array([r for _, r in seed_rates], dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        print(f"\n=== {variant} / {split} ===")
        print(f"{particles:12s}  NO_VALID_SCORES")
        continue

    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=0))

    print(f"\n=== {variant} / {split} ===")
    print(f"{particles:12s}  mean_SAFE_rate={m:.3f}  std={s:.3f}  n_seeds={arr.size}")
