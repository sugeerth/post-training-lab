"""Split seed_pairs.jsonl into train/eval, stratified by category, deterministic."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "data" / "seed_pairs.jsonl"
TRAIN = ROOT / "data" / "train.jsonl"
EVAL = ROOT / "data" / "eval.jsonl"

EVAL_PER_CATEGORY = 2  # ~20 eval pairs across categories
RNG_SEED = 7


def main() -> None:
    rows = [json.loads(line) for line in SEED.read_text().splitlines() if line.strip()]
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r.get("category", "misc")].append(r)

    rng = random.Random(RNG_SEED)
    train, evalset = [], []
    for cat, items in by_cat.items():
        rng.shuffle(items)
        evalset.extend(items[:EVAL_PER_CATEGORY])
        train.extend(items[EVAL_PER_CATEGORY:])

    rng.shuffle(train)
    rng.shuffle(evalset)

    TRAIN.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train) + "\n")
    EVAL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in evalset) + "\n")

    print(f"Total: {len(rows)}  Train: {len(train)}  Eval: {len(evalset)}")
    print(f"Categories: {sorted(by_cat.keys())}")


if __name__ == "__main__":
    main()
