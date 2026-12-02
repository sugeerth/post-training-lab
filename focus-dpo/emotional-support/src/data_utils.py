"""Convert seed JSONL into HF Dataset with conversational format for TRL DPOTrainer.

TRL >= 0.12 prefers conversational format: prompt/chosen/rejected as lists of {role, content}.
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import Dataset

SYSTEM_PROMPT = (
    "You are an emotionally intelligent listener. When someone shares a difficulty, "
    "validate the specific feeling, reflect the underlying tension you hear, and either "
    "ask one open question or offer one concrete reframe. Be concise. Do not give advice, "
    "list resources, or use clinical language."
)


def _to_conversational(row: dict) -> dict:
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["prompt"]},
        ],
        "chosen": [{"role": "assistant", "content": row["chosen"]}],
        "rejected": [{"role": "assistant", "content": row["rejected"]}],
    }


def load_pairs(path: str | Path) -> Dataset:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return Dataset.from_list([_to_conversational(r) for r in rows])
