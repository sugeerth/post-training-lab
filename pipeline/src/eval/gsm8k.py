"""GSM8K — 5-shot CoT exact match.

Loads `openai/gsm8k` split `test`, builds 5-shot CoT prompts from the `train`
split, extracts a final numeric answer (prefers `\\boxed{...}`, else last
number in completion).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Few-shot exemplars (canonical 8-shot from "Chain-of-Thought Prompting"
# paper; we take 5 of them for 5-shot CoT).
# ---------------------------------------------------------------------------

_FIVE_SHOT: list[dict] = [
    {
        "question": "There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
        "answer": "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is \\boxed{6}.",
    },
    {
        "question": "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
        "answer": "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is \\boxed{5}.",
    },
    {
        "question": "Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
        "answer": "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is \\boxed{39}.",
    },
    {
        "question": "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
        "answer": "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is \\boxed{8}.",
    },
    {
        "question": "Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
        "answer": "Shawn started with 5 toys. He got 2 toys each from his mom and dad, so 2 * 2 = 4 more toys. Now he has 5 + 4 = 9. The answer is \\boxed{9}.",
    },
]


_BOXED_RE = re.compile(r"\\boxed\{\s*([^{}]+?)\s*\}")
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _build_prompt(question: str) -> str:
    blocks = []
    for ex in _FIVE_SHOT:
        blocks.append(f"Question: {ex['question']}\nAnswer: {ex['answer']}")
    blocks.append(f"Question: {question}\nAnswer:")
    return "\n\n".join(blocks)


def _normalize_num(s: str) -> str | None:
    s = s.replace(",", "").strip()
    s = s.rstrip(".")
    if not s:
        return None
    # Strip trailing units / words.
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    val = m.group(0)
    # Normalize "10.0" -> "10"
    try:
        f = float(val)
        if f.is_integer():
            return str(int(f))
        return str(f)
    except ValueError:
        return val


def extract_answer(text: str) -> str | None:
    """Extract final numeric answer from a model completion."""
    m = _BOXED_RE.search(text)
    if m:
        return _normalize_num(m.group(1))
    nums = _NUMBER_RE.findall(text)
    if nums:
        return _normalize_num(nums[-1])
    return None


def extract_gold(answer_field: str) -> str | None:
    """GSM8K gold answers end with `#### <number>`."""
    if "####" in answer_field:
        tail = answer_field.split("####")[-1].strip()
        return _normalize_num(tail)
    nums = _NUMBER_RE.findall(answer_field)
    return _normalize_num(nums[-1]) if nums else None


@dataclass
class GSM8KResult:
    exact_match: float
    n: int
    per_instance: list[dict]

    def to_dict(self) -> dict:
        return {"exact_match": self.exact_match, "n": self.n, "per_instance": self.per_instance}


def run_gsm8k(model_name: str, *, adapter: str | None = None,
              tag: str = "run", out_path: str | None = None,
              limit: int | None = None) -> GSM8KResult:
    from datasets import load_dataset  # type: ignore
    from .runner import load_model, generate_one

    ds = load_dataset("openai/gsm8k", "main", split="test")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    loaded = load_model(model_name, adapter=adapter)

    per_instance: list[dict] = []
    correct = 0
    for r in ds:
        prompt = _build_prompt(r["question"])
        gen = generate_one(loaded, prompt, max_new_tokens=512, do_sample=False,
                           use_chat_template=False)
        pred = extract_answer(gen["completion"])
        gold = extract_gold(r["answer"])
        ok = pred is not None and gold is not None and pred == gold
        if ok:
            correct += 1
        per_instance.append({
            "question": r["question"],
            "completion": gen["completion"],
            "pred": pred,
            "gold": gold,
            "correct": ok,
        })

    em = correct / max(1, len(per_instance))
    result = GSM8KResult(exact_match=em, n=len(per_instance), per_instance=per_instance)

    out_path = out_path or f"results/gsm8k_{tag}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GSM8K 5-shot CoT exact match")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--limit", type=int, default=None, help="Cap number of questions")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = run_gsm8k(args.model, adapter=args.adapter, tag=args.tag,
                    out_path=args.out, limit=args.limit)
    print(json.dumps({"exact_match": res.exact_match, "n": res.n}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
