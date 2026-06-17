"""Build a small high-quality reasoning + agentic SFT dataset.

Sources (all already cached locally):
  - openai/gsm8k       : grade-school math with chain-of-thought
  - meta-math/MetaMathQA: synthetic CoT math expansions
  - princeton-nlp/SWE-bench_Lite: real GitHub issue->patch traces (use train slice)

We format every example as a chat with a system prompt that primes the model
for explicit chain-of-thought followed by a final answer block. This matches
the recipe used by recent reasoning-distillation work (R1-style traces).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from datasets import load_dataset

random.seed(0)

OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(parents=True, exist_ok=True)

SYS_REASON = (
    "You are a careful reasoner. Think step by step inside <think>...</think>, "
    "then give the final answer after </think>. Keep the final answer crisp."
)

SYS_AGENT = (
    "You are a coding agent. Read the issue, locate the relevant files, "
    "and produce a unified diff patch. Reason briefly inside <think>...</think>, "
    "then output the patch in a ```diff fenced block."
)


def fmt_chat(system: str, user: str, assistant: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def build_gsm8k(n: int) -> list[dict]:
    ds = load_dataset("openai/gsm8k", "main", split="train")
    out = []
    idxs = random.sample(range(len(ds)), min(n, len(ds)))
    for i in idxs:
        ex = ds[i]
        q = ex["question"].strip()
        # gsm8k answers are formatted "<reasoning>\n#### <number>"
        ans_full = ex["answer"]
        if "####" in ans_full:
            reasoning, final = ans_full.rsplit("####", 1)
            reasoning = reasoning.strip()
            final = final.strip()
        else:
            reasoning, final = ans_full.strip(), ""
        assistant = f"<think>\n{reasoning}\n</think>\nFinal answer: {final}"
        out.append(fmt_chat(SYS_REASON, q, assistant))
    return out


def build_metamath(n: int) -> list[dict]:
    ds = load_dataset("meta-math/MetaMathQA", split="train")
    out = []
    idxs = random.sample(range(len(ds)), min(n, len(ds)))
    for i in idxs:
        ex = ds[i]
        q = ex["query"].strip()
        a = ex["response"].strip()
        # MetaMath responses end with "The answer is: X"
        m = re.search(r"The answer is:\s*(.+?)\s*$", a)
        final = m.group(1) if m else ""
        reasoning = a if not m else a[: m.start()].strip()
        assistant = f"<think>\n{reasoning}\n</think>\nFinal answer: {final}"
        out.append(fmt_chat(SYS_REASON, q, assistant))
    return out


def build_swe(n: int) -> list[dict]:
    """Use SWE-bench TRAIN split (19k examples) as agentic SFT traces.

    We deliberately do NOT use SWE-bench_Lite (300 instances) here because that
    is reserved for our held-out proxy evaluation. Using train ensures zero
    contamination with the eval set.
    """
    ds = load_dataset("princeton-nlp/SWE-bench", split="train")
    out = []
    idxs = random.sample(range(len(ds)), min(n, len(ds)))
    for i in idxs:
        ex = ds[i]
        problem = ex["problem_statement"].strip()
        if len(problem) > 4000:
            problem = problem[:4000] + "\n... (truncated)"
        gold_patch = ex["patch"].strip()
        if len(gold_patch) > 3000:
            gold_patch = gold_patch[:3000] + "\n... (truncated)"
        files = re.findall(r"^(?:---|\+\+\+) [ab]/(.+)$", gold_patch, re.MULTILINE)
        files = sorted(set(files))[:8]
        reasoning = (
            f"Repo: {ex['repo']}\n"
            f"Likely files to edit: {', '.join(files) if files else 'unclear from problem alone'}.\n"
            "I will produce a minimal patch that addresses the failure described."
        )
        assistant = f"<think>\n{reasoning}\n</think>\n```diff\n{gold_patch}\n```"
        user = f"Repo: {ex['repo']}\n\nIssue:\n{problem}"
        out.append(fmt_chat(SYS_AGENT, user, assistant))
    return out


def main():
    parts = []
    parts += build_gsm8k(1500)
    parts += build_metamath(1500)
    parts += build_swe(150)  # SWE-bench Lite has only 300 total
    random.shuffle(parts)

    train = parts[: int(0.97 * len(parts))]
    val = parts[int(0.97 * len(parts)) :]

    with open(OUT / "train.jsonl", "w") as f:
        for ex in train:
            f.write(json.dumps(ex) + "\n")
    with open(OUT / "val.jsonl", "w") as f:
        for ex in val:
            f.write(json.dumps(ex) + "\n")

    print(f"train={len(train)}  val={len(val)}  wrote -> {OUT}")
    # Print a couple of samples for sanity.
    for ex in train[:2]:
        print("---")
        print(ex["messages"][0]["content"][:80])
        print("USER:", ex["messages"][1]["content"][:160])
        print("ASSISTANT:", ex["messages"][2]["content"][:240])


if __name__ == "__main__":
    main()
