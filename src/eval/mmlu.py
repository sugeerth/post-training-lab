"""MMLU — 5-shot, all 57 subjects, logprob ranking over A/B/C/D."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise ImportError("mmlu requires `torch`.") from e

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
except ImportError as e:  # pragma: no cover
    raise ImportError("mmlu requires `transformers==4.46.3`.") from e


MMLU_SUBJECTS = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_medicine",
    "college_physics", "computer_security", "conceptual_physics", "econometrics",
    "electrical_engineering", "elementary_mathematics", "formal_logic",
    "global_facts", "high_school_biology", "high_school_chemistry",
    "high_school_computer_science", "high_school_european_history",
    "high_school_geography", "high_school_government_and_politics",
    "high_school_macroeconomics", "high_school_mathematics",
    "high_school_microeconomics", "high_school_physics", "high_school_psychology",
    "high_school_statistics", "high_school_us_history", "high_school_world_history",
    "human_aging", "human_sexuality", "international_law", "jurisprudence",
    "logical_fallacies", "machine_learning", "management", "marketing",
    "medical_genetics", "miscellaneous", "moral_disputes", "moral_scenarios",
    "nutrition", "philosophy", "prehistory", "professional_accounting",
    "professional_law", "professional_medicine", "professional_psychology",
    "public_relations", "security_studies", "sociology", "us_foreign_policy",
    "virology", "world_religions",
]

LETTERS = ["A", "B", "C", "D"]


def _format_example(question: str, choices: list[str], answer: int | None = None) -> str:
    s = f"Question: {question}\n"
    for i, c in enumerate(choices):
        s += f"{LETTERS[i]}. {c}\n"
    s += "Answer:"
    if answer is not None:
        s += f" {LETTERS[answer]}"
    return s


def _build_prompt(question: str, choices: list[str], few_shot: list[dict]) -> str:
    blocks = []
    for ex in few_shot:
        blocks.append(_format_example(ex["question"], ex["choices"], ex["answer"]))
    blocks.append(_format_example(question, choices))
    return "\n\n".join(blocks)


def _letter_token_ids(tokenizer) -> list[int]:
    """Resolve the token id for each of ' A', ' B', ' C', ' D' (leading space)."""
    ids = []
    for letter in LETTERS:
        # Prefer the variant that includes a leading space (matches "Answer:").
        toks = tokenizer.encode(f" {letter}", add_special_tokens=False)
        if not toks:
            toks = tokenizer.encode(letter, add_special_tokens=False)
        ids.append(toks[-1])
    return ids


@dataclass
class MMLUResult:
    macro_avg: float
    per_subject: dict[str, dict]

    def to_dict(self) -> dict:
        return {"macro_avg": self.macro_avg, "per_subject": self.per_subject}


def _load_subject(subject: str, *, n_question_cap: int | None = None):
    """Return (dev_examples, test_examples) for a subject."""
    from datasets import load_dataset  # type: ignore

    dev = load_dataset("cais/mmlu", subject, split="dev")
    test = load_dataset("cais/mmlu", subject, split="test")

    def _conv(r):
        return {"question": r["question"], "choices": list(r["choices"]), "answer": int(r["answer"])}

    dev_ex = [_conv(r) for r in dev][:5]
    test_ex = [_conv(r) for r in test]
    if n_question_cap is not None:
        test_ex = test_ex[:n_question_cap]
    return dev_ex, test_ex


def run_mmlu(model_name: str, *, adapter: str | None = None,
             out_path: str | None = None, tag: str = "run",
             subset_total: int | None = None) -> MMLUResult:
    """Run MMLU 5-shot.

    Args:
        subset_total: If set, cap total questions across subjects to ~this many
            (used by --quick mode).
    """
    from .runner import load_model  # local import

    loaded = load_model(model_name, adapter=adapter)
    model = loaded.model
    tokenizer = loaded.tokenizer
    device = loaded.device
    letter_ids = _letter_token_ids(tokenizer)

    # Per-subject quota for quick mode.
    per_subject_cap = None
    if subset_total is not None:
        per_subject_cap = max(1, subset_total // len(MMLU_SUBJECTS))

    per_subject: dict[str, dict] = {}
    accs: list[float] = []

    for subject in MMLU_SUBJECTS:
        try:
            dev_ex, test_ex = _load_subject(subject, n_question_cap=per_subject_cap)
        except Exception as e:
            per_subject[subject] = {"acc": None, "n": 0, "error": str(e)}
            continue

        correct = 0
        for q in test_ex:
            prompt = _build_prompt(q["question"], q["choices"], dev_ex)
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = model(**inputs).logits[0, -1, :]
            letter_logits = torch.tensor([logits[i].item() for i in letter_ids])
            pred = int(letter_logits.argmax().item())
            if pred == q["answer"]:
                correct += 1
        acc = correct / max(1, len(test_ex))
        per_subject[subject] = {"acc": acc, "n": len(test_ex)}
        accs.append(acc)

    macro = sum(accs) / max(1, len(accs))
    result = MMLUResult(macro_avg=macro, per_subject=per_subject)

    out_path = out_path or f"results/mmlu_{tag}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MMLU 5-shot logprob eval")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--subset-total", type=int, default=None,
                    help="Approx total questions across subjects (quick mode).")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = run_mmlu(args.model, adapter=args.adapter, tag=args.tag,
                   out_path=args.out, subset_total=args.subset_total)
    print(json.dumps({"macro_avg": res.macro_avg}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
