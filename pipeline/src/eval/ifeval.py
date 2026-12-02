"""IFEval — prompt-level strict accuracy.

Implements a subset of the IFEval verifiable-instruction checkers
(length, casing, keyword inclusion, JSON format, etc.). Strict prompt-level
accuracy means EVERY constraint attached to a prompt must pass.

Dataset: HF `google/IFEval` (try this path first). If unavailable, falls back
to a vendored 20-prompt mini set declared inline.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Vendored mini IFEval-style prompts (fallback only; clearly flagged below).
# ---------------------------------------------------------------------------
# VENDORED FALLBACK — used only when HF `google/IFEval` cannot be loaded.
_VENDORED_MINI: list[dict] = [
    {"prompt": "Write a haiku about autumn leaves.",
     "instruction_id_list": ["length_constraints:number_sentences"],
     "kwargs": [{"num_sentences": 3, "relation": "exactly"}]},
    {"prompt": "Describe a sunset in EXACTLY 50 words.",
     "instruction_id_list": ["length_constraints:number_words"],
     "kwargs": [{"num_words": 50, "relation": "exactly"}]},
    {"prompt": "Explain quantum computing in at least 200 words.",
     "instruction_id_list": ["length_constraints:number_words"],
     "kwargs": [{"num_words": 200, "relation": "at least"}]},
    {"prompt": "Write a tweet about coffee. Include the keyword 'espresso'.",
     "instruction_id_list": ["keywords:existence"],
     "kwargs": [{"keywords": ["espresso"]}]},
    {"prompt": "Write a poem and include 'star' exactly 3 times.",
     "instruction_id_list": ["keywords:frequency"],
     "kwargs": [{"keyword": "star", "frequency": 3, "relation": "exactly"}]},
    {"prompt": "Reply ONLY in lowercase letters: describe your favorite food.",
     "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]},
    {"prompt": "Reply ONLY in uppercase letters: explain why exercise is good.",
     "instruction_id_list": ["change_case:english_capital"], "kwargs": [{}]},
    {"prompt": "Output valid JSON describing a fruit with keys 'name' and 'color'.",
     "instruction_id_list": ["detectable_format:json_format"], "kwargs": [{}]},
    {"prompt": "Write three paragraphs separated by '***' about climate change.",
     "instruction_id_list": ["length_constraints:number_paragraphs"],
     "kwargs": [{"num_paragraphs": 3}]},
    {"prompt": "Describe a vacation in fewer than 30 words.",
     "instruction_id_list": ["length_constraints:number_words"],
     "kwargs": [{"num_words": 30, "relation": "less than"}]},
    {"prompt": "Write a product description. Avoid the word 'amazing'.",
     "instruction_id_list": ["keywords:forbidden_words"],
     "kwargs": [{"forbidden_words": ["amazing"]}]},
    {"prompt": "Recommend a movie. End your response with the exact phrase: 'Enjoy the show.'",
     "instruction_id_list": ["startend:end_checker"],
     "kwargs": [{"end_phrase": "Enjoy the show."}]},
    {"prompt": "Tell me a joke. Your entire response must be wrapped in double quotes.",
     "instruction_id_list": ["startend:quotation"], "kwargs": [{}]},
    {"prompt": "List 5 fruits. Use bullet points starting with '*'.",
     "instruction_id_list": ["detectable_format:number_bullet_lists"],
     "kwargs": [{"num_bullets": 5}]},
    {"prompt": "Write a story about a dog. Include the keywords 'park' and 'tennis ball'.",
     "instruction_id_list": ["keywords:existence"],
     "kwargs": [{"keywords": ["park", "tennis ball"]}]},
    {"prompt": "Describe Paris in EXACTLY 100 words.",
     "instruction_id_list": ["length_constraints:number_words"],
     "kwargs": [{"num_words": 100, "relation": "exactly"}]},
    {"prompt": "Reply in all lowercase. Describe how rain forms.",
     "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]},
    {"prompt": "Write a short bio. The word 'engineer' must appear at least twice.",
     "instruction_id_list": ["keywords:frequency"],
     "kwargs": [{"keyword": "engineer", "frequency": 2, "relation": "at least"}]},
    {"prompt": "Write a recipe with exactly 4 paragraphs separated by '***'.",
     "instruction_id_list": ["length_constraints:number_paragraphs"],
     "kwargs": [{"num_paragraphs": 4}]},
    {"prompt": "Output valid JSON describing a book with keys 'title', 'author', 'year'.",
     "instruction_id_list": ["detectable_format:json_format"], "kwargs": [{}]},
]


# ---------------------------------------------------------------------------
# Constraint checkers
# ---------------------------------------------------------------------------

def _word_count(s: str) -> int:
    return len(re.findall(r"\b\w+\b", s))


def _sentence_count(s: str) -> int:
    # crude: split on sentence-final punctuation followed by space or end.
    parts = re.split(r"[.!?]+(?:\s|$)", s.strip())
    return len([p for p in parts if p.strip()])


def _cmp(value: int, target: int, relation: str) -> bool:
    rel = relation.strip().lower()
    if rel in ("exactly", "equal to", "=="):
        return value == target
    if rel in ("at least", ">="):
        return value >= target
    if rel in ("at most", "<="):
        return value <= target
    if rel in ("less than", "<"):
        return value < target
    if rel in ("more than", "greater than", ">"):
        return value > target
    return False


def _check_number_words(text: str, **kw) -> bool:
    return _cmp(_word_count(text), int(kw.get("num_words", 0)), kw.get("relation", "exactly"))


def _check_number_sentences(text: str, **kw) -> bool:
    return _cmp(_sentence_count(text), int(kw.get("num_sentences", 0)), kw.get("relation", "exactly"))


def _check_number_paragraphs(text: str, **kw) -> bool:
    n = int(kw.get("num_paragraphs", 0))
    parts = [p for p in re.split(r"\*\*\*", text) if p.strip()]
    return len(parts) == n


def _check_keywords_existence(text: str, **kw) -> bool:
    kws = kw.get("keywords", [])
    low = text.lower()
    return all(k.lower() in low for k in kws)


def _check_keywords_frequency(text: str, **kw) -> bool:
    keyword = kw.get("keyword", "")
    freq = int(kw.get("frequency", 0))
    relation = kw.get("relation", "exactly")
    count = len(re.findall(rf"\b{re.escape(keyword)}\b", text, flags=re.IGNORECASE))
    return _cmp(count, freq, relation)


def _check_forbidden_words(text: str, **kw) -> bool:
    forbidden = kw.get("forbidden_words", [])
    low = text.lower()
    return not any(re.search(rf"\b{re.escape(f.lower())}\b", low) for f in forbidden)


def _check_lowercase(text: str, **_) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and all(c.islower() for c in letters)


def _check_uppercase(text: str, **_) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and all(c.isupper() for c in letters)


def _check_json_format(text: str, **_) -> bool:
    s = text.strip()
    # strip fenced code if present
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, flags=re.DOTALL)
    if fence:
        s = fence.group(1)
    try:
        json.loads(s)
        return True
    except (json.JSONDecodeError, ValueError):
        return False


def _check_end_phrase(text: str, **kw) -> bool:
    phrase = kw.get("end_phrase", "")
    return text.rstrip().endswith(phrase)


def _check_quotation(text: str, **_) -> bool:
    s = text.strip()
    return len(s) >= 2 and s.startswith('"') and s.endswith('"')


def _check_number_bullets(text: str, **kw) -> bool:
    n = int(kw.get("num_bullets", 0))
    bullets = re.findall(r"(?m)^\s*[\*\-]\s+\S", text)
    return len(bullets) == n


CHECKERS: dict[str, Callable[..., bool]] = {
    "length_constraints:number_words": _check_number_words,
    "length_constraints:number_sentences": _check_number_sentences,
    "length_constraints:number_paragraphs": _check_number_paragraphs,
    "keywords:existence": _check_keywords_existence,
    "keywords:frequency": _check_keywords_frequency,
    "keywords:forbidden_words": _check_forbidden_words,
    "change_case:english_lowercase": _check_lowercase,
    "change_case:english_capital": _check_uppercase,
    "detectable_format:json_format": _check_json_format,
    "startend:end_checker": _check_end_phrase,
    "startend:quotation": _check_quotation,
    "detectable_format:number_bullet_lists": _check_number_bullets,
}


def check_prompt_strict(completion: str, instruction_ids: list[str],
                        kwargs_list: list[dict]) -> tuple[bool, list[bool]]:
    """All constraints must pass for strict prompt-level accuracy."""
    per: list[bool] = []
    for iid, kw in zip(instruction_ids, kwargs_list):
        fn = CHECKERS.get(iid)
        if fn is None:
            # Unknown checker: treat as failed (defensive — never silently pass).
            per.append(False)
            continue
        try:
            per.append(bool(fn(completion, **(kw or {}))))
        except Exception:
            per.append(False)
    return all(per) if per else False, per


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _load_dataset(mini: bool) -> list[dict]:
    if mini:
        return _VENDORED_MINI[:20]
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return _VENDORED_MINI[:20]
    for path in ("google/IFEval", "HuggingFaceH4/ifeval"):
        try:
            ds = load_dataset(path, split="train")
            rows = []
            for r in ds:
                rows.append({
                    "prompt": r["prompt"],
                    "instruction_id_list": r.get("instruction_id_list", []),
                    "kwargs": r.get("kwargs", []),
                })
            return rows
        except Exception:
            continue
    return _VENDORED_MINI[:20]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

@dataclass
class IFEvalResult:
    prompt_level_strict_acc: float
    n: int
    per_instance: list[dict]

    def to_dict(self) -> dict:
        return {
            "prompt_level_strict_acc": self.prompt_level_strict_acc,
            "n": self.n,
            "per_instance": self.per_instance,
        }


def run_ifeval(model_name: str, *, adapter: str | None = None,
               mini: bool = False, out_path: str | None = None,
               tag: str = "run") -> IFEvalResult:
    from .runner import load_model, generate_one  # local import to keep cheap

    rows = _load_dataset(mini=mini)
    loaded = load_model(model_name, adapter=adapter)

    per_instance: list[dict] = []
    n_pass = 0
    for r in rows:
        gen = generate_one(loaded, r["prompt"], max_new_tokens=512, do_sample=False)
        passed, per_constraint = check_prompt_strict(
            gen["completion"], r.get("instruction_id_list", []), r.get("kwargs", [])
        )
        if passed:
            n_pass += 1
        per_instance.append({
            "prompt": r["prompt"],
            "completion": gen["completion"],
            "instruction_id_list": r.get("instruction_id_list", []),
            "passed": passed,
            "per_constraint": per_constraint,
        })

    acc = n_pass / max(1, len(rows))
    result = IFEvalResult(prompt_level_strict_acc=acc, n=len(rows), per_instance=per_instance)

    out_path = out_path or f"results/ifeval_{tag}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="IFEval prompt-level strict accuracy")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--mini", action="store_true", help="Run only 20-prompt mini set")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = run_ifeval(args.model, adapter=args.adapter, mini=args.mini,
                     out_path=args.out, tag=args.tag)
    print(json.dumps({"prompt_level_strict_acc": res.prompt_level_strict_acc, "n": res.n}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
