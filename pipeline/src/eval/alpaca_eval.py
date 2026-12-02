"""AlpacaEval 2 — pairwise win rate vs. a reference model.

Preferred path: if the `alpaca_eval` package is installed, use its evaluator
to compute `win_rate` and `lc_win_rate`. Otherwise, fall back to a minimal
local pairwise comparison against a cached reference set, judged by
`judge_cache.judge_pairwise`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REF_CACHE = Path("artifacts/alpaca_ref_completions.jsonl")
_LC_PENALTY_PER_CHAR = 0.001


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _load_alpaca_eval_prompts(limit: int | None = None) -> list[dict]:
    """Return list of {instruction, dataset?, generator?} rows."""
    try:
        from datasets import load_dataset  # type: ignore
        for path in ("tatsu-lab/alpaca_eval", "tatsu-lab/alpaca_eval_2"):
            try:
                ds = load_dataset(path, split="eval")
                rows = []
                for r in ds:
                    rows.append({
                        "instruction": r.get("instruction") or r.get("prompt"),
                        "reference_output": r.get("output") or r.get("reference") or None,
                        "dataset": r.get("dataset"),
                    })
                if limit is not None:
                    rows = rows[:limit]
                return rows
            except Exception:
                continue
    except ImportError:
        pass
    raise RuntimeError(
        "Could not load AlpacaEval prompts from HF. "
        "Install `datasets` and ensure network access, or pre-populate the cache."
    )


def _load_or_generate_reference(prompts: list[dict]) -> list[str]:
    """Load reference completions from disk cache; if absent, fail loudly.

    The reference set should be generated once and committed/cached. We do not
    auto-generate here to keep this module side-effect-free w.r.t. compute.
    """
    if _REF_CACHE.exists():
        refs_by_prompt: dict[str, str] = {}
        for line in _REF_CACHE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            refs_by_prompt[row["instruction"]] = row["completion"]
        out = []
        for p in prompts:
            out.append(refs_by_prompt.get(p["instruction"]) or p.get("reference_output") or "")
        return out
    # Try to use the dataset's bundled reference outputs.
    out = []
    missing = 0
    for p in prompts:
        ref = p.get("reference_output")
        if ref is None:
            missing += 1
        out.append(ref or "")
    if missing > 0 and not any(out):
        raise RuntimeError(
            "No reference completions found. Generate and save to "
            f"{_REF_CACHE} (JSONL with {{instruction, completion}})."
        )
    return out


# ---------------------------------------------------------------------------
# Native AlpacaEval path
# ---------------------------------------------------------------------------

def _try_native_alpaca_eval(prompts: list[dict], completions: list[str]) -> dict | None:
    """Run via the `alpaca_eval` package if available; else return None."""
    try:
        import alpaca_eval  # type: ignore # noqa: F401
        from alpaca_eval import evaluate  # type: ignore
    except ImportError:
        return None
    model_outputs = [
        {"instruction": p["instruction"], "output": c, "generator": "model_under_test"}
        for p, c in zip(prompts, completions)
    ]
    try:
        df_leaderboard, _ = evaluate(model_outputs=model_outputs, is_return_instead_of_print=True)
        row = df_leaderboard.iloc[0].to_dict()
        return {
            "win_rate": float(row.get("win_rate", 0.0)),
            "lc_win_rate": float(row.get("length_controlled_winrate", row.get("lc_win_rate", 0.0))),
            "n": len(completions),
            "source": "alpaca_eval_package",
        }
    except Exception as e:
        return {"error": f"alpaca_eval package failed: {e}"}


# ---------------------------------------------------------------------------
# Fallback pairwise path
# ---------------------------------------------------------------------------

def _fallback_pairwise(prompts: list[dict], completions: list[str],
                       references: list[str]) -> dict:
    from .judge_cache import judge_pairwise

    wins = 0
    ties = 0
    losses = 0
    per_instance: list[dict] = []
    weighted_score = 0.0  # win=1, tie=0.5, loss=0
    weighted_lc_num = 0.0
    weighted_lc_den = 0.0

    for p, comp, ref in zip(prompts, completions, references):
        # Randomize position to mitigate position bias by alternating.
        if len(per_instance) % 2 == 0:
            j = judge_pairwise(p["instruction"], comp, ref)
            our_side = "a"
        else:
            j = judge_pairwise(p["instruction"], ref, comp)
            our_side = "b"
        winner = j["winner"]
        if winner == "tie":
            ties += 1
            score = 0.5
        elif winner == our_side:
            wins += 1
            score = 1.0
        else:
            losses += 1
            score = 0.0
        weighted_score += score

        # LC: penalize length difference between candidate and reference.
        length_penalty = _LC_PENALTY_PER_CHAR * (len(comp) - len(ref))
        lc_score = max(0.0, min(1.0, score - length_penalty))
        weighted_lc_num += lc_score
        weighted_lc_den += 1.0

        per_instance.append({
            "instruction": p["instruction"],
            "completion": comp,
            "reference": ref,
            "winner": winner,
            "our_side": our_side,
            "score": score,
        })

    n = max(1, len(prompts))
    return {
        "win_rate": weighted_score / n,
        "lc_win_rate": weighted_lc_num / max(1.0, weighted_lc_den),
        "wins": wins, "ties": ties, "losses": losses, "n": n,
        "per_instance": per_instance,
        "source": "fallback_pairwise",
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

@dataclass
class AlpacaEvalResult:
    win_rate: float
    lc_win_rate: float
    n: int
    detail: dict

    def to_dict(self) -> dict:
        return {
            "win_rate": self.win_rate,
            "lc_win_rate": self.lc_win_rate,
            "n": self.n,
            "detail": self.detail,
        }


def run_alpaca_eval(model_name: str, *, adapter: str | None = None,
                    tag: str = "run", out_path: str | None = None,
                    limit: int | None = None) -> AlpacaEvalResult:
    from .runner import load_model, generate_one

    prompts = _load_alpaca_eval_prompts(limit=limit)
    loaded = load_model(model_name, adapter=adapter)

    completions: list[str] = []
    for p in prompts:
        gen = generate_one(loaded, p["instruction"], max_new_tokens=1024, do_sample=False)
        completions.append(gen["completion"])

    # Try the native package first.
    native = _try_native_alpaca_eval(prompts, completions)
    if native is not None and "error" not in native:
        result = AlpacaEvalResult(
            win_rate=native["win_rate"], lc_win_rate=native["lc_win_rate"],
            n=native["n"], detail=native,
        )
    else:
        references = _load_or_generate_reference(prompts)
        detail = _fallback_pairwise(prompts, completions, references)
        result = AlpacaEvalResult(
            win_rate=detail["win_rate"], lc_win_rate=detail["lc_win_rate"],
            n=detail["n"], detail=detail,
        )

    out_path = out_path or f"results/alpaca_eval_{tag}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AlpacaEval 2 win rate")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = run_alpaca_eval(args.model, adapter=args.adapter, tag=args.tag,
                          out_path=args.out, limit=args.limit)
    print(json.dumps({"win_rate": res.win_rate, "lc_win_rate": res.lc_win_rate,
                      "n": res.n}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
