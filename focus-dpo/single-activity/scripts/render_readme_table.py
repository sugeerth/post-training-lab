"""Render the eval results table into README.md by replacing the marker block."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "eval.json"
README = ROOT / "README.md"
START = "<!-- EVAL_TABLE_START -->"
END = "<!-- EVAL_TABLE_END -->"


def render(data: dict) -> str:
    n = data["n_eval"]
    ra = data["reward_accuracy"]
    wr = data["win_rate"]

    rows = [
        f"| Eval (n={n})                                              | Result |",
        "|-----------------------------------------------------------|--------|",
        f"| DPO implicit reward accuracy (chosen > rejected)          | **{ra['implicit_reward_accuracy']:.1%}** |",
        f"| DPO implicit reward margin (mean across pairs)            | **{ra['implicit_reward_mean_margin']:+.3f}** |",
        f"| Length-normalized logprob accuracy (chosen > rejected, per-token) | **{ra['length_normalized_logprob_accuracy']:.1%}** |",
    ]
    if wr.get("judged"):
        rows += [
            f"| LLM-as-judge win-rate vs base (excl. ties) | **{wr['win_rate_excl_ties']:.1%}** |",
            f"| LLM-as-judge win-rate vs base (incl. ties as 0.5) | **{wr['win_rate_incl_ties']:.1%}** |",
            f"| Wins / Ties / Losses                  | {wr['dpo_wins']} / {wr['ties']} / {wr['base_wins']} |",
        ]
    else:
        rows += [
            "| LLM-as-judge win-rate vs base | _not run — set `ANTHROPIC_API_KEY` and re-run `python -m src.eval`_ |",
        ]
    return "\n".join(rows)


def main() -> None:
    if not RESULTS.exists():
        print(f"Missing {RESULTS}. Run `python -m src.eval` first.")
        return
    data = json.loads(RESULTS.read_text())
    table = render(data)

    text = README.read_text()
    if START not in text or END not in text:
        print(f"Markers {START}/{END} not found in README.md")
        return
    pre, _, rest = text.partition(START)
    _, _, post = rest.partition(END)
    new = f"{pre}{START}\n{table}\n{END}{post}"
    README.write_text(new)
    print(f"Updated eval table in {README}")


if __name__ == "__main__":
    main()
