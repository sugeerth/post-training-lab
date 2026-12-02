"""Run the full eval battery (or a quick subset).

CLI:
    python -m src.eval.run_all --model <path-or-name> [--adapter <peft-path>] \\
        --tag <run_name> [--quick]

Writes one JSON per benchmark into `results/<tag>/`.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Callable


def _safe(name: str, fn: Callable[[], dict]) -> dict:
    """Run a benchmark, capturing any exception into the result blob."""
    try:
        return {"status": "ok", "result": fn()}
    except Exception as e:
        return {
            "status": "error",
            "name": name,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


def run_all(model: str, *, adapter: str | None, tag: str, quick: bool) -> dict:
    from . import ifeval, mmlu, gsm8k, mtbench, alpaca_eval

    out_dir = Path("results") / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {"tag": tag, "model": model, "adapter": adapter, "quick": quick}

    # ----- IFEval -----
    def _ifeval():
        res = ifeval.run_ifeval(
            model, adapter=adapter, mini=quick, tag=tag,
            out_path=str(out_dir / "ifeval.json"),
        )
        return {"prompt_level_strict_acc": res.prompt_level_strict_acc, "n": res.n}

    summary["ifeval"] = _safe("ifeval", _ifeval)

    # ----- MMLU -----
    def _mmlu():
        res = mmlu.run_mmlu(
            model, adapter=adapter, tag=tag,
            out_path=str(out_dir / "mmlu.json"),
            subset_total=100 if quick else None,
        )
        return {"macro_avg": res.macro_avg}

    summary["mmlu"] = _safe("mmlu", _mmlu)

    # ----- GSM8K -----
    def _gsm8k():
        res = gsm8k.run_gsm8k(
            model, adapter=adapter, tag=tag,
            out_path=str(out_dir / "gsm8k.json"),
            limit=100 if quick else None,
        )
        return {"exact_match": res.exact_match, "n": res.n}

    summary["gsm8k"] = _safe("gsm8k", _gsm8k)

    if not quick:
        # ----- MT-Bench -----
        def _mtbench():
            res = mtbench.run_mtbench(
                model, adapter=adapter, tag=tag,
                out_path=str(out_dir / "mtbench.json"),
            )
            return {"avg_score": res.avg_score, "avg_lc_score": res.avg_lc_score, "n": res.n}

        summary["mtbench"] = _safe("mtbench", _mtbench)

        # ----- AlpacaEval -----
        def _alpaca():
            res = alpaca_eval.run_alpaca_eval(
                model, adapter=adapter, tag=tag,
                out_path=str(out_dir / "alpaca_eval.json"),
            )
            return {"win_rate": res.win_rate, "lc_win_rate": res.lc_win_rate, "n": res.n}

        summary["alpaca_eval"] = _safe("alpaca_eval", _alpaca)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the full eval battery")
    ap.add_argument("--model", required=True, help="HF model id or local path")
    ap.add_argument("--adapter", default=None, help="Optional PEFT adapter path")
    ap.add_argument("--tag", required=True, help="Run name; outputs go to results/<tag>/")
    ap.add_argument("--quick", action="store_true",
                    help="Run a cheap subset: IFEval-mini + MMLU 100q + GSM8K 100q")
    args = ap.parse_args(argv)

    summary = run_all(args.model, adapter=args.adapter, tag=args.tag, quick=args.quick)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
