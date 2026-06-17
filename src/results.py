"""Aggregate per-run JSONs into results/REPORT.md."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
STATE_PATH = ARTIFACTS / "orchestrator_state.json"
DECISIONS_PATH = ARTIFACTS / "agentic_decisions.jsonl"

CANONICAL_ORDER = ["base", "sft", "rft", "dpo", "orpo", "simpo", "grpo"]

COLUMNS = [
    ("ifeval_strict", "IFEval(strict)"),
    ("ifeval_loose", "IFEval(loose)"),
    ("mmlu", "MMLU"),
    ("gsm8k", "GSM8K"),
    ("alpaca_lc", "AlpacaEval-2-LC"),
    ("mtbench", "MT-Bench"),
    ("train_loss_final", "train_loss_final"),
    ("wall_clock_min", "wall_clock_min"),
]


def _safe_json(path: Path) -> dict[str, Any]:
    try:
        if not path.exists():
            return {}
        return json.loads(path.read_text())
    except Exception:
        return {}


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        if v != v:  # NaN
            return "—"
        return f"{v:.3f}"
    return str(v)


def _pull(d: dict[str, Any], *paths: tuple[str, ...]) -> Any:
    for path in paths:
        cur: Any = d
        ok = True
        for k in path:
            if not isinstance(cur, dict) or k not in cur:
                ok = False
                break
            cur = cur[k]
        if ok and cur is not None:
            return cur
    return None


def _collect_run(tag: str) -> dict[str, Any]:
    train = _safe_json(ARTIFACTS / tag / "metrics.json")
    eval_dir = RESULTS / tag
    eval_files: dict[str, dict[str, Any]] = {}
    if eval_dir.exists():
        for jf in sorted(eval_dir.glob("*.json")):
            eval_files[jf.stem] = _safe_json(jf)
    summary = eval_files.get("summary", {})

    row: dict[str, Any] = {"tag": tag}
    row["ifeval_strict"] = _pull(
        eval_files, ("ifeval", "strict_acc"), ("ifeval", "strict")
    ) or _pull(summary, ("ifeval_strict",))
    row["ifeval_loose"] = _pull(
        eval_files, ("ifeval", "loose_acc"), ("ifeval", "loose")
    ) or _pull(summary, ("ifeval_loose",))
    row["mmlu"] = _pull(eval_files, ("mmlu", "acc")) or _pull(summary, ("mmlu",))
    row["gsm8k"] = _pull(eval_files, ("gsm8k", "acc")) or _pull(summary, ("gsm8k",))
    row["alpaca_lc"] = _pull(
        eval_files,
        ("alpaca_eval", "lc_winrate"),
        ("alpaca_eval", "length_controlled_winrate"),
    ) or _pull(summary, ("alpaca_lc",))
    row["mtbench"] = _pull(
        eval_files, ("mtbench", "score"), ("mt_bench", "score")
    ) or _pull(summary, ("mtbench",))
    final_loss = None
    losses = train.get("loss_history") or train.get("losses")
    if isinstance(losses, list) and losses:
        final_loss = losses[-1]
    row["train_loss_final"] = train.get("final_loss") or final_loss
    row["wall_clock_min"] = train.get("wall_clock_min") or train.get(
        "wall_clock_minutes"
    )
    return row


def _discover_tags() -> list[str]:
    tags: set[str] = set()
    if ARTIFACTS.exists():
        for d in ARTIFACTS.iterdir():
            if d.is_dir() and (d / "metrics.json").exists():
                tags.add(d.name)
    if RESULTS.exists():
        for d in RESULTS.iterdir():
            if d.is_dir() and any(d.glob("*.json")):
                tags.add(d.name)
    return sorted(tags)


def _ordered_tags(tags: list[str]) -> list[str]:
    canon = [t for t in CANONICAL_ORDER if t in tags]
    agentic = sorted(t for t in tags if t.startswith("agentic_"))
    rest = sorted(t for t in tags
                  if t not in canon and not t.startswith("agentic_"))
    return canon + rest + agentic


def _render_table(rows: list[dict[str, Any]]) -> str:
    headers = ["run"] + [c[1] for c in COLUMNS]
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        cells = [row["tag"]] + [_fmt(row.get(c[0])) for c in COLUMNS]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _render_decisions() -> str:
    if not DECISIONS_PATH.exists():
        return "_No agentic decisions logged._"
    lines = []
    for raw in DECISIONS_PATH.read_text().splitlines():
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        rule = rec.get("rule", "?")
        rationale = rec.get("rationale", "")
        ts = rec.get("ts", "")
        lines.append(f"- `{ts}` **{rule}** — {rationale}")
    return "\n".join(lines) if lines else "_No agentic decisions logged._"


def _render_cost_ledger() -> str:
    state = _safe_json(STATE_PATH)
    if not state:
        return "_No orchestrator state found._"
    spent = state.get("budget_spent", 0.0)
    remaining = state.get("budget_remaining", 0.0)
    completed = state.get("completed", [])
    out = [
        f"- Budget spent: ${spent:.2f}",
        f"- Budget remaining: ${remaining:.2f}",
        f"- Phases completed: {completed}",
    ]
    return "\n".join(out)


def build_report(out_path: Path) -> None:
    tags = _ordered_tags(_discover_tags())
    rows = [_collect_run(t) for t in tags] if tags else []
    table = _render_table(rows) if rows else "_No runs found._"
    decisions = _render_decisions()
    ledger = _render_cost_ledger()
    body = (
        "# Post-Training Report\n\n"
        "## Results table\n\n"
        f"{table}\n\n"
        "## Ablation discussion\n\n"
        f"{decisions}\n\n"
        "## Cost ledger\n\n"
        f"{ledger}\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(body)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/REPORT.md")
    args = p.parse_args()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    build_report(out_path)
    print(f"[results] wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
