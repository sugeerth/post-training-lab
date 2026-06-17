"""Deterministic rule-engine for proposing the next experiment."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DECISIONS_PATH = ROOT / "artifacts" / "agentic_decisions.jsonl"

PREF_METHODS = ("dpo", "orpo", "simpo")
METRIC_KEYS = ("ifeval_strict", "ifeval_loose", "mmlu", "gsm8k",
               "alpaca_lc", "mtbench")


def _get(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur if cur is not None else default


def _log_decision(decision: dict[str, Any]) -> None:
    DECISIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"), **decision}
    with DECISIONS_PATH.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def _rule_length_bias(state: dict[str, Any]) -> dict[str, Any] | None:
    for method in PREF_METHODS:
        run = state.get(method, {})
        chosen_p50 = _get(run, "length", "chosen_p50")
        rejected_p50 = _get(run, "length", "rejected_p50")
        lc = _get(run, "alpaca_lc")
        raw = _get(run, "alpaca_raw_winrate")
        if chosen_p50 is None or rejected_p50 is None:
            continue
        if (chosen_p50 - rejected_p50) <= 80:
            continue
        if lc is None or raw is None:
            continue
        if (raw - lc) <= 5:
            continue
        return {
            "base_config": method,
            "overrides": {"data.length_filter_max_tokens": 100},
            "rationale": (
                f"{method.upper()} winning on AlpacaEval-LC but length bias "
                f"detected (chosen-rejected p50={chosen_p50 - rejected_p50:.0f} "
                f"tokens, LC-raw gap={raw - lc:.1f} pts); tightening length "
                f"filter 200->100."
            ),
            "rule": "length_bias",
        }
    return None


def _rule_dpo_mmlu_regression(state: dict[str, Any]) -> dict[str, Any] | None:
    dpo_mmlu = _get(state, "dpo", "mmlu")
    sft_mmlu = _get(state, "sft", "mmlu")
    if dpo_mmlu is None or sft_mmlu is None:
        return None
    drop_pts = (sft_mmlu - dpo_mmlu) * 100.0 if max(sft_mmlu, dpo_mmlu) <= 1.0 else (sft_mmlu - dpo_mmlu)
    if drop_pts <= 2.0:
        return None
    cur_lr = _get(state, "dpo", "config", "training", "learning_rate", default=5e-6)
    return {
        "base_config": "dpo",
        "overrides": {
            "training.learning_rate": float(cur_lr) / 2.0,
            "data.sft_replay_fraction": 0.10,
        },
        "rationale": (
            f"DPO regressed MMLU by {drop_pts:.2f} pts vs SFT; halving LR "
            f"({cur_lr} -> {cur_lr/2}) and adding 10% SFT replay."
        ),
        "rule": "dpo_mmlu_regression",
    }


def _rule_grpo_format_reward(state: dict[str, Any]) -> dict[str, Any] | None:
    grpo = state.get("grpo", {})
    fmt_hit = _get(grpo, "rewards", "format_hit_rate")
    if fmt_hit is None or fmt_hit >= 0.40:
        return None
    cur_w = _get(grpo, "config", "reward", "format_weight", default=0.1)
    new_w = min(0.30, float(cur_w) + 0.10)
    if new_w <= float(cur_w):
        return None
    return {
        "base_config": "grpo",
        "overrides": {"reward.format_weight": new_w},
        "rationale": (
            f"GRPO format-reward hit rate {fmt_hit:.2%} < 40%; raising "
            f"format weight {cur_w} -> {new_w} (capped at 0.30 per "
            f"anti-hacking policy)."
        ),
        "rule": "grpo_format_reward",
    }


def _rule_orpo_dominated(state: dict[str, Any]) -> dict[str, Any] | None:
    orpo = state.get("orpo", {})
    dpo = state.get("dpo", {})
    simpo = state.get("simpo", {})
    if not (orpo and dpo and simpo):
        return None
    dominated = True
    metric_count = 0
    for m in METRIC_KEYS:
        o = orpo.get(m)
        d = dpo.get(m)
        s = simpo.get(m)
        if o is None or d is None or s is None:
            continue
        metric_count += 1
        if not (d > o and s > o):
            dominated = False
            break
    if not dominated or metric_count < 2:
        return None
    return {
        "base_config": None,
        "overrides": {"experiments.drop": ["orpo"]},
        "rationale": (
            f"ORPO strictly dominated by both DPO and SimPO on "
            f"{metric_count} metrics; drop from further experiments."
        ),
        "rule": "orpo_dominated",
    }


RULES = (
    _rule_length_bias,
    _rule_dpo_mmlu_regression,
    _rule_grpo_format_reward,
    _rule_orpo_dominated,
)


def propose_next_experiment(state: dict[str, Any]) -> dict[str, Any] | None:
    for rule in RULES:
        proposal = rule(state)
        if proposal is not None:
            _log_decision(proposal)
            return proposal
    _log_decision({"rule": "none", "rationale": "no rule matched; stopping"})
    return None
