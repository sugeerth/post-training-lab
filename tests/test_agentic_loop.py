"""Tests for src.agentic.loop.propose_next_experiment — one canned state per rule."""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolated_decisions(monkeypatch, tmp_path):
    """Redirect the decision-log path so tests don't litter artifacts/."""
    import src.agentic.loop as loop_mod

    monkeypatch.setattr(
        loop_mod, "DECISIONS_PATH", Path(tmp_path) / "agentic_decisions.jsonl"
    )
    yield


def test_rule_length_bias_fires():
    from src.agentic.loop import propose_next_experiment

    state = {
        "dpo": {
            "length": {"chosen_p50": 220, "rejected_p50": 110},  # delta = 110 > 80
            "alpaca_lc": 50.0,
            "alpaca_raw_winrate": 60.0,                          # gap = 10 > 5
        }
    }
    prop = propose_next_experiment(state)
    assert prop is not None
    assert prop["rule"] == "length_bias"
    assert prop["base_config"] == "dpo"
    assert "length" in prop["rationale"].lower()
    assert prop["overrides"]["data.length_filter_max_tokens"] == 100


def test_rule_dpo_mmlu_regression_fires():
    from src.agentic.loop import propose_next_experiment

    # SFT mmlu 0.60, DPO mmlu 0.55 -> 5pt drop.
    state = {
        "sft": {"mmlu": 0.60},
        "dpo": {
            "mmlu": 0.55,
            "config": {"training": {"learning_rate": 5e-6}},
        },
    }
    prop = propose_next_experiment(state)
    assert prop is not None
    assert prop["rule"] == "dpo_mmlu_regression"
    assert "regressed mmlu" in prop["rationale"].lower()
    assert prop["overrides"]["training.learning_rate"] == pytest.approx(2.5e-6)
    assert prop["overrides"]["data.sft_replay_fraction"] == pytest.approx(0.10)


def test_rule_grpo_format_reward_fires():
    from src.agentic.loop import propose_next_experiment

    state = {
        "grpo": {
            "rewards": {"format_hit_rate": 0.20},               # < 0.40
            "config": {"reward": {"format_weight": 0.10}},
        }
    }
    prop = propose_next_experiment(state)
    assert prop is not None
    assert prop["rule"] == "grpo_format_reward"
    assert "format" in prop["rationale"].lower()
    assert prop["overrides"]["reward.format_weight"] == pytest.approx(0.20)


def test_rule_orpo_dominated_fires():
    from src.agentic.loop import propose_next_experiment

    # DPO and SimPO each beat ORPO on at least 2 metrics; no earlier rule fires.
    state = {
        "orpo": {"ifeval_strict": 0.40, "mmlu": 0.50, "gsm8k": 0.30},
        "dpo":  {"ifeval_strict": 0.50, "mmlu": 0.55, "gsm8k": 0.32},
        "simpo":{"ifeval_strict": 0.45, "mmlu": 0.52, "gsm8k": 0.31},
    }
    prop = propose_next_experiment(state)
    assert prop is not None
    assert prop["rule"] == "orpo_dominated"
    assert "dominated" in prop["rationale"].lower()
    assert prop["overrides"]["experiments.drop"] == ["orpo"]


def test_no_rule_fires_returns_none():
    from src.agentic.loop import propose_next_experiment

    # Empty / benign state: no rule should match.
    prop = propose_next_experiment({})
    assert prop is None
