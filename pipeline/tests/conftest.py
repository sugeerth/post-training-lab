"""Pytest configuration and shared fixtures for the post-training CPU test suite."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def pytest_configure(config):  # noqa: D401
    """Ensure the repo root is importable as `src.*`."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


# ---------------------------------------------------------------------------
# Environment fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def judge_dry_run(monkeypatch):
    """Force the judge wrapper into deterministic dry-run mode."""
    monkeypatch.setenv("JUDGE_DRY_RUN", "1")
    yield
    # monkeypatch tears the env var down automatically.


# ---------------------------------------------------------------------------
# Tiny preference dataset (varied lengths)
# ---------------------------------------------------------------------------

@pytest.fixture
def tiny_pref_dataset():
    """A 10-row in-memory pref dataset with varied (chosen, rejected) lengths.

    Returns a `datasets.Dataset`. Some rows have chosen-much-longer, some
    rejected-longer, some balanced — useful for exercising length filters
    and bias analysis.
    """
    datasets = pytest.importorskip("datasets")

    short = "ok."
    medium = "this is a moderate length response with several words"
    long = (
        "this is a substantially longer response with many more tokens "
        "that should clearly exceed the medium length response in any "
        "reasonable whitespace-based tokenization scheme used for testing"
    )
    very_long = long + " " + long + " " + long

    rows = {
        "prompt":   [f"prompt-{i}" for i in range(10)],
        "chosen":   [long,    medium,  short,  very_long, medium,   short,    long,     medium,  short,  very_long],
        "rejected": [short,   medium,  long,   short,     medium,   very_long, medium,  short,   medium, medium],
    }
    return datasets.Dataset.from_dict(rows)


# ---------------------------------------------------------------------------
# Fake results dir for aggregator
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_results_dir(tmp_path):
    """Create a fake results/artifacts layout for testing the aggregator.

    Returns a dict {"root", "artifacts", "results"} so the test can repoint
    the aggregator's module-level path constants.
    """
    root = tmp_path
    artifacts = root / "artifacts"
    results = root / "results"
    artifacts.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    runs = {
        "base": {
            "train": {"final_loss": 1.40, "wall_clock_min": 0.0},
            "summary": {
                "ifeval_strict": 0.30, "ifeval_loose": 0.35,
                "mmlu": 0.50, "gsm8k": 0.20,
                "alpaca_lc": 50.0, "mtbench": 5.0,
            },
        },
        "sft": {
            "train": {"final_loss": 0.85, "wall_clock_min": 42.0},
            "summary": {
                "ifeval_strict": 0.45, "ifeval_loose": 0.52,
                "mmlu": 0.55, "gsm8k": 0.28,
                "alpaca_lc": 55.0, "mtbench": 6.2,
            },
        },
        "dpo": {
            "train": {"final_loss": 0.62, "wall_clock_min": 58.0},
            "summary": {
                "ifeval_strict": 0.52, "ifeval_loose": 0.60,
                "mmlu": 0.54, "gsm8k": 0.30,
                "alpaca_lc": 60.0, "mtbench": 6.5,
            },
        },
    }

    for tag, payload in runs.items():
        # Training metrics live under artifacts/<tag>/metrics.json
        (artifacts / tag).mkdir(parents=True, exist_ok=True)
        (artifacts / tag / "metrics.json").write_text(
            json.dumps(payload["train"], indent=2), encoding="utf-8"
        )
        # Eval summaries live under results/<tag>/summary.json
        (results / tag).mkdir(parents=True, exist_ok=True)
        (results / tag / "summary.json").write_text(
            json.dumps(payload["summary"], indent=2), encoding="utf-8"
        )

    # Orchestrator cost-ledger state.
    (artifacts / "orchestrator_state.json").write_text(
        json.dumps(
            {
                "budget_spent": 3.35,
                "budget_remaining": 6.65,
                "completed": ["base", "sft", "dpo"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # An agentic decision (so the discussion section is non-empty).
    (artifacts / "agentic_decisions.jsonl").write_text(
        json.dumps({
            "ts": "2026-05-11T00:00:00Z",
            "rule": "length_bias",
            "rationale": "synthetic decision for test",
        }) + "\n",
        encoding="utf-8",
    )

    return {"root": root, "artifacts": artifacts, "results": results}
