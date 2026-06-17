"""Tests for src.data.length_bias.analyze_length_bias."""
from __future__ import annotations

from pathlib import Path

import pytest


def _toy_ds():
    """A small list-of-dicts dataset with known length deltas (whitespace tok)."""
    return [
        # delta = +6
        {"chosen": "a b c d e f g h", "rejected": "x y"},
        # delta = +4
        {"chosen": "a b c d e f", "rejected": "x y"},
        # delta = 0
        {"chosen": "a b c", "rejected": "x y z"},
        # delta = -3
        {"chosen": "a b", "rejected": "v w x y z"},
        # delta = +2
        {"chosen": "a b c d", "rejected": "x y"},
    ]


def test_analyze_length_bias_basic_stats(tmp_path: Path):
    from src.data.length_bias import analyze_length_bias

    out = tmp_path / "lb"
    stats = analyze_length_bias(_toy_ds(), tokenizer=None, out_path=str(out))

    # n is exact
    assert stats["n"] == 5
    # deltas were [+6, +4, 0, -3, +2] -> mean = 1.8
    assert stats["mean"] == pytest.approx(1.8, abs=1e-9)
    # median of sorted [-3, 0, 2, 4, 6] = 2
    assert stats["median"] == pytest.approx(2.0, abs=1e-9)
    # fraction chosen-longer: 3/5
    assert stats["frac_chosen_longer"] == pytest.approx(0.6, abs=1e-9)
    # mean chosen length (whitespace) = (8+6+3+2+4)/5 = 4.6
    assert stats["mean_chosen_len"] == pytest.approx(4.6, abs=1e-9)
    # JSON file written
    assert (out.with_suffix(".json").exists() or
            Path(str(out) + ".json").exists())


def test_analyze_length_bias_empty_dataset(tmp_path: Path):
    from src.data.length_bias import analyze_length_bias

    out = tmp_path / "lb_empty"
    stats = analyze_length_bias([], tokenizer=None, out_path=str(out))
    assert stats["n"] == 0
    assert stats["mean"] == 0.0
    assert stats["frac_chosen_longer"] == 0.0


def test_analyze_length_bias_on_fixture(tiny_pref_dataset, tmp_path: Path):
    from src.data.length_bias import analyze_length_bias

    out = tmp_path / "lb_fixture"
    stats = analyze_length_bias(tiny_pref_dataset, tokenizer=None, out_path=str(out))
    assert stats["n"] == 10
    # fraction must be a valid probability
    assert 0.0 <= stats["frac_chosen_longer"] <= 1.0
    # mean lens are non-negative
    assert stats["mean_chosen_len"] >= 0
    assert stats["mean_rejected_len"] >= 0
