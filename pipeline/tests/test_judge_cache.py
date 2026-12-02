"""Tests for src.eval.judge_cache with JUDGE_DRY_RUN=1."""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def isolated_cache(monkeypatch, tmp_path):
    """Point the judge cache directory at a fresh tmp path per test."""
    from src.eval import judge_cache

    monkeypatch.setattr(judge_cache, "_CACHE_DIR", Path(tmp_path) / "judge_cache")
    return tmp_path


def test_judge_pairwise_dry_run_returns_tie(judge_dry_run, isolated_cache):
    from src.eval.judge_cache import judge_pairwise

    res = judge_pairwise("What is 2+2?", "It is 4.", "It is four.")
    assert res["winner"] == "tie"
    assert res["cached"] is False
    assert "raw" in res


def test_judge_pairwise_second_call_is_cached(judge_dry_run, isolated_cache):
    from src.eval.judge_cache import judge_pairwise

    args = ("What is 2+2?", "It is 4.", "It is four.")
    first = judge_pairwise(*args)
    second = judge_pairwise(*args)

    assert first["cached"] is False
    assert second["cached"] is True
    assert second["winner"] == first["winner"] == "tie"


def test_judge_score_dry_run_returns_int(judge_dry_run, isolated_cache):
    from src.eval.judge_cache import judge_score

    score = judge_score("Explain DPO.", "DPO is a method that ...")
    assert isinstance(score, int)
    assert 1 <= score <= 10


def test_judge_score_caches_result(judge_dry_run, isolated_cache):
    from src.eval.judge_cache import judge_score

    # Run twice with same args — second call should hit the on-disk cache.
    s1 = judge_score("Explain DPO.", "answer")
    s2 = judge_score("Explain DPO.", "answer")
    assert s1 == s2
