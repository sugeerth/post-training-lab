"""Tests for src.data.pref_mix.load_pref (with HF download monkeypatched)."""
from __future__ import annotations

import pytest


def _canned_dataset():
    """Build a small canned Dataset shaped like the post-map output."""
    datasets = pytest.importorskip("datasets")
    long = " ".join(["w"] * 400)   # 400 whitespace tokens
    medium = " ".join(["w"] * 50)
    short = "short answer"

    rows = {
        "prompt":   [f"p{i}" for i in range(6)],
        "chosen":   [short,   medium,  long,    short,  medium, ""],
        "rejected": [medium,  short,   short,   long,   medium, "ok"],
    }
    return datasets.Dataset.from_dict(rows)


def test_load_pref_length_filter_drops_far_apart(monkeypatch):
    pytest.importorskip("datasets")
    from src.data import pref_mix

    canned = _canned_dataset()

    # Replace the ultrafeedback loader with one that ignores tokenizer and
    # returns our canned dataset directly.
    monkeypatch.setitem(pref_mix._LOADERS, "ultrafeedback", lambda _tok: canned)

    cfg = {"mix": "ultrafeedback", "seed": 0, "tokenizer": None}
    ds = pref_mix.load_pref(cfg, length_filter=True)

    # Empty rows are dropped first; then |chosen - rejected| > 200 are dropped.
    # In canned data row indexes (by char-len since tokenizer=None uses split):
    #   0: |2 - 50|   = 48     -> keep
    #   1: |50 - 2|   = 48     -> keep
    #   2: |400 - 2|  = 398    -> drop (length)
    #   3: |2 - 400|  = 398    -> drop (length)
    #   4: |50 - 50|  = 0      -> keep
    #   5: empty chosen        -> drop (nonempty)
    assert len(ds) == 3
    # All surviving rows must have both fields non-empty.
    for ex in ds:
        assert ex["chosen"].strip()
        assert ex["rejected"].strip()


def test_load_pref_without_length_filter_keeps_more(monkeypatch):
    pytest.importorskip("datasets")
    from src.data import pref_mix

    canned = _canned_dataset()
    monkeypatch.setitem(pref_mix._LOADERS, "ultrafeedback", lambda _tok: canned)

    cfg = {"mix": "ultrafeedback", "seed": 0, "tokenizer": None}
    ds = pref_mix.load_pref(cfg, length_filter=False)

    # Only the empty-chosen row is dropped by the non-empty filter.
    assert len(ds) == 5


def test_load_pref_unknown_mix_raises(monkeypatch):
    pytest.importorskip("datasets")
    from src.data import pref_mix

    cfg = {"mix": "definitely-not-a-real-mix", "seed": 0, "tokenizer": None}
    with pytest.raises(ValueError):
        pref_mix.load_pref(cfg, length_filter=False)


@pytest.mark.skip(reason="requires network — kept for manual invocation")
def test_load_pref_real_capybara_head():
    """Real HF load — exercises the actual capybara loader. Manual only."""
    from src.data import pref_mix  # noqa: F401

    cfg = {"mix": "capybara", "seed": 0, "tokenizer": None}
    ds = pref_mix.load_pref(cfg, length_filter=False)
    assert len(ds) > 0
