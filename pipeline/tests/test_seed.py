"""Tests for src.utils.seed.set_global_seed."""
from __future__ import annotations

import numpy as np
import pytest


def test_set_global_seed_is_reproducible():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from src.utils.seed import set_global_seed

    set_global_seed(123)
    a = np.random.rand(8)

    set_global_seed(123)
    b = np.random.rand(8)

    assert np.allclose(a, b)


def test_set_global_seed_different_values_differ():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from src.utils.seed import set_global_seed

    set_global_seed(1)
    a = np.random.rand(8)
    set_global_seed(2)
    b = np.random.rand(8)
    assert not np.allclose(a, b)


def test_set_global_seed_seeds_python_random():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import random

    from src.utils.seed import set_global_seed

    set_global_seed(7)
    a = [random.random() for _ in range(5)]
    set_global_seed(7)
    b = [random.random() for _ in range(5)]
    assert a == b
