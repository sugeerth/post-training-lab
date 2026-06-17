"""Unit tests for src.utils.config (YAML load + env interp + CLI overrides)."""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from src.utils.config import load_config, merge_cli_overrides


def test_cli_override_nested_int(tmp_path: Path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(
        "foo:\n  bar: 1\n  baz: hello\n", encoding="utf-8"
    )
    cfg = load_config(str(cfg_path))
    assert cfg["foo"]["bar"] == 1

    args = argparse.Namespace(set=["foo.bar=42"])
    merged = merge_cli_overrides(cfg, args)
    assert merged["foo"]["bar"] == 42
    # unrelated key untouched
    assert merged["foo"]["baz"] == "hello"


def test_cli_override_creates_nested_path(tmp_path: Path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text("foo: {}\n", encoding="utf-8")
    cfg = load_config(str(cfg_path))

    args = argparse.Namespace(set=["foo.new.deep=3.14"])
    merged = merge_cli_overrides(cfg, args)
    assert merged["foo"]["new"]["deep"] == pytest.approx(3.14)


def test_cli_override_coerces_bool_and_none(tmp_path: Path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text("a: 1\n", encoding="utf-8")
    cfg = load_config(str(cfg_path))

    args = argparse.Namespace(set=["a=true", "b=null", "c=False"])
    merged = merge_cli_overrides(cfg, args)
    assert merged["a"] is True
    assert merged["b"] is None
    assert merged["c"] is False


def test_env_var_interpolation(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MY_VAR", "interp-value")
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text("key: ${MY_VAR}\nnested:\n  k: ${MY_VAR}\n", encoding="utf-8")
    cfg = load_config(str(cfg_path))
    assert cfg["key"] == "interp-value"
    assert cfg["nested"]["k"] == "interp-value"


def test_env_var_unset_becomes_empty(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("THIS_IS_NOT_SET", raising=False)
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text("k: ${THIS_IS_NOT_SET}\n", encoding="utf-8")
    cfg = load_config(str(cfg_path))
    assert cfg["k"] == ""


def test_empty_yaml_returns_empty_dict(tmp_path: Path):
    cfg_path = tmp_path / "empty.yaml"
    cfg_path.write_text("", encoding="utf-8")
    assert load_config(str(cfg_path)) == {}
