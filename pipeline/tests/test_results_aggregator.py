"""Tests for src.results — REPORT.md aggregator."""
from __future__ import annotations

import re

import pytest


def test_report_contains_runs_and_cost_ledger(tmp_results_dir, monkeypatch):
    import src.results as results_mod

    monkeypatch.setattr(results_mod, "ARTIFACTS", tmp_results_dir["artifacts"])
    monkeypatch.setattr(results_mod, "RESULTS", tmp_results_dir["results"])
    monkeypatch.setattr(
        results_mod, "STATE_PATH",
        tmp_results_dir["artifacts"] / "orchestrator_state.json",
    )
    monkeypatch.setattr(
        results_mod, "DECISIONS_PATH",
        tmp_results_dir["artifacts"] / "agentic_decisions.jsonl",
    )

    out_path = tmp_results_dir["results"] / "REPORT.md"
    results_mod.build_report(out_path)

    assert out_path.exists()
    body = out_path.read_text(encoding="utf-8")

    # Title + section headers
    assert body.startswith("# Post-Training Report")
    assert "## Results table" in body
    assert "## Cost ledger" in body
    assert "## Ablation discussion" in body

    # One markdown-table row per run.
    assert re.search(r"^\|\s*base\b", body, flags=re.MULTILINE)
    assert re.search(r"^\|\s*sft\b",  body, flags=re.MULTILINE)
    assert re.search(r"^\|\s*dpo\b",  body, flags=re.MULTILINE)

    # Cost ledger section shows spend numbers from orchestrator_state.json.
    assert "Budget spent" in body
    assert "Budget remaining" in body

    # Table header includes the canonical metric columns.
    assert "IFEval(strict)" in body
    assert "GSM8K" in body
    assert "MMLU" in body


def test_report_is_well_formed_markdown_table(tmp_results_dir, monkeypatch):
    """The results table must have a header, a separator row, and data rows."""
    import src.results as results_mod

    monkeypatch.setattr(results_mod, "ARTIFACTS", tmp_results_dir["artifacts"])
    monkeypatch.setattr(results_mod, "RESULTS", tmp_results_dir["results"])
    monkeypatch.setattr(
        results_mod, "STATE_PATH",
        tmp_results_dir["artifacts"] / "orchestrator_state.json",
    )
    monkeypatch.setattr(
        results_mod, "DECISIONS_PATH",
        tmp_results_dir["artifacts"] / "agentic_decisions.jsonl",
    )

    out_path = tmp_results_dir["results"] / "REPORT.md"
    results_mod.build_report(out_path)
    body = out_path.read_text(encoding="utf-8")

    table_rows = [line for line in body.splitlines() if line.startswith("|")]
    # header + separator + 3 data rows
    assert len(table_rows) >= 5
    # separator row uses '---'
    assert any("---" in r for r in table_rows[:2])


def test_report_handles_empty_runs(tmp_path, monkeypatch):
    """With no runs discovered, build_report still emits a valid skeleton."""
    import src.results as results_mod

    empty_artifacts = tmp_path / "artifacts"
    empty_results = tmp_path / "results"
    empty_artifacts.mkdir()
    empty_results.mkdir()

    monkeypatch.setattr(results_mod, "ARTIFACTS", empty_artifacts)
    monkeypatch.setattr(results_mod, "RESULTS", empty_results)
    monkeypatch.setattr(results_mod, "STATE_PATH", empty_artifacts / "orchestrator_state.json")
    monkeypatch.setattr(
        results_mod, "DECISIONS_PATH", empty_artifacts / "agentic_decisions.jsonl"
    )

    out = empty_results / "REPORT.md"
    results_mod.build_report(out)
    body = out.read_text()
    assert "# Post-Training Report" in body
    assert "## Cost ledger" in body
    assert "No runs found" in body or "## Results table" in body
