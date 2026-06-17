"""Validate that every YAML under configs/ has the required top-level keys."""
from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"

# The repo currently uses `optim` rather than `training` as the optimizer/
# training block; accept either to keep this test stable across naming.
REQUIRED_KEYS = ["model", "dataset", "output_dir"]
TRAINING_BLOCK_ALIASES = ("training", "optim")


# Non-training configs (e.g. shared eval config) are skipped — their schema
# is intentionally different.
_NON_TRAINING_CONFIGS = {"eval.yaml", "eval.yml"}


def _list_configs() -> list[Path]:
    if not CONFIGS_DIR.exists():
        return []
    candidates = sorted(CONFIGS_DIR.glob("*.yaml")) + sorted(CONFIGS_DIR.glob("*.yml"))
    return [p for p in candidates if p.name not in _NON_TRAINING_CONFIGS]


_CONFIGS = _list_configs()


@pytest.mark.skipif(not _CONFIGS, reason="no yaml configs found under configs/")
@pytest.mark.parametrize("cfg_path", _CONFIGS, ids=[p.name for p in _CONFIGS])
def test_config_has_required_keys(cfg_path: Path):
    pytest.importorskip("yaml")
    from src.utils.config import load_config

    cfg = load_config(str(cfg_path))
    assert isinstance(cfg, dict), f"{cfg_path.name} did not parse to a dict"

    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    assert not missing, f"{cfg_path.name} missing top-level keys: {missing}"

    # At least one of the training-block aliases must exist.
    assert any(k in cfg for k in TRAINING_BLOCK_ALIASES), (
        f"{cfg_path.name} missing a training block "
        f"(expected one of {TRAINING_BLOCK_ALIASES})"
    )
