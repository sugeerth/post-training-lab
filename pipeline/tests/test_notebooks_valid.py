"""Walk notebooks/ and validate each Jupyter notebook is well-formed."""
from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


def _list_notebooks() -> list[Path]:
    if not NOTEBOOKS_DIR.exists():
        return []
    return sorted(NOTEBOOKS_DIR.rglob("*.ipynb"))


_NOTEBOOKS = _list_notebooks()


@pytest.mark.skipif(not _NOTEBOOKS, reason="no notebooks found under notebooks/")
@pytest.mark.parametrize("nb_path", _NOTEBOOKS, ids=[p.name for p in _NOTEBOOKS])
def test_notebook_parses_and_validates(nb_path: Path):
    nbformat = pytest.importorskip("nbformat")

    nb = nbformat.read(str(nb_path), as_version=4)
    # validate() raises on schema errors; we want it to be silent.
    nbformat.validate(nb)
    # Sanity: a real notebook has at least one cell.
    assert len(nb.cells) >= 1
