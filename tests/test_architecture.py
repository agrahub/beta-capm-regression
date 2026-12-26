"""Architecture boundary tests enforcing NFR-001 (decoupled core modules)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "beta_capm_regression"


def _imported_roots(file_path: Path) -> set[str]:
    """Return top-level imported module names from a Python source file."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


@pytest.mark.parametrize("module_name", ["data.py", "capm.py", "explanations.py"])
def test_core_modules_do_not_import_ui_or_plotting(module_name: str) -> None:
    imports = _imported_roots(SRC_DIR / module_name)
    assert "streamlit" not in imports
    assert "plotly" not in imports


@pytest.mark.parametrize("module_name", ["capm.py", "charts.py", "explanations.py"])
def test_non_data_modules_do_not_import_yfinance(module_name: str) -> None:
    imports = _imported_roots(SRC_DIR / module_name)
    assert "yfinance" not in imports
