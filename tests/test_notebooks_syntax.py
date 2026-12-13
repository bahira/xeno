"""Every code cell of every notebook must at least compile.

The T4 notebooks (papers/notebooks/*.ipynb) cannot run in CPU-only CI, but a
broken notebook is a silent regression - this catches it. Dependency-free: it
parses the .ipynb JSON and compiles each code cell with the builtin compile().
Cells using IPython magics (% / !) are skipped, they are not valid Python.
"""
import glob
import json
import os

import pytest

NOTEBOOKS = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "papers", "notebooks", "*.ipynb")))


def _code_cells(nb_path):
    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if any(line.lstrip().startswith(("%", "!")) for line in src.splitlines()):
            continue  # IPython magic / shell escape, not Python
        yield i, src


def test_at_least_one_notebook():
    assert NOTEBOOKS, "no notebook found under papers/notebooks"


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: os.path.basename(p))
def test_notebook_code_cells_compile(nb_path):
    for cell_idx, src in _code_cells(nb_path):
        try:
            compile(src, f"{os.path.basename(nb_path)}:cell{cell_idx}", "exec")
        except SyntaxError as e:
            pytest.fail(f"{os.path.basename(nb_path)} cell {cell_idx} does not compile: {e}")
