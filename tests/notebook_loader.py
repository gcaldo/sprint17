"""Load public notebook functions for seam tests."""

from pathlib import Path

import nbformat

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "sprint17_sentiment.ipynb"


def notebook_namespace():
    """Execute notebook code cells and return the resulting namespace."""
    if not NOTEBOOK_PATH.exists():
        raise FileNotFoundError(
            "sprint17_sentiment.ipynb is missing at the repository root"
        )

    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    namespace = {"__name__": "__notebook__"}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        source = cell.source
        if isinstance(source, list):
            source = "".join(source)
        exec(compile(source, str(NOTEBOOK_PATH), "exec"), namespace)
    return namespace


def load_imdb_data_from_notebook():
    namespace = notebook_namespace()
    load_imdb_data = namespace.get("load_imdb_data")
    if load_imdb_data is None:
        raise AttributeError(
            "sprint17_sentiment.ipynb does not define load_imdb_data"
        )
    return load_imdb_data
