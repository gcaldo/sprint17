"""Execute the sentiment notebook with the standard library."""

import ast
import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "sprint17_sentiment.ipynb"


def cell_source(cell):
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(source)
    return source


def read_notebook():
    if not NOTEBOOK_PATH.exists():
        raise FileNotFoundError(
            "sprint17_sentiment.ipynb is missing at the repository root"
        )
    with NOTEBOOK_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def execute_notebook():
    """Run notebook code cells and capture printed and displayed output."""
    notebook = read_notebook()
    namespace = {"__name__": "__notebook__"}
    stdout = io.StringIO()
    displayed = []

    def displayhook(value):
        if value is None:
            return
        displayed.append(str(value))

    previous_cwd = Path.cwd()
    previous_hook = sys.displayhook
    os.chdir(REPO_ROOT)
    sys.displayhook = displayhook
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.close("all")
    except ImportError:
        pass
    try:
        with redirect_stdout(stdout):
            for cell in notebook["cells"]:
                if cell.get("cell_type") != "code":
                    continue
                source = cell_source(cell)
                module = ast.parse(source)
                if module.body and isinstance(module.body[-1], ast.Expr):
                    last = module.body.pop()
                    exec(compile(module, str(NOTEBOOK_PATH), "exec"), namespace)
                    value = eval(
                        compile(
                            ast.Expression(last.value),
                            str(NOTEBOOK_PATH),
                            "eval",
                        ),
                        namespace,
                    )
                    displayhook(value)
                else:
                    exec(compile(source, str(NOTEBOOK_PATH), "exec"), namespace)
    finally:
        sys.displayhook = previous_hook
        os.chdir(previous_cwd)

    captured = stdout.getvalue()
    shown = "\n".join(displayed)
    return {
        "notebook": notebook,
        "namespace": namespace,
        "outputs": captured + "\n" + shown,
    }


def load_imdb_data_from_notebook():
    load_imdb_data = execute_notebook()["namespace"].get("load_imdb_data")
    if load_imdb_data is None:
        raise AttributeError(
            "sprint17_sentiment.ipynb does not define load_imdb_data"
        )
    return load_imdb_data
