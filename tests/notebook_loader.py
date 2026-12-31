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
_EXECUTED_NOTEBOOK = None
_EXECUTED_NOTEBOOK_MTIME = None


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


def _is_eda_heading(cell):
    return cell.get("cell_type") == "markdown" and cell_source(cell).startswith(
        "## 3. Exploratory data analysis"
    )


def _is_later_heading(cell):
    source = cell_source(cell)
    return (
        cell.get("cell_type") == "markdown"
        and source.startswith("## ")
        and not source.startswith("## 3. Exploratory data analysis")
    )


def execute_notebook():
    """Run notebook code cells and capture printed and displayed output."""
    global _EXECUTED_NOTEBOOK, _EXECUTED_NOTEBOOK_MTIME
    mtime = NOTEBOOK_PATH.stat().st_mtime
    if _EXECUTED_NOTEBOOK is not None and _EXECUTED_NOTEBOOK_MTIME == mtime:
        return _EXECUTED_NOTEBOOK
    notebook = read_notebook()
    namespace = {"__name__": "__notebook__"}
    stdout = io.StringIO()
    displayed = []
    eda_chunks = []
    in_eda = False
    eda_figures_before = 0
    eda_figures_after = 0
    pyplot = None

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

        pyplot = plt
        plt.close("all")
    except ImportError:
        pass
    try:
        with redirect_stdout(stdout):
            for cell in notebook["cells"]:
                if _is_eda_heading(cell):
                    in_eda = True
                    if pyplot is not None:
                        eda_figures_before = len(pyplot.get_fignums())
                elif in_eda and _is_later_heading(cell):
                    in_eda = False
                if cell.get("cell_type") != "code":
                    continue
                source = cell_source(cell)
                cell_stdout = io.StringIO()
                with redirect_stdout(cell_stdout):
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
                printed = cell_stdout.getvalue()
                stdout.write(printed)
                if in_eda:
                    eda_chunks.append(printed)
                    if pyplot is not None:
                        eda_figures_after = len(pyplot.get_fignums())
    finally:
        sys.displayhook = previous_hook
        os.chdir(previous_cwd)

    captured = stdout.getvalue()
    shown = "\n".join(displayed)
    result = {
        "notebook": notebook,
        "namespace": namespace,
        "outputs": captured + "\n" + shown,
        "eda_outputs": "\n".join(eda_chunks),
        "eda_figure_count": eda_figures_after - eda_figures_before,
    }
    _EXECUTED_NOTEBOOK = result
    _EXECUTED_NOTEBOOK_MTIME = mtime
    return result


def load_imdb_data_from_notebook():
    load_imdb_data = execute_notebook()["namespace"].get("load_imdb_data")
    if load_imdb_data is None:
        raise AttributeError(
            "sprint17_sentiment.ipynb does not define load_imdb_data"
        )
    return load_imdb_data


def clean_text_from_notebook():
    clean_text = execute_notebook()["namespace"].get("clean_text")
    if clean_text is None:
        raise AttributeError(
            "sprint17_sentiment.ipynb does not define clean_text"
        )
    return clean_text


def evaluate_model_from_notebook():
    evaluate_model = execute_notebook()["namespace"].get("evaluate_model")
    if evaluate_model is None:
        raise AttributeError(
            "sprint17_sentiment.ipynb does not define evaluate_model"
        )
    return evaluate_model


def classify_custom_reviews_from_notebook():
    classify_custom_reviews = execute_notebook()["namespace"].get(
        "classify_custom_reviews"
    )
    if classify_custom_reviews is None:
        raise AttributeError(
            "sprint17_sentiment.ipynb does not define classify_custom_reviews"
        )
    return classify_custom_reviews


def training_functions_from_notebook():
    namespace = execute_notebook()["namespace"]
    missing = [
        name
        for name in ("build_vectorizer", "train_models", "save_models")
        if namespace.get(name) is None
    ]
    if missing:
        raise AttributeError(
            "sprint17_sentiment.ipynb does not define %s" % ", ".join(missing)
        )
    return (
        namespace["build_vectorizer"],
        namespace["train_models"],
        namespace["save_models"],
    )
