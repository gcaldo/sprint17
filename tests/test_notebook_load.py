"""Seam 2: executed sprint17_sentiment.ipynb load section."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "sprint17_sentiment.ipynb"


def execute_notebook():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=120,
        kernel_name="sprint17-env",
        resources={"metadata": {"path": str(REPO_ROOT)}},
    )
    client.execute()
    return notebook


def markdown_text(notebook):
    parts = []
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            source = cell.source
            if isinstance(source, list):
                source = "".join(source)
            parts.append(source)
    return "\n".join(parts)


def code_text(notebook):
    parts = []
    for cell in notebook.cells:
        if cell.cell_type == "code":
            source = cell.source
            if isinstance(source, list):
                source = "".join(source)
            parts.append(source)
    return "\n".join(parts)


def output_text(notebook):
    chunks = []
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                text = output.get("text", "")
                if isinstance(text, list):
                    text = "".join(text)
                chunks.append(text)
            data = output.get("data", {})
            for key in ("text/plain", "text/markdown"):
                if key in data:
                    value = data[key]
                    if isinstance(value, list):
                        value = "".join(value)
                    chunks.append(value)
    return "\n".join(chunks)


def test_notebook_exists_at_repository_root():
    assert NOTEBOOK_PATH.is_file()


def test_executed_notebook_states_goal_and_dataset_source():
    notebook = execute_notebook()
    text = markdown_text(notebook).lower()

    assert "film junky union" in text
    assert "automatic detection of negative movie reviews" in text
    assert "large movie review dataset" in text
    assert "maas" in text
    assert "acl 2011" in text
    assert "datasets/imdb_reviews.tsv" in markdown_text(notebook)


def test_executed_notebook_loads_official_tsv_and_inspects_the_frame():
    notebook = execute_notebook()
    source = code_text(notebook)
    outputs = output_text(notebook)

    assert "datasets/imdb_reviews.tsv" in source
    assert "load_imdb_data" in source
    assert "(47331, 17)" in outputs
    assert "RangeIndex: 47331 entries" in outputs
    assert "review" in outputs
    assert "pos" in outputs
    assert "ds_part" in outputs


def test_executed_notebook_reports_descriptive_statistics_for_numerical_columns():
    notebook = execute_notebook()
    source = code_text(notebook)
    outputs = output_text(notebook)

    assert "describe(" in source
    assert "count" in outputs
    assert "mean" in outputs
    assert "std" in outputs


def test_executed_notebook_keeps_official_ds_part_values():
    notebook = execute_notebook()
    source = code_text(notebook)
    outputs = output_text(notebook)

    assert "train_test_split" not in source
    assert "train" in outputs
    assert "test" in outputs
    assert "23796" in outputs.replace(",", "")
    assert "23535" in outputs.replace(",", "")


def test_notebook_kernel_is_python_39():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    version = notebook.metadata.get("language_info", {}).get("version", "")
    executed = execute_notebook()
    executed_version = executed.metadata.get("language_info", {}).get("version", version)

    assert executed_version.startswith("3.9")
