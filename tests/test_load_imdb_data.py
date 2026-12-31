"""Seam 1: load_imdb_data(path) -> DataFrame."""

import pandas as pd

from notebook_loader import load_imdb_data_from_notebook


def test_load_imdb_data_returns_required_modeling_columns():
    load_imdb_data = load_imdb_data_from_notebook()
    reviews = load_imdb_data()

    assert isinstance(reviews, pd.DataFrame)
    for column in ("review", "pos", "ds_part"):
        assert column in reviews.columns


def test_load_imdb_data_keeps_every_official_review_row():
    load_imdb_data = load_imdb_data_from_notebook()
    reviews = load_imdb_data()

    assert len(reviews) == 47331


def test_load_imdb_data_preserves_official_train_test_split():
    load_imdb_data = load_imdb_data_from_notebook()
    reviews = load_imdb_data()

    split_counts = reviews["ds_part"].value_counts().to_dict()
    assert set(split_counts) == {"train", "test"}
    assert split_counts["train"] == 23796
    assert split_counts["test"] == 23535


def test_load_imdb_data_keeps_every_column_present_in_the_file():
    load_imdb_data = load_imdb_data_from_notebook()
    reviews = load_imdb_data()

    expected_columns = [
        "tconst",
        "title_type",
        "primary_title",
        "original_title",
        "start_year",
        "end_year",
        "runtime_minutes",
        "is_adult",
        "genres",
        "average_rating",
        "votes",
        "review",
        "rating",
        "sp",
        "pos",
        "ds_part",
        "idx",
    ]
    assert list(reviews.columns) == expected_columns


def test_load_imdb_data_default_path_reads_the_official_tsv():
    load_imdb_data = load_imdb_data_from_notebook()

    default_reviews = load_imdb_data()
    explicit_reviews = load_imdb_data("datasets/imdb_reviews.tsv")

    assert len(default_reviews) == 47331
    assert default_reviews["idx"].tolist() == explicit_reviews["idx"].tolist()
