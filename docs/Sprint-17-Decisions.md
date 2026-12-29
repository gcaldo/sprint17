# Sprint-17: Decisions

**Related to**: Sprint-17-Scope.md, Sprint-17-Design.md, and Sprint-17-Glossary.md  
**Date**: 2026-12-28

These decisions were recorded after grilling the Sprint 17 plan. The scope, design, and glossary files are updated to match this log.

## Scope

The work stays the Sprint 17 course assignment. The goal is still to classify IMDB movie reviews as positive or negative for Film Junky Union, following the course instructions.

## Deliverable

The deliverable is one notebook, started from scratch, named `sprint17_sentiment.ipynb`, at the repository root. The notebook loads `datasets/imdb_reviews.tsv`.

## Official split

The official split is the file values `train` and `test` in `ds_part`. The briefing labels `entrenamiento` and `prueba` do not match the file. Use the file values.

## Pass mark

The pass mark focuses on the negative class: `sp` = `neg` and `pos` = 0. A model passes when F1 is at least 0.85 on the official test set for that class.

## Models

Train three models:

- Logistic Regression, using the GridSearchCV grid already written in the scope.
- LightGBM, in place of scikit-learn Gradient Boosting. LightGBM uses a 3-fold grid: `n_estimators` 100 and 200, `learning_rate` 0.05 and 0.1, `num_leaves` 31 and 63. Report the best parameters.
- Multinomial Naive Bayes, with default parameters.

BERT is out of scope.

## Environment

`environment.yml` already pins `lightgbm==3.3.1`, so LightGBM needs no environment change. Follow `environment.yml`, including Python 3.9, because that file matches the portal kernel. The earlier scope line that said Python 3.10 or higher is superseded by this decision.

## Features

The classifier uses review text only. Exploratory data analysis uses metadata.

## Text cleaning

`clean_text` uses NLTK's English stopword list, downloaded once in the notebook.

## Duplicates

Remove only identical full rows, and report the count.

## Missing metadata

Keep the two rows with missing `average_rating` and `votes`. Report the missing metadata. Do not drop those rows, and do not impute the missing values.

## Custom reviews

Write six custom reviews: two clearly positive, two clearly negative, and two mixed.

## Reproducibility

Every step with randomness, including grid search and LightGBM, uses `random_state=42`.

## Model persistence

Save the three fitted models under `models/` with joblib.
