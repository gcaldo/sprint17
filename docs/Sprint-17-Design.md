# Sprint-17: Program Design

**Related to**: Sprint-17-Scope.md and Sprint-17-Decisions.md  
**Date**: 2026-12-28 (revised to match the decisions log)

---

## High-Level Architecture
```
datasets/imdb_reviews.tsv
    → 1. Load data (shape, info, samples, descriptive stats)
    → 2. Data preprocessing (types; identical full-row duplicates only; keep missing-metadata rows; outlier detection & report only)
    → 3. EDA (five split-integrity checks + conclusions; metadata)
    → 4. Text preprocessing for models (explicit steps on review column; NLTK English stopwords downloaded once)
    → 5. Model training (≥ 3 models; grids for LR and LightGBM; review text only; random_state=42; save fitted models under models/ with joblib)
    → 6. Model evaluation (metrics + confusion matrix on official test; F1 on negative class)
    → 7. Custom reviews (six reviews: two positive, two negative, two mixed)
    → 8. Evaluation of custom reviews (compare vs test-set behavior)
    → 9. Conclusions
```

Notebook: `sprint17_sentiment.ipynb` at the repository root.

## Recommended Notebook Structure
(Aligned with the formalized Order of Work in Sprint-17-Scope.md)

1. **Load data**  
   Load `datasets/imdb_reviews.tsv`. Check shape, call `info()`, display sample rows, compute descriptive statistics for all numerical columns.

2. **Data preprocessing**  
   Convert data types where needed. Remove only identical full rows and report the count. Keep the two rows with missing `average_rating` and `votes`; report that missing metadata; do not drop or impute those rows.  
   Perform outlier detection on numerical columns (box plots, percentile, IQR as specified) and report findings only — no removal or modification of outliers.

3. **Exploratory data analysis**  
   Complete the five required checks focused on split integrity (class balance, temporal distribution, title-level distribution, review length, average_rating vs polarity). EDA uses metadata. Write a short conclusion for each.

4. **Data preprocessing for models**  
   Apply the explicit text preprocessing steps (lowercase, remove HTML, remove punctuation/non-alphanumeric, collapse whitespace, remove NLTK English stopwords) to the `review` column. Download the NLTK English stopword list once in the notebook. Must be deterministic and identical for train, test, and custom reviews.

5. **Model training**  
   Train the three models: Logistic Regression (GridSearchCV), LightGBM (GridSearchCV), Multinomial Naive Bayes (defaults). The classifier uses review text only. Every step with randomness, including grid search and LightGBM, uses `random_state=42`. Report best parameters from each grid search. Prefer sklearn Pipelines. Save the three fitted models under `models/` with joblib.

6. **Model evaluation**  
   Evaluate all three models on the official test set. Report accuracy, precision, recall, F1, and confusion matrix for each. Target F1 ≥ 0.85 for the negative class (`sp` = `neg`, `pos` = 0) for at least one model.

7. **Custom reviews**  
   Write six hand-written custom reviews — two clearly positive, two clearly negative, and two mixed — and classify them with all three trained models.

8. **Evaluation of custom reviews**  
   Compare the predictions on the custom reviews against the official test-set results and report findings / differences.

9. **Conclusions**  
   State the final findings, including which model achieved the highest F1 on the negative class and any observations about split integrity or model behavior.

## Data Contracts

Data contracts describe the expected inputs, outputs, and invariants between major stages. They also record forbidden states, actions, and conditions that would violate the scope (especially around the official split, no leakage, and deterministic preprocessing).

| Stage                        | Input                                      | Output                                              | Notes / Invariants                                      | Forbidden states / actions / conditions |
|------------------------------|--------------------------------------------|-----------------------------------------------------|---------------------------------------------------------|-----------------------------------------|
| Raw load                     | Path to `datasets/imdb_reviews.tsv`        | DataFrame with at least `review`, `pos`, `ds_part` (and other columns present in the file) | Official split preserved (`train` / `test`); shape and dtypes inspected    | Re-splitting randomly; dropping required columns without documentation |
| Data preprocessing (general) | Loaded DataFrame                           | DataFrame with types converted and identical full-row duplicates removed | Count of identical full rows reported; the two missing-metadata rows kept and reported; outliers detected and reported only | Dropping or imputing the two missing `average_rating`/`votes` rows; removing near-duplicates that are not identical full rows; removing or modifying outliers; altering `ds_part` |
| EDA                          | Preprocessed DataFrame                     | Visualizations + written conclusions for the five checks | Conclusions must address split integrity (no leakage, no systematic bias); EDA uses metadata | Skipping any of the five required checks; drawing conclusions that ignore train/test differences |
| Text preprocessing for models| Series of raw review strings               | Series of cleaned strings                           | Deterministic; identical steps applied to train, test, and custom reviews; NLTK English stopwords downloaded once | Applying different cleaning to different splits; non-deterministic transformations |
| Vectorized features          | Cleaned review text (train fit, others transform) | Sparse matrix (TF-IDF)                         | Vectorizer fitted only on training data; classifier uses review text only | Fitting vectorizer on full data or on test/custom reviews (leakage); feeding metadata into the classifier |
| Model training               | Training features and labels               | Three fitted models (preferably Pipelines)          | Every step with randomness, including grid search and LightGBM, uses `random_state=42`; fitted models saved under `models/` with joblib | Training with a different seed; leaving fitted models unsaved; saving models outside `models/` |
| Model predictions            | Sparse matrix or fitted Pipeline + text    | Array of 0/1 predictions per model                  | Produced by the three trained models                    | Using a model not trained on the official training split |
| Custom reviews               | Six hand-written review strings            | Predictions from every trained model                | Same preprocessing + vectorization path as test data    | Training on custom reviews; using a different pipeline |
| Model evaluation             | Predictions and actual labels per model    | Metrics (accuracy, precision, recall, F1) + confusion matrix | F1 judged on the negative class (`sp` = `neg`, `pos` = 0); evaluated only on official test set | Evaluating on training data as the primary metric; omitting any required metric |

**Note on the model-evaluation contract**:  
The evaluation step is primarily a computation over already-produced predictions and ground-truth labels rather than a data-transformation stage that produces a new persistent artifact consumed by a later stage. Its contract is therefore fully specified in the function interface `evaluate_model` (see Key Interfaces below). It is listed above for completeness so that the expected inputs (predictions + actuals) and outputs (the scope-required metrics) are visible in one place.

## Key Interfaces / Function Contracts

```python
def load_imdb_data(path: str = "datasets/imdb_reviews.tsv") -> pd.DataFrame:
    """Return DataFrame containing at least ['review', 'pos', 'ds_part'].
    Must preserve the official split (train / test)."""

def explore_data(df: pd.DataFrame) -> None:
    """Perform the five EDA checks required by the Scope (split integrity focus).
    EDA uses metadata.
    Produce visualizations and a written conclusion for each check."""

def clean_text(text: str) -> str:
    """Apply the explicit pre-processing steps defined in the Scope
    (lowercase, remove HTML, remove punctuation/non-alphanumeric,
    collapse whitespace, remove NLTK English stopwords).
    The stopword list is downloaded once in the notebook.
    Return cleaned string. Must be deterministic."""

def build_vectorizer() -> sklearn.feature_extraction.text.TfidfVectorizer:
    """Return a configured TfidfVectorizer.
    Must be fitted only on training data.
    Classifier features come from review text only."""

def train_models(X_train, y_train) -> dict[str, sklearn.base.BaseEstimator]:
    """Train the three required models.
    Logistic Regression and LightGBM must use GridSearchCV
    with the parameter grids defined in the Scope.
    Multinomial Naive Bayes uses default parameters.
    Every step with randomness, including grid search and LightGBM,
    uses random_state=42.
    Return a dictionary of best fitted models (preferably Pipelines).
    Report best parameters."""

def evaluate_model(model, X_test, y_test) -> dict:
    """Return accuracy, precision, recall, f1, and confusion matrix.
    F1 is computed for the negative class (sp = neg, pos = 0).
    Compatible with the course-provided evaluate_model() signature.
    Must be called only on the official test set for primary results."""

def classify_custom_reviews(models: dict, reviews: list[str]) -> pd.DataFrame:
    """Classify the six hand-written reviews with every model.
    Apply the same preprocessing and vectorization path used for the test set.
    Return a DataFrame of predictions for comparison."""

def save_models(models: dict, path: str = "models") -> None:
    """Serialize the three fitted models (or Pipelines) with joblib
    under models/."""
```

## Preferred Patterns
- Use scikit-learn `Pipeline` objects so text preprocessing + vectorization + model stay together and are applied consistently.
- Use `GridSearchCV` for Logistic Regression and LightGBM (report best parameters).
- Every step with randomness, including grid search and LightGBM, uses `random_state=42`.
- Keep code sequential and free of duplication so it runs cleanly cell-by-cell in the order defined by the Scope.
- Fit vectorizers and any other transformers only on the training split.
- Save the three fitted models under `models/` with joblib.
- Follow `environment.yml`, including Python 3.9.

## Data Flow Summary
1. Load `datasets/imdb_reviews.tsv` (inspect shape, info, samples, descriptive stats)
2. General data preprocessing (types; identical full-row duplicates only; keep and report the two missing-metadata rows; outlier detection & report only)
3. EDA → five split-integrity checks with written conclusions, using metadata
4. Explicit text preprocessing on the `review` column, with NLTK English stopwords downloaded once
5. Split via `ds_part` (`train` / `test`), vectorize review text (fit on train only), train the three models (grids for LR and LightGBM; `random_state=42` on every step with randomness), save the three fitted models under `models/` with joblib
6. Evaluate every model on the official test set (accuracy, precision, recall, F1, confusion matrix; target F1 ≥ 0.85 on the negative class)
7. Write six custom reviews → classify with all models (same preprocessing path)
8. Compare and explain differences vs. test-set behavior
9. State findings and conclusions
