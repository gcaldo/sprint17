# Sprint-17: Program Design

**Related to**: Sprint-17-Scope.md  
**Date**: 2026-12-28 (revised to match formalized Order of Work)

---

## High-Level Architecture
```
imdb_reviews.tsv
    → 1. Load data (shape, info, samples, descriptive stats)
    → 2. Data preprocessing (types, duplicates, nulls; outlier detection & report only)
    → 3. EDA (five split-integrity checks + conclusions)
    → 4. Text preprocessing for models (explicit steps on review column)
    → 5. Model training (≥ 3 models; grids for LR and GB)
    → 6. Model evaluation (metrics + confusion matrix on official test)
    → 7. Custom reviews (write + classify with all models)
    → 8. Evaluation of custom reviews (compare vs test-set behavior)
    → 9. Conclusions
```

## Recommended Notebook Structure
(Aligned with the formalized Order of Work in Sprint-17-Scope.md)

1. **Load data**  
   Check shape, call `info()`, display sample rows, compute descriptive statistics for all numerical columns.

2. **Data preprocessing**  
   Convert data types where needed, remove duplicate rows and null values (report counts removed; do not impute).  
   Perform outlier detection on numerical columns (box plots, percentile, IQR as specified) and report findings only — no removal or modification of outliers.

3. **Exploratory data analysis**  
   Complete the five required checks focused on split integrity (class balance, temporal distribution, title-level distribution, review length, average_rating vs polarity). Write a short conclusion for each.

4. **Data preprocessing for models**  
   Apply the explicit text preprocessing steps (lowercase, remove HTML, remove punctuation/non-alphanumeric, collapse whitespace, remove stopwords) to the `review` column. Must be deterministic and identical for train, test, and custom reviews.

5. **Model training**  
   Train the three models: Logistic Regression (GridSearchCV), Gradient Boosting (GridSearchCV), Multinomial Naive Bayes (defaults). Report best parameters from each grid search. Prefer sklearn Pipelines.

6. **Model evaluation**  
   Evaluate all three models on the official test set. Report accuracy, precision, recall, F1, and confusion matrix for each. Target F1 ≥ 0.85 for at least one model.

7. **Custom reviews**  
   Write a small set of hand-written custom reviews and classify them with all three trained models.

8. **Evaluation of custom reviews**  
   Compare the predictions on the custom reviews against the official test-set results and report findings / differences.

9. **Conclusions**  
   State the final findings, including which model achieved the highest F1 and any observations about split integrity or model behavior.

## Data Contracts

Data contracts describe the expected inputs, outputs, and invariants between major stages. They also record forbidden states, actions, and conditions that would violate the scope (especially around the official split, no leakage, and deterministic preprocessing).

| Stage                        | Input                                      | Output                                              | Notes / Invariants                                      | Forbidden states / actions / conditions |
|------------------------------|--------------------------------------------|-----------------------------------------------------|---------------------------------------------------------|-----------------------------------------|
| Raw load                     | Path to `imdb_reviews.tsv`                 | DataFrame with at least `review`, `pos`, `ds_part` (and other columns present in the file) | Official split preserved; shape and dtypes inspected    | Re-splitting randomly; dropping required columns without documentation |
| Data preprocessing (general) | Loaded DataFrame                           | Cleaned DataFrame (types converted, duplicates & nulls removed) | Counts of removed rows reported; outliers detected and reported only | Imputing missing values; removing or modifying outliers; altering `ds_part` |
| EDA                          | Preprocessed DataFrame                     | Visualizations + written conclusions for the five checks | Conclusions must address split integrity (no leakage, no systematic bias) | Skipping any of the five required checks; drawing conclusions that ignore train/test differences |
| Text preprocessing for models| Series of raw review strings               | Series of cleaned strings                           | Deterministic; identical steps applied to train, test, and custom reviews | Applying different cleaning to different splits; non-deterministic transformations |
| Vectorized features          | Cleaned text (train fit, others transform) | Sparse matrix (TF-IDF)                              | Vectorizer fitted only on training data                 | Fitting vectorizer on full data or on test/custom reviews (leakage) |
| Model predictions            | Sparse matrix or fitted Pipeline + text    | Array of 0/1 predictions per model                  | Produced by the three trained models                    | Using a model not trained on the official training split |
| Custom reviews               | List of hand-written review strings        | Predictions from every trained model                | Same preprocessing + vectorization path as test data    | Training on custom reviews; using a different pipeline |
| Model evaluation             | Predictions and actual labels per model    | Metrics (accuracy, precision, recall, F1) + confusion matrix | As required by scope; evaluated only on official test set | Evaluating on training data as the primary metric; omitting any required metric |

**Note on the model-evaluation contract**:  
The evaluation step is primarily a computation over already-produced predictions and ground-truth labels rather than a data-transformation stage that produces a new persistent artifact consumed by a later stage. Its contract is therefore fully specified in the function interface `evaluate_model` (see Key Interfaces below). It is listed above for completeness so that the expected inputs (predictions + actuals) and outputs (the scope-required metrics) are visible in one place.

## Key Interfaces / Function Contracts

```python
def load_imdb_data(path: str = "imdb_reviews.tsv") -> pd.DataFrame:
    """Return DataFrame containing at least ['review', 'pos', 'ds_part'].
    Must preserve the official split."""

def explore_data(df: pd.DataFrame) -> None:
    """Perform the five EDA checks required by the Scope (split integrity focus).
    Produce visualizations and a written conclusion for each check."""

def clean_text(text: str) -> str:
    """Apply the explicit pre-processing steps defined in the Scope
    (lowercase, remove HTML, remove punctuation/non-alphanumeric,
    collapse whitespace, remove stopwords).
    Return cleaned string. Must be deterministic."""

def build_vectorizer() -> sklearn.feature_extraction.text.TfidfVectorizer:
    """Return a configured TfidfVectorizer.
    Must be fitted only on training data."""

def train_models(X_train, y_train) -> dict[str, sklearn.base.BaseEstimator]:
    """Train the three required models.
    Logistic Regression and Gradient Boosting must use GridSearchCV
    with the parameter grids defined in the Scope.
    Multinomial Naive Bayes uses default parameters.
    Return a dictionary of best fitted models (preferably Pipelines).
    Report best parameters."""

def evaluate_model(model, X_test, y_test) -> dict:
    """Return accuracy, precision, recall, f1, and confusion matrix.
    Compatible with the course-provided evaluate_model() signature.
    Must be called only on the official test set for primary results."""

def classify_custom_reviews(models: dict, reviews: list[str]) -> pd.DataFrame:
    """Classify hand-written reviews with every model.
    Apply the same preprocessing and vectorization path used for the test set.
    Return a DataFrame of predictions for comparison."""

def save_models(models: dict, path: str) -> None:
    """Serialize the fitted models (or Pipelines) with joblib."""
```

## Preferred Patterns
- Use scikit-learn `Pipeline` objects so text preprocessing + vectorization + model stay together and are applied consistently.
- Use `GridSearchCV` for Logistic Regression and Gradient Boosting (report best parameters).
- Keep code sequential and free of duplication so it runs cleanly cell-by-cell in the order defined by the Scope.
- Fit vectorizers and any other transformers only on the training split.

## Data Flow Summary
1. Load `imdb_reviews.tsv` (inspect shape, info, samples, descriptive stats)
2. General data preprocessing (types, duplicates, nulls; outlier detection & report only)
3. EDA → five split-integrity checks with written conclusions
4. Explicit text preprocessing on the `review` column
5. Split via `ds_part` (train/test), vectorize (fit on train only), train the three models (grids for LR & GB)
6. Evaluate every model on the official test set (accuracy, precision, recall, F1, confusion matrix; target F1 ≥ 0.85)
7. Write custom reviews → classify with all models (same preprocessing path)
8. Compare and explain differences vs. test-set behavior
9. State findings and conclusions
