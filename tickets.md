# Sprint 17 tickets

Consolidated tracer-bullet tickets for the Film Junky Union IMDb sentiment notebook. Each ticket is an inspectable slice of `sprint17_sentiment.ipynb`. The previous 21-ticket draft was merged into these eight tickets after review.

Sources: `docs/Sprint-17-Scope.md`, `docs/Sprint-17-Design.md`, `docs/Sprint-17-Decisions.md`, `docs/Sprint-17-Glossary.md`, `docs/briefing.pdf`, `environment.yml`. Settled decisions in those files override the briefing where they differ (`ds_part` values `train` / `test`; BERT out of scope; LightGBM in place of scikit-learn Gradient Boosting; F1 on the negative class).

The configured tracker is GitHub Issues on `gcaldo/sprint17`. These tickets are published as issues #7–#14.

## How to read a ticket

- **GitHub issue** is the published tracker item.
- **Blocked by** is the set of tickets that must finish first. A ticket with no blockers can start immediately.
- **Notebook section** is the recommended notebook structure in `docs/Sprint-17-Design.md`.
- **Demo path** is what Aldo can inspect when the ticket is done.

Work the frontier: any ticket whose blockers are done. After ticket 05, ticket 06 can start. Ticket 07 waits on 05 and 06. Ticket 08 waits on 03, 05, 06, and 07.

Native GitHub blocking links and the `ready-for-agent` label could not be set from this environment. Blocking edges are recorded here and, where the issue body could be written at create time, as a `Blocked by:` line on the issue. Issue #8 is blocked by #7; that edge is recorded here because the issue body could not be edited after create.

## Settled constraints (apply to every ticket)

- Course scope only. Deliverable is `sprint17_sentiment.ipynb` at the repository root, started from scratch, loading `datasets/imdb_reviews.tsv`.
- Official `ds_part` split, file values `train` and `test`. Do not re-split. Briefing labels `entrenamiento` / `prueba` do not match the file.
- Classifier uses review text only. Metadata is used in EDA.
- Models: Logistic Regression (GridSearchCV), LightGBM (GridSearchCV), Multinomial Naive Bayes (defaults). BERT is out of scope.
- F1 pass mark is at least 0.85 on the official test set for the negative class (`sp` = `neg`, `pos` = 0).
- Python and packages from `environment.yml`, including Python 3.9.
- Keep the two test rows missing `average_rating` and `votes`. Report them. Do not drop or impute.
- Remove only identical full rows, and report the count.
- NLTK English stopwords, downloaded once in the notebook.
- LightGBM 3-fold grid: `n_estimators` 100/200, `learning_rate` 0.05/0.1, `num_leaves` 31/63.
- Every step with randomness, including grid search and LightGBM, uses `random_state=42`.
- Save the three fitted models under `models/` with joblib.
- Six custom reviews: two clearly positive, two clearly negative, two mixed.
- Out of scope: BERT, transformers, deep learning, multi-class classification, aspect-based sentiment, web app/API/deployment, hyperparameter search beyond the defined grids, production monitoring, containerization.

## Ticket index

| ID | GitHub issue | Title | Blocked by | Notebook section |
| --- | --- | --- | --- | --- |
| 01 | [#7](https://github.com/gcaldo/sprint17/issues/7) | Load IMDb reviews | None | 1. Load data |
| 02 | [#8](https://github.com/gcaldo/sprint17/issues/8) | Preprocess the loaded reviews | 01 | 2. Data preprocessing |
| 03 | [#9](https://github.com/gcaldo/sprint17/issues/9) | Run the five split-integrity EDA checks | 02 | 3. Exploratory data analysis |
| 04 | [#10](https://github.com/gcaldo/sprint17/issues/10) | Clean review text | 03 | 4. Data preprocessing for models |
| 05 | [#11](https://github.com/gcaldo/sprint17/issues/11) | Train and save the three models | 04 | 5. Model training |
| 06 | [#12](https://github.com/gcaldo/sprint17/issues/12) | Evaluate the three models on the official test set | 05 | 6. Model evaluation |
| 07 | [#13](https://github.com/gcaldo/sprint17/issues/13) | Classify custom reviews and compare with the test set | 05, 06 | 7–8. Custom reviews |
| 08 | [#14](https://github.com/gcaldo/sprint17/issues/14) | Write conclusions and confirm a sequential notebook run | 03, 05, 06, 07 | 9. Conclusions and whole notebook |

---

## 01: Load IMDb reviews

**GitHub issue:** [#7](https://github.com/gcaldo/sprint17/issues/7)

**What to build:** A from-scratch notebook that loads the IMDb reviews, inspects the frame, and leaves the official train/test split intact. The notebook states the Film Junky Union goal: automatic detection of negative movie reviews.

**Blocked by:** None (can start immediately).

**Notebook section:** 1. Load data

**Demo path:** Open the notebook, run the load cells, and inspect shape, `info()`, sample rows, descriptive statistics for every numerical column, and the `ds_part` value counts (`train` / `test`).

**Acceptance criteria:**
- [ ] `sprint17_sentiment.ipynb` exists at the repository root and was started from scratch.
- [ ] The notebook loads `datasets/imdb_reviews.tsv`.
- [ ] The load cells print the DataFrame shape, the output of `info()`, and sample rows.
- [ ] Descriptive statistics are computed for all numerical columns.
- [ ] `ds_part` still contains only `train` and `test`; the notebook does not re-split the data.
- [ ] The loaded frame includes at least `review`, `pos`, and `ds_part`.
- [ ] The notebook runs under the Python and packages pinned in `environment.yml`.
- [ ] The notebook identifies the dataset as the Large Movie Review Dataset (Maas et al., ACL 2011).
- [ ] The notebook states the Film Junky Union goal: automatic detection of negative movie reviews.

---

## 02: Preprocess the loaded reviews

**GitHub issue:** [#8](https://github.com/gcaldo/sprint17/issues/8)

**What to build:** A preprocessed frame whose types are usable for later numeric work, with identical full-row duplicates removed and counted, the two missing-metadata rows still present and reported, and numerical outliers reported without changing any row.

**Blocked by:** 01 ([#7](https://github.com/gcaldo/sprint17/issues/7)).

**Notebook section:** 2. Data preprocessing

**Demo path:** Run the preprocessing cells and inspect converted dtypes, the identical-full-row count, the missing-metadata report, the outlier plots and counts, and confirmation that missing-metadata rows remain, no outlier row changed, and `ds_part` is unchanged.

**Acceptance criteria:**
- [ ] Data types are converted where needed, including numeric conversion of `start_year`, `runtime_minutes`, `average_rating`, `votes`, `rating`, and `pos`, with non-numeric sentinels such as `\N` handled without dropping the two missing-metadata rows.
- [ ] Only identical full rows are removed.
- [ ] The count of removed identical full rows is reported.
- [ ] The two rows with missing `average_rating` and `votes` are still in the frame.
- [ ] That missing metadata is reported.
- [ ] Those two rows are not dropped and their missing values are not imputed.
- [ ] `ds_part` is not altered.
- [ ] Box plots are shown for `average_rating` and `rating`, using matplotlib or seaborn.
- [ ] `start_year` outliers are reported with the 1st and 99th percentile method.
- [ ] `votes` outliers are reported with the 1st and 99th percentile method.
- [ ] Review-length (character count) outliers are reported with the 1st and 99th percentile method.
- [ ] `runtime_minutes` outliers are reported with the IQR method after numeric conversion.
- [ ] Each reported column includes the outlier count and a short description of the extreme values.
- [ ] No outlier row is removed or modified.

---

## 03: Run the five split-integrity EDA checks

**GitHub issue:** [#9](https://github.com/gcaldo/sprint17/issues/9)

**What to build:** The five required split-integrity EDA checks on the preprocessed frame, using metadata, each with a visualization and a short written conclusion. The purpose is to confirm that the official train/test split does not leak information and does not introduce systematic bias.

**Blocked by:** 02 ([#8](https://github.com/gcaldo/sprint17/issues/8)).

**Notebook section:** 3. Exploratory data analysis

**Demo path:** Run the EDA cells and inspect the five checks, their plots, and the written split-integrity conclusions.

**Acceptance criteria:**
- [ ] Class counts or proportions are shown overall and within `train` and `test`, with a short written conclusion on whether the positive and negative classes are balanced.
- [ ] Positive and negative review counts by `start_year` are shown for train and for test, with a short written conclusion on whether year distributions and polarity ratios are comparable.
- [ ] Positive and negative review counts per unique `tconst` are examined for train and for test, and the notebook states title overlap between splits and whether any titles are nearly uniform in polarity.
- [ ] Review length is measured as character count, and length distributions are shown for positive and negative reviews in both splits, with a short written conclusion.
- [ ] The notebook shows the relationship between title `average_rating` and review polarity (`pos`), with a short written conclusion.
- [ ] Each of the five conclusions addresses split integrity: leakage and systematic bias.
- [ ] The checks use the official `ds_part` split and do not re-split.
- [ ] The two rows with missing `average_rating` and `votes` remain in the dataset.
- [ ] Any plot for these checks uses matplotlib or seaborn.
- [ ] No extra EDA beyond the five required checks is added as required work.

---

## 04: Clean review text

**GitHub issue:** [#10](https://github.com/gcaldo/sprint17/issues/10)

**What to build:** A deterministic `clean_text` path that applies the five explicit preprocessing steps to the `review` column, using NLTK English stopwords downloaded once, and that can be applied identically to train, test, and later custom reviews.

**Blocked by:** 03 ([#9](https://github.com/gcaldo/sprint17/issues/9)).

**Notebook section:** 4. Data preprocessing for models

**Demo path:** Run the cleaning cells and inspect a before/after sample, confirmation that the stopword list was downloaded once, and a repeat call that returns the same cleaned string.

**Acceptance criteria:**
- [ ] Cleaning lowercases text, removes HTML tags, keeps only letters and spaces, collapses whitespace, and removes NLTK English stopwords, in that order.
- [ ] The NLTK English stopword list is downloaded once in the notebook.
- [ ] The explicit steps are applied to the `review` column.
- [ ] The same `clean_text` path is used for train and test reviews.
- [ ] Cleaning the same string twice yields the same result.
- [ ] Metadata columns are not used as classifier inputs.

---

## 05: Train and save the three models

**GitHub issue:** [#11](https://github.com/gcaldo/sprint17/issues/11)

**What to build:** Official train and test partitions from `ds_part`, TF-IDF features from cleaned review text only, three fitted models, reported best parameters, and the three fitted models saved with joblib. Logistic Regression and LightGBM use GridSearchCV; Multinomial Naive Bayes uses default parameters. The classifier uses review text only.

**Blocked by:** 04 ([#10](https://github.com/gcaldo/sprint17/issues/10)).

**Notebook section:** 5. Model training

**Demo path:** Run the split, vectorizer, training, and save cells. Inspect train/test counts, train-only TF-IDF fit, the grids, `random_state=42`, printed best parameters, and three joblib artifacts under `models/`.

**Acceptance criteria:**
- [ ] Train and test partitions come from `ds_part` values `train` and `test`.
- [ ] Features are TF-IDF vectors of cleaned review text only.
- [ ] The vectorizer is fitted on the training split only.
- [ ] Metadata is not included in the classifier features.
- [ ] The test split is transformed with the training-fitted vectorizer.
- [ ] Logistic Regression is trained on the official training split only, with GridSearchCV over `C` [0.1, 1, 10], `penalty` ['l2'], `solver` ['lbfgs'], and 3-fold CV on the training set.
- [ ] LightGBM is trained on the official training split only, with GridSearchCV over `n_estimators` [100, 200], `learning_rate` [0.05, 0.1], `num_leaves` [31, 63], and 3-fold CV on the training set.
- [ ] Multinomial Naive Bayes is trained on the official training split only, with default parameters and no extra hyperparameter search.
- [ ] Grid search, LightGBM, and any other step with randomness use `random_state=42`.
- [ ] Best parameters are reported for both grid searches.
- [ ] No BERT or other deep-learning model is trained.
- [ ] All three fitted models are saved with joblib under `models/`.
- [ ] Each saved artifact can be loaded back as the corresponding fitted model or Pipeline.

---

## 06: Evaluate the three models on the official test set

**GitHub issue:** [#12](https://github.com/gcaldo/sprint17/issues/12)

**What to build:** Official test-set metrics for Logistic Regression, LightGBM, and Multinomial Naive Bayes: accuracy, precision, recall, F1, and confusion matrix, with F1 judged on the negative class.

**Blocked by:** 05 ([#11](https://github.com/gcaldo/sprint17/issues/11)).

**Notebook section:** 6. Model evaluation

**Demo path:** Run the evaluation cells and inspect accuracy, precision, recall, negative-class F1, the confusion matrix, and whether F1 meets 0.85 for each model.

**Acceptance criteria:**
- [ ] Evaluation uses the official test split only.
- [ ] Accuracy, precision, recall, F1, and confusion matrix are reported for each of the three models.
- [ ] F1 is computed for the negative class (`sp` = `neg`, `pos` = 0).
- [ ] Precision and recall are reported for the negative class as well as any other reported class view.
- [ ] Predictions come from the matching model trained on the official training split.
- [ ] The notebook states each model's negative-class F1 and whether it is at least 0.85.

---

## 07: Classify custom reviews and compare with the test set

**GitHub issue:** [#13](https://github.com/gcaldo/sprint17/issues/13)

**What to build:** Six hand-written custom reviews, classified by all three trained models through the same preprocessing and vectorization path used for the test set, plus a written comparison of those predictions against the official test-set results.

**Blocked by:** 05 ([#11](https://github.com/gcaldo/sprint17/issues/11)), 06 ([#12](https://github.com/gcaldo/sprint17/issues/12)).

**Notebook section:** 7. Custom reviews; 8. Evaluation of custom reviews

**Demo path:** Run the custom-review and comparison cells. Inspect the six review texts, the prediction table, and the written findings that set those predictions next to the official test-set metrics.

**Acceptance criteria:**
- [ ] Exactly six custom reviews are written: two clearly positive, two clearly negative, and two mixed.
- [ ] All three trained models classify all six reviews.
- [ ] Custom reviews go through the same `clean_text` and vectorization path as the test set.
- [ ] Custom reviews are not used for training.
- [ ] The notebook compares custom-review predictions with the official test-set results for all three models.
- [ ] Differences are reported and explained.

---

## 08: Write conclusions and confirm a sequential notebook run

**GitHub issue:** [#14](https://github.com/gcaldo/sprint17/issues/14)

**What to build:** Final findings that name the model with the highest F1 on the negative class, state whether the pass mark was met, and record observations about split integrity and model behavior. The notebook then runs sequentially from a fresh kernel without errors.

**Blocked by:** 03 ([#9](https://github.com/gcaldo/sprint17/issues/9)), 05 ([#11](https://github.com/gcaldo/sprint17/issues/11)), 06 ([#12](https://github.com/gcaldo/sprint17/issues/12)), 07 ([#13](https://github.com/gcaldo/sprint17/issues/13)).

**Notebook section:** 9. Conclusions; whole notebook (Order of Work 1–9)

**Demo path:** Read the conclusions section, then restart the kernel and run every notebook cell from top to bottom. Confirm the run finishes without errors and that the nine Order of Work sections appear in sequence.

**Acceptance criteria:**
- [ ] Conclusions name which model achieved the highest F1 on the negative class.
- [ ] Conclusions state whether at least one model reached F1 of at least 0.85 on the official test set for the negative class.
- [ ] Conclusions include observations about split integrity, drawing on the five EDA checks.
- [ ] Conclusions include observations about model behavior, drawing on test-set metrics and the custom-review comparison.
- [ ] A sequential run from a fresh kernel completes without errors.
- [ ] Cells appear in the nine-step Order of Work.
- [ ] Code is clean and free of duplicated cleaning, vectorization, or evaluation logic.
- [ ] The run uses the Python and packages from `environment.yml`.
- [ ] The three joblib files under `models/` are present after the sequential run.
- [ ] Re-running the sequential notebook with `random_state=42` reproduces the reported best parameters and official test-set metrics.
