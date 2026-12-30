# Sprint 17 tickets

Tracer-bullet tickets for the Film Junky Union IMDb sentiment notebook. Each ticket is a narrow, inspectable slice of `sprint17_sentiment.ipynb`. Blocking edges are listed on every ticket. GitHub issues are not published from this file.

Sources: `docs/Sprint-17-Scope.md`, `docs/Sprint-17-Design.md`, `docs/Sprint-17-Decisions.md`, `docs/Sprint-17-Glossary.md`, `docs/briefing.pdf`, `environment.yml`. Settled decisions in those files override the briefing where they differ (`ds_part` values `train` / `test`; BERT out of scope; LightGBM in place of scikit-learn Gradient Boosting; F1 on the negative class).

The `to-tickets` skill is not installed in this repository. This file follows that approach: vertical slices, blocking edges, a demo path per ticket, and acceptance criteria that fail before the ticket is done. The assignment asked for one `tickets.md` at the repo root, so tickets live here rather than as GitHub issues or `.scratch/` files.

## How to read a ticket

- **Blocked by** is the set of tickets that must finish first. A ticket with no blockers can start immediately.
- **Notebook section** is the recommended notebook structure in `docs/Sprint-17-Design.md`.
- **Contracts and interfaces** name the data contracts and function interfaces from `docs/Sprint-17-Design.md` that the ticket owns or consumes. If the design defines no interface for that work, the ticket says so and names the data contract it owns or consumes.
- **Scope elements** name the matching lines in `docs/Sprint-17-Scope.md` and the settled decisions.
- **Demo path** is what Aldo can inspect when the ticket is done.

Work the frontier: any ticket whose blockers are done. Tickets 04–08 can run in parallel after 03. Tickets 11–13 can run in parallel after 10. Tickets 15–17 can run in parallel after their matching training ticket.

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

| ID | Title | Blocked by | Notebook section |
| --- | --- | --- | --- |
| 01 | Create the notebook and load IMDb reviews | None | 1. Load data |
| 02 | Convert types, drop identical full-row duplicates, keep missing metadata | 01 | 2. Data preprocessing |
| 03 | Report numerical outliers without changing rows | 02 | 2. Data preprocessing |
| 04 | EDA: class balance overall and within each split | 03 | 3. Exploratory data analysis |
| 05 | EDA: temporal distribution by `start_year` | 03 | 3. Exploratory data analysis |
| 06 | EDA: title-level distribution and split overlap | 03 | 3. Exploratory data analysis |
| 07 | EDA: review length by polarity and split | 03 | 3. Exploratory data analysis |
| 08 | EDA: title `average_rating` versus review polarity | 03 | 3. Exploratory data analysis |
| 09 | Clean review text with the explicit preprocessing steps | 04, 05, 06, 07, 08 | 4. Data preprocessing for models |
| 10 | Split by `ds_part` and vectorize cleaned text with TF-IDF | 09 | 5. Model training |
| 11 | Train Logistic Regression with GridSearchCV | 10 | 5. Model training |
| 12 | Train LightGBM with GridSearchCV | 10 | 5. Model training |
| 13 | Train Multinomial Naive Bayes with default parameters | 10 | 5. Model training |
| 14 | Save the three fitted models under `models/` with joblib | 11, 12, 13 | 5. Model training |
| 15 | Evaluate Logistic Regression on the official test set | 10, 11 | 6. Model evaluation |
| 16 | Evaluate LightGBM on the official test set | 10, 12 | 6. Model evaluation |
| 17 | Evaluate Multinomial Naive Bayes on the official test set | 10, 13 | 6. Model evaluation |
| 18 | Write six custom reviews and classify them with all three models | 09, 10, 11, 12, 13 | 7. Custom reviews |
| 19 | Compare custom-review predictions with official test-set results | 15, 16, 17, 18 | 8. Evaluation of custom reviews |
| 20 | Write conclusions, including highest negative-class F1 | 04, 05, 06, 07, 08, 15, 16, 17, 19 | 9. Conclusions |
| 21 | Run the notebook sequentially without errors | 14, 20 | Whole notebook (Order of Work 1–9) |

---

## 01: Create the notebook and load IMDb reviews

**What to build:** A from-scratch notebook at the repository root that loads the IMDb reviews file, inspects it, and leaves the official train/test split intact.

**Blocked by:** None (can start immediately).

**Notebook section:** 1. Load data

**Contracts and interfaces:**
- Interface owned: `load_imdb_data(path: str = "datasets/imdb_reviews.tsv") -> pd.DataFrame`. Must preserve the official split (`train` / `test`) and return at least `review`, `pos`, and `ds_part`.
- Interfaces consumed: none. This ticket can start immediately.
- Data contract owned: Raw load. Input is the path to `datasets/imdb_reviews.tsv`. Output is a DataFrame with at least `review`, `pos`, `ds_part`, plus the other columns present in the file. Official split preserved. Shape and dtypes inspected.
- Forbidden: re-splitting randomly; dropping required columns without documentation.

**Scope elements:**
- Objective: Film Junky Union automatic detection of negative movie reviews; classify IMDb reviews as positive or negative.
- Deliverable: one notebook, started from scratch, `sprint17_sentiment.ipynb` at the repository root, loading `datasets/imdb_reviews.tsv`.
- Order of Work step 1: load data; check shape; call `info()`; display sample rows; compute descriptive statistics for all numerical columns.
- In scope: load `datasets/imdb_reviews.tsv` and use the official `ds_part` split without modification. File values are `train` and `test`.
- Dataset: file `datasets/imdb_reviews.tsv`; source Large Movie Review Dataset, Maas et al., ACL 2011; required modeling columns `review`, `pos`, `ds_part`. Official split must be used without re-splitting.
- Tech stack: Python 3.9 and packages from `environment.yml`; pandas.
- Decisions: deliverable, official split, environment.

**Demo path:** Open the notebook, run the load cells, and inspect shape, `info()`, sample rows, descriptive statistics for every numerical column, and the `ds_part` value counts (`train` / `test`).

**Acceptance criteria:**
- [ ] `sprint17_sentiment.ipynb` exists at the repository root and was started from scratch.
- [ ] The notebook loads `datasets/imdb_reviews.tsv`.
- [ ] The load cells print the DataFrame shape, the output of `info()`, and sample rows.
- [ ] Descriptive statistics are computed for all numerical columns.
- [ ] `ds_part` still contains only `train` and `test`; the notebook does not re-split the data.
- [ ] The loaded frame includes at least `review`, `pos`, and `ds_part`.
- [ ] The notebook runs under the Python and packages pinned in `environment.yml`.
- [ ] The notebook identifies the dataset as the Large Movie Review Dataset (Maas et al., ACL 2011) loaded from `datasets/imdb_reviews.tsv`.
- [ ] The notebook states the Film Junky Union goal: automatic detection of negative movie reviews.

---

## 02: Convert types, drop identical full-row duplicates, keep missing metadata

**What to build:** A preprocessed DataFrame whose types are usable for later numeric work, with identical full-row duplicates removed and counted, and with the two missing-metadata rows still present and reported.

**Blocked by:** 01.

**Notebook section:** 2. Data preprocessing

**Contracts and interfaces:**
- Interface owned: none. `docs/Sprint-17-Design.md` defines no function interface for type conversion, identical full-row removal, or missing-metadata handling.
- Interfaces consumed: `load_imdb_data` from ticket 01.
- Data contract owned: Data preprocessing (general), types / identical full-row duplicates / missing-metadata portion. Input is the loaded DataFrame. Output is a DataFrame with types converted and identical full-row duplicates removed. Count of identical full rows reported. The two missing-metadata rows kept and reported.
- Forbidden: dropping or imputing the two missing `average_rating` / `votes` rows; removing near-duplicates that are not identical full rows; altering `ds_part`.

**Scope elements:**
- Order of Work step 2, first half: convert data types where needed; remove only identical full rows and report the count; keep the two rows with missing `average_rating` and `votes`; report that missing metadata; do not drop those rows; do not impute missing values.
- Decisions: duplicates; missing metadata.
- Glossary: identical full-row duplicate; missing metadata.

**Demo path:** Run the preprocessing cells and inspect converted dtypes, the reported identical-full-row count, the missing-metadata report, and confirmation that those two rows remain and `ds_part` is unchanged.

**Acceptance criteria:**
- [ ] Data types are converted where needed, including numeric conversion of `start_year`, `runtime_minutes`, `average_rating`, `votes`, `rating`, and `pos`, with non-numeric sentinels such as `\N` handled without dropping the two missing-metadata rows.
- [ ] Only identical full rows are removed.
- [ ] The count of removed identical full rows is reported.
- [ ] The two rows with missing `average_rating` and `votes` are still in the frame.
- [ ] That missing metadata is reported.
- [ ] Those two rows are not dropped and their missing values are not imputed.
- [ ] `ds_part` is not altered.

---

## 03: Report numerical outliers without changing rows

**What to build:** An outlier report for the specified numerical columns, using the specified methods, with counts and a short description of extreme values, and with no row removed or modified because of an outlier.

**Blocked by:** 02.

**Notebook section:** 2. Data preprocessing

**Contracts and interfaces:**
- Interface owned: none. `docs/Sprint-17-Design.md` defines no function interface for outlier detection or outlier reporting.
- Interfaces consumed: none of the named design functions. This ticket consumes the preprocessed DataFrame produced under the Data preprocessing (general) contract in ticket 02, which itself consumed `load_imdb_data`.
- Data contract owned: Data preprocessing (general), outlier portion. Outliers detected and reported only.
- Forbidden: removing or modifying outliers.

**Scope elements:**
- Order of Work step 2, outlier detection on numerical columns, report findings only:
  - Box plots for `average_rating` and `rating`.
  - Percentile method (1st and 99th percentiles) for `start_year`.
  - Percentile method (1st and 99th percentiles) for `votes` and for review length (character count).
  - IQR method for `runtime_minutes` (after conversion to numeric).
- Report the number of outliers found for each column and include a short description of the extreme values.
- Tech stack: matplotlib and seaborn for the required plots.
- Order of Work step 2: outlier detection on numerical columns; report findings only.

**Demo path:** Run the outlier cells and inspect the box plots, the percentile and IQR counts, the short descriptions of extreme values, and a row count that matches the post-duplicate frame from ticket 02.

**Acceptance criteria:**
- [ ] Box plots are shown for `average_rating` and `rating`, using matplotlib or seaborn.
- [ ] `start_year` outliers are reported with the 1st and 99th percentile method.
- [ ] `votes` outliers are reported with the 1st and 99th percentile method.
- [ ] Review-length (character count) outliers are reported with the 1st and 99th percentile method.
- [ ] `runtime_minutes` outliers are reported with the IQR method after numeric conversion.
- [ ] Each reported column includes the outlier count and a short description of the extreme values.
- [ ] No outlier row is removed or modified.

---

## 04: EDA: class balance overall and within each split

**What to build:** The first split-integrity EDA check: class balance overall and within each `ds_part` split, plus a written conclusion on whether the positive and negative classes are balanced.

**Blocked by:** 03.

**Notebook section:** 3. Exploratory data analysis

**Contracts and interfaces:**
- Interface owned: `explore_data(df: pd.DataFrame) -> None`, check 1 of 5. EDA uses metadata. Produce a visualization and a written conclusion for this check.
- Interfaces consumed: none of the modeling interfaces. Consumes the preprocessed DataFrame from tickets 02 and 03.
- Data contract owned: EDA, check 1. Input is the preprocessed DataFrame. Output includes a visualization and a written conclusion. Conclusions must address split integrity.
- Forbidden: skipping this check; drawing a conclusion that ignores train/test differences.

**Scope elements:**
- Order of Work step 3.
- EDA Objectives check 1: class balance overall and within each split (`ds_part`). State whether the positive and negative classes are balanced.
- Each check must produce a short written conclusion. No additional EDA is required.
- In scope: EDA focused on split integrity; EDA uses metadata.
- EDA purpose: confirm that the official train/test split does not leak information and does not introduce systematic bias.
- Tech stack: matplotlib and seaborn for the required EDA plots.
- Glossary: class imbalance; official train/test split.

**Demo path:** Run the class-balance cells and inspect the overall and per-split counts or plots, plus the written conclusion on balance.

**Acceptance criteria:**
- [ ] Class counts or proportions are shown overall and within `train` and `test`.
- [ ] A short written conclusion states whether the positive and negative classes are balanced.
- [ ] The conclusion addresses split integrity: leakage and systematic bias.
- [ ] The check uses the official `ds_part` split and does not re-split.
- [ ] Any plot for this check uses matplotlib or seaborn.
- [ ] No extra EDA beyond the five required checks is added as required work.

---

## 05: EDA: temporal distribution by `start_year`

**What to build:** The second split-integrity EDA check: number of positive and negative reviews by `start_year` for train and for test, plus a written conclusion on whether year distributions and polarity ratios are comparable.

**Blocked by:** 03.

**Notebook section:** 3. Exploratory data analysis

**Contracts and interfaces:**
- Interface owned: `explore_data(df: pd.DataFrame) -> None`, check 2 of 5. EDA uses metadata. Produce a visualization and a written conclusion for this check.
- Interfaces consumed: none of the modeling interfaces. Consumes the preprocessed DataFrame from tickets 02 and 03.
- Data contract owned: EDA, check 2. Conclusions must address split integrity.
- Forbidden: skipping this check; drawing a conclusion that ignores train/test differences.

**Scope elements:**
- EDA Objectives check 2: temporal distribution of positive and negative reviews by `start_year` for the train set and for the test set. Confirm that the year distributions and polarity ratios are comparable between train and test.
- Short written conclusion required.
- EDA uses metadata (`start_year`).
- EDA purpose: confirm that the official train/test split does not leak information and does not introduce systematic bias.
- Tech stack: matplotlib and seaborn for the required EDA plots.

**Demo path:** Run the temporal cells and inspect the train and test year plots or tables, plus the written conclusion on comparability.

**Acceptance criteria:**
- [ ] Positive and negative review counts by `start_year` are shown for the train set and for the test set.
- [ ] A short written conclusion states whether year distributions and polarity ratios are comparable between train and test.
- [ ] The conclusion addresses split integrity: leakage and systematic bias.
- [ ] Any plot for this check uses matplotlib or seaborn.

---

## 06: EDA: title-level distribution and split overlap

**What to build:** The third split-integrity EDA check: positive and negative reviews per unique title (`tconst`) in train and in test, plus a written conclusion on title overlap between splits and whether any titles are nearly uniform in polarity.

**Blocked by:** 03.

**Notebook section:** 3. Exploratory data analysis

**Contracts and interfaces:**
- Interface owned: `explore_data(df: pd.DataFrame) -> None`, check 3 of 5. EDA uses metadata. Produce a visualization and a written conclusion for this check.
- Interfaces consumed: none of the modeling interfaces. Consumes the preprocessed DataFrame from tickets 02 and 03.
- Data contract owned: EDA, check 3. Conclusions must address split integrity.
- Forbidden: skipping this check; drawing a conclusion that ignores train/test differences.

**Scope elements:**
- EDA Objectives check 3: number of positive and negative reviews per unique title (`tconst`) in the train set and in the test set. Confirm the extent to which the same titles appear in both splits and whether any titles are nearly uniform in polarity.
- Short written conclusion required.
- EDA uses metadata (`tconst`).
- EDA purpose: confirm that the official train/test split does not leak information and does not introduce systematic bias.
- Tech stack: matplotlib and seaborn for the required EDA plots.

**Demo path:** Run the title-level cells and inspect per-title polarity in each split, the overlap finding, and the written conclusion.

**Acceptance criteria:**
- [ ] Positive and negative review counts per unique `tconst` are examined for train and for test.
- [ ] The notebook states the extent to which the same titles appear in both splits.
- [ ] The notebook states whether any titles are nearly uniform in polarity.
- [ ] A short written conclusion covers those findings.
- [ ] The conclusion addresses split integrity: leakage and systematic bias, including title overlap between train and test.
- [ ] Any plot for this check uses matplotlib or seaborn.

---

## 07: EDA: review length by polarity and split

**What to build:** The fourth split-integrity EDA check: review length distribution (character count) for positive and negative reviews in both splits, plus a written conclusion.

**Blocked by:** 03.

**Notebook section:** 3. Exploratory data analysis

**Contracts and interfaces:**
- Interface owned: `explore_data(df: pd.DataFrame) -> None`, check 4 of 5. EDA uses metadata. Produce a visualization and a written conclusion for this check.
- Interfaces consumed: none of the modeling interfaces. Consumes the preprocessed DataFrame from tickets 02 and 03.
- Data contract owned: EDA, check 4. Conclusions must address split integrity.
- Forbidden: skipping this check; drawing a conclusion that ignores train/test differences.

**Scope elements:**
- EDA Objectives check 4: review length distribution (character count) for positive and negative reviews in both splits.
- Short written conclusion required.
- EDA purpose: confirm that the official train/test split does not leak information and does not introduce systematic bias.
- Tech stack: matplotlib and seaborn for the required EDA plots.

**Demo path:** Run the review-length cells and inspect the length distributions by polarity and split, plus the written conclusion.

**Acceptance criteria:**
- [ ] Review length is measured as character count.
- [ ] Length distributions are shown for positive and negative reviews in both splits.
- [ ] A short written conclusion addresses the observed length patterns and any train/test difference.
- [ ] The conclusion addresses split integrity: leakage and systematic bias.
- [ ] Any plot for this check uses matplotlib or seaborn.

---

## 08: EDA: title `average_rating` versus review polarity

**What to build:** The fifth split-integrity EDA check: the relationship between title `average_rating` and review polarity (`pos`), plus a written conclusion. The two missing-metadata rows stay in the dataset.

**Blocked by:** 03.

**Notebook section:** 3. Exploratory data analysis

**Contracts and interfaces:**
- Interface owned: `explore_data(df: pd.DataFrame) -> None`, check 5 of 5. EDA uses metadata. Produce a visualization and a written conclusion for this check.
- Interfaces consumed: none of the modeling interfaces. Consumes the preprocessed DataFrame from tickets 02 and 03.
- Data contract owned: EDA, check 5. The two missing-metadata rows remain available; this check may omit them from a plot that needs `average_rating`, and must not drop them from the dataset.
- Forbidden: skipping this check; dropping or imputing the two missing-metadata rows.

**Scope elements:**
- EDA Objectives check 5: relationship between title `average_rating` and review polarity (`pos`).
- Short written conclusion required.
- EDA uses metadata (`average_rating`).
- Keep the two rows with missing `average_rating` and `votes`.
- EDA purpose: confirm that the official train/test split does not leak information and does not introduce systematic bias.
- Tech stack: matplotlib and seaborn for the required EDA plots.

**Demo path:** Run the `average_rating` cells and inspect the relationship plot or table, the written conclusion, and confirmation that the two missing-metadata rows are still in the frame.

**Acceptance criteria:**
- [ ] The notebook shows the relationship between title `average_rating` and review polarity (`pos`).
- [ ] A short written conclusion addresses that relationship.
- [ ] The conclusion addresses split integrity: leakage and systematic bias.
- [ ] The two rows with missing `average_rating` and `votes` remain in the dataset.
- [ ] Any plot for this check uses matplotlib or seaborn.

---

## 09: Clean review text with the explicit preprocessing steps

**What to build:** A deterministic `clean_text` path that applies the five explicit steps to the `review` column, using NLTK English stopwords downloaded once, and that can be applied identically to train, test, and later custom reviews.

**Blocked by:** 04, 05, 06, 07, 08.

**Notebook section:** 4. Data preprocessing for models

**Contracts and interfaces:**
- Interface owned: `clean_text(text: str) -> str`. Applies the explicit preprocessing steps. The NLTK English stopword list is downloaded once. Must be deterministic.
- Interfaces consumed: none of the modeling interfaces. Reads the `review` column from the preprocessed DataFrame produced after tickets 02 and 03.
- Data contract owned: Text preprocessing for models. Input is a series of raw review strings. Output is a series of cleaned strings. Deterministic; identical steps for train, test, and custom reviews; NLTK English stopwords downloaded once.
- Forbidden: applying different cleaning to different splits; non-deterministic transformations.

**Scope elements:**
- Order of Work step 4.
- Explicit Pre-processing Steps, in order: lowercase; remove HTML tags; remove punctuation and non-alphanumeric characters, retaining only letters and spaces; collapse consecutive whitespace; remove English stopwords using NLTK's English stopword list, downloaded once.
- Resulting cleaned text must be deterministic and applied identically to training data, test data, and any custom reviews.
- In scope: explicit text preprocessing before vectorization.
- Decisions: text cleaning.
- Glossary: stopwords.
- Tech stack: nltk.

**Demo path:** Run the cleaning cells and inspect a before/after sample, confirmation that the stopword list was downloaded once, and a repeat call that returns the same cleaned string.

**Acceptance criteria:**
- [ ] Cleaning lowercases text, removes HTML tags, keeps only letters and spaces, collapses whitespace, and removes NLTK English stopwords, in that order.
- [ ] The NLTK English stopword list is downloaded once in the notebook.
- [ ] The explicit steps are applied to the `review` column.
- [ ] The same `clean_text` path is used for train and test reviews.
- [ ] Cleaning the same string twice yields the same result.
- [ ] Metadata columns are not used as classifier inputs.

---

## 10: Split by `ds_part` and vectorize cleaned text with TF-IDF

**What to build:** Official train and test partitions taken from `ds_part`, and TF-IDF features from cleaned review text only, with the vectorizer fitted on the training split only.

**Blocked by:** 09.

**Notebook section:** 5. Model training

**Contracts and interfaces:**
- Interface owned: `build_vectorizer() -> sklearn.feature_extraction.text.TfidfVectorizer`. Must be fitted only on training data. Classifier features come from review text only.
- Interfaces consumed: `clean_text` from ticket 09.
- Data contract owned: Vectorized features. Input is cleaned review text (train fit, others transform). Output is a sparse matrix (TF-IDF). Vectorizer fitted only on training data. Classifier uses review text only.
- Forbidden: fitting the vectorizer on full data or on test/custom reviews; feeding metadata into the classifier; re-splitting.

**Scope elements:**
- In scope: feature extraction with TF-IDF from review text only; official `ds_part` split without modification.
- Design data flow step 5: split via `ds_part` (`train` / `test`), vectorize review text (fit on train only).
- Preferred pattern: fit vectorizers only on the training split; prefer sklearn Pipelines.
- Glossary: TF-IDF; vectorization; sparse matrix; feature; official train/test split.
- Tech stack: scikit-learn.
- Briefing evaluation: text transformed into vectors.

**Demo path:** Run the split and vectorizer cells and inspect train/test row counts matching `ds_part`, a sparse TF-IDF matrix built from review text only, and confirmation that fit used the training split only.

**Acceptance criteria:**
- [ ] Train and test partitions come from `ds_part` values `train` and `test`.
- [ ] Features are TF-IDF vectors of cleaned review text only.
- [ ] The vectorizer is fitted on the training split only.
- [ ] Metadata is not included in the classifier features.
- [ ] The test split is transformed with the training-fitted vectorizer.

---

## 11: Train Logistic Regression with GridSearchCV

**What to build:** A fitted Logistic Regression model (preferably a Pipeline) selected by GridSearchCV on the training split, with the scope grid, 3-fold CV, `random_state=42`, and the best parameters reported.

**Blocked by:** 10.

**Notebook section:** 5. Model training

**Contracts and interfaces:**
- Interface owned: `train_models(X_train, y_train) -> dict[str, sklearn.base.BaseEstimator]`, Logistic Regression portion. GridSearchCV with the scope grid. Report best parameters. `random_state=42`.
- Interfaces consumed: `build_vectorizer` from ticket 10; `clean_text` from ticket 09, directly or through a Pipeline.
- Data contract owned: Model training, Logistic Regression portion. Input is training features and labels. Output is a fitted model. Every step with randomness uses `random_state=42`.
- Forbidden: training with a different seed; feeding metadata into the classifier; hyperparameter search beyond the defined grid.

**Scope elements:**
- Order of Work step 5, Logistic Regression.
- Models and Hyperparameter Search: Logistic Regression with GridSearchCV; `C`: [0.1, 1, 10]; `penalty`: ['l2']; `solver`: ['lbfgs']; 3-fold on the training set; best parameters reported; `random_state=42`.
- Classifier uses review text only.
- Decisions: models; reproducibility.
- Glossary: Logistic Regression; GridSearchCV; random_state; Pipeline.
- Out of scope: BERT; hyperparameter search beyond the defined grids.
- Tech stack: scikit-learn.
- Objective: complete, reproducible machine-learning solution.

**Demo path:** Run the Logistic Regression training cells and inspect the grid, the 3-fold search, `random_state=42`, and the printed best parameters.

**Acceptance criteria:**
- [ ] Logistic Regression is trained on the official training split only.
- [ ] GridSearchCV uses `C` [0.1, 1, 10], `penalty` ['l2'], `solver` ['lbfgs'], and 3-fold CV on the training set.
- [ ] Grid search uses `random_state=42`.
- [ ] Best parameters are reported.
- [ ] The classifier uses review text features only.
- [ ] No BERT or other deep-learning model is trained.

---

## 12: Train LightGBM with GridSearchCV

**What to build:** A fitted LightGBM model (preferably a Pipeline) selected by GridSearchCV on the training split, with the settled 3-fold grid, `random_state=42`, and the best parameters reported.

**Blocked by:** 10.

**Notebook section:** 5. Model training

**Contracts and interfaces:**
- Interface owned: `train_models(X_train, y_train) -> dict[str, sklearn.base.BaseEstimator]`, LightGBM portion. GridSearchCV with the LightGBM grid. Report best parameters. `random_state=42` on LightGBM and on grid search.
- Interfaces consumed: `build_vectorizer` from ticket 10; `clean_text` from ticket 09, directly or through a Pipeline.
- Data contract owned: Model training, LightGBM portion.
- Forbidden: training with a different seed; a grid other than the settled LightGBM grid; feeding metadata into the classifier.

**Scope elements:**
- Order of Work step 5, LightGBM.
- Models and Hyperparameter Search: LightGBM with GridSearchCV; `n_estimators`: [100, 200]; `learning_rate`: [0.05, 0.1]; `num_leaves`: [31, 63]; 3-fold on the training set; best parameters reported; `random_state=42`.
- Decisions: LightGBM in place of scikit-learn Gradient Boosting; LightGBM grid; reproducibility; `environment.yml` already pins `lightgbm==3.3.1`.
- Glossary: LightGBM; GridSearchCV; random_state.
- Tech stack: lightgbm; scikit-learn.
- Objective: complete, reproducible machine-learning solution.

**Demo path:** Run the LightGBM training cells and inspect the 3-fold grid, `random_state=42`, and the printed best parameters.

**Acceptance criteria:**
- [ ] LightGBM is trained on the official training split only.
- [ ] GridSearchCV uses `n_estimators` [100, 200], `learning_rate` [0.05, 0.1], `num_leaves` [31, 63], and 3-fold CV on the training set.
- [ ] LightGBM and grid search use `random_state=42`.
- [ ] Best parameters are reported.
- [ ] The classifier uses review text features only.

---

## 13: Train Multinomial Naive Bayes with default parameters

**What to build:** A fitted Multinomial Naive Bayes model on the official training split, using default parameters, with review text features only.

**Blocked by:** 10.

**Notebook section:** 5. Model training

**Contracts and interfaces:**
- Interface owned: `train_models(X_train, y_train) -> dict[str, sklearn.base.BaseEstimator]`, Multinomial Naive Bayes portion. Default parameters.
- Interfaces consumed: `build_vectorizer` from ticket 10; `clean_text` from ticket 09, directly or through a Pipeline.
- Data contract owned: Model training, Multinomial Naive Bayes portion.
- Forbidden: feeding metadata into the classifier; training on the test split or on custom reviews.

**Scope elements:**
- Order of Work step 5, additional model.
- Models and Hyperparameter Search: Multinomial Naive Bayes with default parameters.
- In scope: one additional model, Multinomial Naive Bayes with default parameters.
- Decisions: models.
- Classifier uses review text only.
- Tech stack: scikit-learn.
- If this training step uses randomness, it uses `random_state=42`.

**Demo path:** Run the Naive Bayes training cells and inspect that the model is fitted on the training split with default parameters.

**Acceptance criteria:**
- [ ] Multinomial Naive Bayes is trained on the official training split only.
- [ ] Default parameters are used; no extra hyperparameter search is run for this model.
- [ ] The classifier uses review text features only.
- [ ] If this training step uses randomness, it uses `random_state=42`.

---

## 14: Save the three fitted models under `models/` with joblib

**What to build:** The three fitted models (or Pipelines) serialized with joblib under `models/`.

**Blocked by:** 11, 12, 13.

**Notebook section:** 5. Model training

**Contracts and interfaces:**
- Interface owned: `save_models(models: dict, path: str = "models") -> None`. Serialize the three fitted models or Pipelines with joblib under `models/`.
- Interfaces consumed: `train_models` from tickets 11, 12, and 13.
- Data contract owned: Model training, persistence portion. Fitted models saved under `models/` with joblib.
- Forbidden: leaving fitted models unsaved; saving models outside `models/`.

**Scope elements:**
- Order of Work step 5: after training, save the three fitted models under `models/` with joblib.
- In scope: save the three fitted models under `models/` with joblib.
- Success criteria: the three fitted models are saved under `models/` with joblib.
- Decisions: model persistence.
- Glossary: joblib.
- Tech stack: joblib.

**Demo path:** After training, list `models/` and confirm three joblib artifacts for Logistic Regression, LightGBM, and Multinomial Naive Bayes.

**Acceptance criteria:**
- [ ] All three fitted models are saved with joblib.
- [ ] The files live under `models/`.
- [ ] Each saved artifact can be loaded back as the corresponding fitted model or Pipeline.

---

## 15: Evaluate Logistic Regression on the official test set

**What to build:** Official test-set metrics for Logistic Regression: accuracy, precision, recall, F1, and confusion matrix, with F1 judged on the negative class.

**Blocked by:** 10, 11.

**Notebook section:** 6. Model evaluation

**Contracts and interfaces:**
- Interface owned: `evaluate_model(model, X_test, y_test) -> dict` for Logistic Regression. Returns accuracy, precision, recall, f1, and confusion matrix. F1 for the negative class (`sp` = `neg`, `pos` = 0). Compatible with the course-provided `evaluate_model()` signature. Called only on the official test set for primary results.
- Interfaces consumed: `train_models` from ticket 11; `build_vectorizer` from ticket 10; `clean_text` from ticket 09 when the model is not a Pipeline that already includes cleaning.
- Data contracts owned: Model predictions and Model evaluation, Logistic Regression. Predictions from the model trained on the official training split. Metrics on the official test set.
- Forbidden: evaluating on training data as the primary metric; omitting any required metric; using a model not trained on the official training split.

**Scope elements:**
- Order of Work step 6, Logistic Regression.
- In scope: evaluate every model on the official test set using accuracy, precision, recall, F1, and confusion matrix. Pass mark is F1 of at least 0.85 for the negative class.
- Success criteria: F1 at least 0.85 on the official test set for the negative class for at least one model (this ticket reports this model's score; ticket 20 names the highest).
- Decisions: pass mark.
- Glossary: F1 score; accuracy; precision; recall; confusion matrix; negative class.
- Tech stack: scikit-learn.
- Models and Hyperparameter Search: all models must be evaluated on the official test set.

**Demo path:** Run the Logistic Regression evaluation cells and inspect accuracy, precision, recall, negative-class F1, the confusion matrix, and whether F1 meets 0.85.

**Acceptance criteria:**
- [ ] Evaluation uses the official test split only.
- [ ] Accuracy, precision, recall, F1, and confusion matrix are reported.
- [ ] F1 is computed for the negative class (`sp` = `neg`, `pos` = 0).
- [ ] Precision and recall are reported for the negative class as well as any other reported class view.
- [ ] Predictions come from the Logistic Regression model trained on the official training split.
- [ ] The notebook states this model's negative-class F1 and whether it is at least 0.85.

---

## 16: Evaluate LightGBM on the official test set

**What to build:** Official test-set metrics for LightGBM: accuracy, precision, recall, F1, and confusion matrix, with F1 judged on the negative class.

**Blocked by:** 10, 12.

**Notebook section:** 6. Model evaluation

**Contracts and interfaces:**
- Interface owned: `evaluate_model(model, X_test, y_test) -> dict` for LightGBM. Same metric set and negative-class F1 rule as ticket 15. Called only on the official test set for primary results.
- Interfaces consumed: `train_models` from ticket 12; `build_vectorizer` from ticket 10; `clean_text` from ticket 09 when the model is not a Pipeline that already includes cleaning.
- Data contracts owned: Model predictions and Model evaluation, LightGBM.
- Forbidden: evaluating on training data as the primary metric; omitting any required metric.

**Scope elements:**
- Order of Work step 6, LightGBM.
- Same official test-set metric list and negative-class F1 pass mark as the other models.
- Decisions: pass mark; LightGBM.
- Tech stack: scikit-learn; lightgbm.
- Models and Hyperparameter Search: all models must be evaluated on the official test set.

**Demo path:** Run the LightGBM evaluation cells and inspect accuracy, precision, recall, negative-class F1, the confusion matrix, and whether F1 meets 0.85.

**Acceptance criteria:**
- [ ] Evaluation uses the official test split only.
- [ ] Accuracy, precision, recall, F1, and confusion matrix are reported.
- [ ] F1 is computed for the negative class (`sp` = `neg`, `pos` = 0).
- [ ] Precision and recall are reported for the negative class as well as any other reported class view.
- [ ] Predictions come from the LightGBM model trained on the official training split.
- [ ] The notebook states this model's negative-class F1 and whether it is at least 0.85.

---

## 17: Evaluate Multinomial Naive Bayes on the official test set

**What to build:** Official test-set metrics for Multinomial Naive Bayes: accuracy, precision, recall, F1, and confusion matrix, with F1 judged on the negative class.

**Blocked by:** 10, 13.

**Notebook section:** 6. Model evaluation

**Contracts and interfaces:**
- Interface owned: `evaluate_model(model, X_test, y_test) -> dict` for Multinomial Naive Bayes. Same metric set and negative-class F1 rule as ticket 15. Called only on the official test set for primary results.
- Interfaces consumed: `train_models` from ticket 13; `build_vectorizer` from ticket 10; `clean_text` from ticket 09 when the model is not a Pipeline that already includes cleaning.
- Data contracts owned: Model predictions and Model evaluation, Multinomial Naive Bayes.
- Forbidden: evaluating on training data as the primary metric; omitting any required metric.

**Scope elements:**
- Order of Work step 6, Multinomial Naive Bayes.
- Same official test-set metric list and negative-class F1 pass mark as the other models.
- Decisions: pass mark; models.
- Tech stack: scikit-learn.
- Models and Hyperparameter Search: all models must be evaluated on the official test set.

**Demo path:** Run the Naive Bayes evaluation cells and inspect accuracy, precision, recall, negative-class F1, the confusion matrix, and whether F1 meets 0.85.

**Acceptance criteria:**
- [ ] Evaluation uses the official test split only.
- [ ] Accuracy, precision, recall, F1, and confusion matrix are reported.
- [ ] F1 is computed for the negative class (`sp` = `neg`, `pos` = 0).
- [ ] Precision and recall are reported for the negative class as well as any other reported class view.
- [ ] Predictions come from the Multinomial Naive Bayes model trained on the official training split.
- [ ] The notebook states this model's negative-class F1 and whether it is at least 0.85.

---

## 18: Write six custom reviews and classify them with all three models

**What to build:** Six hand-written reviews — two clearly positive, two clearly negative, and two mixed — classified by all three trained models through the same preprocessing and vectorization path used for the test set.

**Blocked by:** 09, 10, 11, 12, 13.

**Notebook section:** 7. Custom reviews

**Contracts and interfaces:**
- Interface owned: `classify_custom_reviews(models: dict, reviews: list[str]) -> pd.DataFrame`. Classify the six hand-written reviews with every model. Apply the same preprocessing and vectorization path used for the test set.
- Interfaces consumed: `clean_text` from ticket 09; `build_vectorizer` from ticket 10; `train_models` from tickets 11, 12, and 13.
- Data contracts owned: Custom reviews, and Model predictions for those six reviews. Input is six hand-written review strings. Output is predictions from every trained model.
- Forbidden: training on custom reviews; using a different pipeline.

**Scope elements:**
- Order of Work step 7.
- In scope: write six custom reviews and classify them with all trained models.
- Decisions: six custom reviews, two positive, two negative, two mixed.
- Glossary: custom reviews.
- Success criteria: six custom reviews written and classified by all three models.

**Demo path:** Run the custom-review cells and inspect the six review texts, their intended polarity mix, and a prediction table with one column or row per model.

**Acceptance criteria:**
- [ ] Exactly six custom reviews are written: two clearly positive, two clearly negative, and two mixed.
- [ ] All three trained models classify all six reviews.
- [ ] Custom reviews go through the same `clean_text` and vectorization path as the test set.
- [ ] Custom reviews are not used for training.

---

## 19: Compare custom-review predictions with official test-set results

**What to build:** A written comparison of custom-review predictions against the official test-set results, with an explanation of the differences.

**Blocked by:** 15, 16, 17, 18.

**Notebook section:** 8. Evaluation of custom reviews

**Contracts and interfaces:**
- Interface owned: none. `docs/Sprint-17-Design.md` defines no function interface for comparing custom-review predictions with official test-set results.
- Interfaces consumed: `evaluate_model` from tickets 15, 16, and 17; `classify_custom_reviews` from ticket 18.
- Data contract owned: none new. This ticket consumes the Model evaluation contract outputs from tickets 15–17 and the Custom reviews contract outputs from ticket 18. No new training or vectorizer fit.

**Scope elements:**
- Order of Work step 8: compare the predictions on the custom reviews against the official test-set results and report findings.
- In scope: compare and explain differences between official test-set results and the custom-review predictions.
- Success criteria: differences versus the test set explained.

**Demo path:** Run the comparison cells and inspect the written findings that set custom-review predictions next to the official test-set metrics.

**Acceptance criteria:**
- [ ] The notebook compares custom-review predictions with the official test-set results for all three models.
- [ ] Differences are reported and explained.

---

## 20: Write conclusions, including highest negative-class F1

**What to build:** Final findings that name the model with the highest F1 on the negative class, state whether the pass mark was met, and record observations about split integrity and model behavior.

**Blocked by:** 04, 05, 06, 07, 08, 15, 16, 17, 19.

**Notebook section:** 9. Conclusions

**Contracts and interfaces:**
- Interface owned: none. `docs/Sprint-17-Design.md` defines no function interface for writing conclusions.
- Interfaces consumed: `explore_data` from tickets 04–08; `evaluate_model` from tickets 15–17; `classify_custom_reviews` from ticket 18, through the comparison in ticket 19.
- Data contract owned: none new. This ticket consumes the EDA contract outputs from tickets 04–08, the Model evaluation contract outputs from tickets 15–17, and the Custom reviews comparison from ticket 19. No new model training.

**Scope elements:**
- Order of Work step 9: state the final findings, including which model achieved the highest F1 on the negative class and any observations about split integrity or model behavior.
- Objective and success criteria: F1 of at least 0.85 on the official test set for the negative class for at least one model.
- In scope: draw clear conclusions and findings.
- Briefing evaluation: conclusions and findings.

**Demo path:** Read the conclusions section and confirm it names the highest negative-class F1 model, the pass-mark result, split-integrity observations, and model-behavior observations.

**Acceptance criteria:**
- [ ] Conclusions name which model achieved the highest F1 on the negative class.
- [ ] Conclusions state whether at least one model reached F1 of at least 0.85 on the official test set for the negative class.
- [ ] Conclusions include observations about split integrity, drawing on the five EDA checks.
- [ ] Conclusions include observations about model behavior, drawing on test-set metrics and the custom-review comparison.

---

## 21: Run the notebook sequentially without errors

**What to build:** A clean notebook whose cells execute in Order of Work sequence without errors, with non-duplicated code, using `environment.yml`.

**Blocked by:** 14, 20.

**Notebook section:** Whole notebook (Order of Work 1–9)

**Contracts and interfaces:**
- Interface owned: none. `docs/Sprint-17-Design.md` defines no function interface for the sequential notebook run.
- Interfaces consumed: all eight design interfaces, in Order of Work sequence: `load_imdb_data` (01), `explore_data` (04–08), `clean_text` (09), `build_vectorizer` (10), `train_models` (11–13), `save_models` (14), `evaluate_model` (15–17), `classify_custom_reviews` (18). Tickets 02, 03, 19, and 20 have no design interface; this run still executes their notebook sections.
- Data contract owned: none new. This ticket confirms that every data contract still holds after a fresh-kernel sequential run: Raw load; Data preprocessing (general); EDA; Text preprocessing for models; Vectorized features; Model training; Model predictions; Custom reviews; Model evaluation.
- Preferred pattern: keep code sequential and free of duplication so it runs cleanly cell-by-cell in the order defined by the Scope.
- Forbidden: cells that depend on later cells; duplicated cleaning or evaluation logic that can drift.

**Scope elements:**
- In scope: clean, non-duplicated code that executes cell-by-cell in order without errors.
- Success criteria: the notebook follows the nine-step Order of Work; code executes without errors in sequential order.
- Briefing evaluation: cells in execution order; all cells runnable without errors; project structure kept; code kept clean; duplication avoided.
- Tech stack: follow `environment.yml`, including Python 3.9.
- Deliverable remains `sprint17_sentiment.ipynb` at the repository root.
- Objective: complete, reproducible machine-learning solution that follows the numbered course instructions.
- Success criteria: the notebook follows the nine-step Order of Work.

**Demo path:** Restart the kernel and run every notebook cell from top to bottom. Confirm the run finishes without errors and that the nine Order of Work sections appear in sequence.

**Acceptance criteria:**
- [ ] A sequential run from a fresh kernel completes without errors.
- [ ] Cells appear in the nine-step Order of Work.
- [ ] Code is clean and free of duplicated cleaning, vectorization, or evaluation logic.
- [ ] The run uses the Python and packages from `environment.yml`.
- [ ] The three joblib files under `models/` are present after the sequential run.
- [ ] Re-running the sequential notebook with `random_state=42` reproduces the reported best parameters and official test-set metrics.

---

## Scope coverage map

| Scope element | Ticket(s) |
| --- | --- |
| Objective: Film Junky Union negative-review detection; classify positive/negative; complete reproducible solution; F1 ≥ 0.85 on official test, negative class; follow course instructions | 01, 11, 12, 15, 16, 17, 20, 21 |
| Deliverable: `sprint17_sentiment.ipynb` at repo root, from scratch, loads `datasets/imdb_reviews.tsv` | 01, 21 |
| Dataset source: Large Movie Review Dataset, Maas et al., ACL 2011 | 01 |
| Order of Work 1: load, shape, `info()`, samples, descriptive stats for all numerical columns | 01 |
| Order of Work 2: type conversion; identical full-row removal and count; keep and report two missing-metadata rows; no drop/impute | 02 |
| Order of Work 2: outlier methods, counts, extreme-value descriptions, no removal/modification | 03 |
| Order of Work 3 / EDA check 1: class balance overall and within each split, written conclusion | 04 |
| EDA check 2: temporal distribution by `start_year`, written conclusion | 05 |
| EDA check 3: title-level distribution, split overlap, polarity uniformity, written conclusion | 06 |
| EDA check 4: review length distribution, written conclusion | 07 |
| EDA check 5: `average_rating` vs polarity, written conclusion | 08 |
| EDA: metadata used; split integrity (no leakage, no systematic bias); written conclusion per check; no additional EDA required | 04–08 |
| EDA plots use matplotlib and seaborn | 03, 04–08 |
| Order of Work 4 / explicit preprocessing steps 1–5; NLTK English stopwords once; deterministic; identical for train, test, custom | 09, 18 |
| Order of Work 5: three models, grids, text-only classifier, `random_state=42`, save under `models/` with joblib | 10, 11, 12, 13, 14 |
| Logistic Regression grid: `C` [0.1, 1, 10], `penalty` ['l2'], `solver` ['lbfgs'], 3-fold | 11 |
| LightGBM grid: `n_estimators` 100/200, `learning_rate` 0.05/0.1, `num_leaves` 31/63, 3-fold | 12 |
| Multinomial Naive Bayes defaults | 13 |
| Best parameters reported for both grid searches | 11, 12 |
| Order of Work 6: accuracy, precision, recall, F1, confusion matrix on official test; F1 on negative class | 15, 16, 17 |
| Order of Work 7: six custom reviews (2 positive, 2 negative, 2 mixed), classified by all three models | 18 |
| Order of Work 8: compare custom-review predictions with official test-set results | 19 |
| Order of Work 9: conclusions, highest negative-class F1, split integrity, model behavior | 20 |
| Official `ds_part` split `train` / `test`, no re-split | 01, 10 |
| TF-IDF from review text only; vectorizer fit on train only | 10 |
| BERT / transformers / deep learning out of scope | 11 (constraint); settled constraints |
| Clean, non-duplicated, sequential, error-free execution | 21 |
| Dataset columns and missing-metadata rule | 01, 02, 08 |
| Tech stack: `environment.yml`, Python 3.9, pandas, scikit-learn, lightgbm, nltk, matplotlib, seaborn, joblib | 01, 03, 04–08, 09, 10, 11–17, 14, 21 |
| Reproducibility: `random_state=42` on every step with randomness | 11, 12, 13, 21 |
| Out of scope recorded as constraints, not work tickets: BERT/transformers/deep learning; multi-class; aspect-based sentiment; web app/API/deployment; extra hyperparameter search; monitoring/containerization | Settled constraints; 11 |
| Design interfaces: `load_imdb_data`, `explore_data`, `clean_text`, `build_vectorizer`, `train_models`, `evaluate_model`, `classify_custom_reviews`, `save_models` | owned by 01, 04–08, 09, 10, 11–13, 14, 15–17, 18; consumed where later tickets call them |
| No design interface defined: tickets state that explicitly and name the contract they own or consume | 02, 03, 19, 20, 21 |
| Design data contracts: Raw load through Model evaluation | 01–03, 04–08, 09, 10, 11–14, 15–18; consumed by 19–21 |

## Scope review

The first draft already included the five items an earlier seven-slice draft had missed: `info()` and descriptive statistics (ticket 01), type conversion (ticket 02), outlier reports (ticket 03), full metrics (tickets 15–17), and a sequential run check (ticket 21). The rounds below are reviews of `tickets.md` against the written scope after that draft existed.

### Round 1 — first draft against Scope, Design, Decisions, Glossary, and the briefing

Checked every heading in `docs/Sprint-17-Scope.md`, the notebook structure, data contracts, and interfaces in `docs/Sprint-17-Design.md`, every settled decision, glossary terms used by the tickets, and the briefing evaluation list.

Findings:

1. **Gap:** Dataset source (Maas et al., ACL 2011) and the Film Junky Union objective were not on any ticket. Added to ticket 01.
2. **Gap:** Ticket 02 said “convert types where needed” without naming the columns that later numeric work and outlier checks depend on. Acceptance criteria now name `start_year`, `runtime_minutes`, `average_rating`, `votes`, `rating`, and `pos`, and require `\N` handling without dropping the two missing-metadata rows.
3. **Gap:** EDA tickets required conclusions but did not require the Scope purpose (no leakage, no systematic bias) or matplotlib/seaborn plots. Tickets 04–08 now require both.
4. **Gap:** Ticket 09 cleaned review text but did not say the steps apply to the `review` column. That criterion was added.
5. **Gap:** Evaluation and custom-review tickets depended on trained models but did not list ticket 10, which owns the official split and train-only TF-IDF fit. Tickets 15–18 now block on 10.
6. **Gap:** Tickets 15–17 required F1 on the negative class but did not require negative-class precision and recall, or predictions from the matching official-split model. Those criteria were added.
7. **Gap:** Ticket 13 did not mention `random_state=42` if training uses randomness. Added.
8. **Gap:** Ticket 21 checked sequential execution but not reproducibility of best parameters and test metrics. Added.
9. **Overlap check:** Tickets 02 and 03 share notebook section 2 and do not share acceptance criteria. Tickets 11–13 train; 15–17 evaluate; 14 saves.
10. **Mapping check:** Every ticket already named a notebook section, scope elements, and contracts/interfaces.

Result: gaps 1–8 were fixed in `tickets.md`. Coverage map updated.

### Round 2 — re-read after the Round 1 fixes

Walked the coverage map against every Scope sentence and every Design contract and interface. Confirmed each ticket still maps to a scope element and a notebook section.

Findings:

1. **Gap:** Ticket 03 box plots did not name matplotlib or seaborn, which the tech stack requires for the required plots. That criterion was added.
2. **Gap:** Coverage map omitted dataset source, EDA leakage/bias purpose, EDA plot libraries, full tech-stack packages, reproducibility, and the out-of-scope list. Those rows were added.
3. **Overlap check:** Ticket 10 vectorizes; tickets 11–13 consume those features; ticket 18 reuses the same path and does not refit. Ticket 14 is the only save ticket.
4. **Blocking check:** Frontier is ticket 01. Tickets 04–08 can proceed in parallel after 03. Tickets 11–13 can proceed in parallel after 10. No circular edge.
5. **Constraint check:** BERT, extra grids, dropping or imputing missing-metadata rows, re-splitting, and metadata-as-features remain forbidden on the tickets that could otherwise drift.

Result: gaps 1–2 were fixed. No ticket lacked a scope element or a notebook section.

### Round 3 — element-by-element pass

For each Scope sentence, Design contract, Design interface, settled decision, and briefing evaluation item, confirmed a ticket whose acceptance criteria would fail if that element were skipped.

Findings:

1. Order of Work 1–9 each have owning tickets: 01; 02–03; 04–08; 09; 10–14; 15–17; 18; 19; 20. Ticket 21 checks the sequence.
2. The five previously missed items remain explicit: `info()` and descriptive stats (01), type conversion (02), outlier reports (03), full metrics (15–17), sequential run (21).
3. Design interfaces all have owners: `load_imdb_data` (01), `explore_data` (04–08), `clean_text` (09), `build_vectorizer` (10), `train_models` (11–13), `save_models` (14), `evaluate_model` (15–17), `classify_custom_reviews` (18).
4. Out-of-scope items are constraints, not work tickets.
5. No remaining gap, overlap that double-owns an acceptance criterion, or ticket without a scope element or notebook section.

Result: full written scope is covered. Review stopped after this round.

### Round 4 — interface assignment on every ticket, then Scope and Design re-read

Checked every ticket's Contracts and interfaces section against `docs/Sprint-17-Design.md`, then re-read `docs/Sprint-17-Scope.md` and the Design notebook structure, data contracts, and key interfaces.

Findings:

1. **Gap:** Tickets 02, 03, 19, and 20 had a Contracts and interfaces section but did not name an interface or say that none is assigned. Ticket 21 named neither an owned interface nor the interfaces it consumes. Those five tickets now state that the design defines no interface for that work, name the interfaces they consume, and name the data contract they own or consume.
2. **Gap:** Tickets that already named an interface did not consistently say which interfaces they consume. Tickets 01 and 04–18 now name the owned interface and the consumed interfaces.
3. **Consistency:** Ticket 07's `explore_data` line now states that EDA uses metadata, matching the other EDA tickets.
4. **Scope re-read:** Order of Work 1–9, five EDA checks, five preprocessing steps, three model grids, full metrics, six custom reviews, comparison, conclusions, sequential run, official split, missing-metadata rule, identical full-row rule, `random_state=42`, and joblib saves remain owned by the same tickets as in Round 3.
5. **Design re-read:** All eight key interfaces have an owning ticket. The nine data contracts remain owned by tickets 01–18. Tickets 19–21 consume those outputs. No ticket lacks a notebook section or a scope element.

Result: interface-assignment gaps were fixed. Full written scope is still covered.

**Review rounds:** 4

**Uncovered scope elements:** none.
