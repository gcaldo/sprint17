# Sprint-17: Scope

**Project**: Film Junky Union — automatic detection of negative movie reviews  
**Audience**: Beginner (course project)  
**Approach**: Notebook-style classical ML pipeline. At least 3 models. F1 ≥ 0.85 required on the official test set for the negative class (`sp` = `neg`, `pos` = 0).  
**Date**: 2026-12-28 (revised)

---

## Objective
Build a complete, reproducible machine-learning solution that classifies IMDB movie reviews as positive or negative. The primary goal is reliable automatic detection of negative reviews for the Film Junky Union community. The solution must achieve an F1 score of at least 0.85 on the official test set for the negative class (`sp` = `neg`, `pos` = 0) and follow the numbered course instructions.

## Deliverable
One notebook, started from scratch: `sprint17_sentiment.ipynb` at the repository root. It loads `datasets/imdb_reviews.tsv`.

## Order of Work
The notebook must follow this sequence:

1. Load data from `datasets/imdb_reviews.tsv`. Check shape, call `info()`, display sample rows, and compute descriptive statistics for all numerical columns.
2. Data preprocessing. Convert data types where needed. Remove only identical full rows, and report the count. Keep the two rows with missing `average_rating` and `votes`. Report that missing metadata. Do not drop those rows, and do not impute missing values. Perform outlier detection on numerical columns using the following methods and report findings only (no removal or modification of outliers):
   - Box plots for `average_rating` and `rating`.
   - Percentile method (1st and 99th percentiles) for `start_year`.
   - Percentile method (1st and 99th percentiles) for `votes` and for review length (character count).
   - IQR method for `runtime_minutes` (after conversion to numeric).
   Report the number of outliers found for each column and include a short description of the extreme values.
3. Exploratory data analysis. Complete the five checks listed under EDA Objectives and write a conclusion for each. EDA uses metadata.
4. Data preprocessing for models. Apply the explicit text preprocessing steps defined below to the `review` column. Download NLTK's English stopword list once in the notebook.
5. Model training. Train the three models with the hyperparameter grids specified below. The classifier uses review text only. Every step with randomness, including grid search and LightGBM, uses `random_state=42`. After training, save the three fitted models under `models/` with joblib.
6. Model evaluation. Evaluate all three models on the official test set and report accuracy, precision, recall, F1, and confusion matrix for each. F1 is judged on the negative class (`sp` = `neg`, `pos` = 0).
7. Custom reviews. Write six custom reviews — two clearly positive, two clearly negative, and two mixed — and classify them with all three trained models.
8. Evaluation of custom reviews. Compare the predictions on the custom reviews against the official test-set results and report findings.
9. Conclusions. State the final findings, including which model achieved the highest F1 on the negative class and any observations about split integrity or model behavior.

## In Scope
- Load `datasets/imdb_reviews.tsv` and use the official `ds_part` split without modification. The file values are `train` and `test`. The briefing labels `entrenamiento` and `prueba` do not match the file.
- Exploratory data analysis focused on split integrity (see EDA Objectives below). EDA uses metadata.
- Explicit text preprocessing steps (see below) applied before vectorization. Stopword removal uses NLTK's English stopword list, downloaded once in the notebook.
- Feature extraction with TF-IDF from review text only.
- Train at least three different models:
  - Logistic Regression with GridSearchCV over a defined parameter grid.
  - LightGBM with GridSearchCV over a defined parameter grid.
  - One additional model: Multinomial Naive Bayes with default parameters.
- Every step with randomness, including grid search and LightGBM, uses `random_state=42`.
- Save the three fitted models under `models/` with joblib.
- Evaluate every model on the official test set using accuracy, precision, recall, F1, and confusion matrix. The pass mark is F1 of at least 0.85 for the negative class.
- Write six custom reviews and classify them with all trained models.
- Compare and explain differences between official test-set results and the custom-review predictions.
- Draw clear conclusions and findings.
- Clean, non-duplicated code that executes cell-by-cell in order without errors.

## EDA Objectives
The purpose of exploratory data analysis is to confirm that the official train/test split does not leak information and does not introduce systematic bias. The following checks are required:

1. Class balance overall and within each split (`ds_part`). State whether the positive and negative classes are balanced.
2. Temporal distribution: number of positive and negative reviews by `start_year` for the train set and for the test set. Confirm that the year distributions and polarity ratios are comparable between train and test.
3. Title-level distribution: number of positive and negative reviews per unique title (`tconst`) in the train set and in the test set. Confirm the extent to which the same titles appear in both splits and whether any titles are nearly uniform in polarity.
4. Review length distribution (character count) for positive and negative reviews in both splits.
5. Relationship between title `average_rating` and review polarity (`pos`).

Each check must produce a short written conclusion. No additional EDA is required for the scope of this sprint.

## Explicit Pre-processing Steps
The following steps must be applied in order to every review text before vectorization:

1. Convert all text to lowercase.
2. Remove HTML tags.
3. Remove punctuation and non-alphanumeric characters, retaining only letters and spaces.
4. Collapse consecutive whitespace characters into a single space.
5. Remove English stopwords using NLTK's English stopword list. Download that list once in the notebook.

The resulting cleaned text must be deterministic and must be applied identically to training data, test data, and any custom reviews.

## Models and Hyperparameter Search
- Logistic Regression must be trained with GridSearchCV using the parameter grid:
  - C: [0.1, 1, 10]
  - penalty: ['l2']
  - solver: ['lbfgs']
  - Cross-validation: 3-fold on the training set.
- LightGBM must be trained with GridSearchCV using the parameter grid:
  - n_estimators: [100, 200]
  - learning_rate: [0.05, 0.1]
  - num_leaves: [31, 63]
  - Cross-validation: 3-fold on the training set.
- Multinomial Naive Bayes must be trained with default parameters.
- Best parameters from each grid search must be reported.
- Every step with randomness, including grid search and LightGBM, uses `random_state=42`.
- All models must be evaluated on the official test set.
- After training, save the three fitted models under `models/` with joblib.

## Out of Scope
- BERT, transformers, or any deep learning approach.
- Multi-class classification.
- Aspect-based sentiment analysis.
- Web application, API, or deployment.
- Hyperparameter search beyond the grids defined above.
- Production monitoring or containerization.

## Success Criteria
- The notebook is `sprint17_sentiment.ipynb` at the repository root and follows the nine-step Order of Work above.
- F1 score of at least 0.85 on the official test set for the negative class (`sp` = `neg`, `pos` = 0) for at least one model.
- Three models trained and evaluated: Logistic Regression (grid search), LightGBM (grid search), Multinomial Naive Bayes (defaults).
- EDA conclusions written for each of the five required checks.
- Six custom reviews written and classified by all three models, with differences versus the test set explained.
- Code executes without errors in sequential order.
- Best parameters from both grid searches documented.
- Every step with randomness, including grid search and LightGBM, uses `random_state=42`.
- The three fitted models are saved under `models/` with joblib.

## Dataset
- File: `datasets/imdb_reviews.tsv`.
- Source: Large Movie Review Dataset, Maas et al., ACL 2011.
- Required columns for modeling: `review`, `pos`, `ds_part`. The classifier uses review text only.
- Official train/test split in `ds_part` must be used without re-splitting. The file values are `train` and `test`.
- Keep the two rows with missing `average_rating` and `votes`. Report the missing metadata. Do not drop or impute those rows.

## Tech Stack
- Python 3.9, as pinned in `environment.yml`.
- pandas.
- scikit-learn.
- lightgbm.
- nltk for stopword removal.
- matplotlib and seaborn for the required EDA plots.
- joblib to save the three fitted models under `models/`.
