# Sprint-17: Glossary

**Related to**: Sprint-17-Scope.md, Sprint-17-Design.md, and Sprint-17-Decisions.md  
**Date**: 2026-12-28  

---

| Term | Definition |
|------|------------|
| **Sentiment classification** | Task of assigning a positive or negative label to a piece of text. |
| **Binary classification** | Only two possible classes (here: positive = 1 / `pos`, negative = 0 / `neg`). |
| **Negative class** | The class the pass mark focuses on: `sp` = `neg` and `pos` = 0. |
| **IMDB dataset / imdb_reviews.tsv** | Classic Maas et al. (2011) movie-review benchmark, loaded from `datasets/imdb_reviews.tsv`. Official train/test split provided in the `ds_part` column. |
| **F1 score** | Harmonic mean of precision and recall. Primary success metric for this project (must be ≥ 0.85 on the official test set for the negative class). |
| **Tokenization** | Splitting text into individual words (tokens). |
| **Stopwords** | Very common words (the, a, is, etc.) often removed because they carry little sentiment. This project uses NLTK's English stopword list, downloaded once in the notebook. |
| **Bag-of-words (BoW)** | Representation that counts how often each word appears, ignoring order. |
| **TF-IDF** | Term Frequency–Inverse Document Frequency. Weights words that are frequent in a document but rare across the whole collection. |
| **Vectorization** | Converting cleaned text into numerical feature vectors that a model can use. |
| **Sparse matrix** | Efficient storage for vectors that are mostly zeros (typical for text data). |
| **Official train/test split** | The split already present in the `ds_part` column. The file values are `train` and `test`. Must be used; do not re-split randomly. |
| **GridSearchCV** | scikit-learn tool that exhaustively tries combinations of hyperparameters and selects the best via cross-validation. Required for Logistic Regression and LightGBM in this project. Grid search uses `random_state=42`. |
| **random_state** | Seed used for every step with randomness in this project, including grid search and LightGBM. The value is 42. |
| **Logistic Regression** | Linear model for binary classification. Must be tuned with a small hyperparameter grid. |
| **LightGBM** | Gradient-boosting library used in place of scikit-learn Gradient Boosting. Must be tuned with a 3-fold grid over `n_estimators`, `learning_rate`, and `num_leaves`. LightGBM uses `random_state=42`. |
| **joblib** | Library used to save the three fitted models under `models/`. |
| **Accuracy** | Fraction of predictions that are correct. |
| **Precision** | Of the predicted labels for a class, how many were truly that class. For the pass mark, the class of interest is the negative class. |
| **Recall** | Of the true labels for a class, how many the model found. For the pass mark, the class of interest is the negative class. |
| **Confusion matrix** | Table showing true positives, false positives, true negatives, and false negatives. |
| **Pipeline (sklearn)** | Object that chains preprocessing and model steps so they are fitted and transformed together. |
| **Overfitting** | Model performs well on training data but poorly on new data. |
| **Feature** | A numeric input to the model. The classifier uses features from review text only (TF-IDF scores). |
| **Metadata** | Title and review fields other than the review text, such as `average_rating`, `votes`, `start_year`, and `tconst`. Used in EDA, not as classifier inputs. |
| **Identical full-row duplicate** | A row that matches another row in every column. Only these duplicates are removed; the count is reported. |
| **Missing metadata** | The two rows with empty `average_rating` and `votes`. They stay in the dataset and are reported; they are not dropped or imputed. |
| **Custom reviews** | Six hand-written reviews created for this project: two clearly positive, two clearly negative, and two mixed. Every model classifies them so their behavior can be compared with the official test set. |
| **Class imbalance** | Situation in which one class has significantly more examples than the other. Must be examined and concluded upon in the EDA. |
| **Notebook** | `sprint17_sentiment.ipynb` at the repository root. The single deliverable for this sprint. |
