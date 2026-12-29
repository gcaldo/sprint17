# Sprint-17: Glossary

**Related to**: Sprint-17-Scope.md and Sprint-17-Design.md  
**Date**: 2026-12-28  

---

| Term | Definition |
|------|------------|
| **Sentiment classification** | Task of assigning a positive or negative label to a piece of text. |
| **Binary classification** | Only two possible classes (here: positive = 1 / `pos`, negative = 0). |
| **IMDB dataset / imdb_reviews.tsv** | Classic Maas et al. (2011) movie-review benchmark. Official train/test split provided in the `ds_part` column. |
| **F1 score** | Harmonic mean of precision and recall. Primary success metric for this project (must be ≥ 0.85 on the official test set). |
| **Tokenization** | Splitting text into individual words (tokens). |
| **Stopwords** | Very common words (the, a, is, etc.) often removed because they carry little sentiment. |
| **Bag-of-words (BoW)** | Representation that counts how often each word appears, ignoring order. |
| **TF-IDF** | Term Frequency–Inverse Document Frequency. Weights words that are frequent in a document but rare across the whole collection. |
| **Vectorization** | Converting cleaned text into numerical feature vectors that a model can use. |
| **Sparse matrix** | Efficient storage for vectors that are mostly zeros (typical for text data). |
| **Official train/test split** | The split already present in the `ds_part` column (`train` / `test`). Must be used; do not re-split randomly. |
| **GridSearchCV** | scikit-learn tool that exhaustively tries combinations of hyperparameters and selects the best via cross-validation. Required for Logistic Regression and Gradient Boosting in this project. |
| **Logistic Regression** | Linear model for binary classification. Must be tuned with a small hyperparameter grid. |
| **Gradient Boosting** | Ensemble method that builds trees sequentially. Must be tuned with a small hyperparameter grid. |
| **Accuracy** | Fraction of predictions that are correct. |
| **Precision** | Of the positive predictions, how many were truly positive. |
| **Recall** | Of the true positives, how many we found. |
| **Confusion matrix** | Table showing true positives, false positives, true negatives, and false negatives. |
| **Pipeline (sklearn)** | Object that chains preprocessing and model steps so they are fitted and transformed together. |
| **Overfitting** | Model performs well on training data but poorly on new data. |
| **Feature** | A numeric input to the model (here: word counts or TF-IDF scores). |
| **Custom reviews** | Hand-written reviews created for this project and classified by every model so their behavior can be compared with the official test set. |
| **Class imbalance** | Situation in which one class has significantly more examples than the other. Must be examined and concluded upon in the EDA. |
