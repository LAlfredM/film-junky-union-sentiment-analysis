# IMDb Movie Review Sentiment Analysis

## Project Overview

This project develops and evaluates machine learning models that automatically classify IMDb movie reviews as **negative (0)** or **positive (1)**. The work was completed as part of TripleTen's Data Scientist program, Sprint 17: *Machine Learning for Texts*.

The business objective is to help Film Junky Union, a community for classic-movie enthusiasts, identify negative reviews automatically. The project requirement is to achieve an **F1 score of at least 0.85** on the held-out test set.

## Dataset

The analysis uses `imdb_reviews.tsv`, a tab-separated dataset containing **47,331 labeled reviews**.

Relevant fields include:

- `review`: original review text.
- `pos`: sentiment label (`0` = negative, `1` = positive).
- `ds_part`: predefined data split (`train` or `test`).
- `rating`: review rating, used for descriptive analysis only and excluded from model features to avoid target leakage.
- Movie metadata such as title and release year, used for exploratory analysis.

The dataset contains 23,715 negative reviews (50.10%) and 23,616 positive reviews (49.90%). No duplicate rows or empty reviews were found. Two missing values were present in each of the `average_rating` and `votes` columns; these fields were not required for text modeling.

> The dataset is not included in this repository. Place `imdb_reviews.tsv` in a `datasets/` directory before running the notebook.

## Workflow

1. **Data loading and validation** — load the TSV file, inspect data types, missing values, duplicates, target labels, and the predefined train/test split.
2. **Exploratory data analysis** — examine review and movie distributions over time, reviews per movie, sentiment balance, and rating distributions.
3. **Text preprocessing** — decode HTML entities, lowercase text, remove HTML line-break tags and non-alphabetic characters, and normalize whitespace. A second text version is lemmatized using NLTK's `WordNetLemmatizer`.
4. **Feature engineering** — transform review text into TF-IDF features using unigrams and bigrams (`ngram_range=(1, 2)`), `min_df=3`, and sublinear term frequency. The vectorizer is fitted on training data only and then applied to the test data.
5. **Model training and evaluation** — establish a constant baseline, tune Logistic Regression regularization on a validation split from the training data, and compare multiple classifiers on the held-out test set.
6. **Custom review predictions** — test the trained models on eight manually supplied example reviews and inspect their predicted sentiment probabilities.
7. **Final validation** — run integrity checks on labels, processed text, feature dimensions, and the model comparison results.

English stop words are not removed from the TF-IDF representation so that potentially important negation terms are retained.

## Models Evaluated

- Dummy Classifier — majority-class baseline.
- Logistic Regression — TF-IDF features from normalized text.
- Logistic Regression — TF-IDF features from lemmatized text.
- Multinomial Naive Bayes — TF-IDF features from normalized text.
- SGDClassifier — TF-IDF features with logistic loss.

## Test Results

The following results were obtained on the held-out test set:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| SGDClassifier (TF-IDF) | 0.9057 | 0.9008 | 0.9112 | **0.9060** |
| Logistic Regression (TF-IDF + Lemmatization) | 0.9055 | 0.9065 | 0.9037 | 0.9051 |
| Logistic Regression (TF-IDF) | 0.9038 | 0.9047 | 0.9021 | 0.9034 |
| Multinomial Naive Bayes (TF-IDF) | 0.8726 | 0.8941 | 0.8444 | 0.8685 |
| Constant baseline | 0.5015 | 0.0000 | 0.0000 | 0.0000 |

**Acceptance criterion: achieved.** The best-performing model, SGDClassifier, reached an F1 score of **0.9060**, exceeding the required threshold of 0.85.

## Key Findings

- The target classes are nearly balanced, so there is no substantial class-imbalance issue in the dataset.
- TF-IDF-based models substantially outperform the constant baseline.
- Linear classifiers provide the strongest results. SGDClassifier achieved the highest test F1 score, narrowly outperforming both Logistic Regression variants.
- Lemmatization produced a small improvement over the non-lemmatized Logistic Regression model, but did not outperform SGDClassifier.
- The eight custom reviews are useful qualitative examples, but their small sample size means they should not be treated as a replacement for the held-out test evaluation. Some short or nuanced reviews were difficult for the models to classify correctly.

## Conclusion

The project successfully delivers a text-classification approach that meets Film Junky Union's target performance. **SGDClassifier trained on TF-IDF features is the recommended model**, achieving 0.9060 F1 and 0.9057 accuracy on the held-out test set.

The results indicate that traditional machine learning methods can provide strong sentiment classification performance for this dataset. Further improvements could explore richer text representations, contextual language models, and additional evaluation on a larger set of manually labeled, nuanced reviews.

## Repository Structure

A suggested repository layout:

```text
imdb-sentiment-analysis/
├── datasets/
│   └── imdb_reviews.tsv          # Add the dataset locally; not tracked in Git
├── notebooks/
│   └── Sentiment_Analysis_final.ipynb
├── .gitignore
├── README.md
└── Requirements.txt
```

Adjust the notebook location in this structure if you keep it in the repository root.

## How to Run

1. Clone or download this repository.
2. Create a `datasets/` directory in the project root.
3. Add the provided `imdb_reviews.tsv` file to `datasets/`.
4. Install the dependencies listed in `Requirements.txt`.
5. Launch Jupyter Notebook or JupyterLab and open `Sentiment_Analysis_final.ipynb`.
6. Run the notebook cells from top to bottom.

Example installation command:

```bash
pip install -r Requirements.txt
```

## Tools and Libraries

- Python
- pandas and NumPy
- Matplotlib and Seaborn
- NLTK
- scikit-learn
- Jupyter Notebook

---

*This repository demonstrates an end-to-end NLP classification workflow, including exploratory analysis, text preprocessing, feature extraction, model comparison, and evaluation on a held-out test set.*
