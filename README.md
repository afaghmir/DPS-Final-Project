# Toxic Comment Detection

DPS970 Final Project - Nurena Babayev, Seyedeh Afagh Mirdehghan, Ashutosh Verma

A prototype that reads an English comment and shows which of six toxicity labels apply: toxic, severe_toxic, obscene, threat, insult and identity_hate. Two models are compared, One-vs-Rest Multinomial Naive Bayes and One-vs-Rest Logistic Regression, both using TF-IDF features, against a simple keyword baseline.

## Project structure

```
FinalProject/
  app.py              streamlit demo
  train.py            trains all models and saves results
  thresholds.py       compares thresholds for the saved models
  bias_check.py       scores neutral identity sentences and misspellings
  src/data.py         loading, cleaning and train/test split
  src/baseline.py     keyword baseline
  src/models.py       tf-idf + naive bayes / logistic regression
  src/evaluate.py     metrics and charts
  tests/              unit tests
  results/            scores, confusion matrices and charts
  data/               train.csv goes here (not in the repo)
  models/             saved models (created by train.py)
```

## Setup

1. Download `train.csv` from https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data and put it in `data/`.
2. Create an environment and install the libraries:

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

Train and evaluate (about one minute):

```
python train.py
```

Check how the threshold changes the results (after training):

```
python thresholds.py
```

Check identity bias and misspellings:

```
python bias_check.py
```

Run the tests:

```
pytest
```

Start the demo:

```
streamlit run app.py
```

## Results (test set, 31,915 comments)

| Model | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|
| Keyword baseline | 0.479 | 0.623 | 0.391 |
| Naive Bayes | 0.634 | 0.365 | 0.444 |
| Logistic Regression | 0.733 | 0.436 | 0.534 |

Per-label scores and confusion matrices are in `results/`. Numbers can differ slightly (third decimal) on other machines.

Note: the dataset contains offensive language.
