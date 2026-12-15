from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def make_vectorizer():
    return TfidfVectorizer(
        stop_words="english",
        max_features=50000,
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True,
    )


def naive_bayes_model():
    # one naive bayes classifier per label
    return Pipeline([
        ("tfidf", make_vectorizer()),
        ("clf", OneVsRestClassifier(MultinomialNB(alpha=0.1))),
    ])


def logistic_model():
    # one logistic regression classifier per label
    return Pipeline([
        ("tfidf", make_vectorizer()),
        ("clf", OneVsRestClassifier(LogisticRegression(max_iter=1000, C=4.0))),
    ])
