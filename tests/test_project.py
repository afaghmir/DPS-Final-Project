import numpy as np
import pandas as pd

from src.baseline import KeywordBaseline
from src.data import LABELS, clean_text, split_data
from src.evaluate import label_scores
from src.models import logistic_model, naive_bayes_model

# small made up data so tests run fast without the kaggle file
TEXTS = [
    "you are an idiot and a moron",
    "i will hurt you",
    "thanks for fixing the article",
    "great edit on the history page",
    "stupid idiot go away",
    "please add a source for this claim",
    "you moron nobody likes you",
    "i agree with the change",
] * 5
Y = np.array([
    [1, 0, 0, 0, 1, 0],
    [1, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0],
] * 5)


def test_clean_text_lowercases_and_removes_links():
    assert clean_text("Visit HTTP://x.com NOW!!! 123") == "visit now"


def test_clean_text_handles_missing_value():
    assert clean_text(None) == "none"


def test_split_sizes_and_repeatable():
    df = pd.DataFrame({"a": range(100)})
    train1, test1 = split_data(df)
    train2, test2 = split_data(df)
    assert len(train1) == 80 and len(test1) == 20
    assert list(test1["a"]) == list(test2["a"])


def test_baseline_flags_keyword():
    base = KeywordBaseline(LABELS, top_k=3, min_count=1).fit(TEXTS, Y)
    pred = base.predict(["what an idiot", "nice work"])
    assert pred[0, 0] == 1
    assert pred[1].sum() == 0


def test_models_give_six_outputs():
    for model in (naive_bayes_model(), logistic_model()):
        model.set_params(tfidf__min_df=1)
        model.fit(TEXTS, Y)
        assert model.predict(["you idiot"]).shape == (1, 6)
        assert model.predict_proba(["you idiot"]).shape == (1, 6)


def test_logistic_separates_toxic_from_clean():
    model = logistic_model()
    model.set_params(tfidf__min_df=1)
    model.fit(TEXTS, Y)
    probs = model.predict_proba(["you idiot moron", "thanks for the source"])
    assert probs[0, 0] > probs[1, 0]


def test_label_scores_macro_row():
    y_true = np.array([[1, 0], [0, 1], [1, 1]])
    y_pred = np.array([[1, 0], [0, 0], [1, 1]])
    df = label_scores(y_true, y_pred, ["a", "b"])
    assert df.iloc[-1]["label"] == "macro avg"
    assert df.iloc[0]["f1"] == 1.0
    assert round(df.iloc[-1]["recall"], 2) == 0.75
