import json
import time

import joblib
import pandas as pd

from src.baseline import KeywordBaseline
from src.data import LABELS, load_data, split_data
from src.evaluate import label_scores, plot_confusion, plot_f1
from src.models import logistic_model, naive_bayes_model

DATA_PATH = "data/train.csv"


def main():
    df = load_data(DATA_PATH)
    train, test = split_data(df)
    y_train = train[LABELS].values
    y_test = test[LABELS].values
    print(f"rows: {len(df):,}  train: {len(train):,}  test: {len(test):,}")

    # how many comments have each label
    counts = df[LABELS].sum().rename("count").to_frame()
    counts["percent"] = (counts["count"] / len(df) * 100).round(2)
    counts.to_csv("results/label_counts.csv")
    print(counts)

    results = {}
    timing = {}

    start = time.time()
    baseline = KeywordBaseline(LABELS).fit(train["clean_text"], y_train)
    timing["Keyword baseline"] = round(time.time() - start, 1)
    results["Keyword baseline"] = label_scores(y_test, baseline.predict(test["clean_text"].tolist()), LABELS)
    with open("results/baseline_keywords.json", "w") as f:
        json.dump({k: sorted(v) for k, v in baseline.keywords.items()}, f, indent=2)

    models = {"Naive Bayes": naive_bayes_model(), "Logistic Regression": logistic_model()}
    for name, model in models.items():
        start = time.time()
        model.fit(train["clean_text"], y_train)
        timing[name] = round(time.time() - start, 1)
        pred = model.predict(test["clean_text"])
        results[name] = label_scores(y_test, pred, LABELS)
        slug = name.lower().replace(" ", "_")
        joblib.dump(model, f"models/{slug}.joblib")
        plot_confusion(y_test, pred, LABELS, f"Confusion matrices - {name}", f"results/confusion_{slug}.png")

    for name, scores in results.items():
        slug = name.lower().replace(" ", "_")
        scores.round(3).to_csv(f"results/scores_{slug}.csv", index=False)
        print(f"\n{name} (train time {timing[name]}s)")
        print(scores.round(3).to_string(index=False))

    plot_f1(results, LABELS, "results/f1_comparison.png")

    # one summary row per approach
    summary = pd.DataFrame([
        {"model": n, "macro_precision": s.iloc[-1]["precision"], "macro_recall": s.iloc[-1]["recall"],
         "macro_f1": s.iloc[-1]["f1"], "train_seconds": timing[n]}
        for n, s in results.items()
    ]).round(3)
    summary.to_csv("results/summary.csv", index=False)
    print("\n" + summary.to_string(index=False))

    # save some mistakes of the best model for the error discussion
    lr = models["Logistic Regression"]
    test = test.copy()
    test["pred_toxic"] = lr.predict(test["clean_text"])[:, 0]
    test["prob_toxic"] = lr.predict_proba(test["clean_text"])[:, 0].round(3)
    fp = test[(test["toxic"] == 0) & (test["pred_toxic"] == 1)].nlargest(15, "prob_toxic")
    fn = test[(test["toxic"] == 1) & (test["pred_toxic"] == 0)].nsmallest(15, "prob_toxic")
    fp.assign(error="false positive")[["error", "prob_toxic", "comment_text"]].to_csv("results/errors_fp.csv", index=False)
    fn.assign(error="false negative")[["error", "prob_toxic", "comment_text"]].to_csv("results/errors_fn.csv", index=False)


if __name__ == "__main__":
    main()
