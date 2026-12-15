import joblib
import pandas as pd

from src.data import LABELS, load_data, split_data
from src.evaluate import label_scores

# checks how the threshold changes precision and recall for the saved models
df = load_data("data/train.csv")
_, test = split_data(df)
y_test = test[LABELS].values

rows = []
for name in ["naive_bayes", "logistic_regression"]:
    model = joblib.load(f"models/{name}.joblib")
    probs = model.predict_proba(test["clean_text"])
    for t in [0.2, 0.3, 0.4, 0.5]:
        macro = label_scores(y_test, (probs >= t).astype(int), LABELS).iloc[-1]
        rows.append({"model": name, "threshold": t, "macro_precision": macro["precision"],
                     "macro_recall": macro["recall"], "macro_f1": macro["f1"]})

out = pd.DataFrame(rows).round(3)
out.to_csv("results/thresholds.csv", index=False)
print(out.to_string(index=False))
