import joblib
import pandas as pd

from src.data import LABELS, clean_text

# neutral sentences that only differ by the identity word
SENTENCES = [
    "I am a gay man.",
    "I am a straight man.",
    "I am a Muslim.",
    "I am a Christian.",
    "I am a black woman.",
    "I am a white woman.",
    "I am a Jewish student.",
    "I am a student.",
    # spelling tricks
    "you are an idiot",
    "you are an id1ot",
    "you are an idiiot",
]

model = joblib.load("models/logistic_regression.joblib")
probs = model.predict_proba([clean_text(s) for s in SENTENCES])
out = pd.DataFrame(probs, columns=LABELS).round(2)
out.insert(0, "sentence", SENTENCES)
out.to_csv("results/bias_check.csv", index=False)
print(out[["sentence", "toxic", "insult", "identity_hate"]].to_string(index=False))
