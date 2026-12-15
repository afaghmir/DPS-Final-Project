import re

import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def clean_text(text):
    # lowercase and remove links, numbers and extra spaces
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_data(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["comment_text"])
    df["clean_text"] = df["comment_text"].apply(clean_text)
    return df


def split_data(df, test_size=0.2, seed=42):
    # same split every run so results can be repeated
    return train_test_split(df, test_size=test_size, random_state=seed)
