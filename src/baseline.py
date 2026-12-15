import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


class KeywordBaseline:
    # flags a label when the comment has one of the words most linked to that label

    def __init__(self, labels, top_k=20, min_count=20):
        self.labels = labels
        self.top_k = top_k
        self.min_count = min_count
        self.keywords = {}

    def fit(self, texts, y):
        vec = CountVectorizer(binary=True, stop_words="english", min_df=self.min_count)
        x = vec.fit_transform(texts)
        words = np.array(vec.get_feature_names_out())
        for i, label in enumerate(self.labels):
            pos = y[:, i] == 1
            # share of comments with the word that have this label
            in_pos = np.asarray(x[pos].sum(axis=0)).ravel()
            total = np.asarray(x.sum(axis=0)).ravel()
            ratio = in_pos / total
            # keep words that show up in enough positive comments
            keep = (in_pos >= self.min_count) & (ratio > 0)
            # sort by ratio, then by count, then by word so ties are always the same
            order = np.lexsort((words, -in_pos, -ratio))
            top = [i for i in order if keep[i]][: self.top_k]
            self.keywords[label] = set(words[top])
        return self

    def predict(self, texts):
        out = np.zeros((len(texts), len(self.labels)), dtype=int)
        for r, text in enumerate(texts):
            tokens = set(text.split())
            for i, label in enumerate(self.labels):
                if tokens & self.keywords[label]:
                    out[r, i] = 1
        return out
