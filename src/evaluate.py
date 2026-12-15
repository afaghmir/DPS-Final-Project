import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import multilabel_confusion_matrix, precision_recall_fscore_support


def label_scores(y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    df = pd.DataFrame({"label": labels, "precision": p, "recall": r, "f1": f, "support": s})
    # macro average gives every label the same weight
    macro = {"label": "macro avg", "precision": p.mean(), "recall": r.mean(), "f1": f.mean(), "support": s.sum()}
    return pd.concat([df, pd.DataFrame([macro])], ignore_index=True)


def plot_confusion(y_true, y_pred, labels, title, path):
    cms = multilabel_confusion_matrix(y_true, y_pred)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, cm, label in zip(axes.ravel(), cms, labels):
        ax.imshow(cm, cmap="Greys")
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color)
        ax.set_title(label)
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["true 0", "true 1"])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_f1(results, labels, path):
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / len(results)
    x = range(len(labels))
    colors = ["#bbbbbb", "#777777", "#222222"]
    for k, (name, df) in enumerate(results.items()):
        f1 = df.set_index("label").loc[labels, "f1"]
        ax.bar([i + k * width for i in x], f1, width, label=name, color=colors[k % 3])
    ax.set_xticks([i + width for i in x], labels)
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    ax.set_title("F1-score per label")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
