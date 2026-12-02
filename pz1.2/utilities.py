from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE = Path(__file__).resolve().parent


def load_data():
    data = np.loadtxt(BASE / "data_multivar_nb.txt", delimiter=",")
    assert data.shape == (400, 3) and np.isfinite(data).all()
    return data[:, :2], data[:, 2].astype(int)


def metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def print_metrics(values):
    print("; ".join(f"{name}={value:.6f}" for name, value in values.items()))


def visualize_classifier(classifier, X, y, title):
    x_min, x_max = X[:, 0].min() - 0.6, X[:, 0].max() + 0.6
    y_min, y_max = X[:, 1].min() - 0.6, X[:, 1].max() + 0.6
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    labels = classifier.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.contourf(xx, yy, labels, levels=[-0.5, 0.5, 1.5, 2.5, 3.5],
                colors=["1.0", "0.92", "0.80", "0.66"])
    ax.contour(xx, yy, labels, levels=[0.5, 1.5, 2.5], colors="black", linewidths=0.6)
    for label, marker in zip(np.unique(y), ["o", "s", "^", "D"]):
        part = X[y == label]
        ax.scatter(part[:, 0], part[:, 1], marker=marker, s=28,
                   facecolors="white", edgecolors="black", linewidths=0.7,
                   label=f"Клас {label}")
    ax.set(xlabel="Ознака 1", ylabel="Ознака 2", title=title)
    ax.legend(frameon=True, facecolor="white", edgecolor="black", fontsize=8)
    fig.tight_layout()
    return fig
