from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import metrics


def kutynskyi_confusion_matrix(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return np.array([[tn, fp], [fn, tp]])


def kutynskyi_accuracy_score(y_true, y_pred):
    tn, fp, fn, tp = kutynskyi_confusion_matrix(y_true, y_pred).ravel()
    return float((tp + tn) / (tp + tn + fp + fn))


def kutynskyi_recall_score(y_true, y_pred):
    tn, fp, fn, tp = kutynskyi_confusion_matrix(y_true, y_pred).ravel()
    return float(tp / (tp + fn)) if tp + fn else 0.0


def kutynskyi_precision_score(y_true, y_pred):
    tn, fp, fn, tp = kutynskyi_confusion_matrix(y_true, y_pred).ravel()
    return float(tp / (tp + fp)) if tp + fp else 0.0


def kutynskyi_f1_score(y_true, y_pred):
    precision = kutynskyi_precision_score(y_true, y_pred)
    recall = kutynskyi_recall_score(y_true, y_pred)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def main():
    df = pd.read_csv(Path(__file__).resolve().parent / "data_metrics.csv")
    y = df.actual_label.to_numpy()
    assert df.shape == (15758, 3) and not df.isna().any().any()
    result = {}
    for model, threshold in [("RF", 0.5), ("LR", 0.5), ("RF", 0.25)]:
        scores = df["model_" + model].to_numpy()
        pred = (scores >= threshold).astype(int)
        assert np.array_equal(kutynskyi_confusion_matrix(y, pred),
                              metrics.confusion_matrix(y, pred))
        values = {}
        for name in ["accuracy", "recall", "precision", "f1"]:
            actual = globals()["kutynskyi_" + name + "_score"](y, pred)
            builtin = getattr(metrics, name + "_score")
            expected = builtin(y, pred) if name == "accuracy" else builtin(y, pred, zero_division=0)
            assert np.isclose(actual, expected, atol=1e-12)
            values[name] = actual
        values["matrix"] = kutynskyi_confusion_matrix(y, pred).tolist()
        result[f"{model}_{threshold}"] = values
        print(f"\n{model}, поріг {threshold}:")
        print(kutynskyi_confusion_matrix(y, pred))
        print("; ".join(f"{k}={v:.6f}" for k, v in values.items() if k != "matrix"))
    print("\nВласні метрики збігаються зі sklearn.")
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    aucs = {}
    for model, linestyle in [("RF", "-"), ("LR", "--")]:
        scores = df["model_" + model].to_numpy()
        fpr, tpr, _ = metrics.roc_curve(y, scores)
        aucs[model] = metrics.roc_auc_score(y, scores)
        print(f"AUC {model}: {aucs[model]:.6f}")
        ax.plot(fpr, tpr, color="black", linestyle=linestyle,
                label=f"{model}, AUC={aucs[model]:.3f}")
    ax.plot([0, 1], [0, 1], color="0.5", linestyle=":", label="Випадкове ранжування")
    ax.plot([0, 0, 1], [0, 1, 1], color="0.3", linestyle="-.", label="Ідеальне ранжування")
    ax.set(xlabel="Частка хибнопозитивних (FPR)", ylabel="Повнота (TPR)",
           title="ROC-криві моделей RF та LR", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(frameon=False, fontsize=9)
    ax.grid(color="0.85", linewidth=0.6)
    fig.tight_layout()
    return {"thresholds": result, "auc": aucs}, fig


if __name__ == "__main__":
    main()
    plt.show()
