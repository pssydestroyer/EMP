import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from utilities import load_data, metrics, print_metrics, visualize_classifier

SCORING = {"accuracy": "accuracy", "precision": "precision_weighted",
           "recall": "recall_weighted", "f1": "f1_weighted"}


def main():
    X, y = load_data()
    full = GaussianNB().fit(X, y)
    full_metrics = metrics(y, full.predict(X))
    print("GaussianNB на повних навчальних даних:")
    print_metrics(full_metrics)
    figures = [visualize_classifier(full, X, y, "GaussianNB: навчальні дані")]
    runs = {}
    for seed in [3, 12]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y)
        model = GaussianNB().fit(X_train, y_train)
        runs[seed] = metrics(y_test, model.predict(X_test))
        print(f"\nРозбиття random_state={seed}: навчання 320, тест 80.")
        print_metrics(runs[seed])
        figures.append(visualize_classifier(model, X_test, y_test,
                        f"GaussianNB: тест, random_state={seed}"))
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=3)
    values = cross_validate(GaussianNB(), X, y, cv=cv, scoring=SCORING)
    cv_metrics = {name: float(values["test_" + name].mean()) for name in SCORING}
    print("\nСередні метрики 3-кратної стратифікованої перевірки:")
    print_metrics(cv_metrics)
    return {"train": full_metrics, "runs": runs, "cv": cv_metrics}, figures


if __name__ == "__main__":
    main()
    plt.show()
