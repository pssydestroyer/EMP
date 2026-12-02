import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from utilities import load_data, metrics, print_metrics, visualize_classifier
from LR_1_task_4 import SCORING


def new_model():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))


def main():
    X, y = load_data()
    runs, figure = {}, None
    for seed in [3, 12]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y)
        model = new_model().fit(X_train, y_train)
        runs[seed] = metrics(y_test, model.predict(X_test))
        print(f"SVM: random_state={seed}, навчання 320, тест 80.")
        print_metrics(runs[seed])
        if seed == 3:
            figure = visualize_classifier(model, X_test, y_test, "SVM: тест, random_state=3")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=3)
    values = cross_validate(new_model(), X, y, cv=cv, scoring=SCORING)
    cv_metrics = {name: float(values["test_" + name].mean()) for name in SCORING}
    print("\nSVM: середні метрики 3-кратної перевірки:")
    print_metrics(cv_metrics)
    return {"runs": runs, "cv": cv_metrics}, figure


if __name__ == "__main__":
    main()
    plt.show()
