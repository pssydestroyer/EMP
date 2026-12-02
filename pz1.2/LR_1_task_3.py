import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from utilities import visualize_classifier, metrics, print_metrics


def main():
    X = np.array([[3.1, 7.2], [4, 6.7], [2.9, 8], [5.1, 4.5],
                  [6, 5], [5.6, 5], [3.3, 0.4], [3.9, 0.9],
                  [2.8, 1], [0.5, 3.4], [1, 4], [0.6, 4.9]])
    y = np.repeat(np.arange(4), 3)
    classifier = OneVsRestClassifier(LogisticRegression(solver="liblinear", C=1))
    classifier.fit(X, y)
    result = metrics(y, classifier.predict(X))
    print("Логістична регресія: 12 навчальних точок, 4 класи.")
    print_metrics(result)
    print("Оцінка на навчальних даних; окремої тестової вибірки тут немає.")
    fig = visualize_classifier(classifier, X, y, "Логістична регресія")
    return result, fig


if __name__ == "__main__":
    main()
    plt.show()
