import numpy as np
from sklearn import preprocessing


def preprocess(data, threshold):
    result = {
        "Вхідні дані": data,
        "Бінаризація": preprocessing.Binarizer(threshold=threshold).transform(data),
        "Стандартизація": preprocessing.scale(data),
        "Масштабування MinMax": preprocessing.MinMaxScaler().fit_transform(data),
        "Нормалізація L1": preprocessing.normalize(data, norm="l1"),
        "Нормалізація L2": preprocessing.normalize(data, norm="l2"),
    }
    np.set_printoptions(precision=4, suppress=True)
    print(f"Поріг бінаризації: {threshold}")
    for name, values in result.items():
        print(f"\n{name}:\n{values}")
    scaled = result["Стандартизація"]
    print("\nСереднє після стандартизації:", scaled.mean(axis=0))
    print("Стандартне відхилення:", scaled.std(axis=0))
    assert np.allclose(scaled.mean(axis=0), 0)
    assert np.allclose(scaled.std(axis=0), 1)
    assert np.allclose(np.abs(result["Нормалізація L1"]).sum(axis=1), 1)
    assert np.allclose(np.linalg.norm(result["Нормалізація L2"], axis=1), 1)
    return result


def main():
    data = np.array([[5.1, -2.9, 3.3], [-1.2, 7.8, -6.1],
                     [3.9, 0.4, 2.1], [7.3, -9.9, -4.5]])
    result = preprocess(data, 2.1)
    labels = ["red", "black", "red", "green", "black", "yellow", "white"]
    encoder = preprocessing.LabelEncoder().fit(labels)
    print("\nКодування міток:")
    for number, label in enumerate(encoder.classes_):
        print(f"{label} -> {number}")
    encoded = encoder.transform(["green", "red", "black"])
    decoded = encoder.inverse_transform([3, 0, 4, 1])
    print("green, red, black ->", encoded)
    print("3, 0, 4, 1 ->", decoded)
    assert list(encoded) == [1, 2, 0]
    assert list(decoded) == ["white", "black", "yellow", "green"]
    return result, encoded, decoded


if __name__ == "__main__":
    main()
