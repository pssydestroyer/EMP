import numpy as np
from LR_1_task_1 import preprocess


def main():
    data = np.array([[-1.3, 3.9, 4.5], [-5.3, -4.2, 3.3],
                     [-5.2, -6.5, -1.1], [-5.2, 2.6, -2.2]])
    result = preprocess(data, 1.8)
    assert np.array_equal(result["Бінаризація"],
                          np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 1, 0]]))
    return result


if __name__ == "__main__":
    main()
