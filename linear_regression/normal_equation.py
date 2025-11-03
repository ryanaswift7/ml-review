import numpy as np

def lin_reg_normal_eq(X: list[list[float]], y: list[float]) -> list[float]:
    X = np.array(X)
    y = np.array(y).reshape(-1, 1)

    bias = np.ones((X.shape[0], 1))
    X = np.concat((bias, X), axis=1)

    try:
        theta = np.linalg.inv(X.T @ X) @ X.T @ y
    except np.linalg.LinAlgError:
        theta = np.linalg.pinv(X.T @ X) @ X.T @ y

    return np.round(theta.flatten(), 4).tolist()
    