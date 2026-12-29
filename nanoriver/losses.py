import numpy as np


def mse(predictions, targets):

    assert predictions.shape == targets.shape, (
        f"Formes incompatibles : "
        f"{predictions.shape} et {targets.shape}"
    )

    errors = predictions - targets

    squared_errors = errors ** 2

    return np.mean(squared_errors)
