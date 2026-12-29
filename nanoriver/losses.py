import numpy as np


def mse(predictions, targets):
    assert predictions.shape == targets.shape

    return np.mean((predictions - targets) ** 2)


def mse_backward(predictions, targets):
    assert predictions.shape == targets.shape

    n = predictions.size

    return 2.0 * (predictions - targets) / n
