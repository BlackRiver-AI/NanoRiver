import numpy as np


def relu(x):
    return np.maximum(0, x)


def relu_backward(x, grad_output):
    assert x.shape == grad_output.shape

    return grad_output * (x > 0)
