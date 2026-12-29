import numpy as np


def linear_backward(x, weights, grad_output):

    grad_weights = x.T @ grad_output

    grad_bias = np.sum(grad_output, axis=0)

    grad_input = grad_output @ weights.T

    assert grad_weights.shape == weights.shape
    assert grad_input.shape == x.shape

    return grad_input, grad_weights, grad_bias
