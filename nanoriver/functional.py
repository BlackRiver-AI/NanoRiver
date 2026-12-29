import numpy as np

from nanoriver.tensor import Tensor


def softmax(logits):

    shifted = logits - np.max(
        logits,
        axis=-1,
        keepdims=True
    )

    exp_values = np.exp(shifted)

    return exp_values / np.sum(
        exp_values,
        axis=-1,
        keepdims=True
    )


def log_softmax(logits):

    shifted = logits - np.max(
        logits,
        axis=-1,
        keepdims=True
    )

    log_sum_exp = np.log(
        np.sum(
            np.exp(shifted),
            axis=-1,
            keepdims=True
        )
    )

    return shifted - log_sum_exp


def cross_entropy(logits, targets):

    assert isinstance(logits, Tensor)

    assert logits.data.ndim == 2

    batch_size, vocab_size = logits.data.shape

    targets = np.asarray(targets)

    assert targets.shape == (batch_size,)

    assert np.issubdtype(
        targets.dtype,
        np.integer
    )

    assert np.all(targets >= 0)

    assert np.all(targets < vocab_size)

    log_probs = log_softmax(
        logits.data
    )

    rows = np.arange(batch_size)

    loss_value = -np.mean(
        log_probs[rows, targets]
    )

    out = Tensor(
        loss_value,
        parents=(logits,),
        op="cross_entropy"
    )

    def _backward():

        probs = np.exp(log_probs)

        grad = probs.copy()

        grad[rows, targets] -= 1.0

        grad /= batch_size

        logits.grad += grad * out.grad

    out._backward = _backward

    return out
