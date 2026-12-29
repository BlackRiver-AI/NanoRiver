import numpy as np

from nanoriver.activations import relu, relu_backward
from nanoriver.backprop import linear_backward


class TrainableMLP:

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        seed=42
    ):

        rng = np.random.default_rng(seed)

        self.W1 = rng.normal(
            0, 0.02, (input_dim, hidden_dim)
        ).astype(np.float32)

        self.b1 = np.zeros(
            hidden_dim, dtype=np.float32
        )

        self.W2 = rng.normal(
            0, 0.02, (hidden_dim, output_dim)
        ).astype(np.float32)

        self.b2 = np.zeros(
            output_dim, dtype=np.float32
        )

    def forward(self, x):

        z1 = x @ self.W1 + self.b1

        h1 = relu(z1)

        predictions = h1 @ self.W2 + self.b2

        cache = (x, z1, h1)

        return predictions, cache

    def backward(self, cache, grad_output):

        x, z1, h1 = cache

        grad_h1, grad_W2, grad_b2 = linear_backward(
            h1,
            self.W2,
            grad_output
        )

        grad_z1 = relu_backward(
            z1,
            grad_h1
        )

        grad_x, grad_W1, grad_b1 = linear_backward(
            x,
            self.W1,
            grad_z1
        )

        gradients = {
            "W1": grad_W1,
            "b1": grad_b1,
            "W2": grad_W2,
            "b2": grad_b2
        }

        return gradients
