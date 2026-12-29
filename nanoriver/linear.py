import numpy as np


class Linear:

    def __init__(
        self,
        input_dim,
        output_dim,
        seed=42
    ):
        rng = np.random.default_rng(seed)

        self.weights = rng.normal(
            0.0,
            0.02,
            size=(input_dim, output_dim)
        ).astype(np.float32)

        self.bias = np.zeros(
            output_dim,
            dtype=np.float32
        )

    def forward(self, x):
        return x @ self.weights + self.bias
