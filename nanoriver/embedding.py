import numpy as np


class Embedding:

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        seed=42
    ):
        rng = np.random.default_rng(seed)

        self.weights = rng.normal(
            loc=0.0,
            scale=0.02,
            size=(vocab_size, embedding_dim)
        ).astype(np.float32)

    def forward(self, token_ids):
        return self.weights[token_ids]
