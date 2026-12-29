import numpy as np

from nanoriver.tensor import Tensor
from nanoriver.embedding import Embedding


class NanoRiverLM:
    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_dim,
        seed=42
    ):
        rng = np.random.default_rng(seed)

        self.embedding = Embedding(
            vocab_size,
            embed_dim,
            seed=seed
        )

        self.W1 = Tensor(
            rng.normal(
                0, 0.02,
                (embed_dim, hidden_dim)
            ).astype(np.float32)
        )

        self.b1 = Tensor(
            np.zeros(hidden_dim, dtype=np.float32)
        )

        self.W2 = Tensor(
            rng.normal(
                0, 0.02,
                (hidden_dim, vocab_size)
            ).astype(np.float32)
        )

        self.b2 = Tensor(
            np.zeros(vocab_size, dtype=np.float32)
        )

    def __call__(self, indices):
        x = self.embedding(indices)

        h = (x @ self.W1 + self.b1).relu()

        logits = h @ self.W2 + self.b2

        return logits

    def parameters(self):
        return (
            self.embedding.parameters()
            + [self.W1, self.b1, self.W2, self.b2]
        )

    def zero_grad(self):
        for p in self.parameters():
            p.grad.fill(0.0)
