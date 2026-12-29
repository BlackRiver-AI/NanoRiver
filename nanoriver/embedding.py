import numpy as np

from nanoriver.tensor import Tensor


def embedding_lookup(weight, indices):
    indices = np.asarray(indices)

    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("indices must be integers")

    if np.any(indices < 0) or np.any(indices >= weight.data.shape[0]):
        raise IndexError("embedding index out of range")

    out = Tensor(
        weight.data[indices],
        parents=(weight,),
        op="embedding"
    )

    def _backward():
        np.add.at(weight.grad, indices, out.grad)

    out._backward = _backward

    return out


class Embedding:
    def __init__(
        self,
        vocab_size,
        dim=None,
        seed=42,
        embedding_dim=None
    ):
        if dim is None:
            dim = embedding_dim
        assert dim is not None, "embedding dimension is required"

        rng = np.random.default_rng(seed)

        self.weight = Tensor(
            rng.normal(
                0.0, 0.02,
                (vocab_size, dim)
            ).astype(np.float32)
        )

    def __call__(self, indices):
        return embedding_lookup(self.weight, indices)

    def forward(self, token_ids):
        """Compatibilité leçon 02 : retourne directement le tableau NumPy."""
        return self(token_ids).data

    @property
    def weights(self):
        """Compatibilité leçon 02 : accès direct aux valeurs NumPy."""
        return self.weight.data

    def parameters(self):
        return [self.weight]
