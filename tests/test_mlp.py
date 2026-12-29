import unittest

import numpy as np

from nanoriver.activations import relu
from nanoriver.embedding import Embedding
from nanoriver.mlp import MLP


class TestMLP(unittest.TestCase):
    def test_forward_shape(self):
        mlp = MLP(128, 512, 128)
        x = np.random.default_rng(0).normal(size=(4, 128)).astype(np.float32)
        y = mlp.forward(x)
        self.assertEqual(y.shape, (4, 128))

    def test_forward_matches_manual_formula(self):
        mlp = MLP(128, 64, 128)
        x = np.random.default_rng(1).normal(size=(4, 128)).astype(np.float32)
        hidden = mlp.linear1.forward(x)
        expected = mlp.linear2.forward(relu(hidden))
        np.testing.assert_allclose(mlp.forward(x), expected, rtol=1e-5, atol=1e-5)

    def test_parameter_counts(self):
        # Test 3 — 128 -> 512 -> 128 puis 128 -> 1024 -> 128.
        for hidden_dim, linear1_params, linear2_params in (
            (512, 66048, 65664),
            (1024, 132096, 131200),
        ):
            mlp = MLP(128, hidden_dim, 128)
            got1 = mlp.linear1.weights.size + mlp.linear1.bias.size
            got2 = mlp.linear2.weights.size + mlp.linear2.bias.size
            self.assertEqual(got1, linear1_params)
            self.assertEqual(got2, linear2_params)
            self.assertEqual(got1 + got2, linear1_params + linear2_params)

        embedding = Embedding(512, 128)
        mlp = MLP(128, 512, 128)
        self.assertEqual(
            embedding.weights.size + 66048 + 65664,
            197248,
        )
        self.assertEqual(mlp.linear1.weights.shape, (128, 512))
        self.assertEqual(mlp.linear2.weights.shape, (512, 128))

    def test_layers_use_different_seeds(self):
        mlp = MLP(8, 8, 8)
        self.assertFalse(np.array_equal(mlp.linear1.weights, mlp.linear2.weights))

    def test_non_linearity_changes_output(self):
        mlp = MLP(4, 8, 2)
        x = np.array([[-1.0, 2.0, -3.0, 4.0]], dtype=np.float32)
        linear_only = mlp.linear2.forward(mlp.linear1.forward(x))
        self.assertFalse(np.allclose(mlp.forward(x), linear_only))

    def test_batch_input(self):
        mlp = MLP(128, 64, 128)
        x = np.zeros((2, 4, 128), dtype=np.float32)
        self.assertEqual(mlp.forward(x).shape, (2, 4, 128))


if __name__ == "__main__":
    unittest.main()
