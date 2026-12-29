import unittest

import numpy as np

from nanoriver.linear import Linear


class TestLinear(unittest.TestCase):
    def test_shapes(self):
        layer = Linear(128, 64)
        self.assertEqual(layer.weights.shape, (128, 64))
        self.assertEqual(layer.bias.shape, (64,))
        self.assertEqual(layer.weights.dtype, np.float32)
        self.assertEqual(layer.bias.dtype, np.float32)

    def test_forward_formula(self):
        layer = Linear(128, 64)
        x = np.random.default_rng(1).normal(size=(4, 128)).astype(np.float32)
        y = layer.forward(x)
        self.assertEqual(y.shape, (4, 64))
        np.testing.assert_allclose(y, x @ layer.weights + layer.bias, rtol=1e-5, atol=1e-5)

    def test_seed_reproducibility(self):
        a = Linear(128, 64, seed=42)
        b = Linear(128, 64, seed=42)
        c = Linear(128, 64, seed=7)
        self.assertTrue(np.array_equal(a.weights, b.weights))
        self.assertFalse(np.array_equal(a.weights, c.weights))

    def test_parameter_counts(self):
        # Test 3 — 128 x out_dim + out_dim.
        for out_dim in (64, 256, 512):
            layer = Linear(128, out_dim)
            self.assertEqual(layer.weights.size, 128 * out_dim)
            self.assertEqual(layer.bias.size, out_dim)
            self.assertEqual(
                layer.weights.size + layer.bias.size,
                128 * out_dim + out_dim,
            )

    def test_bias_on_zero_input(self):
        # Test 4 — entrée nulle => sortie égale au biais.
        layer = Linear(128, 64)
        zeros = np.zeros((4, 128), dtype=np.float32)
        self.assertTrue(np.all(layer.forward(zeros) == 0))

        layer.bias = np.arange(1, 65, dtype=np.float32)
        out = layer.forward(zeros)
        np.testing.assert_array_equal(out, np.tile(layer.bias, (4, 1)))

    def test_expansion_then_compression(self):
        # Test 5 — (4, 128) -> (4, 512) -> (4, 128).
        x = np.random.default_rng(2).normal(size=(4, 128)).astype(np.float32)
        up = Linear(128, 512, seed=42)
        down = Linear(512, 128, seed=43)
        h = up.forward(x)
        y = down.forward(h)
        self.assertEqual(h.shape, (4, 512))
        self.assertEqual(y.shape, x.shape)

    def test_batch_input(self):
        layer = Linear(128, 64)
        x = np.zeros((2, 4, 128), dtype=np.float32)
        self.assertEqual(layer.forward(x).shape, (2, 4, 64))


if __name__ == "__main__":
    unittest.main()
