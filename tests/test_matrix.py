import unittest

import numpy as np

from nanoriver.matrix import matmul_manual


class TestMatmulManual(unittest.TestCase):
    def test_example_from_lesson(self):
        x = np.array([[2, 3, 4]], dtype=np.float32)
        w = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
        y = matmul_manual(x, w)
        self.assertEqual(y.shape, (1, 2))
        np.testing.assert_allclose(y, [[31.0, 40.0]])
        np.testing.assert_allclose(y, x @ w)

    def test_matches_numpy_on_random_shapes(self):
        # Test 1 — comparaison avec NumPy sur plusieurs dimensions.
        rng = np.random.default_rng(0)
        for (m, k), (k2, n) in (
            ((1, 3), (3, 2)),
            ((4, 128), (128, 64)),
            ((16, 32), (32, 64)),
            ((2, 256), (256, 8)),
        ):
            a = rng.normal(size=(m, k)).astype(np.float32)
            b = rng.normal(size=(k2, n)).astype(np.float32)
            ours = matmul_manual(a, b)
            self.assertEqual(ours.shape, (m, n))
            np.testing.assert_allclose(ours, a @ b, rtol=1e-5, atol=1e-5)

    def test_invalid_inner_dimensions(self):
        # Test 2 — (4, 128) x (64, 128) doit lever une AssertionError.
        a = np.zeros((4, 128), dtype=np.float32)
        b = np.zeros((64, 128), dtype=np.float32)
        with self.assertRaises(AssertionError):
            matmul_manual(a, b)

    def test_requires_2d_inputs(self):
        a = np.zeros(3, dtype=np.float32)
        b = np.zeros((3, 2), dtype=np.float32)
        with self.assertRaises(AssertionError):
            matmul_manual(a, b)
        c = np.zeros((2, 3, 4), dtype=np.float32)
        with self.assertRaises(AssertionError):
            matmul_manual(c, c)

    def test_dtype_is_preserved(self):
        a = np.array([[1, 2]], dtype=np.int64)
        b = np.array([[3], [4]], dtype=np.int64)
        y = matmul_manual(a, b)
        self.assertEqual(y.dtype, np.int64)
        self.assertEqual(y.tolist(), [[11]])


if __name__ == "__main__":
    unittest.main()
