import unittest

import numpy as np

from nanoriver.activations import relu


class TestReLU(unittest.TestCase):
    def test_values(self):
        # Test 1 — comportement sur [-10, -1, 0, 1, 10].
        x = np.array([-10, -1, 0, 1, 10], dtype=np.float32)
        np.testing.assert_array_equal(relu(x), [0, 0, 0, 1, 10])

    def test_keeps_shape_and_dtype(self):
        x = np.array([[-2.0, 3.0], [0.0, -0.5]], dtype=np.float32)
        y = relu(x)
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y.dtype, x.dtype)
        np.testing.assert_array_equal(y, [[0.0, 3.0], [0.0, 0.0]])

    def test_non_linearity(self):
        # Test 2 — ReLU(a + b) != ReLU(a) + ReLU(b) sur les négatifs.
        self.assertEqual(relu(2 + 3), relu(2) + relu(3))
        self.assertNotEqual(relu(-2 + 3), relu(-2) + relu(3))
        self.assertEqual(relu(-2 + 3), 1)
        self.assertEqual(relu(-2) + relu(3), 3)

    def test_non_negative_output(self):
        x = np.array([-3.0, -0.1, 0.0, 0.1, 3.0])
        self.assertTrue(np.all(relu(x) >= 0))


if __name__ == "__main__":
    unittest.main()
