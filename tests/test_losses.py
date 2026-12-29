import unittest

import numpy as np

from nanoriver.losses import mse


class TestMSE(unittest.TestCase):
    def test_lesson_example(self):
        predictions = np.array([7, 4, 9], dtype=np.float32)
        targets = np.array([10, 5, 8], dtype=np.float32)
        loss = mse(predictions, targets)
        self.assertTrue(np.isclose(loss, 11 / 3))

    def test_perfect_prediction_is_zero(self):
        # Test 4 — prédiction parfaite => loss nulle.
        targets = np.array([5, 7, 9], dtype=np.float32)
        self.assertEqual(mse(targets, targets), 0.0)

    def test_double_error_quadruples_loss(self):
        # Test 4 — erreur doublée => contribution x4.
        targets = np.array([10, 5, 8], dtype=np.float32)
        errors = np.array([3, -1, 1], dtype=np.float32)
        loss_1x = mse(targets + errors, targets)
        loss_2x = mse(targets + 2 * errors, targets)
        np.testing.assert_allclose(loss_2x, 4 * loss_1x)
        np.testing.assert_allclose(loss_1x, 11 / 3)

    def test_returns_scalar(self):
        loss = mse(np.zeros((4, 128), dtype=np.float32), np.ones((4, 128), dtype=np.float32))
        self.assertEqual(np.ndim(loss), 0)
        self.assertTrue(np.isclose(loss, 1.0))

    def test_shape_mismatch_raises(self):
        with self.assertRaises(AssertionError):
            mse(np.zeros((3,), dtype=np.float32), np.zeros((2,), dtype=np.float32))
        with self.assertRaises(AssertionError):
            mse(np.zeros((4, 1), dtype=np.float32), np.zeros((4,), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
