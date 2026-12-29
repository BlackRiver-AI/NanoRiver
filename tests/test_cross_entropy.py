import unittest

import numpy as np

from nanoriver.functional import (
    cross_entropy,
    log_softmax,
    softmax,
)
from nanoriver.tensor import Tensor


class TestSoftmax(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        logits = np.array([
            [1.0, 2.0, 3.0],
            [1000.0, 1002.0, 999.0],
        ])
        probs = softmax(logits)
        np.testing.assert_allclose(probs.sum(axis=-1), [1.0, 1.0], atol=1e-6)
        self.assertTrue(np.all(probs > 0))

    def test_softmax_known_values(self):
        logits = np.array([[1000.0, 1002.0, 999.0]])
        expected = np.array([[0.1141952, 0.84379473, 0.04201007]])
        np.testing.assert_allclose(softmax(logits), expected, atol=1e-6)

    def test_softmax_lab_values(self):
        logits = np.array([[2.0, 5.0, 1.0, -2.0, 3.0]])
        probs = softmax(logits)
        self.assertEqual(int(np.argmax(probs)), 1)
        np.testing.assert_allclose(
            probs[0],
            [0.04133937, 0.8303235, 0.01520791, 0.00075716, 0.11237207],
            atol=1e-6,
        )

    def test_softmax_shift_invariance(self):
        a = np.array([2.0, 5.0, 1.0])
        b = np.array([102.0, 105.0, 101.0])
        np.testing.assert_allclose(softmax(a), softmax(b), atol=1e-6)

    def test_softmax_stability(self):
        logits = np.array([[10000.0, 10001.0, 10002.0]])
        probs = softmax(logits)
        self.assertTrue(np.all(np.isfinite(probs)))
        np.testing.assert_allclose(probs.sum(axis=-1), [1.0], atol=1e-6)


class TestLogSoftmax(unittest.TestCase):
    def test_exp_log_softmax_equals_softmax(self):
        logits = np.array([
            [1.0, 2.0, 3.0],
            [1000.0, 1002.0, 999.0],
        ])
        np.testing.assert_allclose(
            np.exp(log_softmax(logits)),
            softmax(logits),
            atol=1e-6,
        )

    def test_known_values(self):
        logits = np.array([[1000.0, 1002.0, 999.0]])
        expected = np.array([[-2.169846, -0.169846, -3.169846]])
        np.testing.assert_allclose(log_softmax(logits), expected, atol=1e-5)

    def test_stability_with_extreme_logits(self):
        logits = np.array([[0.0, -1000.0]])
        log_probs = log_softmax(logits)
        self.assertTrue(np.all(np.isfinite(log_probs)))
        np.testing.assert_allclose(log_probs, [[0.0, -1000.0]], atol=1e-3)
        np.testing.assert_allclose(np.exp(log_probs), [[1.0, 0.0]], atol=1e-7)


class TestCrossEntropy(unittest.TestCase):
    def test_single_example(self):
        logits = Tensor(
            np.log([[0.05, 0.10, 0.80, 0.05]])
        )
        loss = cross_entropy(logits, np.array([2]))
        np.testing.assert_allclose(loss.data, -np.log(0.80), atol=1e-6)

    def test_batch_example(self):
        probabilities = np.array([
            [0.05, 0.10, 0.80, 0.05],
            [0.10, 0.70, 0.10, 0.10],
        ])
        logits = Tensor(np.log(probabilities))
        loss = cross_entropy(logits, np.array([2, 1]))
        expected = -(np.log(0.80) + np.log(0.70)) / 2
        np.testing.assert_allclose(loss.data, expected, atol=1e-6)
        np.testing.assert_allclose(loss.data, 0.289909, atol=1e-6)

    def test_uniform_initial_loss(self):
        logits = Tensor(np.zeros((3, 4), dtype=np.float32))
        loss = cross_entropy(logits, np.array([0, 1, 2]))
        np.testing.assert_allclose(loss.data, np.log(4), atol=1e-6)

    def test_gradient_single_example(self):
        probabilities = np.array([[0.05, 0.10, 0.80, 0.05]])
        logits = Tensor(np.log(probabilities))
        loss = cross_entropy(logits, np.array([2]))
        loss.backward()
        expected = probabilities.copy()
        expected[0, 2] -= 1.0
        np.testing.assert_allclose(logits.grad, expected, atol=1e-6)
        np.testing.assert_allclose(
            logits.grad,
            [[0.05, 0.10, -0.20, 0.05]],
            atol=1e-6,
        )

    def test_gradient_batch(self):
        probabilities = np.array([
            [0.05, 0.10, 0.80, 0.05],
            [0.10, 0.70, 0.10, 0.10],
        ])
        targets = np.array([2, 1])
        logits = Tensor(np.log(probabilities))
        loss = cross_entropy(logits, targets)
        loss.backward()

        expected = probabilities.copy()
        expected[0, 2] -= 1.0
        expected[1, 1] -= 1.0
        expected /= 2
        np.testing.assert_allclose(logits.grad, expected, atol=1e-6)

    def test_gradient_rows_sum_to_zero(self):
        logits = Tensor(np.array([[0.2, 0.4, -0.1]], dtype=np.float32))
        loss = cross_entropy(logits, np.array([1]))
        loss.backward()
        np.testing.assert_allclose(logits.grad.sum(axis=-1), [0.0], atol=1e-7)
        np.testing.assert_allclose(logits.grad.sum(), 0.0, atol=1e-7)

    def test_gradient_check_single_example(self):
        logits = Tensor(np.array([[0.2, 0.4, -0.1]], dtype=np.float32))
        targets = np.array([1])
        loss = cross_entropy(logits, targets)
        loss.backward()
        analytic = logits.grad.copy()

        epsilon = 2e-3
        for index in np.ndindex(logits.data.shape):
            original = logits.data[index]
            logits.data[index] = np.float32(original + epsilon)
            loss_plus = float(cross_entropy(logits, targets).data)
            logits.data[index] = np.float32(original - epsilon)
            loss_minus = float(cross_entropy(logits, targets).data)
            logits.data[index] = original
            numerical = (loss_plus - loss_minus) / (2 * epsilon)
            np.testing.assert_allclose(
                analytic[index],
                numerical,
                atol=1e-3,
                rtol=1e-2,
            )

    def test_gradient_check_batch(self):
        data = np.array([
            [0.2, 0.4, -0.1, 0.3],
            [-0.5, 0.1, 0.8, 0.0],
        ], dtype=np.float32)
        targets = np.array([1, 2])
        logits = Tensor(data.copy())
        loss = cross_entropy(logits, targets)
        loss.backward()
        analytic = logits.grad.copy()

        epsilon = 2e-3
        for index in np.ndindex(logits.data.shape):
            original = logits.data[index]
            logits.data[index] = np.float32(original + epsilon)
            loss_plus = float(cross_entropy(logits, targets).data)
            logits.data[index] = np.float32(original - epsilon)
            loss_minus = float(cross_entropy(logits, targets).data)
            logits.data[index] = original
            numerical = (loss_plus - loss_minus) / (2 * epsilon)
            np.testing.assert_allclose(
                analytic[index],
                numerical,
                atol=1e-3,
                rtol=1e-2,
            )

    def test_invalid_inputs(self):
        with self.assertRaises(AssertionError):
            cross_entropy(np.zeros((1, 3)), np.array([0]))
        with self.assertRaises(AssertionError):
            cross_entropy(Tensor(np.zeros(3)), np.array([0]))
        with self.assertRaises(AssertionError):
            cross_entropy(Tensor(np.zeros((2, 3))), np.array([0]))
        with self.assertRaises(AssertionError):
            cross_entropy(Tensor(np.zeros((2, 3))), np.array([0.0, 1.0]))
        with self.assertRaises(AssertionError):
            cross_entropy(Tensor(np.zeros((2, 3))), np.array([-1, 0]))
        with self.assertRaises(AssertionError):
            cross_entropy(Tensor(np.zeros((2, 3))), np.array([0, 3]))

    def test_bigram_training(self):
        vocab_size = 4
        tokens = np.array([
            0, 1, 2, 3,
            0, 1, 2, 3,
            0, 1, 2, 3,
            0, 1, 2, 3,
            0,
        ])
        x = Tensor(np.eye(vocab_size, dtype=np.float32)[tokens[:-1]])
        targets = tokens[1:]
        W = Tensor(np.zeros((vocab_size, vocab_size), dtype=np.float32))

        initial_loss = None
        for epoch in range(2000):
            logits = x @ W
            loss = cross_entropy(logits, targets)
            if epoch == 0:
                initial_loss = float(loss.data)
            W.grad.fill(0)
            loss.backward()
            W.data -= 0.5 * W.grad

        final_loss = float(loss.data)
        self.assertAlmostEqual(initial_loss, np.log(4), places=5)
        self.assertLess(final_loss, initial_loss)
        self.assertLess(final_loss, 0.01)
        np.testing.assert_array_equal(np.argmax(W.data, axis=-1), [1, 2, 3, 0])
        probs = softmax(W.data)
        expected_probs = probs[np.arange(4), [1, 2, 3, 0]]
        self.assertTrue(np.all(expected_probs > 0.99))


if __name__ == "__main__":
    unittest.main()
