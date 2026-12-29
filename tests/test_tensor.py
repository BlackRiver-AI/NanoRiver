import unittest

import numpy as np

from nanoriver.tensor import Tensor, unbroadcast


class TestTensor(unittest.TestCase):
    def test_repr(self):
        x = Tensor(3.0)
        self.assertIn("Tensor(data=3.0", repr(x))
        self.assertIn("op=''", repr(x))

    def test_add(self):
        a = Tensor(2.0)
        b = Tensor(3.0)
        c = a + b
        self.assertEqual(float(c.data), 5.0)
        c.backward()
        self.assertEqual(float(a.grad), 1.0)
        self.assertEqual(float(b.grad), 1.0)

    def test_mul(self):
        a = Tensor(2.0)
        b = Tensor(3.0)
        c = a * b
        self.assertEqual(float(c.data), 6.0)
        c.backward()
        self.assertEqual(float(a.grad), 3.0)
        self.assertEqual(float(b.grad), 2.0)

    def test_pow(self):
        x = Tensor(3.0)
        y = x ** 2
        self.assertEqual(float(y.data), 9.0)
        y.backward()
        self.assertEqual(float(x.grad), 6.0)

    def test_x_times_x(self):
        x = Tensor(3.0)
        y = x * x
        y.backward()
        self.assertEqual(float(x.grad), 6.0)

    def test_shared_variable(self):
        # y = x*x + x*x = 2x^2 -> dy/dx = 4x = 12 en x=3
        x = Tensor(3.0)
        y = x * x + x * x
        self.assertEqual(float(y.data), 18.0)
        y.backward()
        self.assertTrue(np.isclose(x.grad, 12.0))

    def test_x_plus_x_plus_x(self):
        x = Tensor(3.0)
        y = x + x + x
        y.backward()
        self.assertEqual(float(x.grad), 3.0)

    def test_relu_negative(self):
        x = Tensor(-2.0)
        y = x.relu()
        self.assertEqual(float(y.data), 0.0)
        y.backward()
        self.assertEqual(float(x.grad), 0.0)

    def test_relu_positive(self):
        x = Tensor(2.0)
        y = x.relu()
        self.assertEqual(float(y.data), 2.0)
        y.backward()
        self.assertEqual(float(x.grad), 1.0)

    def test_relu_zero(self):
        x = Tensor(0.0)
        y = x.relu()
        y.backward()
        self.assertEqual(float(x.grad), 0.0)

    def test_mean_of_four(self):
        x = Tensor([1.0, 2.0, 3.0, 4.0])
        y = x.mean()
        self.assertEqual(float(y.data), 2.5)
        y.backward()
        np.testing.assert_allclose(x.grad, [0.25, 0.25, 0.25, 0.25])

    def test_sum(self):
        x = Tensor([1.0, 2.0, 3.0])
        y = x.sum()
        self.assertEqual(float(y.data), 6.0)
        y.backward()
        np.testing.assert_array_equal(x.grad, [1.0, 1.0, 1.0])

        z = Tensor([[1.0, 2.0], [3.0, 4.0]])
        z.sum().backward()
        np.testing.assert_array_equal(z.grad, np.ones((2, 2)))

    def test_broadcast_add_sums_bias_gradient(self):
        x = Tensor(np.ones((5, 8), dtype=np.float32))
        b = Tensor(np.zeros(8, dtype=np.float32))
        out = x + b
        out.grad = np.ones((5, 8), dtype=np.float32)
        out._backward()
        np.testing.assert_allclose(x.grad, np.ones((5, 8)))
        np.testing.assert_allclose(b.grad, np.full(8, 5.0))

    def test_broadcast_mean_gradient(self):
        x = Tensor(np.ones((5, 8), dtype=np.float32))
        b = Tensor(np.zeros(8, dtype=np.float32))
        loss = (x + b).mean()
        loss.backward()
        np.testing.assert_allclose(x.grad, np.full((5, 8), 1.0 / 40.0))
        np.testing.assert_allclose(b.grad, np.full(8, 5.0 / 40.0))

    def test_unbroadcast(self):
        g = np.ones((5, 8), dtype=np.float32)
        self.assertEqual(unbroadcast(g, (8,)).shape, (8,))
        np.testing.assert_allclose(unbroadcast(g, (8,)), np.full(8, 5.0))
        np.testing.assert_allclose(unbroadcast(g, (1, 8)), np.full((1, 8), 5.0))
        np.testing.assert_allclose(unbroadcast(g, ()), 40.0)
        np.testing.assert_allclose(unbroadcast(g, (5, 1)), np.full((5, 1), 8.0))

    def test_matmul(self):
        a_data = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        b_data = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
        a = Tensor(a_data)
        b = Tensor(b_data)
        out = a @ b
        np.testing.assert_allclose(out.data, a_data @ b_data)
        out.grad = np.ones((2, 2), dtype=np.float32)
        out._backward()
        np.testing.assert_allclose(a.grad, np.ones((2, 2)) @ b_data.T)
        np.testing.assert_allclose(b.grad, a_data.T @ np.ones((2, 2)))

    def test_operators_radd_rmul_rsub_neg_sub(self):
        x = Tensor(2.0)
        y = 3 + x
        y.backward()
        self.assertEqual(float(x.grad), 1.0)

        x = Tensor(2.0)
        y = 3 * x
        y.backward()
        self.assertEqual(float(x.grad), 3.0)

        x = Tensor(2.0)
        y = 3 - x
        y.backward()
        self.assertEqual(float(x.grad), -1.0)

        x = Tensor(2.0)
        y = -x
        y.backward()
        self.assertEqual(float(x.grad), -1.0)

        x = Tensor(2.0)
        y = x - 3
        y.backward()
        self.assertEqual(float(x.grad), 1.0)

    def test_backward_requires_scalar(self):
        x = Tensor([1.0, 2.0])
        y = x * x
        with self.assertRaises(AssertionError):
            y.backward()

    def test_repeated_backward_with_reset(self):
        x = Tensor(3.0)
        y = x ** 2
        y.backward()
        first = x.grad.copy()
        self.assertEqual(float(first), 6.0)

        x.grad.fill(0)
        y.backward()
        np.testing.assert_allclose(x.grad, first)

    def test_leaf_grad_accumulates_without_reset(self):
        x = Tensor(3.0)
        y = x ** 2
        y.backward()
        y.backward()
        self.assertEqual(float(x.grad), 12.0)

    def test_autograd_training_reduces_loss(self):
        x = Tensor([[1], [2], [3], [4], [5]])
        targets = Tensor([[5], [7], [9], [11], [13]])
        rng = np.random.default_rng(42)
        W1 = Tensor(rng.normal(0, 0.02, (1, 8)))
        b1 = Tensor(np.zeros(8))
        W2 = Tensor(rng.normal(0, 0.02, (8, 1)))
        b2 = Tensor(np.zeros(1))
        parameters = [W1, b1, W2, b2]

        def forward():
            hidden = (x @ W1 + b1).relu()
            predictions = hidden @ W2 + b2
            loss = ((predictions - targets) ** 2).mean()
            return predictions, loss

        initial_loss = float(forward()[1].data)
        for _ in range(1000):
            _, loss = forward()
            for p in parameters:
                p.grad.fill(0)
            loss.backward()
            for p in parameters:
                p.data -= 0.01 * p.grad

        predictions, final_loss = forward()
        self.assertLess(float(final_loss.data), initial_loss)
        self.assertLess(float(final_loss.data), 1e-3)
        self.assertEqual(predictions.data.shape, (5, 1))


if __name__ == "__main__":
    unittest.main()
