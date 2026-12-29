import unittest

import numpy as np

from nanoriver.activations import relu_backward
from nanoriver.backprop import linear_backward
from nanoriver.losses import mse, mse_backward
from nanoriver.optimizers import sgd_step
from nanoriver.trainable_mlp import TrainableMLP


class TestBackpropagation(unittest.TestCase):
    def test_mse_backward(self):
        predictions = np.array([7.0, 4.0, 9.0])
        targets = np.array([10.0, 5.0, 8.0])
        expected = np.array([-2.0, -2.0 / 3.0, 2.0 / 3.0])
        np.testing.assert_allclose(mse_backward(predictions, targets), expected)
        np.testing.assert_allclose(mse_backward(predictions, predictions), 0.0)

    def test_mse_backward_shape_mismatch(self):
        with self.assertRaises(AssertionError):
            mse_backward(np.zeros((3,)), np.zeros((2,)))

    def test_relu_backward(self):
        x = np.array([-3.0, -1.0, 0.0, 2.0, 5.0])
        grad = np.ones(5)
        np.testing.assert_array_equal(relu_backward(x, grad), [0.0, 0.0, 0.0, 1.0, 1.0])
        np.testing.assert_array_equal(relu_backward(x, 2 * grad), [0.0, 0.0, 0.0, 2.0, 2.0])

    def test_relu_backward_shape_mismatch(self):
        with self.assertRaises(AssertionError):
            relu_backward(np.zeros((5,)), np.zeros((4,)))

    def test_linear_backward_shapes(self):
        x = np.random.default_rng(0).normal(size=(5, 3))
        weights = np.random.default_rng(1).normal(size=(3, 4))
        grad_output = np.random.default_rng(2).normal(size=(5, 4))
        grad_input, grad_weights, grad_bias = linear_backward(x, weights, grad_output)
        self.assertEqual(grad_input.shape, x.shape)
        self.assertEqual(grad_weights.shape, weights.shape)
        self.assertEqual(grad_bias.shape, (4,))
        np.testing.assert_allclose(grad_weights, x.T @ grad_output)
        np.testing.assert_allclose(grad_bias, grad_output.sum(axis=0))
        np.testing.assert_allclose(grad_input, grad_output @ weights.T)

    def test_sgd_step(self):
        class Dummy:
            pass

        model = Dummy()
        model.W = np.array([0.5, -1.0], dtype=np.float32)
        model.b = np.array([1.0], dtype=np.float32)
        grads = {
            "W": np.array([2.0, -4.0], dtype=np.float32),
            "b": np.array([0.5], dtype=np.float32),
        }
        sgd_step(model, grads, 0.01)
        np.testing.assert_allclose(model.W, [0.48, -0.96], rtol=1e-6)
        np.testing.assert_allclose(model.b, [0.995], rtol=1e-6)

        model = Dummy()
        model.W = np.array([0.5], dtype=np.float32)
        sgd_step(model, {"W": np.array([2.0], dtype=np.float32)}, 0.25)
        np.testing.assert_allclose(model.W, [0.0], atol=1e-7)

    def test_gradient_check(self):
        x = np.array([[1.0], [2.0]], dtype=np.float64)
        y = np.array([[5.0], [7.0]], dtype=np.float64)
        model = TrainableMLP(1, 8, 1)

        predictions, cache = model.forward(x)
        gradients = model.backward(cache, mse_backward(predictions, y))

        epsilon = 1e-4
        for name, analytic in gradients.items():
            parameter = getattr(model, name)
            for index in np.ndindex(parameter.shape):
                original = parameter[index].item()

                parameter[index] = original + epsilon
                pred_plus, _ = model.forward(x)
                loss_plus = mse(pred_plus, y)

                parameter[index] = original - epsilon
                pred_minus, _ = model.forward(x)
                loss_minus = mse(pred_minus, y)

                parameter[index] = original

                numerical = (loss_plus - loss_minus) / (2 * epsilon)

                np.testing.assert_allclose(
                    analytic[index],
                    numerical,
                    atol=1e-3,
                    rtol=1e-2,
                )

    def test_training_reduces_loss(self):
        x = np.array([[1], [2], [3], [4], [5]], dtype=np.float32)
        targets = np.array([[5], [7], [9], [11], [13]], dtype=np.float32)
        model = TrainableMLP(1, 8, 1)
        initial_loss = mse(model.forward(x)[0], targets)

        for _ in range(2000):
            predictions, cache = model.forward(x)
            grad_output = mse_backward(predictions, targets)
            gradients = model.backward(cache, grad_output)
            sgd_step(model, gradients, 0.01)

        final_loss = mse(model.forward(x)[0], targets)
        self.assertLess(final_loss, initial_loss)
        self.assertLess(final_loss, 1e-3)

    def test_generalization_after_training(self):
        x = np.array([[1], [2], [3], [4], [5]], dtype=np.float32)
        targets = np.array([[5], [7], [9], [11], [13]], dtype=np.float32)
        model = TrainableMLP(1, 8, 1)
        for _ in range(3000):
            predictions, cache = model.forward(x)
            gradients = model.backward(cache, mse_backward(predictions, targets))
            sgd_step(model, gradients, 0.01)
        x_test = np.array([[6], [7], [8], [10]], dtype=np.float32)
        predictions, _ = model.forward(x_test)
        np.testing.assert_allclose(predictions, [[15], [17], [19], [23]], atol=0.05)


if __name__ == "__main__":
    unittest.main()
