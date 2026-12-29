"""Leçon 06 — les quatre expériences du moteur d'autograd."""

import numpy as np

from nanoriver.tensor import Tensor
from nanoriver.trainable_mlp import TrainableMLP
from nanoriver.losses import mse, mse_backward
from nanoriver.optimizers import sgd_step


x_data = np.array([[1], [2], [3], [4], [5]], dtype=np.float32)
y_data = np.array([[5], [7], [9], [11], [13]], dtype=np.float32)
x_test_data = np.array([[6], [7], [8], [10]], dtype=np.float32)


def train_autograd(epochs=10000, learning_rate=0.01, seed=42):
    x = Tensor(x_data)
    targets = Tensor(y_data)
    rng = np.random.default_rng(seed)
    W1 = Tensor(rng.normal(0, 0.02, (1, 8)))
    b1 = Tensor(np.zeros(8))
    W2 = Tensor(rng.normal(0, 0.02, (8, 1)))
    b2 = Tensor(np.zeros(1))
    parameters = [W1, b1, W2, b2]
    history = {}

    for epoch in range(epochs + 1):
        hidden = (x @ W1 + b1).relu()
        predictions = hidden @ W2 + b2
        loss = ((predictions - targets) ** 2).mean()

        if epoch in (0, 100, 1000, 10000):
            history[epoch] = float(loss.data)

        if epoch == epochs:
            break

        for parameter in parameters:
            parameter.grad.fill(0)
        loss.backward()
        for parameter in parameters:
            parameter.data -= learning_rate * parameter.grad

    test_hidden = (Tensor(x_test_data) @ W1 + b1).relu()
    test_predictions = test_hidden @ W2 + b2
    return parameters, predictions.data.copy(), test_predictions.data.copy(), history


def train_manual(epochs=10000, learning_rate=0.01):
    model = TrainableMLP(1, 8, 1)
    history = {}
    for epoch in range(epochs + 1):
        predictions, cache = model.forward(x_data)
        loss = mse(predictions, y_data)
        if epoch in (0, 1000):
            history[epoch] = float(loss)
        if epoch == epochs:
            break
        grad_output = mse_backward(predictions, y_data)
        gradients = model.backward(cache, grad_output)
        sgd_step(model, gradients, learning_rate)
    test_predictions, _ = model.forward(x_test_data)
    return predictions.copy(), test_predictions.copy(), history


print("=== Expérience 1 — Entraînement y = 2x + 3 avec autograd ===")
params, auto_train_pred, auto_test_pred, history = train_autograd()
for epoch in (0, 100, 1000, 10000):
    if epoch in history:
        print(f"Epoch {epoch:5d} | Loss: {history[epoch]:.10f}")
print("Prédictions finales (entraînement) :")
print(auto_train_pred.ravel())
print("Généralisation (x = 6, 7, 8, 10) :")
print(auto_test_pred.ravel())

print()
print("=== Expérience 2 — Comparaison avec la backprop manuelle ===")
manual_train_pred, manual_test_pred, manual_history = train_manual()
diff_train = np.max(np.abs(auto_train_pred - manual_train_pred))
diff_test = np.max(np.abs(auto_test_pred - manual_test_pred))
print("Loss initiale autograd :", history[0], "| manuelle :", manual_history[0])
print("Prédictions autograd   :", auto_train_pred.ravel())
print("Prédictions manuelles  :", manual_train_pred.ravel())
print(f"Écart max entraînement : {diff_train:.3e}")
print(f"Écart max test         : {diff_test:.3e}")
np.testing.assert_allclose(auto_train_pred, manual_train_pred, atol=1e-5)
np.testing.assert_allclose(auto_test_pred, manual_test_pred, atol=1e-5)
print("Les deux implémentations concordent (≤ 1e-5).")

print()
print("=== Expérience 3 — Gradient checking du réseau autograd ===")
x = Tensor(x_data)
targets = Tensor(y_data)
rng = np.random.default_rng(42)
W1 = Tensor(rng.normal(0, 0.02, (1, 8)))
b1 = Tensor(np.zeros(8))
W2 = Tensor(rng.normal(0, 0.02, (8, 1)))
b2 = Tensor(np.zeros(1))
named = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}

hidden = (x @ W1 + b1).relu()
predictions = hidden @ W2 + b2
loss = ((predictions - targets) ** 2).mean()
loss.backward()
analytic = {name: param.grad.copy() for name, param in named.items()}


def forward_loss():
    hidden = (x @ W1 + b1).relu()
    predictions = hidden @ W2 + b2
    return float(((predictions - targets) ** 2).mean().data)


epsilon = 2e-3
max_abs = 0.0
max_rel = 0.0
count = 0
for name, param in named.items():
    for index in np.ndindex(param.data.shape):
        original = param.data[index].copy()
        param.data[index] = np.float32(original + epsilon)
        loss_plus = forward_loss()
        param.data[index] = np.float32(original - epsilon)
        loss_minus = forward_loss()
        param.data[index] = original
        numerical = (loss_plus - loss_minus) / (2 * epsilon)
        a = float(analytic[name][index])
        abs_diff = abs(a - numerical)
        rel_diff = abs_diff / max(abs(a), abs(numerical), 1e-12)
        max_abs = max(max_abs, abs_diff)
        max_rel = max(max_rel, rel_diff)
        np.testing.assert_allclose(a, numerical, atol=5e-3, rtol=1e-2)
        count += 1

print(f"{count} gradients vérifiés (epsilon={epsilon}, float32)")
print(f"Écart absolu max = {max_abs:.3e} | écart relatif max = {max_rel:.3e}")
print("Gradient checking autograd : OK")

print()
print("=== Expérience 4 — Deuxième couche cachée, sans nouveau backward ===")
rng = np.random.default_rng(42)
W1 = Tensor(rng.normal(0, 0.02, (1, 8)))
b1 = Tensor(np.zeros(8))
W2 = Tensor(rng.normal(0, 0.02, (8, 8)))
b2 = Tensor(np.zeros(8))
W3 = Tensor(rng.normal(0, 0.02, (8, 1)))
b3 = Tensor(np.zeros(1))
parameters = [W1, b1, W2, b2, W3, b3]

x = Tensor(x_data)
targets = Tensor(y_data)
for epoch in range(10001):
    h1 = (x @ W1 + b1).relu()
    h2 = (h1 @ W2 + b2).relu()
    predictions = h2 @ W3 + b3
    loss = ((predictions - targets) ** 2).mean()
    if epoch in (0, 100, 1000, 10000):
        print(f"Epoch {epoch:5d} | Loss: {float(loss.data):.10f}")
    if epoch == 10000:
        break
    for parameter in parameters:
        parameter.grad.fill(0)
    loss.backward()
    for parameter in parameters:
        parameter.data -= 0.01 * parameter.grad

total_params = sum(p.data.size for p in parameters)
print("Paramètres du réseau 1 -> 8 -> 8 -> 1 :", total_params)
print("Prédictions finales :", predictions.data.ravel())
h1 = (Tensor(x_test_data) @ W1 + b1).relu()
h2 = (h1 @ W2 + b2).relu()
test_predictions = h2 @ W3 + b3
print("Généralisation (6, 7, 8, 10) :", test_predictions.data.ravel())
np.testing.assert_allclose(predictions.data, y_data, atol=1e-3)
np.testing.assert_allclose(test_predictions.data, [[15], [17], [19], [23]], atol=1e-3)
print("Deuxième couche cachée apprise avec loss.backward() uniquement : OK")

print()
print("Les quatre expériences de la leçon 06 sont validées.")
