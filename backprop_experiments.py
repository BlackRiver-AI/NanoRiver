"""Leçon 05 — expériences sur la backpropagation et la descente de gradient."""

import numpy as np

from nanoriver.trainable_mlp import TrainableMLP
from nanoriver.losses import mse, mse_backward
from nanoriver.optimizers import sgd_step


x = np.array([[1], [2], [3], [4], [5]], dtype=np.float32)
targets = np.array([[5], [7], [9], [11], [13]], dtype=np.float32)


def run_training(learning_rate, epochs, seed=42, checkpoints=()):
    model = TrainableMLP(1, 8, 1, seed=seed)
    checkpoints = set(checkpoints)
    recorded = {}
    initial_loss = float(mse(model.forward(x)[0], targets))
    diverged_at = None

    with np.errstate(over="ignore", invalid="ignore"):
        for epoch in range(epochs + 1):
            predictions, cache = model.forward(x)
            loss = float(mse(predictions, targets))

            if not np.isfinite(loss):
                diverged_at = epoch
                break

            if epoch in checkpoints:
                recorded[epoch] = loss

            if epoch == epochs:
                break

            grad_output = mse_backward(predictions, targets)
            gradients = model.backward(cache, grad_output)
            sgd_step(model, gradients, learning_rate)

    return model, initial_loss, recorded, diverged_at


print("=== Expérience 1 — La loss diminue (lr=0.01) ===")
model, initial_loss, recorded, _ = run_training(
    0.01, 10000, checkpoints=(0, 100, 1000, 10000)
)
print(f"Loss initiale : {initial_loss:.8f}")
for epoch in (0, 100, 1000, 10000):
    print(f"Epoch {epoch:5d} | Loss: {recorded[epoch]:.8f}")
assert recorded[10000] < initial_loss

print()
print("=== Expérience 2 — Balayage du learning rate (10 000 epochs) ===")
print(f"{'lr':>8} | {'loss@100':>12} | {'loss@1000':>12} | {'loss@10000':>12} | statut")
results = {}
for lr in (0.0001, 0.001, 0.01, 0.1, 1.0):
    _, _, rec, diverged = run_training(
        lr, 10000, checkpoints=(100, 1000, 10000)
    )
    results[lr] = (rec, diverged)
    if diverged is not None:
        print(
            f"{lr:8.4f} | {'—':>12} | {'—':>12} | {'—':>12} | "
            f"divergence (loss non finie à l'epoch {diverged})"
        )
    else:
        def fmt(epoch):
            return f"{rec[epoch]:12.6f}" if epoch in rec else f"{'—':>12}"
        print(
            f"{lr:8.4f} | {fmt(100)} | {fmt(1000)} | {fmt(10000)} | "
            f"finale = {rec[10000]:.6f}"
        )

print()
print("=== Expérience 3 — Prédire des valeurs jamais vues ===")
x_test = np.array([[6], [7], [8], [10]], dtype=np.float32)
expected = np.array([[15], [17], [19], [23]], dtype=np.float32)
test_predictions, _ = model.forward(x_test)
for xi, pred, exp in zip(x_test[:, 0], test_predictions[:, 0], expected[:, 0]):
    print(f"x={int(xi):2d} -> prédit {pred:8.4f} | attendu {int(exp):2d} | erreur {abs(pred - exp):.6f}")

print()
print("=== Expérience 4 — Gradient checking (25 paramètres) ===")
x64 = np.array([[1.0], [2.0]], dtype=np.float64)
y64 = np.array([[5.0], [7.0]], dtype=np.float64)
check_model = TrainableMLP(1, 8, 1)
predictions, cache = check_model.forward(x64)
gradients = check_model.backward(cache, mse_backward(predictions, y64))
epsilon = 1e-4
max_abs = 0.0
max_rel = 0.0
nb_params = 0

for name, analytic in gradients.items():
    parameter = getattr(check_model, name)
    for index in np.ndindex(parameter.shape):
        original = parameter[index].item()
        parameter[index] = original + epsilon
        loss_plus = mse(check_model.forward(x64)[0], y64)
        parameter[index] = original - epsilon
        loss_minus = mse(check_model.forward(x64)[0], y64)
        parameter[index] = original
        numerical = (loss_plus - loss_minus) / (2 * epsilon)
        a = float(analytic[index])
        n = float(numerical)
        abs_diff = abs(a - n)
        rel_diff = abs_diff / max(abs(a), abs(n), 1e-12)
        max_abs = max(max_abs, abs_diff)
        max_rel = max(max_rel, rel_diff)
        np.testing.assert_allclose(a, n, atol=1e-3, rtol=1e-2)
        nb_params += 1

print(f"{nb_params} paramètres vérifiés | écart absolu max = {max_abs:.3e} | écart relatif max = {max_rel:.3e}")
print("Gradient checking : OK")

print()
print("Les expériences de la leçon 05 sont validées.")
