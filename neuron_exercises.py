"""Leçon 04 — les cinq exercices sur le neurone, ReLU, le MLP et MSE."""

import numpy as np

from nanoriver.activations import relu
from nanoriver.embedding import Embedding
from nanoriver.linear import Linear
from nanoriver.losses import mse
from nanoriver.mlp import MLP


print("=== Test 1 — ReLU ===")
values = np.array([-10, -1, 0, 1, 10], dtype=np.float32)
print("entrée :", values)
print("sortie :", relu(values))
assert relu(values).tolist() == [0, 0, 0, 1, 10]

print()
print("=== Test 2 — Non-linéarité ===")
left = float(relu(np.float32(2 + 3)))
right = float(relu(np.float32(2)) + relu(np.float32(3)))
print(f"ReLU(2 + 3) = {left}  |  ReLU(2) + ReLU(3) = {right}  -> égaux : {left == right}")
left2 = float(relu(np.float32(-2 + 3)))
right2 = float(relu(np.float32(-2)) + relu(np.float32(3)))
print(f"ReLU(-2 + 3) = {left2}  |  ReLU(-2) + ReLU(3) = {right2}  -> égaux : {left2 == right2}")
assert left == right
assert left2 != right2

print()
print("=== Test 3 — Paramètres du MLP ===")
embedding_params = Embedding(512, 128).weights.size
for hidden_dim in (512, 1024):
    mlp = MLP(128, hidden_dim, 128)
    l1 = mlp.linear1.weights.size + mlp.linear1.bias.size
    l2 = mlp.linear2.weights.size + mlp.linear2.bias.size
    total = l1 + l2
    print(
        f"MLP(128, {hidden_dim:4d}, 128) : "
        f"Linear1 {l1:6d} + Linear2 {l2:6d} = {total:6d} "
        f"(+ Embedding {embedding_params} = {total + embedding_params:6d})"
    )
    assert l1 == 128 * hidden_dim + hidden_dim
    assert l2 == hidden_dim * 128 + 128
    assert total == l1 + l2

print()
print("=== Test 4 — MSE ===")
targets = np.array([10, 5, 8], dtype=np.float32)
perfect = mse(targets, targets)
print("prédiction parfaite -> loss :", perfect)
assert perfect == 0

errors = np.array([3, -1, 1], dtype=np.float32)
loss_1x = mse(targets + errors, targets)
loss_2x = mse(targets + 2 * errors, targets)
print("erreur e   -> loss :", float(loss_1x))
print("erreur 2*e -> loss :", float(loss_2x))
print("rapport 2x :", float(loss_2x / loss_1x))
np.testing.assert_allclose(loss_2x, 4 * loss_1x)
np.testing.assert_allclose(loss_1x, 11 / 3)

try:
    mse(np.zeros((3,)), np.zeros((2,)))
    raise SystemExit("ERREUR : l'assertion n'a pas détecté les formes incompatibles")
except AssertionError as e:
    print("formes incompatibles -> AssertionError :", e)

print()
print("=== Test 5 — Premier réseau ===")
x = np.array([[1], [2], [3], [4], [5]], dtype=np.float32)
y_true = np.array([[5], [7], [9], [11], [13]], dtype=np.float32)
model = MLP(1, 8, 1)
predictions = model.forward(x)
initial_loss = mse(predictions, y_true)
params = sum(
    layer.weights.size + layer.bias.size
    for layer in (model.linear1, model.linear2)
)
print("Prédictions :")
print(predictions)
print("Loss initiale :", initial_loss)
print("Paramètres :", params, "=", 1 * 8 + 8 + 8 * 1 + 1)
assert params == 25

print()
print("Les 5 exercices sont validés.")
