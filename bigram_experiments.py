"""Leçon 07 — les cinq expériences : Softmax, cross-entropy et bigramme."""

import numpy as np

from nanoriver.functional import cross_entropy, log_softmax, softmax
from nanoriver.tensor import Tensor


def train_bigram(tokens, vocab_size, learning_rate=0.5, epochs=2000):
    x = Tensor(np.eye(vocab_size, dtype=np.float32)[tokens[:-1]])
    targets = tokens[1:]
    W = Tensor(np.zeros((vocab_size, vocab_size), dtype=np.float32))
    history = {}

    for epoch in range(epochs + 1):
        logits = x @ W
        loss = cross_entropy(logits, targets)
        if epoch in (0, 200, 1000, 2000, 5000, 10000):
            history[epoch] = float(loss.data)
        if epoch == epochs:
            break
        W.grad.fill(0)
        loss.backward()
        W.data -= learning_rate * W.grad

    return W, float(loss.data), history


print("=== Expérience 1 — Loss initiale d'une distribution uniforme ===")
vocab_size = 4
uniform_logits = np.zeros((1, vocab_size), dtype=np.float32)
probs = softmax(uniform_logits)
uniform_loss = cross_entropy(
    Tensor(uniform_logits), np.array([0])
)
print("Probabilités initiales :", probs[0])
print(f"Loss initiale : {float(uniform_loss.data):.6f} | log(4) = {np.log(vocab_size):.6f}")
np.testing.assert_allclose(probs, [[0.25, 0.25, 0.25, 0.25]], atol=1e-6)
np.testing.assert_allclose(uniform_loss.data, np.log(vocab_size), atol=1e-6)
print("Distribution uniforme et loss = log(vocab_size) : OK")

print()
print("=== Expérience 2 — Entraîner la matrice de transition ===")
tokens = np.array([
    0, 1, 2, 3,
    0, 1, 2, 3,
    0, 1, 2, 3,
    0, 1, 2, 3,
    0,
])
W, final_loss, history = train_bigram(tokens, vocab_size)
print(f"Epoch    0 | Loss: {history[0]:.6f}")
print(f"Epoch  200 | Loss: {history[200]:.6f}")
print(f"Epoch 2000 | Loss: {final_loss:.6f}")
learned_probs = softmax(W.data)
print("Matrice de transition :")
print(W.data)
print("Probabilités apprises (lignes = token d'entrée) :")
print(learned_probs)
predictions = np.argmax(W.data, axis=-1)
print("Prédictions :", predictions)
assert final_loss < history[0]
assert final_loss < 0.01
np.testing.assert_array_equal(predictions, [1, 2, 3, 0])
for row, expected_next in enumerate([1, 2, 3, 0]):
    assert learned_probs[row, expected_next] > 0.99
print("Transitions 0→1, 1→2, 2→3, 3→0 apprises : OK")

print()
print("=== Expérience 3 — Générer 20 tokens ===")
current_token = 0
generated = [current_token]
for _ in range(20):
    logits = W.data[current_token]
    next_token = int(np.argmax(logits))
    generated.append(next_token)
    current_token = next_token
print("Séquence générée :", generated)
expected_sequence = [0, 1, 2, 3] * 5 + [0]
assert generated == expected_sequence
print("Génération autorégressive (20 tokens) : OK")

print()
print("=== Expérience 4 — Gradient checking de la cross-entropy ===")
epsilon = 2e-3

logits = Tensor(np.array([[0.2, 0.4, -0.1]], dtype=np.float32))
targets = np.array([1])
loss = cross_entropy(logits, targets)
loss.backward()
analytic = logits.grad.copy()
max_abs = 0.0
max_rel = 0.0
for index in np.ndindex(logits.data.shape):
    original = logits.data[index]
    logits.data[index] = np.float32(original + epsilon)
    loss_plus = float(cross_entropy(logits, targets).data)
    logits.data[index] = np.float32(original - epsilon)
    loss_minus = float(cross_entropy(logits, targets).data)
    logits.data[index] = original
    numerical = (loss_plus - loss_minus) / (2 * epsilon)
    a = float(analytic[index])
    diff = abs(a - numerical)
    max_abs = max(max_abs, diff)
    max_rel = max(max_rel, diff / max(abs(a), abs(numerical), 1e-12))
    np.testing.assert_allclose(a, numerical, atol=1e-3, rtol=1e-2)
print(
    f"1 exemple, 3 logits : 3/3 gradients vérifiés | "
    f"écart absolu max = {max_abs:.3e} | écart relatif max = {max_rel:.3e}"
)

batch_data = np.array([
    [0.2, 0.4, -0.1, 0.3],
    [-0.5, 0.1, 0.8, 0.0],
], dtype=np.float32)
batch_targets = np.array([1, 2])
batch_logits = Tensor(batch_data.copy())
batch_loss = cross_entropy(batch_logits, batch_targets)
batch_loss.backward()
batch_analytic = batch_logits.grad.copy()
batch_max_abs = 0.0
batch_max_rel = 0.0
for index in np.ndindex(batch_logits.data.shape):
    original = batch_logits.data[index]
    batch_logits.data[index] = np.float32(original + epsilon)
    loss_plus = float(cross_entropy(batch_logits, batch_targets).data)
    batch_logits.data[index] = np.float32(original - epsilon)
    loss_minus = float(cross_entropy(batch_logits, batch_targets).data)
    batch_logits.data[index] = original
    numerical = (loss_plus - loss_minus) / (2 * epsilon)
    a = float(batch_analytic[index])
    diff = abs(a - numerical)
    batch_max_abs = max(batch_max_abs, diff)
    batch_max_rel = max(
        batch_max_rel,
        diff / max(abs(a), abs(numerical), 1e-12),
    )
    np.testing.assert_allclose(a, numerical, atol=1e-3, rtol=1e-2)
print(
    f"Batch 2x4 : 8/8 gradients vérifiés | "
    f"écart absolu max = {batch_max_abs:.3e} | "
    f"écart relatif max = {batch_max_rel:.3e}"
)
print("Gradient checking cross-entropy : OK")

print()
print("=== Expérience 5 — Transitions ambiguës ===")
ambiguous_tokens = np.array([
    0, 1, 2,
    0, 1, 3,
    0, 1, 2,
    0, 1, 3,
])
W_ambiguous, ambiguous_loss, ambiguous_history = train_bigram(
    ambiguous_tokens, vocab_size, learning_rate=0.5, epochs=10000
)
probabilities = softmax(W_ambiguous.data)
optimum = (4 / 11) * np.log(2)
print(
    f"Loss epoch 0     : {ambiguous_history[0]:.6f} (log 4 = {np.log(4):.6f})"
)
print(f"Loss epoch 1000  : {ambiguous_history[1000]:.6f}")
print(f"Loss epoch 5000  : {ambiguous_history[5000]:.6f}")
print(f"Loss epoch 10000 : {ambiguous_loss:.6f}")
print(f"Optimum théorique (4/11)·log(2) = {optimum:.6f}")
print("Distribution apprise après le token 1 :")
print(
    "  P(0) = %.5f | P(1) = %.5f | P(2) = %.5f | P(3) = %.5f"
    % tuple(probabilities[1])
)
print("Distribution apprise complète :")
print(probabilities)
assert abs(probabilities[1, 2] - probabilities[1, 3]) < 1e-4
assert probabilities[1, 2] > 0.49
assert probabilities[1, 3] > 0.49
assert probabilities[1, 0] < 0.01
assert probabilities[1, 1] < 0.01
assert abs(ambiguous_loss - optimum) < 0.01
print("Token 1 -> 2 ou 3 avec probabilité ≈ 0.5 chacun : OK")

print()
print("Les cinq expériences de la leçon 07 sont validées.")
