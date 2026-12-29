"""Leçon 08 — expériences A à D sur NanoRiverLM."""

import numpy as np

from nanoriver.functional import cross_entropy
from nanoriver.language_model import NanoRiverLM


vocab_size = 4
tokens = np.array([0, 1, 2, 3] * 100, dtype=np.int64)
inputs = tokens[:-1]
targets = tokens[1:]

experiments = [
    ("A", 2, 8),
    ("B", 8, 32),
    ("C", 16, 64),
    ("D", 32, 128),
]

results = []
learned_models = {}
np.set_printoptions(precision=4, suppress=True, linewidth=120)

print("=== Expériences A à D — NanoRiverLM sur le cycle 0→1→2→3→0 ===")
print(
    f"{'Exp':>3} | {'D':>3} | {'H':>4} | {'Params':>7} | "
    f"{'Loss init':>10} | {'Loss finale':>11} | "
    f"{'Prédictions':>14} | {'Δ embeddings':>12}"
)
print("-" * 86)

for label, embed_dim, hidden_dim in experiments:
    model = NanoRiverLM(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        seed=42,
    )

    n_params = sum(p.data.size for p in model.parameters())
    expected_params = (
        vocab_size * embed_dim
        + embed_dim * hidden_dim
        + hidden_dim
        + hidden_dim * vocab_size
        + vocab_size
    )
    assert n_params == expected_params

    initial_embeddings = model.embedding.weight.data.copy()
    initial_loss = None
    final_loss = None

    for epoch in range(2001):
        model.zero_grad()
        logits = model(inputs)
        loss = cross_entropy(logits, targets)
        loss.backward()

        if epoch == 0:
            initial_loss = float(loss.data)

        if epoch == 2000:
            final_loss = float(loss.data)

        for p in model.parameters():
            p.data -= 0.5 * p.grad

    predictions = np.argmax(model(np.arange(vocab_size)).data, axis=-1)
    embedding_change = float(
        np.linalg.norm(model.embedding.weight.data - initial_embeddings)
    )

    assert final_loss < initial_loss
    np.testing.assert_array_equal(predictions, [1, 2, 3, 0])
    assert embedding_change > 0

    results.append(
        (
            label,
            embed_dim,
            hidden_dim,
            n_params,
            initial_loss,
            final_loss,
            predictions,
            embedding_change,
        )
    )
    learned_models[label] = model

    print(
        f"{label:>3} | {embed_dim:>3} | {hidden_dim:>4} | {n_params:>7d} | "
        f"{initial_loss:>10.6f} | {final_loss:>11.6f} | "
        f"{str(predictions.tolist()):>14} | {embedding_change:>12.6f}"
    )

print()
print("=== Visualisation des embeddings — configuration B (D=8, H=32) ===")
model_b = learned_models["B"]
E = model_b.embedding.weight.data
print("Matrice d'embeddings (4 x 8) :")
print(E)

print("\nDistances euclidiennes entre embeddings :")
distances = np.linalg.norm(E[:, None, :] - E[None, :, :], axis=-1)
print(distances)

# Les tokens utilisés ont tous des vecteurs distincts après apprentissage.
assert np.all(np.diag(distances) == 0)
assert np.all(distances[~np.eye(vocab_size, dtype=bool)] > 0)

print()
print("Les expériences A à D de la leçon 08 sont validées.")
