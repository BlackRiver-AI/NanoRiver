"""Leçon 02 — les cinq exercices sur les tenseurs et embeddings."""

import numpy as np

from nanoriver.embedding import Embedding


print("=== Test 1 — Tokens identiques ===")
embedding = Embedding(vocab_size=512, embedding_dim=128, seed=42)
token_ids = [280, 276, 280, 46]
vectors = embedding.forward(token_ids)
same = np.array_equal(vectors[0], vectors[2])
print("vecteurs[0] == vecteurs[2] :", same)
print("identique à weights[280]   :", np.array_equal(vectors[0], embedding.weights[280]))
assert same

print()
print("=== Test 2 — Initialisation ===")
a = Embedding(vocab_size=512, embedding_dim=128, seed=42)
b = Embedding(vocab_size=512, embedding_dim=128, seed=42)
c = Embedding(vocab_size=512, embedding_dim=128, seed=43)
print("même seed, poids égaux      :", np.array_equal(a.weights, b.weights))
print("seed différent, poids égaux :", np.array_equal(a.weights, c.weights))
print("écart max entre seeds 42/43 :", float(np.max(np.abs(a.weights - c.weights))))
assert np.array_equal(a.weights, b.weights)
assert not np.array_equal(a.weights, c.weights)

print()
print("=== Test 3 — Dimensions ===")
for embedding_dim in (64, 128, 256):
    emb = Embedding(vocab_size=512, embedding_dim=embedding_dim, seed=42)
    print(
        f"embedding_dim={embedding_dim:3d} -> "
        f"shape={emb.weights.shape}, "
        f"nbytes={emb.weights.nbytes} "
        f"({emb.weights.nbytes / 1024:.0f} KiB)"
    )

print()
print("=== Test 4 — Statistiques ===")
mean = float(np.mean(embedding.weights))
std = float(np.std(embedding.weights))
print(f"moyenne = {mean:+.6f} (attendu ~0)")
print(f"écart-type = {std:.6f} (attendu ~0.02)")
print("min =", float(np.min(embedding.weights)), "max =", float(np.max(embedding.weights)))

print()
print("=== Test 5 — Paramètres ===")
manual = 512 * 128
print("calcul manuel  :", manual)
print("weights.size   :", embedding.weights.size)
print("weights.nbytes :", embedding.weights.nbytes, "=", manual * 4, "octets (FP32)")
assert manual == embedding.weights.size
assert embedding.weights.nbytes == manual * 4

print()
print("=== Bonus — Batch de 2 séquences de 4 tokens ===")
batch = np.array([[280, 276, 312, 46], [280, 276, 312, 46]])
batch_vectors = embedding.forward(batch)
print("Forme du batch :", batch_vectors.shape)
print("Dimensions     :", batch_vectors.ndim)
assert batch_vectors.shape == (2, 4, 128)

print()
print("Les 5 exercices sont validés.")
