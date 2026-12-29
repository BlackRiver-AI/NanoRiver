"""Leçon 03 — les cinq exercices sur les multiplications matricielles."""

import numpy as np

from nanoriver.matrix import matmul_manual
from nanoriver.linear import Linear


print("=== Test 1 — Multiplication manuelle vs NumPy ===")
rng = np.random.default_rng(0)
for shape_a, shape_b in (
    ((1, 3), (3, 2)),
    ((4, 128), (128, 64)),
    ((16, 32), (32, 64)),
    ((2, 256), (256, 8)),
):
    a = rng.normal(size=shape_a).astype(np.float32)
    b = rng.normal(size=shape_b).astype(np.float32)
    ours = matmul_manual(a, b)
    ref = a @ b
    diff = float(np.max(np.abs(ours - ref)))
    print(f"{shape_a} x {shape_b} -> {ours.shape}, écart max = {diff:.2e}")
    np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-5)

x0 = np.array([[2, 3, 4]], dtype=np.float32)
w0 = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
assert matmul_manual(x0, w0).tolist() == [[31.0, 40.0]]
print("exemple [2,3,4] x W ->", matmul_manual(x0, w0).tolist())

print()
print("=== Test 2 — Matrices invalides ===")
a = np.zeros((4, 128), dtype=np.float32)
b = np.zeros((64, 128), dtype=np.float32)
try:
    matmul_manual(a, b)
    raise SystemExit("ERREUR : l'assertion n'a pas détecté les dimensions invalides")
except AssertionError as e:
    print("AssertionError attrapée :", e)

print()
print("=== Test 3 — Paramètres de Linear ===")
for out_dim in (64, 256, 512):
    layer = Linear(128, out_dim)
    w_params = 128 * out_dim
    b_params = out_dim
    print(
        f"Linear(128, {out_dim:3d}) : poids {w_params:6d} + biais {b_params:3d} "
        f"= {w_params + b_params:6d} paramètres "
        f"(vérif : {layer.weights.size + layer.bias.size})"
    )
    assert layer.weights.size == w_params
    assert layer.bias.size == b_params

print()
print("=== Test 4 — Biais ===")
layer = Linear(128, 64)
zeros = np.zeros((4, 128), dtype=np.float32)
out = layer.forward(zeros)
print("entrée nulle, biais nul -> sortie nulle :", bool(np.all(out == 0)))
assert np.all(out == 0)

layer.bias = np.arange(1, 65, dtype=np.float32)
out = layer.forward(zeros)
print("biais = 1..64 -> 1re ligne :", out[0, :8])
print("toutes les lignes égales au biais :", bool(np.all(out == layer.bias)))
assert np.all(out == layer.bias)

print()
print("=== Test 5 — Expansion et compression ===")
x = rng.normal(size=(4, 128)).astype(np.float32)
up = Linear(128, 512, seed=42)
down = Linear(512, 128, seed=43)
h = up.forward(x)
y = down.forward(h)
print("entrée :", x.shape, "-> expansion :", h.shape, "-> compression :", y.shape)
assert y.shape == x.shape
print("formes identiques :", y.shape == x.shape)

print()
print("Les 5 exercices sont validés.")
