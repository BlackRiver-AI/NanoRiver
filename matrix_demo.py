import numpy as np

from nanoriver.matrix import matmul_manual


x = np.array([
    [2, 3, 4]
], dtype=np.float32)


w = np.array([
    [1, 2],
    [3, 4],
    [5, 6]
], dtype=np.float32)


y = matmul_manual(x, w)

print("X :", x.shape)
print("W :", w.shape)
print("Y :", y.shape)
print("Résultat :", y)

np.testing.assert_allclose(
    y,
    x @ w
)

print("Test réussi !")
