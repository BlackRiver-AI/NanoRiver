import numpy as np


def matmul_manual(a, b):

    assert a.ndim == 2
    assert b.ndim == 2

    m, k = a.shape
    k2, n = b.shape

    assert k == k2, (
        f"Dimensions incompatibles : "
        f"{a.shape} et {b.shape}"
    )

    result = np.zeros(
        (m, n),
        dtype=np.result_type(a, b)
    )

    for i in range(m):
        for j in range(n):
            for p in range(k):
                result[i, j] += (
                    a[i, p] * b[p, j]
                )

    return result
