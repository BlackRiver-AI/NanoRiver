import numpy as np

from nanoriver.losses import mse


predictions = np.array(
    [7, 4, 9],
    dtype=np.float32
)

targets = np.array(
    [10, 5, 8],
    dtype=np.float32
)

loss = mse(predictions, targets)

print("Prédictions :", predictions)
print("Cibles :", targets)
print("Loss :", loss)

assert np.isclose(loss, 11 / 3)

print("Test réussi !")
