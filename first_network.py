import numpy as np

from nanoriver.mlp import MLP
from nanoriver.losses import mse


x = np.array([
    [1],
    [2],
    [3],
    [4],
    [5]
], dtype=np.float32)


targets = np.array([
    [5],
    [7],
    [9],
    [11],
    [13]
], dtype=np.float32)


model = MLP(
    input_dim=1,
    hidden_dim=8,
    output_dim=1
)


predictions = model.forward(x)

loss = mse(
    predictions,
    targets
)

print("Prédictions :")
print(predictions)

print("Loss initiale :", loss)
