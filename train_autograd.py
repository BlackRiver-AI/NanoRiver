import numpy as np

from nanoriver.tensor import Tensor


x = Tensor([
    [1], [2], [3], [4], [5]
])

targets = Tensor([
    [5], [7], [9], [11], [13]
])


rng = np.random.default_rng(42)


W1 = Tensor(
    rng.normal(0, 0.02, (1, 8))
)

b1 = Tensor(
    np.zeros(8)
)

W2 = Tensor(
    rng.normal(0, 0.02, (8, 1))
)

b2 = Tensor(
    np.zeros(1)
)


parameters = [W1, b1, W2, b2]

learning_rate = 0.01
epochs = 10000


for epoch in range(epochs + 1):

    # Forward

    hidden = (x @ W1 + b1).relu()

    predictions = hidden @ W2 + b2

    loss = (
        (predictions - targets) ** 2
    ).mean()


    if epoch % 1000 == 0:

        print(
            f"Epoch {epoch:5d} | "
            f"Loss: {loss.data:.10f}"
        )


    if epoch == epochs:

        break


    # Remise à zéro des gradients

    for parameter in parameters:

        parameter.grad.fill(0)


    # Backpropagation automatique

    loss.backward()


    # Optimisation

    for parameter in parameters:

        parameter.data -= (
            learning_rate * parameter.grad
        )


print("\nPrédictions finales :")

print(predictions.data)
