import numpy as np

from nanoriver.trainable_mlp import TrainableMLP
from nanoriver.losses import mse, mse_backward
from nanoriver.optimizers import sgd_step


x = np.array(
    [[1], [2], [3], [4], [5]],
    dtype=np.float32
)

targets = np.array(
    [[5], [7], [9], [11], [13]],
    dtype=np.float32
)


model = TrainableMLP(
    input_dim=1,
    hidden_dim=8,
    output_dim=1
)


learning_rate = 0.01
epochs = 10000


for epoch in range(epochs + 1):

    predictions, cache = model.forward(x)

    loss = mse(predictions, targets)

    if epoch % 1000 == 0:

        print(
            f"Epoch {epoch:5d} | "
            f"Loss: {loss:.8f}"
        )

    if epoch == epochs:
        break

    grad_output = mse_backward(
        predictions,
        targets
    )

    gradients = model.backward(
        cache,
        grad_output
    )

    sgd_step(
        model,
        gradients,
        learning_rate
    )


print("\nPrédictions finales :")

predictions, _ = model.forward(x)

print(predictions)


print("\nGénéralisation :")

x_test = np.array(
    [[6], [7], [8], [10]],
    dtype=np.float32
)

test_predictions, _ = model.forward(x_test)

print(test_predictions)
