import numpy as np

from nanoriver.tensor import Tensor

from nanoriver.functional import (
    softmax,
    cross_entropy
)


vocab_size = 4


# Séquence jouet répétitive :
# 0 → 1 → 2 → 3 → 0

tokens = np.array([
    0, 1, 2, 3,
    0, 1, 2, 3,
    0, 1, 2, 3,
    0, 1, 2, 3,
    0
])


inputs = tokens[:-1]

targets = tokens[1:]


# One-hot encoding

x = np.eye(
    vocab_size,
    dtype=np.float32
)[inputs]

x = Tensor(x)


# Matrice de transition

W = Tensor(
    np.zeros(
        (vocab_size, vocab_size),
        dtype=np.float32
    )
)


learning_rate = 0.5

epochs = 2000


for epoch in range(epochs + 1):

    # Forward

    logits = x @ W

    loss = cross_entropy(
        logits,
        targets
    )


    if epoch % 200 == 0:

        print(
            f"Epoch {epoch:4d} | "
            f"Loss: {loss.data:.6f}"
        )


    if epoch == epochs:

        break


    # Reset gradients

    W.grad.fill(0)


    # Backward automatique

    loss.backward()


    # Update

    W.data -= (
        learning_rate * W.grad
    )


print("\nMatrice de transition :")

print(W.data)


print("\nProbabilités apprises :")

print(softmax(W.data))


print("\nPrédictions :")

print(np.argmax(W.data, axis=-1))


current_token = 0

generated = [current_token]


for _ in range(20):

    logits = W.data[current_token]

    next_token = np.argmax(logits)

    generated.append(
        int(next_token)
    )

    current_token = int(next_token)


print("\nSéquence générée :")

print(generated)
