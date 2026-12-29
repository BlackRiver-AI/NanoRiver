import numpy as np

from nanoriver.language_model import NanoRiverLM
from nanoriver.functional import cross_entropy


tokens = np.array(
    [0, 1, 2, 3] * 100,
    dtype=np.int64
)

inputs = tokens[:-1]
targets = tokens[1:]

model = NanoRiverLM(
    vocab_size=4,
    embed_dim=8,
    hidden_dim=32
)

initial_embeddings = model.embedding.weight.data.copy()

lr = 0.5

for epoch in range(2001):

    model.zero_grad()

    logits = model(inputs)

    loss = cross_entropy(
        logits,
        targets
    )

    loss.backward()

    for p in model.parameters():
        p.data -= lr * p.grad

    if epoch % 200 == 0:
        print(
            f"Epoch {epoch:4d} | "
            f"Loss: {loss.data:.6f}"
        )


logits = model(np.arange(4))

print("Predictions:")
print(np.argmax(logits.data, axis=-1))


def generate(start, n_tokens):

    current = start
    result = [current]

    for _ in range(n_tokens - 1):

        logits = model(
            np.array([current])
        )

        current = int(
            np.argmax(logits.data[0])
        )

        result.append(current)

    return result


print(generate(0, 20))


print("\nMatrice d'embeddings :")
print(model.embedding.weight.data)


print("\nDistances entre embeddings :")
E = model.embedding.weight.data
distances = np.linalg.norm(
    E[:, None, :] - E[None, :, :],
    axis=-1
)
print(distances)


change = np.linalg.norm(
    model.embedding.weight.data
    - initial_embeddings
)
print("\nEmbedding change:", change)
