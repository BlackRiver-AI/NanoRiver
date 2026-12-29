import numpy as np

from nanoriver.tokenizer import NanoTokenizer
from nanoriver.embedding import Embedding


corpus = """
BlackRiver builds artificial intelligence.
NanoRiver learns how language works.
BlackRiver builds intelligent systems.
NanoRiver learns from data.
Artificial intelligence learns from data.
""" * 100


tokenizer = NanoTokenizer()

tokenizer.train(
    corpus,
    vocab_size=512
)

embedding = Embedding(
    vocab_size=512,
    embedding_dim=128
)

text = "BlackRiver learns from data."

token_ids = tokenizer.encode(text)

vectors = embedding.forward(token_ids)

print("Tokens :", token_ids)
print("Poids :", embedding.weights.shape)
print("Embeddings :", vectors.shape)
print("Dimensions :", vectors.ndim)
print("Mémoire :", embedding.weights.nbytes, "octets")

for token_id, vector in zip(token_ids, vectors):
    print()
    print("Token :", token_id)
    print("Texte :", tokenizer.decode([token_id]))
    print("Vecteur :", vector[:8])
