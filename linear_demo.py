import io
from contextlib import redirect_stdout

from nanoriver.tokenizer import NanoTokenizer
from nanoriver.embedding import Embedding
from nanoriver.linear import Linear


corpus = """
BlackRiver builds artificial intelligence.
NanoRiver learns how language works.
BlackRiver builds intelligent systems.
NanoRiver learns from data.
Artificial intelligence learns from data.
""" * 100


tokenizer = NanoTokenizer()
with redirect_stdout(io.StringIO()):
    tokenizer.train(corpus, vocab_size=512)

embedding = Embedding(
    vocab_size=512,
    embedding_dim=128
)

linear = Linear(
    input_dim=128,
    output_dim=64
)

text = "BlackRiver learns from data."

token_ids = tokenizer.encode(text)

x = embedding.forward(token_ids)

y = linear.forward(x)

print("Tokens :", token_ids)
print("Entrée :", x.shape)
print("Poids :", linear.weights.shape)
print("Biais :", linear.bias.shape)
print("Sortie :", y.shape)

print("Paramètres Linear :",
      linear.weights.size + linear.bias.size)

print("Paramètres totaux :",
      embedding.weights.size
      + linear.weights.size
      + linear.bias.size)
