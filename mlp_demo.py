import io
from contextlib import redirect_stdout

from nanoriver.tokenizer import NanoTokenizer
from nanoriver.embedding import Embedding
from nanoriver.mlp import MLP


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

mlp = MLP(
    input_dim=128,
    hidden_dim=512,
    output_dim=128
)

text = "BlackRiver learns from data."

token_ids = tokenizer.encode(text)

x = embedding.forward(token_ids)

y = mlp.forward(x)

print("Entrée :", x.shape)
print("Sortie :", y.shape)
print("Sortie token 0 :", y[0, :8])

assert x.shape == y.shape

print("Test réussi !")
