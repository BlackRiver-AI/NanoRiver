from nanoriver.tokenizer import NanoTokenizer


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
    vocab_size=320
)

text = "BlackRiver learns from data."

tokens = tokenizer.encode(text)

print("Texte :", text)
print("Tokens :", tokens)
print("Décodage :", tokenizer.decode(tokens))

assert tokenizer.decode(tokens) == text

print("Test réussi !")
