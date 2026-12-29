"""Leçon 01 — les trois expériences du tokenizer NanoRiver."""

import io
from contextlib import redirect_stdout

from nanoriver.tokenizer import NanoTokenizer


corpus = """
BlackRiver builds artificial intelligence.
NanoRiver learns how language works.
BlackRiver builds intelligent systems.
NanoRiver learns from data.
Artificial intelligence learns from data.
""" * 100

text = "BlackRiver learns from data."
unseen = "NanoRiver construit des systemes intelligents pour BlackRiver AI."


def train_silently(vocab_size):
    tokenizer = NanoTokenizer()
    with redirect_stdout(io.StringIO()):
        tokenizer.train(corpus, vocab_size=vocab_size)
    return tokenizer


print("=== Expérience 1 — Vocabulaire ===")
for vocab_size in (256, 280, 320):
    tok = train_silently(vocab_size)
    tokens = tok.encode(text)
    print(
        f"vocab_size={vocab_size}: "
        f"{len(tok.merges)} fusions, "
        f"{len(tokens)} tokens pour la phrase test -> {tokens}"
    )

print()
print("=== Expérience 2 — Compression ===")
for vocab_size in (256, 280, 320):
    tok = train_silently(vocab_size)
    tokens = tok.encode(text)
    raw = len(text.encode("utf-8"))
    print(
        f"vocab_size={vocab_size}: "
        f"brut={raw} octets, tokens={len(tokens)}, "
        f"ratio={raw / len(tokens):.2f} octet(s)/token, "
        f"economie={(1 - len(tokens) / raw) * 100:.1f}%"
    )

print()
print("=== Expérience 3 — Généralisation ===")
tok = train_silently(320)
tokens = tok.encode(unseen)
decoded = tok.decode(tokens)
print("Texte inédit :", unseen)
print("Tokens :", tokens)
print("Décodage :", decoded)
print("Décodage exact :", decoded == unseen)
assert decoded == unseen

print()
print("=== Bonus — phrase avec accents et emoji ===")
bonus = "NanoRiver apprend l'été — café ☕"
bonus_tokens = tok.encode(bonus)
print("Texte :", bonus)
print("Tokens :", bonus_tokens)
print("Décodage exact :", tok.decode(bonus_tokens) == bonus)
assert tok.decode(bonus_tokens) == bonus
