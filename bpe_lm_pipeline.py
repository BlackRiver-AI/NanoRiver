"""Leçon 08 — raccordement du tokenizer BPE au NanoRiverLM."""

import io
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from nanoriver.functional import cross_entropy
from nanoriver.language_model import NanoRiverLM
from nanoriver.tokenizer import NanoTokenizer


corpus_lecon_01 = """
BlackRiver builds artificial intelligence.
NanoRiver learns how language works.
BlackRiver builds intelligent systems.
NanoRiver learns from data.
Artificial intelligence learns from data.
""" * 100

corpus_riche = Path("data/corpus_fr.txt").read_text(encoding="utf-8")

texte = "le chat mange du poisson"


def run_pipeline(nom, corpus, vocab_size_demande=512):
    tokenizer = NanoTokenizer()
    with redirect_stdout(io.StringIO()):
        tokenizer.train(corpus, vocab_size=vocab_size_demande)

    vocab_size = len(tokenizer.vocab)

    token_ids = np.array(
        tokenizer.encode(texte),
        dtype=np.int64
    )

    inputs = token_ids[:-1]
    targets = token_ids[1:]

    model = NanoRiverLM(
        vocab_size=vocab_size,
        embed_dim=32,
        hidden_dim=128
    )

    logits = model(inputs)

    loss = cross_entropy(
        logits,
        targets
    )

    print(f"=== {nom} ===")
    print(f"Vocabulaire demandé : {vocab_size_demande} | effectif : {vocab_size}")
    print("Tokens :", token_ids)
    print("Inputs :", inputs.shape)
    print("Targets:", targets.shape)
    print("Logits :", logits.data.shape)
    print("Loss   :", loss.data)
    print("Texte décodé :", tokenizer.decode(token_ids.tolist()))
    print("Paramètres :", sum(p.data.size for p in model.parameters()))

    assert tokenizer.decode(token_ids.tolist()) == texte
    assert inputs.shape == targets.shape == (len(token_ids) - 1,)
    assert logits.data.shape == (len(token_ids) - 1, vocab_size)
    assert np.isfinite(loss.data)
    print()

    return vocab_size, loss.data


vocab_01, loss_01 = run_pipeline(
    "Corpus existant (leçon 01, très répétitif)",
    corpus_lecon_01,
)
assert vocab_01 < 512, "Le corpus répétitif sature avant 512 tokens"

vocab_fr, loss_fr = run_pipeline(
    "Corpus varié (data/corpus_fr.txt)",
    corpus_riche,
)
assert vocab_fr == 512
np.testing.assert_allclose(loss_fr, np.log(512), atol=0.01)

print("Pipeline tokenizer BPE -> NanoRiverLM -> cross-entropy : OK")
