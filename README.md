# NanoRiver

Construire un LLM depuis zéro, pas à pas — projet pédagogique BlackRiver AI.
Python pur + NumPy, sans PyTorch, pour comprendre chaque brique avant de l'automatiser.

## Progression

1. Tokenizer BPE — ✅
2. Tenseurs et embeddings — ✅
3. Opérations matricielles — à venir
4. Neurone et fonction de perte — à venir
5. Backpropagation — à venir
6. Self-attention — à venir
7. Transformer block — à venir
8. Premier entraînement GPU — à venir

## Structure

```plaintext
NanoRiver/
├── nanoriver/
│   ├── __init__.py
│   ├── tokenizer.py       # BPE byte-level (leçon 01)
│   └── embedding.py       # table d'embeddings entraînable (leçon 02)
├── tests/
│   ├── test_tokenizer.py
│   └── test_embedding.py
├── train.py               # entraînement du tokenizer
├── experiments.py         # les trois expériences de la leçon 01
├── embedding_demo.py      # démo tokenizer -> embeddings (leçon 02)
├── embedding_exercises.py # les cinq exercices de la leçon 02
├── requirements.txt
├── data/
├── checkpoints/
└── LICENSE
```

## Utilisation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python train.py                   # tokenizer, vocab_size=320
python experiments.py             # leçon 01 : vocabulaire, compression, généralisation
python embedding_demo.py          # leçon 02 : (4,) -> (4, 128), 512 x 128 poids
python embedding_exercises.py     # leçon 02 : les cinq exercices
python -m unittest discover -s tests -v
```

## Résultats — leçon 01

- **Vocabulaire** : 256 tokens de base (tous les octets), 24 fusions pour
  `vocab_size=280`, 64 fusions pour `vocab_size=320`.
- **Compression** sur `BlackRiver learns from data.` (28 octets) :
  28 tokens → 13 tokens → 4 tokens (85,7 % d'économie à 320).
- **Généralisation** : n'importe quelle phrase UTF-8 inédite est encodée puis
  décodée à l'identique, car les 256 tokens de base couvrent tous les octets.

## Résultats — leçon 02

- `vocab_size=512`, `embedding_dim=128` → matrice `(512, 128)`, 65 536 paramètres
  FP32 = 262 144 octets (256 KiB).
- Phrase `BlackRiver learns from data.` → tokens `[280, 276, 312, 46]` →
  embeddings `(4, 128)`, 2 dimensions. Un batch de 2 séquences donnerait `(2, 4, 128)`.
- Initialisation `N(0, 0.02)` avec `seed=42` : moyenne −0,000030, écart-type 0,020057.
- Même token ⇒ même vecteur ; même seed ⇒ mêmes poids ; seed différent ⇒ poids différents.
- `embedding_dim` 64 / 128 / 256 → 128 / 256 / 512 KiB.

## Licence

[MIT](LICENSE) — BlackRiver AI
