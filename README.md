# NanoRiver

Leçon 01 — construire notre tokenizer BPE depuis zéro.

Projet pédagogique BlackRiver AI : un tokenizer Byte Pair Encoding en Python pur,
sans dépendance externe.

## Structure

```plaintext
NanoRiver/
├── data/
├── nanoriver/
│   ├── __init__.py
│   └── tokenizer.py
├── tests/
├── checkpoints/
├── experiments.py
└── train.py
```

## Utilisation

```bash
python3 -m venv .venv
source .venv/bin/activate

python train.py          # entraînement du tokenizer (vocab_size=320)
python experiments.py    # les trois expériences de la leçon 01
python -m unittest discover -s tests -v
```

## Résultats de la leçon 01

- **Vocabulaire** : 256 tokens de base (tous les octets), 24 fusions pour
  `vocab_size=280`, 64 fusions pour `vocab_size=320`.
- **Compression** sur `BlackRiver learns from data.` (28 octets) :
  28 tokens → 13 tokens → 4 tokens (85,7 % d'économie à 320).
- **Généralisation** : n'importe quelle phrase UTF-8 inédite est encodée puis
  décodée à l'identique, car les 256 tokens de base couvrent tous les octets.

## Suite

1. Tokenizer BPE ✅
2. Embeddings et tenseurs
3. Réseau de neurones élémentaire
4. Fonctions de perte et gradients
5. Backpropagation
6. Self-attention
7. Transformer block
8. Entraînement complet sur GPU AMD

## Licence

[MIT](LICENSE) — BlackRiver AI
