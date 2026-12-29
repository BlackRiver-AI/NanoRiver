# NanoRiver

Construire un LLM depuis zéro, pas à pas — projet pédagogique BlackRiver AI.
Python pur + NumPy, sans PyTorch, pour comprendre chaque brique avant de l'automatiser.

## Progression

1. Tokenizer BPE — ✅
2. Tenseurs et embeddings — ✅
3. Multiplications matricielles — ✅
4. Neurone et fonction de perte — ✅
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
│   ├── embedding.py       # table d'embeddings entraînable (leçon 02)
│   ├── matrix.py          # matmul_manual (leçon 03)
│   ├── linear.py          # couche Linear Y = XW + b (leçon 03)
│   ├── activations.py     # ReLU (leçon 04)
│   ├── mlp.py             # MLP Linear -> ReLU -> Linear (leçon 04)
│   └── losses.py          # MSE (leçon 04)
├── tests/
│   ├── test_tokenizer.py
│   ├── test_embedding.py
│   ├── test_matrix.py
│   ├── test_linear.py
│   ├── test_activations.py
│   ├── test_mlp.py
│   └── test_losses.py
├── train.py               # entraînement du tokenizer
├── experiments.py         # leçon 01 : les trois expériences
├── embedding_demo.py      # leçon 02 : tokenizer -> embeddings
├── embedding_exercises.py # leçon 02 : les cinq exercices
├── matrix_demo.py         # leçon 03 : matmul_manual vs NumPy
├── linear_demo.py         # leçon 03 : embeddings -> Linear
├── matrix_exercises.py    # leçon 03 : les cinq exercices
├── mlp_demo.py            # leçon 04 : embeddings -> MLP
├── loss_demo.py           # leçon 04 : MSE sur 3 valeurs
├── first_network.py       # leçon 04 : MLP(1, 8, 1) sur y = 2x + 3
├── neuron_exercises.py    # leçon 04 : les cinq exercices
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
python matrix_demo.py             # leçon 03 : (1, 3) x (3, 2) -> (1, 2)
python linear_demo.py             # leçon 03 : (4, 128) -> (4, 64)
python matrix_exercises.py        # leçon 03 : les cinq exercices
python mlp_demo.py                # leçon 04 : (4, 128) -> MLP -> (4, 128)
python loss_demo.py               # leçon 04 : MSE = 11/3
python first_network.py           # leçon 04 : loss initiale avant backprop
python neuron_exercises.py        # leçon 04 : les cinq exercices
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

## Résultats — leçon 03

- `matmul_manual` : `[2, 3, 4] × W` → `[[31, 40]]`, écart max vs NumPy ≤ 4,8e-6
  (float32) sur `(1,3)×(3,2)`, `(4,128)×(128,64)`, `(16,32)×(32,64)`, `(2,256)×(256,8)`.
- Dimensions incompatibles `(4, 128) × (64, 128)` → `AssertionError` explicite.
- `Linear(128, 64)` = 8 192 poids + 64 biais = **8 256** paramètres.
  `Linear(128, 256)` = 33 024 ; `Linear(128, 512)` = 66 048.
- Embedding (65 536) + Linear(128, 64) (8 256) = **73 792** paramètres.
- Entrée nulle → sortie = biais (0 par défaut, puis biais propagé sur chaque ligne).
- `(4, 128) → Linear(128, 512) → Linear(512, 128) → (4, 128)` : forme préservée.

## Résultats — leçon 04

- **ReLU** : `[-10, -1, 0, 1, 10]` → `[0, 0, 0, 1, 10]`.
- **Non-linéarité** : `ReLU(2+3) = 5 = ReLU(2)+ReLU(3)` mais
  `ReLU(-2+3) = 1 ≠ ReLU(-2)+ReLU(3) = 3`.
- **MLP(128, 512, 128)** : Linear1 66 048 + Linear2 65 664 = 131 712 ;
  + Embedding 65 536 = **197 248** paramètres.
  **MLP(128, 1024, 128)** : 132 096 + 131 200 = 263 296 ; + Embedding = **328 832**.
- **MSE** : `mse([7,4,9], [10,5,8]) = 11/3 = 3.6666667` ; prédiction parfaite → 0 ;
  erreur doublée → loss ×4 (`14.666667`) ; formes incompatibles → `AssertionError`.
- **Premier réseau** `MLP(1, 8, 1)` (25 paramètres) sur `y = 2x + 3` :
  loss initiale = **89.0302** (baseline à battre par la backpropagation).

## Licence

[MIT](LICENSE) — BlackRiver AI
