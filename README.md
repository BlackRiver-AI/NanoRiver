# NanoRiver

Construire un LLM depuis zéro, pas à pas — projet pédagogique BlackRiver AI.
Python pur + NumPy, sans PyTorch, pour comprendre chaque brique avant de l'automatiser.

## Progression

1. Tokenizer BPE — ✅
2. Tenseurs et embeddings — ✅
3. Multiplications matricielles — ✅
4. Neurone et fonction de perte — ✅
5. Backpropagation from scratch — ✅
6. Moteur d'autograd (`Tensor`) — ✅
7. Softmax, cross-entropy et premier entraînement linguistique — ✅
8. Embeddings entraînables et premier réseau neuronal de langage — ✅
9. Self-attention — à venir
10. Transformer block — à venir
11. Premier entraînement GPU — à venir

## Structure

```plaintext
NanoRiver/
├── nanoriver/
│   ├── __init__.py
│   ├── tokenizer.py       # BPE byte-level (leçon 01)
│   ├── embedding.py       # embeddings entraînables + lookup autograd (leçons 02, 08)
│   ├── matrix.py          # matmul_manual (leçon 03)
│   ├── linear.py          # couche Linear Y = XW + b (leçon 03)
│   ├── activations.py     # ReLU + relu_backward (leçons 04-05)
│   ├── mlp.py             # MLP d'inférence (leçon 04)
│   ├── losses.py          # MSE + mse_backward (leçons 04-05)
│   ├── backprop.py        # linear_backward (leçon 05)
│   ├── optimizers.py      # sgd_step (leçon 05)
│   ├── trainable_mlp.py   # TrainableMLP avec cache forward/backward (leçon 05)
│   ├── tensor.py          # Tensor autograd : +, *, **, @, mean, sum, relu, backward (leçons 06, 08)
│   ├── functional.py      # softmax, log_softmax, cross_entropy (leçon 07)
│   └── language_model.py  # NanoRiverLM : Embedding -> Linear -> ReLU -> Linear (leçon 08)
├── tests/
│   ├── test_tokenizer.py
│   ├── test_embedding.py
│   ├── test_matrix.py
│   ├── test_linear.py
│   ├── test_activations.py
│   ├── test_mlp.py
│   ├── test_losses.py
│   ├── test_backprop.py
│   ├── test_tensor.py
│   └── test_cross_entropy.py
├── train.py               # entraînement du tokenizer
├── experiments.py         # leçon 01 : les trois expériences
├── embedding_demo.py      # leçon 02 : tokenizer -> embeddings
├── embedding_exercises.py # leçon 02 : les cinq exercices
├── matrix_demo.py         # leçon 03 : matmul_manual vs NumPy
├── linear_demo.py         # leçon 03 : embeddings -> Linear
├── matrix_exercises.py    # leçon 03 : les cinq exercices
├── mlp_demo.py            # leçon 04 : embeddings -> MLP
├── loss_demo.py           # leçon 04 : MSE sur 3 valeurs
├── first_network.py       # leçon 04 : MLP(1, 8, 1), loss initiale 89.0302
├── neuron_exercises.py    # leçon 04 : les cinq exercices
├── train_first_network.py # leçon 05 : premier entraînement complet
├── backprop_experiments.py# leçon 05 : learning rates, généralisation, gradient check
├── autograd_demo.py       # leçon 06 : y = x² puis y = x² + 3x + 2
├── train_autograd.py      # leçon 06 : y = 2x + 3 avec autograd
├── autograd_experiments.py# leçon 06 : les quatre expériences
├── train_bigram.py        # leçon 07 : matrice de transition + génération
├── bigram_experiments.py  # leçon 07 : les cinq expériences
├── train_neural_lm.py     # leçon 08 : NanoRiverLM sur le cycle 0→1→2→3
├── lm_experiments.py      # leçon 08 : expériences A à D + distances des embeddings
├── bpe_lm_pipeline.py     # leçon 08 : tokenizer BPE -> NanoRiverLM -> cross-entropy
├── requirements.txt
├── requirements-dev.txt
├── data/
│   └── corpus_fr.txt      # corpus français varié (leçon 08)
├── checkpoints/
└── LICENSE
```

## Utilisation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # numpy + pytest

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
python train_first_network.py     # leçon 05 : y = 2x + 3 appris par SGD
python backprop_experiments.py    # leçon 05 : learning rates, généralisation, gradient check
python autograd_demo.py           # leçon 06 : backward automatique
python train_autograd.py          # leçon 06 : y = 2x + 3 avec autograd
python autograd_experiments.py    # leçon 06 : les quatre expériences
python train_bigram.py            # leçon 07 : prédiction du prochain token
python bigram_experiments.py      # leçon 07 : les cinq expériences
python train_neural_lm.py         # leçon 08 : NanoRiverLM sur le cycle 0→1→2→3
python lm_experiments.py          # leçon 08 : expériences A à D
python bpe_lm_pipeline.py         # leçon 08 : tokenizer BPE + NanoRiverLM
python -m pytest -v               # toute la suite de tests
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
  loss initiale = **89.0302** (baseline avant backpropagation).

## Résultats — leçon 05

- `mse_backward([7,4,9], [10,5,8])` → `[-2, -0.66666667, 0.66666667]` ;
  `relu_backward([-3,-1,0,2,5], ones)` → `[0, 0, 0, 1, 1]`.
- `TrainableMLP(1, 8, 1)` (25 paramètres), loss initiale **88.96413422**.
- **Entraînement** (`lr=0.01`, 10 000 epochs) :
  epoch 100 → `0.02098616`, epoch 1000 → `0.00000000`, epoch 10000 → `0.00000000`.
  Prédictions finales : `4.9999943 · 6.999997 · 9.0 · 11.000001 · 13.000003`.
- **Généralisation** (jamais vues) : `x=6 → 15.000006`, `7 → 17.00001`,
  `8 → 19.000013`, `10 → 23.000017` (erreur max ≈ 1.7e-5).
- **Learning rates** (10 000 epochs) :

  | lr | loss@100 | loss@1000 | loss@10000 | comportement |
  |---|---|---|---|---|
  | 0.0001 | 85.693413 | 0.283190 | 0.031863 | lent mais progresse |
  | 0.001 | 0.276863 | 0.030781 | 0.000000 | convergence progressive |
  | 0.01 | 0.020986 | 0.000000 | 0.000000 | bon point de départ |
  | 0.1 | 8.0 | 8.0 | 8.0 | ReLU mortes : prédit le constant 9 |
  | 1.0 | 591.559 | 591.559 | 591.559 | ReLU mortes, b2 oscille −15.16 ↔ 33.16 |

- **Gradient checking** : 25 paramètres vérifiés, écart absolu max `1.057e-06`,
  écart relatif max `2.958e-06` → OK.
- **48 tests** passent (`python -m pytest -v`).

## Résultats — leçon 06

- `autograd_demo.py` : `y = x**2` → `y = 9.0`, `dy/dx = 6.0` ;
  `y = x**2 + 3x + 2` → `y = 20.0`, `dy/dx = 9.0`.
- `train_autograd.py` (aucune formule de gradient écrite à la main) :
  loss initiale `88.9641342163`, epoch 100 → `0.0209861510`, epoch 1000 → `0`.
  Prédictions : `[4.999995, 6.999997, 8.999999, 11.000001, 13.000003]` ;
  généralisation : `[15.000006, 17.000008, 19.00001, 23.000013]`.
- **Comparaison backprop manuelle ↔ autograd** : loss initiale identique
  `88.9641342163086`, écart max `9.537e-07` (entraînement) et `3.815e-06` (test).
- **Gradient checking autograd** (float32, epsilon 2e-3) : 25/25 gradients validés,
  écart absolu max `2.332e-03` (limite de précision float32 des différences finies),
  tous dans `atol=5e-3, rtol=1e-2`.
- **Deuxième couche cachée** `1 → 8 → 8 → 1` (97 paramètres), aucun nouveau backward :
  loss `88.9990539551` → `0.2500788271` (epoch 100) → `0.0000000000` (epoch 1000) ;
  prédictions `[5.000001, 7.0000005, 9.0, 10.999999, 13.0]`,
  test `[14.999999, 16.999998, 18.999998, 23.0]`.
- **68 tests** passent (`python -m pytest -v`).

## Résultats — leçon 07

- **Softmax** : `[1000, 1002, 999]` → `[0.1141952, 0.84379473, 0.04201007]`
  (stable malgré les grands logits) ; ajouter une constante ne change pas la
  distribution.
- **Log-Softmax** : `[1000, 1002, 999]` → `[-2.169846, -0.169846, -3.169846]` ;
  `exp(log_softmax)` = `softmax`, sans jamais calculer `log(0)`.
- **Cross-entropy** : `P = [0.05, 0.10, 0.80, 0.05]`, cible `2` → `0.223144` ;
  batch `[[.05,.10,.80,.05], [.10,.70,.10,.10]]`, cibles `[2, 1]` → `0.289909` ;
  distribution uniforme sur 4 tokens → `log(4) = 1.386294`.
- **`train_bigram.py`** (matrice `4×4`, one-hot, `lr=0.5`, 2 000 epochs) :
  loss `1.386294` (epoch 0) → `0.033395` (epoch 200) → `0.003051` (epoch 2000) ;
  prédictions `[1, 2, 3, 0]` ; probabilité du bon successeur `0.99695`.
- **Génération autorégressive** (20 tokens après le token initial `0`) :
  `[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0]`.
- **Gradient checking cross-entropy** (float32, epsilon `2e-3`) :
  1 exemple / 3 logits → 3/3 validés, écart abs max `1.621e-05`, rel max `4.802e-05` ;
  batch `2×4` → 8/8 validés, écart abs max `2.410e-05`, rel max `2.191e-04`.
- **Transitions ambiguës** (`1 → 2` ou `1 → 3`, dataset de 11 transitions) :
  loss `1.386294` → `0.258795` (epoch 1000) → `0.253366` (epoch 5000) →
  `0.252707` (epoch 10000), proche de l'optimum théorique
  `(4/11)·log(2) = 0.252054` ; après le token `1`, le modèle apprend
  `P(2) = 0.49972`, `P(3) = 0.49972`, `P(0) = P(1) = 0.00028`.
- **86 tests** passent (`python -m pytest -v`).

## Résultats — leçon 08

- **Gradient d'embedding** (`Embedding(6, 3)`, indices `[2, 5, 2]`, loss = somme) :
  ligne 2 → `[2, 2, 2]`, ligne 5 → `[1, 1, 1]`, autres lignes → `[0, 0, 0]`
  grâce à `np.add.at` ; gradient checking (ε = 1e-3) : écart absolu max
  `7.08e-08`.
- **NanoRiverLM v0.1** : paramètres = `V·D + D·H + H + H·V + V` ; pour
  `V=4, D=8, H=32` → **452** paramètres (contre 16 pour le bigramme).
- **`train_neural_lm.py`** (cycle `0→1→2→3→0`, 399 exemples, `lr=0.5`) :
  loss `1.386301` (epoch 0, aléatoire) → `0.011649` (200) → `0.000375` (1000)
  → **0.000144** (2000) ; prédictions `[1, 2, 3, 0]` ; génération
  `[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]` ;
  `Embedding change = 3.857918`.
- **Expériences A à D** (même cycle, 2 000 epochs) :

  | Exp | D | H | Params | Loss init | Loss finale | Prédictions | Δ embeddings |
  |---|---|---|---|---|---|---|---|
  | A | 2 | 8 | 68 | 1.386283 | 0.000235 | `[1, 2, 3, 0]` | 4.323410 |
  | B | 8 | 32 | 452 | 1.386301 | 0.000144 | `[1, 2, 3, 0]` | 3.857918 |
  | C | 16 | 64 | 1 412 | 1.386232 | 0.000082 | `[1, 2, 3, 0]` | 3.788066 |
  | D | 32 | 128 | 4 868 | 1.386355 | 0.000077 | `[1, 2, 3, 0]` | 3.596516 |

  Toutes les configurations apprennent le cycle ; les embeddings sont
  réellement modifiés et les distances entre les 4 tokens appris sont toutes
  non nulles (config B : 2.08 à 4.14).
- **Pipeline BPE → NanoRiverLM** :
  - corpus répétitif de la leçon 01 : vocabulaire demandé 512 mais **362**
    effectif (saturation des fusions), 21 tokens, logits `(21, 362)`,
    loss `5.891561`, 62 506 paramètres ;
  - corpus varié `data/corpus_fr.txt` : **512** tokens effectifs, phrase
    `le chat mange du poisson` → 9 tokens
    `[274, 272, 343, 345, 117, 313, 346, 115, 265]`, logits `(8, 512)`,
    loss `6.238276 ≈ log(512) = 6.238325`, 86 656 paramètres, décodage exact.
- **97 tests** passent (`python -m pytest -v`).

## Licence

[MIT](LICENSE) — BlackRiver AI
