import unittest

import numpy as np

from nanoriver.embedding import Embedding


class TestEmbedding(unittest.TestCase):
    def test_forward_shape_and_dtype(self):
        emb = Embedding(vocab_size=512, embedding_dim=128, seed=42)
        vectors = emb.forward([280, 276, 312, 46])
        self.assertEqual(vectors.shape, (4, 128))
        self.assertEqual(vectors.dtype, np.float32)

    def test_forward_is_indexing(self):
        emb = Embedding(vocab_size=512, embedding_dim=128, seed=42)
        vectors = emb.forward([280, 276])
        self.assertTrue(np.array_equal(vectors[0], emb.weights[280]))
        self.assertTrue(np.array_equal(vectors[1], emb.weights[276]))

    def test_same_token_same_vector(self):
        # Test 1 — deux occurrences du même token donnent le même vecteur.
        emb = Embedding(vocab_size=512, embedding_dim=128, seed=42)
        vectors = emb.forward([280, 276, 280, 46])
        self.assertTrue(np.array_equal(vectors[0], vectors[2]))

    def test_seed_reproducibility(self):
        # Test 2 — même seed => mêmes poids ; seeds différents => poids différents.
        a = Embedding(512, 128, seed=42)
        b = Embedding(512, 128, seed=42)
        c = Embedding(512, 128, seed=43)
        self.assertTrue(np.array_equal(a.weights, b.weights))
        self.assertFalse(np.array_equal(a.weights, c.weights))

    def test_dimensions_and_memory(self):
        # Test 3 — la forme et la mémoire suivent embedding_dim.
        for dim, expected_bytes in ((64, 131072), (128, 262144), (256, 524288)):
            emb = Embedding(512, dim, seed=42)
            self.assertEqual(emb.weights.shape, (512, dim))
            self.assertEqual(emb.weights.nbytes, expected_bytes)

    def test_initialization_stats(self):
        # Test 4 — initialisation normale centrée sur 0, écart-type 0.02.
        emb = Embedding(512, 128, seed=42)
        self.assertLess(abs(float(np.mean(emb.weights))), 0.001)
        self.assertAlmostEqual(float(np.std(emb.weights)), 0.02, delta=0.001)

    def test_parameter_count(self):
        # Test 5 — 512 x 128 paramètres, 4 octets chacun en FP32.
        emb = Embedding(512, 128, seed=42)
        self.assertEqual(emb.weights.size, 512 * 128)
        self.assertEqual(emb.weights.nbytes, 512 * 128 * 4)

    def test_batch_shape(self):
        emb = Embedding(512, 128, seed=42)
        batch = np.array([[280, 276, 312, 46], [280, 276, 312, 46]])
        self.assertEqual(emb.forward(batch).shape, (2, 4, 128))


if __name__ == "__main__":
    unittest.main()
