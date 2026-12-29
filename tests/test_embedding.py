import unittest

import numpy as np

from nanoriver.embedding import Embedding, embedding_lookup
from nanoriver.functional import cross_entropy
from nanoriver.language_model import NanoRiverLM
from nanoriver.tensor import Tensor


class TestEmbedding(unittest.TestCase):
    # --- Tests historiques de la leçon 02 (API forward / weights) ---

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

    # --- Nouveaux tests de la leçon 08 : embedding différentiable ---

    def test_call_output_shapes(self):
        emb = Embedding(6, 3)
        x = emb(np.array([0, 1, 2, 3]))
        self.assertIsInstance(x, Tensor)
        self.assertEqual(x.data.shape, (4, 3))

        batch = emb(np.array([[0, 1, 2, 3], [4, 5, 0, 1]]))
        self.assertIsInstance(batch, Tensor)
        self.assertEqual(batch.data.shape, (2, 4, 3))

    def test_repeated_indices_accumulate_gradients(self):
        emb = Embedding(6, 3)
        indices = np.array([2, 5, 2])

        x = emb(indices)
        loss = x.sum()
        loss.backward()

        expected = np.zeros((6, 3), dtype=np.float32)
        expected[2] = [2.0, 2.0, 2.0]
        expected[5] = [1.0, 1.0, 1.0]
        np.testing.assert_array_equal(emb.weight.grad, expected)

    def test_unused_rows_stay_zero(self):
        emb = Embedding(6, 3)
        x = emb(np.array([1, 3]))
        x.sum().backward()

        used = {1, 3}
        for row in range(6):
            if row in used:
                np.testing.assert_array_equal(emb.weight.grad[row], [1.0, 1.0, 1.0])
            else:
                np.testing.assert_array_equal(emb.weight.grad[row], [0.0, 0.0, 0.0])

    def test_out_of_range_indices_raise(self):
        emb = Embedding(6, 3)
        with self.assertRaises(IndexError):
            emb(np.array([0, 6]))
        with self.assertRaises(IndexError):
            emb(np.array([-1]))
        with self.assertRaises(IndexError):
            embedding_lookup(emb.weight, np.array([2, 7]))

    def test_float_indices_raise(self):
        emb = Embedding(6, 3)
        with self.assertRaises(TypeError):
            emb(np.array([1.0, 2.0]))
        with self.assertRaises(TypeError):
            emb([0.5, 1.5])

    def test_embedding_gradient_check(self):
        emb = Embedding(4, 3, seed=7)
        indices = np.array([1, 3, 1])

        x = emb(indices)
        loss = (x * x).sum()
        loss.backward()
        analytic = emb.weight.grad.copy()

        epsilon = 1e-3
        for index in np.ndindex(emb.weight.data.shape):
            original = emb.weight.data[index]

            emb.weight.data[index] = np.float32(original + epsilon)
            x_plus = emb(indices)
            loss_plus = float((x_plus * x_plus).sum().data)

            emb.weight.data[index] = np.float32(original - epsilon)
            x_minus = emb(indices)
            loss_minus = float((x_minus * x_minus).sum().data)

            emb.weight.data[index] = original
            numerical = (loss_plus - loss_minus) / (2 * epsilon)

            np.testing.assert_allclose(
                analytic[index],
                numerical,
                atol=1e-5,
                rtol=1e-3,
            )

    def test_parameters_returns_weight_tensor(self):
        emb = Embedding(6, 3)
        params = emb.parameters()
        self.assertEqual(len(params), 1)
        self.assertIs(params[0], emb.weight)
        self.assertIsInstance(params[0], Tensor)


class TestNanoRiverLM(unittest.TestCase):
    def test_parameter_counts(self):
        for embed_dim, hidden_dim, expected in (
            (2, 8, 68),
            (8, 32, 452),
            (16, 64, 1412),
            (32, 128, 4868),
        ):
            model = NanoRiverLM(4, embed_dim, hidden_dim)
            n_params = sum(p.data.size for p in model.parameters())
            formula = (
                4 * embed_dim
                + embed_dim * hidden_dim
                + hidden_dim
                + hidden_dim * 4
                + 4
            )
            self.assertEqual(n_params, expected)
            self.assertEqual(n_params, formula)

    def test_forward_shape(self):
        model = NanoRiverLM(4, 8, 32)
        logits = model(np.array([0, 1, 2, 3, 0]))
        self.assertEqual(logits.data.shape, (5, 4))

    def test_training_reduces_loss_and_updates_embeddings(self):
        tokens = np.array([0, 1, 2, 3] * 20, dtype=np.int64)
        inputs = tokens[:-1]
        targets = tokens[1:]

        model = NanoRiverLM(4, 8, 32)
        initial_embeddings = model.embedding.weight.data.copy()
        initial_loss = None

        for epoch in range(300):
            model.zero_grad()
            logits = model(inputs)
            loss = cross_entropy(logits, targets)
            loss.backward()

            if epoch == 0:
                initial_loss = float(loss.data)

            for p in model.parameters():
                p.data -= 0.5 * p.grad

        final_loss = float(loss.data)
        self.assertLess(final_loss, initial_loss)
        self.assertLess(final_loss, 0.05)

        predictions = np.argmax(model(np.arange(4)).data, axis=-1)
        np.testing.assert_array_equal(predictions, [1, 2, 3, 0])

        change = np.linalg.norm(
            model.embedding.weight.data - initial_embeddings
        )
        self.assertGreater(change, 0.0)
        self.assertFalse(
            np.array_equal(model.embedding.weight.data, initial_embeddings)
        )


if __name__ == "__main__":
    unittest.main()
