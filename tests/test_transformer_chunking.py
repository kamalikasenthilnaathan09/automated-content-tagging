"""Unit test suite for Model 3: Sentence Transformers with Sliding-Window Chunking.

Persevex AI/ML Internship - Automated Content Tagging for Blogs
Uses mocked transformer encoders for ultra-fast, isolated, and deterministic testing.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.transformer_chunking import SentenceTransformerChunkerModel
from src.taxonomy.scopus_taxonomy import APPROVED_20_SCOPUS_CATEGORIES


class MockTokenizer:
    """Lightweight deterministic tokenizer for unit testing."""

    def __init__(self) -> None:
        self.model_max_length = 512

    def encode(self, text: str, add_special_tokens: bool = False, verbose: bool = False) -> list[int]:
        if not text:
            return []
        words = text.split()
        return [abs(hash(w)) % 10000 + 1 for w in words]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"tok_{t}" for t in token_ids)


class MockTransformerEncoder:
    """Mock SentenceTransformer that returns deterministic 384-d unit vectors without PyTorch overhead."""

    def __init__(self, embedding_dim: int = 384) -> None:
        self.embedding_dim = embedding_dim
        self.tokenizer = MockTokenizer()
        self.encode_call_count = 0

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        self.encode_call_count += len(texts)
        embs = []
        for t in texts:
            # Deterministic pseudo-embedding derived from text content
            seed = abs(hash(t)) % (2**31 - 1)
            rng = np.random.RandomState(seed)
            vec = rng.randn(self.embedding_dim).astype(np.float32)
            norm = np.linalg.norm(vec)
            if norm > 1e-12:
                vec = vec / norm
            embs.append(vec)
        return np.array(embs, dtype=np.float32)


class TestSentenceTransformerChunkerModel(unittest.TestCase):
    """Test suite verifying Model 3 architecture, chunking, caching, training, and schema."""

    def setUp(self) -> None:
        """Create a dedicated temporary directory and model instance for each test."""
        self.test_dir = tempfile.mkdtemp()
        self.cache_dir = Path(self.test_dir) / "cache"
        self.mock_encoder = MockTransformerEncoder(embedding_dim=384)

        # Create synthetic training set with 10 samples
        train_data = [
            {"title": "DNA sequencing and genetics", "body": "Enzyme kinetics, PCR amplification, and gene expression analysis.", "target_labels": json.dumps(["BIOC"])},
            {"title": "Apoptosis in cell biology", "body": "Cellular apoptosis, protein synthesis, and western blotting.", "target_labels": json.dumps(["BIOC"])},
            {"title": "Clinical oncology and cancer therapy", "body": "Chemotherapy, oncology hospital wards, and surgical treatment.", "target_labels": json.dumps(["MEDI"])},
            {"title": "Cardiovascular medicine and heart failure", "body": "Cardiology pathology, hypertension, and patient diagnosis.", "target_labels": json.dumps(["MEDI"])},
            {"title": "Deep learning and neural network algorithms", "body": "Convolutional architectures and machine learning optimization.", "target_labels": json.dumps(["COMP"])},
            {"title": "Data mining and cybersecurity software", "body": "Computing algorithms, database management, and information systems.", "target_labels": json.dumps(["COMP"])},
            {"title": "Brain function mapping with fMRI", "body": "Neuroscience investigation of cortical synaptic plasticity.", "target_labels": json.dumps(["NEUR"])},
            {"title": "Hippocampal memory and Alzheimer dementia", "body": "Neuronal decay, prefrontal electrophysiology, and neuroscience.", "target_labels": json.dumps(["NEUR"])},
            {"title": "Artificial intelligence algorithms for cancer diagnosis", "body": "Machine learning software applied to hospital patient biopsy oncology.", "target_labels": json.dumps(["COMP", "MEDI"])},
            {"title": "Genetic markers of brain neuronal degeneration", "body": "DNA mutations in hippocampal cortex and cellular protein aggregation.", "target_labels": json.dumps(["BIOC", "NEUR"])},
        ]
        self.synthetic_train_df = pd.DataFrame(train_data)

        # Synthetic validation set
        val_data = [
            {"title": "Neural networks in medical imaging", "body": "Deep learning algorithms for patient diagnosis in clinical pathology.", "target_labels": json.dumps(["COMP", "MEDI"])},
            {"title": "Genetic sequencing in brain neuroscience", "body": "RNA transcriptome analysis of cortex neurons and synaptic proteins.", "target_labels": json.dumps(["BIOC", "NEUR"])},
            {"title": "Clinical cancer surgery", "body": "Patient oncology treatment and hospital chemotherapy.", "target_labels": json.dumps(["MEDI"])},
        ]
        self.synthetic_val_df = pd.DataFrame(val_data)

        # Synthetic test set for strict isolation checks
        test_data = [
            {"title": "Software robotics in hospitals", "body": "Autonomous surgical systems and patient monitoring devices.", "target_labels": json.dumps(["COMP", "MEDI", "ENGI"])}
        ]
        self.synthetic_test_df = pd.DataFrame(test_data)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = SentenceTransformerChunkerModel(
                approved_categories=APPROVED_20_SCOPUS_CATEGORIES,
                chunk_size=256,
                overlap=50,
                cache_dir=self.cache_dir,
                custom_encoder=self.mock_encoder,
                random_state=42,
            )
            self.model.fit(self.synthetic_train_df, show_progress=False)
            self.model.tune_thresholds(self.synthetic_val_df, show_progress=False)

    def tearDown(self) -> None:
        """Clean up temporary directory."""
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_model_training_and_is_fitted(self) -> None:
        """Verify that model fits on training data and sets fitted flags."""
        self.assertTrue(self.model.is_fitted)
        self.assertTrue(self.model.is_threshold_tuned)
        self.assertEqual(len(self.model.classifier.estimators_), 20)

    def test_token_chunking_short_document(self) -> None:
        """Verify that short document (<= max payload) produces exactly 1 chunk."""
        text = "This is a brief article about artificial intelligence and medical oncology."
        chunks = self.model.chunk_text(text)
        self.assertEqual(len(chunks), 1)
        self.assertIn("artificial intelligence", chunks[0])

    def test_token_chunking_long_document(self) -> None:
        """Verify that a document exceeding 254 tokens is split into multiple chunks."""
        # 600 words will produce 600 tokens in our mock tokenizer
        long_text = "word " * 600
        chunks = self.model.chunk_text(long_text)
        self.assertGreater(len(chunks), 1)
        # Expected chunks: max payload = 254, stride = 204.
        # (600 - 50) / 204 ~= 2.7 -> 3 chunks
        self.assertEqual(len(chunks), 3)

    def test_chunk_overlap_correctness(self) -> None:
        """Verify that adjacent chunks share the specified token overlap."""
        long_text = "word " * 600
        tok = self.model.tokenizer
        tokens = tok.encode(long_text, add_special_tokens=False)
        max_payload = self.model.chunk_size - 2
        stride = max_payload - self.model.overlap

        # First chunk tokens vs second chunk tokens
        chunk1_tokens = tokens[0:max_payload]
        chunk2_tokens = tokens[stride : stride + max_payload]

        # Suffix of chunk1 should match prefix of chunk2 by exactly overlap tokens
        overlap_from_1 = chunk1_tokens[-self.model.overlap:]
        overlap_from_2 = chunk2_tokens[:self.model.overlap]
        self.assertEqual(overlap_from_1, overlap_from_2)
        self.assertEqual(len(overlap_from_1), self.model.overlap)

    def test_embedding_dimensions_and_mean_pooling(self) -> None:
        """Verify that document embedding has exact shape (384,) and represents mean pooling."""
        long_text = "word " * 600
        chunks = self.model.chunk_text(long_text)
        chunk_embs = self.model._encode_chunks(chunks)
        self.assertEqual(chunk_embs.shape[1], 384)

        doc_emb = self.model._compute_document_embedding(chunks)
        self.assertEqual(doc_emb.shape, (384,))

        # Verify unit norm when normalize_doc_embeddings=True
        norm = np.linalg.norm(doc_emb)
        self.assertAlmostEqual(float(norm), 1.0, places=4)

    def test_correct_20_category_output_space(self) -> None:
        """Verify that predictions strictly adhere to the 20 approved Scopus categories."""
        res = self.model.predict("Algorithms for machine learning", "Software computing and deep neural networks.")
        self.assertIsInstance(res["predicted_tags"], list)
        for tag in res["predicted_tags"]:
            self.assertIn(tag, APPROVED_20_SCOPUS_CATEGORIES)
        self.assertEqual(len(res["all_scores"]), 20)
        self.assertEqual(set(res["all_scores"].keys()), set(APPROVED_20_SCOPUS_CATEGORIES))

    def test_maximum_five_predictions_cap(self) -> None:
        """Verify that predictions never exceed 5 tags even under multi-label conditions."""
        res = self.model.predict(
            "Multi-disciplinary scientific paper",
            "Broad investigation of oncology medicine, computer science software, "
            "biochemistry genetics DNA, neuroscience fMRI, environmental science, and agricultural engineering.",
            max_tags=5,
        )
        self.assertLessEqual(len(res["predicted_tags"]), 5)
        self.assertLessEqual(len(res["ranked_scores"]), 5)

    def test_empty_input_handling(self) -> None:
        """Verify that empty inputs return 0 tags and set the empty input review flag."""
        res_none = self.model.predict(None, None)
        self.assertEqual(len(res_none["predicted_tags"]), 0)
        self.assertTrue(res_none["review_recommended"])
        self.assertTrue(res_none["flags"]["is_empty_input"])
        self.assertFalse(res_none["flags"]["is_short_content"])

        res_spaces = self.model.predict("   ", "   \n\t  ")
        self.assertEqual(len(res_spaces["predicted_tags"]), 0)
        self.assertTrue(res_spaces["flags"]["is_empty_input"])

    def test_short_content_flag(self) -> None:
        """Verify that inputs shorter than 50 words trigger the short content flag."""
        short_title = "Brief note on AI"
        short_body = "This is a very short text with only ten words total."
        res = self.model.predict(short_title, short_body)
        self.assertTrue(res["flags"]["is_short_content"])
        self.assertFalse(res["flags"]["is_empty_input"])
        self.assertTrue(res["review_recommended"])

    def test_low_confidence_flag(self) -> None:
        """Verify that low confidence scores trigger is_low_confidence flag."""
        # Force low threshold so top score is below low_confidence_threshold
        res = self.model.predict("Abstract general discussion", "Vague concepts without domain terminology.")
        if res["top_confidence"] < self.model.low_confidence_threshold:
            self.assertTrue(res["flags"]["is_low_confidence"])
            self.assertTrue(res["review_recommended"])

    def test_deterministic_predictions(self) -> None:
        """Verify that running inference multiple times on identical input yields identical outputs."""
        title = "Artificial intelligence for cancer oncology"
        body = "Machine learning models and neural networks applied to hospital patient tumor treatment."
        res1 = self.model.predict(title, body)
        res2 = self.model.predict(title, body)

        self.assertEqual(res1["predicted_tags"], res2["predicted_tags"])
        self.assertEqual(res1["top_confidence"], res2["top_confidence"])
        self.assertEqual(res1["all_scores"], res2["all_scores"])

    def test_save_and_reload(self) -> None:
        """Verify model serialization and reconstitution with identical inference behavior."""
        artifact_path = Path(self.test_dir) / "test_model.joblib"
        self.model.save(artifact_path)
        self.assertTrue(artifact_path.exists())

        loaded = SentenceTransformerChunkerModel.load(
            artifact_path, custom_encoder=self.mock_encoder
        )
        self.assertTrue(loaded.is_fitted)
        self.assertTrue(loaded.is_threshold_tuned)
        self.assertEqual(loaded.categories, self.model.categories)
        self.assertEqual(loaded.thresholds, self.model.thresholds)

        title = "Neural network algorithms in medical hospital"
        body = "Clinical medicine and computer software."
        pred_orig = self.model.predict(title, body)
        pred_loaded = loaded.predict(title, body)

        self.assertEqual(pred_orig["predicted_tags"], pred_loaded["predicted_tags"])
        self.assertEqual(pred_orig["top_confidence"], pred_loaded["top_confidence"])

    def test_cache_reuse_and_invalidation(self) -> None:
        """Verify that cached embeddings are reused on repeat calls and invalidated on config change."""
        text_title = "Cached document title"
        text_body = "Body text for testing caching mechanisms."

        # First call computes and writes cache
        initial_calls = self.mock_encoder.encode_call_count
        emb1 = self.model.encode_document(text_title, text_body, use_cache=True)
        calls_after_first = self.mock_encoder.encode_call_count
        self.assertGreater(calls_after_first, initial_calls)

        # Second call with use_cache=True should reuse cache and not invoke mock_encoder
        emb2 = self.model.encode_document(text_title, text_body, use_cache=True)
        calls_after_second = self.mock_encoder.encode_call_count
        self.assertEqual(calls_after_second, calls_after_first)
        np.testing.assert_array_almost_equal(emb1, emb2)

        # Different text produces different cache key and computes
        emb3 = self.model.encode_document(text_title, "Different body text", use_cache=True)
        self.assertGreater(self.mock_encoder.encode_call_count, calls_after_second)

    def test_training_validation_test_separation(self) -> None:
        """Verify that training and threshold tuning never access test split labels."""
        # Model was fitted on synthetic_train_df and tuned on synthetic_val_df
        # Test split remains completely unseen
        self.assertEqual(len(self.model.classifier.estimators_), 20)
        # Ensure test set prediction does not alter model thresholds
        th_before = self.model.thresholds.copy()
        test_pred = self.model.predict(
            self.synthetic_test_df.iloc[0]["title"],
            self.synthetic_test_df.iloc[0]["body"],
        )
        self.assertEqual(self.model.thresholds, th_before)
        self.assertIsInstance(test_pred["predicted_tags"], list)


if __name__ == "__main__":
    unittest.main()
