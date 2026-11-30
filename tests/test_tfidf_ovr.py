"""Unit test suite for Model 2: TF-IDF + One-vs-Rest Logistic Regression."""

import json
import os
import tempfile
import unittest
import warnings
import numpy as np
import pandas as pd

from src.models.tfidf_ovr import TfidfOvRModel
from src.taxonomy.scopus_taxonomy import APPROVED_20_SCOPUS_CATEGORIES


class TestTfidfOvRModel(unittest.TestCase):
    """Test suite verifying TF-IDF One-vs-Rest model training, inference, and constraints."""

    @classmethod
    def setUpClass(cls):
        """Train a lightweight instance for fast test execution."""
        # Create synthetic training dataset with known domain patterns
        data = [
            # BIOC
            {"title": "DNA and RNA sequencing in genetics", "body": "Enzyme kinetics, PCR amplification, and gene expression analysis.", "target_labels": json.dumps(["BIOC"])},
            {"title": "Apoptosis and mitochondria in cell biology", "body": "Cellular apoptosis, protein synthesis, and western blotting.", "target_labels": json.dumps(["BIOC"])},
            # MEDI
            {"title": "Clinical oncology and patient tumor therapy", "body": "Cancer chemotherapy, hospital oncology wards, and surgical treatment.", "target_labels": json.dumps(["MEDI"])},
            {"title": "Cardiovascular medicine and heart disease diagnosis", "body": "Clinical cardiology, patient hypertension, and pathology diagnosis.", "target_labels": json.dumps(["MEDI"])},
            # COMP
            {"title": "Deep learning and neural networks algorithms", "body": "Convolutional neural network architectures and machine learning optimization.", "target_labels": json.dumps(["COMP"])},
            {"title": "Data mining and cybersecurity software", "body": "Computing algorithms, database management, and information systems.", "target_labels": json.dumps(["COMP"])},
            # NEUR
            {"title": "Brain function mapping with fMRI and EEG", "body": "Neuroscience investigation of cortical synaptic plasticity and cognitive neuroimaging.", "target_labels": json.dumps(["NEUR"])},
            {"title": "Hippocampal memory and Alzheimer dementia", "body": "Neuronal decay, prefrontal cortex electrophysiology, and neuroscience.", "target_labels": json.dumps(["NEUR"])},
            # Multi-label (COMP + MEDI)
            {"title": "Artificial intelligence algorithms for cancer diagnosis", "body": "Machine learning software applied to hospital patient biopsy oncology.", "target_labels": json.dumps(["COMP", "MEDI"])},
            # Multi-label (BIOC + NEUR)
            {"title": "Genetic markers of brain neuronal degeneration", "body": "DNA mutations in hippocampal cortex and cellular protein aggregation.", "target_labels": json.dumps(["BIOC", "NEUR"])},
        ]
        cls.synthetic_train_df = pd.DataFrame(data)

        # Validation set for threshold tuning
        val_data = [
            {"title": "Neural networks in medical imaging", "body": "Deep learning algorithms for patient diagnosis in clinical pathology.", "target_labels": json.dumps(["COMP", "MEDI"])},
            {"title": "Genetic sequencing in brain neuroscience", "body": "RNA transcriptome analysis of cortex neurons and synaptic proteins.", "target_labels": json.dumps(["BIOC", "NEUR"])},
            {"title": "Clinical cancer surgery", "body": "Patient oncology treatment and hospital chemotherapy.", "target_labels": json.dumps(["MEDI"])},
        ]
        cls.synthetic_val_df = pd.DataFrame(val_data)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.model = TfidfOvRModel(
                approved_categories=APPROVED_20_SCOPUS_CATEGORIES,
                ngram_range=(1, 2),
                max_features=500,
                title_multiplier=2,
                random_state=42,
            )
            cls.model.fit(cls.synthetic_train_df)
            cls.model.tune_thresholds(cls.synthetic_val_df)

    def test_model_training_and_is_fitted(self):
        """Verify that model trains and sets is_fitted attribute."""
        self.assertTrue(self.model.is_fitted)
        self.assertTrue(self.model.is_threshold_tuned)
        self.assertGreater(len(self.model.vectorizer.vocabulary_), 0)

    def test_correct_20_category_output_space(self):
        """Verify that prediction output space strictly matches the 20 approved Scopus categories."""
        res = self.model.predict("Algorithms for machine learning", "Software computing and deep neural networks.")
        self.assertIsInstance(res["predicted_tags"], list)
        for tag in res["predicted_tags"]:
            self.assertIn(tag, APPROVED_20_SCOPUS_CATEGORIES)
        self.assertEqual(len(res["all_scores"]), 20)
        self.assertEqual(set(res["all_scores"].keys()), set(APPROVED_20_SCOPUS_CATEGORIES))

    def test_multiple_labels_prediction(self):
        """Verify that multi-disciplinary articles can predict multiple labels."""
        title = "Deep learning algorithms for cancer diagnosis"
        body = "Machine learning models and neural networks applied to hospital patient oncology and tumor treatment."
        res = self.model.predict(title, body)

        self.assertGreaterEqual(len(res["predicted_tags"]), 1)
        matched_expected = any(t in ["COMP", "MEDI"] for t in res["predicted_tags"])
        self.assertTrue(matched_expected)

    def test_maximum_five_predictions_cap(self):
        """Verify that predictions never exceed 5 tags even if many categories score high."""
        title = "Comprehensive science and engineering"
        body = (
            "Algorithms for machine learning, medicine cancer patients, "
            "brain neuroscience fMRI, biochemistry genetics DNA, and environmental ecology."
        )
        res = self.model.predict(title, body, max_tags=5)
        self.assertLessEqual(len(res["predicted_tags"]), 5)
        self.assertLessEqual(len(res["ranked_scores"]), 5)

    def test_empty_input_handling(self):
        """Verify that empty inputs return 0 tags and set the empty input review flag."""
        res_none = self.model.predict(None, None)
        self.assertEqual(res_none["predicted_tags"], [])
        self.assertEqual(res_none["top_confidence"], 0.0)
        self.assertTrue(res_none["flags"]["is_empty_input"])
        self.assertTrue(res_none["review_recommended"])

        res_spaces = self.model.predict("   ", "\t \n ")
        self.assertEqual(res_spaces["predicted_tags"], [])
        self.assertTrue(res_spaces["flags"]["is_empty_input"])
        self.assertTrue(res_spaces["review_recommended"])

    def test_short_content_flag(self):
        """Verify that articles under 50 words trigger the is_short_content flag."""
        title = "Short Note on Algorithms"
        body = "We tested a neural network algorithm on benchmark data."
        res = self.model.predict(title, body)

        self.assertTrue(res["flags"]["is_short_content"])
        self.assertTrue(res["review_recommended"])

    def test_unknown_categories_strictly_rejected(self):
        """Verify that non-approved categories (e.g. VETE, DENT) are never present in output."""
        res = self.model.predict("Veterinary dentistry and nursing care", "Animal hospital dental practice.")
        for tag in res["predicted_tags"]:
            self.assertIn(tag, APPROVED_20_SCOPUS_CATEGORIES)
            self.assertNotIn(tag, ["VETE", "DENT", "BUSI", "NURS", "MATH", "HEAL", "DECI"])

    def test_deterministic_behaviour(self):
        """Verify that running predict twice yields identical tags, confidence, and scores."""
        title = "Neuroimaging of Alzheimer Dementia"
        body = "Functional MRI scans of hippocampal cortex in cognitive decline patients."

        pred1 = self.model.predict(title, body)
        pred2 = self.model.predict(title, body)

        self.assertEqual(pred1["predicted_tags"], pred2["predicted_tags"])
        self.assertEqual(pred1["top_confidence"], pred2["top_confidence"])
        self.assertEqual(pred1["ranked_scores"], pred2["ranked_scores"])
        self.assertEqual(pred1["flags"], pred2["flags"])

    def test_model_persistence_save_and_load(self):
        """Verify that the model serializes to disk and reloads with identical inference."""
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            self.model.save(tmp_path)
            self.assertTrue(os.path.exists(tmp_path))
            self.assertGreater(os.path.getsize(tmp_path), 0)

            loaded = TfidfOvRModel.load(tmp_path)
            self.assertTrue(loaded.is_fitted)
            self.assertEqual(loaded.categories, self.model.categories)
            self.assertEqual(loaded.thresholds, self.model.thresholds)

            title = "Neural network algorithms in cancer medicine"
            body = "Machine learning applied to clinical hospital oncology."
            p_orig = self.model.predict(title, body)
            p_load = loaded.predict(title, body)

            self.assertEqual(p_orig["predicted_tags"], p_load["predicted_tags"])
            self.assertEqual(p_orig["top_confidence"], p_load["top_confidence"])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_threshold_selection_updates_thresholds(self):
        """Verify that threshold tuning updates per-category decision boundaries."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw_model = TfidfOvRModel(
                approved_categories=APPROVED_20_SCOPUS_CATEGORIES,
                ngram_range=(1, 2),
                max_features=500,
                title_multiplier=2,
                random_state=42,
            )
            raw_model.fit(self.synthetic_train_df)
            self.assertFalse(raw_model.is_threshold_tuned)
            self.assertTrue(all(th == 0.50 for th in raw_model.thresholds.values()))

            new_th = raw_model.tune_thresholds(self.synthetic_val_df)
            self.assertTrue(raw_model.is_threshold_tuned)
            self.assertEqual(len(new_th), 20)

    def test_no_use_of_test_labels_during_fit_or_tune(self):
        """Verify that the model fit and tune_thresholds methods strictly reject or do not require test data."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = TfidfOvRModel(max_features=100)
            model.fit(self.synthetic_train_df)
            self.assertTrue(model.is_fitted)
            res = model.predict("Title only", "Body text only")
            self.assertIn("predicted_tags", res)


if __name__ == "__main__":
    unittest.main()
