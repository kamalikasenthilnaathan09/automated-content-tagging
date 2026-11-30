"""Unit test suite for Model 1: Keyword Matching Baseline Classifier."""

import unittest
from src.models.keyword_baseline import KeywordBaselineModel
from src.taxonomy.scopus_taxonomy import APPROVED_20_SCOPUS_CATEGORIES


class TestKeywordBaselineModel(unittest.TestCase):
    """Test suite verifying keyword baseline prediction behavior, constraints, and edge cases."""

    def setUp(self):
        """Initialize the baseline model instance."""
        self.model = KeywordBaselineModel()

    def test_known_keyword_match_single(self):
        """Verify that text with clear neuroscience terminology predicts NEUR."""
        title = "Mapping Human Brain Function with fMRI and EEG"
        body = (
            "In this study, we investigated neural activity in the prefrontal cortex "
            "using functional MRI and electroencephalography. High-resolution resting-state "
            "recordings revealed significant changes in hippocampal connectivity."
        )
        result = self.model.predict(title, body)

        self.assertIn("NEUR", result["predicted_tags"])
        self.assertEqual(result["predicted_tags"][0], "NEUR")
        self.assertGreater(result["top_confidence"], 0.60)
        self.assertFalse(result["flags"]["is_low_confidence"])
        self.assertIn("fmri", result["matched_keywords"]["NEUR"])

    def test_no_match_content(self):
        """Verify that text without any domain keywords returns no predictions and flags review."""
        title = "Random Nonsense Text"
        body = "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor."
        result = self.model.predict(title, body)

        self.assertEqual(result["predicted_tags"], [])
        self.assertEqual(result["ranked_scores"], [])
        self.assertEqual(result["top_confidence"], 0.0)
        self.assertTrue(result["review_recommended"])
        self.assertTrue(result["flags"]["is_low_confidence"])

    def test_multiple_predicted_tags(self):
        """Verify that cross-disciplinary text predicts multiple valid tags."""
        title = "Deep Learning Algorithms for Cancer Diagnosis in Clinical Medicine"
        body = (
            "We propose a convolutional neural network architecture for tumor detection. "
            "Our machine learning model analyzes patient biopsy samples to classify carcinoma "
            "cells, achieving high clinical diagnostic accuracy in hospital pathology settings."
        )
        result = self.model.predict(title, body)

        # Expected tags: COMP (machine learning, neural network) and MEDI (cancer, tumor, clinical, patient)
        self.assertGreaterEqual(len(result["predicted_tags"]), 2)
        self.assertIn("COMP", result["predicted_tags"])
        self.assertIn("MEDI", result["predicted_tags"])

    def test_maximum_five_tags_constraint(self):
        """Verify that predictions NEVER exceed 5 tags even with rich multi-domain text."""
        title = (
            "Multidisciplinary Research on Energy Efficiency, Environmental Sustainability, "
            "Biochemistry, Materials Science, Computer Science, and Neuroscience"
        )
        body = (
            "This comprehensive paper explores photovoltaic solar cells, wastewater treatment, "
            "enzyme kinetics, graphene nanocomposites, artificial intelligence algorithms, "
            "fMRI brain imaging, and agricultural crop farming yield."
        )
        result = self.model.predict(title, body)

        self.assertLessEqual(len(result["predicted_tags"]), 5)
        self.assertLessEqual(len(result["ranked_scores"]), 5)

    def test_unknown_categories_strictly_rejected(self):
        """Verify that all predicted tags belong strictly to the approved 20 categories."""
        title = "Veterinary Dentistry, Business Economics, and Healthcare Nursing Practice"
        body = (
            "Studies of animal pathology in veterinary clinics alongside dental oral surgery "
            "and corporate accounting in business management."
        )
        result = self.model.predict(title, body)

        approved_set = set(APPROVED_20_SCOPUS_CATEGORIES)
        for tag in result["predicted_tags"]:
            self.assertIn(tag, approved_set)
            # Ensure excluded 7 categories (e.g. VETE, DENT, BUSI, NURS) are never returned
            self.assertNotIn(tag, ["VETE", "DENT", "BUSI", "NURS", "MATH", "HEAL", "DECI"])

    def test_empty_input_handling(self):
        """Verify that empty or whitespace strings return empty predictions and set flags."""
        result_none = self.model.predict(None, None)
        self.assertEqual(result_none["predicted_tags"], [])
        self.assertTrue(result_none["flags"]["is_empty_input"])
        self.assertTrue(result_none["review_recommended"])

        result_empty = self.model.predict("   ", "   \n\t  ")
        self.assertEqual(result_empty["predicted_tags"], [])
        self.assertTrue(result_empty["flags"]["is_empty_input"])
        self.assertTrue(result_empty["review_recommended"])

    def test_short_content_review_flag(self):
        """Verify that very short articles (<50 words) set the short-content flag."""
        title = "Short Note on Deep Learning"
        body = "We tested a neural network algorithm on benchmark data."
        result = self.model.predict(title, body)

        self.assertTrue(result["flags"]["is_short_content"])
        self.assertTrue(result["review_recommended"])
        self.assertIn("COMP", result["predicted_tags"])

    def test_deterministic_scores_stability(self):
        """Verify that repeated predictions on the same text produce identical scores."""
        title = "Environmental Science and Renewable Energy in Climate Change Policy"
        body = (
            "We analyze solar photovoltaic systems, carbon footprint reduction, "
            "and urban sustainability regulations under government environmental policy."
        )

        run1 = self.model.predict(title, body)
        run2 = self.model.predict(title, body)

        self.assertEqual(run1["predicted_tags"], run2["predicted_tags"])
        self.assertEqual(run1["top_confidence"], run2["top_confidence"])
        self.assertEqual(run1["ranked_scores"], run2["ranked_scores"])
        self.assertEqual(run1["flags"], run2["flags"])

    def test_output_schema_structure(self):
        """Verify that the prediction output schema matches the required specification."""
        title = "Biomarkers in Cancer Medicine"
        body = "Analyzing patient tumors for genetic biomarker mutations in clinical oncology."
        result = self.model.predict(title, body)

        required_keys = [
            "predicted_tags",
            "ranked_scores",
            "top_confidence",
            "review_recommended",
            "flags",
            "matched_keywords",
            "model_name",
        ]
        for key in required_keys:
            self.assertIn(key, result)

        self.assertIsInstance(result["predicted_tags"], list)
        self.assertIsInstance(result["ranked_scores"], list)
        self.assertIsInstance(result["top_confidence"], float)
        self.assertIsInstance(result["review_recommended"], bool)
        self.assertIsInstance(result["flags"], dict)
        self.assertIn("is_low_confidence", result["flags"])
        self.assertIn("is_short_content", result["flags"])
        self.assertIn("is_empty_input", result["flags"])


if __name__ == "__main__":
    unittest.main()
