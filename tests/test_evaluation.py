"""Unit test suite for evaluation metrics module.

Persevex AI/ML Internship - Automated Content Tagging for Blogs
Milestone 5: Benchmark Evaluation Tests.
"""

from __future__ import annotations

import json
import unittest
import numpy as np
import pandas as pd

from src.evaluation.evaluate_models import (
    compute_global_metrics,
    compute_per_category_metrics,
    compute_precision_recall_at_k,
    evaluate_model_on_dataset,
    parse_ground_truth_labels,
)
from src.taxonomy.scopus_taxonomy import APPROVED_20_SCOPUS_CATEGORIES


class DummyModel:
    """Mock model with predictable outputs for evaluation testing."""

    def __init__(self, fixed_tags: list[str]) -> None:
        self.fixed_tags = fixed_tags

    def predict(self, title: str | None, body: str | None) -> dict[str, Any]:
        return {
            "predicted_tags": self.fixed_tags,
            "ranked_scores": [
                {"tag": tag, "name": tag, "score": 0.85, "threshold": 0.50}
                for tag in self.fixed_tags
            ],
            "top_confidence": 0.85,
            "review_recommended": False,
            "flags": {
                "is_low_confidence": False,
                "is_short_content": False,
                "is_empty_input": False,
            },
            "all_scores": {cat: 0.1 for cat in APPROVED_20_SCOPUS_CATEGORIES},
            "model_name": "DummyModel",
        }


class TestEvaluationMetrics(unittest.TestCase):
    """Test suite verifying multi-label metric calculations and edge cases."""

    def test_parse_ground_truth_labels(self) -> None:
        """Verify ground truth label parsing into binary matrix and label sets."""
        cats = ["BIOC", "MEDI", "COMP"]
        series = pd.Series([
            json.dumps(["BIOC", "MEDI"]),
            json.dumps(["COMP", "UNKNOWN_LABEL"]),
            json.dumps([]),
            ["MEDI"],
        ])
        Y, truth_sets = parse_ground_truth_labels(series, categories=cats)

        self.assertEqual(Y.shape, (4, 3))
        # Doc 0: BIOC (col 0) + MEDI (col 1)
        np.testing.assert_array_equal(Y[0], [1, 1, 0])
        self.assertEqual(truth_sets[0], {"BIOC", "MEDI"})

        # Doc 1: COMP (col 2), UNKNOWN ignored
        np.testing.assert_array_equal(Y[1], [0, 0, 1])
        self.assertEqual(truth_sets[1], {"COMP"})

        # Doc 2: empty
        np.testing.assert_array_equal(Y[2], [0, 0, 0])
        self.assertEqual(truth_sets[2], set())

        # Doc 3: list ['MEDI']
        np.testing.assert_array_equal(Y[3], [0, 1, 0])
        self.assertEqual(truth_sets[3], {"MEDI"})

    def test_precision_recall_at_k(self) -> None:
        """Verify exact mathematical calculation of Precision@K and Recall@K."""
        truth_sets = [
            {"BIOC", "MEDI"},          # Doc 0: 2 true
            {"COMP", "MEDI", "BIOC"},  # Doc 1: 3 true
            {"ENVI"},                  # Doc 2: 1 true
        ]
        # Top 3 ranked predictions
        ranked_preds = [
            ["BIOC", "COMP", "NEUR"],  # Doc 0: hit = BIOC (1/3 precision, 1/2 recall)
            ["BIOC", "MEDI", "COMP"],  # Doc 1: hits = BIOC, MEDI, COMP (3/3 precision, 3/3 recall)
            ["ENVI", "ARTS", "ECON"],  # Doc 2: hit = ENVI (1/3 precision, 1/1 recall)
        ]

        mean_p, mean_r, p_list, r_list = compute_precision_recall_at_k(
            truth_sets, ranked_preds, k=3
        )

        # Doc 0: P@3 = 1/3, R@3 = 1/2 = 0.5
        self.assertAlmostEqual(p_list[0], 1.0 / 3.0, places=4)
        self.assertAlmostEqual(r_list[0], 0.5, places=4)

        # Doc 1: P@3 = 3/3 = 1.0, R@3 = 3/3 = 1.0
        self.assertAlmostEqual(p_list[1], 1.0, places=4)
        self.assertAlmostEqual(r_list[1], 1.0, places=4)

        # Doc 2: P@3 = 1/3, R@3 = 1/1 = 1.0
        self.assertAlmostEqual(p_list[2], 1.0 / 3.0, places=4)
        self.assertAlmostEqual(r_list[2], 1.0, places=4)

        # Means: P@3 = (1/3 + 1 + 1/3)/3 = 5/9 ~= 0.5556
        # R@3 = (0.5 + 1.0 + 1.0)/3 = 2.5/3 ~= 0.8333
        self.assertAlmostEqual(mean_p, 5.0 / 9.0, places=4)
        self.assertAlmostEqual(mean_r, 2.5 / 3.0, places=4)

    def test_compute_global_metrics(self) -> None:
        """Verify global multi-label metrics (Micro-F1, Macro-F1, Subset Accuracy, Hamming Loss)."""
        # 2 samples, 2 categories
        Y_true = np.array([
            [1, 0],
            [1, 1],
        ])
        Y_pred = np.array([
            [1, 0],
            [1, 0],  # missed category 1
        ])
        truth_sets = [{"CAT0"}, {"CAT0", "CAT1"}]
        ranked_preds = [["CAT0"], ["CAT0"]]

        metrics = compute_global_metrics(
            Y_true, Y_pred, truth_sets, ranked_preds, k=3
        )

        # TP=2, FP=0, FN=1 -> Micro P = 2/2=1.0, Micro R = 2/3=0.6667
        # Micro F1 = 2 * 1.0 * (2/3) / (1 + 2/3) = (4/3) / (5/3) = 0.8
        self.assertAlmostEqual(metrics["micro_f1"], 0.8, places=4)
        self.assertAlmostEqual(metrics["micro_precision"], 1.0, places=4)
        self.assertAlmostEqual(metrics["micro_recall"], 2.0 / 3.0, places=4)

        # Exact match ratio: 1 out of 2 samples exactly matched -> 0.5
        self.assertAlmostEqual(metrics["exact_match_ratio"], 0.5, places=4)

        # Hamming loss: 1 error out of 4 total label predictions -> 0.25
        self.assertAlmostEqual(metrics["hamming_loss"], 0.25, places=4)

    def test_compute_per_category_metrics(self) -> None:
        """Verify calculation of TP, FP, FN, Precision, Recall, and F1 per category."""
        cats = ["BIOC", "MEDI"]
        Y_true = np.array([
            [1, 1],
            [1, 0],
            [0, 1],
        ])
        Y_pred = np.array([
            [1, 0],  # Cat 0: TP. Cat 1: FN.
            [0, 0],  # Cat 0: FN. Cat 1: TN.
            [1, 1],  # Cat 0: FP. Cat 1: TP.
        ])

        df = compute_per_category_metrics(Y_true, Y_pred, categories=cats)
        self.assertEqual(len(df), 2)

        # BIOC (index 0): TP=1, FP=1, FN=1. Support=2. Prec=0.5, Rec=0.5, F1=0.5
        row_bioc = df[df["category"] == "BIOC"].iloc[0]
        self.assertEqual(row_bioc["tp"], 1)
        self.assertEqual(row_bioc["fp"], 1)
        self.assertEqual(row_bioc["fn"], 1)
        self.assertEqual(row_bioc["support"], 2)
        self.assertAlmostEqual(row_bioc["f1"], 0.5, places=4)

        # MEDI (index 1): TP=1, FP=0, FN=1. Support=2. Prec=1.0, Rec=0.5, F1=0.6667
        row_medi = df[df["category"] == "MEDI"].iloc[0]
        self.assertEqual(row_medi["tp"], 1)
        self.assertEqual(row_medi["fp"], 0)
        self.assertEqual(row_medi["fn"], 1)
        self.assertEqual(row_medi["support"], 2)
        self.assertAlmostEqual(row_medi["precision"], 1.0, places=4)
        self.assertAlmostEqual(row_medi["recall"], 0.5, places=4)

    def test_evaluate_model_on_dataset(self) -> None:
        """Verify end-to-end model evaluation with latency and operational statistics."""
        test_df = pd.DataFrame([
            {"post_id": "P1", "title": "DNA and Genetics", "body": "Enzyme kinetics PCR.", "target_labels": json.dumps(["BIOC"])},
            {"post_id": "P2", "title": "Oncology Medicine", "body": "Cancer hospital clinical.", "target_labels": json.dumps(["MEDI"])},
        ])
        dummy = DummyModel(fixed_tags=["BIOC"])

        res = evaluate_model_on_dataset(
            model=dummy,
            test_df=test_df,
            model_name="TestDummy",
            categories=APPROVED_20_SCOPUS_CATEGORIES,
            k=3,
        )

        self.assertEqual(res["n_samples"], 2)
        self.assertIn("micro_f1", res["global_metrics"])
        self.assertIn("median_ms", res["latency_stats"])
        self.assertIn("review_recommended_pct", res["review_stats"])
        self.assertEqual(len(res["per_category"]), 20)


if __name__ == "__main__":
    unittest.main()
