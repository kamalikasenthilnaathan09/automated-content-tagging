"""Unit test suite for iterative multi-label stratification and split integrity."""

import unittest
import numpy as np
import pandas as pd
from src.data.create_splits import iterative_multilabel_split


class TestCreateSplits(unittest.TestCase):
    """Test suite for iterative multi-label stratification algorithm."""

    def test_split_proportions_and_sizes(self):
        """Verify exact partition sizes (70%, 15%, 15%) on synthetic multi-label data."""
        np.random.seed(42)
        n_samples = 1000
        n_labels = 10
        # Synthetic binary matrix
        Y = (np.random.rand(n_samples, n_labels) < 0.2).astype(int)

        splits = iterative_multilabel_split(Y, split_ratios=(0.70, 0.15, 0.15), seed=42)
        train_idx, val_idx, test_idx = splits

        self.assertEqual(len(train_idx), 700)
        self.assertEqual(len(val_idx), 150)
        self.assertEqual(len(test_idx), 150)
        self.assertEqual(len(train_idx) + len(val_idx) + len(test_idx), n_samples)

        # Ensure no overlapping indices
        all_indices = set(train_idx) | set(val_idx) | set(test_idx)
        self.assertEqual(len(all_indices), n_samples)
        self.assertEqual(len(set(train_idx) & set(val_idx)), 0)
        self.assertEqual(len(set(train_idx) & set(test_idx)), 0)
        self.assertEqual(len(set(val_idx) & set(test_idx)), 0)

    def test_stratification_balance(self):
        """Verify that label marginals are close to target ratios across all splits."""
        np.random.seed(42)
        n_samples = 500
        n_labels = 5
        Y = (np.random.rand(n_samples, n_labels) < 0.25).astype(int)

        train_idx, val_idx, test_idx = iterative_multilabel_split(
            Y, split_ratios=(0.70, 0.15, 0.15), seed=42
        )

        for j in range(n_labels):
            total = Y[:, j].sum()
            if total >= 20:
                tr_pct = Y[train_idx, j].sum() / total
                va_pct = Y[val_idx, j].sum() / total
                te_pct = Y[test_idx, j].sum() / total

                # Check ratios are within reasonable bounds around target
                self.assertAlmostEqual(tr_pct, 0.70, delta=0.08)
                self.assertAlmostEqual(va_pct, 0.15, delta=0.08)
                self.assertAlmostEqual(te_pct, 0.15, delta=0.08)


if __name__ == "__main__":
    unittest.main()
