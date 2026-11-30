"""Evaluation module for multi-label content tagging models.

Persevex AI/ML Internship - Automated Content Tagging for Blogs
Milestone 5: Final Three-Model Benchmark Evaluation on Untouched Test Set.

Computes:
- Global multi-label metrics: Micro-F1, Macro-F1, Weighted-F1, Precision, Recall,
  Precision@3, Recall@3, Exact Match Subset Accuracy, Hamming Loss.
- Per-category metrics: TP, FP, FN, Precision, Recall, F1, Support.
- Operational metrics: Median latency, P95 latency, Mean latency, Artifact size,
  Review recommendation rate.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)

from src.taxonomy.scopus_taxonomy import (
    APPROVED_20_SCOPUS_CATEGORIES,
    get_scopus_name,
)


def parse_ground_truth_labels(
    series: pd.Series, categories: list[str] = APPROVED_20_SCOPUS_CATEGORIES
) -> tuple[np.ndarray, list[set[str]]]:
    """Parse serialized target labels into binary indicator matrix and sets of labels.

    Parameters
    ----------
    series : pd.Series
        Pandas Series containing serialized JSON lists or list objects of target labels.
    categories : list[str]
        The approved target category taxonomy (ordered).

    Returns
    -------
    tuple[np.ndarray, list[set[str]]]
        Binary matrix Y of shape (N, len(categories)) and list of ground truth label sets.
    """
    n_samples = len(series)
    n_classes = len(categories)
    Y = np.zeros((n_samples, n_classes), dtype=int)
    truth_sets: list[set[str]] = []

    for idx, val in enumerate(series):
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
            except Exception:
                parsed = [val]
        elif isinstance(val, (list, set, tuple)):
            parsed = list(val)
        else:
            parsed = []

        valid_set = set()
        for label in parsed:
            clean_label = str(label).strip().upper()
            if clean_label in categories:
                valid_set.add(clean_label)
                col_idx = categories.index(clean_label)
                Y[idx, col_idx] = 1

        truth_sets.append(valid_set)

    return Y, truth_sets


def compute_precision_recall_at_k(
    truth_sets: list[set[str]],
    ranked_predictions: list[list[str]],
    k: int = 3,
) -> tuple[float, float, list[float], list[float]]:
    """Compute Precision@K and Recall@K based on the top-K ranked model suggestions.

    Definitions:
    For document i:
      Let Y_true_i be the set of ground-truth categories.
      Let Y_pred_k_i be the top-k ranked category suggestions from the model.
      
      Precision@K_i = |Y_true_i ∩ Y_pred_k_i| / k
      Recall@K_i    = |Y_true_i ∩ Y_pred_k_i| / |Y_true_i|  (0.0 if |Y_true_i| == 0)

    The corpus-level Precision@K and Recall@K are the arithmetic means across all N documents.

    Parameters
    ----------
    truth_sets : list[set[str]]
        List of ground truth label sets per article.
    ranked_predictions : list[list[str]]
        List of ranked predicted tags per article (ordered by model confidence).
    k : int
        Top-k cutoff (default: 3).

    Returns
    -------
    tuple[float, float, list[float], list[float]]
        Mean Precision@K, Mean Recall@K, per-doc Precision@K list, per-doc Recall@K list.
    """
    precisions: list[float] = []
    recalls: list[float] = []

    for true_set, pred_list in zip(truth_sets, ranked_predictions):
        top_k = pred_list[:k]
        hits = len(set(top_k) & true_set)

        p_at_k = hits / float(k)
        r_at_k = (hits / float(len(true_set))) if len(true_set) > 0 else 0.0

        precisions.append(p_at_k)
        recalls.append(r_at_k)

    mean_p = float(np.mean(precisions)) if precisions else 0.0
    mean_r = float(np.mean(recalls)) if recalls else 0.0

    return mean_p, mean_r, precisions, recalls


def compute_global_metrics(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    truth_sets: list[set[str]],
    ranked_predictions: list[list[str]],
    k: int = 3,
) -> dict[str, float]:
    """Compute comprehensive multi-label evaluation metrics.

    Parameters
    ----------
    Y_true : np.ndarray
        Ground truth binary matrix (N, num_classes).
    Y_pred : np.ndarray
        Predicted binary matrix (N, num_classes).
    truth_sets : list[set[str]]
        Ground truth label sets.
    ranked_predictions : list[list[str]]
        Ranked predicted label lists.
    k : int
        Cutoff for Precision@K and Recall@K.

    Returns
    -------
    dict[str, float]
        Dictionary of calculated evaluation metrics.
    """
    p_at_k, r_at_k, _, _ = compute_precision_recall_at_k(truth_sets, ranked_predictions, k=k)

    metrics = {
        "micro_f1": float(f1_score(Y_true, Y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(Y_true, Y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(Y_true, Y_pred, average="weighted", zero_division=0)),
        "micro_precision": float(precision_score(Y_true, Y_pred, average="micro", zero_division=0)),
        "macro_precision": float(precision_score(Y_true, Y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(Y_true, Y_pred, average="weighted", zero_division=0)),
        "micro_recall": float(recall_score(Y_true, Y_pred, average="micro", zero_division=0)),
        "macro_recall": float(recall_score(Y_true, Y_pred, average="macro", zero_division=0)),
        "weighted_recall": float(recall_score(Y_true, Y_pred, average="weighted", zero_division=0)),
        f"precision_at_{k}": p_at_k,
        f"recall_at_{k}": r_at_k,
        "exact_match_ratio": float(accuracy_score(Y_true, Y_pred)),
        "hamming_loss": float(hamming_loss(Y_true, Y_pred)),
    }
    return metrics


def compute_per_category_metrics(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    categories: list[str] = APPROVED_20_SCOPUS_CATEGORIES,
) -> pd.DataFrame:
    """Compute per-category confusion statistics and metrics.

    Parameters
    ----------
    Y_true : np.ndarray
        Ground truth binary matrix of shape (N, len(categories)).
    Y_pred : np.ndarray
        Predicted binary matrix of shape (N, len(categories)).
    categories : list[str]
        Ordered category codes.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: code, name, support, tp, fp, fn, precision, recall, f1.
    """
    rows = []
    for j, cat in enumerate(categories):
        y_t = Y_true[:, j]
        y_p = Y_pred[:, j]

        tp = int(np.sum((y_t == 1) & (y_p == 1)))
        fp = int(np.sum((y_t == 0) & (y_p == 1)))
        fn = int(np.sum((y_t == 1) & (y_p == 0)))
        support = int(np.sum(y_t == 1))

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        rows.append(
            {
                "category": cat,
                "name": get_scopus_name(cat),
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )

    df_cat = pd.DataFrame(rows)
    return df_cat


def evaluate_model_on_dataset(
    model: Any,
    test_df: pd.DataFrame,
    model_name: str,
    categories: list[str] = APPROVED_20_SCOPUS_CATEGORIES,
    k: int = 3,
) -> dict[str, Any]:
    """Execute complete evaluation of a model on the test dataset.

    Parameters
    ----------
    model : Any
        Fitted model instance with predict() method.
    test_df : pd.DataFrame
        Test split DataFrame.
    model_name : str
        Display identifier for the model.
    categories : list[str]
        Ordered list of approved categories.
    k : int
        Cutoff for Precision@K and Recall@K.

    Returns
    -------
    dict[str, Any]
        Dictionary with all evaluation results, timings, flags, and per-category stats.
    """
    n_samples = len(test_df)
    Y_true, truth_sets = parse_ground_truth_labels(test_df["target_labels"], categories=categories)
    Y_pred = np.zeros((n_samples, len(categories)), dtype=int)

    ranked_predictions: list[list[str]] = []
    latencies: list[float] = []
    short_latencies: list[float] = []
    long_latencies: list[float] = []
    review_flags: list[bool] = []
    low_confidence_flags: list[bool] = []
    short_content_flags: list[bool] = []
    empty_input_flags: list[bool] = []

    for i, (_, row) in enumerate(test_df.iterrows()):
        title = row.get("title", "")
        body = row.get("body", "")
        word_count = len(str(title).split()) + len(str(body).split())

        t0 = time.perf_counter()
        pred = model.predict(title, body)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        latencies.append(latency_ms)
        if word_count < 3000:
            short_latencies.append(latency_ms)
        else:
            long_latencies.append(latency_ms)

        # Predicted tags that passed thresholds
        pred_tags = pred.get("predicted_tags", [])
        for tag in pred_tags:
            clean_tag = str(tag).strip().upper()
            if clean_tag in categories:
                Y_pred[i, categories.index(clean_tag)] = 1

        # Ranked list of suggestions (for Precision@K / Recall@K)
        # Uses ranked_scores if present, else fallback to predicted_tags
        ranked_scores = pred.get("ranked_scores", [])
        if ranked_scores:
            ranked_tags = [item["tag"] for item in ranked_scores if item["tag"] in categories]
        else:
            ranked_tags = [t for t in pred_tags if t in categories]
        ranked_predictions.append(ranked_tags)

        # Operational flags
        flags = pred.get("flags", {})
        review_flags.append(bool(pred.get("review_recommended", False)))
        low_confidence_flags.append(bool(flags.get("is_low_confidence", False)))
        short_content_flags.append(bool(flags.get("is_short_content", False)))
        empty_input_flags.append(bool(flags.get("is_empty_input", False)))

    # Compute global metrics
    global_metrics = compute_global_metrics(
        Y_true, Y_pred, truth_sets, ranked_predictions, k=k
    )

    # Compute per-category metrics
    category_df = compute_per_category_metrics(Y_true, Y_pred, categories=categories)

    # Latency statistics
    lat_arr = np.array(latencies)
    latency_stats = {
        "mean_ms": round(float(np.mean(lat_arr)), 2),
        "median_ms": round(float(np.median(lat_arr)), 2),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "min_ms": round(float(np.min(lat_arr)), 2),
        "max_ms": round(float(np.max(lat_arr)), 2),
        "short_article_mean_ms": round(float(np.mean(short_latencies)), 2) if short_latencies else 0.0,
        "short_article_median_ms": round(float(np.median(short_latencies)), 2) if short_latencies else 0.0,
        "long_article_mean_ms": round(float(np.mean(long_latencies)), 2) if long_latencies else 0.0,
        "long_article_median_ms": round(float(np.median(long_latencies)), 2) if long_latencies else 0.0,
    }

    # Review coverage statistics
    review_stats = {
        "review_recommended_count": int(sum(review_flags)),
        "review_recommended_pct": round(float(sum(review_flags) / n_samples * 100), 2),
        "low_confidence_count": int(sum(low_confidence_flags)),
        "short_content_count": int(sum(short_content_flags)),
        "empty_input_count": int(sum(empty_input_flags)),
    }

    return {
        "model_name": model_name,
        "n_samples": n_samples,
        "global_metrics": global_metrics,
        "per_category": category_df,
        "latency_stats": latency_stats,
        "review_stats": review_stats,
        "Y_pred": Y_pred,
        "Y_true": Y_true,
    }
