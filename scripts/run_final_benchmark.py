"""Benchmark execution script evaluating Model 1, Model 2, and Model 3 on test.csv.

Persevex AI/ML Internship - Automated Content Tagging for Blogs
Milestone 5: Final Three-Model Benchmark Evaluation.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluate_models import (
    compute_global_metrics,
    compute_per_category_metrics,
    evaluate_model_on_dataset,
    parse_ground_truth_labels,
)
from src.models.keyword_baseline import KeywordBaselineModel
from src.models.tfidf_ovr import TfidfOvRModel
from src.models.transformer_chunking import SentenceTransformerChunkerModel
from src.taxonomy.scopus_taxonomy import (
    APPROVED_20_SCOPUS_CATEGORIES,
    get_scopus_name,
)


def main() -> None:
    print("=" * 80, flush=True)
    print(" Persevex AI/ML Internship - Milestone 5: Final Three-Model Benchmark", flush=True)
    print(" Evaluating on Untouched Test Set (data/splits/test.csv)", flush=True)
    print("=" * 80, flush=True)

    test_csv_path = PROJECT_ROOT / "data" / "splits" / "test.csv"
    val_csv_path = PROJECT_ROOT / "data" / "splits" / "val.csv"
    tfidf_path = PROJECT_ROOT / "models_saved" / "tfidf_ovr_model.joblib"
    transformer_path = PROJECT_ROOT / "models_saved" / "transformer_chunking_model.joblib"
    cache_dir = PROJECT_ROOT / "artifacts" / "cache" / "embeddings"
    output_dir = PROJECT_ROOT / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_json_path = output_dir / "benchmark_results.json"

    print(f"\n[1/6] Loading Test Dataset: {test_csv_path}", flush=True)
    test_df = pd.read_csv(test_csv_path)
    val_df = pd.read_csv(val_csv_path)
    print(f"  Test samples:       {len(test_df):,} articles", flush=True)
    print(f"  Validation samples: {len(val_df):,} articles", flush=True)
    print(f"  Test columns:       {list(test_df.columns)}", flush=True)

    # Verify article IDs are identical and non-empty
    post_ids = list(test_df["post_id"])
    assert len(post_ids) == 300, f"Expected 300 test articles, found {len(post_ids)}"
    assert len(set(post_ids)) == 300, "Duplicate article IDs detected in test set!"
    print(f"  Verified 300 unique test article post_ids (ID 0: {post_ids[0]}, ID 299: {post_ids[-1]})", flush=True)

    # Inspect test split length distributions
    word_counts = (test_df["title"].fillna("") + " " + test_df["body"].fillna("")).apply(lambda x: len(x.split()))
    short_mask = word_counts < 3000
    print(f"  Word count stats in test split:", flush=True)
    print(f"    Mean words:   {word_counts.mean():.1f}", flush=True)
    print(f"    Median words: {word_counts.median():.0f}", flush=True)
    print(f"    Min words:    {word_counts.min():.0f}", flush=True)
    print(f"    Max words:    {word_counts.max():.0f}", flush=True)
    print(f"    Short articles (<3000 words): {int(short_mask.sum())} articles", flush=True)
    print(f"    Long articles (>=3000 words): {int((~short_mask).sum())} articles", flush=True)

    # 1. Model 1: Keyword Baseline
    print("\n[2/6] Initializing Model 1: Keyword Matching Baseline...", flush=True)
    model1 = KeywordBaselineModel()
    m1_size_bytes = 0  # In-code rule baseline
    print("  Model 1 ready (training-free rule matching).", flush=True)

    # 2. Model 2: TF-IDF + One-vs-Rest Logistic Regression
    print(f"\n[3/6] Loading Model 2 from: {tfidf_path}", flush=True)
    model2 = TfidfOvRModel.load(tfidf_path)
    m2_size_bytes = os.path.getsize(tfidf_path)
    print(f"  Model 2 loaded! Size: {m2_size_bytes:,} bytes ({m2_size_bytes / 1024 / 1024:.2f} MB)", flush=True)
    print(f"  Tuned thresholds loaded: {len(model2.thresholds)} categories", flush=True)

    # 3. Model 3: Sentence Transformers with Chunking
    print(f"\n[4/6] Loading Model 3 from: {transformer_path}", flush=True)
    model3 = SentenceTransformerChunkerModel.load(transformer_path, cache_dir=cache_dir)
    m3_size_bytes = os.path.getsize(transformer_path)
    print(f"  Model 3 loaded! Size: {m3_size_bytes:,} bytes ({m3_size_bytes / 1024:.1f} KB)", flush=True)
    print(f"  Tuned thresholds loaded: {len(model3.thresholds)} categories", flush=True)

    # Execute evaluations
    print("\n[5/6] Executing Untouched Test Set Evaluation...", flush=True)
    print("  Evaluating Model 1 (Keyword Baseline)...", flush=True)
    res_m1 = evaluate_model_on_dataset(
        model1, test_df, model_name="Model 1: Keyword Baseline", categories=APPROVED_20_SCOPUS_CATEGORIES
    )
    print("    Model 1 Evaluation Completed!", flush=True)

    print("  Evaluating Model 2 (TF-IDF + OvR Logistic Regression)...", flush=True)
    res_m2 = evaluate_model_on_dataset(
        model2, test_df, model_name="Model 2: TF-IDF + OvR Logistic Regression", categories=APPROVED_20_SCOPUS_CATEGORIES
    )
    print("    Model 2 Evaluation Completed!", flush=True)

    print("  Evaluating Model 3 (Sentence Transformers with Chunking)...", flush=True)
    print("  (Encoding 300 test articles through sliding-window chunker on CPU...)", flush=True)
    t3_start = time.time()
    res_m3 = evaluate_model_on_dataset(
        model3, test_df, model_name="Model 3: Sentence Transformers with Chunking", categories=APPROVED_20_SCOPUS_CATEGORIES
    )
    t3_elapsed = time.time() - t3_start
    print(f"    Model 3 Evaluation Completed in {t3_elapsed:.2f}s!", flush=True)

    # Compile benchmark results
    print("\n[6/6] Compiling and Structuring Benchmark Results...", flush=True)

    results_data = {
        "benchmark_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_article_count": len(test_df),
        "categories": APPROVED_20_SCOPUS_CATEGORIES,
        "models": {
            "Model 1: Keyword Baseline": {
                "artifact_size_bytes": m1_size_bytes,
                "global_metrics": res_m1["global_metrics"],
                "latency_stats": res_m1["latency_stats"],
                "review_stats": res_m1["review_stats"],
                "per_category": res_m1["per_category"].to_dict(orient="records"),
            },
            "Model 2: TF-IDF + OvR Logistic Regression": {
                "artifact_size_bytes": m2_size_bytes,
                "global_metrics": res_m2["global_metrics"],
                "latency_stats": res_m2["latency_stats"],
                "review_stats": res_m2["review_stats"],
                "per_category": res_m2["per_category"].to_dict(orient="records"),
            },
            "Model 3: Sentence Transformers with Chunking": {
                "artifact_size_bytes": m3_size_bytes,
                "global_metrics": res_m3["global_metrics"],
                "latency_stats": res_m3["latency_stats"],
                "review_stats": res_m3["review_stats"],
                "per_category": res_m3["per_category"].to_dict(orient="records"),
            },
        },
    }

    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)
    print(f"  Benchmark results saved to: {results_json_path}", flush=True)

    # Print Formatted Comparison Tables
    print("\n" + "=" * 95, flush=True)
    print(" FINAL THREE-MODEL BENCHMARK PERFORMANCE COMPARISON (TEST SET: N=300)", flush=True)
    print("=" * 95, flush=True)

    header = f"{'Evaluation Metric':<28} | {'Model 1 (Keyword)':<18} | {'Model 2 (TF-IDF)':<18} | {'Model 3 (Transformer)':<22}"
    print(header, flush=True)
    print("-" * 95, flush=True)

    gm1 = res_m1["global_metrics"]
    gm2 = res_m2["global_metrics"]
    gm3 = res_m3["global_metrics"]

    metric_rows = [
        ("Micro-F1 Score", gm1["micro_f1"], gm2["micro_f1"], gm3["micro_f1"]),
        ("Macro-F1 Score", gm1["macro_f1"], gm2["macro_f1"], gm3["macro_f1"]),
        ("Weighted-F1 Score", gm1["weighted_f1"], gm2["weighted_f1"], gm3["weighted_f1"]),
        ("Micro-Precision", gm1["micro_precision"], gm2["micro_precision"], gm3["micro_precision"]),
        ("Micro-Recall", gm1["micro_recall"], gm2["micro_recall"], gm3["micro_recall"]),
        ("Macro-Precision", gm1["macro_precision"], gm2["macro_precision"], gm3["macro_precision"]),
        ("Macro-Recall", gm1["macro_recall"], gm2["macro_recall"], gm3["macro_recall"]),
        ("Precision@3", gm1["precision_at_3"], gm2["precision_at_3"], gm3["precision_at_3"]),
        ("Recall@3", gm1["recall_at_3"], gm2["recall_at_3"], gm3["recall_at_3"]),
        ("Exact Match Subset Acc", gm1["exact_match_ratio"], gm2["exact_match_ratio"], gm3["exact_match_ratio"]),
        ("Hamming Loss (lower is better)", gm1["hamming_loss"], gm2["hamming_loss"], gm3["hamming_loss"]),
    ]

    for name, v1, v2, v3 in metric_rows:
        print(f"{name:<28} | {v1:<18.4f} | {v2:<18.4f} | {v3:<22.4f}", flush=True)

    print("\n" + "=" * 95, flush=True)
    print(" OPERATIONAL & LATENCY COMPARISON", flush=True)
    print("=" * 95, flush=True)

    lat1 = res_m1["latency_stats"]
    lat2 = res_m2["latency_stats"]
    lat3 = res_m3["latency_stats"]

    rev1 = res_m1["review_stats"]
    rev2 = res_m2["review_stats"]
    rev3 = res_m3["review_stats"]

    op_header = f"{'Operational Metric':<28} | {'Model 1 (Keyword)':<18} | {'Model 2 (TF-IDF)':<18} | {'Model 3 (Transformer)':<22}"
    print(op_header, flush=True)
    print("-" * 95, flush=True)

    print(f"{'Model Artifact Size':<28} | {'0 KB (in-code)':<18} | {f'{m2_size_bytes/1024/1024:.2f} MB':<18} | {f'{m3_size_bytes/1024:.1f} KB':<22}", flush=True)
    print(f"{'Median Latency (ms)':<28} | {lat1['median_ms']:<18.2f} | {lat2['median_ms']:<18.2f} | {lat3['median_ms']:<22.2f}", flush=True)
    print(f"{'Mean Latency (ms)':<28} | {lat1['mean_ms']:<18.2f} | {lat2['mean_ms']:<18.2f} | {lat3['mean_ms']:<22.2f}", flush=True)
    print(f"{'P95 Latency (ms)':<28} | {lat1['p95_ms']:<18.2f} | {lat2['p95_ms']:<18.2f} | {lat3['p95_ms']:<22.2f}", flush=True)
    print(f"{'Short Article Latency (ms)':<28} | {lat1['short_article_mean_ms']:<18.2f} | {lat2['short_article_mean_ms']:<18.2f} | {lat3['short_article_mean_ms']:<22.2f}", flush=True)
    print(f"{'Long Article Latency (ms)':<28} | {lat1['long_article_mean_ms']:<18.2f} | {lat2['long_article_mean_ms']:<18.2f} | {lat3['long_article_mean_ms']:<22.2f}", flush=True)
    r1_count = f"{rev1['review_recommended_count']} / 300"
    r2_count = f"{rev2['review_recommended_count']} / 300"
    r3_count = f"{rev3['review_recommended_count']} / 300"
    r1_pct = f"{rev1['review_recommended_pct']:.1f}%"
    r2_pct = f"{rev2['review_recommended_pct']:.1f}%"
    r3_pct = f"{rev3['review_recommended_pct']:.1f}%"

    print(f"{'Review Flagged Articles':<28} | {r1_count:<18} | {r2_count:<18} | {r3_count:<22}", flush=True)
    print(f"{'Review Flagged Rate (%)':<28} | {r1_pct:<18} | {r2_pct:<18} | {r3_pct:<22}", flush=True)

    print("\n" + "=" * 95, flush=True)
    print(" PER-CATEGORY F1-SCORE BREAKDOWN ACROSS ALL 20 SCOPUS CATEGORIES", flush=True)
    print("=" * 95, flush=True)
    print(f"{'Code':<6} {'Subject Area Name':<35} {'Support':<8} {'Model 1 F1':<12} {'Model 2 F1':<12} {'Model 3 F1':<12}", flush=True)
    print("-" * 95, flush=True)

    df_cat1 = res_m1["per_category"].set_index("category")
    df_cat2 = res_m2["per_category"].set_index("category")
    df_cat3 = res_m3["per_category"].set_index("category")

    for cat in APPROVED_20_SCOPUS_CATEGORIES:
        name = get_scopus_name(cat)[:33]
        supp = df_cat1.loc[cat, "support"]
        f1_1 = df_cat1.loc[cat, "f1"]
        f1_2 = df_cat2.loc[cat, "f1"]
        f1_3 = df_cat3.loc[cat, "f1"]
        print(f"{cat:<6} {name:<35} {supp:<8} {f1_1:<12.4f} {f1_2:<12.4f} {f1_3:<12.4f}", flush=True)
    print("-" * 95, flush=True)

    print("\n" + "=" * 95, flush=True)
    print(" BENCHMARK EXECUTION COMPLETED SUCCESSFULLY", flush=True)
    print("=" * 95, flush=True)


if __name__ == "__main__":
    main()
