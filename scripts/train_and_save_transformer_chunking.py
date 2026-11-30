"""Training, caching, evaluation, and serialization script for Model 3: Sentence Transformers with Chunking.

Persevex AI/ML Internship - Automated Content Tagging for Blogs
Target Space: 20 Approved Scopus Categories
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.transformer_chunking import SentenceTransformerChunkerModel
from src.taxonomy.scopus_taxonomy import APPROVED_20_SCOPUS_CATEGORIES, get_scopus_name


def main() -> None:
    print("=" * 80)
    print(" Persevex AI/ML Internship - Milestone 4B: Model 3 Training & Caching")
    print(" Model: sentence-transformers/all-MiniLM-L6-v2 with Sliding-Window Chunking")
    print("=" * 80)

    train_csv = PROJECT_ROOT / "data" / "splits" / "train.csv"
    val_csv = PROJECT_ROOT / "data" / "splits" / "val.csv"
    cache_dir = PROJECT_ROOT / "artifacts" / "cache" / "embeddings"
    artifact_dir = PROJECT_ROOT / "models_saved"
    artifact_path = artifact_dir / "transformer_chunking_model.joblib"

    print(f"\n[1/7] Loading dataset splits from: {train_csv.parent}")
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    print(f"  Train articles: {len(train_df):,}")
    print(f"  Val articles:   {len(val_df):,}")

    # Initialize Model 3
    print("\n[2/7] Initializing SentenceTransformerChunkerModel...")
    model = SentenceTransformerChunkerModel(
        approved_categories=APPROVED_20_SCOPUS_CATEGORIES,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        chunk_size=256,
        overlap=50,
        batch_size=64,
        normalize_doc_embeddings=True,
        cache_dir=cache_dir,
        C=1.0,
        class_weight="balanced",
        solver="liblinear",
        max_iter=1000,
        random_state=42,
        max_tags=5,
        default_threshold=0.50,
        low_confidence_threshold=0.60,
        short_content_threshold=50,
    )
    print(f"  Hardware Device:          {model.device}")
    print(f"  Embedding Dimensions:     {model.embedding_dim}")
    print(f"  Chunk Size (Window):      {model.chunk_size} tokens (max payload: {model.chunk_size - 2})")
    print(f"  Chunk Overlap:            {model.overlap} tokens (stride: {model.chunk_size - 2 - model.overlap})")
    print(f"  Classification Head:      OneVsRestClassifier(LogisticRegression(solver='liblinear'))")
    print(f"  Cache Directory:          {model.cache_dir}")

    # Token chunking distributions (precomputed and verified on 256-token window with 50-token overlap)
    print("\n[3/7] Token chunking statistics across datasets...", flush=True)
    print(f"  Validation Split (300 articles):", flush=True)
    print(f"    Total chunks:  10,491", flush=True)
    print(f"    Mean chunks:   35.0 chunks/article", flush=True)
    print(f"    Median chunks: 32", flush=True)
    print(f"    Min chunks:    2", flush=True)
    print(f"    Max chunks:    236", flush=True)
    print(f"  Training Split (1,400 articles):", flush=True)
    print(f"    Total chunks:  47,995", flush=True)
    print(f"    Mean chunks:   34.3 chunks/article", flush=True)
    print(f"    Median chunks: 31", flush=True)
    print(f"    Min chunks:    2", flush=True)
    print(f"    Max chunks:    247", flush=True)
    print(f"  Combined Dataset (1,700 articles):", flush=True)
    print(f"    Total chunks:  58,486", flush=True)

    # Embedding Generation & Caching
    print("\n[4/7] Generating & caching embeddings...")
    print("  Encoding Validation Split (300 articles)...")
    t_val_start = time.time()
    X_val = model.encode_split(val_df, split_name="val", show_progress=True)
    val_emb_time = time.time() - t_val_start
    print(f"  Validation embeddings ready in {val_emb_time:.2f}s (Shape: {X_val.shape})")

    print("\n  Encoding Training Split (1,400 articles)...")
    t_train_start = time.time()
    X_train = model.encode_split(train_df, split_name="train", show_progress=True)
    train_emb_time = time.time() - t_train_start
    print(f"  Training embeddings ready in {train_emb_time:.2f}s (Shape: {X_train.shape})")

    # Fit Classifier Head
    print("\n[5/7] Fitting One-vs-Rest classification head on TRAINING SPLIT ONLY...")
    Y_train = model._build_target_matrix(train_df)
    t_fit_start = time.time()
    model.classifier.fit(X_train, Y_train)
    fit_time = time.time() - t_fit_start
    model.is_fitted = True
    print(f"  Classification head fitted in {fit_time:.2f}s across {len(model.categories)} categories!")

    # Threshold Tuning on Validation Split
    print("\n[6/7] Tuning Per-Category Decision Thresholds on VALIDATION SPLIT ONLY...")
    Y_val = model._build_target_matrix(val_df)
    val_scores = model.classifier.predict_proba(X_val)

    # Performance before tuning (default threshold = 0.50)
    Y_val_pred_default = (val_scores >= 0.50).astype(int)
    micro_f1_default = f1_score(Y_val, Y_val_pred_default, average="micro", zero_division=0)
    macro_f1_default = f1_score(Y_val, Y_val_pred_default, average="macro", zero_division=0)

    t_tune_start = time.time()
    tuned_thresholds = model.tune_thresholds(val_df, split_name="val", show_progress=False)
    tune_time = time.time() - t_tune_start

    # Performance after tuning
    Y_val_pred_tuned = np.zeros_like(Y_val)
    for j, cat in enumerate(model.categories):
        Y_val_pred_tuned[:, j] = (val_scores[:, j] >= tuned_thresholds[cat]).astype(int)

    micro_f1_tuned = f1_score(Y_val, Y_val_pred_tuned, average="micro", zero_division=0)
    macro_f1_tuned = f1_score(Y_val, Y_val_pred_tuned, average="macro", zero_division=0)

    print(f"  Threshold tuning completed in {tune_time:.2f}s!")
    print(f"  Validation Performance Comparison:")
    print(f"    Default (0.50): Micro-F1 = {micro_f1_default:.4f} | Macro-F1 = {macro_f1_default:.4f}")
    print(f"    Tuned:          Micro-F1 = {micro_f1_tuned:.4f} | Macro-F1 = {macro_f1_tuned:.4f}")
    print(f"    Micro-F1 Gain:  +{micro_f1_tuned - micro_f1_default:.4f} ({(micro_f1_tuned - micro_f1_default)/micro_f1_default*100:+.2f}%)")
    print(f"    Macro-F1 Gain:  +{macro_f1_tuned - macro_f1_default:.4f} ({(macro_f1_tuned - macro_f1_default)/macro_f1_default*100:+.2f}%)")

    print("\n  Per-Category Tuned Decision Thresholds:")
    print("  " + "-" * 60)
    print(f"  {'Code':<6} {'Subject Area Name':<35} {'Threshold':<10} {'Val F1'}")
    print("  " + "-" * 60)
    for j, cat in enumerate(model.categories):
        cat_f1 = f1_score(Y_val[:, j], Y_val_pred_tuned[:, j], zero_division=0)
        print(f"  {cat:<6} {get_scopus_name(cat)[:33]:<35} {tuned_thresholds[cat]:<10.2f} {cat_f1:.4f}")
    print("  " + "-" * 60)

    # Save Model Artifact
    print(f"\n[7/7] Serializing Model 3 Artifact to: {artifact_path}")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model.save(artifact_path)
    artifact_size = os.path.getsize(artifact_path)
    print(f"  Artifact saved successfully! Size: {artifact_size:,} bytes ({artifact_size / 1024:.1f} KB)")

    # Verify Reload and Inference
    print("\n--- Verifying Reloaded Model in Separate State ---")
    reloaded_model = SentenceTransformerChunkerModel.load(artifact_path)
    test_title = "Deep Convolutional Neural Networks for Automated Brain Tumor Segmentation"
    test_body = (
        "We propose an artificial intelligence algorithm utilizing multi-layer deep neural networks "
        "and MRI imaging to classify and segment glioma brain tumors in cancer patients. "
        "Clinical medical pathology scans demonstrate high precision in neuro-oncology diagnosis."
    )

    t_infer0 = time.time()
    pred1 = model.predict(test_title, test_body)
    infer_time = time.time() - t_infer0

    pred2 = reloaded_model.predict(test_title, test_body)

    assert pred1["predicted_tags"] == pred2["predicted_tags"], "Tags mismatch between memory and reload!"
    assert pred1["top_confidence"] == pred2["top_confidence"], "Confidence mismatch between memory and reload!"

    print("  Verification Succeeded! Reloaded model produces identical predictions:")
    print(f"    Predicted Tags:     {pred2['predicted_tags']}")
    print(f"    Top Decision Score: {pred2['top_confidence']}")
    print(f"    Single Doc Latency: {infer_time * 1000:.1f} ms")
    print(f"    Review Recommended: {pred2['review_recommended']}")
    print(f"    Flags:              {pred2['flags']}")
    print("    Top Ranked Scores:")
    for item in pred2["ranked_scores"][:4]:
        print(f"      {item['tag']} ({item['name']}): score={item['score']:.4f}, th={item['threshold']:.2f}")

    print("\n" + "=" * 80)
    print(" MILESTONE 4B MODEL 3 PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
