"""Model 3: Sentence Transformers with Sliding-Window Token Chunking for Multi-Label Tagging.

This module implements Model 3 of the Persevex AI/ML comparative benchmark:
- Feature extraction: Pretrained sentence-transformers/all-MiniLM-L6-v2 (frozen backbone).
- Token chunking: Sliding-window chunker (256-token window, 50-token overlap) accounting
  for model special tokens ([CLS], [SEP]).
- Aggregation: Mean pooling across chunk vectors to construct a 384-dimensional document embedding.
- Caching: Multi-tier embedding caching (individual document hash and split-level .npz caches).
- Classification: OneVsRestClassifier with LogisticRegression(solver='liblinear', class_weight='balanced').
- Target space: 20 approved Scopus Subject Area categories.
- Threshold tuning: Per-category F1 threshold optimization on validation data only.
- Output schema: Standardized schema strictly compatible with Model 1 and Model 2.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier

from src.taxonomy.scopus_taxonomy import (
    APPROVED_20_SCOPUS_CATEGORIES,
    filter_to_approved_20,
    get_scopus_name,
)


class SentenceTransformerChunkerModel:
    """Multi-label classification model using Sentence Transformers with sliding-window chunking."""

    def __init__(
        self,
        approved_categories: list[str] | None = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        chunk_size: int = 256,
        overlap: int = 50,
        batch_size: int = 64,
        normalize_doc_embeddings: bool = True,
        cache_dir: str | Path | None = "artifacts/cache/embeddings",
        C: float = 1.0,
        class_weight: str | dict | None = "balanced",
        solver: str = "liblinear",
        max_iter: int = 1000,
        random_state: int = 42,
        max_tags: int = 5,
        default_threshold: float = 0.50,
        low_confidence_threshold: float = 0.60,
        short_content_threshold: int = 50,
        custom_encoder: Any | None = None,
    ) -> None:
        """Initialize the Sentence Transformer Chunking model.

        Parameters
        ----------
        approved_categories : list[str] | None
            List of target category codes (default: 20 approved Scopus codes).
        model_name : str
            HuggingFace model identifier for sentence transformer.
        device : str | None
            Device string ('cuda' or 'cpu'). If None, automatically detects CUDA.
        chunk_size : int
            Target chunk token length including special tokens (default: 256).
        overlap : int
            Token overlap between adjacent chunks (default: 50).
        batch_size : int
            Batch size for transformer inference (default: 32).
        normalize_doc_embeddings : bool
            Whether to L2-normalize document embeddings after mean pooling (default: True).
        cache_dir : str | Path | None
            Directory to store cached document and split embeddings.
        C : float
            Regularization parameter for Logistic Regression.
        class_weight : str | dict | None
            Class weighting strategy (default: 'balanced').
        solver : str
            Optimization algorithm for Logistic Regression (default: 'liblinear').
        max_iter : int
            Maximum iterations for Logistic Regression convergence (default: 1000).
        random_state : int
            Random seed for reproducible classification head.
        max_tags : int
            Maximum number of tags returned per prediction (default: 5).
        default_threshold : float
            Default decision boundary probability threshold (default: 0.50).
        low_confidence_threshold : float
            Score below which an article is flagged for review (default: 0.60).
        short_content_threshold : int
            Word count below which an article is flagged as short content (default: 50).
        custom_encoder : Any | None
            Optional custom or mocked encoder instance for fast unit tests without downloads.
        """
        self.categories: list[str] = (
            approved_categories.copy()
            if approved_categories is not None
            else APPROVED_20_SCOPUS_CATEGORIES.copy()
        )
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.batch_size = batch_size
        self.normalize_doc_embeddings = normalize_doc_embeddings
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.C = C
        self.class_weight = class_weight
        self.solver = solver
        self.max_iter = max_iter
        self.random_state = random_state
        self.max_tags = max_tags
        self.default_threshold = default_threshold
        self.low_confidence_threshold = low_confidence_threshold
        self.short_content_threshold = short_content_threshold
        self.custom_encoder = custom_encoder

        # Dimension for all-MiniLM-L6-v2 is 384
        self.embedding_dim = 384

        # Transformer and tokenizer (lazy loaded or initialized)
        self._transformer: Any | None = None
        self._tokenizer: Any | None = None

        if self.custom_encoder is not None:
            self._transformer = self.custom_encoder
            if hasattr(self.custom_encoder, "tokenizer"):
                self._tokenizer = self.custom_encoder.tokenizer

        # Classification head: OneVsRestClassifier wrapping LogisticRegression
        base_lr = LogisticRegression(
            C=self.C,
            class_weight=self.class_weight,
            solver=self.solver,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.classifier = OneVsRestClassifier(base_lr)

        # Per-category decision thresholds
        self.thresholds: dict[str, float] = {
            cat: self.default_threshold for cat in self.categories
        }

        self.is_fitted: bool = False
        self.is_threshold_tuned: bool = False

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_transformer(self) -> Any:
        """Load and return the SentenceTransformer backbone with clear error reporting."""
        if self._transformer is None:
            if self.custom_encoder is not None:
                self._transformer = self.custom_encoder
            else:
                try:
                    from sentence_transformers import SentenceTransformer

                    self._transformer = SentenceTransformer(self.model_name, device=self.device)
                except Exception as err:
                    raise RuntimeError(
                        f"Failed to load sentence-transformer model '{self.model_name}' "
                        f"on device '{self.device}'. Ensure PyTorch and internet connection "
                        f"are available. Error: {err}"
                    ) from err
        return self._transformer

    @property
    def tokenizer(self) -> Any:
        """Return the HuggingFace tokenizer associated with the transformer model."""
        if self._tokenizer is None:
            transformer = self._get_transformer()
            if hasattr(transformer, "tokenizer"):
                self._tokenizer = transformer.tokenizer
            else:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        return self._tokenizer

    def _prepare_text(self, title: str | None, body: str | None) -> str:
        """Compose unified text from title and body while preserving structure."""
        clean_title = (title or "").strip()
        clean_body = (body or "").strip()

        if clean_title and clean_body:
            return f"{clean_title}. {clean_body}"
        if clean_title:
            return clean_title
        return clean_body

    def chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks using the model's actual tokenizer.

        Parameters
        ----------
        text : str
            Full document text.

        Returns
        -------
        list[str]
            List of decoded chunk text strings, each guaranteed to fit within
            the model context window accounting for special tokens.
        """
        if not text or not text.strip():
            return []

        tok = self.tokenizer

        # Encode without special tokens so we can slice exact payload sizes
        # Truncation is disabled so full token sequence is captured
        try:
            token_ids = tok.encode(text, add_special_tokens=False, verbose=False)
        except TypeError:
            token_ids = tok.encode(text, add_special_tokens=False)

        # all-MiniLM-L6-v2 uses [CLS] and [SEP], reserving 2 slots
        max_payload = max(10, self.chunk_size - 2)

        # If document is short enough, return as single chunk
        if len(token_ids) <= max_payload:
            return [text.strip()]

        stride = max(1, max_payload - self.overlap)
        chunks: list[str] = []
        n_tokens = len(token_ids)

        for start_idx in range(0, n_tokens, stride):
            end_idx = min(start_idx + max_payload, n_tokens)
            chunk_slice = token_ids[start_idx:end_idx]
            chunk_str = tok.decode(chunk_slice, skip_special_tokens=True).strip()
            if chunk_str:
                chunks.append(chunk_str)
            if end_idx >= n_tokens:
                break

        return chunks

    def _encode_chunks(self, chunks: list[str]) -> np.ndarray:
        """Encode a list of text chunks into dense 384-dimensional vectors.

        Parameters
        ----------
        chunks : list[str]
            Text chunks to encode.

        Returns
        -------
        np.ndarray
            Array of shape (len(chunks), 384).
        """
        if not chunks:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        transformer = self._get_transformer()

        # Handle mocked encoder or real SentenceTransformer
        if hasattr(transformer, "encode"):
            embs = transformer.encode(
                chunks,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return np.asarray(embs, dtype=np.float32)
        elif callable(transformer):
            return np.asarray(transformer(chunks), dtype=np.float32)
        else:
            raise TypeError("Transformer object must provide an encode() method or be callable.")

    def _compute_document_embedding(self, chunks: list[str]) -> np.ndarray:
        """Mean pool chunk embeddings into a single 384-dimensional document embedding."""
        if not chunks:
            return np.zeros(self.embedding_dim, dtype=np.float32)

        if len(chunks) == 1:
            chunk_embs = self._encode_chunks([chunks[0]])
            doc_emb = chunk_embs[0]
        else:
            chunk_embs = self._encode_chunks(chunks)
            doc_emb = np.mean(chunk_embs, axis=0)

        if self.normalize_doc_embeddings:
            norm = np.linalg.norm(doc_emb)
            if norm > 1e-12:
                doc_emb = doc_emb / norm

        return doc_emb.astype(np.float32)

    def _get_cache_key(self, text: str) -> str:
        """Generate a deterministic SHA-256 cache key based on content and chunking configuration."""
        config_descriptor = (
            f"model:{self.model_name}|chunk:{self.chunk_size}|"
            f"overlap:{self.overlap}|norm:{self.normalize_doc_embeddings}"
        )
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        config_hash = hashlib.sha256(config_descriptor.encode("utf-8")).hexdigest()[:12]
        return f"{config_hash}_{content_hash}"

    def encode_document(
        self,
        title: str | None,
        body: str | None,
        use_cache: bool = True,
    ) -> np.ndarray:
        """Compute mean-pooled 384-d embedding for a single document with disk caching.

        Parameters
        ----------
        title : str | None
            Article title.
        body : str | None
            Article body.
        use_cache : bool
            Whether to read and write from the embedding cache.

        Returns
        -------
        np.ndarray
            1D array of shape (384,).
        """
        text = self._prepare_text(title, body)
        if not text:
            return np.zeros(self.embedding_dim, dtype=np.float32)

        cache_key = self._get_cache_key(text)
        cache_file = (
            self.cache_dir / f"{cache_key}.npy"
            if (use_cache and self.cache_dir is not None)
            else None
        )

        if cache_file is not None and cache_file.exists():
            try:
                return np.load(cache_file).astype(np.float32)
            except Exception:
                pass  # Fall back to computation if corrupted

        chunks = self.chunk_text(text)
        emb = self._compute_document_embedding(chunks)

        if cache_file is not None:
            try:
                np.save(cache_file, emb)
            except Exception:
                pass

        return emb

    def encode_documents(
        self,
        texts: list[str],
        use_cache: bool = True,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Batch-encode multiple documents into a dense matrix of shape (N, 384).

        Parameters
        ----------
        texts : list[str]
            List of prepared document texts.
        use_cache : bool
            Whether to use cached embeddings where available.
        show_progress : bool
            Whether to print progress indicators during encoding.

        Returns
        -------
        np.ndarray
            Matrix of shape (len(texts), 384).
        """
        n_docs = len(texts)
        embeddings = np.zeros((n_docs, self.embedding_dim), dtype=np.float32)
        missing_indices: list[int] = []

        # Check cache first for all documents
        for idx, text in enumerate(texts):
            if not text:
                embeddings[idx] = np.zeros(self.embedding_dim, dtype=np.float32)
                continue

            cache_key = self._get_cache_key(text)
            cache_file = (
                self.cache_dir / f"{cache_key}.npy"
                if (use_cache and self.cache_dir is not None)
                else None
            )

            if cache_file is not None and cache_file.exists():
                try:
                    embeddings[idx] = np.load(cache_file).astype(np.float32)
                    continue
                except Exception:
                    pass

            missing_indices.append(idx)

        if not missing_indices:
            return embeddings

        # Process uncached documents in batched groups to maximize throughput
        total_missing = len(missing_indices)
        if show_progress:
            print(
                f"[SentenceTransformerChunkerModel] Encoding {total_missing}/{n_docs} "
                f"uncached documents with chunking...",
                flush=True,
            )

        t0 = time.time()
        doc_batch_size = 32

        for b_start in range(0, total_missing, doc_batch_size):
            b_indices = missing_indices[b_start : b_start + doc_batch_size]
            batch_chunks: list[str] = []
            doc_slice_info: list[tuple[int, str, int, int]] = []

            for idx in b_indices:
                text = texts[idx]
                chunks = self.chunk_text(text)
                if not chunks:
                    doc_slice_info.append((idx, text, 0, 0))
                else:
                    start_pos = len(batch_chunks)
                    batch_chunks.extend(chunks)
                    end_pos = len(batch_chunks)
                    doc_slice_info.append((idx, text, start_pos, end_pos))

            if batch_chunks:
                chunk_embs = self._encode_chunks(batch_chunks)
            else:
                chunk_embs = np.empty((0, self.embedding_dim), dtype=np.float32)

            for idx, text, start_pos, end_pos in doc_slice_info:
                if end_pos > start_pos:
                    doc_chunk_embs = chunk_embs[start_pos:end_pos]
                    if len(doc_chunk_embs) == 1:
                        doc_emb = doc_chunk_embs[0]
                    else:
                        doc_emb = np.mean(doc_chunk_embs, axis=0)

                    if self.normalize_doc_embeddings:
                        norm = np.linalg.norm(doc_emb)
                        if norm > 1e-12:
                            doc_emb = doc_emb / norm
                    emb = doc_emb.astype(np.float32)
                else:
                    emb = np.zeros(self.embedding_dim, dtype=np.float32)

                embeddings[idx] = emb

                if use_cache and self.cache_dir is not None:
                    cache_key = self._get_cache_key(text)
                    cache_file = self.cache_dir / f"{cache_key}.npy"
                    try:
                        np.save(cache_file, emb)
                    except Exception:
                        pass

            if show_progress:
                processed_so_far = min(b_start + doc_batch_size, total_missing)
                elapsed = time.time() - t0
                rate = processed_so_far / elapsed if elapsed > 0 else 0.0
                print(
                    f"  Processed {processed_so_far}/{total_missing} documents "
                    f"({processed_so_far/total_missing*100:.1f}%) - {rate:.1f} docs/sec",
                    flush=True,
                )

        return embeddings

    def encode_split(
        self,
        split_df: pd.DataFrame,
        split_name: str,
        title_col: str = "title",
        body_col: str = "body",
        use_cache: bool = True,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Encode an entire dataset split with split-level .npz caching for fast repeated runs.

        Parameters
        ----------
        split_df : pd.DataFrame
            DataFrame containing article records.
        split_name : str
            Name identifier for the split (e.g. 'train', 'val', 'test').
        title_col : str
            Title column name.
        body_col : str
            Body column name.
        use_cache : bool
            Whether to load/store split cache.
        show_progress : bool
            Whether to report progress.

        Returns
        -------
        np.ndarray
            Matrix of shape (len(split_df), 384).
        """
        texts = [
            self._prepare_text(row.get(title_col, ""), row.get(body_col, ""))
            for _, row in split_df.iterrows()
        ]

        # Compute deterministic checksum over the input texts and config
        split_content_hash = hashlib.sha256(
            ("".join(texts[:20]) + f"{len(texts)}").encode("utf-8")
        ).hexdigest()[:12]
        config_hash = hashlib.sha256(
            f"{self.model_name}:{self.chunk_size}:{self.overlap}:{self.normalize_doc_embeddings}".encode(
                "utf-8"
            )
        ).hexdigest()[:8]

        split_cache_file = (
            self.cache_dir / f"split_{split_name}_{config_hash}_{split_content_hash}.npz"
            if (use_cache and self.cache_dir is not None)
            else None
        )

        if split_cache_file is not None and split_cache_file.exists():
            try:
                data = np.load(split_cache_file)
                if data["embeddings"].shape == (len(split_df), self.embedding_dim):
                    if show_progress:
                        print(
                            f"[SentenceTransformerChunkerModel] Loaded {len(split_df)} "
                            f"cached embeddings from {split_cache_file.name}"
                        )
                    return data["embeddings"].astype(np.float32)
            except Exception:
                pass

        embeddings = self.encode_documents(
            texts, use_cache=use_cache, show_progress=show_progress
        )

        if split_cache_file is not None:
            try:
                np.savez_compressed(
                    split_cache_file,
                    embeddings=embeddings,
                    model_name=self.model_name,
                    chunk_size=self.chunk_size,
                    overlap=self.overlap,
                )
            except Exception:
                pass

        return embeddings

    def _build_target_matrix(
        self, df: pd.DataFrame, label_col: str = "target_labels"
    ) -> np.ndarray:
        """Encode target labels from DataFrame into a binary matrix Y of shape (N, 20)."""
        n_samples = len(df)
        n_classes = len(self.categories)
        Y = np.zeros((n_samples, n_classes), dtype=int)

        if label_col not in df.columns and "subject_areas" in df.columns:
            label_col = "subject_areas"

        for idx, labels_val in enumerate(df[label_col]):
            if isinstance(labels_val, str):
                try:
                    labels = json.loads(labels_val)
                except Exception:
                    labels = [labels_val]
            elif isinstance(labels_val, (list, set, tuple)):
                labels = list(labels_val)
            else:
                labels = []

            for l in labels:
                clean_l = str(l).strip().upper()
                if clean_l in self.categories:
                    col_idx = self.categories.index(clean_l)
                    Y[idx, col_idx] = 1

        return Y

    def fit(
        self,
        train_df: pd.DataFrame,
        label_col: str = "target_labels",
        split_name: str = "train",
        use_cache: bool = True,
        show_progress: bool = True,
    ) -> SentenceTransformerChunkerModel:
        """Fit One-vs-Rest classification head on training split embeddings only.

        Parameters
        ----------
        train_df : pd.DataFrame
            Training DataFrame.
        label_col : str
            Target labels column.
        split_name : str
            Identifier for caching training embeddings.
        use_cache : bool
            Whether to use embedding cache.
        show_progress : bool
            Whether to report progress.

        Returns
        -------
        SentenceTransformerChunkerModel
            Fitted model instance.
        """
        X_train = self.encode_split(
            train_df,
            split_name=split_name,
            use_cache=use_cache,
            show_progress=show_progress,
        )
        Y_train = self._build_target_matrix(train_df, label_col=label_col)

        t0 = time.time()
        self.classifier.fit(X_train, Y_train)
        fit_time = time.time() - t0

        self.is_fitted = True
        if show_progress:
            print(
                f"[SentenceTransformerChunkerModel] Classifier fitted on {len(train_df)} "
                f"samples in {fit_time:.2f}s."
            )

        return self

    def tune_thresholds(
        self,
        val_df: pd.DataFrame,
        label_col: str = "target_labels",
        split_name: str = "val",
        candidate_thresholds: list[float] | np.ndarray | None = None,
        use_cache: bool = True,
        show_progress: bool = True,
    ) -> dict[str, float]:
        """Optimize per-category decision thresholds on validation data to maximize F1 score.

        Parameters
        ----------
        val_df : pd.DataFrame
            Validation split DataFrame (never touches test split).
        label_col : str
            Target label column.
        split_name : str
            Split identifier for caching.
        candidate_thresholds : list[float] | np.ndarray | None
            Grid of thresholds to evaluate per category (default: 0.15 to 0.85).
        use_cache : bool
            Whether to use cached validation embeddings.
        show_progress : bool
            Whether to report progress.

        Returns
        -------
        dict[str, float]
            Dictionary of tuned thresholds per category.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted on training data before tuning thresholds.")

        if candidate_thresholds is None:
            candidate_thresholds = np.arange(0.15, 0.85, 0.05)

        X_val = self.encode_split(
            val_df,
            split_name=split_name,
            use_cache=use_cache,
            show_progress=show_progress,
        )
        Y_val = self._build_target_matrix(val_df, label_col=label_col)

        val_scores = self.classifier.predict_proba(X_val)

        tuned: dict[str, float] = {}
        for j, cat in enumerate(self.categories):
            y_true = Y_val[:, j]
            prob_col = val_scores[:, j]

            best_th = self.default_threshold
            best_f1 = f1_score(y_true, (prob_col >= best_th).astype(int), zero_division=0)

            for th in candidate_thresholds:
                pred_th = (prob_col >= th).astype(int)
                score = f1_score(y_true, pred_th, zero_division=0)
                if score > best_f1:
                    best_f1 = score
                    best_th = round(float(th), 2)

            tuned[cat] = best_th

        self.thresholds = tuned
        self.is_threshold_tuned = True

        if show_progress:
            print("[SentenceTransformerChunkerModel] Validation threshold tuning complete.")

        return self.thresholds.copy()

    def predict(
        self,
        title: str | None,
        body: str | None,
        max_tags: int | None = None,
        use_thresholds: bool = True,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Generate multi-label tag recommendations for an article title and body.

        Parameters
        ----------
        title : str | None
            Article title.
        body : str | None
            Article body content.
        max_tags : int | None
            Optional override for maximum tags returned (cannot exceed 5).
        use_thresholds : bool
            Whether to apply tuned thresholds (True) or default 0.5 (False).
        use_cache : bool
            Whether to check/write embedding cache.

        Returns
        -------
        dict[str, Any]
            Standardized prediction response schema matching KeywordBaselineModel and TfidfOvRModel.
        """
        if not self.is_fitted:
            raise RuntimeError("Cannot predict with unfitted model. Call fit() first.")

        clean_title = (title or "").strip()
        clean_body = (body or "").strip()

        title_words = len(clean_title.split()) if clean_title else 0
        body_words = len(clean_body.split()) if clean_body else 0
        total_words = title_words + body_words

        is_empty_input = total_words == 0
        is_short_content = 0 < total_words < self.short_content_threshold
        limit = min(self.max_tags, max_tags) if max_tags is not None else self.max_tags

        if is_empty_input:
            return {
                "predicted_tags": [],
                "ranked_scores": [],
                "top_confidence": 0.0,
                "review_recommended": True,
                "flags": {
                    "is_low_confidence": True,
                    "is_short_content": False,
                    "is_empty_input": True,
                },
                "all_scores": {cat: 0.0 for cat in self.categories},
                "thresholds_used": (
                    self.thresholds.copy()
                    if use_thresholds
                    else {cat: self.default_threshold for cat in self.categories}
                ),
                "model_name": "SentenceTransformerChunkingModel",
            }

        # Encode document using sliding-window chunking
        emb = self.encode_document(clean_title, clean_body, use_cache=use_cache)
        X = np.expand_dims(emb, axis=0)

        # Raw sigmoid decision scores from Logistic Regression heads
        # Note: These are uncalibrated decision scores, not true posterior probabilities
        scores = self.classifier.predict_proba(X)[0]

        all_scores = {
            self.categories[i]: round(float(scores[i]), 4)
            for i in range(len(self.categories))
        }

        # Filter and rank predictions
        passing_tags: list[tuple[str, float]] = []
        for i, cat in enumerate(self.categories):
            score = float(scores[i])
            th = self.thresholds[cat] if use_thresholds else self.default_threshold
            if score >= th:
                passing_tags.append((cat, score))

        # Sort passing tags descending by score, tie-break alphabetically by tag
        passing_tags.sort(key=lambda item: (-item[1], item[0]))

        # Fallback: if no tag passed threshold, but top score is non-trivial (>= 0.20), take top 1
        if not passing_tags:
            top_cat_idx = int(np.argmax(scores))
            top_cat = self.categories[top_cat_idx]
            top_score = float(scores[top_cat_idx])
            if top_score >= 0.20:
                passing_tags.append((top_cat, top_score))

        # Cap predictions at max_tags (<= 5)
        top_tags = passing_tags[:limit]
        predicted_tags = [item[0] for item in top_tags]

        # Top 5 ranked score items for display
        all_sorted = sorted(all_scores.items(), key=lambda item: (-item[1], item[0]))[:5]
        ranked_scores = [
            {
                "tag": cat,
                "name": get_scopus_name(cat),
                "score": score,
                "threshold": self.thresholds[cat] if use_thresholds else self.default_threshold,
            }
            for cat, score in all_sorted
        ]

        top_confidence = round(float(np.max(scores)), 4) if len(scores) > 0 else 0.0
        is_low_confidence = (
            len(predicted_tags) == 0 or top_confidence < self.low_confidence_threshold
        )
        review_recommended = is_low_confidence or is_short_content or is_empty_input

        return {
            "predicted_tags": predicted_tags,
            "ranked_scores": ranked_scores,
            "top_confidence": top_confidence,
            "review_recommended": review_recommended,
            "flags": {
                "is_low_confidence": is_low_confidence,
                "is_short_content": is_short_content,
                "is_empty_input": is_empty_input,
            },
            "all_scores": all_scores,
            "thresholds_used": (
                self.thresholds.copy()
                if use_thresholds
                else {cat: self.default_threshold for cat in self.categories}
            ),
            "model_name": "SentenceTransformerChunkingModel",
        }

    def predict_batch(
        self,
        df: pd.DataFrame,
        title_col: str = "title",
        body_col: str = "body",
        max_tags: int = 5,
        use_thresholds: bool = True,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Batch inference over a DataFrame."""
        results = []
        for _, row in df.iterrows():
            res = self.predict(
                title=row.get(title_col),
                body=row.get(body_col),
                max_tags=max_tags,
                use_thresholds=use_thresholds,
                use_cache=use_cache,
            )
            results.append(res)
        return results

    def save(self, filepath: str | Path) -> None:
        """Serialize the fitted classification head, tuned thresholds, and configuration to disk.

        Note: Pretrained transformer weights are decoupled from the serialized artifact
        to maintain lightweight artifact size and avoid cross-version PyTorch pickle issues.
        """
        target_path = Path(filepath)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "model_class": self.__class__.__name__,
            "version": "1.0.0",
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "model_name": self.model_name,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "batch_size": self.batch_size,
            "normalize_doc_embeddings": self.normalize_doc_embeddings,
            "cache_dir": str(self.cache_dir) if self.cache_dir is not None else None,
            "categories": self.categories,
            "thresholds": self.thresholds,
            "classifier": self.classifier,
            "C": self.C,
            "class_weight": self.class_weight,
            "solver": self.solver,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "max_tags": self.max_tags,
            "default_threshold": self.default_threshold,
            "low_confidence_threshold": self.low_confidence_threshold,
            "short_content_threshold": self.short_content_threshold,
            "is_fitted": self.is_fitted,
            "is_threshold_tuned": self.is_threshold_tuned,
        }
        joblib.dump(state, target_path)

    @classmethod
    def load(
        cls,
        filepath: str | Path,
        device: str | None = None,
        cache_dir: str | Path | None = None,
        custom_encoder: Any | None = None,
    ) -> SentenceTransformerChunkerModel:
        """Deserialize a saved model artifact from disk and initialize for inference.

        Parameters
        ----------
        filepath : str | Path
            Path to the saved .joblib model artifact.
        device : str | None
            Optional device override for the transformer backbone.
        cache_dir : str | Path | None
            Optional cache directory override.
        custom_encoder : Any | None
            Optional custom or mocked encoder for testing.

        Returns
        -------
        SentenceTransformerChunkerModel
            Reconstituted and ready-to-infer model instance.
        """
        target_path = Path(filepath)
        if not target_path.exists():
            raise FileNotFoundError(f"Model file not found at: {target_path}")

        state = joblib.load(target_path)
        if not isinstance(state, dict) or state.get("model_class") != cls.__name__:
            raise TypeError(
                f"Loaded file at {target_path} is not a valid {cls.__name__} artifact."
            )

        resolved_cache_dir = cache_dir if cache_dir is not None else state.get("cache_dir")

        instance = cls(
            approved_categories=state["categories"],
            model_name=state["model_name"],
            device=device,
            chunk_size=state.get("chunk_size", 256),
            overlap=state.get("overlap", 50),
            batch_size=state.get("batch_size", 32),
            normalize_doc_embeddings=state.get("normalize_doc_embeddings", True),
            cache_dir=resolved_cache_dir,
            C=state.get("C", 1.0),
            class_weight=state.get("class_weight", "balanced"),
            solver=state.get("solver", "liblinear"),
            max_iter=state.get("max_iter", 1000),
            random_state=state.get("random_state", 42),
            max_tags=state.get("max_tags", 5),
            default_threshold=state.get("default_threshold", 0.50),
            low_confidence_threshold=state.get("low_confidence_threshold", 0.60),
            short_content_threshold=state.get("short_content_threshold", 50),
            custom_encoder=custom_encoder,
        )

        instance.classifier = state["classifier"]
        instance.thresholds = state["thresholds"]
        instance.is_fitted = state["is_fitted"]
        instance.is_threshold_tuned = state["is_threshold_tuned"]

        return instance
