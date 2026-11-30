"""Model 2: TF-IDF + One-vs-Rest Logistic Regression for Multi-Label Content Tagging.

This module implements Model 2 of the Persevex AI/ML comparative benchmark:
- Input features: Title and body text (with title weighting configuration).
- Feature extraction: TfidfVectorizer (sublinear_tf=True, ngrams=(1,2), max_features=20000).
- Classifier: OneVsRestClassifier wrapping LogisticRegression(solver='liblinear', class_weight='balanced').
- Target space: 20 approved Scopus Subject Area categories.
- Threshold tuning: Per-category validation threshold optimization.
- Persistence: Serialized with joblib for reproducible inference across Python sessions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier

from src.taxonomy.scopus_taxonomy import (
    APPROVED_20_SCOPUS_CATEGORIES,
    filter_to_approved_20,
    get_scopus_name,
)


class TfidfOvRModel:
    """Multi-label classification model using TF-IDF and One-vs-Rest Logistic Regression."""

    def __init__(
        self,
        approved_categories: list[str] | None = None,
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        max_features: int = 20000,
        class_weight: str | dict | None = "balanced",
        solver: str = "liblinear",
        max_iter: int = 1000,
        C: float = 1.0,
        title_multiplier: int = 2,
        random_state: int = 42,
        max_tags: int = 5,
        default_threshold: float = 0.50,
        low_confidence_threshold: float = 0.60,
        short_content_threshold: int = 50,
    ) -> None:
        """Initialize the TF-IDF One-vs-Rest model.

        Parameters
        ----------
        approved_categories : list[str] | None
            List of target category codes. Defaults to APPROVED_20_SCOPUS_CATEGORIES.
        ngram_range : tuple[int, int]
            Lower and upper boundary of range of n-values for n-grams.
        sublinear_tf : bool
            Apply sublinear tf scaling, replacing tf with 1 + log(tf).
        max_features : int
            Maximum number of terms ordered by term frequency across the corpus.
        class_weight : str | dict | None
            Weights associated with classes (default: 'balanced').
        solver : str
            Optimization algorithm for Logistic Regression (default: 'liblinear').
        max_iter : int
            Maximum number of iterations taken for the solvers to converge.
        C : float
            Inverse of regularization strength.
        title_multiplier : int
            Repetition multiplier for title text to weight title terms higher (default: 2).
        random_state : int
            Random seed for reproducible classifier initialization.
        max_tags : int
            Maximum number of tags returned per prediction (default: 5).
        default_threshold : float
            Default decision boundary probability threshold (default: 0.50).
        low_confidence_threshold : float
            Threshold below which an article is flagged for review (default: 0.60).
        short_content_threshold : int
            Word count below which an article is flagged as short content (default: 50).
        """
        self.categories: list[str] = (
            approved_categories.copy()
            if approved_categories is not None
            else APPROVED_20_SCOPUS_CATEGORIES.copy()
        )
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.max_features = max_features
        self.class_weight = class_weight
        self.solver = solver
        self.max_iter = max_iter
        self.C = C
        self.title_multiplier = title_multiplier
        self.random_state = random_state
        self.max_tags = max_tags
        self.default_threshold = default_threshold
        self.low_confidence_threshold = low_confidence_threshold
        self.short_content_threshold = short_content_threshold

        # Initialise vectorizer and classifier
        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            sublinear_tf=self.sublinear_tf,
            max_features=self.max_features,
        )
        base_lr = LogisticRegression(
            C=self.C,
            class_weight=self.class_weight,
            solver=self.solver,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.classifier = OneVsRestClassifier(base_lr)

        # Per-category decision thresholds (initialized to default_threshold)
        self.thresholds: dict[str, float] = {
            cat: self.default_threshold for cat in self.categories
        }

        self.is_fitted: bool = False
        self.is_threshold_tuned: bool = False

    def _prepare_text(self, title: str | None, body: str | None) -> str:
        """Compose weighted document string from title and body.

        If title_multiplier > 1, title text is repeated to grant title terms
        higher sublinear term frequency within the unified vectorizer vocabulary.
        """
        clean_title = (title or "").strip()
        clean_body = (body or "").strip()

        if self.title_multiplier > 1 and clean_title:
            weighted_title = (clean_title + " ") * self.title_multiplier
            return f"{weighted_title}{clean_body}".strip()
        return f"{clean_title} {clean_body}".strip()

    def _build_target_matrix(self, df: pd.DataFrame, label_col: str = "target_labels") -> np.ndarray:
        """Encode target labels from DataFrame into a binary matrix Y."""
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

    def fit(self, train_df: pd.DataFrame, label_col: str = "target_labels") -> TfidfOvRModel:
        """Fit vectorizer and One-vs-Rest Logistic Regression on training data only.

        Parameters
        ----------
        train_df : pd.DataFrame
            DataFrame containing training articles with 'title', 'body', and target labels.
        label_col : str
            Column name containing serialized or parsed target categories.

        Returns
        -------
        TfidfOvRModel
            Fitted model instance.
        """
        train_texts = [
            self._prepare_text(row.get("title", ""), row.get("body", ""))
            for _, row in train_df.iterrows()
        ]

        Y_train = self._build_target_matrix(train_df, label_col=label_col)

        # Fit vectorizer on training texts only
        X_train = self.vectorizer.fit_transform(train_texts)

        # Fit 20 binary logistic regression heads
        self.classifier.fit(X_train, Y_train)
        self.is_fitted = True

        return self

    def tune_thresholds(
        self,
        val_df: pd.DataFrame,
        label_col: str = "target_labels",
        candidate_thresholds: list[float] | np.ndarray | None = None,
    ) -> dict[str, float]:
        """Optimize per-category decision thresholds on validation data to maximize F1 score.

        Parameters
        ----------
        val_df : pd.DataFrame
            Validation split DataFrame (never touches test split).
        label_col : str
            Target label column.
        candidate_thresholds : list[float] | np.ndarray | None
            Grid of thresholds to evaluate per category (default: 0.20 to 0.80).

        Returns
        -------
        dict[str, float]
            Dictionary of tuned thresholds per category.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted on training data before tuning thresholds.")

        if candidate_thresholds is None:
            candidate_thresholds = np.arange(0.20, 0.85, 0.05)

        val_texts = [
            self._prepare_text(row.get("title", ""), row.get("body", ""))
            for _, row in val_df.iterrows()
        ]
        Y_val = self._build_target_matrix(val_df, label_col=label_col)
        X_val = self.vectorizer.transform(val_texts)

        val_probs = self.classifier.predict_proba(X_val)

        tuned: dict[str, float] = {}
        for j, cat in enumerate(self.categories):
            y_true = Y_val[:, j]
            prob_col = val_probs[:, j]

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
        return self.thresholds.copy()

    def predict(
        self,
        title: str | None,
        body: str | None,
        max_tags: int | None = None,
        use_thresholds: bool = True,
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

        Returns
        -------
        dict[str, Any]
            Standardized prediction response schema matching KeywordBaselineModel.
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
                "thresholds_used": self.thresholds.copy() if use_thresholds else {cat: self.default_threshold for cat in self.categories},
                "model_name": "TfidfOneVsRestClassifier",
            }

        text = self._prepare_text(clean_title, clean_body)
        X = self.vectorizer.transform([text])

        # Raw sigmoid probabilities from Logistic Regression heads
        probs = self.classifier.predict_proba(X)[0]

        all_scores = {
            self.categories[i]: round(float(probs[i]), 4) for i in range(len(self.categories))
        }

        # Filter and rank predictions
        passing_tags: list[tuple[str, float]] = []
        for i, cat in enumerate(self.categories):
            prob = float(probs[i])
            th = self.thresholds[cat] if use_thresholds else self.default_threshold
            if prob >= th:
                passing_tags.append((cat, prob))

        # Sort passing tags descending by probability
        passing_tags.sort(key=lambda item: item[1], reverse=True)

        # Fallback: if no tag passed threshold, but top score is non-trivial (>= 0.20), take top 1
        if not passing_tags:
            top_cat_idx = int(np.argmax(probs))
            top_cat = self.categories[top_cat_idx]
            top_prob = float(probs[top_cat_idx])
            if top_prob >= 0.20:
                passing_tags.append((top_cat, top_prob))

        # Cap predictions at max_tags (<= 5)
        top_tags = passing_tags[:limit]
        predicted_tags = [item[0] for item in top_tags]

        # Top 5 ranked score items for display
        all_sorted = sorted(all_scores.items(), key=lambda item: item[1], reverse=True)[:5]
        ranked_scores = [
            {
                "tag": cat,
                "name": get_scopus_name(cat),
                "score": score,
                "threshold": self.thresholds[cat] if use_thresholds else self.default_threshold,
            }
            for cat, score in all_sorted
        ]

        top_confidence = round(float(np.max(probs)), 4) if len(probs) > 0 else 0.0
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
            "thresholds_used": self.thresholds.copy() if use_thresholds else {cat: self.default_threshold for cat in self.categories},
            "model_name": "TfidfOneVsRestClassifier",
        }

    def predict_batch(
        self,
        df: pd.DataFrame,
        title_col: str = "title",
        body_col: str = "body",
        max_tags: int = 5,
        use_thresholds: bool = True,
    ) -> list[dict[str, Any]]:
        """Batch inference over a DataFrame."""
        results = []
        for _, row in df.iterrows():
            res = self.predict(
                title=row.get(title_col),
                body=row.get(body_col),
                max_tags=max_tags,
                use_thresholds=use_thresholds,
            )
            results.append(res)
        return results

    def save(self, filepath: str | Path) -> None:
        """Serialize the fitted model, vectorizer, and tuned thresholds to disk."""
        target_path = Path(filepath)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target_path)

    @classmethod
    def load(cls, filepath: str | Path) -> TfidfOvRModel:
        """Deserialize a saved model artifact from disk."""
        target_path = Path(filepath)
        if not target_path.exists():
            raise FileNotFoundError(f"Model file not found at: {target_path}")
        model = joblib.load(target_path)
        if not isinstance(model, cls):
            raise TypeError(f"Loaded object is of type {type(model)}, expected {cls}.")
        return model
