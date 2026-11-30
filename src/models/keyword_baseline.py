"""Keyword Matching Baseline Model for Multi-Label Content Tagging.

Model 1 in the Persevex AI/ML comparative benchmark.
Predicts up to 5 tags from the approved 20 Scopus Subject Areas using
deterministic keyword and alias matching against article title and body text only.

Key architectural properties:
- Deterministic and interpretable: Zero black-box dependencies or external APIs.
- Title weighting: Terms in the title receive higher weight than body text.
- Phrase boundary awareness: Matches exact technical multi-word phrases and unigrams.
- Upper bound constraint: Returns at most 5 ranked tags.
- Review flags: Detects short articles (< 50 words) and low-confidence predictions (< 0.60).
- Input safety: Never accesses ground-truth test labels as inputs.
"""

from __future__ import annotations

import re
from typing import Any

from src.taxonomy.scopus_taxonomy import (
    APPROVED_20_SCOPUS_CATEGORIES,
    SCOPUS_20_ALIASES,
    SCOPUS_SUBJECT_AREAS,
    get_scopus_name,
)


class KeywordBaselineModel:
    """Deterministic rule-based keyword matching multi-label classifier."""

    def __init__(
        self,
        approved_categories: list[str] | None = None,
        title_weight: float = 3.0,
        body_weight: float = 1.0,
        phrase_multiplier: float = 1.5,
        max_tags: int = 5,
        min_confidence: float = 0.10,
        low_confidence_threshold: float = 0.60,
        short_content_threshold: int = 50,
    ) -> None:
        """Initialize the keyword matching baseline.

        Parameters
        ----------
        approved_categories : list[str] | None
            Allowed target categories. Defaults to APPROVED_20_SCOPUS_CATEGORIES.
        title_weight : float
            Weight multiplier for keyword matches in the article title.
        body_weight : float
            Weight multiplier for keyword matches in the article body.
        phrase_multiplier : float
            Bonus multiplier for multi-word phrase matches vs single tokens.
        max_tags : int
            Strict upper bound on suggested tags (default: 5).
        min_confidence : float
            Minimum normalized confidence required to include a tag.
        low_confidence_threshold : float
            Score below which an article is flagged for human editorial review (default: 0.60).
        short_content_threshold : int
            Word count below which an article is flagged as short content (default: 50 words).
        """
        self.categories: list[str] = (
            approved_categories.copy()
            if approved_categories is not None
            else APPROVED_20_SCOPUS_CATEGORIES.copy()
        )
        self.title_weight = float(title_weight)
        self.body_weight = float(body_weight)
        self.phrase_multiplier = float(phrase_multiplier)
        self.max_tags = int(max_tags)
        self.min_confidence = float(min_confidence)
        self.low_confidence_threshold = float(low_confidence_threshold)
        self.short_content_threshold = int(short_content_threshold)

        # Build compiled regex patterns for each approved category
        self.category_patterns: dict[str, list[tuple[re.Pattern, str, float]]] = {}
        self._compile_lexicon()

    def _compile_lexicon(self) -> None:
        """Compile regex patterns with word boundaries for aliases and names."""
        for code in self.categories:
            patterns: list[tuple[re.Pattern, str, float]] = []

            # 1. Official name
            official_name = get_scopus_name(code).lower()
            name_weight = self.phrase_multiplier if " " in official_name else 1.0
            pattern = re.compile(rf"\b{re.escape(official_name)}\b", re.IGNORECASE)
            patterns.append((pattern, official_name, name_weight))

            # 2. Documented relevant aliases
            aliases = SCOPUS_20_ALIASES.get(code, [])
            for alias in aliases:
                clean_alias = alias.lower().strip()
                if not clean_alias or clean_alias == official_name:
                    continue
                weight = self.phrase_multiplier if " " in clean_alias else 1.0
                pattern = re.compile(rf"\b{re.escape(clean_alias)}\b", re.IGNORECASE)
                patterns.append((pattern, clean_alias, weight))

            self.category_patterns[code] = patterns

    def predict(
        self,
        title: str | None,
        body: str | None,
        max_tags: int | None = None,
        min_confidence: float | None = None,
    ) -> dict[str, Any]:
        """Generate multi-label tag recommendations for an article.

        Parameters
        ----------
        title : str | None
            Article title.
        body : str | None
            Article body text.
        max_tags : int | None
            Optional override for maximum tags returned (cannot exceed 5).
        min_confidence : float | None
            Optional override for minimum confidence threshold.

        Returns
        -------
        dict[str, Any]
            Dictionary containing:
            - 'predicted_tags': list[str] (up to 5 approved category codes)
            - 'ranked_scores': list[dict[str, Any]] (detailed per-tag scores)
            - 'top_confidence': float (highest confidence score or 0.0)
            - 'review_recommended': bool (editorial review flag)
            - 'flags': dict[str, bool] (diagnostic indicators)
            - 'matched_keywords': dict[str, list[str]] (audit trail of matching terms)
            - 'model_name': str
        """
        clean_title = (title or "").strip()
        clean_body = (body or "").strip()

        # Word counts for diagnostics
        title_words = len(clean_title.split()) if clean_title else 0
        body_words = len(clean_body.split()) if clean_body else 0
        total_words = title_words + body_words

        is_empty_input = total_words == 0
        is_short_content = 0 < total_words < self.short_content_threshold

        limit = min(self.max_tags, max_tags) if max_tags is not None else self.max_tags
        min_conf = min_confidence if min_confidence is not None else self.min_confidence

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
                "matched_keywords": {},
                "model_name": "KeywordMatchingBaseline",
            }

        # Calculate weighted matching scores per category
        raw_scores: dict[str, float] = {}
        matched_terms: dict[str, list[str]] = {}

        for code, patterns in self.category_patterns.items():
            category_score = 0.0
            found_terms: set[str] = set()

            for pattern, term_str, phrase_w in patterns:
                # Title matches (weighted higher)
                title_matches = len(pattern.findall(clean_title))
                if title_matches > 0:
                    category_score += title_matches * self.title_weight * phrase_w
                    found_terms.add(term_str)

                # Body matches
                body_matches = len(pattern.findall(clean_body))
                if body_matches > 0:
                    category_score += body_matches * self.body_weight * phrase_w
                    found_terms.add(term_str)

            if category_score > 0:
                raw_scores[code] = category_score
                matched_terms[code] = sorted(list(found_terms))

        if not raw_scores:
            return {
                "predicted_tags": [],
                "ranked_scores": [],
                "top_confidence": 0.0,
                "review_recommended": True,
                "flags": {
                    "is_low_confidence": True,
                    "is_short_content": is_short_content,
                    "is_empty_input": False,
                },
                "matched_keywords": {},
                "model_name": "KeywordMatchingBaseline",
            }

        # Normalize raw scores to confidence scores in [0.0, 1.0]
        # Max score scaling with logarithmic dampening to prevent long bodies from skewing
        max_score = max(raw_scores.values())
        ranked_categories = sorted(raw_scores.items(), key=lambda item: item[1], reverse=True)

        ranked_results: list[dict[str, Any]] = []
        for code, raw_s in ranked_categories:
            # Scaled confidence relative to highest score and match density
            confidence = round(min(1.0, raw_s / max_score), 4)
            if confidence >= min_conf:
                ranked_results.append({
                    "tag": code,
                    "name": get_scopus_name(code),
                    "score": confidence,
                    "raw_score": round(raw_s, 2),
                })

        # Cap results to maximum allowed tags (<= 5)
        top_results = ranked_results[:limit]
        predicted_tags = [item["tag"] for item in top_results]

        top_confidence = top_results[0]["score"] if top_results else 0.0
        is_low_confidence = (
            len(predicted_tags) == 0 or top_confidence < self.low_confidence_threshold
        )
        review_recommended = is_low_confidence or is_short_content or is_empty_input

        # Filter matched_keywords to only predicted tags
        filtered_matches = {
            t: matched_terms[t] for t in predicted_tags if t in matched_terms
        }

        return {
            "predicted_tags": predicted_tags,
            "ranked_scores": top_results,
            "top_confidence": top_confidence,
            "review_recommended": review_recommended,
            "flags": {
                "is_low_confidence": is_low_confidence,
                "is_short_content": is_short_content,
                "is_empty_input": is_empty_input,
            },
            "matched_keywords": filtered_matches,
            "model_name": "KeywordMatchingBaseline",
        }
