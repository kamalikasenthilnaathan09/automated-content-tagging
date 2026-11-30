"""Coverage and distribution analysis module for multi-label taxonomies.

This module provides reusable analytical functions to evaluate label sparsity,
article coverage, multi-label ratios, and frequency distributions across
different candidate taxonomy sizes.
"""

from __future__ import annotations

from collections import Counter
from typing import Any


def calculate_taxonomy_coverage(
    articles_labels: list[list[str]],
    target_taxonomy: list[str] | set[str],
) -> dict[str, Any]:
    """Calculate coverage statistics for a proposed taxonomy over an article corpus.

    Parameters
    ----------
    articles_labels : list[list[str]]
        List of label lists, where each inner list contains the tags for one article.
    target_taxonomy : list[str] | set[str]
        The subset of allowed taxonomy tags to evaluate.

    Returns
    -------
    dict[str, Any]
        Dictionary of coverage statistics:
        - 'total_articles': int
        - 'retained_tags_count': int
        - 'articles_with_retained_tags': int
        - 'articles_with_no_tags': int
        - 'coverage_percentage': float
        - 'multi_label_articles': int (>= 2 retained tags)
        - 'multi_label_percentage': float
        - 'tag_occurrences': dict[str, int]
        - 'tag_document_frequencies': dict[str, int]
    """
    total_articles = len(articles_labels)
    target_set = set(target_taxonomy)

    tag_occurrences = Counter()
    tag_doc_frequencies = Counter()

    covered_articles = 0
    multi_label_articles = 0

    for article_tags in articles_labels:
        # Filter tags to only those in the proposed target taxonomy
        valid_tags = [t for t in article_tags if t in target_set]
        unique_valid_tags = set(valid_tags)

        count = len(unique_valid_tags)
        if count >= 1:
            covered_articles += 1
        if count >= 2:
            multi_label_articles += 1

        for t in valid_tags:
            tag_occurrences[t] += 1
        for t in unique_valid_tags:
            tag_doc_frequencies[t] += 1

    zero_tag_articles = total_articles - covered_articles
    coverage_pct = round((covered_articles / total_articles * 100), 2) if total_articles > 0 else 0.0
    multi_label_pct = round((multi_label_articles / total_articles * 100), 2) if total_articles > 0 else 0.0

    return {
        "total_articles": total_articles,
        "retained_tags_count": len(target_set),
        "articles_with_retained_tags": covered_articles,
        "articles_with_no_tags": zero_tag_articles,
        "coverage_percentage": coverage_pct,
        "multi_label_articles": multi_label_articles,
        "multi_label_percentage": multi_label_pct,
        "tag_occurrences": dict(tag_occurrences.most_common()),
        "tag_document_frequencies": dict(tag_doc_frequencies.most_common()),
    }
