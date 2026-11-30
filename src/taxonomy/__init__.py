"""Taxonomy and classification ontology package for automated content tagging."""

from src.taxonomy.scopus_taxonomy import (
    APPROVED_20_SCOPUS_CATEGORIES,
    EXCLUDED_7_SCOPUS_CATEGORIES,
    SCOPUS_20_ALIASES,
    SCOPUS_SUBJECT_AREAS,
    filter_to_approved_20,
    get_all_scopus_codes,
    get_approved_20_codes,
    get_scopus_aliases,
    get_scopus_name,
    is_approved_20_code,
    validate_scopus_code,
)
from src.taxonomy.keyword_taxonomy import (
    CANONICAL_KEYWORD_TAXONOMY,
    KEYWORD_ALIAS_MAP,
    get_all_canonical_tags,
    get_canonical_definition,
    map_article_keywords,
    map_keyword_to_canonical,
)
from src.taxonomy.coverage_analysis import calculate_taxonomy_coverage

__all__ = [
    "APPROVED_20_SCOPUS_CATEGORIES",
    "EXCLUDED_7_SCOPUS_CATEGORIES",
    "SCOPUS_20_ALIASES",
    "SCOPUS_SUBJECT_AREAS",
    "filter_to_approved_20",
    "get_all_scopus_codes",
    "get_approved_20_codes",
    "get_scopus_aliases",
    "get_scopus_name",
    "is_approved_20_code",
    "validate_scopus_code",
    "CANONICAL_KEYWORD_TAXONOMY",
    "KEYWORD_ALIAS_MAP",
    "get_all_canonical_tags",
    "get_canonical_definition",
    "map_article_keywords",
    "map_keyword_to_canonical",
    "calculate_taxonomy_coverage",
]
