"""Unit test suite for taxonomy modules and expanded dataset normalization."""

import unittest
from src.taxonomy.scopus_taxonomy import (
    SCOPUS_SUBJECT_AREAS,
    get_all_scopus_codes,
    get_scopus_name,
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
from src.data.build_expanded_dataset import reconstruct_ordered_body, map_raw_article_doc


class TestScopusTaxonomy(unittest.TestCase):
    """Test suite for Scopus top-level subject area taxonomy."""

    def test_scopus_codes_count(self):
        """Verify that exactly 27 Scopus top-level subject areas are registered."""
        codes = get_all_scopus_codes()
        self.assertEqual(len(codes), 27)

    def test_scopus_code_validation(self):
        """Test valid and invalid Scopus code checks."""
        self.assertTrue(validate_scopus_code("BIOC"))
        self.assertTrue(validate_scopus_code("medi"))  # Case-insensitive
        self.assertTrue(validate_scopus_code("COMP"))
        self.assertFalse(validate_scopus_code("INVALID_CODE"))
        self.assertFalse(validate_scopus_code(""))

    def test_scopus_name_resolution(self):
        """Verify accurate code-to-name resolution."""
        self.assertEqual(get_scopus_name("BIOC"), "Biochemistry, Genetics and Molecular Biology")
        self.assertEqual(get_scopus_name("NEUR"), "Neuroscience")
        self.assertEqual(get_scopus_name("COMP"), "Computer Science")
        self.assertEqual(get_scopus_name("UNKNOWN"), "Unknown Subject Area")

    def test_scopus_metadata_integrity(self):
        """Ensure all 27 Scopus entries have non-empty description and ASJC ranges."""
        for code, data in SCOPUS_SUBJECT_AREAS.items():
            self.assertEqual(code, data["code"])
            self.assertTrue(len(data["name"]) > 0)
            self.assertTrue(len(data["description"]) > 0)
            self.assertEqual(len(data["asjc_range"]), 2)
            self.assertLessEqual(data["asjc_range"][0], data["asjc_range"][1])


class TestKeywordTaxonomy(unittest.TestCase):
    """Test suite for curated 25-tag keyword taxonomy and alias mappings."""

    def test_canonical_tags_count(self):
        """Ensure exactly 25 canonical keyword tags are registered."""
        tags = get_all_canonical_tags()
        self.assertEqual(len(tags), 25)

    def test_tag_definitions(self):
        """Verify each canonical tag has a robust definition and variants."""
        for tag, data in CANONICAL_KEYWORD_TAXONOMY.items():
            self.assertEqual(tag, data["canonical_tag"])
            self.assertTrue(len(data["definition"]) > 10)
            self.assertTrue(len(data["variants"]) >= 5)
            self.assertEqual(get_canonical_definition(tag), data["definition"])

    def test_alias_map_integrity(self):
        """Ensure alias map is populated, normalized, and maps to registered tags."""
        self.assertGreater(len(KEYWORD_ALIAS_MAP), 100)
        canonical_set = set(get_all_canonical_tags())
        for variant, target_tag in KEYWORD_ALIAS_MAP.items():
            self.assertEqual(variant, variant.lower().strip())
            self.assertIn(target_tag, canonical_set)

    def test_keyword_mapping(self):
        """Test mapping single keywords and lists of keywords."""
        self.assertEqual(map_keyword_to_canonical("fMRI"), "neuroscience-brain")
        self.assertEqual(map_keyword_to_canonical("Deep Learning"), "machine-learning-ai")
        self.assertEqual(map_keyword_to_canonical("Apoptosis"), "oncology-cancer")
        self.assertIsNone(map_keyword_to_canonical("completely_unrelated_phrase_xyz"))

        article_kws = ["fMRI", "EEG", "machine learning", "unmapped_tag"]
        mapped = map_article_keywords(article_kws)
        self.assertEqual(mapped, ["machine-learning-ai", "neuroscience-brain"])


class TestCoverageAnalysis(unittest.TestCase):
    """Test suite for taxonomy coverage analytics."""

    def test_coverage_calculation(self):
        """Verify coverage, multi-label ratios, and zero-tag statistics on synthetic labels."""
        articles_labels = [
            ["tag-a", "tag-b"],
            ["tag-a"],
            ["tag-c"],
            ["tag-d"],
            [],
        ]
        target_taxonomy = ["tag-a", "tag-b"]
        res = calculate_taxonomy_coverage(articles_labels, target_taxonomy)

        self.assertEqual(res["total_articles"], 5)
        self.assertEqual(res["retained_tags_count"], 2)
        self.assertEqual(res["articles_with_retained_tags"], 2)  # doc 0 and doc 1
        self.assertEqual(res["articles_with_no_tags"], 3)        # docs 2, 3, 4
        self.assertEqual(res["coverage_percentage"], 40.0)
        self.assertEqual(res["multi_label_articles"], 1)         # doc 0
        self.assertEqual(res["multi_label_percentage"], 20.0)
        self.assertEqual(res["tag_occurrences"]["tag-a"], 2)
        self.assertEqual(res["tag_occurrences"]["tag-b"], 1)


class TestDatasetReconstruction(unittest.TestCase):
    """Test suite for article body sorting and JSON normalization."""

    def test_body_sentence_sorting(self):
        """Verify sentences are sorted strictly by startOffset to preserve narrative order."""
        unsorted_sentences = [
            {"sentence": "Third sentence.", "startOffset": 200, "endOffset": 250},
            {"sentence": "First sentence.", "startOffset": 10, "endOffset": 50},
            {"sentence": "Second sentence.", "startOffset": 60, "endOffset": 100},
        ]
        reconstructed = reconstruct_ordered_body(unsorted_sentences)
        expected = "First sentence. Second sentence. Third sentence."
        self.assertEqual(reconstructed, expected)

    def test_map_raw_article_doc(self):
        """Verify mapping of raw JSON preserves keywords and schema."""
        raw_doc = {
            "docId": "TEST_DOC_123",
            "metadata": {
                "title": "A Test Article on Neural Networks",
                "keywords": ["Machine Learning", "Neural Network"],
                "subjareas": ["COMP", "NEUR"],
                "asjc": ["1700", "2800"],
                "pub_year": 2021,
            },
            "body_text": [
                {"sentence": "Intro sentence.", "startOffset": 10, "endOffset": 30},
                {"sentence": "Conclusion sentence.", "startOffset": 100, "endOffset": 130},
            ],
            "abstract": "Test abstract text.",
        }

        mapped = map_raw_article_doc(raw_doc)
        self.assertEqual(mapped["post_id"], "TEST_DOC_123")
        self.assertEqual(mapped["title"], "A Test Article on Neural Networks")
        self.assertEqual(mapped["body"], "Intro sentence. Conclusion sentence.")
        self.assertEqual(mapped["abstract"], "Test abstract text.")
        self.assertEqual(mapped["publication_year"], 2021)
        # Check original keywords vs normalized tags
        self.assertIn('"Machine Learning"', mapped["original_keywords"])
        self.assertIn('"machine learning"', mapped["tags"])


if __name__ == "__main__":
    unittest.main()
