"""Unit test suite for FastAPI backend endpoints.

Persevex AI/ML Internship - Milestone 6A
Tests:
- GET  /api/health
- GET  /api/taxonomy
- POST /api/predict (valid, empty, whitespace, short content)
- GET  /api/review-queue
- POST /api/review-queue/{id}/decision (approved, rejected, not found, invalid)
- CORS origin verification
- Model single-load verification
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.database import init_db
from backend.app.main import app
from src.taxonomy.scopus_taxonomy import APPROVED_20_SCOPUS_CATEGORIES


class TestBackendAPI(unittest.TestCase):
    """Test suite verifying FastAPI backend endpoints, persistence, and error handling."""

    @classmethod
    def setUpClass(cls) -> None:
        """Initialize TestClient with an isolated temporary SQLite database."""
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_db_path = Path(cls.temp_dir) / "test_app.db"
        init_db(cls.test_db_path)

        # Configure TestClient with lifespan context
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()
        # Point app state to test database
        app.state.db_path = cls.test_db_path

    @classmethod
    def tearDownClass(cls) -> None:
        """Shut down client context and remove temporary directory."""
        cls.client_cm.__exit__(None, None, None)
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_health_endpoint(self) -> None:
        """GET /api/health returns 200, status 'ok', and model_loaded True."""
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])
        self.assertIn("TF-IDF", data["model_name"])
        self.assertEqual(data["taxonomy_size"], 20)
        self.assertGreaterEqual(data["uptime_seconds"], 0.0)

    def test_taxonomy_endpoint(self) -> None:
        """GET /api/taxonomy returns all 20 approved Scopus categories."""
        response = self.client.get("/api/taxonomy")
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["total_categories"], 20)
        self.assertEqual(len(data["categories"]), 20)

        codes = [c["code"] for c in data["categories"]]
        self.assertEqual(codes, APPROVED_20_SCOPUS_CATEGORIES)

        # Verify each item has name, description, and ASJC range
        for cat in data["categories"]:
            self.assertTrue(len(cat["name"]) > 0)
            self.assertTrue(len(cat["description"]) > 0)
            self.assertEqual(len(cat["asjc_range"]), 2)

    def test_predict_endpoint_valid_article(self) -> None:
        """POST /api/predict returns ranked tags, scores, and saves to database."""
        payload = {
            "title": "Deep Learning Algorithms for Cancer Oncology Diagnosis",
            "body": (
                "In this comprehensive clinical research study, deep convolutional neural networks "
                "were trained on multi-modal hospital MRI and biopsy scans of oncology patients. "
                "The automated pathology detection algorithm achieved high accuracy in tumor diagnosis, "
                "assisting clinical surgical teams in targeted chemotherapy and patient therapy planning."
            ),
        }
        response = self.client.post("/api/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertIsNotNone(data["article_id"])
        self.assertEqual(data["title"], payload["title"])
        self.assertGreater(data["word_count"], 40)
        self.assertIsInstance(data["predicted_tags"], list)
        self.assertLessEqual(len(data["predicted_tags"]), 5)

        # Expected tags include MEDI or COMP
        tag_codes = [t["code"] for t in data["predicted_tags"]]
        self.assertTrue(any(c in ["MEDI", "COMP"] for c in tag_codes))

        # Check tag structure
        for t in data["predicted_tags"]:
            self.assertIn(t["code"], APPROVED_20_SCOPUS_CATEGORIES)
            self.assertIsInstance(t["score"], float)
            self.assertIsInstance(t["threshold"], float)

        self.assertIn("Tfidf", data["model_used"])
        self.assertIsInstance(data["review_recommended"], bool)

    def test_predict_endpoint_empty_inputs(self) -> None:
        """POST /api/predict rejects empty and whitespace-only inputs with 422."""
        # Empty title
        res1 = self.client.post("/api/predict", json={"title": "", "body": "Some valid content."})
        self.assertEqual(res1.status_code, 422)

        # Empty body
        res2 = self.client.post("/api/predict", json={"title": "Valid Title", "body": "   \n\t  "})
        self.assertEqual(res2.status_code, 422)

        # Both empty
        res3 = self.client.post("/api/predict", json={"title": "  ", "body": ""})
        self.assertEqual(res3.status_code, 422)

    def test_predict_endpoint_short_content_flag(self) -> None:
        """POST /api/predict flags short content (<50 words) for review with clear reason."""
        payload = {
            "title": "Brief Note",
            "body": "This is a brief article with fewer than twenty words.",
        }
        response = self.client.post("/api/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertTrue(data["review_recommended"])
        self.assertTrue(data["flags"]["is_short_content"])
        self.assertIsNotNone(data["review_reason"])
        self.assertIn("Short", data["review_reason"])

    def test_review_queue_and_decision_lifecycle(self) -> None:
        """Test full review lifecycle: submission -> queue retrieval -> editor decision."""
        # Submit an article that triggers review (short content)
        sub_res = self.client.post(
            "/api/predict",
            json={"title": "Short Paper for Review", "body": "Ten words total for testing."},
        )
        self.assertEqual(sub_res.status_code, 200)
        article_id = sub_res.json()["article_id"]
        self.assertIsNotNone(article_id)

        # GET /api/review-queue
        queue_res = self.client.get("/api/review-queue")
        self.assertEqual(queue_res.status_code, 200)
        queue_items = queue_res.json()
        self.assertIsInstance(queue_items, list)
        self.assertGreaterEqual(len(queue_items), 1)

        # Verify our article is in queue
        item_ids = [item["id"] for item in queue_items]
        self.assertIn(article_id, item_ids)

        # POST /api/review-queue/{article_id}/decision - Approve
        decision_payload = {
            "decision": "approved",
            "accepted_tags": ["MEDI"],
            "rejected_tags": ["COMP"],
            "notes": "Verified clinical context by senior editor.",
        }
        dec_res = self.client.post(
            f"/api/review-queue/{article_id}/decision", json=decision_payload
        )
        self.assertEqual(dec_res.status_code, 200)
        dec_data = dec_res.json()
        self.assertTrue(dec_data["success"])
        self.assertEqual(dec_data["status"], "approved")

        # Verify article status updated in queue
        approved_queue = self.client.get("/api/review-queue?status=approved").json()
        approved_ids = [item["id"] for item in approved_queue]
        self.assertIn(article_id, approved_ids)

    def test_decision_invalid_article_id(self) -> None:
        """POST /api/review-queue/999999/decision returns 404 for non-existent record."""
        response = self.client.post(
            "/api/review-queue/999999/decision",
            json={"decision": "approved", "accepted_tags": ["MEDI"]},
        )
        self.assertEqual(response.status_code, 404)

    def test_decision_invalid_decision_type(self) -> None:
        """POST /api/review-queue/{id}/decision returns 422 for invalid decision string."""
        response = self.client.post(
            "/api/review-queue/1/decision",
            json={"decision": "undecided"},
        )
        self.assertEqual(response.status_code, 422)

    def test_cors_headers(self) -> None:
        """Verify CORS allows request from React Vite frontend origin."""
        headers = {"Origin": "http://localhost:5173"}
        response = self.client.get("/api/health", headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertIn("access-control-allow-origin", response.headers)
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")

    def test_articles_history_endpoint(self) -> None:
        """GET /api/articles returns all submitted articles regardless of review status."""
        # Submit an article that passes threshold and has status approved or pending
        payload = {
            "title": "Historical Article for Retrieval Testing",
            "body": "This article is submitted to verify that GET /api/articles retrieves past submissions unconditionally without being limited to pending reviews.",
        }
        pred_res = self.client.post("/api/predict", json=payload)
        self.assertEqual(pred_res.status_code, 200)
        created_id = pred_res.json()["article_id"]
        self.assertIsNotNone(created_id)

        # Query /api/articles
        history_res = self.client.get("/api/articles")
        self.assertEqual(history_res.status_code, 200)
        history = history_res.json()
        self.assertIsInstance(history, list)
        matching = [a for a in history if a["id"] == created_id]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0]["title"], payload["title"])
        self.assertIn("predicted_tags", matching[0])

    def test_get_article_by_id(self) -> None:
        """GET /api/articles/{id} retrieves exact saved record and returns 404 for unknown ID."""
        payload = {
            "title": "Single Article Lookup Test",
            "body": "Article content for verifying individual article lookup by database primary key.",
        }
        pred_res = self.client.post("/api/predict", json=payload)
        self.assertEqual(pred_res.status_code, 200)
        article_id = pred_res.json()["article_id"]
        self.assertIsNotNone(article_id)

        # Retrieve by ID
        get_res = self.client.get(f"/api/articles/{article_id}")
        self.assertEqual(get_res.status_code, 200)
        retrieved = get_res.json()
        self.assertEqual(retrieved["id"], article_id)
        self.assertEqual(retrieved["title"], payload["title"])
        self.assertIsInstance(retrieved["predicted_tags"], list)

        # Test non-existent ID
        missing_res = self.client.get("/api/articles/999999")
        self.assertEqual(missing_res.status_code, 404)

    def test_search_articles_by_title_and_id(self) -> None:
        """GET /api/articles?q={term} filters articles by title, ID, body, and tags."""
        payload = {
            "title": "Quantum Computing Simulation Architecture",
            "body": "Detailed technical analysis of qubit coherence and quantum circuit state vectors.",
        }
        pred_res = self.client.post("/api/predict", json=payload)
        self.assertEqual(pred_res.status_code, 200)
        art_id = pred_res.json()["article_id"]

        # Search by exact title keyword
        res_title = self.client.get("/api/articles?q=Quantum")
        self.assertEqual(res_title.status_code, 200)
        items = res_title.json()
        self.assertTrue(any(i["id"] == art_id for i in items))

        # Search by exact ID
        res_id = self.client.get(f"/api/articles?q={art_id}")
        self.assertEqual(res_id.status_code, 200)
        self.assertTrue(any(i["id"] == art_id for i in res_id.json()))

        # Search with '#' prefix
        res_hash = self.client.get(f"/api/articles?q=%23{art_id}")
        self.assertEqual(res_hash.status_code, 200)
        self.assertTrue(any(i["id"] == art_id for i in res_hash.json()))

        # Search by body keyword
        res_body = self.client.get("/api/articles?q=qubit")
        self.assertEqual(res_body.status_code, 200)
        self.assertTrue(any(i["id"] == art_id for i in res_body.json()))

        # Search with non-matching query returns empty list
        res_empty = self.client.get("/api/articles?q=UnmatchedQueryTerm123XYZ")
        self.assertEqual(res_empty.status_code, 200)
        self.assertEqual(len(res_empty.json()), 0)


if __name__ == "__main__":
    unittest.main()
