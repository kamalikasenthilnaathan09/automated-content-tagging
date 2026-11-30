"""End-to-End integration verification script for Milestone 6B.

Simulates frontend interactions against the FastAPI backend service:
1. Health check (GET /api/health)
2. Taxonomy query (GET /api/taxonomy)
3. Prediction generation (POST /api/predict)
4. Short content review queue trigger (POST /api/predict)
5. Review queue inspection (GET /api/review-queue)
6. Editorial decision submission (POST /api/review-queue/{id}/decision)
7. State verification in SQLite database
"""

import os
import shutil
import sys
import tempfile
import json
from pathlib import Path
from fastapi.testclient import TestClient

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import init_db
from backend.app.main import app

def run_e2e_verification():
    print("=" * 70)
    print("PERSEVEX CONTENT INTELLIGENCE - MILESTONE 6B E2E INTEGRATION TEST")
    print("=" * 70)

    # Use an isolated temporary SQLite database so tests never touch production data/app.db
    temp_dir = tempfile.mkdtemp(prefix="persevex_e2e_")
    test_db_path = Path(temp_dir) / "test_e2e_app.db"
    init_db(test_db_path)
    print(f"[Setup] Isolated test database initialized: {test_db_path}")

    app.state.db_path = test_db_path
    client_cm = TestClient(app)
    client = client_cm.__enter__()
    app.state.db_path = test_db_path
    try:
        # 1. Test Health Endpoint
        print("\n[Step 1] Verifying Backend Health (/api/health)...")
        res = client.get("/api/health")
        assert res.status_code == 200, f"Expected 200, got {res.status_code}"
        health_data = res.json()
        print(f" -> Status: {health_data['status']}")
        print(f" -> Model Loaded: {health_data['model_loaded']}")
        print(f" -> Model Name: {health_data['model_name']}")
        print(f" -> Taxonomy Size: {health_data['taxonomy_size']}")
        print(f" -> Uptime: {health_data['uptime_seconds']}s")
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert health_data["taxonomy_size"] == 20

        # 2. Test Taxonomy Endpoint
        print("\n[Step 2] Verifying Taxonomy Metadata (/api/taxonomy)...")
        res = client.get("/api/taxonomy")
        assert res.status_code == 200
        tax_data = res.json()
        print(f" -> Total Categories: {tax_data['total_categories']}")
        sample_cat = tax_data["categories"][0]
        print(f" -> Sample Category: {sample_cat['code']} - {sample_cat['name']}")
        assert tax_data["total_categories"] == 20
        assert len(tax_data["categories"]) == 20

        # 3. Test High-Confidence Prediction
        print("\n[Step 3] Testing Standard Article Prediction (/api/predict)...")
        cs_article = {
            "title": "Deep Convolutional Neural Networks for Automated Image Classification",
            "body": (
                "We present a novel deep learning framework utilizing convolutional neural networks "
                "and residual connections to optimize image classification across large-scale datasets. "
                "Our algorithmic implementation utilizes GPU accelerated tensor pipelines, backpropagation "
                "with adaptive gradient descent, and cross-entropy loss functions to achieve state-of-the-art "
                "computational efficiency, memory utilization, and classification accuracy across standard benchmarks."
            )
        }
        res = client.post("/api/predict", json=cs_article)
        assert res.status_code == 200
        pred_data = res.json()
        print(f" -> Article ID: #{pred_data['article_id']}")
        print(f" -> Word Count: {pred_data['word_count']} words")
        print(f" -> Top Confidence: {pred_data['top_confidence']:.4f}")
        print(f" -> Review Recommended: {pred_data['review_recommended']}")
        print(f" -> Tags Generated ({len(pred_data['predicted_tags'])}):")
        for t in pred_data["predicted_tags"]:
            print(f"     * [{t['code']}] {t['name']} - Score: {t['score']:.4f} (Threshold: {t['threshold']:.2f})")
        assert pred_data["article_id"] is not None
        assert len(pred_data["predicted_tags"]) > 0

        # 4. Test Low-Confidence / Short Content (Triggers Editorial Review)
        print("\n[Step 4] Testing Short Content Triggering Review Queue (/api/predict)...")
        short_article = {
            "title": "Brief Note on Data",
            "body": "Quick preliminary summary of initial observational data collected."
        }
        res = client.post("/api/predict", json=short_article)
        assert res.status_code == 200
        short_data = res.json()
        queued_id = short_data["article_id"]
        print(f" -> Queued Article ID: #{queued_id}")
        print(f" -> Word Count: {short_data['word_count']} words (< 50 words)")
        print(f" -> Review Recommended: {short_data['review_recommended']}")
        print(f" -> Review Reason: {short_data['review_reason']}")
        assert short_data["review_recommended"] is True

        # 5. Test Review Queue Retrieval
        print("\n[Step 5] Inspecting Review Queue (/api/review-queue?status=pending)...")
        res = client.get("/api/review-queue?status=pending")
        assert res.status_code == 200
        pending_items = res.json()
        print(f" -> Pending Items Found: {len(pending_items)}")
        matching = [i for i in pending_items if i["id"] == queued_id]
        assert len(matching) == 1, f"Article #{queued_id} not found in pending queue"
        item = matching[0]
        print(f" -> Retrieved Queued Article: #{item['id']} '{item['title']}'")
        print(f" -> Status: {item['status']}")
        print(f" -> Review Reason: {item['review_reason']}")

        # 6. Test Editorial Decision Submission
        print(f"\n[Step 6] Submitting Editor Decision for Article #{queued_id} (/api/review-queue/{queued_id}/decision)...")
        decision_payload = {
            "decision": "approved",
            "accepted_tags": ["COMP", "MATH"],
            "rejected_tags": [],
            "notes": "Verified by senior ML content editor; content is brief note on math/CS data."
        }
        res = client.post(f"/api/review-queue/{queued_id}/decision", json=decision_payload)
        assert res.status_code == 200
        dec_result = res.json()
        print(f" -> Success: {dec_result['success']}")
        print(f" -> Status: {dec_result['status']}")
        print(f" -> Message: {dec_result['message']}")
        assert dec_result["success"] is True
        assert dec_result["status"] == "approved"

        # 7. Verify Queue Transition in SQLite Storage
        print("\n[Step 7] Verifying State Transition in SQLite...")
        res = client.get("/api/review-queue?status=pending")
        pending_now = [i for i in res.json() if i["id"] == queued_id]
        assert len(pending_now) == 0, "Article should no longer be in pending queue"
        print(f" -> Article #{queued_id} removed from pending queue: PASS")

        res = client.get("/api/review-queue?status=approved")
        approved_now = [i for i in res.json() if i["id"] == queued_id]
        assert len(approved_now) >= 1, "Article should be in approved queue"
        app_item = [i for i in approved_now if i["id"] == queued_id][0]
        print(f" -> Article #{queued_id} found in approved queue: PASS")
        print(f" -> Persisted Decisions: {app_item['editor_decisions']}")
        assert app_item["editor_decisions"]["decision"] == "approved"
        assert "COMP" in app_item["editor_decisions"]["accepted_tags"]

        # 8. Test Saved Articles History (GET /api/articles)
        print("\n[Step 8] Verifying Unconditional Saved Articles History (/api/articles)...")
        res = client.get("/api/articles?limit=50")
        assert res.status_code == 200
        all_articles = res.json()
        print(f" -> Total Articles Retrieved: {len(all_articles)}")
        all_ids = [a["id"] for a in all_articles]
        assert queued_id in all_ids, f"Article #{queued_id} must be in history"
        print(" -> All submitted articles retrieved regardless of status: PASS")

        # 9. Test Single Article Retrieval by ID (GET /api/articles/{id})
        print(f"\n[Step 9] Verifying Single Article Retrieval (/api/articles/{queued_id})...")
        res = client.get(f"/api/articles/{queued_id}")
        assert res.status_code == 200
        single_article = res.json()
        print(f" -> Retrieved Article: #{single_article['id']} '{single_article['title']}'")
        print(f" -> Status: {single_article['status']}")
        print(f" -> Word Count: {single_article['word_count']}")
        assert single_article["id"] == queued_id
        assert single_article["title"] == short_article["title"]
        print(" -> Single article lookup by ID: PASS")

    finally:
        client_cm.__exit__(None, None, None)
        app.state.db_path = None
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
            print(f"\n[Teardown] Isolated test database cleaned up.")

    print("\n" + "=" * 70)
    print("ALL 7 END-TO-END VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    run_e2e_verification()
