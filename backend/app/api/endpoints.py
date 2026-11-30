"""API route endpoints for Automated Content Tagging service.

Persevex AI/ML Internship - Milestone 6A
Endpoints:
- GET  /api/health
- GET  /api/taxonomy
- POST /api/predict
- GET  /api/review-queue
- POST /api/review-queue/{id}/decision
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, status

from backend.app.database import (
    get_all_articles,
    get_article_by_id,
    get_review_queue,
    save_article,
    update_editor_decision,
)
from backend.app.schemas import (
    DecisionRequest,
    DecisionResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ReviewItem,
    TagSuggestion,
    TaxonomyCategory,
    TaxonomyResponse,
)
from src.taxonomy.scopus_taxonomy import (
    APPROVED_20_SCOPUS_CATEGORIES,
    SCOPUS_SUBJECT_AREAS,
    get_scopus_name,
)

router = APIRouter(prefix="/api", tags=["Content Intelligence"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health and model load status",
)
def get_health(request: Request) -> HealthResponse:
    """Return application operational status, loaded model status, and uptime."""
    model = getattr(request.app.state, "model", None)
    start_time = getattr(request.app.state, "start_time", time.time())
    uptime = round(time.time() - start_time, 2)

    model_loaded = model is not None and getattr(model, "is_fitted", False)
    model_name = "TF-IDF + One-vs-Rest Logistic Regression" if model_loaded else "None"

    return HealthResponse(
        status="ok",
        model_loaded=model_loaded,
        model_name=model_name,
        model_version="1.0.0",
        taxonomy_size=len(APPROVED_20_SCOPUS_CATEGORIES),
        uptime_seconds=uptime,
    )


@router.get(
    "/taxonomy",
    response_model=TaxonomyResponse,
    summary="Retrieve approved 20 Scopus classification categories",
)
def get_taxonomy() -> TaxonomyResponse:
    """Return all 20 approved Scopus Subject Area categories with metadata."""
    category_list = []
    for code in APPROVED_20_SCOPUS_CATEGORIES:
        info = SCOPUS_SUBJECT_AREAS.get(code, {})
        category_list.append(
            TaxonomyCategory(
                code=code,
                name=info.get("name", code),
                description=info.get("description", ""),
                asjc_range=list(info.get("asjc_range", [0, 0])),
            )
        )

    return TaxonomyResponse(
        total_categories=len(category_list),
        categories=category_list,
    )


@router.post(
    "/predict",
    response_model=PredictResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict multi-label tags for an article",
)
def predict_tags(request: Request, payload: PredictRequest) -> PredictResponse:
    """Accept article title and body, run production TF-IDF model, and return ranked tags.

    - Validates empty and whitespace-only inputs.
    - Generates up to 5 approved tag suggestions, ranked by decision score.
    - Evaluates editorial review requirements with clear explanations.
    - Persists submission to SQLite database.
    """
    clean_title = (payload.title or "").strip()
    clean_body = (payload.body or "").strip()

    if not clean_title:
        raise HTTPException(
            status_code=422,
            detail="Article title is required and cannot be empty or whitespace only.",
        )
    if not clean_body:
        raise HTTPException(
            status_code=422,
            detail="Article body is required and cannot be empty or whitespace only.",
        )

    model = getattr(request.app.state, "model", None)
    if model is None or not getattr(model, "is_fitted", False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Production tagging model is not currently initialized.",
        )

    # Calculate word count
    word_count = len(clean_title.split()) + len(clean_body.split())

    # Run inference using existing production TF-IDF model
    # Uses validation-tuned thresholds and existing prediction logic
    pred_res = model.predict(title=clean_title, body=clean_body, max_tags=5, use_thresholds=True)

    # Format tag suggestions directly from model's predicted_tags
    # These are already threshold-filtered and ranked descending by score up to max_tags
    suggestions: list[TagSuggestion] = []
    for tag_code in pred_res.get("predicted_tags", []):
        score = pred_res["all_scores"].get(tag_code, 0.0)
        threshold = pred_res.get("thresholds_used", {}).get(tag_code, 0.50)
        suggestions.append(
            TagSuggestion(
                code=tag_code,
                name=get_scopus_name(tag_code),
                score=score,
                threshold=threshold,
            )
        )

    review_recommended = bool(pred_res.get("review_recommended", False))
    flags = pred_res.get("flags", {})

    # Formulate human-readable review reason
    review_reason = None
    if review_recommended:
        reasons = []
        if flags.get("is_low_confidence", False):
            top_conf = pred_res.get("top_confidence", 0.0)
            reasons.append(f"Model score below review gate ({top_conf:.2f} < 0.60)")
        if flags.get("is_short_content", False):
            reasons.append(f"Short article length: Articles containing fewer than 50 words are flagged for editorial review ({word_count} words < 50)")
        if len(suggestions) == 0:
            reasons.append("No tags exceeded decision threshold")
        review_reason = "; ".join(reasons) if reasons else "Manual review recommended by classifier"

    now_iso = datetime.now(timezone.utc).isoformat()

    # Persist article and predictions to SQLite database
    db_path = getattr(request.app.state, "db_path", None)
    article_record = {
        "title": clean_title,
        "body": clean_body,
        "word_count": word_count,
        "predicted_tags": [s.model_dump() for s in suggestions],
        "top_confidence": pred_res.get("top_confidence", 0.0),
        "review_recommended": review_recommended,
        "review_reason": review_reason,
        "status": "pending" if review_recommended else "approved",
    }
    try:
        article_id = save_article(article_record, db_path=db_path)
    except Exception:
        article_id = None

    return PredictResponse(
        article_id=article_id,
        title=clean_title,
        word_count=word_count,
        predicted_tags=suggestions,
        top_confidence=pred_res.get("top_confidence", 0.0),
        review_recommended=review_recommended,
        review_reason=review_reason,
        flags=flags,
        all_scores=pred_res.get("all_scores", {}),
        model_used=pred_res.get("model_name", "TfidfOneVsRestClassifier"),
        created_at=now_iso,
    )


def _format_review_item(r: dict[str, Any]) -> ReviewItem:
    """Standardize article database row into ReviewItem schema."""
    tags = [
        TagSuggestion(
            code=t.get("code", t.get("tag", "")),
            name=t.get("name", get_scopus_name(t.get("code", t.get("tag", "")))),
            score=float(t.get("score", 0.0)),
            threshold=float(t.get("threshold", 0.50)),
        )
        for t in r.get("predicted_tags", [])
    ]
    return ReviewItem(
        id=r["id"],
        title=r["title"],
        body=r["body"],
        word_count=r["word_count"],
        predicted_tags=tags,
        top_confidence=float(r["top_confidence"]),
        review_recommended=bool(r["review_recommended"]),
        review_reason=r.get("review_reason"),
        status=r["status"],
        editor_decisions=r.get("editor_decisions"),
        created_at=r["created_at"],
        reviewed_at=r.get("reviewed_at"),
    )


@router.get(
    "/articles",
    response_model=list[ReviewItem],
    summary="Retrieve all submitted articles history with optional search",
)
def get_articles_history(
    request: Request,
    limit: int = Query(50, ge=1, le=200, description="Max number of articles to return"),
    q: str | None = Query(None, description="Optional search query across title, body, ID, or predicted tags"),
) -> list[ReviewItem]:
    """Return all submitted articles and their predictions regardless of review status."""
    db_path = getattr(request.app.state, "db_path", None)
    rows = get_all_articles(limit=limit, q=q, db_path=db_path)
    return [_format_review_item(r) for r in rows]


@router.get(
    "/articles/{article_id}",
    response_model=ReviewItem,
    summary="Retrieve single article record by ID",
)
def get_article(
    request: Request,
    article_id: int,
) -> ReviewItem:
    """Return a single article record and its predictions by ID."""
    db_path = getattr(request.app.state, "db_path", None)
    row = get_article_by_id(article_id, db_path=db_path)
    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Article record with ID {article_id} not found in database.",
        )
    return _format_review_item(row)


@router.get(
    "/review-queue",
    response_model=list[ReviewItem],
    summary="Retrieve articles awaiting editorial review",
)
def get_articles_review_queue(
    request: Request,
    status_filter: str | None = Query(
        "pending",
        alias="status",
        description="Filter status: 'pending', 'approved', 'rejected', or 'all'",
    ),
) -> list[ReviewItem]:
    """Return list of articles awaiting human editorial review from SQLite storage."""
    db_path = getattr(request.app.state, "db_path", None)
    rows = get_review_queue(status=status_filter, db_path=db_path)
    return [_format_review_item(r) for r in rows]


@router.post(
    "/review-queue/{article_id}/decision",
    response_model=DecisionResponse,
    summary="Submit editor decision on review queue article",
)
def submit_decision(
    request: Request,
    article_id: int,
    decision_payload: DecisionRequest,
) -> DecisionResponse:
    """Accept or reject suggested tags and save the editor's decisions to SQLite."""
    valid_decisions = {"approved", "rejected"}
    if decision_payload.decision.lower() not in valid_decisions:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid decision '{decision_payload.decision}'. Must be 'approved' or 'rejected'.",
        )

    db_path = getattr(request.app.state, "db_path", None)
    existing = get_article_by_id(article_id, db_path=db_path)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Article record with ID {article_id} not found in database.",
        )

    success = update_editor_decision(
        article_id=article_id,
        decision=decision_payload.decision,
        accepted_tags=decision_payload.accepted_tags,
        rejected_tags=decision_payload.rejected_tags,
        notes=decision_payload.notes,
        db_path=db_path,
    )

    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update article decision in storage.",
        )

    return DecisionResponse(
        success=True,
        article_id=article_id,
        status=decision_payload.decision.lower(),
        message=f"Editor decision '{decision_payload.decision.lower()}' successfully saved for article #{article_id}.",
    )
