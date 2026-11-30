"""Pydantic data schemas for FastAPI Automated Content Tagging backend.

Persevex AI/ML Internship - Milestone 6A
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


# -----------------------------------------------------------------------------
# Health Schemas
# -----------------------------------------------------------------------------
class HealthResponse(BaseModel):
    """Health check response schema."""
    status: str = Field("ok", description="Application service status")
    model_loaded: bool = Field(..., description="Whether the production model is loaded in memory")
    model_name: str = Field(..., description="Name of the active production model")
    model_version: str = Field("1.0.0", description="Model version")
    taxonomy_size: int = Field(20, description="Number of approved categories")
    uptime_seconds: float = Field(..., description="Application uptime in seconds")


# -----------------------------------------------------------------------------
# Taxonomy Schemas
# -----------------------------------------------------------------------------
class TaxonomyCategory(BaseModel):
    """Single taxonomy category descriptor."""
    code: str = Field(..., description="Scopus ASJC category code (e.g. 'MEDI')")
    name: str = Field(..., description="Full human-readable subject area name")
    description: str = Field(..., description="Domain description")
    asjc_range: list[int] = Field(..., description="ASJC classification numeric code range")


class TaxonomyResponse(BaseModel):
    """Taxonomy list response schema."""
    total_categories: int = Field(20, description="Total number of approved categories")
    categories: list[TaxonomyCategory] = Field(..., description="List of approved Scopus categories")


# -----------------------------------------------------------------------------
# Prediction Schemas
# -----------------------------------------------------------------------------
class PredictRequest(BaseModel):
    """Article content submission for tag prediction."""
    title: str = Field(..., description="Article title (required, non-empty)")
    body: str = Field(..., description="Article body text or Markdown (required, non-empty)")

    class Config:
        json_schema_extra = {
            "example": {
                "title": "Machine Learning for Automated Brain Glioma Tumor Segmentation",
                "body": "In this clinical study, deep convolutional neural networks were trained on MRI scans of oncology patients to classify brain tumors and assess neurological outcomes."
            }
        }


class TagSuggestion(BaseModel):
    """Individual tag recommendation."""
    code: str = Field(..., description="Scopus ASJC category code")
    name: str = Field(..., description="Human-readable category name")
    score: float = Field(..., description="Model raw decision score")
    threshold: float = Field(..., description="Decision boundary threshold used for qualification")


class PredictResponse(BaseModel):
    """Prediction output schema."""
    article_id: int | None = Field(None, description="Database primary key if persisted")
    title: str = Field(..., description="Article title")
    word_count: int = Field(..., description="Total word count (title + body)")
    predicted_tags: list[TagSuggestion] = Field(..., description="Top tag recommendations (up to 5), ranked by score")
    top_confidence: float = Field(..., description="Highest model decision score across all categories")
    review_recommended: bool = Field(..., description="Whether human editorial review is required")
    review_reason: str | None = Field(None, description="Explanation when review is recommended")
    flags: dict[str, bool] = Field(..., description="Operational status flags (low confidence, short content, empty)")
    all_scores: dict[str, float] = Field(..., description="Raw decision scores for all 20 Scopus categories")
    model_used: str = Field(..., description="Active production model identifier")
    created_at: str = Field(..., description="ISO 8601 timestamp of prediction")


# -----------------------------------------------------------------------------
# Review Queue & Persistence Schemas
# -----------------------------------------------------------------------------
class ReviewItem(BaseModel):
    """Article record in the editorial review queue."""
    id: int = Field(..., description="Unique article record ID")
    title: str = Field(..., description="Article title")
    body: str = Field(..., description="Article body content")
    word_count: int = Field(..., description="Word count")
    predicted_tags: list[TagSuggestion] = Field(..., description="Predicted tag suggestions")
    top_confidence: float = Field(..., description="Top model confidence")
    review_recommended: bool = Field(..., description="Review recommended status")
    review_reason: str | None = Field(None, description="Review reason")
    status: str = Field(..., description="Review status ('pending', 'approved', 'rejected')")
    editor_decisions: dict[str, Any] | None = Field(None, description="Editor decision details")
    created_at: str = Field(..., description="Creation ISO timestamp")
    reviewed_at: str | None = Field(None, description="Decision ISO timestamp if reviewed")


class DecisionRequest(BaseModel):
    """Editor decision on an article in the review queue."""
    decision: str = Field(..., description="Decision: 'approved' or 'rejected'")
    accepted_tags: list[str] = Field(default_factory=list, description="List of approved tag codes")
    rejected_tags: list[str] = Field(default_factory=list, description="List of rejected tag codes")
    notes: str | None = Field(None, description="Optional editor notes or feedback")

    class Config:
        json_schema_extra = {
            "example": {
                "decision": "approved",
                "accepted_tags": ["MEDI", "NEUR"],
                "rejected_tags": ["COMP"],
                "notes": "Validated clinical oncology focus."
            }
        }


class DecisionResponse(BaseModel):
    """Response confirming editor decision persistence."""
    success: bool = Field(..., description="Whether the decision was saved successfully")
    article_id: int = Field(..., description="ID of the updated article record")
    status: str = Field(..., description="New review status ('approved' or 'rejected')")
    message: str = Field(..., description="Status message")
