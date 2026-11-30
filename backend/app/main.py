"""FastAPI Application entrypoint for Persevex Content Intelligence Platform.

Persevex AI/ML Internship - Milestone 6A
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.api.endpoints import router as api_router
from backend.app.database import init_db
from src.models.tfidf_ovr import TfidfOvRModel

MODEL_PATH = PROJECT_ROOT / "models_saved" / "tfidf_ovr_model.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context manager: Load model once at startup and initialize database."""
    app.state.start_time = time.time()
    if not getattr(app.state, "db_path", None):
        app.state.db_path = None  # Uses default data/app.db

    # Initialize SQLite database tables
    try:
        init_db(app.state.db_path)
        print("[FastAPI Backend] SQLite database initialized successfully.")
    except Exception as err:
        print(f"[FastAPI Backend] WARNING: SQLite database initialization failed: {err}")

    # Load production model once into memory
    # Sentence Transformers model is explicitly excluded to keep API sub-10ms and lightweight
    print(f"[FastAPI Backend] Loading production model from: {MODEL_PATH}...")
    try:
        if MODEL_PATH.exists():
            model = TfidfOvRModel.load(MODEL_PATH)
            app.state.model = model
            print(
                f"[FastAPI Backend] Model loaded successfully! "
                f"(Classes: {len(model.categories)}, Fitted: {model.is_fitted}, "
                f"Tuned: {model.is_threshold_tuned})"
            )
        else:
            print(f"[FastAPI Backend] ERROR: Model artifact not found at {MODEL_PATH}")
            app.state.model = None
    except Exception as err:
        print(f"[FastAPI Backend] ERROR loading model: {err}")
        app.state.model = None

    yield

    # Clean shutdown
    print("[FastAPI Backend] Shutting down service.")


app = FastAPI(
    title="Persevex Content Intelligence API",
    description="Automated Content Tagging for Blogs - Multi-label Scopus Subject Area Classification",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Configure CORS for Vite React frontend
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=r"http://localhost:\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(api_router)


@app.get("/", tags=["Root"])
def root_status() -> dict[str, str]:
    """Root status endpoint."""
    return {
        "service": "Persevex Content Intelligence Platform API",
        "status": "online",
        "docs": "/docs",
        "health": "/api/health",
        "taxonomy": "/api/taxonomy",
        "predict": "/api/predict",
        "review_queue": "/api/review-queue",
    }
