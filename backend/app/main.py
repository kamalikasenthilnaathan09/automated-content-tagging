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

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.api.endpoints import router as api_router
from backend.app.database import init_db
from src.models.tfidf_ovr import TfidfOvRModel

MODEL_PATH = PROJECT_ROOT / "models_saved" / "tfidf_ovr_model.joblib"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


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

# Configure CORS for Vite React frontend and deployed origins
default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
custom_origins = os.getenv("CORS_ORIGINS", "")
origins = default_origins + [o.strip() for o in custom_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=r"^https?://localhost:\d+|https://.*\.onrender\.com$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(api_router)


@app.get("/api", tags=["Root"])
def api_root_status() -> dict[str, str]:
    """API status and endpoint directory."""
    return {
        "service": "Persevex Content Intelligence Platform API",
        "status": "online",
        "docs": "/docs",
        "health": "/api/health",
        "taxonomy": "/api/taxonomy",
        "predict": "/api/predict",
        "review_queue": "/api/review-queue",
        "articles": "/api/articles",
    }


# Mount production React frontend build if present
if FRONTEND_DIST.exists():
    if (FRONTEND_DIST / "assets").exists():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")
    if (FRONTEND_DIST / "figures").exists():
        app.mount("/figures", StaticFiles(directory=FRONTEND_DIST / "figures"), name="figures")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        """Serve compiled frontend SPA and client-side routes, bypassing API and docs."""
        if full_path.startswith("api") or full_path in ("docs", "redoc", "openapi.json"):
            raise HTTPException(status_code=404, detail="Not Found")

        target = FRONTEND_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(target)
        return FileResponse(FRONTEND_DIST / "index.html")
else:
    @app.get("/", tags=["Root"])
    def root_status() -> dict[str, str]:
        """Root status endpoint when frontend build is not mounted."""
        return api_root_status()
