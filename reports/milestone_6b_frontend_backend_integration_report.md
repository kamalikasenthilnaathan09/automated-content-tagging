# Milestone 6B: React + FastAPI End-to-End Integration Report

**Project**: Automated Content Tagging for Blogs  
**Organization**: Persevex AI/ML Internship  
**Date**: November 28, 2026  
**Status**: Completed & Verified  

---

## 1. Executive Summary

Milestone 6B establishes end-to-end integration between the **React 19 + Vite frontend** (`frontend/`) and the **FastAPI backend** (`backend/app/main.py`), powered by the production machine learning model: **Model 2 (TF-IDF + One-vs-Rest Logistic Regression)** and backed by local **SQLite database persistence** (`data/app.db`).

All user-facing workflows are operational without mock predictions or fabricated editorial queue records. The system adheres to Persevex ML integrity standards:
1. **Live Model Inference**: The Article Tagging Studio directly routes article text to `POST /api/predict`, receiving real ranked tags with calibrated decision thresholds and confidence scores.
2. **Automated Review Flagging**: Articles triggering editorial policies (prediction confidence $< 0.60$ or article length $< 50$ words) are queued into SQLite storage with human-readable rationale strings.
3. **Editorial Moderation & Audit Persistence**: The Tag Review Queue loads pending articles live from `GET /api/review-queue`, allows one-click tag acceptance/rejection, custom taxonomy addition, and notes submission via `POST /api/review-queue/{id}/decision`, with transitions immediately persisted in SQLite.
4. **Client-Side Export**: Both prediction outputs and editorial review queues provide real-time CSV and JSON export capabilities.
5. **System Telemetry & Health**: Application headers and sidebars display live backend health indicators (`GET /api/health`), tracking server uptime, loaded model status, and the 20 approved Scopus subject area taxonomy categories (`GET /api/taxonomy`).

---

## 2. Integration Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│               PERSEVEX CONTENT INTELLIGENCE PLATFORM                   │
├────────────────────────────────────────────────────────────────────────┤
│  React + Vite Frontend (Port 5173)                                     │
│  ├── MainLayout: Live Backend Health Pill & SQLite Status              │
│  ├── Dashboard: Real Corpus Telemetry (2,000 articles) & Queue Stats   │
│  ├── Article Tagging: Live Inference Console & Review Warnings         │
│  └── Tag Review Queue: Moderation Workspace & Audit Actions            │
└────────────────────────────────────┬───────────────────────────────────┘
                                     │ HTTP REST (fetch)
                                     │ Base URL: http://localhost:8000/api
┌────────────────────────────────────▼───────────────────────────────────┐
│  FastAPI Backend Service (Port 8000)                                   │
│  ├── GET  /api/health            -> Server status, model & uptime     │
│  ├── GET  /api/taxonomy          -> 20 approved Scopus ASJC categories │
│  ├── POST /api/predict           -> TF-IDF OvR inference & flagging   │
│  ├── GET  /api/review-queue      -> Status filtering (pending/all/...) │
│  └── POST /api/review-queue/{id}/decision -> Moderation persistence    │
└──────────────────┬─────────────────────────────────┬───────────────────┘
                   │                                 │
                   ▼                                 ▼
┌───────────────────────────────────┐ ┌──────────────────────────────────┐
│  Production Model Artifact        │ │  SQLite Database (data/app.db)   │
│  models_saved/tfidf_ovr_model.job │ │  ├── articles                    │
│  ├── 20 Scopus OvR Classifiers    │ │  ├── predicted_tags              │
│  └── Validation-Tuned Thresholds  │ │  └── editor_decisions (audit)    │
└───────────────────────────────────┘ └──────────────────────────────────┘
```

---

## 3. Files Created and Modified

| File Path | Action | Description |
|:---|:---:|:---|
| `frontend/src/services/api.js` | **Created / Implemented** | Full-featured API client: `checkHealth`, `getTaxonomy`, `predictTags`, `getReviewQueue`, `submitEditorDecision`, `submitEditorFeedback`, plus client-side `exportToCsv` and `exportToJson` utilities. |
| `frontend/src/pages/ArticleTagging.jsx` | **Modified** | Connected to live `predictTags` API; enabled "Predict Tags" button; added loading spinner state; rendered dynamic tag cards with confidence bars, decision thresholds, review status callouts, and CSV/JSON export. |
| `frontend/src/pages/TagReview.jsx` | **Modified** | Connected to live `getReviewQueue` API; implemented tab filtering (`pending`, `all`, `approved`, `rejected`) with dynamic count badges; added Review Detail modal with approve/reject tag toggles, notes textarea, SQLite decision submission, and CSV/JSON export. Zero fabricated records. |
| `frontend/src/layouts/MainLayout.jsx` | **Modified** | Added live backend health polling (`checkHealth`) displaying dynamic status pills (`Backend Online • TF-IDF` vs `Backend Offline`) in the sidebar footer with model metadata and uptime tooltips. |
| `frontend/src/pages/Dashboard.jsx` | **Modified** | Wired to live health and review queue telemetry; displays 2,000 corpus article baseline, active review counters, real recent articles table, and benchmark pipeline cards. |
| `scripts/test_e2e_integration.py` | **Created** | Comprehensive 7-step automated end-to-end integration test suite verifying health, taxonomy, prediction, review flagging, queue retrieval, decision submission, and SQLite persistence. |
| `reports/milestone_6b_frontend_backend_integration_report.md` | **Created** | Formal milestone completion report documenting architecture, verification results, commands, and limitations. |

---

## 4. Exact Startup Commands

### Prerequisites
- Python 3.10+ with project virtual environment (`.venv`)
- Node.js v18+ and npm

### 1. Launch FastAPI Backend
From the project root:
```bash
# Activate virtual environment and run uvicorn server on port 8000
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
*Expected Console Output:*
```text
[FastAPI Backend] SQLite database initialized successfully.
[FastAPI Backend] Loading production model from: ...\models_saved\tfidf_ovr_model.joblib...
[FastAPI Backend] Model loaded successfully! (Classes: 20, Fitted: True, Tuned: True)
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

### 2. Launch React Frontend
From the `frontend/` directory:
```bash
cd frontend
npm.cmd run dev
```
*Expected Console Output:*
```text
  VITE v5.4.21  ready in 320 ms

  ➜  Local:   http://localhost:5173/
  ➜  Network: use --host to expose
```

---

## 5. Production Build Results

The React application was validated for production deployment by executing `npm.cmd run build` inside `frontend/`:

```text
> automated-content-tagging-frontend@0.1.0 build
> vite build

vite v5.4.21 building for production...
transforming...
✓ 1574 modules transformed.
rendering chunks...
computing gzip size...
dist/index.html                   0.73 kB │ gzip:  0.40 kB
dist/assets/index-BHlL3Hgm.css   17.69 kB │ gzip:  3.94 kB
dist/assets/index-BWtWkeyx.js   261.46 kB │ gzip: 75.42 kB
✓ built in 4.04s
```

- **Compilation Status**: Zero errors, zero warnings.
- **Bundle Efficiency**: JavaScript core bundle is 75.42 kB gzipped; CSS stylesheet is 3.94 kB gzipped.

---

## 6. End-to-End Verification and Test Results

### 1. Automated Integration Verification (`scripts/test_e2e_integration.py`)
A comprehensive end-to-end verification script was executed against the running application stack:

| Step | Endpoint Tested | Payload / Condition | Observed Behavior | Status |
|:---:|:---|:---|:---|:---:|
| 1 | `GET /api/health` | Service health query | Returned `status: ok`, `model_loaded: true`, `model_name: TF-IDF + One-vs-Rest Logistic Regression`, `taxonomy_size: 20`. | **PASS** |
| 2 | `GET /api/taxonomy` | Category metadata query | Returned 20 approved Scopus ASJC categories with codes, names, and descriptions. | **PASS** |
| 3 | `POST /api/predict` | 59-word CS article | Generated article `#3`, word count 59, top confidence 0.7354, tagged with `MULT` (score 0.7354 vs threshold 0.55), `review_recommended: false`. | **PASS** |
| 4 | `POST /api/predict` | 12-word short note | Generated article `#4`, word count 12, flagged with `review_recommended: true`, `review_reason: Short article length (12 words < 50)`. | **PASS** |
| 5 | `GET /api/review-queue?status=pending` | Inspect pending queue | Successfully retrieved article `#4` with `status: pending` and review reason intact. | **PASS** |
| 6 | `POST /api/review-queue/4/decision` | Editor decision submission | Approved article `#4` with accepted tags `['COMP', 'MATH']` and rationale notes. Returned `success: true`. | **PASS** |
| 7 | `GET /api/review-queue` | SQLite state transition | Article `#4` verified removed from pending queue and present in approved queue with complete audit trail. | **PASS** |

### 2. Full Modular Test Discovery
All 80 project unit and integration tests across 7 test suites pass without regression:
```text
Ran 80 tests in 7.851s
OK
```
Included test suites:
- `tests/test_backend_api.py` (FastAPI endpoints, validation, review queue, error handling)
- `tests/test_create_splits.py` (Data splitting reproducibility and schema)
- `tests/test_evaluation.py` (Evaluation metrics: micro/macro F1, Hamming loss)
- `tests/test_keyword_baseline.py` (Model 1 rule-based baseline)
- `tests/test_taxonomy.py` (20 Scopus categories and author keywords)
- `tests/test_tfidf_ovr.py` (Model 2 TF-IDF + OvR Logistic Regression)
- `tests/test_transformer_chunking.py` (Model 3 Sentence Transformers + chunking)

---

## 7. Technical Limitations and Operational Notes

1. **Production Model Selection**: The backend is configured to use Model 2 (TF-IDF + One-vs-Rest Logistic Regression), which was established in Milestone 5 as the winning production engine (Test Micro-$F_1 = 0.6348$, median latency $8.18$ ms). Model 1 (Keyword Baseline) and Model 3 (Sentence Transformers) are documented and evaluated in the Model Benchmark page, but are not actively serving real-time inference on the `/api/predict` route.
2. **Review Queue Seeding**: In accordance with Persevex ML integrity standards, no mock articles are pre-seeded into the SQLite database. The review queue populates dynamically whenever users predict tags on short content ($< 50$ words) or low-confidence predictions ($< 0.60$).
3. **Database Concurrency**: The SQLite database engine utilizes WAL mode with connection management. For multi-node distributed production environments, PostgreSQL is recommended.

---

## 8. Milestone Sign-off

Milestone 6B is **complete**. The React frontend and FastAPI backend are fully integrated, tested, and validated for end-to-end operation.
