# Automated Content Tagging for Blogs

**Persevex AI/ML Internship Capstone Project**
**Repository:** [https://github.com/kamalikasenthilnaathan09/automated-content-tagging](https://github.com/kamalikasenthilnaathan09/automated-content-tagging)
**Author:** Kamalika Senthilnaathan
**Stage:** Completed Production Application (Milestones 1–6)

---

## 📌 Project Overview and Objectives

The **Automated Content Tagging for Blogs** platform is an end-to-end, multi-label text classification system engineered to streamline digital editorial workflows. When given an article's title and body, the platform predicts and ranks **up to 5 relevant tags** constrained to a standardized, approved 20-category subject taxonomy.

### Primary Objectives:
- **Consistent Taxonomy Assignment:** Replace ad-hoc, open-vocabulary tagging with an internationally recognized academic standard (Scopus Top-Level Subject Areas), eliminating label sprawl and tag duplication.
- **Fast Interactive Inference:** Deliver real-time tag recommendations with a measured median inference latency of 8.18 ms on CPU, updating smoothly as writers and editors compose articles.
- **Human-in-the-Loop Editorial Safety:** Automatically gate ambiguous, low-confidence, or short articles into an editorial review queue, ensuring automated assistance without sacrificing publication standards.
- **Full Editorial Lifecycle Management:** Enable editors to inspect model predictions, accept or reject suggested tags, attach additional approved taxonomy tags, document editorial rationale, and record reviewer decisions and feedback metadata.

---

## 🚀 Application Features

The completed platform features a modern, minimal enterprise software interface backed by high-throughput REST APIs and persistent SQLite storage.

### 1. Automated Tagging Engine
- Evaluates submitted content against trained multi-label models and returns up to 5 suggested tags ranked by confidence.
- Employs per-category, validation-tuned decision thresholds rather than a blunt global cutoff, ensuring high recall on niche categories while suppressing false positives on frequent ones.
- Computes comprehensive metadata including word count, character count, top model score, and review recommendation flags.

### 2. Article Tagging Studio (`/tagging`)
- **Split-Pane Authoring Interface:** Real-time text editor with separate title and body fields alongside an instant predictions panel.
- **Draft Persistence:** Automatically syncs author progress to browser `sessionStorage` and `localStorage` to safeguard against accidental navigation or reloads.
- **Live Metrics & Guidance:** Dynamic word and character counters that flag short submissions (< 50 words).
- **Interactive Tag Selector:** Displays tag chips with confidence score bars, category codes, and one-click acceptance/removal.

### 3. Human Review Queue (`/review`)
- **Moderation Workflow:** Dedicated review inbox organizing articles by status: **All**, **Pending**, **Approved**, and **Rejected**.
- **Compact Summary Rows:** High-density enterprise table displaying article ID, title excerpt, word count, top confidence score, review trigger reason, and current status badge.
- **Detailed Review Modal:** Full inspection window allowing editors to read complete article text, toggle individual predicted tag acceptances or rejections, append additional taxonomy category tags, document reviewer notes, and submit formal editorial decisions.

### 4. Approvals and Rejections Workflow
- **State Machine Transitions:** Articles move cleanly between `pending`, `approved`, and `rejected` states.
- **Editorial Record Storage:** Each article row in SQLite stores its latest review status (`pending`, `approved`, or `rejected`), an ISO UTC `reviewed_at` timestamp, and a structured `editor_decisions` JSON record containing the decision, accepted tag list, rejected tag list, and editorial notes.

### 5. Global Search & Navigation
- **Multi-Field Search:** Global header search box querying `GET /api/articles?search=...`, indexing article titles, body excerpts, numeric submission IDs, predicted tag codes/names, and taxonomy categories.
- **Keyboard Shortcuts & UX:** Quick access via `Ctrl+K`, dismiss with `Escape`, and built-in API debounce to avoid unnecessary network queries.

### 6. Real-Time Notification Center
- **Alert Badge:** Top header bell icon displaying live counts of pending articles awaiting editorial review.
- **Interactive Notification Flyout:** Displays unread review alerts with one-click navigation directly into the target article's review modal.
- **Persistent Read State:** Read/unread statuses persist across sessions in local storage.

### 7. User Profile & Dynamic Personalization
- **Profile Manager (`/profile`):** Configurable editor profile storing name, role, department, and bio in local storage.
- **Dynamic Time-of-Day Greeting:** The dashboard greets editors with "Good morning", "Good afternoon", or "Good evening" based on local workstation time, paired with their saved first name.

### 8. System Settings Hub (`/settings`)
- **Client Configuration:** Controls to toggle review notifications, notification badges, and draft auto-saving, along with an action to clear local draft storage.
- **System & Model Inspection:** Displays backend service health, uptime, active model name, and the active system thresholds (Review Score Gate: `0.60`, Short Article Threshold: `50` words, Max Suggestions Cap: `5`).

### 9. Export Utility
- **One-Click Data Export:** Export the saved article history or filtered review queue slices directly to **CSV** or **JSON** for external auditing, reporting, or downstream analytics.

### 10. Model Benchmark Dashboard (`/evaluation`)
- **Interactive Evaluation Hub:** Showcases the final milestone evaluation results with interactive comparison tables, metrics summaries, and high-resolution benchmark plots (F1 scores, Precision@3/Recall@3, latency, per-category F1, and review trigger distribution).

---

## 🛠️ Technology Stack

| Layer | Technologies | Purpose |
|:---|:---|:---|
| **Machine Learning & NLP** | Python 3.10+, Scikit-learn, Sentence-Transformers (`all-MiniLM-L6-v2`), Pandas, NumPy | Multi-label classification, TF-IDF feature extraction, sliding-window chunking, evaluation |
| **Backend REST API** | FastAPI, Uvicorn, Pydantic v2 | High-performance asynchronous API, lifespan management, schema validation, CORS |
| **Database & Persistence** | SQLite 3 | Relational article persistence, review queue tracking, transactional decision logging |
| **Frontend Web App** | React 18, Vite 5, React Router DOM 6, Lucide React | Single-page application, responsive navy-and-white SaaS design, interactive state |
| **Testing & Verification** | Python `unittest`, FastAPI `TestClient`, Temporary isolated SQLite fixtures | Unit tests, API endpoint verification, end-to-end integration flows |
| **Data Extraction** | BeautifulSoup4, lxml, HTTP Range streaming | Processing and parsing of scientific research article archives |

---

## 📁 Project Architecture and Folder Structure

```text
Automated content tagging/
├── README.md                              # Comprehensive project documentation
├── requirements.txt                       # Python library dependencies
├── .gitignore                             # Git ignore configuration
│
├── backend/                               # FastAPI backend service
│   └── app/
│       ├── main.py                        # FastAPI application entrypoint & lifespan handler
│       ├── database.py                    # SQLite persistence layer & transaction handlers
│       ├── schemas.py                     # Pydantic v2 request/response schemas
│       └── api/
│           └── endpoints.py               # API route controllers (/predict, /review-queue, etc.)
│
├── frontend/                              # React 18 + Vite frontend application
│   ├── index.html                         # HTML entrypoint & favicon configuration
│   ├── package.json                       # Frontend dependencies and npm scripts
│   ├── vite.config.js                     # Vite configuration & dev server proxy
│   ├── public/                            # Static assets (including official logo.png)
│   └── src/
│       ├── main.jsx                       # React DOM entrypoint
│       ├── App.jsx                        # Route definitions & layout wrappers
│       ├── layouts/
│       │   └── MainLayout.jsx             # Shell layout (sidebar, header, global search, notifications)
│       ├── pages/
│       │   ├── Dashboard.jsx              # Overview dashboard with KPIs, greeting, quick actions
│       │   ├── ArticleTagging.jsx         # Tagging studio & real-time editor workspace
│       │   ├── TagReview.jsx              # Human review queue & moderation modal
│       │   ├── ModelEvaluation.jsx        # Model benchmark dashboard (Route: /evaluation)
│       │   ├── Profile.jsx                # User profile & personal settings
│       │   └── Settings.jsx               # System configuration & threshold inspection
│       ├── services/
│       │   └── api.js                     # Frontend API client & export utilities
│       └── styles/
│           └── index.css                  # Unified minimal navy-and-white enterprise stylesheet
│
├── data/                                  # Data directory (local storage, gitignored)
│   ├── app.db                             # Production SQLite database (gitignored)
│   ├── app_backup_*.db                    # Timestamped database backup snapshots (gitignored)
│   ├── raw/                               # Raw extracted article archives (gitignored)
│   └── splits/                            # Stratified dataset partitions: train, val, test (gitignored)
│
├── models_saved/                          # Serialized model artifacts (gitignored)
│   ├── tfidf_ovr_model.joblib             # Frozen production TF-IDF + OvR classifier (gitignored)
│   └── transformer_chunking_model.joblib  # Frozen Sentence Transformer head (gitignored)
│
├── src/                                   # Core Python ML source code
│   ├── data/
│   │   ├── build_expanded_dataset.py      # Elsevier 2,000-article extraction pipeline
│   │   └── create_splits.py               # Sechidis iterative multi-label stratifier
│   ├── models/
│   │   ├── keyword_baseline.py            # Model 1: Rule-based keyword matching baseline
│   │   ├── tfidf_ovr.py                   # Model 2: TF-IDF + One-vs-Rest Logistic Regression
│   │   └── transformer_chunking.py        # Model 3: Sentence Transformer with sliding window
│   ├── taxonomy/
│   │   ├── scopus_taxonomy.py             # Approved 20-category Scopus definitions & 475 aliases
│   │   ├── keyword_taxonomy.py            # Canonical keyword definitions & mappings
│   │   └── coverage_analysis.py           # Taxonomy coverage analysis tools
│   └── evaluation/
│       └── evaluate_models.py             # Multi-label benchmark metrics calculator
│
├── scripts/                               # CLI utilities, audit tools, and benchmark runners
│   ├── run_final_benchmark.py             # Automated Milestone 5 benchmark script
│   ├── generate_benchmark_charts.py       # High-resolution chart generation script
│   ├── train_and_save_tfidf_ovr.py        # Script to train and serialize production Model 2
│   ├── train_and_save_transformer_chunking.py # Script to train and serialize Model 3 head
│   ├── test_e2e_integration.py            # E2E integration verification script (isolated test DB)
│   └── cleanup_approved_duplicates.py     # Database cleanup utility
│
├── reports/                               # Benchmark reports and evaluation artifacts
│   ├── final_model_benchmark_report.md    # Milestone 5 final three-model evaluation report
│   ├── data_splits_summary.md             # Multi-label split stratification analysis
│   └── figures/                           # Generated evaluation charts (PNG)
│
└── tests/                                 # Automated Python test suite
    ├── test_backend_api.py                # FastAPI endpoint unit tests
    ├── test_create_splits.py              # Stratification split tests
    ├── test_evaluation.py                 # Multi-label evaluation metric tests
    ├── test_keyword_baseline.py           # Model 1 unit tests
    ├── test_taxonomy.py                   # Taxonomy integrity tests
    ├── test_tfidf_ovr.py                  # Model 2 unit tests
    └── test_transformer_chunking.py       # Model 3 unit tests
```

---

## 🧠 Details of the Three Implemented ML Models

To explore the accuracy-speed-footprint trade-off in multi-label classification, three distinct architectures were implemented, tuned, and evaluated:

```text
                            THE ACCURACY - LATENCY - FOOTPRINT TRILEMMA

                   [ Model 2: TF-IDF + OvR ]
                   ★ Best Micro-F1 (0.6348)
                   ★ Median Latency: 8.18 ms
                   ★ Active Review Gate: 8.67%
                   ▲ Compact Footprint (<4 MB)
                          /         \
                         /           \
                        /             \
                       /               \
[ Model 1: Keyword Baseline ]       [ Model 3: Sentence Transformers ]
▲ Zero Disk Artifact (In-Code)      ▲ Compact Head Artifact (<100 KB)
▲ Median Latency: 256.38 ms         ▲ Strong Niche F1 (MATE, PSYC, PHAR)
▼ Poor Accuracy (0.4348 F1)         ▼ CPU Latency: 2,020.17 ms (Sliding Chunks)
▼ High False Positive Rate          ▼ Review Gate: N/A (Gate inactive)
```

### Model 1: Keyword Matching Baseline (`src/models/keyword_baseline.py`)
- **Architecture:** Rule-based lexical matching engine using tokenization, exact matching, and curated alias dictionaries (**475 technical aliases** across the 20 approved categories).
- **Weighting:** 2.0× multiplier for matches occurring in the title versus the body.
- **Thresholding:** Normalizes raw occurrence counts against maximum observed category frequency with a minimum occurrence threshold ($k \ge 2$).
- **Role:** High-speed, interpretable baseline establishing the performance floor.

### Model 2: TF-IDF + One-vs-Rest Logistic Regression (`src/models/tfidf_ovr.py`) — **Production Engine**
- **Architecture:** Statistical n-gram vectorizer paired with 20 independent binary logistic regression classifiers (One-vs-Rest).
- **Feature Extraction:** Sublinear TF scaling (`1 + log(tf)`), unigrams and bigrams (`ngram_range=(1, 2)`), capped at the top **20,000 informative features**. Title text is weighted at 2.0× by prepending it twice.
- **Threshold Optimization:** Rather than using a default 0.50 cutoff across all classes, per-category decision thresholds were tuned on validation data using an exhaustive grid search over $[0.05, 0.95]$ at $0.01$ steps to maximize category-level $F_1$.
- **Deployment Footprint:** Lightweight serialized checkpoint requiring approximately **3.8 MB** on disk.
- **Role:** Primary production inference engine for the live application.

### Model 3: Sentence Transformers with Sliding-Window Chunking (`src/models/transformer_chunking.py`)
- **Architecture:** Dense semantic representation model utilizing `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional embeddings) paired with a multi-label classification head (`MultiOutputClassifier(LogisticRegression)`).
- **Sliding-Window Chunking:** Long articles (mean ~4,800 words) exceed the 256-token context limit of MiniLM. The model splits text into overlapping windows of 256 tokens with a 50-token overlap, encodes each chunk, and applies mean pooling across chunk embeddings to form a fixed-size document vector.
- **Threshold Optimization:** Per-category probability thresholds independently tuned on the validation set.
- **Deployment Footprint:** Compact classification head requiring approximately **70 KB** on disk (pairs with standard MiniLM backbone weights downloaded on demand).
- **Role:** Offline semantic intelligence, vector search candidate, and niche technical text classifier.

---

## 📊 Dataset and Taxonomy Details

### Corpus Source
- **Origin:** Elsevier Open Access CC-BY Corpus Version 3 (`json.zip`, containing 40,091 open-access research articles).
- **Sample Size:** Exactly **2,000 complete research articles** extracted via HTTP Range streaming.
- **Chronological Reconstruction:** In raw Elsevier JSON documents, sentences in `body_text` are not stored in reading order. The ingestion pipeline sorts all sentences strictly by `(startOffset, endOffset)` before joining, ensuring sections (Introduction, Methods, Results, Discussion) appear in their true natural sequence.
- **Storage Notice:** Raw data (`data/raw/*`) and split files (`data/splits/*`) are excluded from Git via `.gitignore` to keep the repository lightweight. Instructions to reproduce them from scratch are documented below.

### Multi-Label Stratification (Sechidis Algorithm)
The 2,000 articles were partitioned into clean splits using the Sechidis iterative multi-label stratification algorithm (seed 42) to maintain proportional category representation across frequent and rare labels:
- **Train Split:** 1,400 articles (70.00%) — `data/splits/train.csv`
- **Validation Split:** 300 articles (15.00%) — `data/splits/val.csv` (used exclusively for threshold tuning)
- **Test Split:** 300 articles (15.00%) — `data/splits/test.csv` (held out; evaluated once for final benchmark)
- **Leakage Verification:** 0 overlapping `post_id` or `title` records between any partitions.

### The Approved 20-Category Scopus Taxonomy
From the 27 top-level Scopus All Science Journal Classification (ASJC) areas, 20 categories with $\ge 50$ articles in the corpus were selected, delivering **99.55% category coverage** across the dataset:

| Code | Subject Area Name | Train Count | Val Count | Test Count | Total Articles |
|:---:|:---|:---:|:---:|:---:|:---:|
| `BIOC` | Biochemistry, Genetics and Molecular Biology | 279 | 60 | 60 | 399 |
| `MEDI` | Medicine | 240 | 52 | 52 | 344 |
| `ENVI` | Environmental Science | 220 | 48 | 48 | 316 |
| `ENGI` | Engineering | 172 | 37 | 37 | 246 |
| `AGRI` | Agricultural and Biological Sciences | 163 | 35 | 35 | 233 |
| `NEUR` | Neuroscience | 142 | 31 | 31 | 204 |
| `SOCI` | Social Sciences | 129 | 28 | 28 | 185 |
| `MATE` | Materials Science | 118 | 26 | 26 | 170 |
| `MULT` | Multidisciplinary | 118 | 24 | 25 | 167 |
| `IMMU` | Immunology and Microbiology | 114 | 25 | 25 | 164 |
| `ENER` | Energy | 90 | 20 | 20 | 130 |
| `PHAR` | Pharmacology, Toxicology and Pharmaceutics | 89 | 19 | 19 | 127 |
| `CHEM` | Chemistry | 88 | 19 | 19 | 126 |
| `EART` | Earth and Planetary Sciences | 87 | 19 | 19 | 125 |
| `PHYS` | Physics and Astronomy | 79 | 17 | 17 | 113 |
| `COMP` | Computer Science | 66 | 14 | 15 | 95 |
| `PSYC` | Psychology | 63 | 13 | 14 | 90 |
| `CENG` | Chemical Engineering | 58 | 12 | 12 | 82 |
| `ECON` | Economics, Econometrics and Finance | 40 | 8 | 9 | 57 |
| `ARTS` | Arts and Humanities | 34 | 8 | 8 | 50 |

*(7 rare categories with $< 50$ occurrences — `VETE`, `BUSI`, `MATH`, `HEAL`, `DECI`, `NURS`, `DENT` — were excluded to prevent extreme label starvation).*

---
## Application Screenshots

### 1. Application Overview
![Overview Page](Screenshots/Overview%20page.png)

### 2. Article Tagging Interface
![Tagging Page](Screenshots/Tagging%20page.png)

### 3. Editorial Review Queue
![Review Page](Screenshots/Review%20page.png)

### 4. Model Evaluation Dashboard
![Evaluation Dashboard](Screenshots/Evaluation%20page%201.png)

### 5. Model Performance Comparison
![Model Performance Comparison](Screenshots/Evaluation%20page%202.png)

---

## 🏆 Final Benchmark Results

All three models were evaluated on the **300 untouched test articles** (`data/splits/test.csv`). Test set labels were never accessed during training or threshold tuning.

| Model | Micro-F1 | Macro-F1 | Precision@3 | Recall@3 | Median latency |
|---|---:|---:|---:|---:|---:|
| Keyword baseline | 0.4348 | 0.4034 | 0.3433 | 0.6269 | 256.38 ms |
| TF-IDF + OvR Logistic Regression | **0.6348** | **0.5952** | **0.4444** | **0.8115** | **8.18 ms** |
| Sentence Transformer | 0.6021 | 0.5636 | 0.4333 | 0.7890 | 2020.17 ms |

### Additional Benchmark Highlights:
- **Exact Match Subset Accuracy:** Model 2 achieved **24.33%**, outperforming Model 3 (20.67%) and Model 1 (3.33%).
- **Hamming Loss:** Model 2 achieved the lowest loss at **0.0725** (Model 3: 0.0815, Model 1: 0.1538).
- **Recall@3:** Model 2 achieved **81.15%**, meaning more than 4 out of every 5 relevant subject areas are captured within the model's top 3 suggestions.
- **Review Recommendation Rate:** Model 2 flagged **26 / 300 (8.67%)** test articles for human review. In Model 1 and Model 3, threshold gating was not evaluated and is reported as **N/A (Gate inactive)**.

---

## 🔍 Why TF-IDF + OvR Logistic Regression is the Production Model

Model 2 was selected as the sole real-time production engine for four concrete reasons:

1. **Superior Overall Predictive Accuracy:** Achieves the highest Micro-$F_1$ (**0.6348** vs. 0.6021 for Transformer) and Macro-$F_1$ (**0.5952** vs. 0.5636). TF-IDF with title weighting excels at capturing discriminative domain terms (e.g., specific chemical reagents, anatomical structures, algorithmic names) that dense embeddings partially dilute across 35 mean-pooled chunks.
2. **Measured Sub-10ms Inference Speed:** Delivers a **measured median latency of 8.18 ms on CPU** (mean: 8.55 ms, P95: 13.30 ms), allowing tag suggestions to refresh smoothly without UI lag as an editor drafts. In contrast, Model 3 requires **2,020.17 ms** (~2.02 seconds) per article on CPU due to chunk-wise transformer passes.
3. **Lightweight Deployment Footprint:** The serialized model artifact requires under **4 MB** on disk and loads into memory in under 50 ms. It runs reliably on standard CPU environments with zero dependency on GPU hardware or CUDA drivers.
4. **Active Human-in-the-Loop Filter:** Model 2 successfully routes borderline cases (**8.67%** of test articles) to the editorial review queue, providing an active safeguard for ambiguous submissions.

---

## ⚖️ Review Score Gate & Score Calibration Disclosure

### The 0.60 Review Score Gate
The application enforces an editorial review policy:
- **Confidence Gate:** If an article's top predicted model score is below **0.60**, the system automatically marks the article as `review_recommended = True` and queues it for human inspection with the reason `"Low model score (0.xx < 0.60)"`.
- **Length Rule:** Articles containing fewer than **50 words** are also automatically flagged with the reason `"Short article length: Articles containing fewer than 50 words are flagged for editorial review"`.

### Important Disclosure on Model Scores
> [!IMPORTANT]
> **Raw model outputs are uncalibrated sigmoid model scores, NOT calibrated Bayesian posterior probabilities.**
>
> In Model 2's One-vs-Rest architecture, each category's score is computed via the logistic sigmoid function $\sigma(z_k) = \frac{1}{1 + e^{-z_k}}$ applied to the linear decision value $z_k = \mathbf{w}_k^T \mathbf{x} + b_k$.
>
> Because the 20 binary classifiers are trained independently on class-imbalanced data, a score of `0.56` **does NOT mean a 56% mathematical probability of correctness**. Rather, it represents an uncalibrated ranking score bounded in $[0, 1]$ that reflects model confidence relative to that category's tuned decision threshold. For this reason, the application UI deliberately displays **"Model Score: 0.56"** rather than percentage-style confidence.

---

## 📄 Dataset Domain & Generalization Disclosure

> [!NOTE]
> **Domain Disclosure:**
> The 2,000 articles used to train and evaluate this platform were drawn entirely from the **Elsevier Open Access CC-BY Corpus Version 3**, consisting of peer-reviewed scientific research publications across medicine, engineering, biology, and physical sciences.
>
> **Key Differences from Informal Web Blogs:**
> - **Article Length:** The dataset has a mean word count of **4,814 words** (median: 4,448 words; max: 18,071 words), far exceeding standard 500-to-1,500 word consumer blog posts.
> - **Linguistic Register:** Content features formal academic language, mathematical equations, technical abstracts, and dense field-specific jargon rather than conversational prose.
> - **No Claim of Independent Blog Benchmarking:** This project does not claim that the benchmark metrics (e.g., 0.6348 Micro-$F_1$) apply directly to informal personal blogs, lifestyle articles, or pop-culture content. Evaluating on casual web blogs would require an annotated domain-specific dataset.

---

## 💻 Installation and Local Startup (Windows PowerShell)

Follow these step-by-step instructions to set up and run both backend and frontend services locally on Windows using PowerShell.

### Prerequisites
- **Python 3.10+** (Python 3.12 recommended)
- **Node.js 18+** and **npm**
- **Git**

### Step 1: Clone the Repository
```powershell
git clone https://github.com/kamalikasenthilnaathan09/automated-content-tagging.git
cd "automated-content-tagging"
```

### Step 2: Set Up Python Virtual Environment
```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Upgrade pip and install required dependencies
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 3: Model Artifact Requirement & Dataset Reproduction (Live Application Setup)
> [!NOTE]
> **Production Model Requirement:**
> The FastAPI backend (`backend/app/main.py`) exclusively loads the production TF-IDF + OvR classifier checkpoint from `models_saved/tfidf_ovr_model.joblib`. This artifact must exist locally before the application can generate predictions; if missing, the backend will start, but calls to `POST /api/predict` will return HTTP 503 (`Production tagging model is not currently initialized`).
>
> In contrast, the Sentence Transformer model (Model 3) is decoupled from the live backend: its classification head (`models_saved/transformer_chunking_model.joblib`) is used solely for offline benchmark evaluations, while its pretrained backbone (`sentence-transformers/all-MiniLM-L6-v2`) is downloaded automatically on demand from HuggingFace Hub to local cache during evaluation runs.

Large binary model files (`models_saved/*.joblib`) and dataset splits (`data/raw/*`, `data/splits/*`) are excluded from Git tracking via `.gitignore`. To generate the production model artifact locally from scratch for live application use:

```powershell
# 1. Stream the 2,000 research articles from Elsevier archive
.\.venv\Scripts\python.exe src/data/build_expanded_dataset.py

# 2. Generate the 70/15/15 stratified train/val/test splits
.\.venv\Scripts\python.exe src/data/create_splits.py

# 3. Fit Model 2 on train.csv, tune thresholds on val.csv, and save checkpoint
.\.venv\Scripts\python.exe scripts/train_and_save_tfidf_ovr.py
```
*Alternatively, place a pre-trained `tfidf_ovr_model.joblib` directly into the `models_saved/` directory.*

> [!TIP]
> To reproduce the complete research benchmark comparing all three models or regenerate the evaluation charts, see the dedicated section below: [Reproducing the Full Three-Model Benchmark](#-reproducing-the-full-three-model-benchmark).

### Step 4: Start the FastAPI Backend Service
```powershell
# Run backend server on port 8000
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
*The backend will initialize the SQLite database at `data/app.db` and load the production model from `models_saved/tfidf_ovr_model.joblib`.*

### Step 5: Set Up and Start the React Frontend
Open a **new PowerShell window**, navigate to the cloned repository root, and enter the `frontend` directory:

```powershell
# Navigate to the frontend directory inside the cloned repository
cd "C:\path\to\automated-content-tagging\frontend"
# (Or if already at the repository root: cd frontend)

# Install npm dependencies using npm.cmd
npm.cmd install

# Start Vite development server
npm.cmd run dev
```

Alternatively, to run the optimized production build preview:

```powershell
# Build optimized production bundle
npm.cmd run build

# Preview production build locally
npm.cmd run preview -- --host 127.0.0.1 --port 5173
```

---

## 🌐 Application and API Endpoints

| Service / Interface | URL | Description |
|:---|:---|:---|
| **Frontend Web Application** | `http://127.0.0.1:3000` | Interactive React user interface for tagging, review queue, and dashboards |
| **Model Benchmark Route** | `http://127.0.0.1:3000/evaluation` | Model evaluation dashboard with comparative benchmark tables and plots |
| **Backend REST API** | `http://127.0.0.1:8000` | FastAPI service providing inference, database, and moderation routes |
| **Interactive OpenAPI Documentation** | `http://127.0.0.1:8000/docs` | Swagger UI for exploring and testing API endpoints interactively |
| **Alternative API Documentation** | `http://127.0.0.1:8000/redoc` | Redoc interface for detailed schema and route references |

### Core REST API Endpoints:
- `GET  /api/health` — Service health check, model load status, taxonomy size, uptime.
- `GET  /api/taxonomy` — Retrieves the 20 approved Scopus categories, codes, and descriptions.
- `POST /api/predict` — Accepts article `{title, body}`, runs inference, saves record, and returns tag suggestions with confidence scores.
- `GET  /api/review-queue?status={status}` — Retrieves articles filtered by status (`pending`, `approved`, `rejected`, or `all`).
- `POST /api/review-queue/{id}/decision` — Submits human editorial decision (`approved`/`rejected`), accepted/rejected tag diffs, and notes.
- `GET  /api/articles?limit={limit}&offset={offset}&search={query}` — Retrieves saved article history with pagination and global search.
- `GET  /api/articles/{id}` — Retrieves single article details by numeric ID.

---

## 🔬 Reproducing the Full Three-Model Benchmark

While running the live application only requires the production TF-IDF + OvR model (`models_saved/tfidf_ovr_model.joblib`), reproducing the complete Milestone 5 comparative research benchmark across all three models (Keyword Baseline, TF-IDF + OvR, and Sentence Transformers with Chunking) requires executing the full offline evaluation pipeline.

### Prerequisites & Data Flow
- **Evaluation Splits:** The benchmark runner evaluates models strictly on `data/splits/test.csv` (300 untouched holdout articles) and `data/splits/val.csv`. Both CSV files must exist locally (generated via `src/data/create_splits.py`).
- **Model Checkpoints:** Both Model 2 (`models_saved/tfidf_ovr_model.joblib`) and Model 3 (`models_saved/transformer_chunking_model.joblib`) classification checkpoints must exist locally before launching the benchmark. Model 1 (Keyword Baseline) is rule-based and requires no serialized checkpoint.
- **Transformer Backbone:** The Sentence Transformer backbone (`sentence-transformers/all-MiniLM-L6-v2`) is loaded via Hugging Face and will automatically download on demand to your local cache during the initial run if not already present.
- **Embedding Cache:** The chunk embedding cache directory (`artifacts/cache/embeddings/`) is optional: if present, precomputed chunk representations are reused for rapid evaluation; if missing or empty, chunk representations are computed on-the-fly.
- **Benchmark Output:** The benchmark runner compiles all metrics, per-category scores, latencies, and operational review statistics into `artifacts/benchmark_results.json`.
- **Chart Generation:** Running `scripts/generate_benchmark_charts.py` directly consumes `artifacts/benchmark_results.json` without requiring any manual file copying, rendering all 5 publication figures into `reports/figures/`.

### Complete Benchmark Execution Sequence

```powershell
# Step 1: Train and serialize production Model 2 (TF-IDF + OvR)
.\.venv\Scripts\python.exe scripts/train_and_save_tfidf_ovr.py

# Step 2: Train and serialize Model 3 classification head with chunk caching
.\.venv\Scripts\python.exe scripts/train_and_save_transformer_chunking.py

# Step 3: Execute the three-model comparative benchmark across 300 test articles
.\.venv\Scripts\python.exe scripts/run_final_benchmark.py

# Step 4: Generate all 5 publication-grade benchmark visualization figures
.\.venv\Scripts\python.exe scripts/generate_benchmark_charts.py
```

### Generated Artifacts
1. **Benchmark Results Data:** `artifacts/benchmark_results.json` (Structured JSON containing Micro/Macro F1, P@3, R@3, latency percentiles, and operational review flag rates for all 3 models).
2. **Generated Figures (`reports/figures/`):**
   - `model_f1_comparison.png` — Global Micro-F1, Macro-F1, and Weighted-F1 bar comparison.
   - `precision_recall_at_3_comparison.png` — Top-3 Precision vs. Recall tradeoff analysis.
   - `per_category_f1_comparison.png` — Granular F1 score breakdown across all 20 Scopus subject areas.
   - `inference_latency_comparison.png` — Latency distributions (median, P95, short vs. long documents).
   - `review_recommendation_rate.png` — Operational review flag rates and human-in-the-loop workload.

---

## 🧪 Testing Instructions

The repository contains an automated unit and integration test suite verifying backend routes, ML models, dataset splitting, and end-to-end user flows.

### 1. Run Complete Unit Test Suite (83 Tests)
```powershell
.\.venv\Scripts\python.exe -m unittest discover tests -v
```
*Verifies backend endpoints, CORS headers, model loading, split stratification, keyword matching, TF-IDF inference, and transformer chunking.*

### 2. Run Isolated End-to-End (E2E) Integration Test
```powershell
.\.venv\Scripts\python.exe scripts\test_e2e_integration.py
```
*Simulates full user workflows (health check, taxonomy retrieval, prediction, review trigger, moderation decision submission, state transition) inside an isolated, temporary SQLite test database without touching `data/app.db`.*

### 3. Verify Frontend Production Build
```powershell
cd frontend
npm.cmd run build
```
*Executes Vite production bundling and validates JavaScript and CSS assets for deployment readiness.*

---

## ⚠️ Limitations and Future Improvements

### Current Limitations:
1. **Academic to General Web Domain Gap:** Because the model was trained on scientific literature, its vocabulary is heavily attuned to technical and biomedical terms. Suggesting tags for pop-culture, fashion, or food blogs would require retraining on an appropriately labeled corpus.
2. **Fixed 20-Class Taxonomy:** The system cannot dynamically introduce novel tag categories on the fly; all suggestions must belong to the approved 20 Scopus areas.
3. **Transformer Chunking Latency:** While Model 3 achieves strong semantic nuance in niche fields (e.g., Psychology and Materials Science), processing 35 sequential chunks on CPU takes ~2.02 seconds, making it unsuitable for live interactive typing auto-complete without GPU acceleration.
4. **Uncalibrated Model Scores:** Model scores represent raw sigmoid outputs rather than calibrated Bayesian posterior probabilities.

### Future Roadmap:
- **Probability Calibration:** Apply Platt Scaling or Isotonic Regression on held-out validation predictions to convert raw sigmoid scores into true calibrated probabilities.
- **Asynchronous Hybrid Ensemble:** Deploy Model 2 for sub-10ms immediate suggestions, and query Model 3 asynchronously in the background for borderline articles flagged for editorial review.
- **Active Learning Feedback Loop:** Continuously retrain classifier heads using accepted and rejected tag decisions logged in SQLite by human editors.
- **Dynamic Sub-Category Hierarchy:** Expand from 20 top-level areas into granular Scopus 4-digit ASJC sub-disciplines (e.g., expanding `COMP` into `Artificial Intelligence`, `Computer Networks`, and `Software`).

---

## 🔗 Project Links

- **GitHub Repository:** [https://github.com/kamalikasenthilnaathan09/automated-content-tagging](https://github.com/kamalikasenthilnaathan09/automated-content-tagging)
- **Organization:** Persevex AI/ML Internship Capstone Project
- **Dataset License:** CC BY 4.0 (Elsevier Open Access CC-BY Corpus Version 3)
- **Source Code:** Developed for the Persevex AI/ML Internship Capstone Project
