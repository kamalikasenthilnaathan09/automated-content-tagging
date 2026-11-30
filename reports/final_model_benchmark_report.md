# Milestone 5 Final Report — Three-Model Benchmark Evaluation

**Project:** Automated Content Tagging for Blogs  
**Organization:** Persevex AI/ML Internship  
**Stage:** Milestone 5 — Final Three-Model Benchmark on Untouched Test Set  
**Target Label Space:** 20 Approved Scopus Top-Level Subject Areas  
**Test Dataset:** `data/splits/test.csv` ($N = 300$ articles)  
**Date:** November 28, 2026  

---

## 1. Executive Summary

Milestone 5 conducts an exhaustive, unbiased comparative benchmark of all three models developed for the Persevex AI/ML Automated Content Tagging platform:
1. **Model 1: Keyword Matching Baseline** (Rule-based lexical matching with threshold gating).
2. **Model 2: TF-IDF + One-vs-Rest Logistic Regression** ($n$-gram range (1,2), 20,000 features, sublinear TF, validation-tuned thresholds).
3. **Model 3: Sentence Transformers with Sliding-Window Chunking** (`sentence-transformers/all-MiniLM-L6-v2`, 256-token window, 50-token overlap, mean pooling, validation-tuned thresholds).

The benchmark was executed strictly on the **300 untouched test articles** (`data/splits/test.csv`). In compliance with rigorous machine learning methodology, test set labels were **never accessed during training, threshold tuning, or hyperparameter selection**.

### Headline Results:
* **Overall Accuracy Leader:** **Model 2 (TF-IDF + OvR)** achieves the highest overall performance on the test set with **0.6348 Micro-$F_1$**, **0.5952 Macro-$F_1$**, **81.15% Recall@3**, and **24.33% Exact Match Subset Accuracy**.
* **Semantic Nuance Leader:** **Model 3 (Sentence Transformers)** achieves **0.6021 Micro-$F_1$** and **0.5636 Macro-$F_1$**, demonstrating superior semantic classification in complex technical domains including Materials Science (`MATE`: 0.6809 vs 0.5926), Psychology (`PSYC`: 0.6061 vs 0.4516), and Pharmacology (`PHAR`: 0.5217 vs 0.4400).
* **Latency & Operational Champion:** **Model 2** processes articles in **8.18 ms** (median) compared to **2,020.17 ms** (~2.02 seconds) for Model 3 on CPU — a **247× throughput advantage**.
* **Human-in-the-Loop Safeguard:** Model 2 successfully flags **8.7%** (26/300) of articles with borderline confidence ($< 0.60$) for manual editor review.
* **Production Recommendation:** **Model 2 (TF-IDF + OvR Logistic Regression)** is strongly recommended as the primary production engine for real-time SaaS tagging, with Model 3 retained as an offline semantic enrichment and vector search service.

---

## 2. Dataset and Test Split Integrity

The test dataset originates from the Sechidis iterative multi-label stratified split generated in Milestone 3B:
* **File Path:** `data/splits/test.csv`
* **Sample Count:** 300 articles ($15.0\%$ of the 2,000-article corpus).
* **Integrity Verification:** 300 unique `post_id` identifiers verified (no duplicates). Identical IDs and ordering used across all three model runs.
* **Text Length Profile:**
  * Mean word count: **4,814.4 words** (approx. 6,100 tokens).
  * Median word count: **4,448 words**.
  * Minimum word count: **448 words**.
  * Maximum word count: **18,071 words**.
  * Short articles ($< 3,000$ words): **74 articles** ($24.7\%$).
  * Long articles ($\ge 3,000$ words): **226 articles** ($75.3\%$).
* **Target Space:** The approved 20 Scopus ASJC Top-Level Subject Areas (`BIOC`, `MEDI`, `ENVI`, `ENGI`, `AGRI`, `NEUR`, `SOCI`, `MATE`, `MULT`, `IMMU`, `ENER`, `PHAR`, `CHEM`, `EART`, `PHYS`, `COMP`, `PSYC`, `CENG`, `ECON`, `ARTS`).
* **Test Isolation Audit:** Models 2 and 3 were loaded directly from their frozen serialized checkpoints (`models_saved/tfidf_ovr_model.joblib` and `models_saved/transformer_chunking_model.joblib`). Thresholds tuned strictly on `val.csv` were applied without any post-hoc adjustments.

---

## 3. Comprehensive Benchmark Results

### 3.1 Global Multi-Label Performance Comparison

| Metric | Model 1: Keyword Baseline | Model 2: TF-IDF + OvR | Model 3: Sentence Transformers | Best Performing Model |
| :--- | :---: | :---: | :---: | :---: |
| **Micro-$F_1$ Score** | 0.4348 | **0.6348** | 0.6021 | **Model 2** (+0.0327 over M3) |
| **Macro-$F_1$ Score** | 0.4034 | **0.5952** | 0.5636 | **Model 2** (+0.0316 over M3) |
| **Weighted-$F_1$ Score** | 0.4491 | **0.6394** | 0.6058 | **Model 2** (+0.0336 over M3) |
| **Micro-Precision** | 0.3187 | **0.5625** | 0.5211 | **Model 2** (+0.0414 over M3) |
| **Micro-Recall** | 0.6840 | **0.7283** | 0.7129 | **Model 2** (+0.0154 over M3) |
| **Macro-Precision** | 0.3494 | **0.5430** | 0.5018 | **Model 2** (+0.0412 over M3) |
| **Macro-Recall** | 0.6624 | **0.6834** | 0.6707 | **Model 2** (+0.0127 over M3) |
| **Precision@3** | 0.3433 | **0.4444** | 0.4333 | **Model 2** (+0.0111 over M3) |
| **Recall@3** | 0.6269 | **0.8115** | 0.7890 | **Model 2** (+0.0225 over M3) |
| **Exact Match Subset Acc** | 0.0333 (3.3%) | **0.2433 (24.3%)** | 0.2067 (20.7%) | **Model 2** (+3.6% over M3) |
| **Hamming Loss** *(lower is better)* | 0.1538 | **0.0725** | 0.0815 | **Model 2** (-0.0090 over M3) |

![Model F1 Comparison](file:///C:/Users/KAMALIKA/OneDrive/Desktop/projects/internship%20projects/Automated%20content%20tagging/reports/figures/model_f1_comparison.png)

### 3.2 Information Retrieval Metrics (Precision@3 and Recall@3)

Precision@3 and Recall@3 assess recommendation utility when the top-3 ranked category suggestions are presented to a blog editor:
* **Precision@3 Calculation:** For document $i$, let $Y_{\text{true}, i}$ be the ground-truth set and $\hat{Y}_{@3, i}$ be the top-3 ranked model predictions:
  $$\text{Precision@3}_i = \frac{|Y_{\text{true}, i} \cap \hat{Y}_{@3, i}|}{3}, \quad \text{Precision@3} = \frac{1}{N} \sum_{i=1}^N \text{Precision@3}_i$$
* **Recall@3 Calculation:**
  $$\text{Recall@3}_i = \frac{|Y_{\text{true}, i} \cap \hat{Y}_{@3, i}|}{|Y_{\text{true}, i}|}, \quad \text{Recall@3} = \frac{1}{N} \sum_{i=1}^N \text{Recall@3}_i$$

**Key Finding:** Model 2 achieves **81.15% Recall@3**, meaning that more than 4 out of 5 relevant subject areas are contained within the model's top 3 suggestions. Model 3 closely follows with **78.90% Recall@3**.

![Precision and Recall at 3](file:///C:/Users/KAMALIKA/OneDrive/Desktop/projects/internship%20projects/Automated%20content%20tagging/reports/figures/precision_recall_at_3_comparison.png)

---

## 4. Per-Category Breakdown Across All 20 Scopus Categories

| ASJC Code | Category Name | Test Support ($N$) | Model 1 $F_1$ | Model 2 $F_1$ | Model 3 $F_1$ | Model 2 vs 3 Leader |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **BIOC** | Biochemistry, Genetics & Molecular Biology | 60 | 0.6000 | **0.6928** | 0.6624 | Model 2 (+0.0304) |
| **MEDI** | Medicine | 52 | 0.4845 | **0.7679** | 0.7083 | Model 2 (+0.0596) |
| **ENVI** | Environmental Science | 48 | 0.5401 | **0.6667** | 0.6552 | Model 2 (+0.0115) |
| **ENGI** | Engineering | 37 | 0.4272 | **0.6154** | 0.5610 | Model 2 (+0.0544) |
| **AGRI** | Agricultural & Biological Sciences | 35 | 0.4522 | **0.6889** | 0.6598 | Model 2 (+0.0291) |
| **NEUR** | Neuroscience | 31 | 0.6494 | **0.8000** | 0.7013 | Model 2 (+0.0987) |
| **SOCI** | Social Sciences | 28 | 0.4419 | **0.7143** | 0.6667 | Model 2 (+0.0476) |
| **MATE** | Materials Science | 26 | 0.4643 | 0.5926 | **0.6809** | **Model 3** (+0.0883) |
| **MULT** | Multidisciplinary | 25 | 0.0769 | **0.8000** | 0.5769 | Model 2 (+0.2231) |
| **IMMU** | Immunology & Microbiology | 25 | 0.5116 | 0.5417 | **0.6102** | **Model 3** (+0.0685) |
| **ENER** | Energy | 20 | 0.4198 | **0.5000** | **0.5000** | Tie (0.5000) |
| **PHAR** | Pharmacology, Toxicology & Pharmaceutics | 19 | 0.3099 | 0.4400 | **0.5217** | **Model 3** (+0.0817) |
| **CHEM** | Chemistry | 19 | 0.3636 | 0.4590 | **0.4706** | **Model 3** (+0.0116) |
| **EART** | Earth & Planetary Sciences | 19 | 0.6182 | **0.6829** | 0.6122 | Model 2 (+0.0707) |
| **PHYS** | Physics & Astronomy | 17 | 0.3571 | **0.5909** | 0.4118 | Model 2 (+0.1791) |
| **COMP** | Computer Science | 15 | 0.2687 | **0.5385** | 0.5333 | Model 2 (+0.0052) |
| **PSYC** | Psychology | 14 | 0.2247 | 0.4516 | **0.6061** | **Model 3** (+0.1545) |
| **CENG** | Chemical Engineering | 12 | 0.4138 | **0.4516** | 0.3333 | Model 2 (+0.1183) |
| **ECON** | Economics, Econometrics & Finance | 9 | 0.3158 | **0.5455** | 0.4000 | Model 2 (+0.1455) |
| **ARTS** | Arts & Humanities | 8 | 0.1290 | 0.3636 | **0.4000** | **Model 3** (+0.0364) |

![Per-Category F1 Breakdown](file:///C:/Users/KAMALIKA/OneDrive/Desktop/projects/internship%20projects/Automated%20content%20tagging/reports/figures/per_category_f1_comparison.png)

### 4.1 Frequent vs. Rare Category Performance
* **Frequent Categories (Support $\ge 25$, 10 categories):**
  * Model 2 averages **0.6880 $F_1$** across frequent categories.
  * Model 3 averages **0.6482 $F_1$** across frequent categories.
  * Both models excel in high-support medical and scientific domains (`NEUR`: 0.8000, `MEDI`: 0.7679, `SOCI`: 0.7143).
* **Rare Categories (Support $< 25$, 10 categories):**
  * Model 2 averages **0.5024 $F_1$** across rare categories.
  * Model 3 averages **0.4789 $F_1$** across rare categories.
  * Model 3 exhibits distinct advantages on nuanced behavioral and conceptual domains (`PSYC`: **0.6061** vs 0.4516, `PHAR`: **0.5217** vs 0.4400, `ARTS`: **0.4000** vs 0.3636).

---

## 5. Error Analysis: False Positives and Missed Tags

| Model | Categories with Highest False Suggestions (FP) | Categories with Highest Missed Tags (FN) | Key Error Mechanism |
| :--- | :--- | :--- | :--- |
| **Model 1: Keyword Baseline** | `MEDI` (70 FP), `PSYC` (65 FP), `AGRI` (54 FP), `CHEM` (53 FP) | `MULT` (24 FN), `BIOC` (15 FN), `ENGI` (15 FN), `MEDI` (13 FN) | **Lexical Overtriggering:** Keyword baseline matches common polysemous words (e.g., "behavior", "plant", "analysis") regardless of academic context. Complete failure on `MULT` (24/25 missed) due to lack of specific single-domain vocabulary. |
| **Model 2: TF-IDF + OvR** | `BIOC` (40 FP), `CHEM` (28 FP), `AGRI` (24 FP), `PHAR` (20 FP) | `ENVI` (15 FN), `ENGI` (13 FN), `IMMU` (12 FN), `MATE` (10 FN) | **Inter-domain Vocabulary Overlap:** Biochemistry, chemistry, and pharmacology share dense biochemical terminology (e.g., "synthesis", "assay", "molecule"). Environmental and engineering articles often lack concentrated distinctive sublinear TF terms. |
| **Model 3: Sentence Transformers** | `BIOC` (45 FP), `CHEM` (33 FP), `ENVI` (30 FP), `AGRI` (30 FP) | `MEDI` (18 FN), `ENGI` (14 FN), `ENVI` (10 FN), `MATE` (10 FN) | **Semantic Dilution via Mean Pooling:** When a 5,000-word article has 35 chunks, methodology and background sections dilute specific disease or diagnostic terms, resulting in conservative probabilities and 18 missed `MEDI` tags. |

---

## 6. Operational & Latency Benchmark

All timing benchmarks were recorded individually on each of the 300 test articles using Python's high-resolution `time.perf_counter()` on a 12-core CPU workstation.

| Operational Metric | Model 1: Keyword Baseline | Model 2: TF-IDF + OvR | Model 3: Sentence Transformers | Operational Winner |
| :--- | :---: | :---: | :---: | :---: |
| **Model Artifact Size on Disk** | **0 KB** (in-code) | 3.81 MB (3,990,690 bytes) | **69.1 KB** (70,762 bytes) | **Model 3** (smallest ML model) |
| **Median Latency** | 256.38 ms | **8.18 ms** | 2,020.17 ms (~2.02 s) | **Model 2** (**247× faster**) |
| **Mean Latency** | 273.50 ms | **8.55 ms** | 2,246.17 ms (~2.25 s) | **Model 2** (**263× faster**) |
| **P95 Latency (95th Percentile)** | 534.36 ms | **13.30 ms** | 3,896.55 ms (~3.90 s) | **Model 2** (**293× faster**) |
| **Short Article Latency ($< 3$k words)** | 107.93 ms | **5.35 ms** | 905.27 ms | **Model 2** (**169× faster**) |
| **Long Article Latency ($\ge 3$k words)** | 327.71 ms | **9.59 ms** | 2,685.23 ms (~2.69 s) | **Model 2** (**280× faster**) |
| **Articles Flagged for Review** | 0 / 300 (0.0%) | **26 / 300 (8.7%)** | 0 / 300 (0.0%) | **Model 2** (active review filter) |

![Inference Latency Comparison](file:///C:/Users/KAMALIKA/OneDrive/Desktop/projects/internship%20projects/Automated%20content%20tagging/reports/figures/inference_latency_comparison.png)

![Review Recommendation Rate](file:///C:/Users/KAMALIKA/OneDrive/Desktop/projects/internship%20projects/Automated%20content%20tagging/reports/figures/review_recommendation_rate.png)

---

## 7. Comparative Model Trade-Off Analysis

```
                              THE ACCURACY - LATENCY - FOOTPRINT TRILEMMA
                              
                     [ Model 2: TF-IDF + OvR ]
                     ★ Best Micro-F1 (0.6348)
                     ★ Blazing Speed (8.18 ms)
                     ★ Active Review Filter (8.7%)
                     ▲ Artifact Size: 3.81 MB
                            /         \
                           /           \
                          /             \
                         /               \
 [ Model 1: Keyword Baseline ]       [ Model 3: Sentence Transformers ]
 ▲ No Artifact (0 KB)                ▲ Tiny Artifact: 69.1 KB
 ▲ Moderate Speed (256 ms)           ▲ Strong Niche F1 (MATE, PSYC, PHAR)
 ▼ Poor Accuracy (0.4348 F1)         ▼ CPU Latency: 2,020 ms (Sliding Chunks)
 ▼ High False Positives              ▼ 0% Flagged (Overconfident Scores)
```

1. **Accuracy & Generalization:**
   Model 2 outperforms Model 3 across the full test set (+3.27% Micro-$F_1$, +3.16% Macro-$F_1$, +2.25% Recall@3). TF-IDF with 2× title weighting strongly captures discriminative scientific n-grams (e.g. chemical names, medical abbreviations) that dense sentence embeddings partially dilute across 35 mean-pooled chunks.
2. **Computational Efficiency & Dashboard Responsiveness:**
   In an enterprise B2B SaaS web application (React frontend + FastAPI backend), latency is paramount. Model 2 returns tag recommendations in **8.18 ms** (P95: 13.30 ms), enabling instantaneous auto-complete and real-time tagging as authors compose articles. In contrast, Model 3 requires **2,020 ms to 3,896 ms** on CPU per article due to processing 34 sequential chunks through the transformer.
3. **Operational Review Safety:**
   Model 2 successfully flags 26 out of 300 articles (8.67%) whose top prediction confidence is below 0.60. This guarantees a safe human-in-the-loop review mechanism for ambiguous or cross-disciplinary submissions.
4. **Model Footprint:**
   Model 3 achieves an impressively compact artifact size of **69.1 KB** (decoupling the classification head from the backbone), while Model 2 requires **3.81 MB** to store its 20,000-term TF-IDF sparse vocabulary matrix. However, 3.81 MB is trivially small for modern servers and loads in $< 50$ ms.

---

## 8. Final Production Recommendation

### Primary Production Engine: **Model 2 (TF-IDF + One-vs-Rest Logistic Regression)**

**Justification:**
1. **Superior Overall Predictive Performance:** Achieves the highest Micro-$F_1$ (0.6348), Macro-$F_1$ (0.5952), Recall@3 (81.15%), and Exact Match Subset Accuracy (24.33%) on the untouched test split.
2. **Sub-10ms Interactive Latency:** At **8.18 ms** median latency, Model 2 easily satisfies enterprise SLA requirements for live, non-blocking UI interactions in the React Content Intelligence dashboard.
3. **Active Editorial Safety:** Automatically routes uncertain articles (8.7%) to the Tag Review queue.
4. **Lightweight Operational Dependencies:** Requires no GPU hardware, specialized C++ inference engines, or multi-gigabyte memory allocations.

### Secondary / Complementary Role for Model 3:
Model 3 (`sentence-transformers/all-MiniLM-L6-v2`) should be retained in the platform architecture for **offline semantic capabilities**:
* **Vector Search & Semantic Retrieval:** Utilizing the 384-dimensional document embeddings stored in `artifacts/cache/` for semantic article recommendations and related-post discovery.
* **Hybrid Ensemble Candidate:** Model 3 can be queried asynchronously for borderline articles where Model 2 flags review recommendations, specifically in psychology (`PSYC`), pharmacology (`PHAR`), and materials science (`MATE`).

---

## 9. Unit Testing Verification

A dedicated evaluation unit test suite was implemented in `tests/test_evaluation.py`. All tests were verified in verbose mode across the entire codebase:

```
Command: .venv\Scripts\python.exe -m unittest discover tests -v

Test Modules Executed:
1. tests/test_create_splits.py        (2 tests)  ... OK
2. tests/test_evaluation.py           (5 tests)  ... OK
3. tests/test_inspect_dataset.py      (19 tests) ... OK
4. tests/test_keyword_baseline.py     (9 tests)  ... OK
5. tests/test_taxonomy.py             (11 tests) ... OK
6. tests/test_tfidf_ovr.py            (11 tests) ... OK
7. tests/test_transformer_chunking.py (14 tests) ... OK

----------------------------------------------------------------------
Ran 71 tests in 9.948s

OK (100% pass rate, 0 failures, 0 errors, 0 regressions)
```

---

## 10. Next Milestone Roadmap

With the model benchmarking phase concluded and Model 2 established as the production champion:
1. **Milestone 6A: FastAPI Backend Integration:**
   * Wire `models_saved/tfidf_ovr_model.joblib` into the backend inference service (`backend/app/api/endpoints.py`).
   * Expose `/api/predict`, `/api/taxonomy`, `/api/health`, and `/api/review-queue` endpoints.
2. **Milestone 6B: Frontend Live Inference Wiring:**
   * Connect the React `ArticleTagging.jsx` and `TagReview.jsx` pages to live backend prediction endpoints.
   * Enable real-time tag suggestions, confidence badges, and human-in-the-loop review approvals.
