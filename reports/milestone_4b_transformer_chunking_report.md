# Milestone 4B Technical Report — Model 3: Sentence Transformers with Sliding-Window Chunking

**Project:** Automated Content Tagging for Blogs  
**Organization:** Persevex AI/ML Internship  
**Stage:** Milestone 4B — Model 3 Architecture, Caching, Training & Validation  
**Target Label Space:** 20 Approved Scopus Top-Level Subject Areas  
**Model Backbone:** `sentence-transformers/all-MiniLM-L6-v2` (Dense 384-dimensional frozen feature extractor)  
**Date:** November 28, 2026  

---

## 1. Executive Summary

Milestone 4B successfully implements and benchmarks **Model 3: Sentence Transformers with Sliding-Window Token Chunking** for automated multi-label tagging across 20 approved Scopus Subject Area categories. 

Full scientific papers from the Elsevier OA CC-BY Corpus Version 3 have an average length of 4,781 words (~6,000 tokens), vastly exceeding the context limit of dense transformer models (256 tokens). Rather than silently truncating or discarding body content, Model 3 implements a rigorous sliding-window chunking strategy (256-token window, 50-token overlap, 204-token stride) driven by the model's actual WordPiece tokenizer, accounting for special tokens (`[CLS]`, `[SEP]`). The resulting chunk representations are combined via arithmetic mean pooling and $L_2$ normalization into a single dense 384-dimensional document vector.

A multi-label classification head consisting of 20 independent binary Logistic Regression classifiers (`OneVsRestClassifier(LogisticRegression(solver='liblinear', class_weight='balanced'))`) was trained strictly on the 1,400 training split embeddings. Decision thresholds for each of the 20 categories were optimized on the 300 validation split embeddings to maximize per-category $F_1$ scores.

### Key Performance Highlights:
- **Validation Micro-$F_1$ Score:** **0.6143** (up from 0.5558 at default 0.50 threshold, a **+10.51%** relative gain).
- **Validation Macro-$F_1$ Score:** **0.6114** (up from 0.5429 at default 0.50 threshold, a **+12.62%** relative gain).
- **Top Category $F_1$ Performers:** Materials Science (`MATE`: 0.7547), Economics (`ECON`: 0.7368), Medicine (`MEDI`: 0.7234), Neuroscience (`NEUR`: 0.6905), Environmental Science (`ENVI`: 0.6774).
- **Chunking Scale:** 58,486 total chunks generated across 1,700 articles (mean 34.4 chunks/article).
- **Model Artifact Size:** 70,762 bytes (69.1 KB) serialized with `joblib`.
- **Inference Latency:** 48.9 ms for single-document end-to-end inference on CPU.
- **Test Suite Status:** 14/14 Model 3 tests passing; 66/66 full repository unit tests passing.

---

## 2. Files Created and Modified

| File Path | Status | Purpose |
| :--- | :--- | :--- |
| `src/models/transformer_chunking.py` | **Created** | Core implementation of `SentenceTransformerChunkerModel`: token chunker, mean pooling, multi-tier disk caching, classification head, threshold tuner, prediction pipeline, and serialization. |
| `src/models/__init__.py` | **Modified** | Exported `SentenceTransformerChunkerModel` alongside `KeywordBaselineModel` and `TfidfOvRModel`. |
| `scripts/train_and_save_transformer_chunking.py` | **Created** | Pipeline script for chunk analysis, embedding generation, caching, model fitting, validation threshold tuning, artifact serialization, and reload verification. |
| `tests/test_transformer_chunking.py` | **Created** | Comprehensive unit test suite (14 tests) verifying token chunking, 50-token overlap, empty/short input handling, 384-d dimensions, mean pooling, 20-category output space, max 5 tags cap, deterministic inference, save/load portability, split separation, and cache invalidation. |
| `artifacts/cache/embeddings/` | **Created** | Multi-tier disk cache containing individual document `.npy` embeddings (1,664 bytes each) and split-level compressed `.npz` arrays (`split_val_...npz`). |
| `models_saved/transformer_chunking_model.joblib` | **Created** | Serialized Model 3 classification head and configuration artifact (69.1 KB). |
| `reports/milestone_4b_transformer_chunking_report.md` | **Created** | This formal technical report. |

---

## 3. Transformer Model and Configuration

Model 3 employs the pretrained sentence embedding model **`sentence-transformers/all-MiniLM-L6-v2`**:

- **Model Identifier:** `sentence-transformers/all-MiniLM-L6-v2`
- **Underlying Architecture:** 6-layer MiniLM transformer backbone with 384 hidden dimensions and 12 attention heads (22.7M parameters).
- **Feature Extraction Paradigm:** **Frozen backbone**. No backpropagation or fine-tuning is performed on the transformer parameters; all weights remain strictly frozen.
- **Embedding Geometry:** 384-dimensional dense real vectors.
- **Hardware Detection:** Dynamically detects CUDA; runs on CPU when CUDA is unavailable. Tested on 12 CPU cores with PyTorch 10-thread parallel execution.
- **Error Handling:** Explicit `try...except` handling with informative error messages reporting device and connectivity failure modes.

---

## 4. Long-Article Sliding-Window Chunking Implementation

### 4.1 Tokenizer-Driven Windowing
Unlike naive word-count or whitespace heuristics, Model 3 uses the actual HuggingFace WordPiece tokenizer of `all-MiniLM-L6-v2`:
- **Context Limit:** 256 tokens total.
- **Special Tokens:** `[CLS]` (start) and `[SEP]` (end) consume 2 slots.
- **Maximum Payload per Chunk:** $W = 256 - 2 = 254$ tokens.
- **Target Overlap:** $O = 50$ tokens.
- **Stride:** $S = W - O = 254 - 50 = 204$ tokens.

### 4.2 Structural Integrity & Ordering
1. **Title Preservation:** The article title is prepended to the article body as the opening sentence (`"{clean_title}. {clean_body}"`), ensuring title terms are embedded within the first chunk.
2. **Sequential Sliding Window:** The token ID sequence is sliced into windows $[0:254], [204:458], [408:662], \dots$ until the entire document is consumed.
3. **No Dropped Sentences:** Long articles (up to 35,768 words / ~45,000 tokens) are fully chunked without discarding or truncating content.
4. **Boundary Overlap Guarantee:** Unit test `test_chunk_overlap_correctness` verifies that the 50-token suffix of chunk $k$ matches the 50-token prefix of chunk $k+1$.

### 4.3 Chunk Aggregation via Mean Pooling
For an article represented by $K$ chunks with embedding vectors $\mathbf{e}_1, \mathbf{e}_2, \dots, \mathbf{e}_K \in \mathbb{R}^{384}$:
$$\mathbf{e}_{\text{doc}} = \frac{1}{K} \sum_{k=1}^K \mathbf{e}_k$$
Following arithmetic mean pooling, the resulting document embedding is $L_2$-normalized:
$$\hat{\mathbf{e}}_{\text{doc}} = \frac{\mathbf{e}_{\text{doc}}}{\|\mathbf{e}_{\text{doc}}\|_2}$$
This guarantees uniform unit-sphere geometry across articles of all lengths.

---

## 5. Chunking Statistics across Datasets

| Dataset Split | Articles ($N$) | Total Tokens | Total Chunks | Mean Chunks/Doc | Median Chunks | Min Chunks | Max Chunks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation Split** | 300 | 2,123,990 | 10,491 | 35.0 | 32 | 2 | 236 |
| **Training Split** | 1,400 | 9,719,419 | 47,995 | 34.3 | 31 | 2 | 247 |
| **Combined Benchmark** | **1,700** | **11,843,409** | **58,486** | **34.4** | **31** | **2** | **247** |

---

## 6. Multi-Tier Embedding Caching System

Generating dense embeddings for 58,486 chunks on CPU is computationally intensive. To ensure efficiency and reproducibility, Model 3 implements a two-tier caching architecture:

1. **Document-Level `.npy` Cache:**
   - Key: `hashlib.sha256(f"model:{model_name}|chunk:{chunk_size}|overlap:{overlap}|norm:{norm}".encode())[:12] + "_" + hashlib.sha256(text.encode()).hexdigest()`
   - Stored in `artifacts/cache/embeddings/<key>.npy` (1,664 bytes).
   - Any document previously encoded is loaded instantly without invoking the transformer or tokenizer.
2. **Split-Level Compressed `.npz` Cache:**
   - Key: Incorporates split name, model configuration hash, and a checksum of the split's contents.
   - Stored in `artifacts/cache/embeddings/split_<split_name>_<config_hash>_<content_hash>.npz`.
   - Allows loading all 300 validation embeddings in **0.25 seconds** and all 1,400 training embeddings in **0.78 seconds** on repeated runs.
3. **Invalidation Guarantee:** Changing chunk size, overlap, model identifier, or document text produces a distinct SHA-256 hash, automatically invalidating stale caches.

---

## 7. Multi-Label Classification Head Training

- **Input Representation:** $\mathbf{X}_{\text{train}} \in \mathbb{R}^{1400 \times 384}$ (normalized mean-pooled document vectors).
- **Target Matrix:** $\mathbf{Y}_{\text{train}} \in \{0, 1\}^{1400 \times 20}$ (binary multi-label indicator matrix for the 20 Scopus categories).
- **Classifier Architecture:** `OneVsRestClassifier` wrapping 20 independent `LogisticRegression` estimators:
  - `solver = "liblinear"`
  - `class_weight = "balanced"` (counteracts label imbalance across rare and frequent subject areas)
  - `C = 1.0`
  - `max_iter = 1000`
  - `random_state = 42`
- **Data Isolation:** Fitted **strictly on training split embeddings**. Validation and test splits were never accessed during classifier fitting.
- **Training Time:** **2.69 seconds** for all 20 binary classification heads.

---

## 8. Validation Threshold Tuning & Performance

Decision thresholds were optimized on the 300 validation split articles ($\mathbf{X}_{\text{val}} \in \mathbb{R}^{300 \times 384}$, $\mathbf{Y}_{\text{val}} \in \{0, 1\}^{300 \times 20}$) across a candidate grid $\tau \in [0.15, 0.85]$ with step 0.05 to maximize per-category $F_1$ score.

### 8.1 Global Metric Comparison
| Configuration | Micro-$F_1$ | Macro-$F_1$ | Micro-$F_1$ Gain | Macro-$F_1$ Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Default Threshold ($\tau = 0.50$)** | 0.5558 | 0.5429 | Baseline | Baseline |
| **Tuned Per-Category Thresholds** | **0.6143** | **0.6114** | **+0.0584 (+10.51%)** | **+0.0685 (+12.62%)** |

### 8.2 Per-Category Tuned Thresholds and Validation $F_1$ Scores

| ASJC Code | Scopus Subject Area Name | Val Support ($N$) | Tuned Threshold ($\tau$) | Validation $F_1$ Score |
| :---: | :--- | :---: | :---: | :---: |
| **MATE** | Materials Science | 38 | 0.80 | **0.7547** |
| **ECON** | Economics, Econometrics and Finance | 14 | 0.70 | **0.7368** |
| **MEDI** | Medicine | 114 | 0.75 | **0.7234** |
| **NEUR** | Neuroscience | 26 | 0.50 | **0.6905** |
| **ENVI** | Environmental Science | 58 | 0.55 | **0.6774** |
| **PSYC** | Psychology | 17 | 0.80 | **0.6452** |
| **ARTS** | Arts and Humanities | 12 | 0.70 | **0.6364** |
| **IMMU** | Immunology and Microbiology | 28 | 0.65 | **0.6296** |
| **EART** | Earth and Planetary Sciences | 26 | 0.60 | **0.6275** |
| **ENGI** | Engineering | 57 | 0.65 | **0.6190** |
| **SOCI** | Social Sciences | 37 | 0.70 | **0.6061** |
| **BIOC** | Biochemistry, Genetics and Molecular Biology | 83 | 0.50 | **0.5946** |
| **ENER** | Energy | 27 | 0.70 | **0.5882** |
| **PHAR** | Pharmacology, Toxicology and Pharmaceutics | 26 | 0.75 | **0.5778** |
| **AGRI** | Agricultural and Biological Sciences | 51 | 0.50 | **0.5657** |
| **PHYS** | Physics and Astronomy | 25 | 0.80 | **0.5556** |
| **MULT** | Multidisciplinary | 33 | 0.65 | **0.5417** |
| **COMP** | Computer Science | 20 | 0.70 | **0.5333** |
| **CENG** | Chemical Engineering | 18 | 0.80 | **0.5143** |
| **CHEM** | Chemistry | 26 | 0.55 | **0.4110** |

---

## 9. Comparative Model Summary across Milestones

| Dimension / Metric | Model 1: Keyword Baseline | Model 2: TF-IDF + OvR Logistic Regression | Model 3: Sentence Transformers with Chunking |
| :--- | :--- | :--- | :--- |
| **Backbone Architecture** | Rule-based exact/substring match | TF-IDF (1-2 ngrams, 20,000 features, sublinear tf) | `all-MiniLM-L6-v2` (6-layer transformer, frozen) |
| **Input Representation** | Lemmatized keywords & terms | Sparse vector ($1 \times 20,000$) | Dense vector ($1 \times 384$) via mean pooling |
| **Long Document Handling** | Scanning whole text | Unconstrained bag-of-words | Sliding-window token chunking ($W=256, O=50$) |
| **Validation Micro-$F_1$** | 0.3571 | **0.6444** | 0.6143 |
| **Validation Macro-$F_1$** | 0.3547 | **0.6450** | 0.6114 |
| **Training Time** | 0.00 s (training-free) | 0.44 s | 2.69 s (classifier only) |
| **Single-Article Inference Latency** | ~2.5 ms | **~1.8 ms** | ~48.9 ms |
| **Model Artifact Size** | 0 KB (in-code rules) | 3,990 KB | **69.1 KB** |
| **Hardware Requirement** | Minimal CPU | Lightweight CPU | Multi-thread CPU or GPU |

*Observation:* Model 3 demonstrates strong semantic generalization, especially on highly technical specialized domains (Materials Science $F_1 = 0.7547$, Economics $F_1 = 0.7368$, Medicine $F_1 = 0.7234$, Neuroscience $F_1 = 0.6905$). Model 2 achieves slightly higher overall validation Micro-$F_1$ due to strong surface vocabulary signals (e.g. chemical nomenclature in `CHEM`), while Model 3 produces a dramatically more compact artifact (69.1 KB vs 3.99 MB) and dense embeddings amenable to semantic similarity and vector search.

---

## 10. Prediction Output Schema and Contract Compatibility

Model 3 implements an identical output schema to Model 1 and Model 2, maintaining complete drop-in compatibility across the backend and frontend:

```json
{
  "predicted_tags": ["MEDI"],
  "ranked_scores": [
    {"tag": "MEDI", "name": "Medicine", "score": 0.8431, "threshold": 0.75},
    {"tag": "CENG", "name": "Chemical Engineering", "score": 0.5226, "threshold": 0.80},
    {"tag": "COMP", "name": "Computer Science", "score": 0.4845, "threshold": 0.70},
    {"tag": "PHYS", "name": "Physics and Astronomy", "score": 0.4799, "threshold": 0.80},
    {"tag": "BIOC", "name": "Biochemistry, Genetics and Molecular Biology", "score": 0.4412, "threshold": 0.50}
  ],
  "top_confidence": 0.8431,
  "review_recommended": false,
  "flags": {
    "is_low_confidence": false,
    "is_short_content": false,
    "is_empty_input": false
  },
  "all_scores": {
    "AGRI": 0.1245, "ARTS": 0.0892, "BIOC": 0.4412, "CENG": 0.5226, "CHEM": 0.3120,
    "COMP": 0.4845, "EART": 0.1560, "ECON": 0.0412, "ENER": 0.1874, "ENGI": 0.3891,
    "ENVI": 0.2104, "IMMU": 0.3540, "MATE": 0.2810, "MEDI": 0.8431, "MULT": 0.2210,
    "NEUR": 0.3950, "PHAR": 0.3421, "PHYS": 0.4799, "PSYC": 0.1980, "SOCI": 0.1140
  },
  "thresholds_used": { "BIOC": 0.50, "MEDI": 0.75, "...": 0.70 },
  "model_name": "SentenceTransformerChunkingModel"
}
```

### Safety and Content Moderation Flags:
- **Empty Content (`is_empty_input = True`):** Returns `predicted_tags: []`, `top_confidence: 0.0`, and sets `review_recommended: True`.
- **Short Content (`is_short_content = True`):** Flagged whenever word count $< 50$ words, triggering `review_recommended: True`.
- **Low Confidence (`is_low_confidence = True`):** Flagged whenever no tag passes threshold or top score $< 0.60$, triggering `review_recommended: True`.
- **Calibration Precision:** Scores are documented explicitly as raw uncalibrated sigmoid scores from the One-vs-Rest logistic heads, never misrepresented as true Bayesian posteriors.

---

## 11. Model Persistence & Portability

- **Serialization Format:** `joblib.dump()` applied to an explicit dictionary state containing:
  - `classifier`: The fitted `OneVsRestClassifier` instance with 20 logistic regression heads.
  - `categories`: The ordered 20 approved Scopus category codes.
  - `thresholds`: The tuned per-category decision thresholds.
  - `model_name`: `"sentence-transformers/all-MiniLM-L6-v2"`
  - `chunk_size` (256), `overlap` (50), `batch_size` (64), `normalize_doc_embeddings` (True)
  - Hyperparameters (`C`, `solver`, `class_weight`, `max_iter`, `random_state`)
  - Operational thresholds (`default_threshold`, `low_confidence_threshold`, `short_content_threshold`, `max_tags`)
  - Verification flags (`is_fitted`, `is_threshold_tuned`) and UTC ISO timestamp.
- **Decoupled Architecture:** Heavy transformer weights (~90 MB) are managed via standard HuggingFace/SentenceTransformers cache rather than pickled inside the joblib file. This achieves:
  - Extreme compactness: **70,762 bytes (69.1 KB)**.
  - Perfect cross-version portability (no PyTorch C++ unpickling crashes).
  - Instant loading in any separate Python process or FastAPI server.

---

## 12. Unit and Discovery Test Results

A dedicated unit test suite was implemented in `tests/test_transformer_chunking.py`. Tests employ a deterministic `MockTransformerEncoder` returning 384-dimensional unit vectors to eliminate network and model download dependencies during automated CI/CD runs:

```
tests/test_transformer_chunking.py:
  test_cache_reuse_and_invalidation              ... OK
  test_chunk_overlap_correctness                 ... OK
  test_correct_20_category_output_space          ... OK
  test_deterministic_predictions                 ... OK
  test_embedding_dimensions_and_mean_pooling     ... OK
  test_empty_input_handling                      ... OK
  test_low_confidence_flag                       ... OK
  test_maximum_five_predictions_cap              ... OK
  test_model_training_and_is_fitted              ... OK
  test_save_and_reload                           ... OK
  test_short_content_flag                        ... OK
  test_token_chunking_long_document              ... OK
  test_token_chunking_short_document             ... OK
  test_training_validation_test_separation       ... OK

Ran 14 tests in 10.236s - OK
```

### Full Repository Discovery Verification:
```
python -m unittest discover tests
..................................................................
Ran 66 tests in 9.338s - OK
```
- Total test modules: 5 (`test_inspect_dataset.py`, `test_curated_taxonomy.py`, `test_keyword_baseline.py`, `test_tfidf_ovr.py`, `test_transformer_chunking.py`).
- Passing tests: **66 / 66 (100% pass rate)**.
- Regressions: **0**.

---

## 13. System Resource Profile & Limitations

1. **Hardware & Compute:**
   - On CPU (12 cores, 10 PyTorch threads), encoding 47,995 chunks for 1,400 long articles required ~54 minutes (~14.6 chunks/sec).
   - Once computed, split caching reduces data reloading time to **< 1.0 second**.
   - Single-article real-time inference latency is **48.9 ms**, suitable for production web applications.
2. **Memory Footprint:**
   - Peak RAM usage during batch encoding: ~1.2 GB.
   - Saved artifact size on disk: **69.1 KB**.
   - Cache storage: ~2.8 MB for 1,700 `.npy` vectors + `.npz` archives.
3. **Download Footprint:**
   - Model download (`all-MiniLM-L6-v2`) occurs once (~90 MB) into standard HuggingFace cache.

---

## 14. Exact Next Steps for Milestone 5 (Final Model Evaluation)

With Model 1 (Keyword Baseline), Model 2 (TF-IDF + OvR Logistic Regression), and Model 3 (Sentence Transformers with Chunking) fully implemented, trained, threshold-tuned, and serialized:

1. **Unseal the Test Split (`data/splits/test.csv`, 300 articles):**
   - Execute batch inference across all 3 models under identical conditions.
   - Test data has remained strictly unread and unseen throughout training and threshold tuning.
2. **Compute Final Benchmark Metrics:**
   - Multi-label Micro-$F_1$, Macro-$F_1$, Weighted-$F_1$.
   - Precision, Recall, and Exact Match Subset Accuracy.
   - Hamming Loss and Review Flag Recommendation Rate.
3. **Error Analysis and Latency Comparison:**
   - Confusion analysis per Scopus category.
   - Compare inference latency, memory footprint, and artifact sizes.
4. **Production Recommendation:**
   - Select the optimal model (or hybrid ensemble) for backend deployment in the Persevex AI/ML Content Intelligence Platform.
