# Milestone 3A: Expanded Dataset Analysis and Taxonomy Feasibility Report

**Project**: Automated Content Tagging for Blogs  
**Organization**: Persevex AI/ML Internship  
**Corpus Source**: Elsevier OA CC-BY Corpus Version 3 (CC BY 4.0)  
**Date of Audit**: November 25, 2026  
**Auditor**: Persevex AI/ML Engineering  

---

## Executive Summary

To establish an empirically grounded, reproducible foundation for the three mandatory multi-label classification architectures (**Model 1: Keyword Baseline**, **Model 2: TF-IDF + One-vs-Rest Logistic Regression**, and **Model 3: Sentence Transformers + Chunking**), we expanded the dataset analysis from the initial 250-article sample to **2,000 genuine articles** extracted directly from the Elsevier OA CC-BY Corpus Version 3.

### Key Empirical Findings:
1. **Raw Author Keyword Sparsity**: Author-assigned keywords exhibit extreme open-vocabulary sparsity. Among 9,593 keyword occurrences across 2,000 articles, there are **8,111 unique keywords**. Over 84% appear exactly once. The highest-frequency raw keyword (`fmri`) occurs only 16 times (0.80% of articles). Selecting even the Top 100 raw keywords covers only **24.00%** of articles, leaving **76.00%** of articles with zero ground-truth labels.
2. **Subject-Area Feasibility (`metadata.subjareas`)**: In contrast, Scopus top-level subject areas contain exactly **27 standardized disciplines** with **100.0% article coverage** (zero articles with no labels) and **56.40% multi-label coverage** (1,128 articles have $\ge 2$ labels; average 1.80 labels per article).
3. **Curated Keyword Taxonomy**: Synthesizing 25 canonical topic tags with a strict 294-term alias mapping boosts keyword coverage to **30.55%** (611 articles), but still leaves **69.45%** of articles unlabelled due to the radical diversity of scientific journals.
4. **Primary Taxonomy Recommendation**: We recommend adopting the **Scopus 27-Class Standardized Subject Taxonomy** as the primary ground-truth label space for multi-label training and benchmark comparison. It guarantees zero data-starvation, provides robust multi-label evaluation across frequent and rare classes, and uses an official international standard.

---

## 1. Dataset Inspection & Ingestion Integrity

### 1.1 Ingestion Methodology
- **Source**: Elsevier OA CC-BY Corpus Version 3 (`json.zip` containing 40,091 open-access research articles).
- **Extraction Protocol**: High-throughput streaming via HTTP Range requests (`HttpRangeReader` and `StreamBuffer`), avoiding complete download of the 1 GB archive.
- **Sample Size**: Exactly **2,000 genuine articles** extracted in 69.9 seconds (28.6 articles/sec).
- **Storage Location**:
  - Raw JSONL: `data/raw/elsevier_oa_2k_raw.jsonl` (194,644,490 bytes)
  - Mapped CSV: `data/raw/elsevier_oa_2k_mapped.csv` (66,490,983 bytes)
  - Mapped JSONL: `data/raw/elsevier_oa_2k_mapped.jsonl` (66,796,035 bytes)
  - *All raw data files are excluded from Git via `.gitignore`.*

### 1.2 Schema Verification & Field Mapping
The JSON structure was verified against the official `json_scheme.txt`:

| Target Field | Source Field in Raw JSON | Transformation & Validation Rules | Null Count | Blank Count |
| :--- | :--- | :--- | :--- | :--- |
| `post_id` | `doc.docId` | Unique article identifier (e.g., `S0197018615000054`) | 0 (0.00%) | 0 (0.00%) |
| `title` | `doc.metadata.title` | Full article title | 0 (0.00%) | 0 (0.00%) |
| `body` | `doc.body_text` | Reconstructed sentences **sorted strictly by `startOffset`** | 0 (0.00%) | 0 (0.00%) |
| `abstract` | `doc.abstract` | Abstract text string | 20 (1.00%) | 0 (0.00%) |
| `original_keywords` | `doc.metadata.keywords` | Verbatim author keywords preserved as JSON array | 0 (0.00%) | 0 (0.00%) |
| `tags` | `doc.metadata.keywords` | Normalized lowercase tokens | 0 (0.00%) | 0 (0.00%) |
| `subject_areas` | `doc.metadata.subjareas` | List of 4-letter Scopus discipline codes | 0 (0.00%) | 0 (0.00%) |
| `asjc_codes` | `doc.metadata.asjc` | List of 4-digit ASJC sub-discipline codes | 0 (0.00%) | 0 (0.00%) |
| `publication_year`| `doc.metadata.pub_year` | Integer publication year | 0 (0.00%) | 0 (0.00%) |

### 1.3 Critical Finding: Body Sentence Ordering
In the raw Elsevier JSON files, sentences in `body_text` are **not stored in chronological reading order**. For example, in article `S0197018615000054`, sentences from *Results* (offset 29,013) appeared before *Introduction* (offset 17,380) and *Cell Culture* (offset 20,913).

**Enforced Solution**: In `src/data/build_expanded_dataset.py`, sentences are sorted strictly by `(startOffset, endOffset)` before joining. This guarantees that Introduction, Methods, Results, Discussion, and Conclusions appear in their true natural sequence without scrambling article context.

### 1.4 Article Length Statistics (Non-Blank Records)
- **Title Words**: Mean = 14.1, Median = 14.0, Min = 2, Max = 35, Std = 4.9 words.
- **Title Chars**: Mean = 105.9, Median = 103.0, Min = 17, Max = 266, Std = 35.7 characters.
- **Body Words**: Mean = 4,791.7, Median = 4,424.0, Min = 327, Max = 35,762, Std = 2,773.5 words.
- **Body Chars**: Mean = 31,214.6, Median = 28,914.5, Min = 2,141, Max = 241,707 characters.

---

## 2. Author Keyword Analysis

### 2.1 Keyword Frequency Distribution
- **Total Articles Evaluated**: 2,000
- **Total Keyword Occurrences (Tokens)**: 9,593
- **Total Unique Keywords**: 8,111
- **Articles with Zero Keywords**: 239 (11.95%)
- **Articles with at Least 1 Keyword**: 1,761 (88.05%)
- **Average Keywords per Article**: 4.80 (Range: 0 to 20)

#### Frequency Threshold Breakdown:
| Frequency Threshold | Number of Keywords Meeting Threshold | Percentage of Unique Keywords |
| :--- | :--- | :--- |
| $\ge 1$ occurrence | 8,111 | 100.00% |
| $\ge 2$ occurrences | 820 | 10.11% |
| $\ge 3$ occurrences | 287 | 3.54% |
| $\ge 5$ occurrences | 87 | 1.07% |
| $\ge 10$ occurrences | 5 | 0.06% |
| $\ge 15$ occurrences | 1 (`fmri`: 16) | 0.01% |
| $\ge 20$ occurrences | 0 | 0.00% |
| $\ge 50$ occurrences | 0 | 0.00% |

> [!WARNING]
> Over **89.89%** of author keywords occur only once across the entire 2,000 articles. Only 5 keywords appear $\ge 10$ times. Relying on raw author keywords as classification labels produces severe data sparsity that impedes supervised ML.

### 2.2 Top 100 Most Frequent Author Keywords
The top 100 keywords and their document frequencies in the 2,000-article corpus:

| Rank | Keyword | Total Occurrences | Document Frequency | Rank | Keyword | Total Occurrences | Document Frequency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | fmri | 16 | 16 | 51 | adhd | 6 | 6 |
| 2 | inflammation | 13 | 13 | 52 | vaccination | 6 | 6 |
| 3 | cancer | 10 | 10 | 53 | evolution | 6 | 6 |
| 4 | biomarker | 10 | 10 | 54 | risk | 6 | 6 |
| 5 | eeg | 10 | 10 | 55 | mri | 5 | 5 |
| 6 | apoptosis | 9 | 9 | 56 | diversity | 5 | 5 |
| 7 | machine learning | 9 | 9 | 57 | environment | 5 | 5 |
| 8 | development | 9 | 9 | 58 | wastewater | 5 | 5 |
| 9 | alzheimer's disease | 9 | 9 | 59 | anaerobic digestion | 5 | 5 |
| 10 | microstructure | 9 | 9 | 60 | monitoring | 5 | 5 |
| 11 | vaccine | 9 | 9 | 61 | food security | 5 | 5 |
| 12 | diabetes | 9 | 9 | 62 | immunogenicity | 5 | 5 |
| 13 | attention | 9 | 9 | 63 | ecosystem services | 5 | 5 |
| 14 | cytotoxicity | 8 | 8 | 64 | atherosclerosis | 5 | 5 |
| 15 | sustainability | 8 | 8 | 65 | macrophages | 5 | 5 |
| 16 | obesity | 8 | 8 | 66 | molecular biology | 5 | 5 |
| 17 | cell biology | 8 | 8 | 67 | carbon | 5 | 5 |
| 18 | simulation | 8 | 8 | 68 | circular economy | 5 | 5 |
| 19 | energy efficiency | 8 | 8 | 69 | life cycle assessment| 5 | 5 |
| 20 | systematic review | 8 | 8 | 70 | gene expression | 5 | 5 |
| 21 | parkinson's disease | 8 | 8 | 71 | gender | 5 | 5 |
| 22 | adaptation | 8 | 8 | 72 | asthma | 5 | 5 |
| 23 | additive manufacturing | 8 | 8 | 73 | working memory | 5 | 5 |
| 24 | mitochondria | 7 | 7 | 74 | influenza | 5 | 5 |
| 25 | stress | 7 | 7 | 75 | synthesis | 5 | 5 |
| 26 | aquaculture | 7 | 7 | 76 | liver | 5 | 5 |
| 27 | modelling | 7 | 7 | 77 | adolescence | 5 | 5 |
| 28 | drosophila | 7 | 7 | 78 | air pollution | 5 | 5 |
| 29 | policy | 7 | 7 | 79 | risk assessment | 5 | 5 |
| 30 | longitudinal | 7 | 7 | 80 | europe | 5 | 5 |
| 31 | rat | 7 | 7 | 81 | energy | 5 | 5 |
| 32 | depression | 7 | 7 | 82 | behavior | 5 | 5 |
| 33 | aging | 7 | 7 | 83 | biomass | 5 | 5 |
| 34 | learning | 7 | 7 | 84 | meta-analysis | 5 | 5 |
| 35 | rna-seq | 7 | 7 | 85 | optimization | 5 | 5 |
| 36 | governance | 7 | 7 | 86 | uk | 5 | 5 |
| 37 | big data | 7 | 7 | 87 | hippocampus | 5 | 5 |
| 38 | anxiety | 6 | 6 | 88 | deep learning | 4 | 4 |
| 39 | resilience | 6 | 6 | 89 | frontotemporal dementia | 4 | 4 |
| 40 | climate change | 6 | 6 | 90 | kenya | 4 | 4 |
| 41 | agriculture | 6 | 6 | 91 | innovation | 4 | 4 |
| 42 | transcriptome | 6 | 6 | 92 | x-ray diffraction | 4 | 4 |
| 43 | proteomics | 6 | 6 | 93 | children | 4 | 4 |
| 44 | education | 6 | 6 | 94 | morphology | 4 | 4 |
| 45 | mechanical properties | 6 | 6 | 95 | thermal conductivity| 4 | 4 |
| 46 | oxidative stress | 6 | 6 | 96 | pcr | 4 | 4 |
| 47 | india | 6 | 6 | 97 | antibacterial | 4 | 4 |
| 48 | emotion | 6 | 6 | 98 | photovoltaics | 4 | 4 |
| 49 | immunity | 6 | 6 | 99 | silicon | 4 | 4 |
| 50 | memory | 6 | 6 | 100 | bacteria | 4 | 4 |

### 2.3 Article Coverage by Raw Taxonomy Size
If we construct a taxonomy strictly from the Top $N$ raw author keywords:

| Taxonomy Size ($N$) | Articles Covered | Coverage % | Articles with Zero Tags | Zero Tag % |
| :--- | :--- | :--- | :--- | :--- |
| Top 10 | 96 | 4.80% | 1,904 | 95.20% |
| Top 20 | 172 | 8.60% | 1,828 | 91.40% |
| Top 30 | 231 | 11.55% | 1,769 | 88.45% |
| Top 50 | 320 | 16.00% | 1,680 | 84.00% |
| Top 75 | 408 | 20.40% | 1,592 | 79.60% |
| Top 100 | 480 | 24.00% | 1,520 | 76.00% |
| Top 150 | 600 | 30.00% | 1,400 | 70.00% |
| Top 200 | 678 | 33.90% | 1,322 | 66.10% |
| Top 300 | 814 | 40.70% | 1,186 | 59.30% |
| Top 500 | 977 | 48.85% | 1,023 | 51.15% |
| Top 1000 | 1,216 | 60.80% | 784 | 39.20% |

> [!IMPORTANT]
> **Conclusion on Raw Keywords**: Automatically selecting the Top 100 raw keywords is strongly ill-advised. It leaves **76% of articles unlabelled**, and each tag head has only 4 to 16 positive examples. This leads to near-zero macro-F1 scores, excessive class imbalance, and unstable gradient updates during classifier training.

---

## 3. Subject-Area & ASJC Analysis

### 3.1 Metadata Subject Areas (`metadata.subjareas`)
In the Elsevier corpus, `metadata.subjareas` contains high-level discipline codes assigned by journal editorial classifications.
- **Total Occurrences**: 3,608
- **Distinct Subject Area Codes**: Exactly **27**
- **Articles with Zero Codes**: **0 (0.00%)** — 100% coverage across all 2,000 articles.
- **Multi-Label Distribution**:
  - Exactly 1 code: 872 articles (43.60%)
  - Exactly 2 codes: 785 articles (39.25%)
  - Exactly 3 codes: 238 articles (11.90%)
  - Exactly 4 codes: 83 articles (4.15%)
  - Exactly 5 codes: 12 articles (0.60%)
  - Exactly 6 codes: 10 articles (0.50%)
  - **Articles with $\ge 2$ labels**: **1,128 articles (56.40%)**

### 3.2 Full 27 Scopus Subject Areas (Empirical Frequency in 2,000 Articles)
All 27 codes correspond to the official Scopus All Science Journal Classification (ASJC) top-level categories:

| Code | Official Scopus Category Name | Occurrences | % of Articles |
| :--- | :--- | :--- | :--- |
| `BIOC` | Biochemistry, Genetics and Molecular Biology | 399 | 19.95% |
| `MEDI` | Medicine | 344 | 17.20% |
| `ENVI` | Environmental Science | 316 | 15.80% |
| `ENGI` | Engineering | 246 | 12.30% |
| `AGRI` | Agricultural and Biological Sciences | 233 | 11.65% |
| `NEUR` | Neuroscience | 204 | 10.20% |
| `SOCI` | Social Sciences | 185 | 9.25% |
| `MATE` | Materials Science | 170 | 8.50% |
| `MULT` | Multidisciplinary | 167 | 8.35% |
| `IMMU` | Immunology and Microbiology | 164 | 8.20% |
| `ENER` | Energy | 130 | 6.50% |
| `PHAR` | Pharmacology, Toxicology and Pharmaceutics | 127 | 6.35% |
| `CHEM` | Chemistry | 126 | 6.30% |
| `EART` | Earth and Planetary Sciences | 125 | 6.25% |
| `PHYS` | Physics and Astronomy | 113 | 5.65% |
| `COMP` | Computer Science | 95 | 4.75% |
| `PSYC` | Psychology | 90 | 4.50% |
| `CENG` | Chemical Engineering | 82 | 4.10% |
| `ECON` | Economics, Econometrics and Finance | 57 | 2.85% |
| `ARTS` | Arts and Humanities | 50 | 2.50% |
| `VETE` | Veterinary | 48 | 2.40% |
| `BUSI` | Business, Management and Accounting | 45 | 2.25% |
| `MATH` | Mathematics | 33 | 1.65% |
| `HEAL` | Health Professions | 30 | 1.50% |
| `DECI` | Decision Sciences | 18 | 0.90% |
| `NURS` | Nursing | 9 | 0.45% |
| `DENT` | Dentistry | 2 | 0.10% |

### 3.3 ASJC Codes (`metadata.asjc`)
- **Total Occurrences**: 5,022
- **Distinct 4-Digit Codes**: 251 codes
- **Average ASJC Codes per Article**: 2.51
- **Top ASJC Codes**: `1000` (Multidisciplinary General, 167), `1303` (Biochemistry, 112), `2805` (Cognitive Neuroscience, 88), `1312` (Molecular Biology, 88), `2725` (Infectious Diseases, 88), `2500` (General Materials Science, 77), `2308` (Management, Monitoring & Law, 74).

### 3.4 Direct Comparison: Subject Areas vs. Author Keywords

| Property | Author Keywords (`metadata.keywords`) | Scopus Subject Areas (`metadata.subjareas`) |
| :--- | :--- | :--- |
| **Taxonomy Standard** | Open vocabulary, unconstrained free text | Controlled vocabulary, 27 standardized disciplines |
| **Unique Labels** | 8,111 unique terms | Exactly 27 canonical codes |
| **Zero-Label Articles** | 239 articles (11.95%) unlabelled | **0 articles (0.00%) unlabelled** |
| **Coverage at 25-30 Tags** | 8.6% to 11.5% coverage | **100.0% coverage** |
| **Multi-Label Coverage** | < 5% multi-label | **56.40% multi-label ($\ge 2$ tags)** |
| **Sample Size per Tag Head** | 1 to 16 positive samples | **2 to 399 positive samples** |
| **Suitability for OvR Heads** | Very poor (severe gradient starvation) | **Ideal (healthy support per binary head)** |
| **Suitability for P@3 & R@3** | Degenerate (most true sets have size 0) | **Ideal (mean 1.80 labels per post, max 6)** |

---

## 4. Taxonomy Recommendation & Feasibility

### 4.1 Primary Recommendation: The 27-Class Scopus Subject Area Taxonomy
To guarantee scientific validity and mathematical rigor across all three required models, we recommend the **27-Class Scopus Subject Area Taxonomy** as the primary multi-label benchmark.
- **Why**:
  1. It provides complete 100% article coverage across all 2,000 articles.
  2. 56.4% of articles have $\ge 2$ tags, providing a true multi-label problem for Micro-F1, Macro-F1, Precision@3, and Recall@3.
  3. Every tag head has verified ground truth assigned by journal classification.
  4. Models will learn genuine disciplinary representations rather than overfitting to sparse author keyword tokens.

### 4.2 Secondary / Fine-Grained Recommendation: Curated 25-Tag Keyword Taxonomy
For blog-style and granular content tagging, we curated a **25-Tag Canonical Keyword Taxonomy** paired with an alias mapping dictionary of 294 terms derived strictly from the corpus.

```
Canonical Tag: machine-learning-ai
├── machine learning
├── deep learning
├── artificial intelligence
├── convolutional neural network
├── neural networks
├── support vector machine
├── random forest
├── reinforcement learning
└── natural language processing
```

#### Specification of the 25 Canonical Tags:
| Canonical Tag | Human Name | Definition | Occurrences | Articles |
| :--- | :--- | :--- | :--- | :--- |
| `neuroscience-brain` | Neuroscience & Brain Imaging | Studies of the nervous system, brain structures, and neural imaging (fMRI, EEG). | 61 | 55 (2.75%) |
| `machine-learning-ai` | Machine Learning & AI | Computational algorithms that learn patterns from data and neural networks. | 30 | 20 (1.00%) |
| `oncology-cancer` | Oncology & Cancer Biology | Neoplasms, tumor biology, carcinogenesis, apoptosis, and antineoplastic interventions. | 42 | 39 (1.95%) |
| `immunology-virology` | Immunology & Virology | Immune responses, host-pathogen interactions, vaccines, antibodies, and viruses. | 61 | 51 (2.55%) |
| `genomics-genetics` | Genomics & Molecular Genetics | DNA/RNA sequencing, gene regulation, genetic variants, and transcriptome. | 47 | 42 (2.10%) |
| `environmental-sustainability`| Environmental & Sustainability | Ecological preservation, waste management, circular economy, and climate change. | 62 | 57 (2.85%) |
| `materials-engineering` | Materials Science & Engineering| Structure, mechanical properties, characterization, and synthesis of alloys. | 50 | 43 (2.15%) |
| `energy-power-systems` | Energy & Power Systems | Energy conversion, storage devices, photovoltaics, renewables, and batteries. | 33 | 31 (1.55%) |
| `mental-health-psychiatry` | Mental Health & Psychiatry | Psychological disorders, psychiatric symptoms, clinical therapies, and depression. | 44 | 33 (1.65%) |
| `neurodegeneration-dementia` | Neurodegeneration & Dementia | Progressive neuronal decay including Alzheimer's, Parkinson's, and tauopathies. | 30 | 26 (1.30%) |
| `metabolic-cardiovascular-health`| Metabolic & Cardiovascular Health| Endocrine disorders, lipid metabolism, heart disease, diabetes, and vascular health.| 30 | 28 (1.40%) |
| `cognitive-psychology` | Cognitive Psychology & Behavior| Mental processes: perception, attention, working memory, and decision-making. | 51 | 43 (2.15%) |
| `public-health-epidemiology` | Public Health & Epidemiology | Population health patterns, disease prevention, and epidemiological surveillance. | 32 | 30 (1.50%) |
| `social-policy-governance` | Social Policy & Governance | Public policy, government regulation, institutional governance, and education. | 31 | 28 (1.40%) |
| `biomarkers-diagnostics` | Biomarkers & Diagnostics | Measurable biological indicators for detecting pathology or drug response. | 25 | 24 (1.20%) |
| `agriculture-food-science` | Agriculture & Food Science | Crop production, livestock, aquaculture, soil science, and food security. | 26 | 24 (1.20%) |
| `child-adolescent-development` | Child & Adolescent Development | Human growth, pedagogical dynamics, and developmental milestones in youth. | 27 | 24 (1.20%) |
| `microbiology-infectious-disease`| Microbiology & Infections | Bacteria, fungal pathogens, antimicrobial resistance, and microbial ecosystems.| 19 | 17 (0.85%) |
| `chemical-synthesis-catalysis` | Chemical Synthesis & Catalysis | Chemical reaction engineering, molecular synthesis, and catalytic pathways. | 22 | 21 (1.05%) |
| `computational-simulation` | Computational Simulation | Mathematical modeling, finite element analysis, and computational fluid dynamics.| 26 | 26 (1.30%) |
| `data-analytics-big-data` | Data Analytics & Big Data | Large-scale data management, spatial GIS analytics, and telemetry informatics. | 19 | 18 (0.90%) |
| `cellular-molecular-biology` | Cellular & Molecular Biology | Organelles, intracellular pathways, protein interactions, and membrane mechanics. | 44 | 38 (1.90%) |
| `economic-business-systems` | Economics & Business Systems | Macro/microeconomics, corporate finance, market innovation, and supply chain. | 7 | 7 (0.35%) |
| `aging-gerontology` | Aging & Gerontology | Biological aging, longevity mechanisms, frailty, and geriatric health. | 10 | 10 (0.50%) |
| `research-methodology-evidence`| Research Methodology | Systematic review protocols, meta-analyses, and questionnaire validation. | 30 | 26 (1.30%) |

---

## 5. Coverage Analysis Across Proposed Taxonomy Sizes

### 5.1 Scopus Subject Area Coverage:
| Subset Size | Retained Tags Count | Covered Articles ($\ge 1$ tag) | Coverage % | Zero-Tag Articles | Zero-Tag % | Multi-Label Articles ($\ge 2$ tags) | Multi-Label % |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Top 5** | 5 | 1,227 | 61.35% | 773 | 38.65% | 300 | 15.00% |
| **Top 10** | 10 | 1,709 | 85.45% | 291 | 14.55% | 602 | 30.10% |
| **Top 15** | 15 | 1,923 | 96.15% | 77 | 3.85% | 857 | 42.85% |
| **Top 20** | 20 | 1,991 | 99.55% | 9 | 0.45% | 1,035 | 51.75% |
| **Top 25** | 25 | 1,998 | 99.90% | 2 | 0.10% | 1,122 | 56.10% |
| **Full 27** | 27 | **2,000** | **100.00%**| **0** | **0.00%** | **1,128** | **56.40%** |

### 5.2 Curated Keyword Taxonomy Coverage:
- **Retained Canonical Tags**: 25
- **Alias Terms Mapped**: 294
- **Articles with $\ge 1$ Tag**: 611 (30.55%)
- **Articles with Zero Tags**: 1,389 (69.45%)
- **Articles with $\ge 2$ Tags**: 131 (6.55%)

---

## 6. Implementation & Reproducibility Files

The following modular code files and test suites were created:

1. [`src/data/build_expanded_dataset.py`](file:///C:/Users/KAMALIKA/OneDrive/Desktop/projects/internship%20projects/Automated%20content%20tagging/src/data/build_expanded_dataset.py):
   - Implements `HttpRangeReader` and `StreamBuffer` for remote zip streaming.
   - Enforces sequential narrative ordering by sorting sentences with `reconstruct_ordered_body(body_entries)`.
   - Normalizes raw JSON into standardized records with `map_raw_article_doc()`.
2. [`src/taxonomy/scopus_taxonomy.py`](file:///C:/Users/KAMALIKA/OneDrive/Desktop/projects/internship%20projects/Automated%20content%20tagging/src/taxonomy/scopus_taxonomy.py):
   - Standard dictionary of all 27 Scopus subject area codes, official names, definitions, and ASJC 4-digit code ranges.
   - Validation and code resolution functions.
3. [`src/taxonomy/keyword_taxonomy.py`](file:///C:/Users/KAMALIKA/OneDrive/Desktop/projects/internship%20projects/Automated%20content%20tagging/src/taxonomy/keyword_taxonomy.py):
   - Curated 25-tag canonical taxonomy definitions.
   - 294-term reverse alias map `KEYWORD_ALIAS_MAP`.
   - Utility functions `map_keyword_to_canonical()` and `map_article_keywords()`.
4. [`src/taxonomy/coverage_analysis.py`](file:///C:/Users/KAMALIKA/OneDrive/Desktop/projects/internship%20projects/Automated%20content%20tagging/src/taxonomy/coverage_analysis.py):
   - Modular calculation of coverage, zero-tag counts, multi-label counts, and frequency distributions.
5. [`src/taxonomy/__init__.py`](file:///C:/Users/KAMALIKA/OneDrive/Desktop/projects/internship%20projects/Automated%20content%20tagging/src/taxonomy/__init__.py):
   - Package exports for clean imports across models and evaluation scripts.
6. [`tests/test_taxonomy.py`](file:///C:/Users/KAMALIKA/OneDrive/Desktop/projects/internship%20projects/Automated%20content%20tagging/tests/test_taxonomy.py):
   - 11 unit tests covering taxonomy definitions, alias resolution, sentence sorting, and coverage analytics.
7. [`reports/milestone3a_expanded_dataset_taxonomy_report.md`](file:///C:/Users/KAMALIKA/OneDrive/Desktop/projects/internship%20projects/Automated%20content%20tagging/reports/milestone3a_expanded_dataset_taxonomy_report.md):
   - This comprehensive technical report.

---

## 7. Verification & Unit Test Results

We executed the complete unit test discovery suite covering Milestone 1 dataset inspection and Milestone 3A taxonomy modules:

```powershell
.venv\Scripts\python.exe -m unittest discover tests
..............................
----------------------------------------------------------------------
Ran 30 tests in 0.127s

OK
```

- **Test Suite Results**: **30/30 tests passed (100% success rate)**.
  - `tests/test_inspect_dataset.py`: 19 tests passed (zero regressions on null handling, blanks, lengths, and duplicates).
  - `tests/test_taxonomy.py`: 11 tests passed (Scopus taxonomy, keyword taxonomy, alias mapping, sentence sorting, coverage).

---

## 8. Remaining Limitations

1. **Keyword Sparsity in Open-Vocabulary Research**:
   - Because authors choose idiosyncratic keywords (e.g., specific chemical abbreviations, gene names, geographical tags), author keywords alone cannot provide full dataset coverage without leaving ~70% of articles unlabelled.
2. **Article Length & Truncation**:
   - The average body length is **4,792 words** (median 4,424 words; max 35,762 words).
   - Standard transformer models (MiniLM, BERT) accept a maximum of 512 tokens (~350 words). Model 3 must implement sliding-window chunking (e.g., 256-word windows with 50-word overlap) and mean pooling to avoid truncating 90% of the article body.
3. **Class Imbalance**:
   - Scopus subject areas range from 399 articles (`BIOC`) to 2 articles (`DENT`). While macro-F1 will test rare class performance, rare classes (`DENT`, `NURS`) will have very small test partitions. Stratified multi-label train/test splitting (e.g. Iterative Stratification) will be required.

---

## 9. Recommended Next Steps for ML Model Implementation

With the 2,000-article dataset verified and the taxonomy mathematically validated, the immediate sequence for ML implementation is:

1. **Milestone 3B: Stratified Dataset Splitting**:
   - Implement an iterative multi-label stratification script (`src/data/create_splits.py`) dividing the 2,000 articles into 70% Train (1,400), 15% Validation (300), and 15% Test (300) partitions in `data/splits/`.
   - Preserve class distribution balance across both frequent (`BIOC`, `MEDI`) and rare (`MATH`, `DECI`, `NURS`) classes.
2. **Model 1: Keyword Matching Baseline**:
   - Implement `src/models/keyword_baseline.py` using the approved taxonomy keywords, definitions, and aliases.
   - Measure rule-based baseline Micro-F1, Macro-F1, Precision@3, Recall@3, and latency (< 5 ms).
3. **Model 2: TF-IDF + One-vs-Rest Logistic Regression**:
   - Implement `src/models/tfidf_ovr.py` with sublinear TF-IDF extraction (n-grams 1-2, sublinear tf scaling) and 27 binary Logistic Regression classifiers.
4. **Model 3: Pretrained Sentence Transformers + Chunking**:
   - Implement `src/models/transformer_chunking.py` using `all-MiniLM-L6-v2`, token chunking with overlap, mean pooling across chunks, and multi-label classification heads.
5. **Model Evaluation & Side-by-Side Comparison**:
   - Compute standardized Micro-F1, Macro-F1, P@3, R@3, and latency across all three models on the identical holdout test split.
