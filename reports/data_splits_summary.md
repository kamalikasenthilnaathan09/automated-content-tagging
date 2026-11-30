# Data Splits Summary Report: Milestone 3B

**Generated**: 2026-11-25 12:10:55  
**Methodology**: Sechidis Iterative Multi-Label Stratification (Seed: 42)  
**Target Label Space**: Approved 20 Scopus Subject Areas  
**Source Dataset**: `elsevier_oa_2k_mapped.csv` (2000 articles)  

---

## 1. Split Partition Sizes

| Partition | Article Count | Target Ratio | Actual Ratio | Export Files |
| :--- | :--- | :--- | :--- | :--- |
| **Train** | 1,400 | 70.0% | 70.00% | `train.csv`, `train.jsonl` |
| **Validation** | 300 | 15.0% | 15.00% | `val.csv`, `val.jsonl` |
| **Test** | 300 | 15.0% | 15.00% | `test.csv`, `test.jsonl` |
| **Total** | **2,000** | **100.0%** | **100.00%** | — |

---

## 2. Duplicate Leakage Verification

- **post_id Leakage Check**:
  - `Train ∩ Val`: 0 articles (0.00%)
  - `Train ∩ Test`: 0 articles (0.00%)
  - `Val ∩ Test`: 0 articles (0.00%)
- **Title Leakage Check**:
  - `Train ∩ Val`: 0 articles (0.00%)
  - `Train ∩ Test`: 0 articles (0.00%)
  - `Val ∩ Test`: 0 articles (0.00%)
- **Leakage Status**: **CLEAN (0 shared records between splits)**.

---

## 3. Label Distribution Across Splits (Approved 20 Categories)

| Category Code | Category Name | Total | Train (Target 70%) | Val (Target 15%) | Test (Target 15%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `BIOC` | Biochemistry, Genetics and Molecular Biology | 399 | 279 (69.92%) | 60 (15.04%) | 60 (15.04%) |
| `MEDI` | Medicine | 344 | 240 (69.77%) | 52 (15.12%) | 52 (15.12%) |
| `ENVI` | Environmental Science | 316 | 220 (69.62%) | 48 (15.19%) | 48 (15.19%) |
| `ENGI` | Engineering | 246 | 172 (69.92%) | 37 (15.04%) | 37 (15.04%) |
| `AGRI` | Agricultural and Biological Sciences | 233 | 163 (69.96%) | 35 (15.02%) | 35 (15.02%) |
| `NEUR` | Neuroscience | 204 | 142 (69.61%) | 31 (15.2%) | 31 (15.2%) |
| `SOCI` | Social Sciences | 185 | 129 (69.73%) | 28 (15.14%) | 28 (15.14%) |
| `MATE` | Materials Science | 170 | 118 (69.41%) | 26 (15.29%) | 26 (15.29%) |
| `MULT` | Multidisciplinary | 167 | 118 (70.66%) | 24 (14.37%) | 25 (14.97%) |
| `IMMU` | Immunology and Microbiology | 164 | 114 (69.51%) | 25 (15.24%) | 25 (15.24%) |
| `ENER` | Energy | 130 | 90 (69.23%) | 20 (15.38%) | 20 (15.38%) |
| `PHAR` | Pharmacology, Toxicology and Pharmaceutics | 127 | 89 (70.08%) | 19 (14.96%) | 19 (14.96%) |
| `CHEM` | Chemistry | 126 | 88 (69.84%) | 19 (15.08%) | 19 (15.08%) |
| `EART` | Earth and Planetary Sciences | 125 | 87 (69.6%) | 19 (15.2%) | 19 (15.2%) |
| `PHYS` | Physics and Astronomy | 113 | 79 (69.91%) | 17 (15.04%) | 17 (15.04%) |
| `COMP` | Computer Science | 95 | 66 (69.47%) | 14 (14.74%) | 15 (15.79%) |
| `PSYC` | Psychology | 90 | 62 (68.89%) | 14 (15.56%) | 14 (15.56%) |
| `CENG` | Chemical Engineering | 82 | 57 (69.51%) | 13 (15.85%) | 12 (14.63%) |
| `ECON` | Economics, Econometrics and Finance | 57 | 39 (68.42%) | 9 (15.79%) | 9 (15.79%) |
| `ARTS` | Arts and Humanities | 50 | 34 (68.0%) | 8 (16.0%) | 8 (16.0%) |

---

## 4. Multi-Label Characteristics Across Splits

- **Train Multi-Label (>= 2 tags)**: 725 / 1400 (51.79%)
- **Val Multi-Label (>= 2 tags)**: 153 / 300 (51.00%)
- **Test Multi-Label (>= 2 tags)**: 157 / 300 (52.33%)
- **Articles with 0 approved target labels**:
  - Total in corpus: 9 (0.45%)
  - In Train: 9 (0.43%)
  - In Val: 0 (0.67%)
  - In Test: 0 (0.33%)

> [!NOTE]
> Integer rounding on rare categories (such as `ARTS` with 50 total samples: 34 Train, 8 Val, 8 Test) creates slight natural deviations between 68% and 16%, adhering strictly to integer constraints while preserving maximum multi-label balance.
