# Stage 9 — Knowledge Ingestion Cleanup and Independent Generalization Benchmark

**Date:** 2026-11-29  
**Status:** Complete (Frozen Blind Benchmark Verified)

---

## 1. Executive Summary & Recommendation

Stage 9 promoted the Stage 8B context-cleaning strategy into a reproducible ingestion pipeline (`src/kb_cleaner.py`), generated a versioned cleaned knowledge base (`sample_docs/knowledge_base_v2_cleaned/`), constructed and froze an independent 120-question blind evaluation dataset (`evaluation/knowledge_base/blind_v1/blind_v1.json`), and ran a paired benchmark comparing the original uncleaned corpus (**Config A**) against the cleaned corpus (**Config B**) under identical retrieval (`Adaptive Hybrid RRF`), abstention ($\tau = 0.42$), prompt (`Prompt V1`, 1,024-token budget), and generator (`google/flan-t5-small`) settings.

### Headline Results on `blind_v1` ($N = 120$: 84 answerable, 36 unanswerable)

| Metric | Config A (Original KB) | Config B (Cleaned KB v2) | Delta (B - A) | 95% Paired Bootstrap CI / Test |
| :--- | :---: | :---: | :---: | :--- |
| **Index Size** | 40 docs / 120,439 words / 1,014 chunks | 40 docs / 106,931 words / 900 chunks | -13,508 words (-11.2%) / -114 chunks | Deterministic |
| **Retrieval Recall@1** ($N=84$) | 66.7% (56/84) | **71.4%** (60/84) | +4.8 pp | CI [-4.8, +14.3] pp, McNemar $p = 0.4545$ |
| **Retrieval Recall@3** ($N=84$) | 89.3% (75/84) | **96.4%** (81/84) | +7.1 pp | — |
| **Retrieval Recall@5** ($N=84$) | 95.2% (80/84) | **97.6%** (82/84) | +2.4 pp | CI [0.0, +6.0] pp, McNemar $p = 0.5000$ |
| **Retrieval MRR** ($N=84$) | 0.7876 | **0.8315** | +0.0439 | CI [-0.0137, +0.1038], perm $p = 0.1527$ |
| **Retrieval nDCG@5** ($N=84$) | 0.8116 | **0.8559** | +0.0442 | — |
| **Answerable Grounding** ($N=84$) | 0.8735 | **0.9315** | **+0.0580** | CI [+0.0233, +0.0987], **perm $p = 0.0014$** |
| **Answerable Coverage** ($N=84$) | 97.6% (82/84) | **98.8%** (83/84) | +1.2 pp | 1 gain, 0 losses |
| **Abstention Accuracy** ($N=36$) | **61.1%** (22/36) | 58.3% (21/36) | -2.8 pp | CI [-16.7, +11.1] pp, McNemar $p = 1.0000$ |
| **Answerable Det. Acc. (mean)** ($N=84$) | **0.2946** | 0.2688 | -0.0258 | McNemar ($>0.5$): 14.3% vs 11.9%, $p = 0.7905$ |
| **Answerable Token F1** ($N=84$) | **0.2642** | 0.2567 | -0.0075 | CI [-0.0653, +0.0499], perm $p = 0.8037$ |
| **Overall Det. Acc. (mean)** ($N=120$) | **0.3896** | 0.3632 | -0.0264 | McNemar ($>0.5$): 28.3% vs 25.8%, $p = 0.6636$ |
| **Overall Token F1** ($N=120$) | **0.3683** | 0.3547 | -0.0136 | CI [-0.0735, +0.0453], perm $p = 0.6553$ |
| **Unsupported Rate (Answered)** | **14.6%** (14/96) | 15.3% (15/98) | +0.7 pp | — |
| **Chunks Dropped (1,024-tok cap)** | 36 | **27** | -9 (-25.0%) | — |
| **Mean Gen. Latency (ms)** | 982.99 | **940.58** | -42.41 ms | — |

### Recommendation

**Do NOT promote `knowledge_base_v2_cleaned` as a blanket end-to-end replacement while paired with `google/flan-t5-small`, but DO adopt structural boilerplate cleaning for retrieval/indexing (keeping inline code/backticks intact).**

1. **What generalized strongly:** Removing HTML navigation boilerplate and source metadata headers produced a **statistically significant improvement in Answerable Grounding** (`+0.0580`, $p = 0.0014$) alongside consistent directional gains in **Recall@1** (`66.7% -> 71.4%`), **Recall@3** (`89.3% -> 96.4%`), **Recall@5** (`95.2% -> 97.6%`), **MRR** (`0.7876 -> 0.8315`), and **25% fewer dropped chunks**.
2. **What did NOT generalize:** The Stage 8B end-to-end answer-quality gain observed on `dev_kb.json` did not replicate on `blind_v1.json`. Overall and answerable Token F1 (`0.2642` vs `0.2567`, $p = 0.8037$) and deterministic accuracy (`0.2946` vs `0.2688`, $p = 0.7905$) were statistically indistinguishable, with `07_testing_and_quality` (`.rst` docs) and `06_security` regressing when inline backticks/Markdown emphasis were stripped outside code blocks.
3. **Root cause:** With an 80M-parameter `flan-t5-small` generator, answer extraction remains the primary end-to-end bottleneck regardless of corpus cleanliness, and stripping inline code formatting (`\`...\``) removes useful syntactic boundaries for code/API terms.

---

## 2. Formalized Context Cleaning Pipeline (`src/kb_cleaner.py`)

Implemented in [kb_cleaner.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/src/kb_cleaner.py) and unit-tested in [test_kb_cleaner.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/tests/test_kb_cleaner.py) (`3 passed`):

- **Provenance preservation:** `extract_provenance_metadata` extracts `Source URL`, `License / Terms`, and `Fetched` fields into structured metadata prior to stripping those header lines from generator/index-facing text.
- **Boilerplate removal:** Strips `> **Source URL:**`, `> **License / Terms:**`, `> **Fetched:**`, `---` horizontal rules, and known HTML/nav boilerplate substrings (`NAV_BOILERPLATE_SUBSTRINGS` such as `Skip to main content`, `Back to top`, `Was this page helpful?`).
- **Link & Markdown normalization:** Replaces `[label](url)` with `label` and strips `**`, `__`, and inline backticks outside fenced code blocks (` ``` ` / `~~~`).
- **Structure preservation:** Preserves fenced code blocks, headings (`#`, `##`, `###`), Markdown tables, and list items verbatim.

---

## 3. Versioned Cleaned Knowledge Base (`sample_docs/knowledge_base_v2_cleaned/`)

Generated via [build_cleaned_kb.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/build_cleaned_kb.py):

- **Manifest:** [KNOWLEDGE_BASE_V2_MANIFEST.md](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/sample_docs/knowledge_base_v2_cleaned/KNOWLEDGE_BASE_V2_MANIFEST.md)
- **Transformation Log:** [transformation_log.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/sample_docs/knowledge_base_v2_cleaned/transformation_log.json) (per-document SHA-256 hashes, word counts, and chunk counts)
- **Original KB preserved:** `sample_docs/knowledge_base/` remains untouched (40 docs, 120,439 words, 1,014 chunks).
- **Cleaned KB v2:** 40 docs, 106,931 words (-13,508 tokens), 900 chunks (-114 chunks). Largest reduction occurred in `01_requirements_engineering` (19,909 -> 7,851 words; 167 -> 67 chunks) due to NASA web navigation boilerplate removal.

---

## 4. Independent Blind Benchmark (`evaluation/knowledge_base/blind_v1/`)

Constructed and validated via [build_and_validate_blind_v1.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/blind_v1/build_and_validate_blind_v1.py):

- **Dataset:** [blind_v1.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/blind_v1/blind_v1.json) (frozen; $N = 120$: **84 answerable**, **36 unanswerable near-domain traps**).
- **Validation Report:** [blind_v1_validation_report.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/blind_v1/blind_v1_validation_report.json) (`status: PASS`).
- **Dual-corpus evidence check:** `0` evidence failures across both `knowledge_base/` and `knowledge_base_v2_cleaned/`.
- **Cross-split overlap vs `dev_kb.json` + `held_out_kb.json` ($N=150$):**
  - Max word Jaccard: `0.4545` (`0` violations $\ge 0.50$).
  - Max MiniLM cosine similarity: `0.7791` (`0` violations $\ge 0.78$).
- **Question-type coverage:** `direct_factual` (25), `conceptual` (15), `api_design` (14), `procedural` (11), `troubleshooting` (9), `comparison` (5), `multi_doc` (5), `unanswerable_near_domain` (36) across all 13 categories.

---

## 5. Category & Question-Type Breakdown

Artifacts: [stage9_paired_results.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/stage9_results/stage9_paired_results.json), [stage9_blind_predictions.csv](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/stage9_results/stage9_blind_predictions.csv), [stage9_config.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/stage9_results/stage9_config.json).

### By Category

| Category | $N$ (Ans) | Orig R@5 | Clean R@5 | Orig Det. Acc. | Clean Det. Acc. | Orig Ans F1 | Clean Ans F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_requirements_engineering` | 9 (6) | 1.000 | 1.000 | 0.259 | 0.204 | 0.260 | 0.224 |
| `02_software_architecture` | 9 (6) | 1.000 | 1.000 | 0.167 | **0.407** | 0.103 | **0.204** |
| `03_api_and_backend` | 12 (9) | 1.000 | 1.000 | 0.500 | **0.611** | 0.169 | **0.244** |
| `04_frontend_engineering` | 9 (6) | 0.833 | **1.000** | 0.315 | **0.333** | 0.128 | 0.108 |
| `05_database_engineering` | 10 (7) | 1.000 | 1.000 | 0.667 | 0.517 | 0.384 | 0.347 |
| `06_security` | 15 (11) | 1.000 | 1.000 | 0.356 | 0.278 | 0.418 | 0.266 |
| `07_testing_and_quality` | 8 (6) | 0.833 | **1.000** | 0.625 | 0.125 | 0.294 | 0.061 |
| `08_devops_and_cloud` | 12 (8) | 1.000 | 1.000 | 0.333 | 0.292 | 0.331 | **0.402** |
| `09_git_and_repository_management` | 6 (4) | 1.000 | 1.000 | 0.042 | 0.042 | 0.196 | 0.191 |
| `10_technical_writing` | 6 (4) | 0.750 | 0.750 | 0.333 | **0.417** | 0.067 | **0.295** |
| `11_business_analysis_and_project_management` | 8 (6) | 0.833 | 0.833 | 0.417 | **0.521** | 0.293 | **0.440** |
| `12_ai_and_machine_learning` | 7 (5) | 1.000 | 1.000 | 0.405 | **0.452** | 0.251 | 0.232 |
| `13_RAG_and_agentic_systems` | 9 (6) | 1.000 | 1.000 | 0.519 | 0.426 | 0.329 | 0.246 |

### Next Technical Steps (Post-Stage 9)

1. Separate **boilerplate/HTML-nav stripping** (which demonstrably improves retrieval and grounding) from **inline code/backtick stripping** (which can degrade literal API/code extraction in `07_testing_and_quality` and `06_security`).
2. Benchmark a stronger generator (`google/flan-t5-base` / `flan-t5-large` or modern instruction-tuned LLM) on the exact same frozen `blind_v1.json` to unlock the `+7.1 pp` Recall@3 and `+0.0580` grounding gains already achieved by cleaned retrieval.

