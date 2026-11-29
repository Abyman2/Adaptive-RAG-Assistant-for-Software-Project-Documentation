# Stage 11 — Production Pipeline Integration and Adaptive Assistant Readiness Report

**Date:** 2026-11-29  
**Status:** Complete

---

## 1. Part 1 — Stage 10 Results Review & Verification

Independent verification of [stage10_blind_v2_predictions.csv](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/stage10_results/stage10_blind_v2_predictions.csv), [stage10_paired_results.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/stage10_results/stage10_paired_results.json), [blind_v2_validation_report.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/blind_v2/blind_v2_validation_report.json), [STAGE9_METRIC_INTEGRITY_AUDIT.md](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/docs/STAGE9_METRIC_INTEGRITY_AUDIT.md), and [STAGE10_CLEANING_STRATEGY_REPORT.md](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/docs/STAGE10_CLEANING_STRATEGY_REPORT.md) confirmed exact agreement on all numerators, denominators, confidence intervals, and $p$-values.

### Complete Three-Profile Comparison (`blind_v2`, $N = 120$: 84 Answerable, 36 Unanswerable)

| Metric (Denominator) | `original` | `boilerplate_only` | `full_cleaning` | `boilerplate_only` vs. `original` | `boilerplate_only` vs. `full_cleaning` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Words / Chunks** | 120,439 / 1,014 | 107,027 / 900 | 106,931 / 900 | -13,412 words (-11.1%) / -114 chunks | +96 words (preserved Markdown) / 0 chunks |
| **Recall@1** ($N=84$) | 57.1% (48/84) | 64.3% (54/84) | **66.7%** (56/84) | +7.1 pp (CI [-3.6, +17.9], $p=0.286$) | -2.4 pp (CI [-8.3, +3.6], $p=0.688$) |
| **Recall@3** ($N=84$) | 81.0% (68/84) | **88.1%** (74/84) | 85.7% (72/84) | +7.1 pp (CI [-1.2, +15.5], $p=0.146$) | +2.4 pp (CI [0.0, +6.0], $p=0.500$) |
| **Recall@5** ($N=84$) | **91.7%** (77/84) | **91.7%** (77/84) | 90.5% (76/84) | 0.0 pp ($p=1.000$) | +1.2 pp ($p=1.000$) |
| **MRR** ($N=84$) | 0.7079 | 0.7593 | **0.7682** | +0.0514 (CI [-0.0177, +0.1214], $p=0.146$) | -0.0089 (CI [-0.0427, +0.0232], $p=0.631$) |
| **nDCG@5** ($N=84$) | 0.7407 | 0.7776 | **0.7795** | +0.0369 | -0.0019 |
| **Answerable Det. Acc. (mean)** ($N=84$) | 0.2044 | 0.1948 | **0.2103** | -0.0095 (CI [-0.0814, +0.0587], $p=0.815$) | -0.0155 (CI [-0.0635, +0.0270], $p=0.573$) |
| **Answerable Det. Strict Pass** ($N=84$) | 9.5% (8/84) | 7.1% (6/84) | **10.7%** (9/84) | -2.4 pp ($p=0.727$) | -3.6 pp ($p=0.375$) |
| **Answerable Token P / R / F1** ($N=84$) | **0.3850** / 0.2065 / 0.2176 | 0.3806 / 0.1960 / 0.2111 | 0.3794 / **0.2202 / 0.2214** | F1 -0.0065 ($p=0.802$) | F1 -0.0103 ($p=0.639$) |
| **Answerable Grounding** ($N=84$) | 0.8839 | **0.9177** | 0.8998 | **+0.0337** (CI [+0.0010, +0.0704], $p=0.065$) | +0.0179 (CI [0.0000, +0.0476], $p=0.502$) |
| **Answered Grounding** ($N=104/101/100$) | 0.7139 | **0.7632** | 0.7558 | +0.0493 | +0.0074 |
| **Answerable Coverage** ($N=84$) | **100.0%** (84/84) | **100.0%** (84/84) | 98.8% (83/84) | 0.0 pp | +1.2 pp |
| **Abstention Accuracy** ($N=36$) | 44.4% (16/36) | **52.8%** (19/36) | **52.8%** (19/36) | +8.3 pp (CI [0.0, +19.4], $p=0.250$) | 0.0 pp ($p=1.000$) |
| **Unsupported / Answered** | 19.2% (20/104) | **16.8%** (17/101) | 17.0% (17/100) | -2.4 pp | -0.2 pp |
| **Unsupported / Total** ($N=120$) | 16.7% (20/120) | **14.2%** (17/120) | **14.2%** (17/120) | -2.5 pp ($p=0.250$) | 0.0 pp ($p=1.000$) |
| **Prompt Tokens (All, $N=120$)** | 827.05 | 786.43 | **767.04** | **-40.62** ($p=0.0003$, **$p_{\text{adj}}=0.0039$**) | +19.39 ($p=0.0054$, $p_{\text{adj}}=0.0702$) |
| **Chunks Dropped (1,024-tok cap)** | 46 | 44 | **34** | -2 | +10 |
| **Retrieval / Gen. Latency (ms)** | **34.90 / 1121.64** | 39.24 / 1140.84 | 39.57 / 1216.56 | +4.34 / +19.20 ms | -0.33 / -75.72 ms |

- **Borderline `blind_v2` similarity pairs vs. all 270 prior questions:**
  - Max Word Jaccard: `0.4783` (`bv2_085` vs. `blind_v1.json:blind_086`) — below `0.50` threshold.
  - Max MiniLM Cosine: `0.7788` (`bv2_073` vs. `blind_v1.json:blind_073`) — below `0.78` threshold.
- **Holm–Bonferroni verification:** Only `prompt_tokens_all` (`boilerplate_only vs original` $p_{\text{adj}} = 0.0039$; `full_cleaning vs original` $p_{\text{adj}} = 0.0013$) survives 13-test family-wise correction; retrieval/grounding gains are consistent in direction with `Answerable Grounding` 95% CI excluding zero (`[+0.0010, +0.0704]`).

---

## 2. Parts 2 & 3 — Ingestion Integration & End-to-End Application Audit

Created shared [ingestion.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/src/ingestion.py) (`DEFAULT_CLEANING_PROFILE = "boilerplate_only"`, `chunk_size=150`, `overlap=30`), refactored [ingest_kb.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/ingest_kb.py) to delegate to it, and updated [app.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/app.py).

| End-to-End Audit Item | Pre-Stage 11 Finding | Stage 11 Resolution |
| :--- | :--- | :--- |
| Intended KB version on startup | `app.py` loaded single `sample_project.md` | Now loads `sample_docs/knowledge_base/` (40 docs) with `boilerplate_only` default |
| Configurable cleaning profile | Not wired in `app.py` | Selectable (`boilerplate_only`, `original`, `full_cleaning`) in Ingestion panel |
| Incremental ingestion & deduplication | Replace-only; no SHA-256 dedup on append | Added `Append New Docs (Dedup)` using `orig_sha256` + `start_doc_id` |
| Provenance, `doc_id`, `sections`, citations | Partially preserved | Preserved on every document & chunk; original files untouched |
| Abstention threshold | Stale `min_threshold = 0.31` | Updated to calibrated `0.42` |
| Unavailable generation service errors | Unhandled exception crash in `app.py` | Wrapped in `try/except` with graceful `st.error(...)` banner |
| Uncertain / unsupported UI display | Always showed `VERIFIED ANSWER SUMMARY` | Displays `⚠️ UNCERTAIN / UNSUPPORTED ANSWER` when ungrounded or low-confidence |

---

## 3. Part 4 — Adaptive Decision-Making Diagnostic

Full analysis in [ADAPTIVE_SYSTEM_DIAGNOSTIC.md](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/docs/ADAPTIVE_SYSTEM_DIAGNOSTIC.md). Summary:
- **LinUCB V2 collapses to 2 arms** (`Top-3`: 12, `Abstain`: 12; `Top-5`: 0, `Top-8`: 0 across all 3 seeds) because `FLAN-T5-small` does not extract enough extra F1 at $K=5, 8$ to offset the linear chunk-cost penalty, and the 6D context vector lacks multi-document dispersion features.
- **Heuristic `Adaptive Hybrid RRF` ($\tau = 0.42$)** is ready for production retrieval gating, whereas `LinUCB V2` remains experimental.

---

## 4. Part 5 — Practical Software Engineering Task Evaluation (`evaluation/software_engineering_tasks/`)

Implemented [se_tasks.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/software_engineering_tasks/se_tasks.json) and [run_se_tasks.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/software_engineering_tasks/run_se_tasks.py) using `boilerplate_only`, `Adaptive Hybrid RRF` ($\tau = 0.42$), and `google/flan-t5-small` ([se_tasks_results.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/software_engineering_tasks/se_tasks_results.json)):

- **Overall Pass Rate (retrieval + citation + criteria):** **9 / 10 (90.0%)**
- **Passed (9):** `se_task_01` (explain concept), `se_task_02` (API spec), `se_task_03` (missing SRS reqs), `se_task_04` (compare architectures), `se_task_05` (explain UniServe), `se_task_06` (contradictions), `se_task_07` (summarize doc), `se_task_08` (multi-source QA), `se_task_09` (unsupported assumptions).
- **Failed (1):** `se_task_10` (`abstain_missing_docs`) — top-1 MiniLM score against `owasp_secrets_management_cheatsheet.md` was `0.4677 >= 0.42`, causing a false-positive `"S3"` answer instead of abstaining.
- **Qualitative generator observation:** Even on retrieved-pass tasks (`se_task_02`, `se_task_03`, `se_task_06`, `se_task_09`), `FLAN-T5-small` often returns short fragments or copies headings rather than synthesizing contradictions or structured specs.

---

## 5. Production Readiness & Highest-Impact Next Improvement

- **Ready for Production Integration:**
  - `src/ingestion.py` + `src/kb_cleaner.py` with `boilerplate_only` default, SHA-256 deduplication, and provenance/citation preservation.
  - `Adaptive Hybrid RRF` retrieval + `app.py` error handling and uncertainty banners.
- **Remains Experimental:**
  - `LinUCB V2` / `EpsilonGreedyBandit` depth selection (action collapse to `Top-3`/`Abstain`, trained only on V2 12-doc corpus).
  - Near-domain abstention at $\tau = 0.42$ (`52.8%` on `blind_v2`, missed `se_task_10` at `0.4677`).
  - `google/flan-t5-small` synthesis for complex SE tasks (contradictions, SRS gap analysis, multi-doc synthesis).
- **Highest-Impact Next Improvement:**
  - **Upgrade the generator** from 80M-parameter `google/flan-t5-small` to a stronger instruction-following model (e.g., `flan-t5-base`/`large` or an API/local 3B–8B instruct model) paired with **evidence-verifying abstention** (checking whether retrieved chunks actually support the query before answering, rather than relying solely on $\tau = 0.42$ cosine similarity).
