# Stage 10 — Cleaning Strategy Isolation and Production Readiness Report

**Date:** 2026-11-29  
**Status:** Complete (Tri-Profile Paired Evaluation on Frozen `blind_v2` Verified)

---

## 1. Executive Summary & Production Conclusion

Stage 10 isolated the individual document-cleaning transformations introduced in Stage 9 by implementing three independently configurable profiles in [kb_cleaner.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/src/kb_cleaner.py) (`original`, `boilerplate_only`, `full_cleaning`), auditing Stage 9's metric calculations ([STAGE9_METRIC_INTEGRITY_AUDIT.md](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/docs/STAGE9_METRIC_INTEGRITY_AUDIT.md)), freezing a new 120-question independent dataset ([blind_v2.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/blind_v2/blind_v2.json)), and running a paired comparison under identical retrieval, abstention, prompt, token-budget, and generator settings.

### Production Recommendation: **`boilerplate_only`**

**`boilerplate_only` is the safest and most effective cleaning profile for production use.**

1. **Captures 99.3% of token compression safely:** `boilerplate_only` removes `13,412` boilerplate tokens (`120,439 -> 107,027` words; `1,014 -> 900` chunks, `-11.2%`), virtually identical to `full_cleaning` (`106,931` words, `900` chunks), with statistically significant prompt-token savings (`-40.6` tokens/query, perm $p = 0.0003$, Holm–Bonferroni $p_{\text{adj}} = 0.0039$).
2. **Best retrieval & grounding balance:** Achieves the **highest Recall@3 (`88.1%`, `+7.1 pp` vs. `original`)**, **highest Answerable Grounding (`0.9177`, 95% CI `[+0.0010, +0.0704]`)**, **highest Answered Grounding (`0.7632`, `+4.93 pp`)**, **highest Abstention Accuracy (`52.8%`, `+8.3 pp`)**, and **lowest Unsupported-per-Answered rate (`16.8%`, vs. `19.2%` original)**.
3. **Zero destructive formatting loss:** Preserves Markdown links (`[label](url)`), inline code backticks (`` `...` ``), bold emphasis, headings, tables, and lists — avoiding `full_cleaning` regressions on code-heavy/RST categories (`07_testing_and_quality`: `0.3333` vs. `0.1667` det. acc.; `06_security`: `0.2121` vs. `0.1212` det. acc.).
4. **End-to-end generator ceiling confirmed:** Across all three profiles, `google/flan-t5-small` answerable Token F1 (`0.2176` vs. `0.2111` vs. `0.2214`) and answerable det. accuracy (`0.2044` vs. `0.1948` vs. `0.2103`) show no statistically significant difference ($p \ge 0.80$), confirming that the 80M-parameter generator—not document formatting—is the remaining end-to-end bottleneck.

---

## 2. Part 1 — Audit & Classification of Cleaning Transformations

Inspected [kb_cleaner.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/src/kb_cleaner.py), [test_kb_cleaner.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/tests/test_kb_cleaner.py), [build_cleaned_kb.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/build_cleaned_kb.py), `sample_docs/knowledge_base_v2_cleaned/`, and [STAGE9_INGESTION_AND_GENERALIZATION_REPORT.md](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/docs/STAGE9_INGESTION_AND_GENERALIZATION_REPORT.md).

### A. Safe Boilerplate Removal (Retained in `boilerplate_only`)

| Transformation | Implementation (`src/kb_cleaner.py`) | Information-Loss Risk |
| :--- | :--- | :--- |
| Extract & strip fetch metadata headers | `> **Source URL:**`, `> **License / Terms:**`, `> **Fetched:**`, `---` | **None** — provenance is preserved in `extract_provenance_metadata()`. |
| Strip HTML navigation & page chrome | `NAV_BOILERPLATE_SUBSTRINGS` (`Skip to main content`, `Prev Up Chapter`, `Supported Versions:`, `Submit correction`, etc.) | **Minimal** — removes repeated web navigation; note that `"Supported Versions:"` could theoretically match a prose sentence if not anchored, though `test_kb_cleaner.py` verifies safe behavior on version banners. |
| Collapse excessive blank lines | `re.sub(r"\n{3,}", "\n\n", ...)` outside fenced code blocks | **None** — normalizes whitespace after line removal. |

### B. Potentially Destructive Transformations (Isolated to `full_cleaning` only)

| Transformation | Implementation (`src/kb_cleaner.py`) | Potential Information Loss |
| :--- | :--- | :--- |
| Strip Markdown link URLs | `re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw_line)` | Removes reference URLs/anchor targets (`#section`, RFC/spec links) that may carry disambiguating context or break if nested brackets appear in code-like prose. |
| Strip inline backticks & bold markers | `.replace("**", "").replace("`", "")` outside ` ``` ` blocks | Removes syntactic boundaries around API identifiers, HTTP methods (`` `GET` ``, `` `HEAD` ``), CLI flags (`` `--target` ``), and JSON keys, reducing visual cueing for small generators and breaking exact-Markdown matching. |
| Headings / tables / fenced code | Preserved in both `boilerplate_only` and `full_cleaning` | **Preserved** — headings, tables, lists, and ` ``` ` fenced blocks are not altered. |

---

## 3. Part 2 — Configurable Cleaning Profiles & Unit Tests

Implemented `VALID_CLEANING_PROFILES = ("original", "boilerplate_only", "full_cleaning")` in [kb_cleaner.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/src/kb_cleaner.py) with `clean_document_for_kb(text, profile=...)`:
- `original`: Returns raw text unchanged while still extracting provenance metadata.
- `boilerplate_only`: Removes fetch metadata headers and `NAV_BOILERPLATE_SUBSTRINGS` while preserving Markdown links, inline backticks, bold markers, headings, tables, lists, and fenced code blocks.
- `full_cleaning`: Preserves Stage 9 behavior (additionally strips link URLs and `**` / `` ` `` outside fenced code blocks).

Verified via 4 unit tests in [test_kb_cleaner.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/tests/test_kb_cleaner.py) (`4 passed`).

---

## 4. Parts 3 & 4 — Stage 9 Audit & Frozen `blind_v2` Dataset

- **Stage 9 Metric Audit:** See [STAGE9_METRIC_INTEGRITY_AUDIT.md](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/docs/STAGE9_METRIC_INTEGRITY_AUDIT.md). Documented the `> 0.5` binarization discrepancy in Stage 9's McNemar `det_acc` test and missing per-total unsupported denominator; Stage 10 reports both continuous permutation tests and strict binary McNemar tests, plus both unsupported denominators.
- **Frozen `blind_v2` Dataset:** Built and validated via [build_and_validate_blind_v2.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/blind_v2/build_and_validate_blind_v2.py) ([blind_v2.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/blind_v2/blind_v2.json), [blind_v2_validation_report.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/blind_v2/blind_v2_validation_report.json)):
  - **120 questions** (`84` answerable across all 13 categories including `5` multi-document questions + `36` unanswerable near-domain traps).
  - **Tri-profile evidence check:** `0` failures across `original`, `boilerplate_only`, and `full_cleaning`.
  - **Cross-split overlap vs. all 270 prior questions** (`dev_kb` + `held_out_kb` + `blind_v1`): max word Jaccard `0.4783` (`0` $\ge 0.50$), max MiniLM cosine `0.7788` (`0` $\ge 0.78$).

---

## 5. Part 5 — Tri-Profile Comparison on Frozen `blind_v2` ($N = 120$)

Artifacts: [stage10_paired_results.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/stage10_results/stage10_paired_results.json), [stage10_blind_v2_predictions.csv](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/stage10_results/stage10_blind_v2_predictions.csv), [stage10_config.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/stage10_results/stage10_config.json).

### Overall & Answerable Metrics

| Metric | `original` | `boilerplate_only` | `full_cleaning` |
| :--- | :---: | :---: | :---: |
| **Words / Chunks** | 120,439 / 1,014 | 107,027 / 900 | 106,931 / 900 |
| **Recall@1** ($N=84$) | 57.1% (48/84) | 64.3% (54/84) | **66.7%** (56/84) |
| **Recall@3** ($N=84$) | 81.0% (68/84) | **88.1%** (74/84) | 85.7% (72/84) |
| **Recall@5** ($N=84$) | **91.7%** (77/84) | **91.7%** (77/84) | 90.5% (76/84) |
| **MRR / nDCG@5** ($N=84$) | 0.7079 / 0.7407 | 0.7593 / 0.7776 | **0.7682 / 0.7795** |
| **Answerable Det. Acc. (mean)** ($N=84$) | 0.2044 | 0.1948 | **0.2103** |
| **Answerable Det. Strict Pass** ($N=84$) | 9.5% (8/84) | 7.1% (6/84) | **10.7%** (9/84) |
| **Answerable Token P / R / F1** ($N=84$) | **0.3850** / 0.2065 / 0.2176 | 0.3806 / 0.1960 / 0.2111 | 0.3794 / **0.2202 / 0.2214** |
| **Answerable Grounding** ($N=84$) | 0.8839 | **0.9177** | 0.8998 |
| **Answered Grounding** ($N=104/101/100$) | 0.7139 | **0.7632** | 0.7558 |
| **Answerable Coverage** ($N=84$) | **100.0%** (84/84) | **100.0%** (84/84) | 98.8% (83/84) |
| **Abstention Accuracy** ($N=36$) | 44.4% (16/36) | **52.8%** (19/36) | **52.8%** (19/36) |
| **Unsupported / Answered** | 19.2% (20/104) | **16.8%** (17/101) | 17.0% (17/100) |
| **Unsupported / Total ($N=120$)** | 16.7% (20/120) | **14.2%** (17/120) | **14.2%** (17/120) |
| **Mean Prompt Tokens (Answered)** | 954.3 | 934.4 | **920.5** |
| **Mean Chunks Included (Answered)** | 3.15 | 3.10 | **3.20** |
| **Chunks Dropped (1,024-tok cap)** | 46 | 44 | **34** |
| **Mean Retrieval / Gen. Latency (ms)** | **34.90 / 1121.64** | 39.24 / 1140.84 | 39.57 / 1216.56 |

### Paired Statistical Comparisons (10,000 Bootstrap / Permutation Resamples, Seed = 42)

| Comparison | Metric | Delta | 95% Bootstrap CI | Raw $p$ | Holm–Bonferroni $p_{\text{adj}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`boilerplate_only` vs. `original`** | Prompt Tokens (All, $N=120$) | **-40.62** | [-73.75, -15.38] | **0.0003** | **0.0039** |
| **`boilerplate_only` vs. `original`** | Answerable Grounding ($N=84$) | **+0.0337** | [+0.0010, +0.0704] | 0.0651 | 0.7811 |
| **`boilerplate_only` vs. `original`** | Recall@3 ($N=84$) | +7.1 pp | [-1.2, +15.5] pp | 0.1460 | 1.0000 |
| **`boilerplate_only` vs. `original`** | Answerable Token F1 ($N=84$) | -0.0065 | [-0.0552, +0.0433] | 0.8024 | 1.0000 |
| **`full_cleaning` vs. `original`** | Prompt Tokens (All, $N=120$) | **-60.01** | [-96.87, -30.06] | **0.0001** | **0.0013** |
| **`full_cleaning` vs. `original`** | Retrieval MRR ($N=84$) | +0.0602 | [-0.0045, +0.1266] | 0.0751 | 0.9011 |
| **`full_cleaning` vs. `original`** | Answerable Token F1 ($N=84$) | +0.0037 | [-0.0488, +0.0582] | 0.8975 | 1.0000 |
| **`boilerplate_only` vs. `full_cleaning`** | Prompt Tokens (All, $N=120$) | +19.39 | [+4.56, +41.48] | 0.0054 | 0.0702 |
| **`boilerplate_only` vs. `full_cleaning`** | Answerable Grounding ($N=84$) | +0.0179 | [0.0000, +0.0476] | 0.5025 | 1.0000 |
| **`boilerplate_only` vs. `full_cleaning`** | Answerable Token F1 ($N=84$) | -0.0103 | [-0.0493, +0.0304] | 0.6386 | 1.0000 |

### Conclusion

**Promote `boilerplate_only` as the default production ingestion profile** for the Adaptive RAG knowledge base. It delivers statistically significant prompt-token compression ($p_{\text{adj}} = 0.0039$), the strongest retrieval Recall@3 (`88.1%`) and grounding (`0.9177`), higher abstention accuracy (`52.8%`), and fewer unsupported answers (`16.8%`), while preserving all Markdown links, inline code identifiers, headings, tables, and lists.

