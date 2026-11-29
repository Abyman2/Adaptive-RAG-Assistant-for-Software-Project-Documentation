# V2 Dataset Freeze Record & Validation Manifest (`v2.0-campusdesk`)

**Status:** FROZEN (Phase 1 Final) — `evaluation/v2/held_out_v2.json` must not be modified or used for tuning during Phases 2–5.

## Corpus Summary (`sample_docs/v2/`)
- **Project:** CampusDesk (Synthetic Software Project Benchmark v2.0)
- **Documents:** 6 Markdown files (`1,401` total words)
- **Chunks:** 20 chunks (`chunk_size=100`, `overlap=25`)
  - `01_architecture_overview.md`: 252 words, 4 chunks
  - `02_api_endpoints.md`: 217 words, 3 chunks
  - `03_auth_and_security.md`: 256 words, 4 chunks
  - `04_database_and_migrations.md`: 215 words, 3 chunks
  - `05_deployment_and_config.md`: 220 words, 3 chunks
  - `06_troubleshooting.md`: 241 words, 3 chunks

## Frozen Split Summary (`evaluation/v2/`)
- **`train_v2.json` (`N=40`):** 26 answerable (12 `direct_technical`, 7 `architectural`, 7 `lexical_gap`) + 14 unanswerable.
- **`dev_v2.json` (`N=16`):** 10 answerable (4 `direct_technical`, 3 `architectural`, 3 `lexical_gap`) + 6 unanswerable.
- **`held_out_v2.json` (`N=24`, FROZEN):** 14 answerable (5 `direct_technical`, 5 `architectural`, 4 `lexical_gap`) + 10 unanswerable.

## Validation Results (`evaluation/v2/validate_v2_labels.py`)
- **Gold Evidence Traceability (with `normalize_markdown_text`):**
  - `train_v2.json`: **PASS** (40/40)
  - `dev_v2.json`: **PASS** (16/16)
  - `held_out_v2.json`: **PASS** (24/24)
- **Split-Overlap Audit:**
  - Lexical near-duplicates (Jaccard $\ge 0.45$): **0**
  - Cross-split semantic near-duplicates (MiniLM cosine $\ge 0.75$): **0**
  - Fact-level cross-split overlap (`v2_held_14` replaced with `DATABASE_URL` / `postgresql+asyncpg` fact): **0**
  - Incidental token overlaps (`30 minutes`, `cancelled`, `pending_confirmation`): verified as distinct underlying facts across splits.
- **V1 Integrity (`evaluation/validate_gold_labels.py`):** **PASS** (all V1 datasets untouched and valid).

