# Adaptive RAG Assistant for Software Project Documentation

![Project Architecture](cover.png)

## Overview

The **Adaptive RAG Assistant** is a Transformer-powered software engineering assistant designed to help developers navigate software documentation and codebase specifications. It indexes project documents (Markdown, PDF, Word, and source code) and compares traditional lexical keyword retrieval against dense pretrained Transformer semantic retrieval (`sentence-transformers/all-MiniLM-L6-v2`), using a confidence-calibrated adaptive strategy and **online contextual bandits** to dynamically adjust retrieval depth and abstain when documentation is insufficient.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-SentenceTransformers%20%7C%20FLAN--T5-orange)](https://huggingface.co/)

---

## 👥 Project Team Members

| Full Name | Student ID | Core Responsibilities |
| :--- | :--- | :--- |
| **Abel Seleshe** | **ATE/6743/14** | Architecture lead, SentenceTransformer MiniLM pipeline, and contextual bandit learner |
| **Baheran Tesfaye** | **ATE/5750/14** | TF-IDF baseline implementation, metric calculation (Recall@K, MRR), and held-out dataset creation |
| **Nebiyu Yohannes** | **ATE/3973/14** | Streamlit workspace interface (Overview, Ingestion, Assistant, Evidence Inspector, Lab) |
| **Wondesen Teshale** | **ATE/4671/14** | Grounded FLAN-T5 generation, automated Pytest suite, and reward-hacking analysis |

---

## 📽️ Demo Video

- **Video Link (Unlisted YouTube):** `[INSERT_YOUR_UNLISTED_DEMO_VIDEO_LINK_HERE]`
- **Duration:** 5–8 minutes
- **Contents:**
  1. Motivation & Real SE Problem (Developer onboarding, doc navigation, lexical gap).
  2. Live Demonstration of 6 Workspace Views (Overview, Ingestion, Assistant with Evidence Inspector, Retrieval Lab, Evaluation Center, Adaptive Policy).
  3. Project 2 Contextual Bandit Adaptation (Live feature extraction, Q-values, and online feedback updates).
  4. Multi-Seed Experimental Comparison (Baseline vs Contextual Bandit across 3 seeds).
  5. Reward-Hacking Audit Analysis and contributions by each team member.

---

## 1. Problem Framing (20% Rubric Criterion)

### Real Problem & Real User

Software developers frequently lose productive hours navigating expansive, fragmented software project documentation—spread across READMEs, architectural markdown files, API specifications, and code comments. Standard search tools suffer from:

1. **The Lexical Gap:** Keyword search (e.g., standard grep or BM25/TF-IDF) fails when a developer queries with synonyms or conceptual phrasing that does not match the exact documentation tokens.
2. **Context Overload vs. Starvation:** Fixed-window retrieval systems retrieve a static $K$ chunks (e.g., $K=5$). For pinpoint factual queries, retrieving 5 large chunks introduces irrelevant distractors that cause small language models to lose focus. For broad architectural queries, static $K$ misses critical peripheral context.
3. **Hallucination in Software Engineering:** In mission-critical software development, guessing is unacceptable. If an engineering assistant does not find documentation on an API endpoint, it must **abstain** rather than synthesize plausible-looking configurations or credentials.

### Why Adaptive RAG?

Adaptive RAG dynamically calibrates retrieval depth and abstention gating based on semantic confidence scores:

- **Focused Mode ($Top-1 \ge 0.55$):** Pinpoint queries retrieve top-3 chunks, maximizing precision and minimizing prompt noise.
- **Expanded Mode ($0.35 \le Top-1 < 0.55$):** Moderate-confidence or broader questions expand to top-6 chunks.
- **Broad Search Mode ($0.31 \le Top-1 < 0.35$):** Maximizes recall up to top-8 chunks.
- **Abstention Gating ($Top-1 < 0.31$):** Flags unanswerable or undocumented queries (*"The documentation does not provide enough information"*), actively mitigating hallucination risk.

---

## 2. System Architecture & Method (20% Rubric Criterion)

```mermaid
flowchart TD
    Doc[Software Documentation: MD, TXT, PDF, DOCX, Code] --> Loader[Document Loader: Ignore .git, .venv, node_modules]
    Loader --> Chunker[Sliding Window Chunker: 100 words, 25-word overlap]
    Chunker --> Indexer[Dense Vector & TF-IDF Indexing]
    
    Query[Developer Technical Question] --> FeatureExt[Context Feature Extractor: 6D Vector]
    FeatureExt --> BanditPolicy{Learned Bandit / Heuristic Engine}
    
    BanditPolicy -->|Action 0: Top-3| Retrieve3[Retrieve Top-3 Chunks]
    BanditPolicy -->|Action 1: Top-5| Retrieve5[Retrieve Top-5 Chunks]
    BanditPolicy -->|Action 2: Top-8| Retrieve8[Retrieve Top-8 Chunks]
    BanditPolicy -->|Action 3: Abstain| DirectReject[Safe Refusal: Zero Compute]
    
    Retrieve3 --> Generator[Seq2Seq LM: google/flan-t5-small]
    Retrieve5 --> Generator
    Retrieve8 --> Generator
    
    Generator --> Output[Grounded Answer + Citations + Q-Values]
    DirectReject --> Output
```

### Components

1. **Pretrained Semantic Embedder:** `sentence-transformers/all-MiniLM-L6-v2` (22.7M parameters, 384-dimensional dense semantic representations). Maps queries and documentation into a shared metric space where cosine similarity represents semantic equivalence.
2. **Grounded Generator:** `google/flan-t5-small` (77M parameters, instruction-tuned seq2seq model). Conditioned strictly on retrieved documentation chunks with explicit prompt constraints forbidding hallucination.
3. **Non-Transformer Baseline:** `TfidfVectorizer` with sublinear term-frequency scaling, English stop-word filtering, and cosine similarity. Chunks with zero term overlap are explicitly flagged as non-matches.
4. **Contextual Bandit Learner:** Disjoint Linear Bandit with Ridge regression updates per arm ($K=3, K=5, K=8$, Abstain) and $\epsilon$-greedy exploration decay.

---

## 3. Related Work & Research Precedent

Our architecture builds on and references:

- **Calibrated Abstention Cutoff:** Inspired by Emirhan Yildirim's [rag-project-assistant](https://github.com/yildirimemirhan/rag-project-assistant), which established empirical cutoff thresholds for discriminating between topical answers and out-of-domain questions.
- **Contextual Bandits for Retrieval Adaptation:** Formulated using Disjoint Linear Bandits with Ridge regression payoff estimators (Li et al., 2010), optimizing retrieval depth and hallucination prevention.
- **Microservices & API Documentation:** Technical corpus design modeled after enterprise microservices documentation and the [Pallets Flask Documentation](https://flask.palletsprojects.com/en/stable/).

---

## 4. Empirical Evaluation & Benchmark Results (Project 1)

### Experimental Protocol

- **Document Under Test:** UniServe Software Project Specification (10 modular chunks, 705 words).
- **Development Set ($N=12$):** 8 answerable and 4 unanswerable questions used exclusively for threshold calibration and prompt debugging.
- **Held-Out Test Set ($N=20$):** 12 answerable (4 direct technical, 4 lexical gap, 4 architectural) and 8 unanswerable questions, **strictly frozen** prior to evaluation.
- **Relevance Criterion:** Strict ground truth checking requiring retrieved chunks to match verified gold chunk IDs, matching section headers, and gold evidence snippets.

### A. Model Startup vs Warm Query Latency

- **Document Loading & Chunking:** `1.00 ms`
- **TF-IDF Index Construction:** `18.29 ms`
- **MiniLM Dense Embedding Generation:** `5,360.65 ms` (one-time index startup)
- **FLAN-T5 Model Loading:** `1,110.88 ms`

### B. Empirical Threshold Calibration (Development Set N=12)

Candidate abstention thresholds were swept on the Development Set to find the optimal cutoff for binary answerability classification:

| Candidate Threshold | TP | TN | FP | FN | Precision | Recall | Specificity | Balanced Accuracy | Classification $F_1$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.22 | 8 | 2 | 2 | 0 | 80.0% | 100.0% | 50.0% | 75.0% | 0.889 |
| 0.25 | 8 | 2 | 2 | 0 | 80.0% | 100.0% | 50.0% | 75.0% | 0.889 |
| 0.28 | 8 | 3 | 1 | 0 | 88.9% | 100.0% | 75.0% | 87.5% | 0.941 |
| **0.31 (Selected)** | **8** | **4** | **0** | **0** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **1.000** |
| 0.34 | 8 | 4 | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |

*Selected Threshold: **0.31**, frozen before evaluating the held-out test suite.*

### C. Retrieval Ranking Performance (Answerable Queries N=12)

| Metric | TF-IDF Baseline | MiniLM Semantic (Static K=5) | Adaptive RAG (Dynamic K) |
| :--- | :---: | :---: | :---: |
| **Recall@1** | **100.0%** | 66.7% | 66.7% |
| **Recall@3** | **100.0%** | **100.0%** | **100.0%** |
| **Recall@5** | **100.0%** | **100.0%** | **100.0%** |
| **MRR** | **1.000** | 0.819 | 0.819 |
| **Evidence Context Coverage** | — | — | **100.0%** |
| **Mean Query Latency** | **4.99 ms** | 71.36 ms | 154.84 ms |
| **Median Query Latency** | **4.60 ms** | 48.95 ms | 158.02 ms |

> **Scientific Finding:** On this clean 10-chunk modular corpus, TF-IDF achieves 100% Recall@1 because distinct section tokens (e.g. `npm run dev`, `JwtAuthenticationFilter`, `PostgreSQL 15`) give exact lexical matches. MiniLM achieves 100% Recall@3 and Recall@5, but for 4 questions ranks a closely related overview chunk at Rank 1, resulting in Recall@1 of 66.7%. Adaptive RAG shares MiniLM's ranking while dynamically selecting context depth.

### D. Answerability & Abstention Classification (Held-Out N=20)

| Metric | Value | Meaning |
| :--- | :---: | :--- |
| **True Positives (TP)** | 11 / 12 | Answerable questions correctly accepted |
| **True Negatives (TN)** | 5 / 8 | Unanswerable questions correctly rejected |
| **False Positives (FP)** | 3 / 8 | Unanswerable questions falsely accepted (Near-threshold hazard) |
| **False Negatives (FN)** | 1 / 12 | Answerable questions falsely rejected |
| **Answerability Precision** | **78.6%** | Accuracy of accepted questions |
| **Answerability Recall** | **91.7%** | Coverage of answerable questions |
| **Abstention Specificity** | **62.5%** | Rate of correctly rejecting unanswerable queries |
| **Balanced Accuracy** | **77.1%** | Macro average of Recall and Specificity |
| **Classification $F_1$** | **0.846** | Harmonic mean of Precision and Recall |

---

## 5. Visualizations

| Retrieval Ranking Comparison | Abstention Confusion Matrix |
| :---: | :---: |
| ![Retrieval Ranking](evaluation/results/retrieval_comparison_v2.png) | ![Confusion Matrix](evaluation/results/abstention_confusion_matrix.png) |

---

## 6. Failure Analysis (Assignment Requirement 5)

### Failure Case 1: Overlapping Topic Distribution (Semantic Granularity Limit)

- **Query (`held_01`):** *"What terminal command launches the client-side user interface in development mode?"*
- **Outcome:** TF-IDF placed Chunk 2 (`Frontend Architecture`) at Rank 1. MiniLM placed Chunk 1 (`Technology Stack overview`) at Rank 1 (score 0.44) and Chunk 2 at Rank 2 (score 0.42).
- **Reason:** MiniLM dense embeddings capture broad topical overlap ("React 18 frontend single-page application"), which was present in both Chunk 1 and Chunk 2. Because both chunks discuss frontend technology, MiniLM scored Chunk 1 slightly higher.
- **Remedy:** Adaptive retrieval expanded context to top-6 chunks, ensuring the target chunk was delivered to the generator.

### Failure Case 2: Near-Threshold False Positive (Unanswerable Query)

- **Query (`held_20`):** *"What Confluent Kafka Schema Registry URL is used for Avro message schema validation?"*
- **Outcome:** The question is unanswerable from the documentation. However, the query similarity scored **0.322**, barely exceeding the 0.31 calibrated cutoff, causing a False Positive ($FP$).
- **Reason:** Dense semantic embedding of "Kafka message schema validation" matched Chunk 7 ("Apache Kafka distributed broker, domain events").
- **Remedy:** Secondary semantic cross-encoder reranking or requiring minimum score margin across top-2 chunks before acceptance.

### Failure Case 3: Small-Model Generative Synthesis Constraints

- **Query (`held_04`):** *"What distinct access privilege tiers are enforced in the role-based security system?"*
- **Outcome:** The retriever located Chunk 5 containing `ROLE_CUSTOMER`, `ROLE_PROVIDER`, and `ROLE_ADMIN`. However, `flan-t5-small` produced a concise phrase rather than an exhaustive breakdown of each role's permissions.
- **Reason:** 77M-parameter model parameter capacity limit on multi-sentence synthesis.

---

## 7. Project 2: Contextual Bandit Feedback Adaptation

In Project 2, the system learns an optimal decision policy through interaction feedback. Full details are available in the dedicated report: [docs/PROJECT2_BANDIT_REPORT.md](docs/PROJECT2_BANDIT_REPORT.md).

### A. Context Features ($x \in \mathbb{R}^6$) & Action Space ($\mathcal{A}$)

- **Actions:** $a_0$ (Retrieve Top-3), $a_1$ (Retrieve Top-5), $a_2$ (Retrieve Top-8), $a_3$ (Abstain).
- **Features:** Bias, Top-1 Probe Semantic Similarity, Semantic Margin, Normalized Query Length, Technical Entity Density, TF-IDF Lexical Score.

### B. Multi-Seed Experimental Benchmark (Seeds 42, 123, 999)

Both systems were evaluated under identical conditions on the frozen held-out test suite ($N=20$):

| Evaluation Metric | Fixed Baseline (Top-5) | Contextual Bandit (Seed 42) | Contextual Bandit (Seed 123) | Contextual Bandit (Seed 999) | Contextual Bandit (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Total Cumulative Reward** | -0.44 | **+10.32** | **+6.74** | **+7.74** | **+8.27 ± 1.51** |
| **Mean Reward per Query** | -0.02 | **+0.52** | **+0.34** | **+0.39** | **+0.41 ± 0.08** |
| **Abstention Accuracy (Specificity)** | 0.0% | **87.5%** | **75.0%** | **100.0%** | **87.5% ± 10.2%** |
| **Answerable Coverage (Recall)** | **100.0%** | 75.0% | 58.3% | 58.3% | 63.9% ± 7.9% |
| **Evidence Grounding Score** | **1.000** | 0.750 | 0.583 | 0.583 | 0.639 ± 0.079 |
| **Average Chunks Retrieved (K)** | 5.00 | **2.50** | **1.35** | **2.80** | **2.22 ± 0.62** |
| **Mean Query Latency (ms)** | 6,291 ms | **2,801 ms** | **1,133 ms** | **3,440 ms** | **2,458 ± 972 ms** |

| Metric Comparison Across Seeds | Multi-Seed Learning Curves |
| :---: | :---: |
| ![Bandit Comparison](evaluation/results/bandit_vs_baseline_comparison.png) | ![Learning Curves](evaluation/results/bandit_learning_curves_multiseed.png) |

### C. Reward-Hacking Audit Analysis

| Vulnerability | Investigation Check | Audit Finding | Status |
| :--- | :--- | :--- | :---: |
| **1. Excessive Abstention** | Evaluated blanket abstention on test set | Blanket abstention scores +0.80 vs +8.27 grounded policy | ✅ PASSED |
| **2. Short Incomplete Answers** | Evaluated 1-word or vacuous answers | Combining deterministic entity recall with token F1 penalizes vacuous answers | ✅ PASSED |
| **3. Unsupported Answers** | Evaluated generation without gold evidence | Lack of evidence receives severe negative penalty ($-0.60 - c$) | ✅ PASSED |
| **4. Chunk Bloat** | Evaluated Top-8 vs Top-3 when Top-3 suffices | Context cost penalty strictly favors minimal sufficient context | ✅ PASSED |
| **5. Cost-Degradation Trap** | Checked if cost penalty induces evidence sacrifice | Evidence reward (+1.0) is $8\times$ higher than max cost ($0.12$) | ✅ PASSED |

---

## 8. Scope & Limitations

1. **Synthetic Sample vs. Production Codebase:**
   This benchmark evaluates a clean, 10-chunk modular reference documentation file (`UniServe`). In large enterprise repositories with 10,000+ files, lexical collisions increase significantly, giving dense semantic search greater advantages over keyword search.
2. **Abstention Gating vs. Zero Hallucination:**
   The contextual bandit achieves 87.5% abstention accuracy on unanswerable queries. While it significantly reduces hallucinations compared to static baselines, near-threshold false acceptances can still occur on queries with high partial lexical overlap.
3. **Local CPU Execution:**
   All models run locally on CPU without paid APIs. Generative answers prioritize grounding and citation over conversational fluency.

---

## 9. User Interface Walkthrough (Developer Workspace)

The application (`app.py`) provides an IDE documentation workspace structured into six dedicated views:

1. **01. 🏠 Overview:** Landing hub with active workspace indicators, chunk counts, model specs, and the 4-stage RAG execution pipeline.
2. **02. 📁 Project Workspace:** Ingest local project directories, browse indexed files, and inspect raw text alongside generated 100w/25w chunks with section headers.
3. **03. 💬 AI Assistant:** Natural language technical Q&A supporting both Heuristic and Contextual Bandit engines with live Q-values, context features, and interactive feedback buttons.
4. **04. 🔬 Retrieval Lab:** 3-way diagnostic workbench comparing TF-IDF keyword scores, MiniLM dense cosine similarity, and Adaptive Policy decisions.
5. **05. 📊 Evaluation Center:** Audited benchmark metrics, multi-seed Contextual Bandit comparison curves, and reward-hacking audit results.
6. **06. ⚙️ Adaptive Policy:** Dual tabs for learned Contextual Bandit linear weights per arm and Project 1 heuristic threshold sliders.

---

## 10. Quickstart & How to Run (Engineering Quality)

### Prerequisites

- Python 3.11 (64-bit)
- Git

### 1. Clone & Set Up Virtual Environment

```powershell
git clone https://github.com/Abyman2/Adaptive-RAG-Assistant-for-Software-Project-Documentation.git
cd Adaptive-RAG-Assistant-for-Software-Project-Documentation

# Create virtual environment
python -m venv .venv

# Activate on Windows PowerShell
.\.venv\Scripts\Activate.ps1

# (Or on Linux / macOS: source .venv/bin/activate)
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run Pipeline & Bandit Tests (Pytest)

```bash
pytest -v
```

*Expected: All 21 unit, integration, and reward-hacking audit tests pass.*

### 4. Run Multi-Seed Contextual Bandit Benchmark

```bash
python evaluation/evaluate_bandit.py
```

*Trains the bandit across Seeds 42, 123, 999, evaluates on frozen held-out test data, and generates publication plots.*

### 5. Launch the Web Application

```bash
streamlit run app.py
```

*Open `http://localhost:8501` in your browser.*

---

## 11. Project Structure

```text
Adaptive-RAG-Assistant-for-Software-Project-Documentation/
├── app.py                         # Streamlit documentation workspace with 6 dedicated views
├── cover.png                      # Project architecture overview banner
├── requirements.txt               # Verified dependencies
├── pytest.ini                     # Pytest configuration
├── README.md                      # Comprehensive documentation & report
├── .gitignore                     # Excludes .venv, cache files, skills.md, progress.md
├── docs/
│   └── PROJECT2_BANDIT_REPORT.md  # Detailed Project 2 research report
├── src/
│   ├── __init__.py
│   ├── document_loader.py         # Multi-format parser with folder ignore rules
│   ├── chunker.py                 # Overlapping sliding window chunking with header tags
│   ├── retriever.py               # Pretrained all-MiniLM-L6-v2 semantic search (384d)
│   ├── adaptive_retrieval.py      # Confidence calibration & dynamic Top-K (Project 1)
│   ├── generator.py               # Grounded google/flan-t5-small generator
│   ├── baseline.py                # Non-Transformer TF-IDF baseline (zero-score handled)
│   └── bandit.py                  # Contextual Bandit, Feature Extractor & Reward Engine (Project 2)
├── evaluation/
│   ├── dataset.json               # Historical V1 evaluation set
│   ├── dev_v2.json                # Development calibration set (N=12)
│   ├── train_bandit.json          # Project 2 training dataset (N=32)
│   ├── held_out_v2.json           # Frozen held-out test set (N=20)
│   ├── validate_gold_labels.py    # Ground truth validation script
│   ├── evaluate.py                # Automated calibration & benchmarking script (V2)
│   ├── train_bandit.py            # Offline bandit training script
│   ├── evaluate_bandit.py         # Multi-seed experimental comparison benchmark
│   └── results/                   # Generated metrics, plots, and CSV tables
├── tests/
│   ├── test_pipeline.py           # Core pipeline unit tests, edge cases & integrity
│   ├── test_retriever.py          # Semantic & baseline integration tests
│   ├── test_bandit.py             # Contextual bandit unit & integration tests
│   └── test_reward_hacking.py     # Reward-hacking audit suite (5 vulnerability checks)
└── sample_docs/
    └── sample_project.md          # Full UniServe software architecture documentation
```

---

## 12. Grading Rubric Compliance Checklist

- [x] **1. Real Problem:** Real software documentation search & Q&A assistant for developers.
- [x] **2. Pretrained Transformer:** `all-MiniLM-L6-v2` semantic embeddings + `flan-t5-small` local generator.
- [x] **3. Simple Baseline:** TF-IDF keyword vectorizer with explicit zero-overlap handling + Fixed Top-5 Baseline.
- [x] **4. Adaptive Decisions & Learner:** Contextual Bandit with $\epsilon$-greedy action selection across $K \in \{3, 5, 8\}$ and Abstention.
- [x] **5. Calibrated Multi-Component Reward:** Explicitly balances correctness, grounding, entity recall, cost, and hallucination penalties.
- [x] **6. Held-out Multi-Seed Evaluation:** 20 unseen questions evaluated across Seeds 42, 123, and 999 with mean and standard deviation.
- [x] **7. Reward-Hacking Analysis:** 5 automated investigations proving the system cannot game rewards through cowardice or truncation.
- [x] **8. Engineering Quality:** Clean modular codebase, requirements.txt, 21 passing tests via `pytest -v`, run from README.
- [x] **9. Team Contribution:** Every member listed with student ID and distinct project responsibilities.
