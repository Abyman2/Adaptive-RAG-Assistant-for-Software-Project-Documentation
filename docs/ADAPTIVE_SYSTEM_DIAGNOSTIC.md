# Adaptive System Diagnostic — Contextual Bandit & Heuristic Gating

**Date:** 2026-11-29  
**Scope:** Evidence-based diagnostic of `src/bandit_v2.py`, `src/bandit.py`, `src/adaptive_retrieval.py`, `evaluation/results/v2_corrected/bandit_v2_experiments.json`, and `app.py` (no reward weights or hyperparameters modified).

---

## 1. Executive Findings

1. **Retrieval-depth collapse in LinUCB V2 & Epsilon-Greedy V2:** Although the contextual bandit exposes 4 arms (`Top-3`, `Top-5`, `Top-8`, `Abstain`), **every trained LinUCB V2 policy (seeds 42, 123, 999) collapsed to only 2 actions at evaluation time**: `{"Abstain": 12, "Top-3 Retrieval": 12}` (`0` pulls of `Top-5` or `Top-8`). Similarly, Epsilon-Greedy V2 collapsed to `Abstain + Top-5` (seeds 42, 999) or `Abstain + Top-3` (seed 123).
2. **Abstention works well on V2, but is not calibrated for the 40-doc KB:** On the 24-question V2 held-out split, LinUCB V2 achieved **90.0% abstention accuracy** (vs. 0.0% Fixed Top-5) and **78.6% answerable coverage**, raising mean reward from `-0.4035` to `+0.1779`. However, on the 40-doc KB (`blind_v2`, 120 questions with near-domain traps), heuristic `Adaptive Hybrid RRF` ($\tau = 0.42$) achieves `100%` coverage and `52.8%` abstention accuracy, while `app.py` previously used an **untrained** V1 `EpsilonGreedyBandit(feature_dim=6, ...)` and a stale `min_threshold=0.31` (updated to `0.42` in Stage 11).
3. **Reward hacking defenses hold in V2, but cost vs. FLAN-T5-small capacity causes Top-3 collapse:** `RAGRewardFunctionV2` successfully blocks blank/vacuous/unsupported reward hacking (`tests/test_bandit_v2.py` 9 passed; `tests/test_reward_hacking.py` 5 passed). However, because `FLAN-T5-small` rarely extracts additional answer quality from `K=5` or `K=8` over `K=3`, the linear chunk-cost penalty (`cost_weight * k / 8.0`) makes `Top-3` dominate `Top-5` and `Top-8` across virtually all feature vectors.

---

## 2. Detailed Component Analysis

### A. Retrieval-Depth Selection (`evaluation/results/v2_corrected/bandit_v2_experiments.json`)

| Method (V2 Held-Out, $N=24$) | `Top-3` | `Top-5` | `Top-8` | `Abstain` | Mean Reward | Answerable Coverage | Abstention Acc. | Answerable Det. Acc. (Ans'd) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fixed Top-5** | 0 | 24 | 0 | 0 | -0.4035 | 100.0% | 0.0% | 0.2262 |
| **Epsilon-Greedy V2 (Seed 42)** | 0 | 11 | 0 | 13 | +0.1286 | 71.4% | 90.0% | 0.2500 |
| **Epsilon-Greedy V2 (Seed 123)** | 12 | 0 | 0 | 12 | +0.1779 | 78.6% | 90.0% | 0.2727 |
| **Epsilon-Greedy V2 (Seed 999)** | 0 | 8 | 0 | 16 | +0.1231 | 57.1% | 100.0% | 0.2500 |
| **LinUCB V2 (Seeds 42, 123, 999)** | **12** | **0** | **0** | **12** | **+0.1779** | **78.6%** | **90.0%** | **0.2727** |

- **Evidence of action collapse:** LinUCB V2's per-seed results are identical across all three seeds because `train_bandit_v2.py` runs a balanced warm-start followed by deterministic UCB selection (`alpha=1.0`), converging to identical `Top-3` vs. `Abstain` weights. `Top-5` and `Top-8` are never selected at inference time.
- **Heuristic `AdaptiveRetriever` contrast (`src/adaptive_retrieval.py`):** The heuristic uses three fixed `top_k` bands (`3` for `conf >= 0.55`, `6` for `conf >= 0.35`, `8` otherwise) plus `sufficient_evidence = (conf >= min_threshold)`. In Stages 9–10, Hybrid RRF with `k in {3, 5, 8}` and $\tau = 0.42$ actually used all three depths (`mean_k_retrieved_answered = 3.53` on `blind_v2` `boilerplate_only`).

### B. Abstention Decisions

- **Success:** On V2 held-out ($N=24$), LinUCB V2 correctly abstained on `9/10` unanswerable queries (`90.0%`), eliminating `41.7%` unsupported-answer rate down to `25.0%` (still `3/12` answered queries were unanswerable/unsupported).
- **Failure mode:** On answerable V2 queries, LinUCB V2 abstained on `3/14` (`78.6%` coverage), trading `21.4%` coverage for abstention safety. On the 40-doc KB (`blind_v2`), heuristic $\tau = 0.42$ gave `100.0%` coverage (`84/84`) but only `52.8%` abstention accuracy (`19/36`) because near-domain traps (e.g., asking about `pytest-cov` when `pytest` docs exist) score above `0.42` in MiniLM cosine similarity.

### C. Context Features (`6D Vector`)

`BanditContextExtractor` produces a 6-dimensional vector: `[Bias=1.0, Probe Top-1 Score, Top-1-to-Top-2 Margin, Normalized Query Length, Technical Term Density, Top-1 TF-IDF Score]`.
- **Strength:** Compact, bounded `[0, 1]`, fast (`~18 ms` retrieval), and separates out-of-domain queries (low `Probe Top-1` + low `TF-IDF`) from in-domain queries.
- **Limitation:** None of the 6 features directly measure **multi-document spread** or **evidence dispersion across chunks** (e.g., score gap between Rank 1 and Rank 5, or number of distinct source documents in top-8). Without a multi-hop/dispersion signal, a linear model has no feature to distinguish queries needing `K=5` or `K=8` from queries satisfied by `K=3`.

### D. Reward Design & Reward Hacking (`RAGRewardFunctionV2`)

- **Design:** `compute_reward` combines `grounding_score` (`0.5 * id_hit + 0.5 * snippet_coverage`), `answer_quality` (Token F1 + deterministic evidence check), and `cost_penalty = cost_weight * (k_used / 8.0)`, with explicit penalties for hallucinations on unanswerable queries (`hallucination_penalty`), false abstentions (`false_abstention_penalty`), grounding failures (`grounding_failure_penalty`), and zero-quality outputs (`zero_quality_penalty`).
- **Reward hacking audit:** Verified safe against blanket abstention, blank/vacuous answers, and unsupported generation (`tests/test_bandit_v2.py`, `tests/test_reward_hacking.py`).
- **Residual flaw:** Because `answer_quality` is bounded by `FLAN-T5-small`'s weak extraction (`Token F1 ~ 0.15–0.22`), the marginal reward gain from `K=5` or `K=8` rarely exceeds the marginal `cost_penalty`, reinforcing `Top-3` collapse.

### E. Generalization Beyond Course Benchmark

- **Experimental status:** The contextual bandit (`LinUCB V2`) is **experimental** and trained only on `train_v2.json` (32 V2 questions, 12 docs). It has **not** been re-trained or calibrated on the 40-doc Software Engineering KB (`blind_v1` / `blind_v2`), and `app.py` was instantiating an untrained V1 `EpsilonGreedyBandit`.
- **Production readiness:** For immediate production use on the 40-doc KB, **Heuristic `Adaptive Hybrid RRF` ($\tau = 0.42$) with `boilerplate_only` ingestion** is better-calibrated and more predictable than an untrained bandit, while `LinUCB V2` should remain an experimental/research mode until re-trained on multi-doc KB data with dispersion features and a stronger generator.

