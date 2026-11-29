# Project 2 Version 2 Technical Report: Reward Calibration, LinUCB, and Prompt-Truncation Correction

**Adaptive Retrieval-Augmented Generation Assistant for Software Project Documentation**

---

## 1. Executive Summary

Version 2 addresses the structural flaws identified in the V1 Diagnostic Audit while **preserving all V1 code, datasets, and outputs** (`archive/v1/`, `src/bandit.py`, `evaluation/held_out_v2.json`).

Following an independent experimental integrity audit, we also identified and fixed a **prompt-truncation bug** in `src/generator.py` where `Question:` at the end of the prompt was truncated off on `100%` of $K=5$ and $K=8$ queries. Evaluating on the fresh, fact-disjoint V2 benchmark (**CampusDesk Synthetic Benchmark v2.0**: 6 documents, 1,401 words, 20 chunks; frozen held-out $N=24$) across three independent random seeds (`42, 123, 999`):

- **Fixed Top-5 Baseline (Prompt-Corrected):** Achieves `100.0%` coverage and `22.6%` deterministic accuracy on answered queries (up from `1.8%` when the question was truncated), but still suffers `0.0%` abstention accuracy, `41.7%` unsupported answer rate, and **-9.68** total reward.
- **Original $\epsilon$-Greedy V2 (Prompt-Corrected):** Achieves **+3.44 ± 0.59** total reward, `69.0% ± 8.9%` coverage, `93.3% ± 4.7%` abstention accuracy, `25.8% ± 1.1%` deterministic accuracy, and `11.4% ± 10.3%` unsupported answer rate.
- **LinUCB V2 (Prompt-Corrected, $\alpha=1.50$, 6-round training-only warm-start):** Converges identically across all 3 seeds to **+4.27 ± 0.00** total reward, **78.6% ± 0.0%** answerable coverage, **90.0% ± 0.0%** abstention accuracy, **27.3% ± 0.0%** deterministic accuracy on answered queries, **0.214 ± 0.000** token F1, and **25.0% ± 0.0%** unsupported answer rate.

---

## 2. Corpus & Dataset Improvements (Phase 1)

| Dimension | V1 (`sample_project.md`) | V2 (`sample_docs/v2/` CampusDesk) |
| :--- | :---: | :---: |
| **Documents / Words / Chunks** | 1 doc / 705 words / 10 chunks | 6 docs / 1,401 words / 20 chunks |
| **Top-8 Corpus Fraction** | 80% of entire corpus | 40% of entire corpus |
| **Splits (Train / Dev / Held-Out)** | 32 / 12 / 20 | 40 / 16 / 24 |
| **Cross-Split Near-Duplicates** | Multiple paraphrased pairs | **0** ($\text{Jaccard} \ge 0.45$: 0; $\text{MiniLM} \ge 0.75$: 0) |
| **Markdown Normalization** | None (backtick mismatch risk) | `normalize_markdown_text()` applied symmetrically |

---

## 3. Revised Reward Function (`RAGRewardFunctionV2`)

Implemented in [src/bandit_v2.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/src/bandit_v2.py) and verified by unit and reward-hacking tests in [tests/test_bandit_v2.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/tests/test_bandit_v2.py) prior to training:

| Parameter | Value | Rationale |
| :--- | :---: | :--- |
| `cost_weight` ($\lambda_{\text{cost}}$) | `0.08` | Modest depth penalty $c(K) = 0.08 \cdot (K/8)$ ($0.03, 0.05, 0.08$) so smaller $K$ breaks ties without sacrificing evidence. |
| `correct_abstention_reward` | `+0.75` | Rewards safe refusal on unanswerable queries without letting `Abstain` dominate uncertain answerable queries. |
| `hallucination_penalty` | `-1.00` | Penalizes retrieving & generating on unanswerable queries (`-1.00 - c(K)`). |
| `false_abstention_penalty` | `-0.85` | Stronger deterrent against over-abstention (V1 was `-0.60`); makes blanket abstention strictly negative (`-1.00` on 50/50 split). |
| `grounding_failure_penalty` | `-0.75` | Penalizes generating when gold evidence is absent ($G = 0.0$). |
| `zero_quality_penalty` | `-0.30` | Penalizes blank, vacuous, or refusal-text answers ($Q < 0.05$) even when $G > 0.0$, closing V1's zero-quality grounding exploit. |
| Quality-scaled grounding bonus | `1.25*Q + 0.35*(Q*G) - c(K)` | Grounding amplifies genuine answer quality ($Q = 0.6 \cdot F_{\text{entity}} + 0.4 \cdot F_1$) rather than rewarding garbage. |

---

## 4. Prompt-Truncation Finding & Controlled Before/After Comparison

### Finding & Fix
In the original `src/generator.py`, `Question: {question}` was appended after `{context}`, and `tokenizer(..., truncation=True, max_length=1024)` truncated from the right. Across the 14 answerable held-out queries:
- `K=3` prompts were `687–990` tokens (`0/14` truncated).
- `K=5` prompts were `1,195–1,511` tokens (`14/14` truncated — **cutting off the question**).
- `K=8` prompts were `2,036–2,410` tokens (`14/14` truncated — **cutting off the question**).

We implemented `AnswerGenerator.build_prompt()` in [src/generator.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/src/generator.py) to reserve exact tokens for the instructions and complete user question first, include ranked evidence chunks within the remaining `1024`-token budget, and record `chunks_included` separately from `k_retrieved`.

### Original V2 (`evaluation/results/v2/`) vs. Corrected V2 (`evaluation/results/v2_corrected/`)

| Method | Metric | Original V2 (Question Truncated at $K\ge 5$) | Corrected V2 (Question Preserved) |
| :--- | :--- | :---: | :---: |
| **Fixed Top-5** | Total Cumulative Reward | -14.86 | **-9.68** |
| **Fixed Top-5** | Det. Accuracy (Answered) | 1.8% | **22.6%** |
| **Fixed Top-5** | Token F1 (Answered) | 0.005 | **0.143** |
| **Fixed Top-5** | Unsupported Answer Rate | 41.7% | 41.7% |
| **Fixed Top-5** | Chunks Retrieved / Included | 5.00 / — | 5.00 / 3.96 |
| **Fixed Top-5** | Retrieval / Gen Latency | 13.1 ms / 2,092.5 ms | 11.3 ms / 1,050.9 ms |
| **$\epsilon$-Greedy V2** | Total Reward (Mean ± Std) | +2.73 ± 2.18 | **+3.44 ± 0.59** |
| **$\epsilon$-Greedy V2** | Answerable Coverage / Abstention | 69.0% / 93.3% | 69.0% / 93.3% |
| **$\epsilon$-Greedy V2** | Det. Accuracy / Token F1 (Answered) | 19.4% / 0.142 | **25.8% / 0.149** |
| **$\epsilon$-Greedy V2** | Unsupported Answer Rate | 16.7% ± 11.8% | **11.4% ± 10.3%** |
| **$\epsilon$-Greedy V2** | Chunks Retrieved / Included | 1.49 / — | 1.82 / 1.56 |
| **$\epsilon$-Greedy V2** | Retrieval / Gen Latency | 19.4 ms / 614.7 ms | 16.8 ms / 513.9 ms |
| **LinUCB V2** | Total Reward (Mean ± Std) | +4.27 ± 0.00 | **+4.27 ± 0.00** |
| **LinUCB V2** | Answerable Coverage / Abstention | 78.6% / 90.0% | **78.6% / 90.0%** |
| **LinUCB V2** | Evidence Grounding (Answered) | 0.818 ± 0.000 | **0.818 ± 0.000** |
| **LinUCB V2** | Det. Accuracy / Token F1 (Answered) | 27.3% / 0.214 | **27.3% / 0.214** |
| **LinUCB V2** | Unsupported Answer Rate | 25.0% ± 0.0% | **25.0% ± 0.0%** |
| **LinUCB V2** | Chunks Retrieved / Included | 1.50 / — | 1.50 / 1.50 |
| **LinUCB V2** | Retrieval / Gen Latency | 22.3 ms / 739.5 ms | **18.7 ms / 629.5 ms** |

---

## 5. Honest Limitations

1. **Generator Token Budget (`n_positions = 512`, `max_input_tokens = 1024`):** Even after preserving the question, only `3.96 / 5.00` chunks fit inside `1024` tokens on Fixed Top-5 (`flan-t5-small` native `model_max_length=512`), so `Top-3` (`27.3%` det. acc.) still outperforms `Top-5` (`22.6%` det. acc.). Consequently, LinUCB V2 converged to contextual `Top-3` vs. `Abstain` gating rather than mixing $K \in \{3, 5, 8\}$ at test time.
2. **Remaining Abstention & Unsupported Gaps:** LinUCB V2 still falsely abstained on `3/14` answerable held-out queries and produced `25.0%` unsupported answers among attempted queries.
3. **Substring Entity Check Edge Case:** Short 3-character snippets (e.g., `"exp"`) can match substrings of longer words (`"expires_in"`) in `deterministic_answer_check`.

---

## 6. Reproducibility Artifacts

- **Original V2 (`evaluation/results/v2/`):** [experiment_config_v2.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/results/v2/experiment_config_v2.json), [bandit_v2_held_out_predictions.csv](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/results/v2/bandit_v2_held_out_predictions.csv), [bandit_v2_experiments.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/results/v2/bandit_v2_experiments.json)
- **Corrected V2 (`evaluation/results/v2_corrected/`):** [experiment_config_v2.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/results/v2_corrected/experiment_config_v2.json), [bandit_v2_held_out_predictions.csv](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/results/v2_corrected/bandit_v2_held_out_predictions.csv), [bandit_v2_experiments.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/results/v2_corrected/bandit_v2_experiments.json)

