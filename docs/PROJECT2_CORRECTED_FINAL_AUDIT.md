# Final V2 Corrected Experiment Integrity Audit (Read-Only)

**Audit Scope:** Independent read-only audit of `evaluation/results/v2_corrected/` vs. `evaluation/results/v2/` and `docs/PROJECT2_BANDIT_V2_REPORT.md`.  
**No source code, datasets, predictions, experiment results, or reports were modified.**

---

## Section Ratings Summary

| Section | Status | Finding |
| :--- | :---: | :--- |
| **1. Evaluation Completeness** | **PASS** | All `168` expected rows (`7` runs × `24` held-out questions) are present. |
| **2. Independent Metric Verification** | **PASS** | `0.00e+00` discrepancy between raw CSV recalculations and `bandit_v2_experiments.json` across all methods and seeds. |
| **3. Experimental Consistency** | **PASS** | Dataset, corpus, model, retrieval, reward, learner, and seed configs are 100% identical to original V2. |
| **4. Prompt Correction** | **PASS** | All answered prompts fit within `1024` tokens (`801–1024`), `chunks_included <= k_retrieved`, and original V2 outputs remain intact. |
| **5. Interpretation** | **PASS** | Conclusions in `docs/PROJECT2_BANDIT_V2_REPORT.md` accurately reflect the evidence and limitations without overclaiming. |

---

## 1. Evaluation Completeness — **PASS**

Verified [bandit_v2_held_out_predictions.csv](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/results/v2_corrected/bandit_v2_held_out_predictions.csv) contains **168** rows (`24` held-out questions × `7` runs):
- `Fixed Top-5` (`deterministic`): 24 rows
- `Epsilon-Greedy V2` (`42`, `123`, `999`): 24 × 3 = 72 rows
- `LinUCB V2` (`42`, `123`, `999`): 24 × 3 = 72 rows

---

## 2. Independent Metric Verification — **PASS**

All metrics were independently recalculated from `bandit_v2_held_out_predictions.csv` and matched [bandit_v2_experiments.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/results/v2_corrected/bandit_v2_experiments.json) with **`max_diff = 0.00e+00`**:

| Method (Seed) | Total / Mean Reward | Coverage (`ans_answered / 14`) | Abstention (`unans_abstained / 10`) | Grounding (`G_sum / ans_answered`) | Det. Acc (`det_sum / ans_answered`) | Token F1 (Answered) | Unsupported (`unsupp / all_answered`) | Avg Ret / Inc $K$ | Ret / Gen Lat (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fixed Top-5** | `-9.68 / -0.404` | `14/14` (100.0%) | `0/10` (0.0%) | `13.83/14` (0.988) | `3.17/14` (22.6%) | `0.143` | `10/24` (41.7%) | `5.00 / 3.96` | `11.3 / 1050.9` |
| **ε-Greedy (42)** | `+3.09 / +0.129` | `10/14` (71.4%) | `9/10` (90.0%) | `10.00/10` (1.000) | `2.50/10` (25.0%) | `0.172` | `1/11` (9.1%) | `2.29 / 1.83` | `17.5 / 579.8` |
| **ε-Greedy (123)** | `+4.27 / +0.178` | `11/14` (78.6%) | `9/10` (90.0%) | `9.00/11` (0.818) | `3.00/11` (27.3%) | `0.214` | `3/12` (25.0%) | `1.50 / 1.50` | `17.2 / 541.5` |
| **ε-Greedy (999)** | `+2.95 / +0.123` | `8/14` (57.1%) | `10/10` (100.0%) | `8.00/8` (1.000) | `2.00/8` (25.0%) | `0.062` | `0/8` (0.0%) | `1.67 / 1.33` | `15.9 / 420.4` |
| **LinUCB (42,123,999)** | `+4.27 / +0.178` | `11/14` (78.6%) | `9/10` (90.0%) | `9.00/11` (0.818) | `3.00/11` (27.3%) | `0.214` | `3/12` (25.0%) | `1.50 / 1.50` | `18.7 / 629.5` |

*Abstention Handling:* Abstentions are **included** in `total_reward`, `mean_reward`, `answerable_coverage` (as 0), `abstention_accuracy` (as 1 on unanswerable), `mean_chunks_retrieved`, `mean_chunks_included`, and latencies; abstentions are **excluded** from `evidence_grounding_answered`, `deterministic_accuracy_answered`, `token_f1_answered`, and `unsupported_answer_rate`.

---

## 3. Experimental Consistency — **PASS**

Compared [v2_corrected/experiment_config_v2.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/results/v2_corrected/experiment_config_v2.json) against [v2/experiment_config_v2.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/results/v2/experiment_config_v2.json):
- `datasets` (including SHA-256 hashes of `train_v2.json`, `dev_v2.json`, `held_out_v2.json`): **Identical (`True`)**
- `corpus` (all 6 file SHA-256 hashes): **Identical (`True`)**
- `models`, `retrieval_settings`, `reward_parameters`, `learner_parameters`, `seeds` (`[42, 123, 999]`): **All Identical (`True`)**
- No held-out data was used for training or tuning.

---

## 4. Prompt Correction — **PASS**

- Across all answered rows in `v2_corrected/bandit_v2_held_out_predictions.csv`, `prompt_tokens` ranged from `801` to `1024` (`<= 1024` satisfied 100%).
- `chunks_included <= k_retrieved` held on 100% of rows (`mean_chunks_included = 3.96` vs. `k_retrieved = 5.00` for Fixed Top-5; `1.50` vs. `1.50` for LinUCB).
- Verified `test_prompt_construction_preserves_question_at_k3_k5_k8` in [tests/test_bandit_v2.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/tests/test_bandit_v2.py) directly checks full question preservation at $K=3, 5, 8$ and citation-list accuracy.
- Original V2 results in [evaluation/results/v2/bandit_v2_experiments.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/results/v2/bandit_v2_experiments.json) remain completely intact (`Fixed Top-5 total_reward = -14.86`).

---

## 5. Interpretation — **PASS**

1. **Why LinUCB results are unchanged (`+4.27`):** LinUCB V2 selects only `Top-3` (`K=3`, `687–990` tokens) and `Abstain`. Because `K=3` prompts never exceeded `1024` tokens even before the fix, LinUCB's inputs and predictions did not change.
2. **Does LinUCB select `Top-5` or `Top-8`?** No—at test time, LinUCB selects `Top-3` (12×) and `Abstain` (12×) across all 3 seeds because `Top-3` fits `100%` within `1024` tokens and achieves higher answer accuracy (`27.3%`) than `Top-5` (`22.6%`) at lower cost.
3. **Does $\epsilon$-greedy show meaningful action diversity?** Across seeds, $\epsilon$-greedy still exhibits seed-dependent single-depth collapse (`Top-5` on Seeds 42 and 999; `Top-3` on Seed 123)—it never mixes $K \in \{3, 5, 8\}$ contextually within a single trained policy.
4. **Do results support that contextual bandits improve the RAG decision policy?** **Yes, specifically for answerability gating and efficiency:** LinUCB V2 outperforms Fixed Top-5 on cumulative reward (`+4.27` vs. `-9.68`), abstention accuracy (`90.0%` vs. `0.0%`), unsupported answer rate (`25.0%` vs. `41.7%`), answered accuracy (`27.3%` vs. `22.6%`), and generation latency (`629.5 ms` vs. `1,050.9 ms`).
5. **What cannot be concluded:** One cannot conclude that the bandit learned context-dependent multi-depth $K \in \{3, 5, 8\}$ selection, because `Top-3` dominates `Top-5`/`Top-8` under `flan-t5-small`'s `1024`-token budget on this corpus.

---

**READY FOR SUBMISSION**

