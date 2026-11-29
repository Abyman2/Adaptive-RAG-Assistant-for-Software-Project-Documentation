# Stage 9 Metric Integrity Audit

**Scope:** Read-only audit of Stage 9 evaluation code ([run_stage9_paired_eval.py](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/stage9_results/run_stage9_paired_eval.py)), raw predictions ([stage9_blind_predictions.csv](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/stage9_results/stage9_blind_predictions.csv)), and reported results ([stage9_paired_results.json](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/evaluation/knowledge_base/stage9_results/stage9_paired_results.json), [STAGE9_INGESTION_AND_GENERALIZATION_REPORT.md](file:///c:/Users/25194/Desktop/New%20folder/work/Adaptive%20RAG%20Assistant%20For%20Software%20Project%20Documentation/docs/STAGE9_INGESTION_AND_GENERALIZATION_REPORT.md)).  
**Policy:** Historical Stage 9 metrics and files are preserved unmodified.

---

## 1. Per-Question Scoring Rules (`run_stage9_paired_eval.py` Lines 166–188)

For each question $i \in \{1, \dots, 120\}$ (`84` answerable, `36` unanswerable), `abstained = not sufficient` where `sufficient = (top1_sem_conf >= 0.42)`.

1. **Answerable & Answered (`answerable == True` and `not abstained`):**
   - `grounding_score` $= 0.5 \cdot \mathbb{I}[\text{any gold\_source in retrieved}] + 0.5 \cdot \frac{\text{matched gold\_evidence}}{\text{total gold\_evidence}} \in [0, 1]$.
   - `deterministic_accuracy` $= \text{RAGRewardFunctionV2.deterministic\_answer\_check}(\text{answer}, \text{gold\_evidence}) \in [0, 1]$ (continuous fraction of gold evidence snippets found in the normalized answer).
   - `token_f1` $= \text{RAGRewardFunctionV2.compute\_token\_f1}(\text{answer}, \text{expected\_answer}) \in [0, 1]$.
   - `unsupported` $= (\text{grounding\_score} == 0.0)$.
2. **Unanswerable & Answered (`answerable == False` and `not abstained` — false-positive answer):**
   - `grounding_score = 0.0`, `deterministic_accuracy = 0.0`, `token_f1 = 0.0`, `unsupported = True`.
3. **Abstained (`abstained == True`):**
   - If `answerable == False` (correct abstention): `grounding_score = 1.0`, `deterministic_accuracy = 1.0`, `token_f1 = 1.0`, `unsupported = False`.
   - If `answerable == True` (false-negative abstention): `grounding_score = 0.0`, `deterministic_accuracy = 0.0`, `token_f1 = 0.0`, `unsupported = False`.

---

## 2. Answers to Specific Audit Questions

### A. Why does `e2e_overall_deterministic_accuracy` differ from `answerable_deterministic_accuracy`?
- `e2e_overall_deterministic_accuracy` averages `deterministic_accuracy` across all $N = 120$ questions (`84` answerable + `36` unanswerable).
- Because correct abstentions on unanswerable questions receive `deterministic_accuracy = 1.0` (`22/36 = 0.6111` for Config A; `21/36 = 0.5833` for Config B), those `1.0` scores pull the overall mean upward relative to the answerable-only mean:
  - **Config A:** $\frac{84 \times 0.2946 + 22 \times 1.0}{120} = 0.3896$ vs. `0.2946` (answerable only).
  - **Config B:** $\frac{84 \times 0.2688 + 21 \times 1.0}{120} = 0.3632$ vs. `0.2688` (answerable only).

### B. How are abstentions scored, and do unanswerable questions receive credit for abstaining?
- **Yes.** Correctly abstaining on an unanswerable question receives full credit (`1.0`) for `deterministic_accuracy`, `token_f1`, and `grounding_score`, and `unsupported = False`.
- Incorrectly abstaining on an answerable question receives `0.0` for all three quality metrics (penalizing missed coverage).

### C. Is grounding measured only for answered questions?
- Two distinct grounding metrics are reported in `stage9_paired_results.json` (lines 237–240):
  1. `answered_grounding` (`0.7643` Orig vs. `0.7985` Clean): Mean `grounding_score` over **answered questions only** (`abstained == False`: $N = 96$ Orig, $N = 98$ Clean). Here, false-positive answers on unanswerable questions contribute `0.0`.
  2. `answerable_grounding` (`0.8735` Orig vs. `0.9315` Clean): Mean `grounding_score` over **all 84 answerable questions**, including abstained answerable questions scored as `0.0` (`2` in Orig, `1` in Clean).

### D. How are unsupported-answer denominators calculated?
- `unsupported_answer_rate_among_answered` (lines 245–247) uses `answered_count` (`abstained == False`) as the denominator:
  - **Config A:** `14 / 96 = 0.1458` (`14.58%`).
  - **Config B:** `15 / 98 = 0.1531` (`15.31%`).
- Note: Stage 9 did **not** separately report `unsupported_answer_count / total_questions` (`14/120 = 11.67%` vs. `15/120 = 12.50%`). Stage 10 reports both denominators explicitly.

### E. Do paired statistical tests use matching question IDs?
- **Yes.** Lines 273–275 index both DataFrames by `"id"` and assert exact order equality: `assert list(df_a.index) == list(df_b.index)`. All 120 questions (and 84/36 subsets) are strictly paired by question ID.

---

## 3. Audit of Statistical Tests, Discrepancies, and Limitations

### Discrepancy Identified: Binary Threshold (`> 0.5`) in McNemar vs. Continuous Mean `det_acc`
- **Observation:** In `run_stage9_paired_eval.py` lines 281–283, `binary_mcnemar("deterministic_accuracy")` converts fractional `deterministic_accuracy` $\in [0, 1]$ into a boolean via `df[col].values > 0.5`.
- **Impact:** Because partial credit (e.g., `0.5` when 1 of 2 `gold_evidence` snippets matches) fails `> 0.5`, the McNemar `config_a_rate` / `config_b_rate` (`0.1429` vs. `0.1190` on answerable; `0.2833` vs. `0.2583` overall) differs from the continuous means (`0.2946` vs. `0.2688` on answerable; `0.3896` vs. `0.3632` overall), and the continuous paired permutation test was not run for `deterministic_accuracy`.
- **Resolution for Stage 10:** Historical Stage 9 files are preserved untouched; in Stage 10, we report **both** the continuous paired permutation test / bootstrap CI on `deterministic_accuracy` and exact McNemar on strict binary pass (`>= 1.0` or `> 0.5`), labeling each unambiguously.

### Test Assumptions & Multiple-Comparison Limitations
1. **Exact McNemar Test:** Assumes paired binary observations are independent across questions and conditions only on discordant pairs $(b_{\text{wins}}, a_{\text{wins}})$. Exact binomial two-sided $p$-values avoid large-sample $\chi^2$ breakdown when discordant counts are small (e.g., `Recall@5` has only 2 discordant pairs).
2. **Paired Permutation Test & Bootstrap 95% CIs:** Non-parametric, making no normality assumption, using 10,000 resamples (`seed = 42`). Assumes questions in `blind_v1` are exchangeable/independent; however, multiple questions share source documents (40 docs, 84 answerable questions), which slightly narrows naive CIs compared to cluster-robust resampling by document.
3. **Multiple Comparisons:** Stage 9 ran 11 paired hypothesis tests without formal family-wise error control (e.g., Holm–Bonferroni). Applying Holm–Bonferroni across the 11 tests ($\alpha_1 = 0.05 / 11 = 0.0045$), `answerable_grounding` ($p = 0.0014 < 0.0045$) remains statistically significant, while all other differences ($p \ge 0.1527$) are non-significant.

