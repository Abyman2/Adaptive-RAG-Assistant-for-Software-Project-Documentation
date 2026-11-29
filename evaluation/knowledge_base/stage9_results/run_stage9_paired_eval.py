"""Stage 9 Paired Generalization Benchmark on Frozen blind_v1.json (N=120).

Compares:
- Config A (Baseline): Original uncleaned corpus (sample_docs/knowledge_base/, 1,014 chunks)
- Config B (Candidate): Cleaned corpus (sample_docs/knowledge_base_v2_cleaned/, 900 chunks)

Held constant:
- Generator: google/flan-t5-small, Prompt V1, max_input_tokens=1024
- Retrieval: Adaptive Hybrid RRF (TF-IDF + MiniLM RRF k=60, pool=20)
- Abstention threshold: tau = 0.42
- Dataset: evaluation/knowledge_base/blind_v1/blind_v1.json (frozen, N=120)
- Deterministic seed: 42
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.knowledge_base.evaluate_kb import (  # noqa: E402
    evaluate_retrieval_ranking,
    is_chunk_relevant_kb,
    rrf_search,
)
from src.baseline import TfidfBaseline  # noqa: E402
from src.bandit_v2 import RAGRewardFunctionV2, normalize_markdown_text  # noqa: E402
from src.chunker import process_documents  # noqa: E402
from src.document_loader import load_directory  # noqa: E402
from src.generator import AnswerGenerator  # noqa: E402
from src.retriever import SemanticRetriever  # noqa: E402

ORIG_KB = PROJECT_ROOT / "sample_docs" / "knowledge_base"
CLEAN_KB = PROJECT_ROOT / "sample_docs" / "knowledge_base_v2_cleaned"
BLIND_PATH = PROJECT_ROOT / "evaluation" / "knowledge_base" / "blind_v1" / "blind_v1.json"
OUT_DIR = Path(__file__).resolve().parent

SKIP_FILES = {
    "SOURCE_REGISTRY.md",
    "INGESTION_LOG.md",
    "KNOWLEDGE_BASE_MANIFEST.md",
    "KNOWLEDGE_BASE_V2_MANIFEST.md",
    "transformation_log.json",
}

TAU = 0.42
SEED = 42


def build_index(kb_dir: Path, chunk_size: int = 150, overlap: int = 30):
    docs = sorted(
        [
            d for d in load_directory(kb_dir)
            if Path(d.get("source", "")).name not in SKIP_FILES
        ],
        key=lambda d: d["source"],
    )
    for d in docs:
        d["source"] = d["source"].replace("\\", "/")
    chunks = process_documents(docs, chunk_size=chunk_size, overlap=overlap)
    for i, c in enumerate(chunks):
        c["global_id"] = i
        c["source"] = c.get("source", "").replace("\\", "/")

    tfidf = TfidfBaseline()
    tfidf.index(chunks)
    semantic = SemanticRetriever()
    semantic.index(chunks)
    return docs, chunks, tfidf, semantic


def exact_mcnemar_p(b_wins: int, a_wins: int) -> float:
    """Two-sided exact binomial McNemar p-value from discordant pairs."""
    n = b_wins + a_wins
    if n == 0:
        return 1.0
    k = min(b_wins, a_wins)
    # Two-sided exact binomial sum
    p_one_tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, 2.0 * p_one_tail)


def paired_bootstrap_ci(diffs: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = diffs[idx].mean()
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_permutation_p(diffs: np.ndarray, n_perm: int = 10000, seed: int = 42) -> float:
    obs = abs(float(diffs.mean()))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(diffs))
        if abs(float((diffs * signs).mean())) >= obs - 1e-12:
            count += 1
    return float((count + 1) / (n_perm + 1))


def run_config(
    config_name: str,
    kb_dir: Path,
    questions: list[dict],
    generator: AnswerGenerator,
) -> tuple[dict, list[dict], dict]:
    print(f"\n=== Indexing {config_name} from {kb_dir} ===", flush=True)
    docs, chunks, tfidf, semantic = build_index(kb_dir)
    print(f"Indexed {len(docs)} docs, {len(chunks)} chunks.", flush=True)

    answerable_qs = [q for q in questions if q["answerable"]]
    ret_summary = evaluate_retrieval_ranking(
        answerable_qs,
        lambda q, top_k=5: rrf_search(q, tfidf, semantic, top_k=top_k),
        f"{config_name}_Hybrid_RRF",
    )

    # Also capture per-question retrieval hits @1 and @5 and MRR for paired tests
    per_q_ret = {}
    for q_item in answerable_qs:
        res = rrf_search(q_item["question"], tfidf, semantic, top_k=8)
        hits = [1 if is_chunk_relevant_kb(r, q_item) else 0 for r in res]
        r1 = 1.0 if hits[0] == 1 else 0.0
        r5 = 1.0 if any(hits[:5]) else 0.0
        mrr = 0.0
        for rank_i, h in enumerate(hits, start=1):
            if h == 1:
                mrr = 1.0 / rank_i
                break
        per_q_ret[q_item["id"]] = {"recall_1": r1, "recall_5": r5, "mrr": mrr}

    rows = []
    for q_item in questions:
        query = q_item["question"]
        t_ret0 = time.perf_counter()
        top1 = semantic.search(query, top_k=1)
        conf = float(top1[0]["score"]) if top1 else 0.0
        sufficient = conf >= TAU
        k = 3 if conf >= 0.55 else (5 if conf >= 0.38 else 8)
        retrieved = rrf_search(query, tfidf, semantic, top_k=k) if sufficient else []
        ret_ms = (time.perf_counter() - t_ret0) * 1000.0

        t_gen0 = time.perf_counter()
        ans_dict = generator.generate(query, retrieved, sufficient_evidence=sufficient)
        gen_ms = (time.perf_counter() - t_gen0) * 1000.0

        abstained = not sufficient
        ans_txt = ans_dict["answer"]
        if q_item["answerable"] and not abstained:
            ret_sources = {r["chunk"]["source"].replace("\\", "/") for r in retrieved}
            src_hit = 1.0 if any(s in ret_sources for s in q_item["gold_source"]) else 0.0
            ret_text = normalize_markdown_text(" ".join(r["chunk"]["text"] for r in retrieved))
            ev_hits = sum(1 for ev in q_item["gold_evidence"] if normalize_markdown_text(ev) in ret_text)
            ev_cov = ev_hits / len(q_item["gold_evidence"])
            grounding = 0.5 * src_hit + 0.5 * ev_cov
            det_acc = RAGRewardFunctionV2.deterministic_answer_check(ans_txt, q_item["gold_evidence"])
            tok_f1 = RAGRewardFunctionV2.compute_token_f1(ans_txt, q_item["expected_answer"])
            unsupported = grounding == 0.0
        elif not q_item["answerable"] and not abstained:
            grounding = 0.0
            det_acc = 0.0
            tok_f1 = 0.0
            unsupported = True
        else:
            grounding = 1.0 if not q_item["answerable"] else 0.0
            det_acc = 1.0 if not q_item["answerable"] else 0.0
            tok_f1 = 1.0 if not q_item["answerable"] else 0.0
            unsupported = False

        ret_info = per_q_ret.get(q_item["id"], {"recall_1": None, "recall_5": None, "mrr": None})
        rows.append({
            "config": config_name,
            "id": q_item["id"],
            "category": q_item["category"],
            "question_type": q_item["question_type"],
            "difficulty": q_item["difficulty"],
            "answerable": q_item["answerable"],
            "top1_sem_conf": round(conf, 4),
            "abstained": abstained,
            "k_requested": k if sufficient else 0,
            "k_retrieved": len(retrieved),
            "chunks_included": int(ans_dict.get("chunks_included", len(retrieved))),
            "chunks_dropped": int(len(retrieved) - ans_dict.get("chunks_included", len(retrieved))),
            "prompt_tokens": int(ans_dict.get("prompt_tokens", 0)),
            "grounding_score": round(float(grounding), 4),
            "deterministic_accuracy": round(float(det_acc), 4),
            "token_f1": round(float(tok_f1), 4),
            "unsupported": bool(unsupported),
            "recall_1": ret_info["recall_1"],
            "recall_5": ret_info["recall_5"],
            "mrr": ret_info["mrr"],
            "retrieval_latency_ms": round(ret_ms, 2),
            "generation_latency_ms": round(gen_ms, 2),
            "generated_answer": ans_txt,
        })

    df = pd.DataFrame(rows)
    ans_df = df[df["answerable"]]
    unans_df = df[~df["answerable"]]
    answered_df = df[~df["abstained"]]
    ans_answered_df = ans_df[~ans_df["abstained"]]

    summary = {
        "config": config_name,
        "docs": len(docs),
        "chunks": len(chunks),
        "total_questions": len(df),
        "answerable_count": int(len(ans_df)),
        "unanswerable_count": int(len(unans_df)),
        "retrieval": ret_summary,
        "e2e_overall_deterministic_accuracy": round(float(df["deterministic_accuracy"].mean()), 4),
        "e2e_overall_token_f1": round(float(df["token_f1"].mean()), 4),
        "answerable_deterministic_accuracy": round(float(ans_df["deterministic_accuracy"].mean()), 4),
        "answerable_deterministic_accuracy_answered_only": round(
            float(ans_answered_df["deterministic_accuracy"].mean()) if len(ans_answered_df) else 0.0, 4
        ),
        "answerable_token_f1": round(float(ans_df["token_f1"].mean()), 4),
        "answerable_grounding": round(float(ans_df["grounding_score"].mean()), 4),
        "answered_grounding": round(
            float(answered_df["grounding_score"].mean()) if len(answered_df) else 0.0, 4
        ),
        "answerable_coverage": round(float((~ans_df["abstained"]).mean()), 4),
        "answerable_answered_count": int((~ans_df["abstained"]).sum()),
        "abstention_accuracy": round(float(unans_df["abstained"].mean()), 4),
        "abstention_correct_count": int(unans_df["abstained"].sum()),
        "unsupported_answer_rate_among_answered": round(
            float(answered_df["unsupported"].mean()) if len(answered_df) else 0.0, 4
        ),
        "unsupported_answer_count": int(df["unsupported"].sum()),
        "answered_count": int(len(answered_df)),
        "mean_prompt_tokens_answered": round(
            float(answered_df["prompt_tokens"].mean()) if len(answered_df) else 0.0, 1
        ),
        "total_chunks_dropped": int(df["chunks_dropped"].sum()),
        "mean_retrieval_ms": round(float(df["retrieval_latency_ms"].mean()), 2),
        "mean_generation_ms": round(float(df["generation_latency_ms"].mean()), 2),
    }
    return summary, rows, {"df": df}


def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)

    blind_data = json.loads(BLIND_PATH.read_text(encoding="utf-8"))
    questions = blind_data["questions"]
    assert len(questions) == 120

    generator = AnswerGenerator(model_name="google/flan-t5-small", device="cpu", max_input_tokens=1024)

    sum_a, rows_a, extra_a = run_config("Config_A_Original_KB", ORIG_KB, questions, generator)
    sum_b, rows_b, extra_b = run_config("Config_B_Cleaned_KB_v2", CLEAN_KB, questions, generator)

    df_a = extra_a["df"].set_index("id")
    df_b = extra_b["df"].set_index("id")
    assert list(df_a.index) == list(df_b.index)

    # Paired comparisons
    ans_mask = df_a["answerable"].values
    unans_mask = ~ans_mask

    def binary_mcnemar(col: str, mask: np.ndarray | None = None) -> dict:
        va = (df_a[col].values > 0.5) if df_a[col].dtype != bool else df_a[col].values
        vb = (df_b[col].values > 0.5) if df_b[col].dtype != bool else df_b[col].values
        if mask is not None:
            va, vb = va[mask], vb[mask]
        b_only = int(np.sum((~va) & vb))
        a_only = int(np.sum(va & (~vb)))
        both_1 = int(np.sum(va & vb))
        both_0 = int(np.sum((~va) & (~vb)))
        diffs = vb.astype(float) - va.astype(float)
        mean_d, ci_lo, ci_hi = paired_bootstrap_ci(diffs, seed=SEED)
        return {
            "n": int(len(va)),
            "config_a_rate": round(float(va.mean()), 4),
            "config_b_rate": round(float(vb.mean()), 4),
            "delta_b_minus_a": round(mean_d, 4),
            "bootstrap_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "b_wins_a_loses": b_only,
            "a_wins_b_loses": a_only,
            "both_correct": both_1,
            "both_wrong": both_0,
            "exact_mcnemar_p": round(exact_mcnemar_p(b_only, a_only), 6),
        }

    def cont_paired(col: str, mask: np.ndarray | None = None) -> dict:
        va = df_a[col].values.astype(float)
        vb = df_b[col].values.astype(float)
        if mask is not None:
            va, vb = va[mask], vb[mask]
        diffs = vb - va
        mean_d, ci_lo, ci_hi = paired_bootstrap_ci(diffs, seed=SEED)
        p_perm = paired_permutation_p(diffs, seed=SEED)
        return {
            "n": int(len(va)),
            "config_a_mean": round(float(va.mean()), 4),
            "config_b_mean": round(float(vb.mean()), 4),
            "delta_b_minus_a": round(mean_d, 4),
            "bootstrap_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "paired_permutation_p": round(p_perm, 6),
        }

    paired_tests = {
        "overall_deterministic_accuracy": binary_mcnemar("deterministic_accuracy"),
        "answerable_deterministic_accuracy": binary_mcnemar("deterministic_accuracy", ans_mask),
        "answerable_coverage": {
            "n": int(ans_mask.sum()),
            "config_a_rate": round(float((~df_a.loc[ans_mask, "abstained"]).mean()), 4),
            "config_b_rate": round(float((~df_b.loc[ans_mask, "abstained"]).mean()), 4),
            "b_wins_a_loses": int(np.sum(df_a.loc[ans_mask, "abstained"].values & (~df_b.loc[ans_mask, "abstained"].values))),
            "a_wins_b_loses": int(np.sum((~df_a.loc[ans_mask, "abstained"].values) & df_b.loc[ans_mask, "abstained"].values)),
        },
        "unanswerable_abstention_accuracy": binary_mcnemar("abstained", unans_mask),
        "retrieval_recall_at_1": binary_mcnemar("recall_1", ans_mask),
        "retrieval_recall_at_5": binary_mcnemar("recall_5", ans_mask),
        "retrieval_mrr": cont_paired("mrr", ans_mask),
        "overall_token_f1": cont_paired("token_f1"),
        "answerable_token_f1": cont_paired("token_f1", ans_mask),
        "answerable_grounding": cont_paired("grounding_score", ans_mask),
        "prompt_tokens_all": cont_paired("prompt_tokens"),
    }

    # Category breakdown
    cat_breakdown = []
    for cat in sorted(df_a["category"].unique()):
        ma = df_a[df_a["category"] == cat]
        mb = df_b[df_b["category"] == cat]
        ma_ans = ma[ma["answerable"]]
        mb_ans = mb[mb["answerable"]]
        cat_breakdown.append({
            "category": cat,
            "n_total": int(len(ma)),
            "n_ans": int(len(ma_ans)),
            "orig_det_acc": round(float(ma["deterministic_accuracy"].mean()), 4),
            "clean_det_acc": round(float(mb["deterministic_accuracy"].mean()), 4),
            "orig_ans_f1": round(float(ma_ans["token_f1"].mean()), 4),
            "clean_ans_f1": round(float(mb_ans["token_f1"].mean()), 4),
            "orig_r5": round(float(ma_ans["recall_5"].mean()), 4),
            "clean_r5": round(float(mb_ans["recall_5"].mean()), 4),
        })

    # Question-type breakdown
    type_breakdown = []
    for qt in sorted(df_a["question_type"].unique()):
        ma = df_a[df_a["question_type"] == qt]
        mb = df_b[df_b["question_type"] == qt]
        type_breakdown.append({
            "question_type": qt,
            "n": int(len(ma)),
            "orig_det_acc": round(float(ma["deterministic_accuracy"].mean()), 4),
            "clean_det_acc": round(float(mb["deterministic_accuracy"].mean()), 4),
            "orig_f1": round(float(ma["token_f1"].mean()), 4),
            "clean_f1": round(float(mb["token_f1"].mean()), 4),
        })

    # Win/loss IDs for overall deterministic accuracy
    wins_b = [qid for qid in df_a.index if df_b.loc[qid, "deterministic_accuracy"] > df_a.loc[qid, "deterministic_accuracy"]]
    losses_b = [qid for qid in df_a.index if df_b.loc[qid, "deterministic_accuracy"] < df_a.loc[qid, "deterministic_accuracy"]]

    results = {
        "config_a": sum_a,
        "config_b": sum_b,
        "paired_statistical_tests": paired_tests,
        "category_breakdown": cat_breakdown,
        "question_type_breakdown": type_breakdown,
        "det_acc_b_wins_ids": wins_b,
        "det_acc_b_losses_ids": losses_b,
    }

    config_record = {
        "stage": "Stage 9",
        "dataset": "evaluation/knowledge_base/blind_v1/blind_v1.json",
        "n_questions": 120,
        "generator_model": "google/flan-t5-small",
        "prompt_template": "Prompt V1 (original AnswerGenerator.build_prompt)",
        "max_input_tokens": 1024,
        "retrieval": "Adaptive Hybrid RRF (TF-IDF + all-MiniLM-L6-v2, RRF k=60, pool=20)",
        "abstention_threshold_tau": TAU,
        "seed": SEED,
        "bootstrap_resamples": 10000,
        "permutation_resamples": 10000,
        "config_a_corpus": "sample_docs/knowledge_base/",
        "config_b_corpus": "sample_docs/knowledge_base_v2_cleaned/",
    }

    all_rows = rows_a + rows_b
    pd.DataFrame(all_rows).to_csv(OUT_DIR / "stage9_blind_predictions.csv", index=False)
    (OUT_DIR / "stage9_paired_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (OUT_DIR / "stage9_config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")

    print("\n=== STAGE 9 PAIRED RESULTS SUMMARY ===")
    print(json.dumps({
        "config_a": sum_a,
        "config_b": sum_b,
        "paired_statistical_tests": paired_tests,
        "det_acc_b_wins_ids": wins_b,
        "det_acc_b_losses_ids": losses_b,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
