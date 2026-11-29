"""Stage 10 Paired Cleaning-Profile Evaluation on Frozen blind_v2.json (N=120).

Compares three cleaning profiles on sample_docs/knowledge_base/ (in-memory,
preserving all historical corpora untouched):
1. original
2. boilerplate_only
3. full_cleaning

Held constant:
- Generator: google/flan-t5-small, Prompt V1, max_input_tokens=1024
- Retrieval: Adaptive Hybrid RRF (TF-IDF + MiniLM RRF k=60, pool=20)
- Abstention threshold: tau = 0.42
- Dataset: evaluation/knowledge_base/blind_v2/blind_v2.json (frozen, N=120)
- Deterministic seed: 42
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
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
from src.bandit_v2 import RAGRewardFunctionV2, normalize_markdown_text  # noqa: E402
from src.baseline import TfidfBaseline  # noqa: E402
from src.chunker import process_documents  # noqa: E402
from src.document_loader import load_directory  # noqa: E402
from src.generator import AnswerGenerator  # noqa: E402
from src.kb_cleaner import VALID_CLEANING_PROFILES, clean_document_for_kb  # noqa: E402
from src.retriever import SemanticRetriever  # noqa: E402

ORIG_KB = PROJECT_ROOT / "sample_docs" / "knowledge_base"
BLIND2_PATH = PROJECT_ROOT / "evaluation" / "knowledge_base" / "blind_v2" / "blind_v2.json"
OUT_DIR = Path(__file__).resolve().parent

SKIP_FILES = {
    "SOURCE_REGISTRY.md",
    "INGESTION_LOG.md",
    "KNOWLEDGE_BASE_MANIFEST.md",
}

TAU = 0.42
SEED = 42


def token_prf(prediction: str, reference: str) -> tuple[float, float, float]:
    """Compute token-level (precision, recall, F1) using normalized alphanumeric tokens."""
    p_toks = re.findall(r"[a-z0-9]+", normalize_markdown_text(prediction).lower())
    r_toks = re.findall(r"[a-z0-9]+", normalize_markdown_text(reference).lower())
    if not p_toks or not r_toks:
        return (0.0, 0.0, 0.0)
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return (0.0, 0.0, 0.0)
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    f1 = 2 * prec * rec / (prec + rec)
    return (prec, rec, f1)


def build_index_for_profile(profile: str, chunk_size: int = 150, overlap: int = 30):
    raw_docs = sorted(
        [
            d for d in load_directory(ORIG_KB)
            if Path(d.get("source", "")).name not in SKIP_FILES
        ],
        key=lambda d: d["source"],
    )
    docs = []
    total_words = 0
    for d in raw_docs:
        cleaned_text, _, stats = clean_document_for_kb(d["text"], profile=profile)
        total_words += stats["cleaned_words"]
        docs.append({
            "source": d["source"].replace("\\", "/"),
            "text": cleaned_text,
        })

    chunks = process_documents(docs, chunk_size=chunk_size, overlap=overlap)
    for i, c in enumerate(chunks):
        c["global_id"] = i
        c["source"] = c.get("source", "").replace("\\", "/")

    tfidf = TfidfBaseline()
    tfidf.index(chunks)
    semantic = SemanticRetriever()
    semantic.index(chunks)
    return docs, total_words, chunks, tfidf, semantic


def exact_mcnemar_p(b_wins: int, a_wins: int) -> float:
    n = b_wins + a_wins
    if n == 0:
        return 1.0
    k = min(b_wins, a_wins)
    p_one = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, 2.0 * p_one)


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


def holm_bonferroni(p_vals: dict[str, float]) -> dict[str, float]:
    items = sorted(p_vals.items(), key=lambda x: x[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def eval_profile(profile: str, questions: list[dict], generator: AnswerGenerator) -> tuple[dict, list[dict], pd.DataFrame]:
    print(f"\n=== Indexing profile: {profile} ===", flush=True)
    docs, total_words, chunks, tfidf, semantic = build_index_for_profile(profile)
    print(f"Profile {profile}: {len(docs)} docs, {total_words:,} words, {len(chunks)} chunks.", flush=True)

    answerable_qs = [q for q in questions if q["answerable"]]
    ret_summary = evaluate_retrieval_ranking(
        answerable_qs,
        lambda q, top_k=5: rrf_search(q, tfidf, semantic, top_k=top_k),
        f"{profile}_Hybrid_RRF",
    )

    per_q_ret = {}
    for q_item in answerable_qs:
        res = rrf_search(q_item["question"], tfidf, semantic, top_k=8)
        hits = [1 if is_chunk_relevant_kb(r, q_item) else 0 for r in res]
        r1 = 1.0 if hits[0] == 1 else 0.0
        r3 = 1.0 if any(hits[:3]) else 0.0
        r5 = 1.0 if any(hits[:5]) else 0.0
        mrr = 0.0
        for rank_i, h in enumerate(hits, start=1):
            if h == 1:
                mrr = 1.0 / rank_i
                break
        per_q_ret[q_item["id"]] = {"recall_1": r1, "recall_3": r3, "recall_5": r5, "mrr": mrr}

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
            tok_p, tok_r, tok_f1 = token_prf(ans_txt, q_item["expected_answer"])
            unsupported = grounding == 0.0
        elif not q_item["answerable"] and not abstained:
            grounding = 0.0
            det_acc = 0.0
            tok_p, tok_r, tok_f1 = 0.0, 0.0, 0.0
            unsupported = True
        else:
            val = 1.0 if not q_item["answerable"] else 0.0
            grounding = val
            det_acc = val
            tok_p, tok_r, tok_f1 = val, val, val
            unsupported = False

        ret_info = per_q_ret.get(q_item["id"], {"recall_1": None, "recall_3": None, "recall_5": None, "mrr": None})
        rows.append({
            "profile": profile,
            "id": q_item["id"],
            "category": q_item["category"],
            "question_type": q_item["question_type"],
            "difficulty": q_item["difficulty"],
            "answerable": q_item["answerable"],
            "top1_sem_conf": round(conf, 4),
            "abstained": abstained,
            "k_retrieved": len(retrieved),
            "chunks_included": int(ans_dict.get("chunks_included", len(retrieved))),
            "chunks_dropped": int(len(retrieved) - ans_dict.get("chunks_included", len(retrieved))),
            "prompt_tokens": int(ans_dict.get("prompt_tokens", 0)),
            "grounding_score": round(float(grounding), 4),
            "deterministic_accuracy": round(float(det_acc), 4),
            "det_strict_pass": bool(det_acc >= 1.0 - 1e-9),
            "token_precision": round(float(tok_p), 4),
            "token_recall": round(float(tok_r), 4),
            "token_f1": round(float(tok_f1), 4),
            "unsupported": bool(unsupported),
            "recall_1": ret_info["recall_1"],
            "recall_3": ret_info["recall_3"],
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
        "profile": profile,
        "docs": len(docs),
        "words": int(total_words),
        "chunks": len(chunks),
        "total_questions": len(df),
        "answerable_count": int(len(ans_df)),
        "unanswerable_count": int(len(unans_df)),
        "retrieval": ret_summary,
        "answerable_det_acc_mean": round(float(ans_df["deterministic_accuracy"].mean()), 4),
        "answerable_det_strict_pass_rate": round(float(ans_df["det_strict_pass"].mean()), 4),
        "answerable_det_acc_answered_only": round(
            float(ans_answered_df["deterministic_accuracy"].mean()) if len(ans_answered_df) else 0.0, 4
        ),
        "overall_det_acc_mean": round(float(df["deterministic_accuracy"].mean()), 4),
        "answerable_token_precision": round(float(ans_df["token_precision"].mean()), 4),
        "answerable_token_recall": round(float(ans_df["token_recall"].mean()), 4),
        "answerable_token_f1": round(float(ans_df["token_f1"].mean()), 4),
        "overall_token_f1": round(float(df["token_f1"].mean()), 4),
        "answerable_grounding": round(float(ans_df["grounding_score"].mean()), 4),
        "answered_grounding": round(float(answered_df["grounding_score"].mean()) if len(answered_df) else 0.0, 4),
        "answerable_coverage": round(float((~ans_df["abstained"]).mean()), 4),
        "answerable_answered_count": int((~ans_df["abstained"]).sum()),
        "abstention_accuracy": round(float(unans_df["abstained"].mean()), 4),
        "abstention_correct_count": int(unans_df["abstained"].sum()),
        "unsupported_count": int(df["unsupported"].sum()),
        "answered_count": int(len(answered_df)),
        "unsupported_per_answered": round(float(answered_df["unsupported"].mean()) if len(answered_df) else 0.0, 4),
        "unsupported_per_total": round(float(df["unsupported"].mean()), 4),
        "mean_prompt_tokens_answered": round(float(answered_df["prompt_tokens"].mean()) if len(answered_df) else 0.0, 1),
        "mean_chunks_included_answered": round(float(answered_df["chunks_included"].mean()) if len(answered_df) else 0.0, 2),
        "mean_k_retrieved_answered": round(float(answered_df["k_retrieved"].mean()) if len(answered_df) else 0.0, 2),
        "total_chunks_dropped": int(df["chunks_dropped"].sum()),
        "mean_retrieval_ms": round(float(df["retrieval_latency_ms"].mean()), 2),
        "mean_generation_ms": round(float(df["generation_latency_ms"].mean()), 2),
    }
    return summary, rows, df.set_index("id")


def compare_pair(df_a: pd.DataFrame, df_b: pd.DataFrame, label_a: str, label_b: str) -> dict:
    assert list(df_a.index) == list(df_b.index)
    ans_mask = df_a["answerable"].values
    unans_mask = ~ans_mask

    def cont(col: str, mask: np.ndarray | None = None) -> dict:
        va = df_a[col].values.astype(float)
        vb = df_b[col].values.astype(float)
        if mask is not None:
            va, vb = va[mask], vb[mask]
        diffs = vb - va
        mean_d, lo, hi = paired_bootstrap_ci(diffs, seed=SEED)
        p = paired_permutation_p(diffs, seed=SEED)
        return {
            "n": int(len(va)),
            f"{label_a}_mean": round(float(va.mean()), 4),
            f"{label_b}_mean": round(float(vb.mean()), 4),
            "delta": round(mean_d, 4),
            "bootstrap_95_ci": [round(lo, 4), round(hi, 4)],
            "paired_permutation_p": round(p, 6),
        }

    def binary(col: str, mask: np.ndarray | None = None) -> dict:
        va = df_a[col].values.astype(bool)
        vb = df_b[col].values.astype(bool)
        if mask is not None:
            va, vb = va[mask], vb[mask]
        b_wins = int(np.sum((~va) & vb))
        a_wins = int(np.sum(va & (~vb)))
        diffs = vb.astype(float) - va.astype(float)
        mean_d, lo, hi = paired_bootstrap_ci(diffs, seed=SEED)
        return {
            "n": int(len(va)),
            f"{label_a}_rate": round(float(va.mean()), 4),
            f"{label_b}_rate": round(float(vb.mean()), 4),
            "delta": round(mean_d, 4),
            "bootstrap_95_ci": [round(lo, 4), round(hi, 4)],
            "b_wins_a_loses": b_wins,
            "a_wins_b_loses": a_wins,
            "exact_mcnemar_p": round(exact_mcnemar_p(b_wins, a_wins), 6),
        }

    # Note: recall_1/3/5 are float 0/1 on answerable
    res = {
        "comparison": f"{label_b}_vs_{label_a}",
        "retrieval_recall_1": binary("recall_1", ans_mask),
        "retrieval_recall_3": binary("recall_3", ans_mask),
        "retrieval_recall_5": binary("recall_5", ans_mask),
        "retrieval_mrr": cont("mrr", ans_mask),
        "answerable_grounding": cont("grounding_score", ans_mask),
        "answerable_det_acc_mean": cont("deterministic_accuracy", ans_mask),
        "answerable_det_strict_pass": binary("det_strict_pass", ans_mask),
        "answerable_token_f1": cont("token_f1", ans_mask),
        "overall_det_acc_mean": cont("deterministic_accuracy"),
        "overall_token_f1": cont("token_f1"),
        "unanswerable_abstention": binary("abstained", unans_mask),
        "unsupported_per_total": binary("unsupported"),
        "prompt_tokens_all": cont("prompt_tokens"),
    }
    raw_ps = {
        k: (v["paired_permutation_p"] if "paired_permutation_p" in v else v["exact_mcnemar_p"])
        for k, v in res.items()
        if isinstance(v, dict) and ("paired_permutation_p" in v or "exact_mcnemar_p" in v)
    }
    res["holm_bonferroni_adjusted_p"] = holm_bonferroni(raw_ps)
    return res


def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)

    blind_data = json.loads(BLIND2_PATH.read_text(encoding="utf-8"))
    questions = blind_data["questions"]
    assert len(questions) == 120

    generator = AnswerGenerator(model_name="google/flan-t5-small", device="cpu", max_input_tokens=1024)

    summaries = {}
    all_rows = []
    dfs = {}
    for prof in VALID_CLEANING_PROFILES:
        s, rows, df = eval_profile(prof, questions, generator)
        summaries[prof] = s
        all_rows.extend(rows)
        dfs[prof] = df

    paired = {
        "boilerplate_only_vs_original": compare_pair(dfs["original"], dfs["boilerplate_only"], "original", "boilerplate_only"),
        "full_cleaning_vs_original": compare_pair(dfs["original"], dfs["full_cleaning"], "original", "full_cleaning"),
        "boilerplate_only_vs_full_cleaning": compare_pair(dfs["full_cleaning"], dfs["boilerplate_only"], "full_cleaning", "boilerplate_only"),
    }

    # Category breakdown across all 3 profiles
    cat_breakdown = []
    for cat in sorted(dfs["original"]["category"].unique()):
        row_c = {"category": cat}
        for prof in VALID_CLEANING_PROFILES:
            sub = dfs[prof][dfs[prof]["category"] == cat]
            sub_ans = sub[sub["answerable"]]
            row_c[f"{prof}_r5"] = round(float(sub_ans["recall_5"].mean()), 4)
            row_c[f"{prof}_ans_det_acc"] = round(float(sub_ans["deterministic_accuracy"].mean()), 4)
            row_c[f"{prof}_ans_f1"] = round(float(sub_ans["token_f1"].mean()), 4)
        cat_breakdown.append(row_c)

    out_results = {
        "profiles": summaries,
        "paired_comparisons": paired,
        "category_breakdown": cat_breakdown,
    }
    config_rec = {
        "stage": "Stage 10",
        "dataset": "evaluation/knowledge_base/blind_v2/blind_v2.json",
        "n_questions": 120,
        "profiles": list(VALID_CLEANING_PROFILES),
        "generator_model": "google/flan-t5-small",
        "prompt_template": "Prompt V1",
        "max_input_tokens": 1024,
        "retrieval": "Adaptive Hybrid RRF (TF-IDF + all-MiniLM-L6-v2, RRF k=60, pool=20)",
        "abstention_threshold_tau": TAU,
        "seed": SEED,
        "bootstrap_resamples": 10000,
        "permutation_resamples": 10000,
    }

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "stage10_blind_v2_predictions.csv", index=False)
    (OUT_DIR / "stage10_paired_results.json").write_text(json.dumps(out_results, indent=2), encoding="utf-8")
    (OUT_DIR / "stage10_config.json").write_text(json.dumps(config_rec, indent=2), encoding="utf-8")

    print("\n=== STAGE 10 SUMMARY ===")
    print(json.dumps({"profiles": summaries, "paired_comparisons": paired}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

