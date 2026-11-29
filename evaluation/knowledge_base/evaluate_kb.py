"""Knowledge Base Retrieval & Answer-Quality Evaluation Suite.
Evaluates on evaluation/knowledge_base/held_out_kb.json (N=90: 68 answerable, 22 unanswerable)
indexed over all 40 authoritative documents (1,014 chunks) in sample_docs/knowledge_base/.

Calibrates abstention threshold strictly on evaluation/knowledge_base/dev_kb.json (N=60).
Compares:
- TF-IDF Baseline (Retrieval)
- Dense Semantic MiniLM (Retrieval & Fixed Top-5 / Adaptive)
- Hybrid RRF (TF-IDF + MiniLM) (Retrieval & Adaptive)
"""

import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from evaluation.knowledge_base.ingest_kb import ingest_knowledge_base
from src.adaptive_retrieval import AdaptiveRetriever
from src.generator import AnswerGenerator
from src.bandit_v2 import RAGRewardFunctionV2, normalize_markdown_text


def is_chunk_relevant_kb(chunk_item: dict, q_item: dict) -> bool:
    """A chunk is relevant iff its source is in gold_source and at least one gold_evidence snippet
    (or all if single-doc) appears in the normalized chunk text.
    """
    chunk = chunk_item.get("chunk", chunk_item)
    src = chunk.get("source", "").replace("\\", "/")
    if src not in q_item["gold_source"]:
        return False
    txt_norm = normalize_markdown_text(chunk.get("text", ""))
    return any(normalize_markdown_text(ev) in txt_norm for ev in q_item["gold_evidence"])


def rrf_search(query: str, tfidf, semantic, top_k: int = 5, rrf_k: int = 60, pool_k: int = 20) -> list:
    """Reciprocal Rank Fusion combining TF-IDF and Dense Semantic rankings."""
    tf_res = tfidf.search(query, top_k=pool_k)
    sem_res = semantic.search(query, top_k=pool_k)

    scores = defaultdict(float)
    chunk_map = {}
    sem_score_map = {}

    for rank_idx, r in enumerate(sem_res, start=1):
        gid = r["chunk"]["global_id"]
        scores[gid] += 1.0 / (rrf_k + rank_idx)
        chunk_map[gid] = r["chunk"]
        sem_score_map[gid] = r["score"]

    for rank_idx, r in enumerate(tf_res, start=1):
        gid = r["chunk"]["global_id"]
        scores[gid] += 1.0 / (rrf_k + rank_idx)
        chunk_map[gid] = r["chunk"]

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {
            "rank": i + 1,
            "score": float(sem_score_map.get(gid, 0.0)),
            "rrf_score": float(sc),
            "chunk": chunk_map[gid],
            "method": "hybrid_rrf",
        }
        for i, (gid, sc) in enumerate(ranked)
    ]


def evaluate_retrieval_ranking(answerable_qs: list, search_fn, method_name: str):
    r_at = {1: [], 3: [], 5: [], 8: []}
    p_at = {1: [], 3: [], 5: []}
    mrrs = []
    ndcgs = []
    latencies = []

    for q_item in answerable_qs:
        t0 = time.perf_counter()
        results = search_fn(q_item["question"], top_k=8)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        rels = [1 if is_chunk_relevant_kb(r, q_item) else 0 for r in results]
        for k in [1, 3, 5, 8]:
            r_at[k].append(1.0 if any(rels[:k]) else 0.0)
        for k in [1, 3, 5]:
            denom = min(k, len(rels)) if rels else k
            p_at[k].append(sum(rels[:k]) / denom if denom > 0 else 0.0)

        rr = 0.0
        for idx, rel in enumerate(rels, start=1):
            if rel:
                rr = 1.0 / idx
                break
        mrrs.append(rr)

        # nDCG@5 (binary relevance)
        dcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(rels[:5], start=1))
        num_rel = sum(rels[:5])
        idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, num_rel + 1)) if num_rel > 0 else 0.0
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        "method": method_name,
        "n_answerable": len(answerable_qs),
        "recall_at_1": float(np.mean(r_at[1])),
        "recall_at_3": float(np.mean(r_at[3])),
        "recall_at_5": float(np.mean(r_at[5])),
        "recall_at_8": float(np.mean(r_at[8])),
        "precision_at_1": float(np.mean(p_at[1])),
        "precision_at_3": float(np.mean(p_at[3])),
        "precision_at_5": float(np.mean(p_at[5])),
        "mrr": float(np.mean(mrrs)),
        "ndcg_at_5": float(np.mean(ndcgs)),
        "mean_latency_ms": float(np.mean(latencies)),
    }


def calibrate_threshold_on_dev(dev_qs: list, semantic) -> float:
    best_t, best_f1 = 0.30, -1.0
    for t in [0.24, 0.28, 0.31, 0.34, 0.38, 0.42]:
        tp = tn = fp = fn = 0
        for q_item in dev_qs:
            res = semantic.search(q_item["question"], top_k=1)
            conf = res[0]["score"] if res else 0.0
            accepted = conf >= t
            if q_item["answerable"] and accepted:
                tp += 1
            elif not q_item["answerable"] and not accepted:
                tn += 1
            elif not q_item["answerable"] and accepted:
                fp += 1
            else:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    print(f"Calibrated abstention threshold on dev_kb.json (N={len(dev_qs)}): tau={best_t:.2f} (F1={best_f1:.3f})", flush=True)
    return best_t


def evaluate_end_to_end(held_qs: list, generator: AnswerGenerator, semantic, tfidf, tau: float):
    records = []
    configs = [
        ("Fixed Top-5 Semantic", "fixed_semantic"),
        ("Adaptive Semantic", "adaptive_semantic"),
        ("Adaptive Hybrid RRF", "adaptive_hybrid"),
    ]

    for method_name, mode in configs:
        print(f"Running End-to-End: {method_name}...", flush=True)
        for q_item in held_qs:
            query = q_item["question"]
            t_ret0 = time.perf_counter()
            if mode == "fixed_semantic":
                retrieved = semantic.search(query, top_k=5)
                sufficient = True
            elif mode == "adaptive_semantic":
                top1 = semantic.search(query, top_k=1)
                conf = top1[0]["score"] if top1 else 0.0
                sufficient = conf >= tau
                k = 3 if conf >= 0.55 else (5 if conf >= 0.38 else 8)
                retrieved = semantic.search(query, top_k=k) if sufficient else []
            else:
                top1 = semantic.search(query, top_k=1)
                conf = top1[0]["score"] if top1 else 0.0
                sufficient = conf >= tau
                k = 3 if conf >= 0.55 else (5 if conf >= 0.38 else 8)
                retrieved = rrf_search(query, tfidf, semantic, top_k=k) if sufficient else []
            ret_ms = (time.perf_counter() - t_ret0) * 1000.0

            t_gen0 = time.perf_counter()
            ans_dict = generator.generate(query, retrieved, sufficient_evidence=sufficient)
            gen_ms = (time.perf_counter() - t_gen0) * 1000.0

            abstained = not sufficient
            ans_txt = ans_dict["answer"]
            if q_item["answerable"] and not abstained:
                # Grounding: source hit + evidence snippet coverage in retrieved
                ret_sources = {r["chunk"]["source"].replace("\\", "/") for r in retrieved}
                src_hit = 1.0 if any(s in ret_sources for s in q_item["gold_source"]) else 0.0
                ret_text = normalize_markdown_text(" ".join(r["chunk"]["text"] for r in retrieved))
                ev_hits = sum(1 for ev in q_item["gold_evidence"] if normalize_markdown_text(ev) in ret_text)
                ev_cov = ev_hits / len(q_item["gold_evidence"])
                grounding = 0.5 * src_hit + 0.5 * ev_cov
                det_acc = RAGRewardFunctionV2.deterministic_answer_check(ans_txt, q_item["gold_evidence"])
                tok_f1 = RAGRewardFunctionV2.compute_token_f1(ans_txt, q_item["expected_answer"])
                unsupported = (grounding == 0.0)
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

            records.append({
                "id": q_item["id"],
                "category": q_item["category"],
                "question_type": q_item["question_type"],
                "question": query,
                "answerable": q_item["answerable"],
                "method": method_name,
                "abstained": abstained,
                "k_retrieved": len(retrieved),
                "chunks_included": ans_dict.get("chunks_included", len(retrieved)),
                "grounding_score": grounding,
                "deterministic_accuracy": det_acc,
                "token_f1": tok_f1,
                "unsupported": unsupported,
                "retrieval_latency_ms": ret_ms,
                "generation_latency_ms": gen_ms,
                "generated_answer": ans_txt,
                "citations": ", ".join(ans_dict.get("citations", [])),
            })

    return records


def summarize_e2e(records: list) -> dict:
    df = pd.DataFrame(records)
    summaries = {}
    for method, sub in df.groupby("method"):
        ans = sub[sub["answerable"] == True]
        unans = sub[sub["answerable"] == False]
        ansd = sub[sub["abstained"] == False]
        ans_ansd = ans[ans["abstained"] == False]
        summaries[method] = {
            "answerable_coverage": float((~ans["abstained"]).mean()),
            "coverage_num_den": f"{int((~ans['abstained']).sum())}/{len(ans)}",
            "abstention_accuracy": float(unans["abstained"].mean()),
            "abstention_num_den": f"{int(unans['abstained'].sum())}/{len(unans)}",
            "evidence_grounding_answered": float(ans_ansd["grounding_score"].mean()) if len(ans_ansd) else 0.0,
            "deterministic_accuracy_answered": float(ans_ansd["deterministic_accuracy"].mean()) if len(ans_ansd) else 0.0,
            "token_f1_answered": float(ans_ansd["token_f1"].mean()) if len(ans_ansd) else 0.0,
            "unsupported_answer_rate": float(ansd["unsupported"].mean()) if len(ansd) else 0.0,
            "unsupported_num_den": f"{int(ansd['unsupported'].sum())}/{len(ansd)}",
            "mean_k_retrieved": float(sub["k_retrieved"].mean()),
            "mean_chunks_included": float(sub["chunks_included"].mean()),
            "mean_retrieval_latency_ms": float(sub["retrieval_latency_ms"].mean()),
            "mean_generation_latency_ms": float(sub["generation_latency_ms"].mean()),
        }
    return summaries


def main():
    unique_docs, chunks, tfidf, semantic = ingest_knowledge_base()
    generator = AnswerGenerator(max_input_tokens=1024)

    dev_qs = json.loads(Path("evaluation/knowledge_base/dev_kb.json").read_text(encoding="utf-8"))["questions"]
    held_qs = json.loads(Path("evaluation/knowledge_base/held_out_kb.json").read_text(encoding="utf-8"))["questions"]
    held_ans = [q for q in held_qs if q["answerable"]]

    print("\n=== STAGE 5A: RETRIEVAL RANKING EVALUATION (held_out_kb answerable N=68) ===", flush=True)
    ret_results = [
        evaluate_retrieval_ranking(held_ans, lambda q, top_k: tfidf.search(q, top_k=top_k), "TF-IDF Baseline"),
        evaluate_retrieval_ranking(held_ans, lambda q, top_k: semantic.search(q, top_k=top_k), "Dense Semantic (MiniLM)"),
        evaluate_retrieval_ranking(held_ans, lambda q, top_k: rrf_search(q, tfidf, semantic, top_k=top_k), "Hybrid RRF (TF-IDF + MiniLM)"),
    ]
    for r in ret_results:
        print(f"  {r['method']:28s} | R@1={r['recall_at_1']*100:.1f}% R@3={r['recall_at_3']*100:.1f}% R@5={r['recall_at_5']*100:.1f}% R@8={r['recall_at_8']*100:.1f}% | MRR={r['mrr']:.3f} | nDCG@5={r['ndcg_at_5']:.3f} | Lat={r['mean_latency_ms']:.1f}ms", flush=True)

    print("\n=== STAGE 5B: END-TO-END ANSWER QUALITY & ABSTENTION (held_out_kb N=90) ===", flush=True)
    tau = calibrate_threshold_on_dev(dev_qs, semantic)
    e2e_records = evaluate_end_to_end(held_qs, generator, semantic, tfidf, tau)
    e2e_summary = summarize_e2e(e2e_records)

    out_dir = Path("evaluation/knowledge_base/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(e2e_records).to_csv(out_dir / "kb_held_out_predictions.csv", index=False)
    (out_dir / "kb_evaluation_results.json").write_text(
        json.dumps({
            "corpus": {"documents": len(unique_docs), "chunks": len(chunks)},
            "dev_size": len(dev_qs),
            "held_out_size": len(held_qs),
            "calibrated_threshold_tau": tau,
            "retrieval_ranking": ret_results,
            "end_to_end_summary": e2e_summary,
        }, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(e2e_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

