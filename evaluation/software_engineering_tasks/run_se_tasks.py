"""Reproducible Runner for the 10 Practical Software Engineering Tasks (Stage 11).

Uses the production-integrated ingestion pipeline (src/ingestion.py, profile='boilerplate_only'),
Adaptive Hybrid RRF retrieval (tau=0.42), and AnswerGenerator (google/flan-t5-small, 1,024-token budget).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.knowledge_base.evaluate_kb import rrf_search  # noqa: E402
from src.bandit_v2 import normalize_markdown_text  # noqa: E402
from src.baseline import TfidfBaseline  # noqa: E402
from src.document_loader import load_directory, load_document  # noqa: E402
from src.generator import AnswerGenerator  # noqa: E402
from src.ingestion import DEFAULT_CLEANING_PROFILE, DEFAULT_KB_DIR, ingest_documents  # noqa: E402
from src.retriever import SemanticRetriever  # noqa: E402

TASKS_PATH = Path(__file__).resolve().parent / "se_tasks.json"
OUT_PATH = Path(__file__).resolve().parent / "se_tasks_results.json"
TAU = 0.42


def _build_index(raw_docs: list[dict], profile: str = DEFAULT_CLEANING_PROFILE):
    docs, chunks, _ = ingest_documents(raw_docs, profile=profile)
    tfidf = TfidfBaseline()
    tfidf.index(chunks)
    semantic = SemanticRetriever()
    semantic.index(chunks)
    return docs, chunks, tfidf, semantic


def main() -> int:
    suite = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    tasks = suite["tasks"]

    kb_raw = load_directory(PROJECT_ROOT / DEFAULT_KB_DIR)
    uniserve_raw = [load_document(PROJECT_ROOT / "sample_docs" / "sample_project.md")]

    # Build base KB index once
    _, _, kb_tfidf, kb_semantic = _build_index(kb_raw, profile=DEFAULT_CLEANING_PROFILE)
    _, _, uni_tfidf, uni_semantic = _build_index(uniserve_raw, profile=DEFAULT_CLEANING_PROFILE)
    generator = AnswerGenerator(model_name="google/flan-t5-small", device="cpu", max_input_tokens=1024)

    results = []
    passed_count = 0

    for task in tasks:
        mode = task["corpus_mode"]
        if mode == "kb_default":
            tfidf, semantic = kb_tfidf, kb_semantic
        elif mode == "uniserve_project":
            tfidf, semantic = uni_tfidf, uni_semantic
        elif mode == "kb_plus_fixture":
            combined_raw = list(kb_raw) + list(task["fixture_docs"])
            _, _, tfidf, semantic = _build_index(combined_raw, profile=DEFAULT_CLEANING_PROFILE)
        else:
            raise ValueError(f"Unknown corpus_mode: {mode}")

        query = task["input_query"]
        top1 = semantic.search(query, top_k=1)
        conf = float(top1[0]["score"]) if top1 else 0.0
        sufficient = conf >= TAU
        k = 3 if conf >= 0.55 else (5 if conf >= 0.38 else 8)
        retrieved = rrf_search(query, tfidf, semantic, top_k=k) if sufficient else []

        ans_dict = generator.generate(query, retrieved, sufficient_evidence=sufficient)
        abstained = not sufficient
        citations = ans_dict.get("citations", [])

        if task["should_abstain"]:
            passed = abstained
            src_hit = None
            ev_cov = None
        else:
            ret_sources = {r["chunk"]["source"].replace("\\", "/") for r in retrieved}
            src_hit = any(s in ret_sources for s in task["gold_sources"])
            ret_text = normalize_markdown_text(" ".join(r["chunk"]["text"] for r in retrieved))
            ev_hits = sum(
                1 for ev in task["required_evidence"] if normalize_markdown_text(ev) in ret_text
            )
            ev_cov = ev_hits / len(task["required_evidence"]) if task["required_evidence"] else 1.0
            passed = (not abstained) and src_hit and (ev_cov > 0.0) and bool(citations)

        if passed:
            passed_count += 1

        results.append({
            "id": task["id"],
            "task_type": task["task_type"],
            "title": task["title"],
            "passed": passed,
            "top1_conf": round(conf, 4),
            "abstained": abstained,
            "should_abstain": task["should_abstain"],
            "k_retrieved": len(retrieved),
            "source_hit": src_hit,
            "evidence_coverage": round(ev_cov, 4) if ev_cov is not None else None,
            "citations": citations,
            "answer": ans_dict["answer"],
        })

    summary = {
        "suite_version": suite["version"],
        "cleaning_profile": DEFAULT_CLEANING_PROFILE,
        "tau": TAU,
        "total_tasks": len(tasks),
        "passed_tasks": passed_count,
        "pass_rate": round(passed_count / len(tasks), 4),
        "tasks": results,
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

