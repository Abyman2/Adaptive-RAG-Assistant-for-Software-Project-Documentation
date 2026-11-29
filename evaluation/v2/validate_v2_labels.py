"""Phase 1 Validator, Split-Overlap Audit, and Corpus/Dataset Statistics for V2 (CampusDesk).
Verifies:
1. Gold evidence traceability (global_id, section header, and evidence snippets).
2. Zero exact, lexical (Jaccard >= 0.45), semantic (MiniLM >= 0.75), or snippet overlap across splits.
3. Corpus statistics and dataset quality metrics.
"""

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.document_loader import load_directory
from src.chunker import process_documents
from src.retriever import SemanticRetriever


def tokenize(text: str) -> set:
    return set(re.findall(r"\w+", text.lower()))


def normalize_markdown_text(text: str) -> str:
    """Normalize inline Markdown formatting (backticks, bold/italic asterisks) and whitespace
    without stripping underscores or punctuation inside code identifiers.
    """
    cleaned = text.replace("`", "")
    cleaned = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def jaccard(a: str, b: str) -> float:
    ta, tb = tokenize(a), tokenize(b)
    return len(ta & tb) / max(1, len(ta | tb))


def validate_dataset(dataset_path: Path, chunks: list) -> tuple:
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    questions = data["questions"]
    passed = True

    for q in questions:
        qid = q["id"]
        if not q["answerable"]:
            assert len(q["gold_chunk_ids"]) == 0, f"{qid}: unanswerable must have empty gold_chunk_ids"
            assert len(q["gold_sections"]) == 0, f"{qid}: unanswerable must have empty gold_sections"
            assert len(q["gold_evidence_snippets"]) == 0, f"{qid}: unanswerable must have empty gold_evidence_snippets"
            continue

        gold_ids = q["gold_chunk_ids"]
        gold_sections = q["gold_sections"]
        snippets = q["gold_evidence_snippets"]

        assert len(gold_ids) > 0, f"{qid}: missing gold_chunk_ids"
        assert len(gold_sections) > 0, f"{qid}: missing gold_sections"
        assert len(snippets) > 0, f"{qid}: missing gold_evidence_snippets"

        combined_text = []
        for gid in gold_ids:
            if gid < 0 or gid >= len(chunks):
                print(f"FAIL: {qid} invalid global_id {gid}")
                passed = False
                continue
            chunk = chunks[gid]
            if not any(sec in gold_sections for sec in chunk.get("sections", [])):
                print(f"FAIL: {qid} chunk {gid} sections {chunk.get('sections')} != {gold_sections}")
                passed = False
            combined_text.append(normalize_markdown_text(chunk["text"]))

        joined = " ".join(combined_text)
        missing = [s for s in snippets if normalize_markdown_text(s) not in joined]
        if missing:
            print(f"FAIL: {qid} snippets {missing} not found in gold chunks {gold_ids}")
            passed = False

    print(f"[Validator] {dataset_path.name}: {'PASS' if passed else 'FAIL'} ({len(questions)} questions)")
    return passed, questions


def run_overlap_audit(splits: dict):
    print("\n=== SPLIT-OVERLAP AUDIT ===")
    names = list(splits.keys())
    all_items = [(n, q) for n in names for q in splits[n]]

    # 1. Exact & Jaccard overlap
    jaccard_hits = []
    for i in range(len(all_items)):
        for j in range(i + 1, len(all_items)):
            n1, q1 = all_items[i]
            n2, q2 = all_items[j]
            sim = jaccard(q1["question"], q2["question"])
            if sim >= 0.45:
                jaccard_hits.append((sim, n1, q1["id"], q1["question"], n2, q2["id"], q2["question"]))

    print(f"Lexical near-duplicates (Jaccard >= 0.45): {len(jaccard_hits)}")
    for hit in jaccard_hits:
        print(f"  [{hit[0]:.2f}] {hit[1]}:{hit[2]} <-> {hit[4]}:{hit[5]} | '{hit[3]}' vs '{hit[6]}'")

    # 2. Gold snippet overlap across splits
    snip_sets = {
        n: set(s.lower() for q in qs for s in q["gold_evidence_snippets"])
        for n, qs in splits.items()
    }
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            shared = snip_sets[names[i]] & snip_sets[names[j]]
            print(f"Shared gold_evidence_snippets ({names[i]} vs {names[j]}): {len(shared)} {sorted(shared) if shared else ''}")

    # 3. Semantic cosine similarity across splits using MiniLM
    retriever = SemanticRetriever()
    texts = [q["question"] for _, q in all_items]
    embs = retriever.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    sim_matrix = np.dot(embs, embs.T)

    sem_hits = []
    for i in range(len(all_items)):
        for j in range(i + 1, len(all_items)):
            n1, q1 = all_items[i]
            n2, q2 = all_items[j]
            if n1 == n2:
                continue
            s = float(sim_matrix[i, j])
            if s >= 0.75:
                sem_hits.append((s, n1, q1["id"], q1["question"], n2, q2["id"], q2["question"]))

    print(f"Cross-split semantic near-duplicates (MiniLM cosine >= 0.75): {len(sem_hits)}")
    for hit in sorted(sem_hits, reverse=True):
        print(f"  [{hit[0]:.3f}] {hit[1]}:{hit[2]} <-> {hit[4]}:{hit[5]} | '{hit[3]}' vs '{hit[6]}'")


def print_statistics(docs: list, chunks: list, splits: dict):
    print("\n=== CORPUS STATISTICS (sample_docs/v2) ===")
    total_words = sum(len(d["text"].split()) for d in docs)
    print(f"Documents: {len(docs)} | Total words: {total_words} | Total chunks (100w, 25 overlap): {len(chunks)}")
    for d in docs:
        d_chunks = [c for c in chunks if c["source"] == d["source"]]
        print(f"  - {d['source']}: {len(d['text'].split())} words, {len(d_chunks)} chunks")

    print("\n=== DATASET QUALITY & BALANCE ===")
    for name, qs in splits.items():
        ans = sum(1 for q in qs if q["answerable"])
        unans = len(qs) - ans
        cats = Counter(q["category"] for q in qs)
        lengths = [len(q["question"].split()) for q in qs]
        print(
            f"  {name}: N={len(qs)} (answerable={ans} [{ans/len(qs)*100:.1f}%], unanswerable={unans} [{unans/len(qs)*100:.1f}%]) "
            f"| categories={dict(cats)} | q_words min/mean/max={min(lengths)}/{np.mean(lengths):.1f}/{max(lengths)}"
        )


def main():
    docs = sorted(load_directory(Path("sample_docs/v2")), key=lambda d: d["source"])
    chunks = process_documents(docs, chunk_size=100, overlap=25)

    split_files = {
        "train_v2": Path("evaluation/v2/train_v2.json"),
        "dev_v2": Path("evaluation/v2/dev_v2.json"),
        "held_out_v2": Path("evaluation/v2/held_out_v2.json"),
    }

    splits = {}
    all_ok = True
    for name, path in split_files.items():
        ok, qs = validate_dataset(path, chunks)
        all_ok = all_ok and ok
        splits[name] = qs

    if not all_ok:
        raise ValueError("V2 gold label validation failed!")

    run_overlap_audit(splits)
    print_statistics(docs, chunks, splits)


if __name__ == "__main__":
    main()

