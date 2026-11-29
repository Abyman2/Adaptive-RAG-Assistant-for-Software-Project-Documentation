"""Knowledge Base Ingestion, Deduplication, Indexing, and Manifest Generator.
Preserves V1/V2 pipelines untouched while validating multi-category KB ingestion:
- Skips registry/manifest metadata files.
- Detects and skips duplicate documents by SHA-256 content hash.
- Chunks safely with src/chunker.py (chunk_size=150, overlap=30) preserving source & section metadata.
- Indexes with both TfidfBaseline and SemanticRetriever (all-MiniLM-L6-v2).
- Writes sample_docs/knowledge_base/KNOWLEDGE_BASE_MANIFEST.md.
"""

import hashlib
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.baseline import TfidfBaseline
from src.ingestion import (
    DEFAULT_CLEANING_PROFILE,
    METADATA_FILES,
    ingest_directory,
)
from src.retriever import SemanticRetriever


def ingest_knowledge_base(
    kb_dir: Path = Path("sample_docs/knowledge_base"),
    chunk_size: int = 150,
    overlap: int = 30,
    profile: str = DEFAULT_CLEANING_PROFILE,
):
    unique_docs, chunks, duplicates = ingest_directory(
        kb_dir=kb_dir,
        profile=profile,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    for d in unique_docs:
        d["sha256"] = d["orig_sha256"]

    tfidf = TfidfBaseline()
    tfidf.index(chunks)

    semantic = SemanticRetriever()
    semantic.index(chunks)

    # Category summary
    cat_stats = defaultdict(lambda: {"docs": 0, "words": 0, "chunks": 0})
    for d in unique_docs:
        cat = Path(d["source"]).parts[0] if len(Path(d["source"]).parts) > 1 else "root"
        cat_stats[cat]["docs"] += 1
        cat_stats[cat]["words"] += len(d["text"].split())
    for c in chunks:
        cat = Path(c["source"]).parts[0] if len(Path(c["source"]).parts) > 1 else "root"
        cat_stats[cat]["chunks"] += 1

    total_words = sum(len(d["text"].split()) for d in unique_docs)
    manifest = [
        "# Knowledge Base Manifest",
        "",
        f"- **Indexed Documents:** {len(unique_docs)}",
        f"- **Duplicates Skipped:** {len(duplicates)}",
        f"- **Total Words:** {total_words:,}",
        f"- **Total Chunks (`chunk_size={chunk_size}`, `overlap={overlap}`):** {len(chunks):,}",
        "",
        "| Category | Documents | Words | Chunks |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for cat in sorted(cat_stats.keys()):
        s = cat_stats[cat]
        manifest.append(f"| `{cat}` | {s['docs']} | {s['words']:,} | {s['chunks']:,} |")

    (kb_dir / "KNOWLEDGE_BASE_MANIFEST.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(f"Indexed {len(unique_docs)} docs ({total_words:,} words, {len(chunks):,} chunks); duplicates={len(duplicates)}")
    return unique_docs, chunks, tfidf, semantic


if __name__ == "__main__":
    ingest_knowledge_base()

