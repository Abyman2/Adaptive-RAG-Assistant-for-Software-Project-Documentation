"""Build Versioned Cleaned Knowledge Base (sample_docs/knowledge_base_v2_cleaned/).
Preserves sample_docs/knowledge_base/ untouched.
Records provenance metadata, SHA-256 hashes, word/chunk counts, and transformation logs.
"""

import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.document_loader import load_directory
from src.chunker import process_documents
from src.kb_cleaner import clean_document_for_kb

ORIG_KB = Path("sample_docs/knowledge_base")
CLEAN_KB = Path("sample_docs/knowledge_base_v2_cleaned")
METADATA_FILES = {"SOURCE_REGISTRY.md", "INGESTION_LOG.md", "KNOWLEDGE_BASE_MANIFEST.md"}


def build_cleaned_kb(chunk_size: int = 150, overlap: int = 30):
    CLEAN_KB.mkdir(parents=True, exist_ok=True)
    raw_docs = sorted(
        [d for d in load_directory(ORIG_KB) if Path(d["source"]).name not in METADATA_FILES],
        key=lambda d: d["source"],
    )

    orig_chunks = process_documents(raw_docs, chunk_size=chunk_size, overlap=overlap)
    cleaned_docs = []
    transform_log = []

    for doc in raw_docs:
        src_rel = doc["source"]
        orig_text = doc["text"]
        cleaned_text, meta, stats = clean_document_for_kb(orig_text)

        dest = CLEAN_KB / src_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(cleaned_text + "\n", encoding="utf-8")

        cleaned_docs.append({"source": src_rel, "text": cleaned_text})
        transform_log.append({
            "source": src_rel,
            "title": meta["title"],
            "source_url": meta["source_url"],
            "license": meta["license"],
            "fetched_at": meta["fetched_at"],
            "orig_sha256": hashlib.sha256(orig_text.encode("utf-8")).hexdigest(),
            "cleaned_sha256": hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest(),
            **stats,
        })

    clean_chunks = process_documents(cleaned_docs, chunk_size=chunk_size, overlap=overlap)

    cat_stats = defaultdict(lambda: {"docs": 0, "orig_words": 0, "clean_words": 0, "orig_chunks": 0, "clean_chunks": 0})
    for row in transform_log:
        cat = Path(row["source"]).parts[0]
        cat_stats[cat]["docs"] += 1
        cat_stats[cat]["orig_words"] += row["orig_words"]
        cat_stats[cat]["clean_words"] += row["cleaned_words"]
    for c in orig_chunks:
        cat_stats[Path(c["source"]).parts[0]]["orig_chunks"] += 1
    for c in clean_chunks:
        cat_stats[Path(c["source"]).parts[0]]["clean_chunks"] += 1

    total_orig_words = sum(r["orig_words"] for r in transform_log)
    total_clean_words = sum(r["cleaned_words"] for r in transform_log)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest_lines = [
        "# Knowledge Base V2 (Cleaned) Manifest",
        "",
        f"- **Created (UTC):** {now}",
        f"- **Documents:** {len(cleaned_docs)} (vs. {len(raw_docs)} original)",
        f"- **Words:** {total_clean_words:,} (vs. {total_orig_words:,} original; removed {total_orig_words - total_clean_words:,} boilerplate/link tokens)",
        f"- **Chunks (`chunk_size={chunk_size}`, `overlap={overlap}`):** {len(clean_chunks):,} (vs. {len(orig_chunks):,} original)",
        "",
        "| Category | Docs | Orig Words | Clean Words | Orig Chunks | Clean Chunks |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cat in sorted(cat_stats.keys()):
        s = cat_stats[cat]
        manifest_lines.append(
            f"| `{cat}` | {s['docs']} | {s['orig_words']:,} | {s['clean_words']:,} | {s['orig_chunks']} | {s['clean_chunks']} |"
        )

    (CLEAN_KB / "KNOWLEDGE_BASE_V2_MANIFEST.md").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    (CLEAN_KB / "transformation_log.json").write_text(
        json.dumps({"created_utc": now, "chunk_size": chunk_size, "overlap": overlap, "documents": transform_log}, indent=2),
        encoding="utf-8",
    )
    print(f"Built cleaned KB v2: {len(cleaned_docs)} docs, {total_clean_words:,} words ({total_orig_words:,} orig), {len(clean_chunks):,} chunks ({len(orig_chunks):,} orig)")


if __name__ == "__main__":
    build_cleaned_kb()

