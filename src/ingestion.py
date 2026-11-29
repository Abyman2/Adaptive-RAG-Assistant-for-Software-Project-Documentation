"""Unified Knowledge Base Ingestion Pipeline (Stage 11).

Integrates configurable document cleaning profiles (default: 'boilerplate_only'),
SHA-256 content deduplication, provenance metadata preservation, deterministic
document IDs, and section-aware chunking without modifying original source files.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from src.chunker import process_documents
from src.document_loader import load_directory, load_document
from src.kb_cleaner import VALID_CLEANING_PROFILES, clean_document_for_kb

DEFAULT_CLEANING_PROFILE = "boilerplate_only"
DEFAULT_CHUNK_SIZE = 150
DEFAULT_OVERLAP = 30
DEFAULT_KB_DIR = Path("sample_docs/knowledge_base")

METADATA_FILES = {
    "SOURCE_REGISTRY.md",
    "INGESTION_LOG.md",
    "KNOWLEDGE_BASE_MANIFEST.md",
    "KNOWLEDGE_BASE_V2_MANIFEST.md",
    "transformation_log.json",
}


def ingest_documents(
    raw_docs: Iterable[dict],
    profile: str = DEFAULT_CLEANING_PROFILE,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    existing_hashes: Optional[Set[str]] = None,
    start_doc_id: int = 0,
) -> Tuple[List[dict], List[dict], List[Tuple[str, str]]]:
    """Clean, deduplicate, and chunk raw documents using the selected profile.

    Args:
        raw_docs: Iterable of {"source": str, "text": str} dicts.
        profile: Cleaning profile ('original', 'boilerplate_only', 'full_cleaning').
        chunk_size: Target words per chunk.
        overlap: Overlap words between adjacent chunks.
        existing_hashes: Optional set of already-ingested raw SHA-256 hashes to
            prevent duplicate chunks on incremental or repeated ingestion.
        start_doc_id: Starting integer doc_id for newly ingested documents.

    Returns:
        (ingested_docs, chunks, skipped_duplicates)
    """
    if profile not in VALID_CLEANING_PROFILES:
        raise ValueError(
            f"Unknown cleaning profile {profile!r}; expected one of {VALID_CLEANING_PROFILES}"
        )

    filtered = sorted(
        [
            d for d in raw_docs
            if Path(d.get("source", "")).name not in METADATA_FILES
        ],
        key=lambda d: str(d.get("source", "")).replace("\\", "/"),
    )

    seen_hashes: Dict[str, str] = {h: "<existing>" for h in (existing_hashes or set())}
    ingested_docs: List[dict] = []
    duplicates: List[Tuple[str, str]] = []
    doc_counter = start_doc_id

    for doc in filtered:
        src = str(doc["source"]).replace("\\", "/")
        raw_text = doc["text"]
        orig_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        if orig_sha in seen_hashes:
            duplicates.append((src, seen_hashes[orig_sha]))
            continue

        seen_hashes[orig_sha] = src
        cleaned_text, meta, stats = clean_document_for_kb(raw_text, profile=profile)
        cleaned_sha = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()

        ingested_docs.append({
            "doc_id": doc_counter,
            "source": src,
            "text": cleaned_text,
            "title": meta.get("title", ""),
            "source_url": meta.get("source_url", ""),
            "license": meta.get("license", ""),
            "fetched_at": meta.get("fetched_at", ""),
            "cleaning_profile": profile,
            "orig_sha256": orig_sha,
            "cleaned_sha256": cleaned_sha,
            "cleaning_stats": stats,
        })
        doc_counter += 1

    chunks = process_documents(ingested_docs, chunk_size=chunk_size, overlap=overlap)
    doc_by_source = {d["source"]: d for d in ingested_docs}
    for idx, chunk in enumerate(chunks):
        src = str(chunk.get("source", "")).replace("\\", "/")
        chunk["source"] = src
        chunk["global_id"] = idx
        parent = doc_by_source.get(src)
        if parent:
            chunk["doc_id"] = parent["doc_id"]
            chunk["source_url"] = parent["source_url"]
            chunk["cleaning_profile"] = profile
            chunk["orig_sha256"] = parent["orig_sha256"]

    return ingested_docs, chunks, duplicates


def ingest_directory(
    kb_dir: Path | str = DEFAULT_KB_DIR,
    profile: str = DEFAULT_CLEANING_PROFILE,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    existing_hashes: Optional[Set[str]] = None,
    start_doc_id: int = 0,
) -> Tuple[List[dict], List[dict], List[Tuple[str, str]]]:
    """Load, clean, deduplicate, and chunk all supported files in a directory."""
    raw_docs = load_directory(kb_dir)
    return ingest_documents(
        raw_docs,
        profile=profile,
        chunk_size=chunk_size,
        overlap=overlap,
        existing_hashes=existing_hashes,
        start_doc_id=start_doc_id,
    )


def ingest_single_file(
    file_path: Path | str,
    base_dir: Optional[Path | str] = None,
    profile: str = DEFAULT_CLEANING_PROFILE,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    existing_hashes: Optional[Set[str]] = None,
    start_doc_id: int = 0,
) -> Tuple[List[dict], List[dict], List[Tuple[str, str]]]:
    """Load, clean, deduplicate, and chunk a single file."""
    doc = load_document(file_path, base_dir=base_dir)
    return ingest_documents(
        [doc],
        profile=profile,
        chunk_size=chunk_size,
        overlap=overlap,
        existing_hashes=existing_hashes,
        start_doc_id=start_doc_id,
    )

