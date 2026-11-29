"""Automated Tests for Stage 11 Production Ingestion, Deduplication, and SE Tasks."""

import json
from pathlib import Path

from src.ingestion import (
    DEFAULT_CLEANING_PROFILE,
    ingest_directory,
    ingest_documents,
    ingest_single_file,
)


def test_default_profile_is_boilerplate_only_and_preserves_original_files(tmp_path):
    sample_file = tmp_path / "api_doc.md"
    raw_content = (
        "# API Guide\n\n"
        "> **Source URL:** https://example.com/api  \n"
        "> **License / Terms:** MIT  \n"
        "> **Fetched:** 2026-11-28T20:00:00Z\n\n"
        "---\n\n"
        "Skip to main content\n\n"
        "## Auth\n"
        "Use `Bearer` tokens per [OAuth2](https://example.com/oauth2).\n"
    )
    sample_file.write_text(raw_content, encoding="utf-8")

    assert DEFAULT_CLEANING_PROFILE == "boilerplate_only"

    docs, chunks, dupes = ingest_directory(tmp_path)
    assert len(docs) == 1
    assert len(dupes) == 0
    assert docs[0]["cleaning_profile"] == "boilerplate_only"
    assert docs[0]["source_url"] == "https://example.com/api"
    assert docs[0]["doc_id"] == 0
    assert "**Source URL:**" not in docs[0]["text"]
    assert "Skip to main content" not in docs[0]["text"]
    assert "`Bearer`" in docs[0]["text"]
    assert "[OAuth2](https://example.com/oauth2)" in docs[0]["text"]

    # Chunk preserves doc_id, provenance, sections, and traceable source
    assert len(chunks) >= 1
    assert chunks[0]["source"] == "api_doc.md"
    assert chunks[0]["doc_id"] == 0
    assert "## Auth" in chunks[0]["sections"]

    # Original file on disk must remain untouched
    assert sample_file.read_text(encoding="utf-8") == raw_content


def test_reingestion_deduplication_and_all_profiles(tmp_path):
    f1 = tmp_path / "doc1.md"
    f1.write_text("# Title\n\nUse `GET /items`.\n", encoding="utf-8")

    docs1, chunks1, _ = ingest_single_file(f1, base_dir=tmp_path, profile="boilerplate_only")
    existing_hashes = {d["orig_sha256"] for d in docs1}

    # Re-ingesting the same file with existing_hashes produces 0 new docs/chunks
    docs2, chunks2, dupes2 = ingest_single_file(
        f1,
        base_dir=tmp_path,
        profile="boilerplate_only",
        existing_hashes=existing_hashes,
        start_doc_id=len(docs1),
    )
    assert len(docs2) == 0
    assert len(chunks2) == 0
    assert len(dupes2) == 1

    # Verify original and full_cleaning profiles remain selectable
    raw = [{"source": "doc1.md", "text": "# Title\n\n> **Source URL:** https://x\n\nUse `GET`.\n"}]
    d_orig, _, _ = ingest_documents(raw, profile="original")
    d_full, _, _ = ingest_documents(raw, profile="full_cleaning")
    assert "> **Source URL:**" in d_orig[0]["text"]
    assert "> **Source URL:**" not in d_full[0]["text"]
    assert "`GET`" not in d_full[0]["text"]


def test_se_tasks_suite_schema_completeness():
    tasks_path = Path("evaluation/software_engineering_tasks/se_tasks.json")
    data = json.loads(tasks_path.read_text(encoding="utf-8"))
    tasks = data["tasks"]
    assert len(tasks) == 10
    expected_types = {
        "explain_concept",
        "generate_api_spec",
        "missing_srs_requirements",
        "compare_architectures",
        "explain_unfamiliar_project",
        "identify_contradictions",
        "summarize_document",
        "multi_source_qa",
        "identify_unsupported_assumptions",
        "abstain_missing_docs",
    }
    assert {t["task_type"] for t in tasks} == expected_types
    for t in tasks:
        assert t["input_query"]
        assert t["expected_criteria"]
        assert t["success_criteria"]
        assert t["failure_criteria"]

