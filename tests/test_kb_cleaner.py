"""Unit Tests for Formalized Knowledge Base Cleaner (src/kb_cleaner.py)."""

import pytest
from src.kb_cleaner import clean_document_for_kb, VALID_CLEANING_PROFILES
from src.chunker import chunk_document


def test_cleans_markdown_metadata_and_links_while_preserving_headings():
    doc = (
        "# OWASP Authentication Cheat Sheet\n\n"
        "> **Source URL:** https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/Auth.md  \n"
        "> **License / Terms:** CC-BY-SA 4.0  \n"
        "> **Fetched:** 2026-11-28T20:35:16Z\n\n"
        "---\n\n"
        "## Authentication Guidelines\n\n"
        "Use **[Argon2id](#argon2id)** and [OWASP Session](https://owasp.org/session) best practices.\n"
    )
    cleaned, meta, stats = clean_document_for_kb(doc)
    assert meta["source_url"].startswith("https://raw.githubusercontent.com")
    assert meta["license"] == "CC-BY-SA 4.0"
    assert "**Source URL:**" not in cleaned
    assert "https://owasp.org/session" not in cleaned
    assert "Argon2id" in cleaned
    assert "OWASP Session" in cleaned
    assert "## Authentication Guidelines" in cleaned
    assert stats["removed_metadata_lines"] == 4

    chunks = chunk_document({"source": "auth.md", "text": cleaned}, chunk_size=100, overlap=20)
    assert "## Authentication Guidelines" in chunks[0]["sections"]


def test_removes_html_navigation_boilerplate():
    doc = (
        "# PostgreSQL Docs: Indexes\n\n"
        "Supported Versions: Current (19) / 18 / 17\n"
        "Unsupported versions: 14 / 13 / 12\n"
        "Prev Up Chapter 11. Indexes Home Next\n\n"
        "## 11.1. Introduction\n"
        "Indexes let the database walk a search tree.\n"
    )
    cleaned, _, stats = clean_document_for_kb(doc)
    assert "Supported Versions:" not in cleaned
    assert "Unsupported versions:" not in cleaned
    assert "Prev Up Chapter" not in cleaned
    assert "Indexes let the database walk a search tree." in cleaned
    assert stats["removed_nav_lines"] == 3


def test_preserves_code_blocks_api_examples_tables_and_lists():
    doc = (
        "# FastAPI API Guide\n\n"
        "## Endpoints\n"
        "- `GET /api/v1/items`: List items\n"
        "- `POST /api/v1/items`: Create item\n\n"
        "| Field | Type |\n"
        "| :--- | :--- |\n"
        "| `id` | `int` |\n\n"
        "```python\n"
        "@app.get('/items/{item_id}')\n"
        "def read_item(item_id: int):\n"
        "    return {'item_id': item_id}\n"
        "```\n"
    )
    cleaned, _, _ = clean_document_for_kb(doc)
    assert "GET /api/v1/items" in cleaned
    assert "| Field | Type |" in cleaned
    assert "@app.get('/items/{item_id}')" in cleaned
    assert "```python" in cleaned


def test_cleaning_profiles_original_boilerplate_only_and_full_cleaning():
    doc = (
        "# API Reference\n\n"
        "> **Source URL:** https://example.com/api  \n"
        "> **License / Terms:** MIT  \n"
        "> **Fetched:** 2026-11-28T20:00:00Z\n\n"
        "---\n\n"
        "Skip to main content\n\n"
        "## Authentication\n"
        "Use **`Authorization: Bearer`** with [OAuth2 Guide](https://example.com/oauth2).\n\n"
        "| Param | Type |\n"
        "| :--- | :--- |\n"
        "| `token` | `str` |\n\n"
        "```python\n"
        "headers = {'Authorization': 'Bearer xyz'}\n"
        "```\n"
    )
    assert set(VALID_CLEANING_PROFILES) == {"original", "boilerplate_only", "full_cleaning"}

    # 1. original: untouched text, provenance still extracted
    orig_out, orig_meta, orig_stats = clean_document_for_kb(doc, profile="original")
    assert orig_out == doc
    assert orig_meta["source_url"] == "https://example.com/api"
    assert orig_stats["removed_metadata_lines"] == 0
    assert orig_stats["removed_nav_lines"] == 0

    # 2. boilerplate_only: removes fetch headers & nav boilerplate, preserves Markdown links/backticks/bold
    bp_out, bp_meta, bp_stats = clean_document_for_kb(doc, profile="boilerplate_only")
    assert bp_meta["license"] == "MIT"
    assert "**Source URL:**" not in bp_out
    assert "Skip to main content" not in bp_out
    assert "[OAuth2 Guide](https://example.com/oauth2)" in bp_out
    assert "**`Authorization: Bearer`**" in bp_out
    assert "| `token` | `str` |" in bp_out
    assert "headers = {'Authorization': 'Bearer xyz'}" in bp_out
    assert bp_stats["removed_metadata_lines"] == 4
    assert bp_stats["removed_nav_lines"] == 1

    # 3. full_cleaning: strips link URLs and ** / ` outside fenced code blocks
    full_out, _, full_stats = clean_document_for_kb(doc, profile="full_cleaning")
    assert "**Source URL:**" not in full_out
    assert "Skip to main content" not in full_out
    assert "https://example.com/oauth2" not in full_out
    assert "OAuth2 Guide" in full_out
    assert "Authorization: Bearer" in full_out
    assert "`Authorization: Bearer`" not in full_out
    assert "headers = {'Authorization': 'Bearer xyz'}" in full_out
    assert full_stats["removed_metadata_lines"] == 4

    with pytest.raises(ValueError):
        clean_document_for_kb(doc, profile="unknown_profile")


