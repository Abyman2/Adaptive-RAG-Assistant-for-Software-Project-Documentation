"""Formalized Knowledge Base Context & Document Cleaner (Stages 9–10).
Supports three independently configurable cleaning profiles:
- original: No additional cleaning; preserves raw document text.
- boilerplate_only: Removes metadata fetch headers and HTML navigation boilerplate
  while preserving Markdown structure, headings, tables, lists, inline code,
  and meaningful links.
- full_cleaning: Stage 9 behavior; additionally strips Markdown link URLs
  (keeping labels) and bold/inline-code markers outside fenced code blocks.
"""

import re
from typing import Tuple, Dict, List

VALID_CLEANING_PROFILES = ("original", "boilerplate_only", "full_cleaning")

NAV_BOILERPLATE_SUBSTRINGS = (
    "Skip to main content",
    "Suggested Searches",
    "Reading mode Table of contents",
    "View PDF HTML",
    "Prev Up Chapter",
    "Unsupported versions:",
    "Supported Versions:",
    "Submit correction",
)


def extract_provenance_metadata(text: str) -> Dict[str, str]:
    """Extract title, Source URL, License, and Fetched timestamp from header lines."""
    meta = {"title": "", "source_url": "", "license": "", "fetched_at": ""}
    for line in text.splitlines()[:15]:
        s = line.strip()
        if s.startswith("# ") and not meta["title"]:
            meta["title"] = s[2:].strip()
        elif "**Source URL:**" in s:
            meta["source_url"] = s.split("**Source URL:**", 1)[1].strip()
        elif "**License / Terms:**" in s:
            meta["license"] = s.split("**License / Terms:**", 1)[1].strip()
        elif "**Fetched:**" in s:
            meta["fetched_at"] = s.split("**Fetched:**", 1)[1].strip()
    return meta


def clean_document_for_kb(
    text: str, profile: str = "full_cleaning"
) -> Tuple[str, Dict[str, str], Dict[str, int]]:
    """Clean a knowledge base document under the specified profile.

    Args:
        text: Raw document text.
        profile: One of 'original', 'boilerplate_only', or 'full_cleaning'.

    Returns:
        (cleaned_text, provenance_metadata, stats_dict)
    """
    if profile not in VALID_CLEANING_PROFILES:
        raise ValueError(
            f"Unknown cleaning profile {profile!r}; expected one of {VALID_CLEANING_PROFILES}"
        )

    meta = extract_provenance_metadata(text)
    orig_words = len(text.split())

    if profile == "original":
        return text, meta, {
            "removed_metadata_lines": 0,
            "removed_nav_lines": 0,
            "orig_words": orig_words,
            "cleaned_words": orig_words,
        }

    cleaned_lines: List[str] = []
    in_code_block = False
    removed_metadata_lines = 0
    removed_nav_lines = 0

    for raw_line in text.splitlines():
        stripped = raw_line.strip()

        # Track fenced code blocks and preserve them verbatim
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            cleaned_lines.append(raw_line)
            continue

        if in_code_block:
            cleaned_lines.append(raw_line)
            continue

        # Remove top-level fetch metadata blockquotes and horizontal dividers
        if (
            stripped.startswith("> **Source URL:**")
            or stripped.startswith("> **License / Terms:**")
            or stripped.startswith("> **Fetched:**")
            or stripped == "---"
        ):
            removed_metadata_lines += 1
            continue

        # Remove HTML navigation / boilerplate lines
        if any(nav in stripped for nav in NAV_BOILERPLATE_SUBSTRINGS):
            removed_nav_lines += 1
            continue

        if profile == "boilerplate_only":
            cleaned_lines.append(raw_line)
        else:
            # full_cleaning: Replace Markdown links [label](url) -> label and strip ** / `
            line_clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw_line)
            line_clean = line_clean.replace("**", "").replace("`", "")
            cleaned_lines.append(line_clean)

    cleaned_text = "\n".join(cleaned_lines)
    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text).strip()

    stats = {
        "removed_metadata_lines": removed_metadata_lines,
        "removed_nav_lines": removed_nav_lines,
        "orig_words": orig_words,
        "cleaned_words": len(cleaned_text.split()),
    }
    return cleaned_text, meta, stats

