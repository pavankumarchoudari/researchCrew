"""Citation helpers.

LLMs often write citations with look-alike characters, e.g. [Q1‑S1] with a
non-breaking hyphen (U+2011), [Q1–S1] with an en dash, or [Q1-S1, Q2-S3] as a list.
Everything is normalised to the canonical form [Q1-S1][Q2-S3] before any checks.
"""

from __future__ import annotations

import re

DASHES = "‐‑‒–—―−﹣－"   # hyphen look-alikes
_DASH = f"[-{DASHES}]"
_ID = rf"Q\s*(\d+)\s*{_DASH}\s*S\s*(\d+)"
_ID_RE = re.compile(_ID, re.IGNORECASE)
_GROUP_RE = re.compile(rf"\[\s*{_ID}(?:\s*[,;]\s*{_ID})*\s*\]", re.IGNORECASE)

CITATION = re.compile(r"\[(Q\d+-S\d+)\]")


def normalize_citations(text: str) -> str:
    """[Q1‑S1] -> [Q1-S1];  [Q1-S1, Q2–S3] -> [Q1-S1][Q2-S3]."""

    def fix_group(match: re.Match) -> str:
        return "".join(f"[Q{q}-S{s}]" for q, s in _ID_RE.findall(match.group(0)))

    return _GROUP_RE.sub(fix_group, text)


def find_citations(text: str) -> list[str]:
    return CITATION.findall(normalize_citations(text))


def normalize_id(source_id: str) -> str:
    m = _ID_RE.fullmatch(source_id.strip().strip("[]"))
    return f"Q{m.group(1)}-S{m.group(2)}" if m else source_id.strip()
