"""Turn a model answer into plain terminal text."""

from __future__ import annotations

import html
import re

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+")
_MD_ITALIC_RE = re.compile(r"(?<!\w)\*([^*\n]+)\*(?!\w)")
_MD_CODE_FENCE_RE = re.compile(r"```[\w-]*\n?")


def to_plain_text(text: str) -> str:
    """Strip HTML tags and common Markdown markers. Keep citation ids like [1]."""
    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub("", cleaned)
    cleaned = _MD_CODE_FENCE_RE.sub("", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    cleaned = _MD_ITALIC_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()
