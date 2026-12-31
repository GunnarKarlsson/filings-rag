"""Match a question to blueprint sections using the checklist template."""

from __future__ import annotations

import re
from functools import lru_cache

from filings_rag.blueprint.io import load_blueprint
from filings_rag.blueprint.model import Blueprint, SectionSpec
from filings_rag.config import BLUEPRINT_PATH
from filings_rag.parse.tables import FINGERPRINTS
from filings_rag.retrieve.model import RetrievedChunk

# Question words that name income-statement lines under another label.
_QUERY_MAP: dict[str, tuple[str, ...]] = {
    "profit": ("net income", "gross profit"),
    "profits": ("net income", "gross profit"),
    "earnings": ("net income", "net earnings"),
    "lose money": ("net income", "net loss"),
    "loses money": ("net income", "net loss"),
    "lost money": ("net income", "net loss"),
    "losing money": ("net income", "net loss"),
}

_STOP = frozenset(
    {
        "the",
        "and",
        "for",
        "item",
        "data",
        "other",
        "consolidated",
        "statements",
        "statement",
        "supplementary",
        "financial",
    }
)


@lru_cache(maxsize=1)
def _blueprint() -> Blueprint:
    return load_blueprint(BLUEPRINT_PATH)


def _singular(phrase: str) -> str | None:
    if phrase.endswith("s") and not phrase.endswith("ss") and len(phrase) > 4:
        return phrase[:-1]
    return None


def _phrases_for(section: SectionSpec) -> tuple[str, ...]:
    phrases: list[str] = [section.title, *section.aliases_seen]
    ident = section.id.replace("_", " ")
    phrases.append(ident)
    if section.id.startswith("fs_"):
        phrases.append(section.id[3:].replace("_", " "))
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in phrases:
        phrase = " ".join(raw.lower().replace("'", " ").replace("’", " ").split())
        variants = [phrase]
        shorter = _singular(phrase)
        if shorter is not None:
            variants.append(shorter)
        for item in variants:
            if not item or item in seen or item in _STOP:
                continue
            seen.add(item)
            cleaned.append(item)
    cleaned.sort(key=len, reverse=True)
    return tuple(cleaned)


def _phrase_in_query(phrase: str, query: str) -> bool:
    if " " in phrase:
        return phrase in query
    if phrase in _STOP or len(phrase) < 4:
        return False
    return re.search(r"\b" + re.escape(phrase) + r"\b", query) is not None


def _fingerprint_in_query(section_id: str, query: str) -> bool:
    fingerprint = FINGERPRINTS.get(section_id)
    if fingerprint is None:
        return False
    return any(pattern.search(query) for pattern in fingerprint.require_all)


def _mapped_in_query(phrase: str, text: str) -> bool:
    if " " in phrase:
        return phrase in text
    return re.search(r"\b" + re.escape(phrase) + r"\b", text) is not None


def _expand_query(text: str) -> str:
    extra: list[str] = []
    for phrase, mapped in _QUERY_MAP.items():
        if _mapped_in_query(phrase, text):
            extra.extend(mapped)
    if not extra:
        return text
    return text + " " + " ".join(extra)


def match_blueprint_sections(
    query: str,
    *,
    blueprint: Blueprint | None = None,
) -> tuple[str, ...]:
    """
    Return blueprint section ids whose template text appears in the question.

    Matching uses section ids, titles, aliases, and the parse fingerprints
    that identify statement tables. General retrieve still runs separately.
    """
    text = _expand_query(" ".join(query.lower().split()))
    if not text:
        return ()
    spec = blueprint if blueprint is not None else _blueprint()
    matched: list[str] = []
    for section in spec.sections:
        if _fingerprint_in_query(section.id, text) or any(
            _phrase_in_query(phrase, text) for phrase in _phrases_for(section)
        ):
            matched.append(section.id)
    return tuple(matched)


def merge_blueprint_and_general(
    blueprint_hits: list[RetrievedChunk],
    general_hits: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    """Keep blueprint chunks first, then general retrieve chunks."""
    seen: set[str] = set()
    out: list[RetrievedChunk] = []
    for hit in [*blueprint_hits, *general_hits]:
        if hit.chunk_id in seen:
            continue
        seen.add(hit.chunk_id)
        out.append(hit)
    return out
