"""BM25-only text normalization and FTS5 query building."""

from __future__ import annotations

import re

# FTS5's default tokenizer splits on every punctuation mark, and an unquoted
# comma, "$" or "%" in a MATCH string is a syntax error. Figures keep their
# separators here so a query can send each one as a single quoted phrase.
_TOKEN_RE = re.compile(
    r"[0-9]{1,3}(?:,[0-9]{3})+(?![0-9])(?:\.[0-9]+)?"  # 132,175
    r"|[0-9]+\.[0-9]+"  # 1.79
    r"|[^\W_]+"  # plain word or number
)
_POSSESSIVE_RE = re.compile(r"['’]s\b")

# Question filler that adds noise to an OR query. Dropped from queries only.
_STOPWORDS = frozenset(
    """
    a about an and are as at be by did do does for from had has have how
    in is its of on or that the this to was were what when where which who with
    """.split()
)


def _tokens(text: str) -> list[str]:
    lowered = _POSSESSIVE_RE.sub("", text.lower())
    return _TOKEN_RE.findall(lowered)


def normalize_lexical_text(text: str) -> str:
    """Lowercase text and drop punctuation, keeping figures such as 132,175 whole."""
    return " ".join(_tokens(text))


def fts_match_query(question: str) -> str:
    """
    Build a safe FTS5 MATCH string from a user question.

    Every term is quoted, so FTS5 operators in the question are inert. Terms
    are joined with OR because a natural-language question rarely has all of
    its words in one chunk; bm25() ranks chunks that match more terms higher.

    Returns "" when nothing searchable is left. FTS5 rejects an empty MATCH
    string, so callers must skip the search in that case.
    """
    terms = list(dict.fromkeys(_tokens(question)))
    kept = [term for term in terms if term not in _STOPWORDS] or terms
    return " OR ".join(f'"{term}"' for term in kept)
