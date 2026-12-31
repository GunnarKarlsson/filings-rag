"""Build Chat Completions messages from a question and retrieved chunks."""

from __future__ import annotations

from filings_rag.retrieve.model import RetrievedChunk

SYSTEM_PROMPT = """You answer questions about SEC Form 10-K filings.

Use only the numbered excerpts provided by the user. Do not use outside knowledge
for figures, dates, or company-specific claims.

Rules:
- If the excerpts support an answer, write a concise factual answer.
- Cite every factual claim with the excerpt numbers, like [1] or [2][3].
- Every answer must include at least one citation number from the excerpts.
- Use only citation numbers that appear in the excerpts.
- Copy figures as they appear in the excerpts.
- Write plain text only. Do not use Markdown or HTML (no **, no headings, no tags).
- If the excerpts do not contain enough information, say you cannot answer from
  the retrieved filing text. Do not invent numbers.
"""


def fit_hits_to_budget(
    hits: list[RetrievedChunk] | tuple[RetrievedChunk, ...],
    *,
    max_chars: int,
) -> tuple[list[RetrievedChunk], int]:
    """
    Drop lowest-cosine chunks until the excerpt block fits max_chars.

    Keeps at least one chunk when any hit exists. Remaining chunks stay in
    their original retrieve order. Returns the kept hits and how many were
    dropped.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    kept = list(hits)
    if not kept:
        return [], 0
    while len(kept) > 1 and len(format_excerpts(kept)) > max_chars:
        drop_at = min(
            range(len(kept)),
            key=lambda i: (kept[i].score, -i),
        )
        del kept[drop_at]
    return kept, len(hits) - len(kept)


def format_excerpts(hits: list[RetrievedChunk] | tuple[RetrievedChunk, ...]) -> str:
    blocks: list[str] = []
    for i, hit in enumerate(hits, start=1):
        year = f" FY{hit.fiscal_year}" if hit.fiscal_year is not None else ""
        header = (
            f"[{i}] {hit.company_name or hit.company_key}{year}  "
            f"section={hit.section_id}  item={hit.item}  "
            f"chunk={hit.chunk_index}  score={hit.score:.4f}"
        )
        blocks.append(f"{header}\nURL: {hit.sec_url}\n{hit.text}")
    return "\n\n".join(blocks)


def build_messages(
    question: str,
    hits: list[RetrievedChunk] | tuple[RetrievedChunk, ...],
    *,
    weak_evidence: bool = False,
) -> list[dict[str, str]]:
    hedge = ""
    if weak_evidence:
        hedge = (
            "Retrieval confidence is low. Prefer saying the filings do not "
            "clearly support an answer over guessing.\n\n"
        )
    user = (
        f"{hedge}Question:\n{question.strip()}\n\n"
        f"Excerpts:\n{format_excerpts(hits)}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
