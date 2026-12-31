# Filings-RAG

Local Q&A over real SEC **10-K** HTML filings. The command-line tool downloads the corpus, builds a section checklist, cuts sections out of the HTML, splits them into chunks, stores chunks in SQLite, embeds them into a local **Qdrant** vector store on disk, retrieves matching chunks, and enable the user to **asks** questions with Chat Completions and citations.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- Python 3.12 (see `.python-version`)

## Quick start

From the project root, install once with `uv sync`. Then:

1. To add a company to the dataset, add its EDGAR URL to [`companies/companies_list.yaml`](companies/companies_list.yaml). Use the same mapping shape as the existing entries: a folder-safe `key` and the primary 10-K `.htm` `url`.

```yaml
companies:
  - key: nvidia
    url: https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm
```

2. Download the 10-K into `data/10k/` by running `uv run python scripts/download_10k.py`.
3. Ingest the 10-K by running `uv run filings-rag ingest`. First full ingest downloads the embedding model into `data/indexes/models/` and can take a few minutes.
4. Query about a company with `uv run filings-rag ask "What net income did Apple report in its 10-K filed in 2026?"`. For `ask`, put Chat Completions settings in a gitignored `.env` (see [`.env.example`](.env.example)):

```bash
CHAT_COMPLETIONS_API_KEY=...
CHAT_COMPLETIONS_API_URL=...
CHAT_COMPLETIONS_MODEL=...
```

To hide Hugging Face / PyTorch load messages and show a one-line spinner while `ingest`, `retrieve`, or `ask` runs, set `LOG_QUIET=true`.

### Pipeline commands

| Command | What it does |
| --- | --- |
| `uv run python scripts/download_10k.py` | One-shot download of the 10-K HTML corpus into `data/10k/`. |
| `uv run filings-rag status` | Show corpus, SQLite catalog, BM25 index, and Qdrant status. |
| `uv run filings-rag blueprint --companies nvidia,apple,microsoft` | Optional rebuild of [`data/blueprint/10k_sections.yaml`](data/blueprint/10k_sections.yaml). The committed checklist is enough to continue. |
| `uv run filings-rag parse --company nvidia --section fs_income --rows 10` | Preview one parsed section from a local filing. |
| `uv run filings-rag ingest` | Parse, chunk, write SQLite and the BM25 index, and embed into on-disk Qdrant. |
| `uv run filings-rag ingest --company nvidia` | Same ingest path for one company. |
| `uv run filings-rag ingest --skip-embed` | Parse and chunk into SQLite and the BM25 index only. |
| `uv run filings-rag clear-db` | Delete the SQLite catalog and on-disk Qdrant data. Does not delete `data/10k/`. |
| `uv run pytest -q` | Run the test suite against the local filings. |

### Query commands

Run these after ingest has written vectors.

| Command | What it does |
| --- | --- |
| `uv run filings-rag retrieve "net income" --company apple --top-k 5` | Hybrid search: vector search and BM25 keyword search, merged by rank. Matching blueprint sections are included too. No LLM. |
| `uv run filings-rag retrieve "data center revenue" --company nvidia` | Same hybrid search with the default top-k. |
| `uv run filings-rag ask "What net income did Apple report in its 10-K filed in 2026?"` | Retrieve locally, then answer with Chat Completions and citations. |
| `uv run filings-rag ask -i` | Ask questions in a loop until a blank line or quit. |
| `uv run filings-rag eval --retrieve-only` | Score the golden set on retrieval only. |
| `uv run filings-rag eval` | Score retrieval, answer figures, citations, and refusals. |

`--company` accepts a folder key (`apple`), a display-ish name (`Apple`), or a short alias (`aapl`, `msft`, `google`). If an `ask` question names one company, search is filtered to that company. Missing Chat Completions settings block only `ask` and full `eval`; `ingest` and `retrieve` stay local.

`eval` reads [`data/eval/golden.jsonl`](data/eval/golden.jsonl). Each row is a question grounded in a real local 10-K, with the company key and phrases that should appear in retrieved chunks. The set samples both the original issuers and later additions, mixing income-statement, balance-sheet, and cash-flow figures with narrative MD&A and risk-factor questions. It also includes cross-company comparisons and questions that should be refused because the answer is not in the 10-Ks.

## What the pipeline does

For each local `10k.htm`:

1. **Parse** — cut the HTML into **sections** using the blueprint checklist (Item 1, Item 7, income statement, …). Each section is plain text; statement sections are the table turned into readable rows.
2. **Chunk** — split **each section** into one or more overlapping text **chunks** (~2400 characters, ~300 overlap). A short section is often one chunk; a long one (Risk Factors) becomes many.
3. **Catalog** — store those chunks in SQLite (`data/indexes/catalog.sqlite`).
4. **Embed** — turn each chunk into a local vector (`BAAI/bge-small-en-v1.5`, 384 dims) inside this project’s venv, and store vectors under `data/indexes/qdrant/`. Model weights cache under `data/indexes/models/`. “CPU” in logs means the laptop CPU runs the model in-process — not a remote service.
5. **Retrieve** — run vector search in Qdrant and BM25 keyword search in SQLite, then merge the two rankings and return the top matching chunks. If the question matches a blueprint section, those section chunks are included as well. Every returned score is the chunk's cosine similarity to the query.
6. **Ask** — send the question plus those numbered excerpts to Chat Completions. Keep only citation ids that point at retrieved chunks. If retrieval is weak or the model cites nothing from that set, return a short hedge instead of an ungrounded answer. The excerpt block is capped at 160,000 characters.
7. **Eval** — run the golden questions, score whether retrieve found the expected filing evidence, whether `ask` returned citations and the expected figures, and whether out-of-scope questions were refused.

Layout after download:

```text
data/10k/{company_key}/{accession}/10k.htm
data/10k/{company_key}/{accession}/meta.json
```

See [`data/NOTICE`](data/NOTICE) for SEC/EDGAR notes. Tests use this real HTML (no synthetic fixtures).

## Section blueprint

The blueprint is a checklist of what a 10-K should contain: each SEC Item plus named financial statements (income, balance sheet, cash flows, …), with the text patterns used to find those headings.

```bash
uv run filings-rag blueprint --companies nvidia,apple,microsoft
```

## Parse details

`parse` uses the checklist to cut filing content out of HTML:

1. **SEC Item sections** — find the Item heading in the body, then take text until the next Item heading.
2. **Financial statement tables** — find the statement by title or a table-of-contents link; keep the HTML table that looks like the real statement (income needs revenue/sales, and must not be a cash-flow table).

```bash
uv run filings-rag parse --section fs_income --rows 10
uv run filings-rag parse --company nvidia --section fs_balance_sheet
```

`--section` is the checklist id (`fs_income`, `item_1a`, …).

```bash
uv run pytest -s tests/unit/test_parse.py
```

## Stack versions

Prefer `uv.lock` as the install source of truth.

| Component | Version | Notes |
| --- | --- | --- |
| Python | 3.12.13 | `.python-version` = `3.12` |
| uv | 0.13.10 | Astral installer |
| typer | 0.29.2 | CLI |
| beautifulsoup4 | 4.15.0 | HTML → text for header detection |
| PyYAML | 6.0.4 | Blueprint file |
| SQLite | stdlib | Chunk catalog at `data/indexes/catalog.sqlite` |
| sentence-transformers | 6.3.0 | Local in-process embeddings |
| torch | 2.15.0 | Runs in `.venv` on CPU for this project |
| BAAI/bge-small-en-v1.5 | Hugging Face | 384-dim; cached under `data/indexes/models/` |
| qdrant-client | 1.20.0 | Embedded on-disk store at `data/indexes/qdrant/` |
| pytest | 9.2.0 | Dev dependency group |

## What’s next

Keyword search uses **FTS5**, SQLite’s built-in full-text search. It ranks chunks by BM25 to help find exact figures and product names, and those results are merged with the vector search. `ingest` builds the FTS5 index in `data/indexes/catalog.sqlite`, and `retrieve` merges vector search and BM25 results.

Chunk text is stored separately for each search:

1. The SQLite `chunk` table holds the original text written during ingest.
2. Qdrant holds another copy of the original text with each vector, which vector search reads.
3. The SQLite `chunk_fts` table holds a cleaned-up copy for FTS5 to search.

All three copies share the same `chunk_id`, which is used to merge the two result lists.

### How the fused result is calculated

The merge is implemented in [`src/filings_rag/retrieve/fuse.py`](src/filings_rag/retrieve/fuse.py). It uses **Reciprocal Rank Fusion (RRF)**.

**1. Only positions count.** Vector search returns cosine scores and BM25 returns BM25 scores, and the two scales cannot be compared. Fusion ignores both scores and uses only each chunk's position in each list, best first.

**2. Each list is numbered.** The first result gets rank 1, the second rank 2, and so on. Each rank is stored under its `chunk_id` so it can be looked up later. If an ID appears twice in one list, only its first position counts.

**3. Each chunk gets a score from its ranks.**

```text
rrf_score = 1 / (60 + dense_rank) + 1 / (60 + bm25_rank)
```

If a chunk is missing from one list, that list adds nothing. The constant 60 keeps the gaps between neighbouring ranks small, so a chunk ranked well in both lists can beat a chunk ranked first in only one.

**4. Chunks are sorted and cut.** Every chunk that appears in either list is sorted by:

1. `rrf_score`, highest first.
2. Dense rank, lowest first, if scores are equal. A chunk missing from the dense list goes after chunks that are in it.
3. `chunk_id`, alphabetically, if both are still equal.

The first `top_k` chunks are returned.

**Example.** Vector search returns `A, B, C` and BM25 returns `D, B, E`.

| Chunk | Dense rank | BM25 rank | Score | Calculation |
| --- | --- | --- | --- | --- |
| B | 2 | 2 | 0.03226 | 1/62 + 1/62 |
| A | 1 | none | 0.01639 | 1/61 |
| D | none | 1 | 0.01639 | 1/61 |
| C | 3 | none | 0.01587 | 1/63 |
| E | none | 3 | 0.01587 | 1/63 |

The fused order is `B, A, D, C, E`. B wins because both searches found it. A and D tie on score, and A goes first because it has a dense rank. C and E tie the same way.

Packaging (Docker / CI) if you still want that path.
