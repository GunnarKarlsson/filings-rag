# Filings-RAG

Local Q&A over real SEC **10-K** HTML filings. The repo downloads the corpus, builds a section checklist, cuts sections out of the HTML, splits them into chunks, stores chunks in SQLite, embeds them into a local **Qdrant** vector store on disk, retrieves matching chunks, and **asks** grounded questions with Chat Completions and citations.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- Python 3.12 (see `.python-version`)

## Quick start

From the project root, run these in order.

### 1. Install

```bash
uv sync
uv run filings-rag --help
```

### 2. Download the 10-K corpus (once)

URLs come from [`companies/initial_company_list.txt`](companies/initial_company_list.txt). After this, the app only reads local files.

```bash
./scripts/download_10k.sh
uv run filings-rag status
```

You should see seven company keys under `data/10k/`.

### 3. (Optional) Refresh the section blueprint

The committed checklist at [`data/blueprint/10k_sections.yaml`](data/blueprint/10k_sections.yaml) is enough to continue. Rebuild it from a few filings if you want:

```bash
uv run filings-rag blueprint --companies nvidia,apple,microsoft
```

### 4. Preview a parsed section

```bash
uv run filings-rag parse --company nvidia --section fs_income --rows 10
```

### 5. Ingest (parse → chunk → SQLite → embed)

First full ingest downloads the embedding model into `data/indexes/models/` and can take a few minutes.

```bash
uv run filings-rag ingest
uv run filings-rag status
```

Faster smoke test on one company:

```bash
uv run filings-rag ingest --company nvidia
```

SQLite only (skip vectors):

```bash
uv run filings-rag ingest --skip-embed
```

### 6. Retrieve (local search, no LLM)

After ingest has written vectors:

```bash
uv run filings-rag retrieve "net income" --company apple --top-k 5
uv run filings-rag retrieve "data center revenue" --company nvidia
```

`--company` accepts a folder key (`apple`), a display-ish name (`Apple`), or a short alias (`aapl`, `msft`, `google`).

### 7. Ask (local retrieve + Chat Completions)

Put these in a gitignored `.env` (see [`.env.example`](.env.example)):

```bash
CHAT_COMPLETIONS_API_KEY=...
CHAT_COMPLETIONS_API_URL=...
CHAT_COMPLETIONS_MODEL=...
```

To hide Hugging Face / PyTorch load messages and show a one-line spinner while `ingest`, `retrieve`, or `ask` runs:

```bash
LOG_QUIET=true
```

Then:

```bash
uv run filings-rag ask "What net income did Apple report in its 10-K filed in 2026?"
uv run filings-rag ask -i
```

`ask` retrieves first, then POSTs to `CHAT_COMPLETIONS_API_URL` with `CHAT_COMPLETIONS_MODEL`. Answers should cite retrieved excerpts such as `[1]`. Missing Chat Completions settings block only `ask`; `ingest` and `retrieve` stay local. If the question names one company (`Apple`, `nvidia`, …), search is filtered to that company.

### 8. Eval (golden set)

After ingest has indexed the local filings:

```bash
uv run filings-rag eval
uv run filings-rag eval --retrieve-only
```

`eval` reads [`data/eval/golden.jsonl`](data/eval/golden.jsonl). Each row is a question grounded in a real local 10-K, with the company key and phrases that should appear in retrieved chunks. The set samples both the original issuers and later additions, mixing income-statement, balance-sheet, and cash-flow figures with narrative MD&A and risk-factor questions. It also includes cross-company comparisons and questions that should be refused because the answer is not in the 10-Ks. It reports retrieval hit-rate and, unless `--retrieve-only`, citation presence, whether `ask` copied the expected figures, and whether refuse questions were hedged.

### 9. Start over (indexes only)

Clears the SQLite catalog and on-disk Qdrant data. Does **not** delete `data/10k/`.

```bash
uv run filings-rag clear-db
uv run filings-rag ingest
```

### 10. Run tests

```bash
uv run pytest -q
```

## What the pipeline does

For each local `10k.htm`:

1. **Parse** — cut the HTML into **sections** using the blueprint checklist (Item 1, Item 7, income statement, …). Each section is plain text; statement sections are the table turned into readable rows.
2. **Chunk** — split **each section** into one or more overlapping text **chunks** (~2400 characters, ~300 overlap). A short section is often one chunk; a long one (Risk Factors) becomes many.
3. **Catalog** — store those chunks in SQLite (`data/indexes/catalog.sqlite`).
4. **Embed** — turn each chunk into a local vector (`BAAI/bge-small-en-v1.5`, 384 dims) inside this project’s venv, and store vectors under `data/indexes/qdrant/`. Model weights cache under `data/indexes/models/`. “CPU” in logs means the laptop CPU runs the model in-process — not a remote service.
5. **Retrieve** — embed the query (with the BGE query instruction), filter by company if asked, and return the top matching chunks from the on-disk Qdrant store.
6. **Ask** — send the question plus those numbered excerpts to Chat Completions. Keep only citation ids that point at retrieved chunks. If retrieval is weak or the model cites nothing from that set, return a short hedge instead of an ungrounded answer.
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

Packaging (Docker / CI) if you still want that path.
