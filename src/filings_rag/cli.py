"""CLI entrypoint (Typer)."""

import sys
from pathlib import Path

import typer

from filings_rag import __version__
from filings_rag.blueprint import build_blueprint, coverage_report, save_blueprint
from filings_rag.blueprint.io import load_blueprint
from filings_rag.config import (
    BLUEPRINT_PATH,
    CATALOG_PATH,
    EMBEDDING_CACHE_DIR,
    FILINGS_10K_DIR,
    GOLDEN_PATH,
    PROJECT_ROOT,
    QDRANT_COLLECTION,
    QDRANT_PATH,
)
from filings_rag.config import ASK_TOP_K_DEFAULT, MissingChatCompletionsConfig
from filings_rag.eval import CitationEvalSkipped, format_eval_report, run_eval
from filings_rag.generate import (
    AskResult,
    AskRun,
    ChatCompletionsError,
    ask,
    format_ask_result,
)
from filings_rag.retrieve.model import RetrievedChunk
from filings_rag.ingest import ingest_filings
from filings_rag.parse import format_rows, list_filing_paths, parse_filing
from filings_rag.quiet import CLI_ACCENT_FG, apply_quiet_logging, processing
from filings_rag.retrieve import retrieve
from filings_rag.store import (
    Catalog,
    ChunkVectorStore,
    clear_catalog,
    clear_vector_store,
)
from filings_rag.store.bm25 import Bm25Store

app = typer.Typer(
    name="filings-rag",
    help="Ask questions over local SEC 10-K filings (RAG + Chat Completions).",
    no_args_is_help=True,
)

# Muted orange for the answer paragraph. Citations use a muted light blue.
_ASK_ANSWER_FG = CLI_ACCENT_FG
_ASK_CITATION_FG = (140, 176, 196)


@app.callback()
def _root() -> None:
    """Ask questions over local SEC 10-K filings (RAG + Chat Completions)."""
    apply_quiet_logging()


@app.command()
def status() -> None:
    """Show corpus, SQLite catalog, BM25 index, and Qdrant vector store status."""
    filings = (
        sorted(FILINGS_10K_DIR.glob("*/*/10k.htm")) if FILINGS_10K_DIR.is_dir() else []
    )

    typer.echo(f"filings-rag {__version__}")
    typer.echo(f"project_root: {PROJECT_ROOT}")
    typer.echo(f"filings_dir:  {FILINGS_10K_DIR}")
    typer.echo(f"catalog:      {CATALOG_PATH}")
    typer.echo(f"qdrant:       {QDRANT_PATH}  collection={QDRANT_COLLECTION}")
    typer.echo(f"embed_cache:  {EMBEDDING_CACHE_DIR}")
    if not filings:
        typer.echo("10-K corpus:  missing (run uv run python scripts/download_10k.py)")
        raise typer.Exit(code=1)

    companies = sorted({Path(p).parts[-3] for p in filings})
    typer.echo(f"10-K corpus:  {len(filings)} filing(s), {len(companies)} company key(s)")
    typer.echo(f"companies:    {', '.join(companies)}")

    if CATALOG_PATH.is_file():
        with Catalog(CATALOG_PATH) as catalog:
            stats = catalog.stats()
        typer.echo(
            f"catalog DB:   {stats.filings} filing(s), {stats.chunks} chunk(s), "
            f"{stats.companies} company key(s)"
        )
        if stats.last_run_at:
            typer.echo(
                f"last ingest:  mode={stats.last_run_mode} at {stats.last_run_at}"
            )
        with Bm25Store(CATALOG_PATH) as keywords:
            indexed = keywords.count_chunks()
        match = "matches catalog" if indexed == stats.chunks else "does not match catalog"
        typer.echo(f"bm25 index:   {indexed} chunk(s), {match}")
    else:
        typer.echo("catalog DB:   missing (run: filings-rag ingest [--skip-embed])")

    with ChunkVectorStore(path=QDRANT_PATH) as store:
        qstats = store.health()
    if qstats.reachable:
        typer.echo(
            f"qdrant DB:    ok  points={qstats.points}"
            + (f"  ({qstats.detail})" if qstats.detail else "")
        )
    else:
        typer.echo(f"qdrant DB:    unavailable ({qstats.detail})")


@app.command()
def blueprint(
    companies: str = typer.Option(
        "nvidia,apple,microsoft",
        "--companies",
        help="Comma-separated company keys under data/10k/ used as evidence.",
    ),
    output: Path = typer.Option(
        BLUEPRINT_PATH,
        "--output",
        help="Where to write 10k_sections.yaml",
    ),
) -> None:
    """Build a 10-K section blueprint from real local filings and check coverage."""
    keys = [k.strip() for k in companies.split(",") if k.strip()]
    if len(keys) < 2:
        typer.echo("Need at least two company keys for a useful blueprint.", err=True)
        raise typer.Exit(code=1)

    bp = build_blueprint(keys)
    save_blueprint(bp, output)
    typer.echo(f"Wrote {output}")
    typer.echo(f"sections: {len(bp.sections)} ({len(bp.required_sections())} required)")

    report = coverage_report(bp, keys)
    missing_any = False
    for company, result in report.items():
        if result["missing"]:
            missing_any = True
            typer.echo(
                f"coverage {company}: MISSING {', '.join(result['missing'])}",
                err=True,
            )
        else:
            typer.echo(
                f"coverage {company}: ok ({len(result['found'])} required headers found)"
            )

    if missing_any:
        raise typer.Exit(code=1)


@app.command("parse")
def parse_cmd(
    company: str | None = typer.Option(
        None,
        "--company",
        help="Company key under data/10k/ (default: every local filing).",
    ),
    section: str = typer.Option(
        "fs_income",
        "--section",
        help="Which cut-out to show, by checklist id (fs_income, fs_balance_sheet, item_1a, …).",
    ),
    rows: int = typer.Option(
        10,
        "--rows",
        help="For statement tables, how many rows to print.",
    ),
    blueprint_path: Path = typer.Option(
        BLUEPRINT_PATH,
        "--blueprint",
        help="Checklist YAML (default: data/blueprint/10k_sections.yaml).",
    ),
) -> None:
    """Cut sections out of local 10-K HTML using the blueprint checklist; print one of them."""
    if not blueprint_path.is_file():
        typer.echo(f"Missing blueprint: {blueprint_path}", err=True)
        raise typer.Exit(code=1)

    blueprint = load_blueprint(blueprint_path)
    paths = list_filing_paths(FILINGS_10K_DIR)
    if company:
        paths = [p for p in paths if p.parts[-3] == company]
        if not paths:
            typer.echo(f"No filing for company key {company!r}", err=True)
            raise typer.Exit(code=1)

    if not paths:
        typer.echo("No local 10-K HTML under data/10k/", err=True)
        raise typer.Exit(code=1)

    for path in paths:
        parsed = parse_filing(path, blueprint)
        typer.echo(f"\n{parsed.company_key}  sections={len(parsed.sections)}  {path}")
        extracted = parsed.get(section)
        if extracted is None:
            typer.echo(f"  missing section {section!r}", err=True)
            raise typer.Exit(code=1)
        table = extracted.primary_table()
        if table is not None:
            typer.echo(f"  {section}: {len(table.rows)} table rows (showing {rows})")
            typer.echo(format_rows(table.preview_rows(rows)))
        else:
            preview = extracted.text[:1_200].replace("\n", " ")
            typer.echo(f"  {section}: {len(extracted.text)} chars")
            typer.echo(f"  {preview}…")


@app.command()
def ingest(
    skip_embed: bool = typer.Option(
        False,
        "--skip-embed",
        help="Parse and chunk into SQLite only (skip local embeddings / Qdrant).",
    ),
    company: str | None = typer.Option(
        None,
        "--company",
        help="Only ingest this company key (default: every local filing).",
    ),
    catalog: Path = typer.Option(
        CATALOG_PATH,
        "--catalog",
        help="SQLite catalog path.",
    ),
    blueprint_path: Path = typer.Option(
        BLUEPRINT_PATH,
        "--blueprint",
        help="Checklist YAML used to parse sections before chunking.",
    ),
) -> None:
    """Parse local 10-Ks, chunk them, write SQLite; embed into Qdrant unless --skip-embed."""
    try:
        with processing():
            result = ingest_filings(
                blueprint_path=blueprint_path,
                catalog_path=catalog,
                company=company,
                skip_embed=skip_embed,
            )
    except (FileNotFoundError, ValueError, ConnectionError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"ingest ok  mode={result.mode}  filings={result.filing_count}  "
        f"chunks={result.chunk_count}"
    )
    typer.echo(f"catalog: {result.catalog_path}")
    if result.vector_count is not None:
        typer.echo(
            f"qdrant:  upserted {result.vector_count} vector(s) "
            f"at {result.qdrant_location}"
        )


@app.command("retrieve")
def retrieve_cmd(
    query: str = typer.Argument(..., help="Natural-language question or search phrase."),
    company: str | None = typer.Option(
        None,
        "--company",
        help="Company name, ticker, or data/10k/ key (filters search).",
    ),
    section: str | None = typer.Option(
        None,
        "--section",
        help="Optional blueprint section id filter (fs_income, item_1a, …).",
    ),
    top_k: int = typer.Option(
        5,
        "--top-k",
        min=1,
        help="How many ordinary retrieve chunks to return, besides blueprint matches.",
    ),
    preview: int = typer.Option(
        280,
        "--preview",
        help="Max characters of chunk text to print (0 = full text).",
    ),
) -> None:
    """Embed the query and search the local Qdrant store (no LLM)."""
    try:
        with processing():
            hits = retrieve(
                query,
                company=company,
                section_id=section,
                top_k=top_k,
            )
    except (FileNotFoundError, ValueError, ConnectionError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if not hits:
        typer.echo("No matching chunks.")
        raise typer.Exit(code=1)

    _print_retrieve_hits(hits, preview=preview)


def _print_retrieve_hits(
    hits: list[RetrievedChunk] | tuple[RetrievedChunk, ...],
    *,
    preview: int = 280,
) -> None:
    typer.echo("")
    for i, hit in enumerate(hits, start=1):
        year = f" FY{hit.fiscal_year}" if hit.fiscal_year is not None else ""
        typer.echo(
            f"[{i}] score={hit.score:.4f}  {hit.company_key}{year}  "
            f"{hit.section_id}  chunk={hit.chunk_index}"
        )
        typer.echo(f"    {hit.sec_url}")
        text = hit.text if preview <= 0 else hit.text[:preview]
        suffix = "…" if preview > 0 and len(hit.text) > preview else ""
        typer.echo(f"    {text.replace(chr(10), ' ')}{suffix}")
        typer.echo("")


def _echo_ask_result(result: AskResult) -> None:
    formatted = format_ask_result(result)
    answer, sep, rest = formatted.partition("\n")
    if answer and sys.stdout.isatty():
        typer.echo(typer.style(answer, fg=_ASK_ANSWER_FG))
    else:
        typer.echo(answer)
    if sep:
        if rest and sys.stdout.isatty():
            typer.echo(typer.style(rest.rstrip("\n"), fg=_ASK_CITATION_FG))
        else:
            typer.echo(rest, nl=False)


def _print_ask(
    question: str,
    *,
    company: str | None,
    section: str | None,
    top_k: int,
    model: str | None,
    run: AskRun,
) -> None:
    try:
        with processing():
            result = ask(
                question,
                company=company,
                section_id=section,
                top_k=top_k,
                model=model,
                run=run,
            )
    except MissingChatCompletionsConfig as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except ChatCompletionsError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except (FileNotFoundError, ValueError, ConnectionError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    match result.run:
        case AskRun.RETRIEVE_ONLY:
            if not result.retrieved:
                typer.echo("No matching chunks.")
                raise typer.Exit(code=1)
            _print_retrieve_hits(result.retrieved)
        case AskRun.ANSWER:
            typer.echo("")
            _echo_ask_result(result)


@app.command("ask")
def ask_cmd(
    query: str | None = typer.Argument(
        None,
        help="Question about the local 10-K filings.",
    ),
    interactive: bool = typer.Option(
        False,
        "-i",
        "--interactive",
        help="Ask questions in a loop until a blank line or quit.",
    ),
    company: str | None = typer.Option(
        None,
        "--company",
        help="Company name, ticker, or data/10k/ key (filters retrieve).",
    ),
    section: str | None = typer.Option(
        None,
        "--section",
        help="Optional blueprint section id filter (fs_income, item_1a, …).",
    ),
    top_k: int = typer.Option(
        ASK_TOP_K_DEFAULT,
        "--top-k",
        min=1,
        help="How many ordinary retrieve chunks to use, besides blueprint matches.",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        help="Chat Completions model for this call (overrides CHAT_COMPLETIONS_MODEL).",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Retrieve and print chunks only. Do not call Chat Completions.",
    ),
) -> None:
    """Retrieve locally, then answer with Chat Completions and citations."""
    run = AskRun.RETRIEVE_ONLY if dry_run else AskRun.ANSWER
    if interactive:
        typer.echo("Ask a question (blank line or quit to exit).")
        while True:
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                typer.echo("")
                break
            if not line or line.lower() in {"quit", "exit", "q"}:
                break
            _print_ask(
                line,
                company=company,
                section=section,
                top_k=top_k,
                model=model,
                run=run,
            )
        return

    if query is None or not query.strip():
        typer.echo("Provide a question, or use filings-rag ask -i.", err=True)
        raise typer.Exit(code=1)
    _print_ask(
        query,
        company=company,
        section=section,
        top_k=top_k,
        model=model,
        run=run,
    )


@app.command("eval")
def eval_cmd(
    golden: Path = typer.Option(
        GOLDEN_PATH,
        "--golden",
        help="Golden question set (JSONL).",
    ),
    top_k: int = typer.Option(
        ASK_TOP_K_DEFAULT,
        "--top-k",
        min=1,
        help="Retrieve depth for each golden question.",
    ),
    retrieve_only: bool = typer.Option(
        False,
        "--retrieve-only",
        help="Score retrieval hits only (skip ask / citation presence).",
    ),
) -> None:
    """Score the golden set: retrieval, answer match, citations, and refusals."""
    try:
        with processing():
            report = run_eval(
                golden_path=golden,
                top_k=top_k,
                retrieve_only=retrieve_only,
            )
    except CitationEvalSkipped as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except MissingChatCompletionsConfig as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except ChatCompletionsError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except (FileNotFoundError, ValueError, ConnectionError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("")
    typer.echo(format_eval_report(report), nl=False)


@app.command("clear-db")
def clear_db(
    catalog: Path = typer.Option(
        CATALOG_PATH,
        "--catalog",
        help="SQLite catalog path to delete.",
    ),
    also_qdrant: bool = typer.Option(
        True,
        "--qdrant/--no-qdrant",
        help="Also delete the on-disk Qdrant store under data/indexes/qdrant/.",
    ),
) -> None:
    """Delete SQLite catalog and local Qdrant data so the next ingest starts empty."""
    removed = clear_catalog(catalog)
    if not removed:
        typer.echo(f"catalog: nothing to clear ({catalog} not present)")
    else:
        for path in removed:
            typer.echo(f"removed {path}")

    if also_qdrant:
        if clear_vector_store(QDRANT_PATH):
            typer.echo(f"removed {QDRANT_PATH}")
        else:
            typer.echo(f"qdrant: nothing to clear ({QDRANT_PATH} not present)")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
