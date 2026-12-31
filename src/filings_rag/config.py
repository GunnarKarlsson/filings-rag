"""Fixed local paths. Chat Completions settings come from the environment."""

from __future__ import annotations

import os
from pathlib import Path

# src/filings_rag/config.py → project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FILINGS_10K_DIR = PROJECT_ROOT / "data" / "10k"
BLUEPRINT_PATH = PROJECT_ROOT / "data" / "blueprint" / "10k_sections.yaml"
GOLDEN_PATH = PROJECT_ROOT / "data" / "eval" / "golden.jsonl"
INDEXES_DIR = PROJECT_ROOT / "data" / "indexes"
CATALOG_PATH = INDEXES_DIR / "catalog.sqlite"

# Local embeddings + on-disk Qdrant (all under data/indexes/).
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
EMBEDDING_CACHE_DIR = INDEXES_DIR / "models"
QDRANT_PATH = INDEXES_DIR / "qdrant"
QDRANT_COLLECTION = "filings_chunks"

# Ask / Chat Completions. Values live in .env (gitignored) or the process env.
CHAT_COMPLETIONS_API_KEY_ENV = "CHAT_COMPLETIONS_API_KEY"
CHAT_COMPLETIONS_API_URL_ENV = "CHAT_COMPLETIONS_API_URL"
CHAT_COMPLETIONS_MODEL_ENV = "CHAT_COMPLETIONS_MODEL"
ASK_TOP_K_DEFAULT = 5
# Cosine scores from bge-small are typically well above this for on-topic hits.
ASK_MIN_SCORE = 0.45
# Guard for the excerpt block sent to Chat Completions. Blueprint chunks and
# ordinary retrieve chunks are sent together, so the cap is 160,000 characters.
ASK_CONTEXT_CHARS = 160000
LOG_QUIET_ENV = "LOG_QUIET"


class MissingChatCompletionsConfig(RuntimeError):
    """Raised when ask is missing a required Chat Completions env value."""


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE lines from project .env without overriding existing env."""
    env_path = path if path is not None else PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _required_env(name: str) -> str:
    load_dotenv()
    value = os.environ.get(name, "").strip()
    if not value:
        raise MissingChatCompletionsConfig(
            f"Missing {name}. Set it in the environment or in a local .env file. "
            "ingest and retrieve do not need Chat Completions settings."
        )
    return value


def chat_completions_api_key() -> str:
    return _required_env(CHAT_COMPLETIONS_API_KEY_ENV)


def chat_completions_api_url() -> str:
    return _required_env(CHAT_COMPLETIONS_API_URL_ENV)


def chat_completions_model() -> str:
    return _required_env(CHAT_COMPLETIONS_MODEL_ENV)


def require_chat_completions_config() -> None:
    """Fail fast if ask is missing key, URL, or model."""
    chat_completions_api_key()
    chat_completions_api_url()
    chat_completions_model()


def log_quiet() -> bool:
    """True when LOG_QUIET=true in the environment or .env."""
    load_dotenv()
    return os.environ.get(LOG_QUIET_ENV, "").strip().lower() == "true"
