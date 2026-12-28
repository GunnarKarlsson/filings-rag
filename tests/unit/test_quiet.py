"""LOG_QUIET parsing and spinner helpers."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from filings_rag.config import log_quiet
from filings_rag.quiet import apply_quiet_logging, processing


def test_log_quiet_only_true(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("filings_rag.config.PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("LOG_QUIET", raising=False)
    assert log_quiet() is False
    monkeypatch.setenv("LOG_QUIET", "false")
    assert log_quiet() is False
    monkeypatch.setenv("LOG_QUIET", "true")
    assert log_quiet() is True
    monkeypatch.setenv("LOG_QUIET", "TRUE")
    assert log_quiet() is True


def test_processing_is_noop_when_not_quiet(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("filings_rag.config.PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("LOG_QUIET", raising=False)
    with processing():
        pass
    captured = capsys.readouterr()
    assert captured.err == ""


def test_processing_writes_when_quiet_and_not_a_tty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("filings_rag.config.PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("LOG_QUIET", "true")
    fake_err = io.StringIO()
    monkeypatch.setattr("filings_rag.quiet.sys.stderr", fake_err)
    with processing("processing"):
        pass
    assert "processing..." in fake_err.getvalue()


def test_apply_quiet_logging_sets_hub_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("filings_rag.config.PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("LOG_QUIET", "true")
    apply_quiet_logging()
    import os

    assert os.environ["TQDM_DISABLE"] == "1"
    assert os.environ["TRANSFORMERS_VERBOSITY"] == "error"
