"""Quiet library logs and show an in-place CLI processing animation."""

from __future__ import annotations

import io
import logging
import os
import sys
import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TextIO

from filings_rag.config import log_quiet

_SPINNER_FRAMES = "|/-\\"
# Same muted orange as the ask answer.
CLI_ACCENT_FG = (196, 124, 72)
_ACCENT = f"\x1b[38;2;{CLI_ACCENT_FG[0]};{CLI_ACCENT_FG[1]};{CLI_ACCENT_FG[2]}m"
_RESET = "\x1b[0m"


def apply_quiet_logging() -> None:
    """
    Suppress noisy third-party logs when LOG_QUIET=true.

    Call before and after importing torch / sentence-transformers: those
    packages reconfigure logging on import.
    """
    if not log_quiet():
        return

    os.environ["TQDM_DISABLE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"
    os.environ["GLOG_minloglevel"] = "2"

    warnings.filterwarnings("ignore")
    logging.captureWarnings(True)
    logging.getLogger().setLevel(logging.ERROR)
    for name in (
        "sentence_transformers",
        "transformers",
        "huggingface_hub",
        "torch",
        "torch.distributed",
        "torch.distributed.elastic",
        "torch.distributed.elastic.multiprocessing",
        "torch.distributed.elastic.multiprocessing.redirects",
        "urllib3",
        "py.warnings",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)


def _stderr_fileno() -> int | None:
    try:
        return sys.stderr.fileno()
    except (AttributeError, io.UnsupportedOperation, ValueError):
        return None


@contextmanager
def processing(message: str = "processing") -> Iterator[None]:
    """
    When LOG_QUIET=true, animate ``message`` in place on stderr until done.

    Library output on stderr is redirected away for the duration. On a TTY the
    spinner rewrites the same line with ``\\r``. When stderr is not a TTY,
    print the message once. When LOG_QUIET is off, this is a no-op.
    """
    apply_quiet_logging()
    if not log_quiet():
        yield
        return

    stderr_fd = _stderr_fileno()
    display: TextIO = sys.stderr
    saved_fd: int | None = None
    devnull_fd: int | None = None

    if stderr_fd is not None:
        saved_fd = os.dup(stderr_fd)
        display = os.fdopen(os.dup(saved_fd), "w", closefd=True)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, stderr_fd)

    stop = threading.Event()
    thread: threading.Thread | None = None
    animate = display.isatty()

    if animate:

        def _spin() -> None:
            i = 0
            while not stop.wait(0.1):
                frame = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
                display.write(f"\r{_ACCENT}{frame} {message}{_RESET}")
                display.flush()
                i += 1

        thread = threading.Thread(target=_spin, daemon=True)
        thread.start()
    else:
        display.write(f"{message}...\n")
        display.flush()

    try:
        yield
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=1.0)
        if animate:
            clear = " " * (len(message) + 4)
            display.write(f"\r{clear}\r")
            display.flush()
        if saved_fd is not None and stderr_fd is not None:
            os.dup2(saved_fd, stderr_fd)
            os.close(saved_fd)
        if display is not sys.stderr:
            display.close()
        if devnull_fd is not None:
            os.close(devnull_fd)
        apply_quiet_logging()
