"""Chat Completions client. Posts to CHAT_COMPLETIONS_API_URL from the environment."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Protocol

from filings_rag.config import (
    chat_completions_api_key,
    chat_completions_api_url,
    chat_completions_model,
)


class ChatCompleter(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str:
        """Return the assistant message text."""


class ChatCompletionsError(RuntimeError):
    """Raised when the Chat Completions API rejects or fails a request."""


class ChatCompletionsClient:
    """POST chat messages to the URL and model configured in the environment."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else chat_completions_api_key()
        self.api_url = api_url if api_url is not None else chat_completions_api_url()
        self.model = model if model is not None else chat_completions_model()

    def complete(self, messages: list[dict[str, str]]) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": 0,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.api_url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ChatCompletionsError(
                f"Chat Completions request failed ({self.api_url}, model={self.model}): "
                f"HTTP {exc.code} {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ChatCompletionsError(
                f"Chat Completions request failed ({self.api_url}, model={self.model}): {exc}"
            ) from exc

        try:
            payload: dict[str, Any] = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ChatCompletionsError(
                f"Chat Completions returned non-JSON from {self.api_url}"
            ) from exc

        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ChatCompletionsError(
                f"Chat Completions response missing message content from {self.api_url}"
            ) from exc
        return str(content or "").strip()
