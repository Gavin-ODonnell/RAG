"""Answer generation through a local Ollama server."""

from collections.abc import Iterator
from typing import Protocol

import httpx
import ollama


class Generator(Protocol):
    """Streams a chat completion as text fragments."""

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        ...


class LLMUnavailable(Exception):
    """Ollama could not be reached, or ``model`` is not available in it."""

    def __init__(self, model: str, reason: str = ""):
        self.model = model
        self.reason = reason
        super().__init__(f"Cannot use model {model!r} through Ollama: {reason}")


class OllamaGenerator:
    """``Generator`` backed by ``ollama.chat`` with thinking mode off."""

    def __init__(self, model: str):
        self.model = model

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        # The request is sent lazily, so errors can surface on the first iteration.
        try:
            for chunk in ollama.chat(model=self.model, messages=messages, stream=True, think=False):
                content = chunk.message.content
                if content:
                    yield content
        except (ConnectionError, httpx.TransportError, ollama.RequestError, ollama.ResponseError) as exc:
            raise LLMUnavailable(self.model, _describe(exc)) from exc


def _describe(exc: Exception) -> str:
    if isinstance(exc, ollama.ResponseError):
        return exc.error or str(exc)
    return str(exc) or type(exc).__name__
