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
    """``Generator`` backed by ``ollama.chat`` with thinking mode off.

    ``temperature`` defaults to 0 with a fixed seed, so the same question over the
    same context gets the same answer: grounded answers gain nothing from
    sampling, and evaluation runs stay comparable. ``context`` is the context
    window in tokens, set explicitly because Ollama's default can be smaller
    than a prompt of several full pages, and Ollama cuts an over-long prompt
    without an error.
    """

    def __init__(self, model: str, temperature: float = 0.0, context: int = 16384):
        self.model = model
        self.temperature = temperature
        self.context = context

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        # The request is sent lazily, so errors can surface on the first iteration.
        try:
            for chunk in ollama.chat(
                model=self.model,
                messages=messages,
                stream=True,
                think=False,
                options={"temperature": self.temperature, "seed": 0, "num_ctx": self.context},
            ):
                content = chunk.message.content
                if content:
                    yield content
        except (ConnectionError, httpx.TransportError, ollama.RequestError, ollama.ResponseError) as exc:
            raise LLMUnavailable(self.model, _describe(exc)) from exc


def _describe(exc: Exception) -> str:
    if isinstance(exc, ollama.ResponseError):
        return exc.error or str(exc)
    return str(exc) or type(exc).__name__
