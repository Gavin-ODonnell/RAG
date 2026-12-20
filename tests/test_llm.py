from types import SimpleNamespace

import ollama
import pytest

from pdfrag import llm
from pdfrag.llm import LLMUnavailable, OllamaGenerator


def fake_chunks(*parts):
    return [SimpleNamespace(message=SimpleNamespace(content=p)) for p in parts]


def test_stream_yields_content_and_disables_thinking(monkeypatch):
    seen = {}

    def fake_chat(**kwargs):
        seen.update(kwargs)
        return iter(fake_chunks("Hel", "", "lo"))

    monkeypatch.setattr(llm.ollama, "chat", fake_chat)
    messages = [{"role": "user", "content": "hi"}]
    out = list(OllamaGenerator("qwen3:8b").stream(messages))
    assert out == ["Hel", "lo"]
    assert seen["model"] == "qwen3:8b" and seen["messages"] == messages
    assert seen["stream"] is True and seen["think"] is False


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("Failed to connect to Ollama."),
        ollama.ResponseError("model 'qwen3:8b' not found", 404),
    ],
)
def test_errors_become_llm_unavailable(monkeypatch, error):
    def failing_chat(**kwargs):
        def gen():
            raise error
            yield  # pragma: no cover

        return gen()

    monkeypatch.setattr(llm.ollama, "chat", failing_chat)
    with pytest.raises(LLMUnavailable) as info:
        list(OllamaGenerator("qwen3:8b").stream([]))
    assert info.value.model == "qwen3:8b"
    assert info.value.reason


def test_error_raised_before_streaming_becomes_llm_unavailable(monkeypatch):
    def failing_chat(**kwargs):
        raise ConnectionError("Failed to connect to Ollama.")

    monkeypatch.setattr(llm.ollama, "chat", failing_chat)
    with pytest.raises(LLMUnavailable):
        list(OllamaGenerator("qwen3:8b").stream([]))
