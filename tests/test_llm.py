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


def test_temperature_and_seed_are_sent(monkeypatch):
    seen = {}

    def fake_chat(**kwargs):
        seen.update(kwargs)
        return iter(fake_chunks("ok"))

    monkeypatch.setattr(llm.ollama, "chat", fake_chat)
    list(OllamaGenerator("qwen3:8b", temperature=0.0, context=16384).stream([{"role": "user", "content": "hi"}]))
    assert seen["options"] == {"temperature": 0.0, "seed": 0, "num_ctx": 16384}


def test_factory_passes_temperature_setting():
    from pdfrag import factory
    from pdfrag.config import Settings

    gen = factory.make_generator(Settings.from_env({"RAG_LLM_TEMPERATURE": "0.4", "RAG_LLM_CONTEXT": "8192"}))
    assert gen.temperature == 0.4 and gen.context == 8192
    assert Settings.from_env({}).llm_temperature == 0.0
    assert Settings.from_env({}).llm_context == 16384
