"""The Gemini client gets the output-token limit and thinking level from settings (no real API)."""
import langchain_google_genai
import pytest

from app.core.config import get_settings
from app.services.llm import get_chat_model


@pytest.fixture
def captured(monkeypatch):
    """Replace the real Gemini client class and record the options it is created with."""
    seen = {}

    class FakeGemini:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", FakeGemini)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "FAKE-KEY-NOT-REAL")
    for name in ("LLM_MAX_OUTPUT_TOKENS", "LLM_THINKING_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    get_chat_model.cache_clear()
    yield seen
    get_settings.cache_clear()
    get_chat_model.cache_clear()


def test_defaults_leave_room_for_thinking(captured):
    get_chat_model("gemini-x")
    assert captured["model"] == "gemini-x"
    assert captured["max_output_tokens"] == 4096
    assert captured["thinking_level"] == "low"


def test_settings_are_passed_through(captured, monkeypatch):
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "8192")
    monkeypatch.setenv("LLM_THINKING_LEVEL", "high")
    get_settings.cache_clear()
    get_chat_model("gemini-x")
    assert (captured["max_output_tokens"], captured["thinking_level"]) == (8192, "high")


def test_thinking_level_none_is_not_sent(captured, monkeypatch):
    monkeypatch.setenv("LLM_THINKING_LEVEL", "none")
    get_settings.cache_clear()
    get_chat_model("gemini-x")
    assert "thinking_level" not in captured        # the model's own default is used
