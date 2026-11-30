"""The UI must wait longer than the API's worst case for one answer, or it gives up early
while the API is still working (and the user sees "took too long" for nothing)."""
import pytest

from app.core.config import Settings
from ui.api_client import DEFAULT_API_TIMEOUT, DocsApiClient, get_api_timeout

LLM_VARS = ["LLM_TIMEOUT", "LLM_MAX_RETRIES", "LLM_FALLBACK_MODEL", "LLM_MODEL"]
# Retrieval + first-request embedding-model load also happen before the LLM call.
MIN_MARGIN_SECONDS = 30


@pytest.fixture
def api_defaults(monkeypatch) -> Settings:
    for name in LLM_VARS + ["API_TIMEOUT"]:
        monkeypatch.delenv(name, raising=False)
    return Settings(_env_file=None)


def test_ui_waits_longer_than_api_worst_case(api_defaults):
    worst = api_defaults.llm_worst_case_seconds()
    assert worst == 120                                       # main 60 s + fallback 60 s
    assert DEFAULT_API_TIMEOUT >= worst + MIN_MARGIN_SECONDS, (
        f"UI waits {DEFAULT_API_TIMEOUT}s but the API can take {worst}s: raise DEFAULT_API_TIMEOUT"
    )


def test_ui_client_really_uses_that_timeout(api_defaults):
    client = DocsApiClient("http://api.test")
    assert client.timeout == DEFAULT_API_TIMEOUT
    assert client._client.timeout.read == DEFAULT_API_TIMEOUT   # what httpx actually enforces


@pytest.mark.parametrize("env, expected", [
    ("300", 300.0), ("90.5", 90.5), ("", DEFAULT_API_TIMEOUT), ("abc", DEFAULT_API_TIMEOUT),
    ("0", DEFAULT_API_TIMEOUT), ("-5", DEFAULT_API_TIMEOUT),
])
def test_api_timeout_setting(monkeypatch, env, expected):
    monkeypatch.setenv("API_TIMEOUT", env)
    assert get_api_timeout() == expected


@pytest.mark.parametrize("retries, fallback, expected", [
    ("0", None, 120.0),            # 0 and 1 both mean ONE attempt (library counts total attempts)
    ("1", None, 120.0),
    ("2", None, 2 * (2 * 60 + 2)),  # 2 attempts each + one back-off pause of up to 2 s
    ("1", "none", 60.0),           # no fallback model: only the main model
])
def test_worst_case_formula(monkeypatch, retries, fallback, expected):
    for name in LLM_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_MAX_RETRIES", retries)
    if fallback:
        monkeypatch.setenv("LLM_FALLBACK_MODEL", fallback)
    assert Settings(_env_file=None).llm_worst_case_seconds() == expected


def test_raising_llm_timeout_without_the_ui_would_be_caught(monkeypatch):
    """Guard rail demo: LLM_TIMEOUT=120 makes the API worst case 240 s > the UI's 180 s."""
    for name in LLM_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_TIMEOUT", "120")
    assert Settings(_env_file=None).llm_worst_case_seconds() > DEFAULT_API_TIMEOUT
