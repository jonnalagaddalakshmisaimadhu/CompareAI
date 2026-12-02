"""Exercise the provider boundaries with local HTTP and Groq response doubles."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import sleep
from unittest.mock import patch

import httpx
import groq
import pytest
from pydantic import BaseModel

import config
from config import Settings, load_settings
from tools.errors import ServiceError
from tools.search_tool import MAX_RESULTS, MAX_SNIPPET, Services


@pytest.fixture
def isolated_settings(monkeypatch, tmp_path):
    for key in ("GROQ_API_KEY", "TAVILY_API_KEY", "GROQ_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")
    return config.ENV_FILE


def test_missing_keys_and_placeholders(isolated_settings):
    with pytest.raises(ServiceError, match="GROQ_API_KEY and TAVILY_API_KEY"):
        load_settings({"GROQ_API_KEY": "your_groq_api_key"})


def test_settings_precedence_and_masking(isolated_settings, monkeypatch):
    isolated_settings.write_text("GROQ_API_KEY=local-test\nGROQ_MODEL=model-local\n")
    monkeypatch.setenv("GROQ_API_KEY", "env-test")
    settings = load_settings({"TAVILY_API_KEY": "cloud-test", "GROQ_MODEL": "model-cloud"})
    assert settings.groq_api_key.get_secret_value() == "env-test"
    assert settings.tavily_api_key.get_secret_value() == "cloud-test"
    assert settings.groq_model == "model-cloud"
    assert "env-test" not in repr(settings) and "cloud-test" not in repr(settings)
    monkeypatch.delenv("GROQ_API_KEY")
    assert load_settings({"TAVILY_API_KEY": "cloud-test"}).groq_api_key.get_secret_value() == "local-test"


@pytest.fixture
def services(monkeypatch):
    monkeypatch.setattr("tools.search_tool.time.sleep", lambda delay: None)
    with Services(Settings(provider="groq", groq_api_key="test-key", tavily_api_key="test-key", groq_model=config.DEFAULT_MODEL)) as clients:
        yield clients


def mock_search(services, handler):
    services._search_client.close()
    services._search_client = httpx.Client(
        base_url="https://api.tavily.com", transport=httpx.MockTransport(handler)
    )


def test_transient_search_recovers_and_limits_evidence(services):
    calls = []

    def respond(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503)
        rows = [
            {"url": f"https://example.com/{i}", "title": "Listing", "content": "x" * 3000}
            for i in range(10)
        ]
        return httpx.Response(200, json={"results": [None, {"url": "javascript:test", "content": "x"}, *rows]})

    mock_search(services, respond)
    hits = services.search("product query")
    assert len(calls) == 2
    assert json.loads(calls[0].content)["max_results"] == MAX_RESULTS
    assert len(hits) == MAX_RESULTS
    assert all(hit.url.startswith("https://example.com/") and len(hit.content) == MAX_SNIPPET for hit in hits)


@pytest.mark.parametrize(("code", "message", "attempts"), [
    (401, "denied access", 1), (429, "quota", 2), (432, "credits", 1),
    (503, "temporarily unavailable", 2), (504, "timed out", 2),
])
def test_search_errors_safe_and_bounded(services, code, message, attempts):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(code, text="sensitive-provider-content")

    mock_search(services, respond)
    with pytest.raises(ServiceError, match=message) as raised:
        services.search("test")
    assert len(calls) == attempts
    assert "sensitive" not in str(raised.value)


def test_bad_search_payload_differs_from_no_results(services):
    mock_search(services, lambda _: httpx.Response(200, json={"results": []}))
    assert services.search("test") == []
    mock_search(services, lambda _: httpx.Response(200, json={}))
    with pytest.raises(ServiceError, match="invalid response"):
        services.search("test")


class Answer(BaseModel):
    answer: str


def completion(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop", "index": 0}]}


def test_groq_builds_and_parses_schema_request(services):
    with patch.object(services._model.client, "create", return_value=completion('{"answer":"ok"}')) as call:
        assert services.generate(Answer, "Extract evidence", {"untrusted": "Page content"}).answer == "ok"
    request = call.call_args.kwargs
    assert request["model"] == config.DEFAULT_MODEL
    assert request["response_format"]["type"] == "json_object"
    assert request["messages"][0]["role"] == "system"
    assert request["messages"][0]["content"].startswith("Extract evidence")
    assert json.loads(request["messages"][1]["content"]) == {"untrusted": "Page content"}


@pytest.mark.parametrize(("status", "message", "count"), [(401, "denied access", 1), (429, "quota", 2), (503, "unavailable", 2)])
def test_groq_transport_failures(services, status, message, count):
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com"))
    problem = groq.APIStatusError("sensitive", response=response, body=None)
    with patch.object(services._model.client, "create", side_effect=problem) as call:
        with pytest.raises(ServiceError, match=message) as raised:
            services.generate(Answer, "Instructions", {})
    assert call.call_count == count
    assert "sensitive" not in str(raised.value)


def test_groq_invalid_output(services):
    with patch.object(services._model.client, "create", return_value=completion("{}")):
        with pytest.raises(ServiceError, match="invalid response"):
            services.generate(Answer, "Instructions", {})


def test_ollama_requires_only_tavily(isolated_settings, monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER")
    settings = load_settings({"TAVILY_API_KEY": "test-search"})
    assert settings.provider == "ollama" and settings.model == "qwen2.5:7b"
    assert settings.groq_api_key is None and settings.google_api_key is None
    with patch("tools.search_tool.ChatGroq") as groq_client, patch("langchain_google_genai.ChatGoogleGenerativeAI") as gemini_client:
        with Services(settings) as service:
            from langchain_ollama import ChatOllama
            assert isinstance(service._model, ChatOllama)
        groq_client.assert_not_called()
        gemini_client.assert_not_called()


def test_invalid_structured_response_retries_once(services):
    replies = [completion("{}"), completion('{"answer":"ok"}')]
    with patch.object(services._model.client, "create", side_effect=replies) as call:
        assert services.generate(Answer, "Instructions", {}).answer == "ok"
    assert call.call_count == 2


def test_gemini_uses_native_schema_without_groq(isolated_settings, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    settings = load_settings({"GOOGLE_API_KEY": "test-google", "TAVILY_API_KEY": "test-search"})
    with patch("langchain_google_genai.ChatGoogleGenerativeAI") as gemini:
        structured = gemini.return_value.with_structured_output.return_value
        structured.invoke.return_value = {"answer": "ok"}
        with Services(settings) as service:
            assert service.generate(Answer, "Instructions", {}).answer == "ok"
        gemini.return_value.with_structured_output.assert_called_once_with(Answer, method="json_schema")


def test_local_inference_serializes_across_sessions():
    from langchain_ollama import ChatOllama

    start = Barrier(2)
    active = peak = 0

    def reply(messages):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        sleep(0.05)
        active -= 1
        return {"answer": "ok"}

    def run(service):
        start.wait(timeout=5)
        return service.generate(Answer, "Instructions", {}).answer

    settings = Settings(tavily_api_key="test-key")
    with patch.object(ChatOllama, "with_structured_output") as structured:
        structured.return_value.invoke.side_effect = reply
        with Services(settings) as first, Services(settings) as second, ThreadPoolExecutor(2) as pool:
            assert list(pool.map(run, [first, second])) == ["ok", "ok"]
    assert peak == 1
