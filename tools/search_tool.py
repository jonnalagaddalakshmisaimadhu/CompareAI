"""Bounded Tavily search and schema-constrained generation."""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar
from threading import Lock

import httpx
import groq
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

from config import Settings
from tools.errors import ServiceError

T = TypeVar("T")
Model = TypeVar("Model", bound=BaseModel)
MAX_RESULTS = 3
MAX_SNIPPET = 900
MAX_ATTEMPTS = 2
_INFERENCE = Lock()  # Shared across Streamlit sessions in this process.


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    content: str


def _failure(provider: str, error: Exception) -> tuple[str, bool]:
    cause = error.__cause__ if provider == "Gemini" and error.__cause__ is not None else error
    status = getattr(cause, "status_code", None)
    if status is None and isinstance(getattr(cause, "code", None), int):
        status = cause.code
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
    body = getattr(error, "body", None)
    detail = body.get("error", body) if isinstance(body, dict) else {}
    if isinstance(detail, dict) and detail.get("code") == "json_validate_failed":
        return "Groq could not generate a schema-valid response. Please try again.", True
    if status in (401, 403):
        return f"{provider} denied access. Check the API key and its permissions.", False
    if status in (402, 432, 433):
        return f"{provider} has no available credits. Check the account's usage limits.", False
    if status == 429:
        return f"{provider} reached a rate or quota limit. Check your quota or try again later.", True
    if status == 404 and provider == "Ollama":
        return "The selected Ollama model is unavailable. Check ollama list and OLLAMA_MODEL.", False
    if status == 404 and provider in {"Groq", "Gemini"}:
        return f"{provider} could not find the configured model. Check {provider.upper()}_MODEL and your access.", False
    if status in (408, 504) or isinstance(cause, (TimeoutError, httpx.TimeoutException, groq.APITimeoutError)):
        return f"{provider} timed out. Please try again.", True
    if status is not None and 500 <= status < 600:
        return f"{provider} is temporarily unavailable. Please try again.", True
    if isinstance(cause, (ConnectionError, httpx.TransportError, groq.APIConnectionError)):
        return f"Could not reach {provider}. Check the connection and try again.", True
    if isinstance(cause, (OutputParserException, ValidationError, ValueError)):
        return f"{provider} returned an invalid response. Please try again.", provider != "Tavily"
    return f"The {provider} request failed. Check the configuration and try again.", False


def _request(provider: str, operation: Callable[[], T]) -> T:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return operation()
        except Exception as error:
            message, temporary = _failure(provider, error)
            if not temporary or attempt == MAX_ATTEMPTS:
                raise ServiceError(message) from None
            delay = 0.75 * 2 ** (attempt - 1)
            if isinstance(error, groq.RateLimitError):
                try:
                    delay = max(delay, float(error.response.headers.get("retry-after", "10")) + 1)
                except ValueError:
                    delay = 10
                if delay > 65:
                    raise ServiceError(message) from None
        time.sleep(delay)
    raise AssertionError("Unreachable")


class Services:
    """One thread-safe set of provider clients per comparison."""

    def __init__(self, settings: Settings):
        self.provider = settings.provider.capitalize()
        if settings.provider == "ollama":
            from langchain_ollama import ChatOllama
            self._model = ChatOllama(
                model=settings.model, base_url=settings.ollama_base_url, temperature=0,
                reasoning=False if settings.model.startswith("qwen3:") else None,
                num_ctx=8192, num_predict=1800, keep_alive="5m",
                client_kwargs={"timeout": httpx.Timeout(180, connect=3), "trust_env": False},
            )
            self._close_model = self._model._client.close
        elif settings.provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            self._model = ChatGoogleGenerativeAI(model=settings.model, api_key=settings.google_api_key,
                                                 vertexai=False, timeout=45, max_retries=1, max_output_tokens=2300)
            self._close_model = self._model.client.close
        else:
            self._groq_http = httpx.Client(timeout=httpx.Timeout(45, connect=5))
            self._model = ChatGroq(
                model=settings.groq_model,
                api_key=settings.groq_api_key,
                base_url="https://api.groq.com",
                http_client=self._groq_http,
                timeout=45,
                max_retries=0,
                max_tokens=2300,
                temperature=0,
                reasoning_effort='low' if settings.groq_model.startswith('openai/gpt-oss-') else None,
            )
            self._close_model = self._groq_http.close
        self._search_client = httpx.Client(
            base_url="https://api.tavily.com",
            headers={"Authorization": "Bearer " + settings.tavily_api_key.get_secret_value()},
            timeout=httpx.Timeout(18, connect=5),
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self._search_client.close()
        finally:
            self._close_model()

    def search(self, query: str) -> list[SearchHit]:
        def fetch() -> list[SearchHit]:
            response = self._search_client.post("/search", json={
                "query": query, "search_depth": "basic", "max_results": MAX_RESULTS,
                "include_answer": False, "include_raw_content": False,
            })
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict) or not isinstance(body.get("results"), list):
                raise ValueError("Malformed search response")
            hits = []
            seen_urls = set()
            for row in body["results"]:
                if not isinstance(row, dict):
                    continue
                url, content = row.get("url"), row.get("content")
                if not isinstance(url, str) or not isinstance(content, str) or not content.strip():
                    continue
                if len(url) > 2048 or url in seen_urls or not url.startswith(("https://", "http://")):
                    continue
                seen_urls.add(url)
                title = row.get("title")
                hits.append(SearchHit(title[:500] if isinstance(title, str) else "", url, content[:MAX_SNIPPET]))
                if len(hits) == MAX_RESULTS:
                    break
            return hits

        return _request("Tavily", fetch)

    def generate(self, schema: type[Model], instructions: str, payload: dict) -> Model:
        method = "json_schema"
        if self.provider == "Groq":
            method = "json_mode"
            instructions += "\nReturn one JSON object matching this schema: " + json.dumps(schema.model_json_schema())
        messages = [SystemMessage(content=instructions), HumanMessage(content=json.dumps(payload, ensure_ascii=False, separators=(",", ":")))]
        structured = self._model.with_structured_output(schema, method=method)

        def infer():
            with _INFERENCE:
                output = structured.invoke(messages)
            return schema.model_validate(output.model_dump() if isinstance(output, BaseModel) else output)

        return _request(self.provider, infer)


def ollama_status(base_url: str, model: str) -> tuple[bool, str]:
    """Probe local metadata without loading the model or running inference."""
    try:
        with httpx.Client(timeout=2, trust_env=False) as client:
            response = client.get(base_url + "/api/tags")
            response.raise_for_status()
            installed = {entry["name"] for entry in response.json()["models"]}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return False, "Ollama unreachable. Check that the local server is running."
    if model in installed or model + ":latest" in installed:
        return True, "Connected - model installed"
    return False, "Connected - model missing. Installed: " + (", ".join(sorted(installed)) or "none")
