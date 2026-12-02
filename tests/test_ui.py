"""Exercise the Streamlit form and report without contacting either provider."""

from contextlib import nullcontext
from types import SimpleNamespace
from datetime import datetime, timezone
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from schemas.output_schema import ComparisonResult
from tools.errors import ServiceError
from workflow.state import ComparisonRun


APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(autouse=True)
def local_model_available(monkeypatch):
    monkeypatch.setattr("tools.search_tool.ollama_status", lambda base_url, model: (True, "Connected - model installed"))


def start():
    return AppTest.from_file(str(APP), default_timeout=20).run()


def fill_form(app, a="Speaker One", b="Speaker Two"):
    app.text_input(key="product_a").set_value(a)
    app.text_input(key="product_b").set_value(b)
    app.button[0].click().run()


def test_initial_form_and_validation():
    app = start()
    assert not app.exception
    assert app.title[0].value == "CompareAI"
    assert app.session_state["statuses"] == dict.fromkeys(("research", "reviews", "decision"), "Waiting")
    fill_form(app, "Speaker One", "speaker ONE ")
    assert "different product names" in app.error[0].value
    assert "report" not in app.session_state
    app.button[1].click().run()
    assert not app.error
    assert all(not field.value for field in app.text_input)


def test_configuration_error_is_readable(monkeypatch, tmp_path):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr("config.ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr("streamlit.runtime.secrets.Secrets.load_if_toml_exists", lambda self: False)
    app = start()
    fill_form(app)
    assert "Streamlit secrets" in app.error[0].value
    assert set(app.session_state["statuses"].values()) == {"Waiting"}
    assert not app.exception


def test_report_links_rerun_cache_and_reset(monkeypatch):
    monkeypatch.setattr("config.load_settings", lambda _, **kw: SimpleNamespace(provider="groq", model="test", ollama_base_url=""))
    monkeypatch.setattr("tools.search_tool.Services", lambda _: nullcontext(object()))
    calls = []
    url = "https://example.com/speaker"
    collected = datetime.now(timezone.utc)

    def run(request, services, on_status):
        calls.append(request)
        for agent in ("research", "reviews", "decision"):
            on_status(agent, "Running")
            on_status(agent, "Completed")
        a, b = {"name": request.product_a}, {"name": request.product_b}
        fact = {"text": "12 hours", "source_urls": [url]}
        sources = [{"title": "Speaker specifications", "url": url}]
        report = ComparisonResult.model_validate({
            "research": {
                "a": {**a, "specifications": [{"attribute": "Battery life", "fact": fact}]},
                "b": b, "sources": sources,
            },
            "reviews": {"a": a, "b": b},
            "specifications": [{"attribute": "Battery life", "a": fact}],
            "recommendation": {"winner": "undetermined", "reason": "Missing specifications for Speaker Two."},
            "sources": sources,
        })
        return ComparisonRun(report, collected)

    monkeypatch.setattr("workflow.graph.run_comparison", run)
    app = start()
    fill_form(app)
    assert not app.exception and not app.error
    assert set(app.session_state["statuses"].values()) == {"Completed"}
    assert any("100%" in item.value for item in app.markdown)
    assert all("Insufficient evidence to choose" not in item.value for item in app.subheader)
    assert any("Suggested pick" in item.value and "Speaker One" in item.value for item in app.subheader)
    assert any("Best pick" in item.value and "%" in item.value for item in app.markdown)
    assert any(item.value.startswith("- Missing specifications") for item in app.markdown)
    assert any("Key strengths based on verified research" in item.value for item in app.caption)
    table = next(item.value for item in app.markdown if item.value.startswith("| Specification"))
    assert r"| Battery life | 12 hours \[1\] | Information unavailable |" in table
    assert app.get("link_button")[0].proto.url == url
    app.run()
    assert len(calls) == 1
    app.button[0].click().run()
    assert len(calls) == 1 and app.info
    assert set(app.session_state["statuses"].values()) == {"Waiting"}
    assert app.session_state["report"][0].researched_at == collected
    app.button[1].click().run()
    assert "report" not in app.session_state and not app.session_state["cache"]
    assert not app.exception
