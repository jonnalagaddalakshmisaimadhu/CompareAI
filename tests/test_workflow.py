"""Exercise the real LangGraph scheduler with local agent doubles."""

from datetime import timedelta
from threading import Barrier, Event, get_ident
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agents.decision_agent import DecisionAnalysis
from agents.research_agent import ResearchExtraction
from agents.review_agent import ReviewExtraction
from schemas.output_schema import (
    ComparisonRequest, ComparisonResult, Fact, ProductResearch, ProductReviews,
    ResearchResult, ReviewResult, Source, Verdict,
)
from tools.errors import ServiceError
from tools.search_tool import SearchHit
from workflow import graph


@pytest.fixture
def request_data():
    return ComparisonRequest(product_a="Alpha", product_b="Beta", preference="Build quality")


@pytest.fixture
def evidence(request_data):
    sources = [Source(title=name, url=f"https://example.org/{name.lower()}") for name in ("Alpha", "Beta")]
    products = [ProductResearch(name=s.title, brand=Fact(text=s.title, source_urls=[s.url])) for s in sources]
    research = ResearchResult(a=products[0], b=products[1], sources=sources)
    reviews = ReviewResult(
        a=ProductReviews(name=request_data.product_a), b=ProductReviews(name=request_data.product_b)
    )
    return ComparisonResult(
        research=research, reviews=reviews, sources=sources, specifications=[],
        recommendation=Verdict(winner="undetermined", reason="No build-quality evidence was found."),
    )


def test_parallel_branches_join_once_and_report_live_progress(monkeypatch, request_data, evidence):
    barrier = Barrier(2, timeout=8)
    ui_received_both_starts = Event()
    finished = set()
    events = []
    caller = get_ident()
    services = Mock()

    def branch(name, result):
        def collect(request, clients):
            assert request == request_data and clients is services
            barrier.wait()  # Sequential execution cannot pass this rendezvous.
            assert ui_received_both_starts.wait(timeout=8)
            finished.add(name)
            return result
        return collect

    def decide(request, research, reviews, clients):
        assert finished == {"research", "reviews"}
        assert research == evidence.research and reviews == evidence.reviews
        assert clients is services and request == request_data
        return evidence

    def on_status(agent, status):
        assert get_ident() == caller
        events.append((agent, status))
        if ("research", "Running") in events and ("reviews", "Running") in events:
            ui_received_both_starts.set()

    monkeypatch.setattr(graph, "run_research", branch("research", evidence.research))
    monkeypatch.setattr(graph, "run_reviews", branch("reviews", evidence.reviews))
    decision = Mock(side_effect=decide)
    monkeypatch.setattr(graph, "run_decision", decision)

    result = graph.run_comparison(request_data, services, on_status)
    decision.assert_called_once()
    assert result.report == evidence
    assert result.sources == [s.url for s in evidence.sources]
    assert result.researched_at.utcoffset() == timedelta(0)
    for agent in ("research", "reviews", "decision"):
        assert [status for name, status in events if name == agent] == ["Waiting", "Running", "Completed"]
    for agent in ("research", "reviews"):
        assert events.index((agent, "Completed")) < events.index(("decision", "Running"))


@pytest.mark.parametrize("failure, expected", [
    (ServiceError("The search service is rate limited."), "rate limited"),
    (TimeoutError("private transport details"), "timed out"),
    (RuntimeError("private transport details"), "could not finish"),
])
def test_failed_branch_blocks_decision(monkeypatch, request_data, evidence, failure, expected):
    monkeypatch.setattr(graph, "run_research", Mock(side_effect=failure))
    monkeypatch.setattr(graph, "run_reviews", Mock(return_value=evidence.reviews))
    decision = Mock()
    monkeypatch.setattr(graph, "run_decision", decision)
    events = []
    with pytest.raises(ServiceError, match=expected) as error:
        graph.run_comparison(request_data, Mock(), lambda *event: events.append(event))
    assert "private transport details" not in str(error.value)
    assert ("research", "Failed") in events
    assert ("reviews", "Completed") in events
    assert ("decision", "Running") not in events
    decision.assert_not_called()


def test_both_branches_can_fail_without_conflicting_state_updates(monkeypatch, request_data):
    monkeypatch.setattr(graph, "run_research", Mock(side_effect=ServiceError("Research failed.")))
    monkeypatch.setattr(graph, "run_reviews", Mock(side_effect=ServiceError("Reviews failed.")))
    with pytest.raises(ServiceError, match=r"Research failed\. Reviews failed\."):
        graph.run_comparison(request_data, Mock())


def test_wrong_product_evidence_stops_before_decision(monkeypatch, request_data, evidence):
    other = evidence.reviews.model_copy(update={"b": ProductReviews(name="A different model")})
    monkeypatch.setattr(graph, "run_research", Mock(return_value=evidence.research))
    monkeypatch.setattr(graph, "run_reviews", Mock(return_value=other))
    decision = Mock()
    monkeypatch.setattr(graph, "run_decision", decision)
    with pytest.raises(ServiceError, match="did not match"):
        graph.run_comparison(request_data, Mock())
    decision.assert_not_called()


@pytest.mark.parametrize("failure", ["invalid schema", "changed evidence", "decision timeout"])
def test_output_validation_controls_decision_completion(monkeypatch, request_data, evidence, failure):
    monkeypatch.setattr(graph, "run_research", Mock(return_value=evidence.research))
    monkeypatch.setattr(graph, "run_reviews", Mock(return_value=evidence.reviews))
    if failure == "invalid schema":
        # Simulate data that was modified after the initial schema check.
        verdict = Verdict(winner="a", reason="Unverified", source_urls=["https://example.org/unknown"])
        decision = Mock(return_value=evidence.model_copy(update={"recommendation": verdict}))
    elif failure == "changed evidence":
        altered = evidence.research.model_copy(update={"sources": list(reversed(evidence.sources))})
        decision = Mock(return_value=evidence.model_copy(update={"research": altered}))
    else:
        decision = Mock(side_effect=TimeoutError())
    monkeypatch.setattr(graph, "run_decision", decision)
    events = []
    with pytest.raises(ServiceError):
        graph.run_comparison(request_data, Mock(), lambda *event: events.append(event))
    assert [status for agent, status in events if agent == "decision"] == ["Waiting", "Running", "Failed"]


def test_invalid_request_is_rejected_before_any_agent_call(monkeypatch, request_data):
    research = Mock()
    monkeypatch.setattr(graph, "run_research", research)
    with pytest.raises(ValidationError):
        graph.run_comparison(request_data.model_copy(update={"product_b": "Alpha"}), Mock())
    research.assert_not_called()


def test_end_to_end_comparison_uses_real_agents_and_mocked_providers(request_data):
    """Exercise extraction, evidence citation and decision-making through the public entry point."""
    weights = {"Alpha": "225 g", "Beta": "340 g"}

    def search(query):
        name = next(name for name in weights if name in query)
        return [SearchHit(title=name, url=f"https://example.org/{name}", content=f"Weight: {weights[name]}.")]

    def generate(schema, instructions, payload):
        if schema is ReviewExtraction:
            return {"items": []}  # The snippets contain no customer feedback.
        if schema is ResearchExtraction:
            items = [
                {"product": record["product"], "field": "specification", "attribute": "Weight", "source_id": key,
                 "quote": weights[record["title"]]}
                for key, record in payload["sources"].items()
            ]
            return {"items": items}
        assert schema is DecisionAnalysis
        assert {entry["product"] for entry in payload["evidence"].values()} == {"a", "b"}
        return {"recommendation": {"winner": "undetermined", "text": "Weight alone cannot establish build quality.",
                                   "evidence_ids": list(payload["evidence"])}}

    services = Mock()
    services.search.side_effect = search
    services.generate.side_effect = generate
    report = graph.run_comparison(request_data, services).report
    row, = report.specifications
    assert (row.attribute, row.a.text, row.b.text) == ("Weight", "225 g", "340 g")
    assert set(report.recommendation.source_urls) == {"https://example.org/Alpha", "https://example.org/Beta"}
    assert report.recommendation.winner == "undetermined"
    assert report.reviews.a.satisfaction is None
    assert services.search.call_count == 4
    assert services.generate.call_count == 3
