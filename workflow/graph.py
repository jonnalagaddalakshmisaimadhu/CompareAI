"""Fork independent research, join the results, and validate the decision."""

from collections.abc import Callable
from datetime import datetime, timezone
from typing import TypeVar

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from agents.decision_agent import run_decision
from agents.evidence import Services
from agents.research_agent import run_research
from agents.review_agent import run_reviews
from schemas.output_schema import ComparisonRequest, ComparisonResult, ResearchResult, ReviewResult
from tools.errors import ServiceError
from workflow.state import Agent, ComparisonRun, ComparisonState, Status


Model = TypeVar("Model", bound=BaseModel)
StatusCallback = Callable[[Agent, Status], None]


def _validated(schema: type[Model], value: object) -> Model:
    # Pydantic accepts existing instances by default. Recheck their contents too.
    if isinstance(value, BaseModel):
        value = value.model_dump()
    return schema.model_validate(value)


def _safe_message(error: Exception) -> str:
    if isinstance(error, ServiceError):
        return str(error)
    if isinstance(error, TimeoutError):
        return "The request timed out. Please try again."
    if isinstance(error, ValidationError):
        return "The agent returned an invalid response. Please try again."
    return "The agent could not finish this comparison. Please try again."


def _collect(
    agent: Agent,
    schema: type[ResearchResult] | type[ReviewResult],
    operation: Callable[[ComparisonRequest, Services], ResearchResult | ReviewResult],
    request: ComparisonRequest,
    services: Services,
) -> dict:
    writer = get_stream_writer()
    writer((agent, "Running"))
    try:
        evidence = _validated(schema, operation(request, services))
        if (evidence.a.name, evidence.b.name) != (request.product_a, request.product_b):
            raise ServiceError("The evidence did not match the requested products. Please try again.")
    except Exception as error:
        writer((agent, "Failed"))
        return {f"{agent}_error": _safe_message(error)}
    writer((agent, "Completed"))
    return {agent: evidence}


def build_graph(services: Services):
    """Compile a graph scoped to the current request's service clients."""
    def research(state: ComparisonState):
        return _collect("research", ResearchResult, run_research, state["request"], services)

    def reviews(state: ComparisonState):
        return _collect("reviews", ReviewResult, run_reviews, state["request"], services)

    def decide(state: ComparisonState):
        # Both branches have settled. A failed prerequisite leaves the decision waiting.
        if state.get("research_error") or state.get("reviews_error"):
            return {}
        writer = get_stream_writer()
        writer(("decision", "Running"))
        try:
            report = run_decision(state["request"], state["research"], state["reviews"], services)
        except Exception as error:
            writer(("decision", "Failed"))
            return {"decision_error": _safe_message(error)}
        return {"report": report}

    def validate(state: ComparisonState):
        if "report" not in state:
            return {}
        writer = get_stream_writer()
        try:
            report = _validated(ComparisonResult, state["report"])
            if report.research != state["research"] or report.reviews != state["reviews"]:
                raise ServiceError("The decision did not preserve the collected evidence. Please try again.")
            result = ComparisonRun(report=report, researched_at=state["researched_at"])
        except Exception as error:
            writer(("decision", "Failed"))
            return {"decision_error": _safe_message(error)}
        writer(("decision", "Completed"))
        return {"result": result}

    graph = StateGraph(ComparisonState)
    graph.add_node("research_agent", research)
    graph.add_node("review_agent", reviews)
    graph.add_node("decision_agent", decide)
    graph.add_node("validate_output", validate)
    graph.add_edge(START, "research_agent")
    graph.add_edge(START, "review_agent")
    graph.add_edge(["research_agent", "review_agent"], "decision_agent")
    graph.add_edge("decision_agent", "validate_output")
    graph.add_edge("validate_output", END)
    return graph.compile()


def run_comparison(
    request: ComparisonRequest,
    services: Services,
    on_status: StatusCallback | None = None,
) -> ComparisonRun:
    """Run once. Dispatch worker status events on the caller's thread for Streamlit."""
    request = _validated(ComparisonRequest, request)
    state: ComparisonState = {"request": request, "researched_at": datetime.now(timezone.utc)}
    if on_status is not None:
        for agent in ("research", "reviews", "decision"):
            on_status(agent, "Waiting")

    events = build_graph(services).stream(state, stream_mode=["custom", "values"], version="v2")
    for event in events:
        if event["type"] == "values":
            state = event["data"]
        elif on_status is not None:
            on_status(*event["data"])

    if "result" in state:
        return state["result"]
    messages = [
        message for message in (
            state.get("research_error"), state.get("reviews_error"), state.get("decision_error")
        ) if message
    ]
    raise ServiceError(" ".join(dict.fromkeys(messages)) or "The workflow did not produce a comparison.")
