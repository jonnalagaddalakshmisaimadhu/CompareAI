"""Streamlit entry point. Run with `streamlit run app.py`."""

from collections import OrderedDict
from datetime import datetime, timedelta, timezone

import streamlit as st
from pydantic import ValidationError

from config import load_settings
from schemas.output_schema import PREFERENCES, ComparisonRequest
from tools.errors import ServiceError
from tools.search_tool import Services, ollama_status

probe_ollama = st.cache_data(ttl=10, max_entries=8, show_spinner=False)(ollama_status)
from ui.report import literal, render_report
from workflow.graph import run_comparison


AGENTS = {
    "research": ("Product research", "Models, prices and specifications"),
    "reviews": ("Customer reviews", "Owner feedback and recurring issues"),
    "decision": ("Comparison and decision", "Trade-offs and recommendation"),
}
STATUS_COLORS = {"Waiting": "gray", "Running": "blue", "Completed": "green", "Failed": "red"}
RING_COLORS = {
    "Waiting": ("#94A3B8", "#E2E8F0", "Ready"),
    "Running": ("#2563EB", "#DBEAFE", "Running…"),
    "Completed": ("#087568", "#D1FAE5", "Completed"),
    "Failed": ("#DC2626", "#FEE2E2", "Failed"),
}
CACHE_AGE = timedelta(minutes=15)
CACHE_SIZE = 4


def reset() -> None:
    for key in ("product_a", "product_b", "budget", "preference", "cache", "report", "error", "statuses"):
        st.session_state.pop(key, None)


def _overall_progress(statuses: dict[str, str]) -> tuple[int, str]:
    values = list(statuses.values())
    if all(s == "Completed" for s in values):
        return 100, "Completed"
    pct = sum(33 if s == "Completed" else 16 if s == "Running" else 0 for s in values)
    if "Failed" in values:
        return pct, "Failed"
    if "Running" in values:
        return max(pct, 8), "Running"
    return pct, "Waiting"


def render_ring(slot, statuses: dict[str, str]) -> None:
    pct, overall = _overall_progress(statuses)
    accent, track, caption = RING_COLORS[overall]
    spin = (
        f"<div style='position:absolute;inset:-4px;border-radius:50%;border:3px solid transparent;"
        f"border-top-color:{accent};animation:compareai-spin 1s linear infinite;'></div>"
        if overall == "Running"
        else ""
    )
    ring_html = (
        "<style>@keyframes compareai-spin{to{transform:rotate(360deg);}}</style>"
        "<div style='display:flex;justify-content:center;margin:0.25rem 0 0.85rem;'>"
        f"<div style='position:relative;width:96px;height:96px;border-radius:50%;"
        f"background:conic-gradient({accent} {pct}%, {track} 0);display:flex;align-items:center;justify-content:center;'>"
        f"{spin}"
        "<div style='width:74px;height:74px;border-radius:50%;background:#FFFFFF;display:flex;"
        "flex-direction:column;align-items:center;justify-content:center;box-shadow:inset 0 0 0 1px #E4EFED;'>"
        f"<span style='font-size:1.25rem;font-weight:700;color:{accent};line-height:1.1;'>{pct}%</span>"
        f"<span style='font-size:0.7rem;font-weight:600;color:#475569;margin-top:2px;'>{caption}</span>"
        "</div></div></div>"
    )
    slot.markdown(ring_html, unsafe_allow_html=True)


def activity(slots: dict, agent: str, status: str) -> None:
    st.session_state.statuses[agent] = status
    if "_ring" in slots:
        render_ring(slots["_ring"], st.session_state.statuses)
    if "_bar" in slots and status != "Waiting":
        pct, overall = _overall_progress(st.session_state.statuses)
        msg = (
            "Comparison failed."
            if overall == "Failed"
            else "Comparison complete (100%)"
            if overall == "Completed"
            else f"Researching and comparing products… {pct}%"
        )
        slots["_bar"].progress(pct / 100, text=msg)
    slots[agent].markdown(f":{STATUS_COLORS[status]}-badge[{status}] {AGENTS[agent][1]}")


def compare(slots: dict) -> None:
    state = st.session_state
    try:
        request = ComparisonRequest(
            product_a=state.product_a,
            product_b=state.product_b,
            budget=state.budget.strip() or None,
            preference=state.preference,
        )
    except ValidationError as exc:
        messages = []
        for error in exc.errors(include_input=False, include_context=False, include_url=False):
            field = " ".join(str(part).replace("_", " ") for part in error["loc"]).capitalize()
            detail = error["msg"].removeprefix("Value error, ")
            messages.append(f"{field} — {detail}" if field else detail)
        state.error = " ".join(messages)
        return

    try:
        secrets = st.secrets if st.secrets.load_if_toml_exists() else None
        settings = load_settings(secrets)
    except ServiceError as exc:
        state.error = str(exc)
        return
    key = (settings.provider, settings.model, settings.ollama_base_url, request.product_a, request.product_b, request.budget, request.preference)
    cache = state.cache
    cutoff = datetime.now(timezone.utc) - CACHE_AGE
    for expired in [k for k, value in cache.items() if value.researched_at < cutoff]:
        del cache[expired]
    if key in cache:
        cache.move_to_end(key)
        state.report = (cache[key], request, True)
        return

    try:
        if settings.provider == "ollama":
            available, message = probe_ollama(settings.ollama_base_url, settings.model)
            if not available:
                raise ServiceError(message)
        if "_bar" in slots:
            slots["_bar"].progress(0.05, text="Starting comparison… 5%")
        with Services(settings) as services:
            result = run_comparison(
                request, services, on_status=lambda agent, status: activity(slots, agent, status)
            )
    except ServiceError as exc:
        state.error = str(exc)
        return
    except Exception:
        # Arbitrary provider errors may contain request headers or retrieved text.
        state.error = "The comparison could not finish. Check your configuration and try again."
        return
    finally:
        if "_bar" in slots:
            slots["_bar"].empty()

    cache[key] = result
    if len(cache) > CACHE_SIZE:
        cache.popitem(last=False)
    state.report = (result, request, False)


def main() -> None:
    st.set_page_config(page_title="CompareAI", page_icon="⚖️", layout="wide")
    with st.sidebar:
        st.subheader("Language model")
        try:
            secrets = st.secrets if st.secrets.load_if_toml_exists() else None
            selected = load_settings(secrets, require_keys=False)
            st.text(f"{selected.provider.title()} · {selected.model}")
            if selected.provider == "ollama":
                ok, detail = probe_ollama(selected.ollama_base_url, selected.model)
                (st.success if ok else st.warning)(detail)
        except ServiceError as exc:
            st.error(str(exc))
    st.title("CompareAI", icon=":material/compare:")
    st.markdown("Intelligent Multi-Agent Product Comparison System")
    st.divider()
    state = st.session_state
    state.setdefault("statuses", dict.fromkeys(AGENTS, "Waiting"))
    state.setdefault("cache", OrderedDict())
    brief, execution = st.columns([3, 2], gap="large")
    with brief, st.form("comparison"):
        st.subheader("Comparison brief", anchor=False)
        st.caption("Include the exact model or variant for each product.")
        left, right = st.columns(2)
        left.text_input("Product A", key="product_a", max_chars=120, placeholder="e.g. Sony WH-1000XM5")
        right.text_input("Product B", key="product_b", max_chars=120, placeholder="e.g. Bose QuietComfort Ultra")
        left, right = st.columns(2)
        left.text_input("Budget (optional)", key="budget", max_chars=80, placeholder="e.g. USD 350")
        right.selectbox("Comparison preference", PREFERENCES, key="preference")
        primary, secondary = st.columns([2, 1])
        with primary:
            submitted = st.form_submit_button(
                "Compare Products", type="primary", icon=":material/compare_arrows:", width="stretch"
            )
        with secondary:
            st.form_submit_button("Reset", on_click=reset, width="stretch")

    if submitted:
        state.pop("report", None)
        state.pop("error", None)
        state.statuses = dict.fromkeys(AGENTS, "Waiting")
    slots = {}
    with execution, st.container(border=True):
        st.subheader("Agent activity", anchor=False)
        slots["_ring"] = st.empty()
        render_ring(slots["_ring"], state.statuses)
        for agent, (label, _) in AGENTS.items():
            st.markdown(f"**{label}**")
            slots[agent] = st.empty()
            activity(slots, agent, state.statuses[agent])

    slots["_bar"] = st.empty()
    if submitted:
        compare(slots)
    if state.get("error"):
        st.error(literal(state.error))
    if state.get("report"):
        result, request, cached = state.report
        if cached:
            st.info("Showing recent research from this session. No new agent run was needed.")
        render_report(result, request, cached)


if __name__ == "__main__":
    main()
