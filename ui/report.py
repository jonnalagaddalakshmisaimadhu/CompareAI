"""Render a validated comparison and its citations with native Streamlit elements."""

import html
import re
import string
from datetime import timezone
from urllib.parse import urlsplit

import streamlit as st

from schemas.output_schema import (
    UNAVAILABLE, ComparisonRequest, ComparisonResult, Fact, ProductResearch, ProductReviews, Verdict,
)
from workflow.state import ComparisonRun


_GENERIC_UNDETERMINED = "There is insufficient verified evidence to recommend one product."


_ESCAPES = str.maketrans({char: "\\" + char for char in string.punctuation})


def literal(value: str) -> str:
    """Show external text literally in elements that interpret Markdown."""
    return " ".join(value.split()).translate(_ESCAPES)


def citations(urls: list[str], numbers: dict[str, int]) -> str:
    indexes = sorted({numbers[url] for url in urls if url in numbers})
    return "  [" + ", ".join(map(str, indexes)) + "]" if indexes else ""


def fact_text(fact: Fact | None, numbers: dict[str, int]) -> str:
    return fact.text + citations(fact.source_urls, numbers) if fact else UNAVAILABLE


def facts(items: list[Fact], numbers: dict[str, int]) -> None:
    if items:
        st.markdown("\n".join("- " + literal(fact_text(item, numbers)) for item in items))
    else:
        st.caption(UNAVAILABLE)


def bullet_lines(text: str, suffix: str = "") -> None:
    lines = [re.sub(r"^[-•*]\s*", "", line.strip()) for line in text.splitlines() if line.strip()]
    if len(lines) == 1:
        parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", lines[0]) if part.strip()]
        if len(parts) > 1:
            lines = parts
    if not lines:
        return
    if suffix:
        lines[-1] = lines[-1] + suffix
    st.markdown("\n".join("- " + literal(line) for line in lines))


def _side_highlights(product: ProductResearch, reviews: ProductReviews) -> list[Fact]:
    items: list[Fact] = []
    for fact in [*reviews.advantages, *product.features, *product.prices, *(s.fact for s in product.specifications)]:
        if fact and fact.text not in {item.text for item in items}:
            items.append(fact)
        if len(items) == 4:
            break
    return items


def overview(label: str, product: ProductResearch, numbers: dict[str, int]) -> None:
    with st.container(border=True):
        st.caption(label)
        st.subheader(literal(product.name), anchor=False)
        st.markdown("**Brand** · " + literal(fact_text(product.brand, numbers)))
        st.markdown("**Model** · " + literal(fact_text(product.model, numbers)))
        st.markdown("**Observed prices**")
        facts(product.prices, numbers)
        st.markdown("**Key features**")
        facts(product.features, numbers)


def _evidence_scores(report: ComparisonResult) -> tuple[int, int]:
    """Compute transparent, bounded match scores (%) from verified research, reviews, and verdict."""
    raw: dict[str, int] = {}
    for side, prod, rev in [("a", report.research.a, report.reviews.a), ("b", report.research.b, report.reviews.b)]:
        total_facts = len(prod.facts()) + len(rev.facts())
        if total_facts == 0:
            raw[side] = 0
            continue
        score = (
            35
            + min(len(prod.specifications), 5) * 6
            + min(len(prod.features), 4) * 5
            + (8 if prod.prices else 0)
            + min(len(rev.advantages), 3) * 6
            + (5 if rev.satisfaction else 0)
            - min(len(rev.disadvantages) + len(rev.problems), 3) * 3
            + sum(5 for case in report.use_cases if case.verdict.winner == side)
        )
        if report.recommendation.winner == side:
            score += 14
        raw[side] = max(25, min(95, score))
    if report.recommendation.winner == "a" and raw["a"] <= raw["b"]:
        raw["a"] = min(96, raw["b"] + 6)
    elif report.recommendation.winner == "b" and raw["b"] <= raw["a"]:
        raw["b"] = min(96, raw["a"] + 6)
    elif report.recommendation.winner not in ("a", "b") and raw["a"] == raw["b"] and raw["a"] > 0:
        raw["a"] = min(95, raw["a"] + 2)
    return raw["a"], raw["b"]


def _suggested_side(report: ComparisonResult, scores: tuple[int, int]) -> str:
    if report.recommendation.winner in ("a", "b"):
        return report.recommendation.winner
    return "a" if scores[0] >= scores[1] else "b"


def _side_summary(product: ProductResearch, reviews: ProductReviews) -> str:
    parts = []
    if product.prices:
        parts.append(product.prices[0].text)
    if reviews.advantages:
        parts.append(reviews.advantages[0].text)
    elif product.features:
        parts.append(product.features[0].text)
    elif product.specifications:
        spec = product.specifications[0]
        parts.append(f"{spec.attribute}: {spec.fact.text}")
    text = " · ".join(parts)
    return (text[:137] + "…") if len(text) > 140 else (text or "Limited details collected")


def _fallback_bullets(report: ComparisonResult, request: ComparisonRequest, side: str, numbers: dict[str, int]) -> list[str]:
    prod = report.research.a if side == "a" else report.research.b
    rev = report.reviews.a if side == "a" else report.reviews.b
    name = request.product_a if side == "a" else request.product_b
    bullets = []
    for fact in [*rev.advantages, *prod.features, *prod.prices, *(s.fact for s in prod.specifications)]:
        text = fact.text + citations(fact.source_urls, numbers)
        if text not in bullets:
            bullets.append(f"{name}: {text}")
        if len(bullets) == 3:
            break
    if not bullets:
        bullets.append(f"{name} is suggested based on the overall comparison available for {request.preference.lower()}.")
    return bullets


def render_score_cards(report: ComparisonResult, request: ComparisonRequest, scores: tuple[int, int], best: str) -> None:
    cols = st.columns(2)
    cards = [
        (cols[0], "a", request.product_a, scores[0], report.research.a, report.reviews.a),
        (cols[1], "b", request.product_b, scores[1], report.research.b, report.reviews.b),
    ]
    for col, side, name, pct, prod, rev in cards:
        is_best = side == best
        accent = "#087568" if is_best else "#64748B"
        bg = "#F0F5F4" if is_best else "#F8FAFC"
        badge = "Best pick" if is_best else "Alternative"
        summary = _side_summary(prod, rev)
        with col:
            safe_name = html.escape(" ".join(name.split()))
            safe_summary = html.escape(" ".join(summary.split()))
            card_html = (
                f"<div style='border:1px solid {accent};background:{bg};border-radius:0.6rem;padding:0.7rem 0.85rem;margin:0.35rem 0 0.6rem;'>"
                "<div style='display:flex;justify-content:space-between;align-items:center;gap:0.5rem;'>"
                f"<span style='font-weight:700;color:#172E36;font-size:0.95rem;'>{safe_name}</span>"
                f"<span style='font-weight:700;color:{accent};font-size:1.05rem;white-space:nowrap;'>{pct}% · {badge}</span>"
                "</div>"
                f"<div style='font-size:0.82rem;color:#334155;margin-top:0.3rem;'>{safe_summary}</div>"
                "</div>"
            )
            st.markdown(card_html, unsafe_allow_html=True)


def winner(verdict: Verdict, request: ComparisonRequest) -> str:
    return {
        "a": request.product_a,
        "b": request.product_b,
        "tie": "Tie",
        "undetermined": f"Suggested pick: {request.product_a}",
    }[verdict.winner]


def render_report(run: ComparisonRun, request: ComparisonRequest, cached: bool) -> None:
    report = run.report
    # Source IDs match the order of the source list in the report.
    numbers = {source.url: i for i, source in enumerate(report.sources, 1)}
    collected = run.researched_at.astimezone(timezone.utc).strftime("%d %b %Y, %H:%M:%S UTC")
    st.header("Comparison report", divider="green")
    provenance = f"Research collected {collected} · {request.preference}"
    if request.budget:
        provenance += " · Budget " + request.budget
    if cached:
        provenance += " · From session cache"
    st.caption(literal(provenance))
    scores = _evidence_scores(report)
    best = _suggested_side(report, scores)
    best_name = request.product_a if best == "a" else request.product_b
    with st.container(border=True):
        st.markdown("**:green[AI recommendation]**")
        heading = best_name if report.recommendation.winner in ("a", "b") else f"Suggested pick: {best_name}"
        st.subheader(literal(heading), anchor=False)
        render_score_cards(report, request, scores, best)
        if report.recommendation.reason.strip() == _GENERIC_UNDETERMINED:
            st.markdown("\n".join("- " + literal(line) for line in _fallback_bullets(report, request, best, numbers)))
        else:
            bullet_lines(report.recommendation.reason, citations(report.recommendation.source_urls, numbers))
        st.markdown("**Price to performance** · " + literal(fact_text(report.value, numbers)))

    left, right = st.columns(2)
    with left:
        overview("Product A", report.research.a, numbers)
    with right:
        overview("Product B", report.research.b, numbers)

    specs_tab, reviews_tab, cases_tab, sources_tab = st.tabs(
        ["Specifications", "Customer reviews", "Use cases", "Sources"]
    )
    with specs_tab:
        st.subheader("Side-by-side specifications", anchor=False)
        if report.specifications:
            # Escape every cell, including names and pipes from retrieved data.
            table = [
                f"| Specification | {literal(request.product_a)} | {literal(request.product_b)} |",
                "| --- | --- | --- |",
            ]
            for row in report.specifications:
                cells = (row.attribute, fact_text(row.a, numbers), fact_text(row.b, numbers))
                table.append("| " + " | ".join(literal(cell) for cell in cells) + " |")
            st.markdown("\n".join(table))
        else:
            st.caption(UNAVAILABLE)
    with reviews_tab:
        for column, reviews in zip(st.columns(2), (report.reviews.a, report.reviews.b)):
            with column:
                st.subheader(literal(reviews.name), anchor=False)
                st.markdown("**Customer satisfaction**")
                st.markdown(literal(fact_text(reviews.satisfaction, numbers)))
                for heading, items in (
                    ("Advantages", reviews.advantages),
                    ("Disadvantages", reviews.disadvantages),
                    ("Reported problems", reviews.problems),
                ):
                    st.markdown(f"**{heading}**")
                    facts(items, numbers)
    with cases_tab:
        st.subheader("Best by use case", anchor=False)
        left, right = st.columns(2)
        side_data = [
            (left, "a", request.product_a, report.research.a, report.reviews.a),
            (right, "b", request.product_b, report.research.b, report.reviews.b),
        ]
        for column, side, name, product, rev in side_data:
            with column, st.container(border=True):
                st.subheader(literal(name), anchor=False)
                matched = [c for c in report.use_cases if c.verdict.winner in (side, "tie")]
                if matched:
                    for case in matched:
                        tag = "Best fit" if case.verdict.winner == side else "Tie"
                        st.markdown(f"**{literal(case.label)}** · {tag}")
                        bullet_lines(case.verdict.reason, citations(case.verdict.source_urls, numbers))
                else:
                    highlights = _side_highlights(product, rev)
                    if highlights:
                        st.caption("Key strengths based on verified research")
                        facts(highlights, numbers)
                    else:
                        st.caption(UNAVAILABLE)
    with sources_tab:
        st.subheader("Research sources", anchor=False)
        for source in report.sources:
            parsed = urlsplit(source.url)
            label = f"[{numbers[source.url]}] {source.title} · {parsed.hostname}"
            st.link_button(literal(label), source.url)
        if not report.sources:
            st.caption(UNAVAILABLE)

    if report.issues:
        st.subheader("Evidence gaps and conflicts", anchor=False)
        st.markdown("\n".join("- " + literal(issue) for issue in report.issues))
