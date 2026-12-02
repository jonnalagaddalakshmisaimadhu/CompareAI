"""Agent 3 compares the two validated evidence sets and builds the final report."""

import re
from decimal import Decimal
from typing import Literal

from pydantic import Field

from agents.evidence import UNTRUSTED_DATA, Services, generate
from schemas.output_schema import (
    ComparisonRequest, ComparisonResult, ComparisonRow, Description, Fact, Label, ProductResearch,
    ProductReviews, Record, ResearchResult, ReviewResult, UseCase, Verdict,
)


class Analysis(Record):
    text: Description
    evidence_ids: list[str] = Field(max_length=12)


class Choice(Analysis):
    winner: Literal["a", "b", "tie", "undetermined"]


class UseCaseAnalysis(Record):
    label: Label
    choice: Choice


class DecisionAnalysis(Record):
    recommendation: Choice
    value: Analysis | None = None
    use_cases: list[UseCaseAnalysis] = Field(default_factory=list, max_length=4)
    issues: list[Analysis] = Field(default_factory=list, max_length=8)


class Evidence(Record):
    product: Literal["a", "b"]
    field: str
    fact: Fact


def _catalog(research: ResearchResult, reviews: ReviewResult) -> dict[str, Evidence]:
    evidence = {}
    for side, product, feedback in [("a", research.a, reviews.a), ("b", research.b, reviews.b)]:
        entries = [("brand", product.brand), ("model", product.model), ("satisfaction", feedback.satisfaction)]
        for label, facts in [
            ("price", product.prices), ("feature", product.features), ("advantage", feedback.advantages),
            ("disadvantage", feedback.disadvantages), ("problem", feedback.problems),
        ]:
            entries.extend((label, fact) for fact in facts)
        entries.extend((f"specification: {spec.attribute}", spec.fact) for spec in product.specifications)
        for index, (label, fact) in enumerate(entries, start=1):
            if fact:
                evidence[f"{side}{index}"] = Evidence(product=side, field=label, fact=fact)
    return evidence


def _num_tokens(text: str) -> set[Decimal]:
    tokens = set()
    for match in re.findall(r"(?<!\w)\d+(?:,\d{3})*(?:\.\d+)?(?!\w)", text):
        try:
            tokens.add(Decimal(match.replace(",", "")).normalize())
        except Exception:
            pass
    return tokens


def _references(
    analysis: Analysis, evidence: dict[str, Evidence], request: ComparisonRequest | None = None,
) -> list[Evidence]:
    if any(key not in evidence for key in analysis.evidence_ids):
        return []
    refs = [evidence[key] for key in dict.fromkeys(analysis.evidence_ids)]
    # Protect measurements from being invented even when citation IDs are real.
    available = {n for ref in refs for n in _num_tokens(ref.fact.text)}
    if request is not None:
        available.update(_num_tokens(f"{request.product_a} {request.product_b}"))
    if not _num_tokens(analysis.text) <= available:
        return []
    return refs


_CURRENCY = r"(?:USD|EUR|GBP|INR|CAD|AUD|JPY|CHF|CNY|NZD|SGD|AED|BRL|MXN|ZAR|US\$|CA\$|AU\$|RS\.?|[€£₹$])"
_AMOUNT = r"\d+(?:,\d{3})*(?:\.\d+)?"
_MONEY = re.compile(rf"(?<!\w)({_CURRENCY})\s*({_AMOUNT})(?!\d|[.,]\d)", re.I)
_SYMBOLS = {
    "$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "RS": "INR", "RS.": "INR",
    "US$": "USD", "CA$": "CAD", "AU$": "AUD",
}


def _prices(text: str) -> list[tuple[str, Decimal]]:
    text = re.sub(rf"(?<![\w.,])({_AMOUNT})\s+({_CURRENCY})(?!\w)", r"\2 \1", text.upper())
    return [
        (_SYMBOLS.get(currency, currency), Decimal(amount.replace(",", "")))
        for currency, amount in _MONEY.findall(text)
    ]


def _compatible_prices(refs: list[Evidence]) -> bool:
    currencies = [
        {currency for ref in refs if ref.product == side and ref.field == "price"
         for currency, _ in _prices(ref.fact.text)}
        for side in ("a", "b")
    ]
    return len(currencies[0]) == 1 and currencies[0] == currencies[1]


def _urls(references: list[Evidence]) -> list[str]:
    return list(dict.fromkeys(url for entry in references for url in entry.fact.source_urls))


def _undetermined() -> Verdict:
    return Verdict(winner="undetermined", reason="There is insufficient verified evidence to recommend one product.")


def _verdict(choice: Choice, evidence: dict[str, Evidence], request: ComparisonRequest | None = None) -> Verdict:
    refs = _references(choice, evidence, request)
    comparable_sides = {ref.product for ref in refs if ref.field not in {"brand", "model"}}
    if not refs or (choice.winner != "undetermined" and comparable_sides != {"a", "b"}):
        return _undetermined()
    return Verdict(winner=choice.winner, reason=choice.text, source_urls=_urls(refs))


def _value(analysis: Analysis | None, evidence: dict[str, Evidence], request: ComparisonRequest | None = None) -> Fact | None:
    if analysis is None:
        return None
    refs = _references(analysis, evidence, request)
    if not _compatible_prices(refs):
        return None
    for side in ("a", "b"):
        fields = {ref.field for ref in refs if ref.product == side}
        if "price" not in fields or not (fields - {"brand", "model", "price"}):
            return None
    return Fact(text=analysis.text, source_urls=_urls(refs))


def _specifications(research: ResearchResult) -> list[ComparisonRow]:
    tables = [{spec.attribute.casefold(): spec for spec in side.specifications} for side in (research.a, research.b)]
    rows = []
    for key in dict.fromkeys([*tables[0], *tables[1]]):
        a, b = tables[0].get(key), tables[1].get(key)
        rows.append(ComparisonRow(attribute=(a or b).attribute, a=a.fact if a else None, b=b.fact if b else None))
    return rows


def _issues(product: ProductResearch, feedback: ProductReviews) -> list[str]:
    issues = []
    if not product.facts():
        issues.append(f"No verified product details were found for {product.name}.")
    if not product.prices:
        issues.append(f"Current price for {product.name}: Information unavailable.")
    if not feedback.facts():
        issues.append(f"Customer feedback for {product.name}: Information unavailable.")
    if len(product.prices) > 1:
        issues.append(f"Multiple prices were reported for {product.name}. Check the seller, currency and variant.")
    for spec in product.specifications:
        if spec.multiple_observations:
            issues.append(f"Sources give multiple observations for {product.name} ({spec.attribute}). Check the variant and test conditions.")
    return issues


def run_decision(
    request: ComparisonRequest, research: ResearchResult, reviews: ReviewResult, services: Services,
) -> ComparisonResult:
    evidence = _catalog(research, reviews)
    issues = _issues(research.a, reviews.a) + _issues(research.b, reviews.b)
    verdict, value, use_cases = _undetermined(), None, []

    if {entry.product for entry in evidence.values()} == {"a", "b"}:
        analysis = generate(
            services, DecisionAnalysis,
            UNTRUSTED_DATA + """
You are the comparison analyst. Use only the supplied evidence entries. Each statement
must cite its supporting evidence_ids (exact keys like "a1", "b2"). Address the user's
selected preference and budget. Do not infer model identity or mix currencies, regions,
editions or quantities.
- Recommendation: Whenever BOTH products have verified features, specs, prices, or customer
  reviews, ALWAYS weigh the trade-offs for the user's preference and budget and select the
  stronger winner ("a" or "b")—even when both have drawbacks. Always include non-brand
  evidence_ids from BOTH products (and include the winner's price evidence_id whenever a
  budget is set). Do NOT return "undetermined" when both products have usable evidence.
  Write recommendation.text as 3 to 4 short bullet points (each starting with "- ") covering:
  why the winner fits best, key advantages over the other product, price/budget fit, and
  main caveat.
- Value (price-to-performance): Whenever both products have a price in the same currency
  AND at least one feature, spec, or review entry each, ALWAYS populate value summarizing
  price-to-performance, citing both price evidence_ids and feature/spec/review IDs from both.
- Use cases: Populate 2 to 4 relevant use_cases when evidence supports both sides, with at
  least one use case favoring "a" and at least one favoring "b". Cite evidence_ids from BOTH
  products in every use case.
- Issues: Flag missing details, price differences, or unresolved discrepancies.
- Grounding: Write concise plain text without URLs, Markdown bold/headings, or numbered lists
  (1., 2.). Refer to Product A and Product B. Do NOT write any numbers, counts, percentages,
  years, or prices unless those exact values appear in your cited evidence_ids. Do not convert
  currencies. When a budget is specified, cite an eligible offer for each suggested winner.
""", {"request": request.model_dump(), "evidence": {
                key: item.model_dump(exclude={"fact": {"source_urls"}}) for key, item in evidence.items()
            }},
        )
        choice = analysis.recommendation
        verdict = _verdict(choice, evidence, request)
        refs = _references(choice, evidence, request)
        price_only = bool(refs) and all(ref.field in {"price", "brand", "model"} for ref in refs)
        if (price_only or request.preference in {"Budget-friendly", "Value for money"}) and not _compatible_prices(refs):
            verdict = _undetermined()
        if request.budget and verdict.winner != "undetermined":
            budget = _prices(request.budget.upper())
            sides = ("a", "b") if verdict.winner == "tie" else (verdict.winner,)
            for side in sides:
                offers = [p for ref in refs if ref.product == side and ref.field == "price"
                          for p in _prices(ref.fact.text)]
                if len(budget) != 1 or not any(c == budget[0][0] and v <= budget[0][1] for c, v in offers):
                    verdict = _undetermined()
                    issues.append("A price within the stated budget could not be verified in the same currency.")
                    break
        value = _value(analysis.value, evidence, request)
        for case in analysis.use_cases:
            choice = _verdict(case.choice, evidence, request)
            if choice.source_urls:
                use_cases.append(UseCase(label=case.label, verdict=choice))
        issues.extend(issue.text for issue in analysis.issues if _references(issue, evidence, request))
    sources = {source.url: source for source in [*research.sources, *reviews.sources]}
    return ComparisonResult(
        research=research, reviews=reviews, specifications=_specifications(research),
        value=value, use_cases=use_cases, recommendation=verdict,
        issues=list(dict.fromkeys(issues)), sources=list(sources.values()),
    )
