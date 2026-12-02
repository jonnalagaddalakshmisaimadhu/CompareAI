"""Agent 2 independently researches documented customer experiences."""

from collections import defaultdict
from typing import Literal

from pydantic import Field

from agents.evidence import (
    EXTRACTION_RULES, Passage, Services, cited_sources, coalesce, combine,
    extraction_input, generate, search_evidence, verified_fact,
)
from schemas.output_schema import ComparisonRequest, Fact, ProductReviews, Record, ReviewResult


class ReviewItem(Passage):
    field: Literal["advantage", "disadvantage", "problem", "satisfaction"]


class ReviewExtraction(Record):
    items: list[ReviewItem] = Field(max_length=24)


def run_reviews(request: ComparisonRequest, services: Services) -> ReviewResult:
    records, sources = search_evidence(request, services, "customer reviews rating pros cons problems")
    grouped: dict[str, dict[str, list[Fact]]] = {"a": defaultdict(list), "b": defaultdict(list)}
    if records:
        extracted = generate(
            services, ReviewExtraction,
            EXTRACTION_RULES + """
For BOTH product "a" and product "b", extract documented customer or owner feedback when present:
1. advantage: strengths and praised qualities reported by owners/buyers.
2. disadvantage: drawbacks, trade-offs, or minor complaints reported by owners/buyers.
3. problem: recurring defects, failures, or reliability complaints.
4. satisfaction: explicit aggregate owner rating, recommendation percentage, or sentiment summary
   (preserve the scale, sample size, and context if given; never invent numbers).
Skip pure marketing copy or single unsupported anecdotes for problems.
""", extraction_input(request, records),
        )
        for item in extracted.items:
            fact = verified_fact(item, records)
            if fact:
                grouped[item.product][item.field].append(fact)

    def product(side: str, name: str) -> ProductReviews:
        fields = grouped[side]
        return ProductReviews(
            name=name, advantages=coalesce(fields["advantage"]), disadvantages=coalesce(fields["disadvantage"]),
            problems=coalesce(fields["problem"]), satisfaction=combine(fields["satisfaction"]),
        )

    a, b = product("a", request.product_a), product("b", request.product_b)
    return ReviewResult(a=a, b=b, sources=cited_sources(a.facts() + b.facts(), sources.values()))
