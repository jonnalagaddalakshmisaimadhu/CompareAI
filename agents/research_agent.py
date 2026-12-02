"""Agent 1 extracts exact product facts from current search evidence."""

from collections import defaultdict
import re
from typing import Literal

from pydantic import Field

from agents.evidence import (
    EXTRACTION_RULES, Passage, Services, cited_sources, coalesce, combine,
    extraction_input, generate, search_evidence, verified_fact,
)
from schemas.output_schema import ComparisonRequest, Fact, ProductResearch, Record, ResearchResult, Specification


class ResearchItem(Passage):
    field: Literal["brand", "model", "price", "feature", "specification"]
    attribute: str = Field(
        max_length=100,
        description=(
            "Specific attribute name (for example 'Battery life', 'Weight', or 'Storage') when "
            "field is 'specification'; never write the word 'specification' or the measured value. "
            "Set to '' for brand, model, price, and feature."
        ),
    )


class ResearchExtraction(Record):
    items: list[ResearchItem] = Field(max_length=24)


_SPEC_ALIASES = {
    "battery": "Battery life",
    "battery life": "Battery life",
    "bluetooth": "Bluetooth",
    "bluetooth version": "Bluetooth",
    "audio codec": "Audio codecs",
    "audio codecs": "Audio codecs",
    "supported codecs": "Audio codecs",
    "driver": "Drivers",
    "drivers": "Drivers",
    "driver type": "Drivers",
    "driver size": "Drivers",
    "processor": "Processor",
    "chip": "Processor",
    "chipset": "Processor",
    "display": "Display",
    "screen": "Display",
    "ram": "Memory",
    "memory": "Memory",
    "storage": "Storage",
    "water resistance": "Water resistance",
    "ip rating": "Water resistance",
    "noise cancellation": "Noise cancellation",
    "noise cancellation rating": "Noise cancellation",
    "anc": "Noise cancellation",
}


def _spec_label(raw: str, fact_text: str) -> tuple[str, str]:
    attr = raw.strip()
    if attr.casefold() in {"specification", "spec", "specs"}:
        for sep in (" | ", ": "):
            if sep in fact_text:
                attr = fact_text.split(sep, 1)[0].strip()[:100]
                break
    base = re.sub(r"\s*\([^)]*\)\s*$", "", attr).strip() or attr
    canonical = _SPEC_ALIASES.get(base.casefold()) or _SPEC_ALIASES.get(attr.casefold()) or base
    return canonical.casefold(), canonical


def run_research(request: ComparisonRequest, services: Services) -> ResearchResult:
    records, sources = search_evidence(request, services, "specifications features current price")
    grouped: dict[str, dict[str, list[Fact]]] = {"a": defaultdict(list), "b": defaultdict(list)}
    specs: dict[str, dict[str, list[Fact]]] = {"a": defaultdict(list), "b": defaultdict(list)}
    labels: dict[str, str] = {}
    if records:
        extracted = generate(
            services, ResearchExtraction,
            EXTRACTION_RULES + """
Cover BOTH product "a" and product "b" evenly (up to 7 items per product, no duplicates):
1. price (ALWAYS extract current retail price with currency symbol/code for each product when
   present in its sources, attribute="").
2. brand and model (short verbatim brand/model name from title or content, attribute="").
3. specification (3 to 4 comparable specs such as Battery life, Weight, Connectivity,
   Drivers, or Water resistance): put a short shared spec name in attribute (identical label
   for both products, without parenthetical notes) and copy the spec value into quote.
4. feature (1 to 2 notable capabilities, attribute="").
""", extraction_input(request, records),
        )
        for item in extracted.items:
            fact = verified_fact(item, records)
            if not fact:
                continue
            if item.field == "specification":
                if item.attribute and not fact.text.rstrip().endswith(":"):
                    key, label = _spec_label(item.attribute, fact.text)
                    labels.setdefault(key, label)
                    specs[item.product][key].append(fact)
            else:
                grouped[item.product][item.field].append(fact)

    def product(side: str, name: str) -> ProductResearch:
        fields = grouped[side]
        return ProductResearch(
            name=name, brand=combine(fields["brand"]), model=combine(fields["model"]),
            prices=coalesce(fields["price"]), features=coalesce(fields["feature"]),
            specifications=[
                Specification(attribute=labels[key], fact=fact, multiple_observations=len(coalesce(observations)) > 1)
                for key, observations in specs[side].items() if (fact := combine(observations))
            ],
        )

    a, b = product("a", request.product_a), product("b", request.product_b)
    return ResearchResult(a=a, b=b, sources=cited_sources(a.facts() + b.facts(), sources.values()))
