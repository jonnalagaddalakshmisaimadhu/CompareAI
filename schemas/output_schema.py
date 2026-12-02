"""Public data models shared by the agents, workflow and dashboard."""

import re
import unicodedata
from typing import Annotated, Literal, Self, get_args
from urllib.parse import urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator


Preference = Literal["Best overall", "Budget-friendly", "Performance", "Build quality", "Value for money"]
PREFERENCES = get_args(Preference)
UNAVAILABLE = "Information unavailable"


def _clean_input(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    if any(unicodedata.category(char).startswith("C") or char in "<>`" for char in value):
        raise ValueError("Use plain, single-line text.")
    return " ".join(value.split())


def _web_url(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or any(c.isspace() or ord(c) < 32 or c == "\\" for c in value)
    ):
        raise ValueError("Sources must have valid HTTP or HTTPS web addresses.")
    return value


WebUrl = Annotated[str, Field(min_length=1, max_length=2048), AfterValidator(_web_url)]
Label = Annotated[str, Field(min_length=1, max_length=160)]
Description = Annotated[str, Field(min_length=1, max_length=2400)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ComparisonRequest(Record):
    product_a: str = Field(min_length=1, max_length=120)
    product_b: str = Field(min_length=1, max_length=120)
    budget: str | None = Field(default=None, max_length=80)
    preference: Preference = "Best overall"

    @field_validator("product_a", "product_b", mode="before")
    @classmethod
    def valid_product(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("Enter a product name.")
        value = _clean_input(value)
        if not any(char.isalnum() for char in value):
            raise ValueError("Enter a product name containing a letter or number.")
        return value

    @field_validator("budget", mode="before")
    @classmethod
    def valid_budget(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Enter a budget as an amount with an optional currency.")
        value = _clean_input(value)
        if not value:
            return None
        if not any(c in "123456789" for c in value) or re.search(r"[-−]\s*[$€£₹¥]?\s*\d", value):
            raise ValueError("Enter a positive budget, such as USD 500.")
        return value

    @model_validator(mode="after")
    def distinct_products(self) -> Self:
        if self.product_a.casefold() == self.product_b.casefold():
            raise ValueError("Enter two different product names.")
        return self


class Source(Record):
    url: WebUrl
    title: str = Field(min_length=1, max_length=500)


class Fact(Record):
    text: Description
    source_urls: list[WebUrl] = Field(min_length=1, max_length=24)


class Specification(Record):
    attribute: Label
    fact: Fact
    multiple_observations: bool = False


class ProductResearch(Record):
    name: Label
    brand: Fact | None = None
    model: Fact | None = None
    prices: list[Fact] = Field(default_factory=list)
    features: list[Fact] = Field(default_factory=list)
    specifications: list[Specification] = Field(default_factory=list)

    def facts(self) -> list[Fact]:
        return [f for f in [self.brand, self.model, *self.prices, *self.features] if f] + [
            spec.fact for spec in self.specifications
        ]


class ProductReviews(Record):
    name: Label
    advantages: list[Fact] = Field(default_factory=list)
    disadvantages: list[Fact] = Field(default_factory=list)
    problems: list[Fact] = Field(default_factory=list)
    satisfaction: Fact | None = None

    def facts(self) -> list[Fact]:
        return [*self.advantages, *self.disadvantages, *self.problems] + (
            [self.satisfaction] if self.satisfaction else []
        )


def _check_sources(facts: list[Fact], sources: list[Source]) -> None:
    cited = {url for fact in facts for url in fact.source_urls}
    if cited != {source.url for source in sources}:
        raise ValueError("Evidence and source references do not match.")


class ResearchResult(Record):
    a: ProductResearch
    b: ProductResearch
    sources: list[Source] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        _check_sources(self.a.facts() + self.b.facts(), self.sources)
        return self


class ReviewResult(Record):
    a: ProductReviews
    b: ProductReviews
    sources: list[Source] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        _check_sources(self.a.facts() + self.b.facts(), self.sources)
        return self


class ComparisonRow(Record):
    attribute: Label
    a: Fact | None = None
    b: Fact | None = None


class Verdict(Record):
    winner: Literal["a", "b", "tie", "undetermined"]
    reason: Description
    source_urls: list[WebUrl] = Field(default_factory=list)


class UseCase(Record):
    label: Label
    verdict: Verdict


class ComparisonResult(Record):
    research: ResearchResult
    reviews: ReviewResult
    specifications: list[ComparisonRow]
    value: Fact | None = None
    use_cases: list[UseCase] = Field(default_factory=list)
    recommendation: Verdict
    issues: list[Description] = Field(default_factory=list)
    sources: list[Source]

    @model_validator(mode="after")
    def validate_grounding(self) -> Self:
        sides = []
        for product, reviews in [(self.research.a, self.reviews.a), (self.research.b, self.reviews.b)]:
            if product.name != reviews.name:
                raise ValueError("Product and review evidence must describe the same product.")
            sides.append({url for fact in product.facts() + reviews.facts() for url in fact.source_urls})
        known = sides[0] | sides[1]
        if known != {s.url for s in self.sources}:
            raise ValueError("The final source list must match collected evidence.")
        for row in self.specifications:
            for fact, product in [(row.a, self.research.a), (row.b, self.research.b)]:
                if fact and not any(
                    row.attribute.casefold() == spec.attribute.casefold() and fact == spec.fact
                    for spec in product.specifications
                ):
                    raise ValueError("Comparison rows must reproduce collected specifications.")
        for verdict in [self.recommendation, *(case.verdict for case in self.use_cases)]:
            cited = set(verdict.source_urls)
            if not cited <= known or (verdict.winner != "undetermined" and any(not cited & s for s in sides)):
                raise ValueError("A comparison verdict requires collected evidence for both products.")
        if self.value:
            cited = set(self.value.source_urls)
            if not cited <= known or any(not cited & s for s in sides):
                raise ValueError("Value analysis requires evidence for both products.")
        return self
