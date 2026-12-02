"""State shared between nodes and the validated snapshot returned to the UI."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from typing_extensions import TypedDict

from schemas.output_schema import ComparisonRequest, ComparisonResult, ResearchResult, ReviewResult


Agent = Literal["research", "reviews", "decision"]
Status = Literal["Waiting", "Running", "Completed", "Failed"]


@dataclass(frozen=True)
class ComparisonRun:
    report: ComparisonResult
    researched_at: datetime

    @property
    def research(self) -> ResearchResult:
        return self.report.research

    @property
    def reviews(self) -> ReviewResult:
        return self.report.reviews

    @property
    def sources(self) -> list[str]:
        return [source.url for source in self.report.sources]


class ComparisonState(TypedDict, total=False):
    request: ComparisonRequest
    researched_at: datetime
    research: ResearchResult
    reviews: ReviewResult
    research_error: str
    reviews_error: str
    decision_error: str
    report: ComparisonResult
    result: ComparisonRun
