"""Response models for the opt-in LLM stages.

system_prompt.md tells the model to answer with exactly these objects. The
provider validates the answer against them and then maps it into
AnalysisResult; a `reason` becomes an AnalysisWarning.
"""

from typing import Self

from pydantic import model_validator

from nlp_ta.schema import (
    ContractModel,
    SegmentNumber,
    SegmentSentiment,
    SentimentScore,
    SummarySentence,
)


class LlmSentimentResponse(ContractModel):
    overall: SentimentScore | None = None
    by_segment: tuple[SegmentSentiment, ...] = ()
    evidence_segments: tuple[SegmentNumber, ...] = ()
    reason: str | None = None

    @model_validator(mode="after")
    def _judgement_or_reason(self) -> Self:
        if self.overall is None and not self.reason:
            raise ValueError("an answer without an overall judgement must give a reason")
        if self.overall is not None and not self.evidence_segments:
            raise ValueError("an overall judgement must cite evidence_segments")
        return self


class LlmSummaryResponse(ContractModel):
    sentences: tuple[SummarySentence, ...] = ()
    reason: str | None = None

    @model_validator(mode="after")
    def _sentences_or_reason(self) -> Self:
        if not self.sentences and not self.reason:
            raise ValueError("an empty summary must give a reason")
        return self
