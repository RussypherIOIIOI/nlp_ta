"""Typed result of one transcript analysis.

AnalysisResult is the contract between the core pipeline and every caller:
the command line, the service API and any desktop client. It replaces the
untyped dictionary the legacy application passed between its engine and its
window. Every model forbids unknown fields, so a misspelt key fails loudly
instead of being silently dropped.

Regenerate the committed JSON Schema after changing a model:

    uv run python -m nlp_ta.schema > schema/analysis_result.schema.json
"""

from __future__ import annotations

import json
from enum import IntEnum, StrEnum
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    StringConstraints,
    model_validator,
)

SCHEMA_VERSION = "1.0"

# A BCP 47 subset: a 2 or 3 letter primary language subtag, then optional
# script, region or variant subtags ("en", "pt-BR", "zh-Hans", "sr-Latn-RS").
LanguageTag = Annotated[str, StringConstraints(pattern=r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$")]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]
Polarity = Annotated[float, Field(ge=-1.0, le=1.0)]


def _is_file_name(value: str) -> str:
    # Results may be stored or shared. A full path can expose a user name or
    # folder layout, so only the file name itself is allowed.
    if not value or "/" in value or "\\" in value or value in {".", ".."}:
        raise ValueError("source_name must be a file name, not a path")
    return value


FileName = Annotated[str, AfterValidator(_is_file_name)]


class _Model(BaseModel):
    # allow_inf_nan=False: pydantic would otherwise accept inf and serialise it
    # as null, which neither round-trips nor matches the committed schema.
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class SourceFormat(StrEnum):
    TXT = "txt"
    VTT = "vtt"
    SRT = "srt"
    CSV = "csv"
    JSON = "json"
    AUDIO = "audio"


class LanguageTier(IntEnum):
    """How much of the pipeline is validated for a language."""

    FULL = 1
    PARTIAL = 2
    TRANSCRIPTION_ONLY = 3
    UNSUPPORTED = 4


class Segment(_Model):
    index: NonNegativeInt
    speaker: str | None = None
    text: str
    start_seconds: NonNegativeFloat | None = None
    end_seconds: NonNegativeFloat | None = None
    language: LanguageTag | None = None

    @model_validator(mode="after")
    def _end_not_before_start(self) -> Segment:
        if (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.end_seconds < self.start_seconds
        ):
            raise ValueError("end_seconds must not be earlier than start_seconds")
        return self


class Transcript(_Model):
    source_name: FileName
    source_format: SourceFormat
    segments: list[Segment]

    def speakers(self) -> list[str]:
        """Speaker labels in order of first appearance."""
        seen: dict[str, None] = {}
        for segment in self.segments:
            if segment.speaker:
                seen.setdefault(segment.speaker, None)
        return list(seen)

    def full_text(self) -> str:
        return "\n".join(segment.text for segment in self.segments)


class LanguageDetection(_Model):
    language: LanguageTag
    confidence: Probability
    tier: LanguageTier
    detector: str


class RedactionReport(_Model):
    """What was masked, by type. Never holds the original text."""

    applied: bool
    counts: dict[str, NonNegativeInt] = Field(default_factory=dict)


class SentimentLabel(StrEnum):
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"


class SentimentScore(_Model):
    label: SentimentLabel
    polarity: Polarity
    confidence: Probability


class SegmentSentiment(_Model):
    segment_index: NonNegativeInt
    sentiment: SentimentScore


class SentimentResult(_Model):
    overall: SentimentScore
    by_segment: list[SegmentSentiment] = Field(default_factory=list)
    by_speaker: dict[str, SentimentScore] = Field(default_factory=dict)


class Entity(_Model):
    text: str
    label: str
    start_char: NonNegativeInt
    end_char: NonNegativeInt
    segment_index: NonNegativeInt | None = None
    confidence: Probability | None = None

    @model_validator(mode="after")
    def _span_ordered(self) -> Entity:
        if self.end_char < self.start_char:
            raise ValueError("end_char must not be smaller than start_char")
        return self


class Keyphrase(_Model):
    text: str
    score: NonNegativeFloat


class Topic(_Model):
    topic_id: NonNegativeInt
    terms: list[str]
    weight: NonNegativeFloat


class Summary(_Model):
    sentences: list[str]
    method: str


class SpeakerStats(_Model):
    speaker: str
    segment_count: NonNegativeInt
    word_count: NonNegativeInt
    talk_time_seconds: NonNegativeFloat | None = None


class DomainMention(_Model):
    term: str
    category: str
    count: NonNegativeInt


class StageProvenance(_Model):
    """Which provider and model produced a stage's output, and how long it took."""

    stage: str
    provider: str
    model: str | None = None
    model_revision: str | None = None
    duration_ms: NonNegativeFloat


class AnalysisWarning(_Model):
    """A condition the caller must see, such as truncated input or a skipped stage."""

    code: str
    stage: str
    message: str


class AnalysisResult(_Model):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    trace_id: Annotated[str, StringConstraints(min_length=8, max_length=64)]
    created_at: AwareDatetime
    transcript: Transcript
    language: LanguageDetection
    redaction: RedactionReport
    # A stage that did not run for this language is None, with a warning
    # saying why, rather than a misleading default score.
    sentiment: SentimentResult | None = None
    entities: list[Entity] = Field(default_factory=list)
    keyphrases: list[Keyphrase] = Field(default_factory=list)
    topics: list[Topic] = Field(default_factory=list)
    summary: Summary | None = None
    speakers: list[SpeakerStats] = Field(default_factory=list)
    domain_mentions: list[DomainMention] = Field(default_factory=list)
    provenance: list[StageProvenance] = Field(default_factory=list)
    warnings: list[AnalysisWarning] = Field(default_factory=list)


def json_schema() -> dict:
    """The JSON Schema of AnalysisResult, as committed in schema/."""
    return AnalysisResult.model_json_schema()


__all__ = [
    "SCHEMA_VERSION",
    "AnalysisResult",
    "AnalysisWarning",
    "DomainMention",
    "Entity",
    "Keyphrase",
    "LanguageDetection",
    "LanguageTag",
    "LanguageTier",
    "RedactionReport",
    "Segment",
    "SegmentSentiment",
    "SentimentLabel",
    "SentimentResult",
    "SentimentScore",
    "SourceFormat",
    "SpeakerStats",
    "StageProvenance",
    "Summary",
    "Topic",
    "Transcript",
    "json_schema",
]


if __name__ == "__main__":
    print(json.dumps(json_schema(), indent=2, sort_keys=True))
