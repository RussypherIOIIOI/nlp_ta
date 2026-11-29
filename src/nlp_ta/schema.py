"""Typed result of one transcript analysis.

AnalysisResult is the contract between the core pipeline and every caller:
the command line, the service API and any desktop client. It replaces the
untyped dictionary the legacy application passed between its engine and its
window.

The models enforce the contract rather than describe it:

- unknown fields, non-finite numbers and naive timestamps are rejected;
- results are immutable, including their nested collections;
- every stage has a status, and a stage's output must agree with it;
- the transcript in a result is always the redacted text;
- every reference into the transcript (segment numbers, speakers, entity
  spans) must point at something that exists.

Regenerate the committed JSON Schema after changing a model:

    uv run python -m nlp_ta.schema --write schema/analysis_result.schema.json

Rules that compare two fields (segment times, entity spans, stage status
against output) cannot be written in JSON Schema; schema-only consumers get
the field shapes, and this module is the full contract.
"""

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PlainSerializer,
    StringConstraints,
    model_validator,
)

from nlp_ta.languages import TIER_1_TARGETS, LanguageTier, canonical_tag, primary_subtag
from nlp_ta.stages import REQUIRED_STAGES, Stage, StageStatus

SCHEMA_VERSION = "1.0"


def _canonical(value: object) -> object:
    return canonical_tag(value) if isinstance(value, str) else value


# A BCP 47 subset: a 2 or 3 letter primary language subtag, then optional
# script, region or variant subtags. Input is case-insensitive and stored in
# canonical casing ("PT-br" becomes "pt-BR").
LanguageTag = Annotated[
    str,
    BeforeValidator(_canonical),
    StringConstraints(pattern=r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$"),
]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]
Polarity = Annotated[float, Field(ge=-1.0, le=1.0)]
SegmentNumber = NonNegativeInt


def _not_dot_name(value: str) -> str:
    if value in {".", ".."}:
        raise ValueError("source_name must be a file name, not a path")
    return value


# Results may be stored or shared. A full path can expose a user name or
# folder layout, so only the file name itself is allowed. The pattern is part
# of the JSON Schema; the "." and ".." check is not expressible there.
FileName = Annotated[
    str,
    StringConstraints(min_length=1, pattern=r"^[^/\\]+$"),
    AfterValidator(_not_dot_name),
]


def _freeze(value: Mapping) -> Mapping:
    return MappingProxyType(dict(value))


def _thaw(value: Mapping) -> dict:
    return dict(value)


# Mappings are stored read-only so a validated result cannot be changed
# without validation; they serialise as ordinary JSON objects.
CountMap = Annotated[
    Mapping[str, NonNegativeInt],
    AfterValidator(_freeze),
    PlainSerializer(_thaw, return_type=dict[str, int]),
]
StageStatusMap = Annotated[
    Mapping[Stage, StageStatus],
    AfterValidator(_freeze),
    PlainSerializer(_thaw, return_type=dict[Stage, StageStatus]),
]


def _empty_map() -> Mapping:
    return MappingProxyType({})


class ContractModel(BaseModel):
    """Base for every model in the contract."""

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


class Segment(ContractModel):
    index: SegmentNumber
    speaker: Annotated[str, StringConstraints(min_length=1)] | None = None
    text: str
    start_seconds: NonNegativeFloat | None = None
    end_seconds: NonNegativeFloat | None = None
    language: LanguageTag | None = None

    @model_validator(mode="after")
    def _end_not_before_start(self) -> Self:
        if (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.end_seconds < self.start_seconds
        ):
            raise ValueError("end_seconds must not be earlier than start_seconds")
        return self


class Transcript(ContractModel):
    source_name: FileName
    source_format: SourceFormat
    # Segments are in transcript order and numbered 0, 1, 2 and so on, so
    # list order and segment numbers always agree.
    segments: tuple[Segment, ...]

    @model_validator(mode="after")
    def _segments_numbered_in_order(self) -> Self:
        numbers = [segment.index for segment in self.segments]
        if numbers != list(range(len(numbers))):
            raise ValueError("segment indices must be 0, 1, 2 and so on, in transcript order")
        return self

    def speakers(self) -> tuple[str, ...]:
        """Speaker labels in order of first appearance."""
        seen: dict[str, None] = {}
        for segment in self.segments:
            if segment.speaker:
                seen.setdefault(segment.speaker, None)
        return tuple(seen)

    def full_text(self) -> str:
        """Segment texts joined by newlines; the basis for unanchored entity spans."""
        return "\n".join(segment.text for segment in self.segments)


class LanguageDetection(ContractModel):
    language: LanguageTag
    confidence: Probability
    tier: LanguageTier
    detector: str

    @model_validator(mode="after")
    def _tier_matches_policy(self) -> Self:
        # Tier 1 is a fixed list, so it can be checked here. Tiers 2 to 4 depend
        # on the providers installed at run time and are not checked.
        in_tier_1 = primary_subtag(self.language) in TIER_1_TARGETS
        if in_tier_1 != (self.tier is LanguageTier.FULL):
            raise ValueError(
                f"tier {self.tier.name} contradicts the tier 1 policy for {self.language!r}"
            )
        return self


class RedactionReport(ContractModel):
    """What was masked, by type. Never holds the original text."""

    applied: bool
    counts: CountMap = Field(default_factory=_empty_map)

    @model_validator(mode="after")
    def _counts_only_when_applied(self) -> Self:
        if not self.applied and any(self.counts.values()):
            raise ValueError("counts masks that were not applied")
        return self


class SentimentLabel(StrEnum):
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"


class SentimentScore(ContractModel):
    label: SentimentLabel
    polarity: Polarity
    confidence: Probability


class SegmentSentiment(ContractModel):
    segment_index: SegmentNumber
    sentiment: SentimentScore


SpeakerSentimentMap = Annotated[
    Mapping[str, SentimentScore],
    AfterValidator(_freeze),
    PlainSerializer(_thaw, return_type=dict[str, SentimentScore]),
]


class SentimentResult(ContractModel):
    overall: SentimentScore
    by_segment: tuple[SegmentSentiment, ...] = ()
    by_speaker: SpeakerSentimentMap = Field(default_factory=_empty_map)
    # Segments that support the overall judgement, when the provider gives them.
    evidence_segments: tuple[SegmentNumber, ...] = ()


class Entity(ContractModel):
    """A named entity span.

    Offsets count Unicode code points (Python string indices), and end_char is
    exclusive. With a segment_index they index that segment's text; without
    one they index Transcript.full_text(). The result checks that the span
    holds exactly `text`.
    """

    text: Annotated[str, StringConstraints(min_length=1)]
    label: str
    start_char: NonNegativeInt
    end_char: NonNegativeInt
    segment_index: SegmentNumber | None = None
    confidence: Probability | None = None

    @model_validator(mode="after")
    def _span_ordered(self) -> Self:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        return self


class Keyphrase(ContractModel):
    text: str
    score: NonNegativeFloat


class Topic(ContractModel):
    topic_id: NonNegativeInt
    terms: tuple[str, ...]
    weight: NonNegativeFloat


class SummarySentence(ContractModel):
    text: Annotated[str, StringConstraints(min_length=1)]
    # Every summary sentence cites at least one segment it is drawn from.
    evidence_segments: Annotated[tuple[SegmentNumber, ...], Field(min_length=1)]


class Summary(ContractModel):
    sentences: tuple[SummarySentence, ...]
    method: str


class SpeakerStats(ContractModel):
    speaker: str
    segment_count: NonNegativeInt
    word_count: NonNegativeInt
    talk_time_seconds: NonNegativeFloat | None = None


class DomainMention(ContractModel):
    term: str
    category: str
    count: NonNegativeInt


class StageProvenance(ContractModel):
    """Which provider and model produced a stage's output, and how long it took."""

    stage: Stage
    provider: str
    model: str | None = None
    model_revision: str | None = None
    duration_ms: NonNegativeFloat


class AnalysisWarning(ContractModel):
    """A condition the caller must see, such as truncated input or a skipped stage."""

    code: str
    stage: Stage
    message: str


# Stage outputs that are None unless the stage completed.
_OPTIONAL_OUTPUTS: dict[Stage, str] = {Stage.SENTIMENT: "sentiment", Stage.SUMMARY: "summary"}
# Stage outputs that are empty unless the stage completed. Completed with an
# empty collection means the stage ran and found nothing.
_COLLECTION_OUTPUTS: dict[Stage, str] = {
    Stage.ENTITIES: "entities",
    Stage.KEYPHRASES: "keyphrases",
    Stage.TOPICS: "topics",
    Stage.DOMAIN: "domain_mentions",
}


class AnalysisResult(ContractModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    trace_id: Annotated[str, StringConstraints(min_length=8, max_length=64)]
    created_at: AwareDatetime
    # Always the redacted transcript; see _always_redacted.
    transcript: Transcript
    language: LanguageDetection
    redaction: RedactionReport
    # One status for every Stage. Skipped and failed stages need a warning.
    stage_status: StageStatusMap
    sentiment: SentimentResult | None = None
    entities: tuple[Entity, ...] = ()
    keyphrases: tuple[Keyphrase, ...] = ()
    topics: tuple[Topic, ...] = ()
    summary: Summary | None = None
    speakers: tuple[SpeakerStats, ...] = ()
    domain_mentions: tuple[DomainMention, ...] = ()
    provenance: tuple[StageProvenance, ...] = ()
    warnings: tuple[AnalysisWarning, ...] = ()

    @model_validator(mode="after")
    def _every_stage_accounted_for(self) -> Self:
        missing = set(Stage) - set(self.stage_status)
        if missing:
            raise ValueError(f"stage_status has no entry for {sorted(missing)}")
        incomplete = sorted(
            stage
            for stage in REQUIRED_STAGES
            if self.stage_status[stage] is not StageStatus.COMPLETED
        )
        if incomplete:
            raise ValueError(f"required stages did not complete: {incomplete}")
        warned = {warning.stage for warning in self.warnings}
        unexplained = sorted(
            stage
            for stage, status in self.stage_status.items()
            if status in {StageStatus.SKIPPED, StageStatus.FAILED} and stage not in warned
        )
        if unexplained:
            raise ValueError(f"skipped or failed stages need a warning: {unexplained}")
        return self

    @model_validator(mode="after")
    def _always_redacted(self) -> Self:
        # The redact stage is required, so it completed; the report must agree.
        if not self.redaction.applied:
            raise ValueError("a result must carry redacted text: redaction.applied is false")
        return self

    @model_validator(mode="after")
    def _outputs_agree_with_status(self) -> Self:
        for stage, field in _OPTIONAL_OUTPUTS.items():
            completed = self.stage_status[stage] is StageStatus.COMPLETED
            present = getattr(self, field) is not None
            if completed != present:
                state = "completed" if completed else self.stage_status[stage].value
                raise ValueError(
                    f"{field} is {'missing' if completed else 'present'} but {stage} is {state}"
                )
        for stage, field in _COLLECTION_OUTPUTS.items():
            if self.stage_status[stage] is not StageStatus.COMPLETED and getattr(self, field):
                raise ValueError(
                    f"{field} has items but {stage} is {self.stage_status[stage].value}"
                )
        return self

    @model_validator(mode="after")
    def _references_exist(self) -> Self:
        segments = self.transcript.segments
        numbers = range(len(segments))
        speakers = set(self.transcript.speakers())

        def check_segments(cited: tuple[int, ...] | list[int], where: str) -> None:
            unknown = sorted(set(cited) - set(numbers))
            if unknown:
                raise ValueError(f"{where} cites segments that do not exist: {unknown}")

        if self.sentiment is not None:
            check_segments(
                [s.segment_index for s in self.sentiment.by_segment], "sentiment.by_segment"
            )
            check_segments(self.sentiment.evidence_segments, "sentiment.evidence_segments")
            unknown_speakers = sorted(set(self.sentiment.by_speaker) - speakers)
            if unknown_speakers:
                raise ValueError(f"sentiment.by_speaker names unknown speakers: {unknown_speakers}")
        if self.summary is not None:
            for sentence in self.summary.sentences:
                check_segments(sentence.evidence_segments, "summary")
        unknown_stats = sorted({stats.speaker for stats in self.speakers} - speakers)
        if unknown_stats:
            raise ValueError(f"speakers lists unknown speakers: {unknown_stats}")

        full_text = None
        for entity in self.entities:
            if entity.segment_index is None:
                full_text = self.transcript.full_text() if full_text is None else full_text
                source = full_text
            else:
                check_segments([entity.segment_index], "entity")
                source = segments[entity.segment_index].text
            if source[entity.start_char : entity.end_char] != entity.text:
                raise ValueError(
                    f"entity {entity.text!r} does not match characters "
                    f"{entity.start_char} to {entity.end_char} of its source text"
                )
        return self


def json_schema() -> dict:
    """The JSON Schema of AnalysisResult, as committed in schema/."""
    return AnalysisResult.model_json_schema()


def write_json_schema(path: str | os.PathLike[str]) -> None:
    """Write the JSON Schema to `path` atomically.

    The schema is generated before any file is opened, written to a temporary
    file in the same folder, checked to parse, and only then moved into place,
    so a failure leaves the existing file untouched.
    """
    target = Path(path)
    text = json.dumps(json_schema(), indent=2, sort_keys=True) + "\n"
    handle, temporary = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        json.loads(Path(temporary).read_text(encoding="utf-8"))
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print or write the AnalysisResult JSON Schema.")
    parser.add_argument("--write", metavar="PATH", help="write the schema to PATH atomically")
    args = parser.parse_args(argv)
    if args.write:
        write_json_schema(args.write)
    else:
        sys.stdout.write(json.dumps(json_schema(), indent=2, sort_keys=True) + "\n")
    return 0


__all__ = [
    "SCHEMA_VERSION",
    "AnalysisResult",
    "AnalysisWarning",
    "ContractModel",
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
    "SummarySentence",
    "Topic",
    "Transcript",
    "json_schema",
    "write_json_schema",
]


if __name__ == "__main__":
    raise SystemExit(main())
