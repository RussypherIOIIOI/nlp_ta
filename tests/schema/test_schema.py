"""Contract tests for the typed analysis result.

Every interface (command line, service, desktop client) returns an
AnalysisResult, so these tests pin its shape: what is required, what is
rejected, and that the committed JSON Schema matches the models.
"""

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from nlp_ta import schema
from nlp_ta.schema import (
    AnalysisResult,
    AnalysisWarning,
    Entity,
    Keyphrase,
    LanguageDetection,
    LanguageTier,
    RedactionReport,
    Segment,
    SentimentLabel,
    SentimentResult,
    SentimentScore,
    SourceFormat,
    StageProvenance,
    Transcript,
)

SCHEMA_FILE = Path(__file__).resolve().parents[2] / "schema" / "analysis_result.schema.json"


def _segment(**overrides):
    values = {
        "index": 0,
        "speaker": "Agent",
        "text": "Thank you for calling.",
        "start_seconds": 0.0,
        "end_seconds": 2.5,
        "language": "en",
    }
    values.update(overrides)
    return Segment(**values)


def _result(**overrides):
    values = {
        "trace_id": "0f8c2b6e4a7d4f1e9b3c5a2d1e0f9a8b",
        "created_at": datetime(2026, 11, 28, 18, 0, tzinfo=UTC),
        "transcript": Transcript(
            source_name="call.vtt",
            source_format=SourceFormat.VTT,
            segments=[
                _segment(),
                _segment(index=1, speaker="Customer", text="Hola.", language="es"),
            ],
        ),
        "language": LanguageDetection(
            language="en", confidence=0.93, tier=LanguageTier.FULL, detector="offline-stub"
        ),
        "redaction": RedactionReport(applied=True, counts={"PHONE_NUMBER": 1}),
        "sentiment": SentimentResult(
            overall=SentimentScore(label=SentimentLabel.NEGATIVE, polarity=-0.6, confidence=0.8),
        ),
        "entities": [Entity(text="Denver", label="LOCATION", start_char=10, end_char=16)],
        "provenance": [
            StageProvenance(stage="sentiment", provider="offline-stub", duration_ms=1.2)
        ],
        "warnings": [
            AnalysisWarning(
                code="input_truncated",
                stage="entities",
                message="Entities computed on the first 100000 characters.",
            )
        ],
    }
    values.update(overrides)
    return AnalysisResult(**values)


def test_result_round_trips_through_json():
    original = _result()
    restored = AnalysisResult.model_validate_json(original.model_dump_json())
    assert restored == original


def test_schema_version_is_fixed():
    assert _result().schema_version == schema.SCHEMA_VERSION
    with pytest.raises(ValidationError):
        _result(schema_version="0.9")


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        _segment(confidence=0.5)
    payload = json.loads(_result().model_dump_json())
    payload["debug"] = True
    with pytest.raises(ValidationError):
        AnalysisResult.model_validate(payload)


def test_segment_end_cannot_precede_start():
    with pytest.raises(ValidationError):
        _segment(start_seconds=5.0, end_seconds=4.0)


def test_segment_times_are_optional_for_untimed_formats():
    segment = _segment(start_seconds=None, end_seconds=None)
    assert segment.start_seconds is None


@pytest.mark.parametrize("tag", ["en", "es", "pt-BR", "zh-Hans", "yue", "sr-Latn-RS"])
def test_valid_language_tags_are_accepted(tag):
    assert _segment(language=tag).language == tag


@pytest.mark.parametrize("tag", ["", "english", "EN_us", "e", "zh_Hans", "en-"])
def test_invalid_language_tags_are_rejected(tag):
    with pytest.raises(ValidationError):
        _segment(language=tag)


def test_source_name_is_a_file_name_not_a_path():
    # A full path can reveal a user name or folder structure, so results carry
    # the file name only.
    for path in ("C:\\Users\\someone\\call.txt", "/home/someone/call.txt", "../call.txt"):
        with pytest.raises(ValidationError):
            Transcript(source_name=path, source_format=SourceFormat.TXT, segments=[])


def test_redaction_report_holds_counts_not_text():
    fields = set(RedactionReport.model_fields)
    assert fields == {"applied", "counts"}
    with pytest.raises(ValidationError):
        RedactionReport(applied=True, counts={"PHONE_NUMBER": -1})


@pytest.mark.parametrize(
    ("polarity", "confidence"),
    [(-1.5, 0.5), (1.01, 0.5), (0.0, -0.1), (0.0, 1.1)],
)
def test_sentiment_scores_are_bounded(polarity, confidence):
    with pytest.raises(ValidationError):
        SentimentScore(label=SentimentLabel.NEUTRAL, polarity=polarity, confidence=confidence)


def test_entity_span_must_be_ordered():
    with pytest.raises(ValidationError):
        Entity(text="Denver", label="LOCATION", start_char=16, end_char=10)


def test_created_at_must_be_timezone_aware():
    with pytest.raises(ValidationError):
        _result(created_at=datetime(2026, 11, 28, 18, 0))
    offset = _result(created_at=datetime(2026, 11, 28, 11, 0, tzinfo=timezone(timedelta(hours=-7))))
    assert offset.created_at.utcoffset() == timedelta(hours=-7)


def test_skipped_stages_are_none_and_explained():
    # A language outside tier 1 may skip sentiment; the result says so
    # instead of returning a misleading neutral score.
    result = _result(
        sentiment=None,
        warnings=[
            AnalysisWarning(
                code="stage_skipped_language_tier",
                stage="sentiment",
                message="Sentiment is not validated for this language.",
            )
        ],
    )
    assert result.sentiment is None
    assert result.warnings[0].code == "stage_skipped_language_tier"


def test_transcript_speakers_keep_first_appearance_order():
    transcript = _result().transcript
    assert transcript.speakers() == ["Agent", "Customer"]
    assert transcript.full_text() == "Thank you for calling.\nHola."


def test_committed_json_schema_matches_models():
    committed = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    assert committed == schema.json_schema(), (
        "schema/analysis_result.schema.json is out of date; regenerate it with "
        "`uv run python -m nlp_ta.schema > schema/analysis_result.schema.json`"
    )


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_non_finite_numbers_are_rejected(value):
    # Pydantic would serialise these as null, which breaks the round trip and
    # the committed JSON Schema.
    with pytest.raises(ValidationError):
        _segment(start_seconds=value, end_seconds=None)
    with pytest.raises(ValidationError):
        StageProvenance(stage="sentiment", provider="offline-stub", duration_ms=value)
    with pytest.raises(ValidationError):
        Keyphrase(text="router", score=value)
