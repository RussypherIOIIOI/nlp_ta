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
    SegmentSentiment,
    SentimentLabel,
    SentimentResult,
    SentimentScore,
    SourceFormat,
    SpeakerStats,
    StageProvenance,
    Summary,
    SummarySentence,
    Transcript,
)
from nlp_ta.stages import Stage, StageStatus

SCHEMA_FILE = Path(__file__).resolve().parents[2] / "schema" / "analysis_result.schema.json"
NEGATIVE = SentimentScore(label=SentimentLabel.NEGATIVE, polarity=-0.6, confidence=0.8)


def _segment(**overrides):
    values = {
        "index": 0,
        "speaker": "Agent",
        "text": "Thank you for calling Denver support.",
        "start_seconds": 0.0,
        "end_seconds": 2.5,
        "language": "en",
    }
    values.update(overrides)
    return Segment(**values)


def _transcript(**overrides):
    values = {
        "source_name": "call.vtt",
        "source_format": SourceFormat.VTT,
        "segments": [
            _segment(),
            _segment(index=1, speaker="Customer", text="Hola.", language="es"),
        ],
    }
    values.update(overrides)
    return Transcript(**values)


def _status(**overrides):
    """Every stage completed for a text transcript, unless overridden."""
    status = {stage: StageStatus.COMPLETED for stage in Stage}
    status[Stage.TRANSCRIBE] = StageStatus.NOT_APPLICABLE
    status[Stage.DIARIZE] = StageStatus.NOT_APPLICABLE
    status.update(overrides)
    return status


def _result(**overrides):
    values = {
        "trace_id": "0f8c2b6e4a7d4f1e9b3c5a2d1e0f9a8b",
        "created_at": datetime(2026, 11, 28, 18, 0, tzinfo=UTC),
        "transcript": _transcript(),
        "language": LanguageDetection(
            language="en", confidence=0.93, tier=LanguageTier.FULL, detector="offline-stub"
        ),
        "redaction": RedactionReport(applied=True, counts={"PHONE_NUMBER": 1}),
        "stage_status": _status(),
        "sentiment": SentimentResult(
            overall=NEGATIVE,
            by_segment=[SegmentSentiment(segment_index=1, sentiment=NEGATIVE)],
            by_speaker={"Customer": NEGATIVE},
        ),
        "entities": [
            Entity(text="Denver", label="LOCATION", start_char=22, end_char=28, segment_index=0)
        ],
        "summary": Summary(
            sentences=[
                SummarySentence(text="Thank you for calling Denver support.", evidence_segments=[0])
            ],
            method="lexrank-embedding",
        ),
        "speakers": [SpeakerStats(speaker="Agent", segment_count=1, word_count=6)],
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


def _skip_warning(stage):
    return AnalysisWarning(
        code="stage_skipped_language_tier", stage=stage, message="Not validated."
    )


# Round trip and versioning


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


# Segments and transcript order


def test_segment_end_cannot_precede_start():
    with pytest.raises(ValidationError):
        _segment(start_seconds=5.0, end_seconds=4.0)


def test_segment_times_are_optional_for_untimed_formats():
    segment = _segment(start_seconds=None, end_seconds=None)
    assert segment.start_seconds is None
    assert segment.end_seconds is None


def test_segment_indices_must_run_from_zero_in_order():
    first, second = _transcript().segments
    with pytest.raises(ValidationError):
        _transcript(segments=[second, first])
    with pytest.raises(ValidationError):
        _transcript(segments=[first, first])
    with pytest.raises(ValidationError):
        _transcript(segments=[second])


def test_transcript_speakers_keep_first_appearance_order():
    transcript = _result().transcript
    assert transcript.speakers() == ("Agent", "Customer")
    assert transcript.full_text() == "Thank you for calling Denver support.\nHola."


# Language tags and tiers


@pytest.mark.parametrize(
    ("tag", "canonical"),
    [
        ("en", "en"),
        ("EN", "en"),
        ("pt-br", "pt-BR"),
        ("zh-hans", "zh-Hans"),
        ("sr-latn-rs", "sr-Latn-RS"),
        ("yue", "yue"),
        ("es-419", "es-419"),
    ],
)
def test_language_tags_are_canonicalised(tag, canonical):
    # BCP 47 tags are case-insensitive; results store the canonical form.
    assert _segment(language=tag).language == canonical


@pytest.mark.parametrize("tag", ["", "english", "EN_us", "e", "zh_Hans", "en-"])
def test_invalid_language_tags_are_rejected(tag):
    with pytest.raises(ValidationError):
        _segment(language=tag)


def test_reported_tier_must_match_the_tier_1_policy():
    with pytest.raises(ValidationError):
        LanguageDetection(language="en", confidence=0.9, tier=LanguageTier.PARTIAL, detector="x")
    with pytest.raises(ValidationError):
        LanguageDetection(language="sw", confidence=0.9, tier=LanguageTier.FULL, detector="x")
    detection = LanguageDetection(
        language="sw", confidence=0.9, tier=LanguageTier.PARTIAL, detector="x"
    )
    assert detection.tier is LanguageTier.PARTIAL


# File names


def test_source_name_is_a_file_name_not_a_path():
    # A full path can reveal a user name or folder structure, so results carry
    # the file name only.
    for path in ("C:\\Users\\someone\\call.txt", "/home/someone/call.txt", "../call.txt", ".."):
        with pytest.raises(ValidationError):
            _transcript(source_name=path)


# Redaction


def test_redaction_report_holds_counts_not_text():
    assert set(RedactionReport.model_fields) == {"applied", "counts"}
    with pytest.raises(ValidationError):
        RedactionReport(applied=True, counts={"PHONE_NUMBER": -1})


def test_redaction_report_cannot_count_masks_it_did_not_apply():
    with pytest.raises(ValidationError):
        RedactionReport(applied=False, counts={"PHONE_NUMBER": 1})
    assert RedactionReport(applied=False).counts == {}


def test_every_result_is_redacted():
    # Transcript text in a result is always the redacted text, whatever the
    # language tier, so redaction must have run and completed.
    with pytest.raises(ValidationError):
        _result(redaction=RedactionReport(applied=False))
    with pytest.raises(ValidationError):
        _result(stage_status=_status(**{Stage.REDACT: StageStatus.FAILED}))


# Stage status


def test_every_stage_has_a_status():
    status = _status()
    del status[Stage.TOPICS]
    with pytest.raises(ValidationError):
        _result(stage_status=status)


@pytest.mark.parametrize("stage", [Stage.INGEST, Stage.LANGUAGE_ID, Stage.REDACT, Stage.REPORT])
def test_required_stages_must_complete(stage):
    with pytest.raises(ValidationError):
        _result(
            stage_status=_status(**{stage: StageStatus.SKIPPED}), warnings=[_skip_warning(stage)]
        )


def test_skipped_stage_has_no_output_and_a_warning():
    result = _result(
        sentiment=None,
        stage_status=_status(**{Stage.SENTIMENT: StageStatus.SKIPPED}),
        warnings=[_skip_warning("sentiment")],
    )
    assert result.sentiment is None
    with pytest.raises(ValidationError):
        _result(
            sentiment=None,
            stage_status=_status(**{Stage.SENTIMENT: StageStatus.SKIPPED}),
            warnings=[],
        )


def test_skipped_collection_stage_is_distinct_from_empty_success():
    skipped = _result(
        entities=[],
        stage_status=_status(**{Stage.ENTITIES: StageStatus.SKIPPED}),
        warnings=[_skip_warning("entities")],
    )
    found_nothing = _result(entities=[])
    assert skipped.stage_status[Stage.ENTITIES] is StageStatus.SKIPPED
    assert found_nothing.stage_status[Stage.ENTITIES] is StageStatus.COMPLETED


def test_output_must_agree_with_stage_status():
    with pytest.raises(ValidationError):
        _result(sentiment=None)  # completed, but no output
    with pytest.raises(ValidationError):
        _result(  # skipped, but output present
            stage_status=_status(**{Stage.ENTITIES: StageStatus.SKIPPED}),
            warnings=[_skip_warning("entities")],
        )


# References into the transcript


def test_entity_text_matches_its_segment_span():
    with pytest.raises(ValidationError):
        _result(
            entities=[
                Entity(text="Denver", label="LOCATION", start_char=0, end_char=6, segment_index=0)
            ]
        )
    with pytest.raises(ValidationError):
        _result(
            entities=[
                Entity(text="Denver", label="LOCATION", start_char=22, end_char=28, segment_index=7)
            ]
        )


def test_entity_without_segment_indexes_the_full_text():
    result = _result(entities=[Entity(text="Hola", label="MISC", start_char=38, end_char=42)])
    assert result.transcript.full_text()[38:42] == "Hola"


def test_entity_span_must_be_non_empty_and_ordered():
    with pytest.raises(ValidationError):
        Entity(text="Denver", label="LOCATION", start_char=28, end_char=22)
    with pytest.raises(ValidationError):
        Entity(text="", label="LOCATION", start_char=22, end_char=22)


def test_sentiment_and_speaker_references_must_exist():
    missing_segment = SentimentResult(
        overall=NEGATIVE, by_segment=[SegmentSentiment(segment_index=9, sentiment=NEGATIVE)]
    )
    with pytest.raises(ValidationError):
        _result(sentiment=missing_segment)
    with pytest.raises(ValidationError):
        _result(sentiment=SentimentResult(overall=NEGATIVE, by_speaker={"Supervisor": NEGATIVE}))
    with pytest.raises(ValidationError):
        _result(speakers=[SpeakerStats(speaker="Supervisor", segment_count=1, word_count=3)])


def test_summary_evidence_must_exist():
    with pytest.raises(ValidationError):
        _result(
            summary=Summary(
                sentences=[SummarySentence(text="x", evidence_segments=[5])], method="m"
            )
        )
    with pytest.raises(ValidationError):
        SummarySentence(text="x", evidence_segments=[])


# Values


@pytest.mark.parametrize(
    ("polarity", "confidence"),
    [(-1.5, 0.5), (1.01, 0.5), (0.0, -0.1), (0.0, 1.1)],
)
def test_sentiment_scores_are_bounded(polarity, confidence):
    with pytest.raises(ValidationError):
        SentimentScore(label=SentimentLabel.NEUTRAL, polarity=polarity, confidence=confidence)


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


def test_created_at_must_be_timezone_aware():
    with pytest.raises(ValidationError):
        _result(created_at=datetime(2026, 11, 28, 18, 0))
    offset = _result(created_at=datetime(2026, 11, 28, 11, 0, tzinfo=timezone(timedelta(hours=-7))))
    assert offset.created_at.utcoffset() == timedelta(hours=-7)


# Immutability


def test_validated_results_cannot_be_mutated():
    result = _result()
    with pytest.raises((TypeError, AttributeError)):
        result.transcript.segments.append(_segment(index=2))
    with pytest.raises(TypeError):
        result.redaction.counts["EMAIL"] = 1
    with pytest.raises(TypeError):
        result.stage_status[Stage.SENTIMENT] = StageStatus.SKIPPED
    with pytest.raises(ValidationError):
        result.sentiment = None


# Committed JSON Schema


def test_committed_json_schema_matches_models():
    committed = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    assert committed == schema.json_schema(), (
        "schema/analysis_result.schema.json is out of date; regenerate it with "
        "`uv run python -m nlp_ta.schema --write schema/analysis_result.schema.json`"
    )


def test_json_schema_carries_the_file_name_rule():
    transcript = schema.json_schema()["$defs"]["Transcript"]
    assert transcript["properties"]["source_name"]["pattern"] == r"^[^/\\]+$"


def test_schema_write_is_atomic(tmp_path, monkeypatch):
    target = tmp_path / "analysis_result.schema.json"
    schema.write_json_schema(target)
    assert json.loads(target.read_text(encoding="utf-8")) == schema.json_schema()

    target.write_text('{"kept": true}', encoding="utf-8")

    def broken():
        raise RuntimeError("generation failed")

    monkeypatch.setattr(schema, "json_schema", broken)
    with pytest.raises(RuntimeError):
        schema.write_json_schema(target)
    assert json.loads(target.read_text(encoding="utf-8")) == {"kept": True}
    assert list(tmp_path.iterdir()) == [target]
