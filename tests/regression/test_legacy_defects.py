"""Each test reproduces one defect in the legacy application.

These run against legacy/telecom_transcript_analyzer.py and need the legacy
requirements and NLTK data installed, so they are excluded by default:

    pip install -r legacy/requirements-dev.txt
    python -m pytest -m legacy tests/regression/test_legacy_defects.py

A test here passing means the defect is still present in the legacy code,
which is the point: it proves the matching rebuild test describes a real
failure. If one starts failing, the legacy code changed.
"""

import os
import re
import sys
from pathlib import Path

import cases
import pytest

LEGACY = Path(__file__).resolve().parents[2] / "legacy"

pytestmark = pytest.mark.legacy


@pytest.fixture(scope="module")
def legacy():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if str(LEGACY) not in sys.path:
        sys.path.insert(0, str(LEGACY))
    try:
        import telecom_transcript_analyzer
    except ModuleNotFoundError as error:
        pytest.skip(f"legacy dependency not installed: {error.name}")
    return telecom_transcript_analyzer


@pytest.fixture(scope="module")
def preprocessor(legacy):
    return legacy.TextPreprocessor()


@pytest.fixture(scope="module")
def engine(legacy):
    return legacy.NLPAnalysisEngine()


def _parse_file(legacy, tmp_path, name, content):
    path = tmp_path / name
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return legacy.TranscriptParser.parse_file(str(path))


# Finding 5
def test_cleaning_deletes_content_word(preprocessor):
    assert "like" not in preprocessor.clean_text(cases.CLEAN_CONTENT_WORD).split()


def test_cleaning_deletes_clock_times(preprocessor):
    assert "5:00" not in preprocessor.clean_text(cases.CLEAN_CLOCK_TIMES)


def test_cleaning_deletes_line_opener(preprocessor):
    assert "Note" not in preprocessor.clean_text(cases.CLEAN_LINE_OPENER)


# Finding 4
def test_japanese_sentences_are_not_split(preprocessor):
    assert len(preprocessor.get_sentences(cases.JAPANESE_FOUR_SENTENCES)) == 1


# Finding 6
def test_non_ascii_speakers_are_not_detected(legacy):
    speakers = {
        s["speaker"]
        for s in legacy.TranscriptParser._parse_txt(cases.TXT_NON_ASCII_SPEAKERS)["segments"]
    }
    assert "José" not in speakers
    assert "田中" not in speakers


def test_colon_lines_become_speakers(legacy):
    speakers = {
        s["speaker"]
        for s in legacy.TranscriptParser._parse_txt(cases.TXT_FALSE_SPEAKERS)["segments"]
    }
    assert {"Note", "http"} & speakers


# Finding 7
def test_vtt_hour_timestamps_leak_or_voice_tag_is_lost(legacy, tmp_path):
    segments = _parse_file(legacy, tmp_path, "call.vtt", cases.VTT_HOUR_TIMESTAMPS_AND_VOICE_TAG)[
        "segments"
    ]
    leaked = any(re.search(r"\d\d:\d\d", s["text"]) or "-->" in s["text"] for s in segments)
    voice_tag_lost = not any(
        s["speaker"] == "Agent" and s["text"] == "Hello there" for s in segments
    )
    assert leaked or voice_tag_lost


def test_srt_with_crlf_collapses_to_one_segment(legacy, tmp_path):
    result = _parse_file(legacy, tmp_path, "call.srt", cases.SRT_CRLF)
    assert len(result["segments"]) == 1


def test_one_short_csv_row_fails_the_whole_file(legacy, tmp_path):
    result = _parse_file(legacy, tmp_path, "call.csv", cases.CSV_WITH_SHORT_ROW)
    assert result.get("success") is False


# Finding 13
def test_spanish_keywords_are_stopwords(engine):
    top = {
        word for word, _ in engine.extract_keywords(cases.SPANISH_COMPLAINT)["word_frequency"][:5]
    }
    assert top & cases.SPANISH_STOPWORDS


def test_generic_words_count_as_telecom_terms(engine):
    assert engine.telecom_analysis(cases.NON_TELECOM_SENTENCE)["total_telecom_mentions"] > 0


# Finding 3
@pytest.mark.parametrize("text", [cases.GERMAN_NEGATIVE, cases.JAPANESE_NEGATIVE], ids=["de", "ja"])
def test_negative_non_english_text_scores_neutral(engine, text):
    assert engine.analyze_sentiment(text)["overall_sentiment"] == "Neutral"
