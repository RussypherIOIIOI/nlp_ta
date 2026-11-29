"""Parsing transcripts from text, subtitle, CSV and JSON files."""

import json

import pytest

from nlp_ta.errors import InputError
from nlp_ta.ingest import decode, detect_format, parse_text
from nlp_ta.schema import SourceFormat


def _parse(content, source_format, name="call"):
    return parse_text(content, source_format, name)


# Plain text ---------------------------------------------------------------


def test_txt_turns_continuation_lines_and_unlabelled_lines():
    content = (
        "Intro line without a speaker\n\n"
        "Agent: Hello\n"
        "this wraps onto a second line\n\n"
        "Speaker 2: Hi\n"
        "Customer Service Rep: Hola\n"
    )
    transcript, warnings = _parse(content, SourceFormat.TXT)
    assert [(s.speaker, s.text) for s in transcript.segments] == [
        (None, "Intro line without a speaker"),
        ("Agent", "Hello\nthis wraps onto a second line"),
        ("Speaker 2", "Hi"),
        ("Customer Service Rep", "Hola"),
    ]
    assert warnings == []


@pytest.mark.parametrize(
    "line",
    [
        "Note: the time was 10:30",
        "Nota: el router es nuevo",
        "http://example.com: test",
        "Time: 10:30",
        "A very long label that is surely not a speaker: text",
        "10:30: meeting",
    ],
)
def test_txt_lines_that_only_look_like_labels_stay_text(line):
    transcript, _ = _parse(f"Agent: Hello\n{line}\n", SourceFormat.TXT)
    assert transcript.speakers() == ("Agent",)
    assert line in transcript.full_text()


def test_txt_accepts_full_width_colon_and_bracketed_timestamps():
    content = "[00:01:05] 田中：こんにちは\n(1:02:03.5) Agent: Hello\n"
    transcript, _ = _parse(content, SourceFormat.TXT)
    first, second = transcript.segments
    assert (first.speaker, first.text, first.start_seconds) == ("田中", "こんにちは", 65.0)
    assert (second.speaker, second.start_seconds) == ("Agent", 3723.5)


def test_txt_label_on_its_own_line_takes_the_following_text():
    transcript, _ = _parse("Agent:\nHello there\n", SourceFormat.TXT)
    assert [(s.speaker, s.text) for s in transcript.segments] == [("Agent", "Hello there")]


# Subtitles ----------------------------------------------------------------


def test_vtt_skips_notes_styles_and_strips_markup():
    content = (
        "\ufeffWEBVTT - call\n\n"
        "NOTE recorded on a bridge\n\n"
        "STYLE\n::cue { color: red }\n\n"
        "intro\n00:01.000 --> 00:02.500 align:start\n<v.loud Agent>Fish &amp; <i>chips</i></v>\n\n"
        "00:00:03.000 --> 00:00:04.000\nCustomer: two lines\nof text\n"
    )
    transcript, warnings = _parse(content, SourceFormat.VTT)
    assert [(s.speaker, s.text, s.start_seconds, s.end_seconds) for s in transcript.segments] == [
        ("Agent", "Fish & chips", 1.0, 2.5),
        ("Customer", "two lines of text", 3.0, 4.0),
    ]
    assert warnings == []


def test_subtitle_cue_with_bad_timing_is_skipped_with_a_warning():
    content = "1\n00:00:01,000 --> soon\nLost\n\n2\n00:00:02,000 --> 00:00:03,000\nKept\n"
    transcript, warnings = _parse(content, SourceFormat.SRT)
    assert [s.text for s in transcript.segments] == ["Kept"]
    assert [w.code for w in warnings] == ["cue_skipped"]
    assert "Lost" not in warnings[0].message


def test_srt_end_before_start_keeps_the_cue_without_an_end():
    content = "1\n00:00:05,000 --> 00:00:04,000\n<b>Backwards</b>\n"
    transcript, warnings = _parse(content, SourceFormat.SRT)
    (segment,) = transcript.segments
    assert (segment.text, segment.start_seconds, segment.end_seconds) == ("Backwards", 5.0, None)
    assert [w.code for w in warnings] == ["invalid_time"]


# CSV and JSON -------------------------------------------------------------


def test_csv_header_aliases_and_times():
    content = 'Role,Utterance,Start_Time,End\nAgent,Hello,00:01.5,3\nCustomer,"Hi, there",4,x\n'
    transcript, warnings = _parse(content, SourceFormat.CSV)
    assert [(s.speaker, s.text, s.start_seconds, s.end_seconds) for s in transcript.segments] == [
        ("Agent", "Hello", 1.5, 3.0),
        ("Customer", "Hi, there", 4.0, None),
    ]
    assert [w.code for w in warnings] == ["invalid_time"]


def test_csv_without_a_text_column_is_rejected():
    with pytest.raises(InputError) as caught:
        _parse("speaker,when\nAgent,now\n", SourceFormat.CSV)
    assert caught.value.code == "csv_no_text_column"


def test_csv_row_with_extra_fields_is_skipped():
    transcript, warnings = _parse("speaker,text\nAgent,Hello,extra\nAgent,Bye\n", SourceFormat.CSV)
    assert [s.text for s in transcript.segments] == ["Bye"]
    assert [w.code for w in warnings] == ["row_skipped"]
    assert "Hello" not in warnings[0].message


def test_json_whisper_style_segments():
    content = json.dumps(
        {
            "segments": [
                {"start": 0.0, "end": 1.2, "text": " Hello", "speaker": "SPEAKER_00"},
                {"start": 1.2, "end": 2.0, "text": "  "},
                "not a segment",
                {"start_seconds": 2.0, "text": "Bye"},
            ]
        }
    )
    transcript, warnings = _parse(content, SourceFormat.JSON)
    assert [(s.speaker, s.text, s.start_seconds) for s in transcript.segments] == [
        ("SPEAKER_00", "Hello", 0.0),
        (None, "Bye", 2.0),
    ]
    assert [w.code for w in warnings] == ["segment_skipped"]


def test_json_that_is_not_a_transcript_is_rejected():
    with pytest.raises(InputError) as caught:
        _parse('{"rows": 3}', SourceFormat.JSON)
    assert caught.value.code == "json_not_a_transcript"
    with pytest.raises(InputError) as caught:
        _parse("{not json", SourceFormat.JSON)
    assert caught.value.code == "json_invalid"


# Shared rules -------------------------------------------------------------


def test_empty_transcript_is_rejected():
    with pytest.raises(InputError) as caught:
        _parse("\n  \n", SourceFormat.TXT)
    assert caught.value.code == "empty_transcript"


def test_segment_limit_is_enforced(monkeypatch):
    monkeypatch.setattr("nlp_ta.ingest.MAX_SEGMENTS", 2)
    with pytest.raises(InputError) as caught:
        _parse("a\n\nb\n\nc\n", SourceFormat.TXT)
    assert caught.value.code == "too_many_segments"


@pytest.mark.parametrize(
    ("given", "stored"),
    [
        ("C:\\Users\\david\\calls\\call.txt", "call.txt"),
        ("/home/a/b.vtt", "b.vtt"),
        ("", "transcript"),
    ],
)
def test_source_name_keeps_only_the_file_name(given, stored):
    transcript, _ = parse_text("hello", SourceFormat.TXT, given)
    assert transcript.source_name == stored


def test_audio_is_not_parsed_as_text():
    with pytest.raises(InputError) as caught:
        parse_text("hello", SourceFormat.AUDIO, "call.wav")
    assert caught.value.code == "unsupported_format"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("call.TXT", SourceFormat.TXT),
        ("a.vtt", SourceFormat.VTT),
        ("a.srt", SourceFormat.SRT),
        ("a.csv", SourceFormat.CSV),
        ("a.json", SourceFormat.JSON),
        ("a.md", SourceFormat.TXT),
        ("a.wav", SourceFormat.AUDIO),
        ("a.mp3", SourceFormat.AUDIO),
    ],
)
def test_detect_format(name, expected):
    assert detect_format(name) is expected


def test_detect_format_rejects_unknown_extensions():
    with pytest.raises(InputError) as caught:
        detect_format("a.docx")
    assert caught.value.code == "unsupported_format"


def test_decode_handles_byte_order_marks_and_rejects_other_encodings():
    assert decode("\ufeffhola".encode()) == "hola"
    assert decode("hola".encode("utf-16")) == "hola"
    with pytest.raises(InputError) as caught:
        decode("caf\u00e9".encode("latin-1"))
    assert caught.value.code == "not_utf8"


def test_repeated_warnings_are_capped_with_a_summary():
    rows = "speaker,text\n" + "broken\n" * 500 + "Agent,Hello\n"
    transcript, warnings = _parse(rows, SourceFormat.CSV)
    codes = [w.code for w in warnings]
    assert codes.count("row_skipped") == 20
    summary = [w for w in warnings if w.code == "warnings_truncated"]
    assert len(summary) == 1 and "480" in summary[0].message


@pytest.mark.parametrize(
    ("content", "source_format"),
    [
        ("1\n00:75:00,000 --> 00:76:00,000\nHi\n\n2\n00:00:01,000 --> 00:00:02,000\nOk\n", "srt"),
        (
            "WEBVTT\n\n00:00:61.000 --> 00:01:02.000\nHi\n\n00:00:01.000 --> 00:00:02.000\nOk\n",
            "vtt",
        ),
    ],
)
def test_subtitle_times_out_of_range_are_rejected(content, source_format):
    transcript, warnings = _parse(content, source_format)
    assert [s.text for s in transcript.segments] == ["Ok"]
    assert [w.code for w in warnings] == ["cue_skipped"]


def test_out_of_range_clock_values_are_invalid_in_csv_and_text():
    transcript, warnings = _parse("speaker,text,start\nAgent,Hi,1:75\n", SourceFormat.CSV)
    assert transcript.segments[0].start_seconds is None
    assert [w.code for w in warnings] == ["invalid_time"]
    transcript, _ = _parse("[00:99] Agent: Hi\n", SourceFormat.TXT)
    assert transcript.segments[0].start_seconds is None
