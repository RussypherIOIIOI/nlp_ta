"""Turn transcript files into a Transcript.

Supported text formats: plain text with "Speaker: text" turns, WebVTT, SRT,
CSV with a header row, and JSON (a list of segments or {"segments": [...]},
as Whisper and most diarization tools write). Audio is handled by the
transcribe stage, not here.

Problems with individual rows or cues are reported as warnings and the rest
of the file is kept. Problems with the whole file raise InputError. Neither
quotes transcript content in its message.
"""

from __future__ import annotations

import csv
import html
import io
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PureWindowsPath

from nlp_ta.config import MAX_SEGMENTS
from nlp_ta.errors import InputError
from nlp_ta.schema import AnalysisWarning, Segment, SourceFormat, Transcript
from nlp_ta.stages import Stage
from nlp_ta.text import normalise

_EXTENSIONS: dict[str, SourceFormat] = {
    ".txt": SourceFormat.TXT,
    ".text": SourceFormat.TXT,
    ".md": SourceFormat.TXT,
    ".log": SourceFormat.TXT,
    ".vtt": SourceFormat.VTT,
    ".srt": SourceFormat.SRT,
    ".csv": SourceFormat.CSV,
    ".json": SourceFormat.JSON,
    **{
        extension: SourceFormat.AUDIO
        for extension in (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm", ".mp4")
    },
}


def detect_format(file_name: str) -> SourceFormat:
    """The source format implied by a file name's extension."""
    suffix = PureWindowsPath(file_name).suffix.lower()
    try:
        return _EXTENSIONS[suffix]
    except KeyError:
        supported = ", ".join(sorted(_EXTENSIONS))
        raise InputError(
            "unsupported_format",
            f"Files ending in {suffix or '(none)'} are not supported; supported: {supported}.",
        ) from None


def decode(data: bytes) -> str:
    """Decode a text file: UTF-8, or UTF-16 when it starts with a byte order mark."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    else:
        encoding = "utf-8-sig"
    try:
        return data.decode(encoding)
    except UnicodeDecodeError:
        raise InputError(
            "not_utf8", "The file is not valid UTF-8 or UTF-16 text; re-save it as UTF-8."
        ) from None


def parse_text(
    content: str, source_format: SourceFormat | str, source_name: str
) -> tuple[Transcript, list[AnalysisWarning]]:
    """Parse transcript text into a Transcript plus any warnings.

    Segment text is normalised (Unicode NFC, tidy spacing) but never reworded.
    """
    source_format = SourceFormat(source_format)
    parsers = {
        SourceFormat.TXT: _parse_txt,
        SourceFormat.VTT: _parse_subtitles,
        SourceFormat.SRT: _parse_subtitles,
        SourceFormat.CSV: _parse_csv,
        SourceFormat.JSON: _parse_json,
    }
    if source_format not in parsers:
        raise InputError("unsupported_format", "Audio must go through the transcribe stage.")
    collector = _Collector()
    parsers[source_format](normalise(content, "und"), collector)
    if not collector.drafts:
        raise InputError("empty_transcript", "The transcript contains no text.")
    segments = tuple(
        Segment(
            index=index, speaker=d.speaker, text=d.text, start_seconds=d.start, end_seconds=d.end
        )
        for index, d in enumerate(collector.drafts)
    )
    transcript = Transcript(
        source_name=_file_name(source_name), source_format=source_format, segments=segments
    )
    return transcript, collector.finish()


@dataclass
class _Draft:
    speaker: str | None
    text: str
    start: float | None = None
    end: float | None = None


# Warnings of one kind kept per file. A file with thousands of bad rows gets
# the first few and one summary, so warnings cannot grow without bound.
_MAX_WARNINGS_PER_CODE = 20


class _Collector:
    def __init__(self) -> None:
        self.drafts: list[_Draft] = []
        self.warnings: list[AnalysisWarning] = []
        self._seen: Counter[str] = Counter()

    def add(self, draft: _Draft) -> None:
        draft.text = normalise(draft.text, "und")
        if draft.speaker is not None:
            draft.speaker = normalise(draft.speaker, "und").replace("\n", " ") or None
        if not draft.text:
            return
        if len(self.drafts) >= MAX_SEGMENTS:
            raise InputError(
                "too_many_segments", f"The transcript has more than {MAX_SEGMENTS} segments."
            )
        self.drafts.append(draft)

    def warn(self, code: str, message: str) -> None:
        self._seen[code] += 1
        if self._seen[code] <= _MAX_WARNINGS_PER_CODE:
            self.warnings.append(AnalysisWarning(code=code, stage=Stage.INGEST, message=message))

    def finish(self) -> list[AnalysisWarning]:
        """The kept warnings, plus one summary per kind that hit the cap."""
        for code, seen in self._seen.items():
            omitted = seen - _MAX_WARNINGS_PER_CODE
            if omitted > 0:
                self.warnings.append(
                    AnalysisWarning(
                        code="warnings_truncated",
                        stage=Stage.INGEST,
                        message=f"{omitted} more {code} warnings were omitted.",
                    )
                )
        return self.warnings


def _file_name(source_name: str) -> str:
    # Keep only the file name: a full path can reveal a user name or folder
    # layout, and the result schema rejects path separators.
    name = PureWindowsPath(source_name.replace("/", "\\")).name.strip()
    name = "".join(char for char in name if unicodedata.category(char)[0] != "C")
    return name if name not in {"", ".", ".."} else "transcript"


# Speaker labels -----------------------------------------------------------

# "Label: text", where an ASCII colon is followed by a space or ends the line,
# so "http://x" never yields a label. CJK text puts no space after the
# full-width colon, so "田中：こんにちは" is a label as written.
_LABEL = re.compile(r"^(?P<label>[^:：]{1,40}?)\s*(?::(?:\s+|$)|：\s*)(?P<text>.*)$", re.DOTALL)
_LABEL_PUNCTUATION = set(" .-_'()’")
_MAX_LABEL_WORDS = 4
# Words that open annotation lines, not turns, in the tier 1 languages.
_NOT_SPEAKERS = frozenset(
    {
        "note",
        "notes",
        "nb",
        "ps",
        "p.s",
        "re",
        "subject",
        "date",
        "time",
        "warning",
        "important",
        "example",
        "summary",
        "todo",
        "update",
        "edit",
        "source",
        "link",
        "url",
        "tip",
        "caution",
        "reminder",
        "fyi",
        "answer key",
        "agenda",
        "action",
        "action items",
        "nota",
        "notas",
        "asunto",
        "fecha",
        "hora",
        "aviso",
        "resumen",
        "ejemplo",
        "assunto",
        "data",
        "resumo",
        "exemplo",
        "remarque",
        "objet",
        "heure",
        "attention",
        "résumé",
        "exemple",
        "hinweis",
        "anmerkung",
        "betreff",
        "datum",
        "uhrzeit",
        "achtung",
        "beispiel",
        "zusammenfassung",
        "oggetto",
        "ora",
        "avviso",
        "riepilogo",
        "esempio",
        "примечание",
        "тема",
        "дата",
        "время",
        "внимание",
        "ملاحظة",
        "الموضوع",
        "التاريخ",
        "الوقت",
        "नोट",
        "विषय",
        "दिनांक",
        "समय",
        "注",
        "注意",
        "备注",
        "注記",
        "日付",
        "時間",
        "时间",
    }
)


def _split_label(line: str) -> tuple[str, str] | None:
    """Return (speaker, text) when a line opens with a speaker label."""
    match = _LABEL.match(line)
    if not match:
        return None
    label = match.group("label").strip()
    if not label or unicodedata.category(label[0])[0] != "L":
        return None
    if any(
        not (unicodedata.category(char)[0] in {"L", "M", "N"} or char in _LABEL_PUNCTUATION)
        for char in label
    ):
        return None
    if len(label.split()) > _MAX_LABEL_WORDS or label.casefold() in _NOT_SPEAKERS:
        return None
    return label, match.group("text").strip()


# Plain text ---------------------------------------------------------------

_TXT_TIMESTAMP = re.compile(
    r"^[\[(](?P<time>(?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d+)?)[\])]\s*(?P<rest>.*)$"
)


def _parse_txt(content: str, out: _Collector) -> None:
    """One segment per turn.

    A turn starts at a "Speaker: text" line, a timestamped line, or the first
    line after a blank line, and runs until the next of those. Lines inside a
    turn are kept on separate lines of the segment text. A label alone on its
    line takes the text that follows it.
    """
    current: _Draft | None = None
    for raw_line in content.split("\n"):
        line = raw_line.strip()
        if not line:
            if current is not None:
                out.add(current)
            current = None
            continue
        start = None
        if stamped := _TXT_TIMESTAMP.match(line):
            try:
                start = _clock_seconds(stamped.group("time"))
                line = stamped.group("rest")
            except ValueError:
                start = None  # not a valid time: keep the line as written
        labelled = _split_label(line)
        if labelled or start is not None or current is None:
            if current is not None:
                out.add(current)
            speaker, text = labelled if labelled else (None, line)
            current = _Draft(speaker=speaker, text=text, start=start)
        else:
            current.text = f"{current.text}\n{line}" if current.text else line
    if current is not None:
        out.add(current)


# Subtitles ----------------------------------------------------------------

_CUE_TIME = r"(?:(?P<{0}h>\d+):)?(?P<{0}m>\d{{2}}):(?P<{0}s>\d{{2}})[.,](?P<{0}f>\d{{1,3}})"
_CUE_TIMING = re.compile(
    r"^" + _CUE_TIME.format("a") + r"\s*-->\s*" + _CUE_TIME.format("b") + r"(?:\s.*)?$"
)
_VOICE = re.compile(r"<v(?:\.[^\s>]*)?\s+(?P<name>[^>]+)>")
_TAG = re.compile(r"</?[^>]*>")


def _parse_subtitles(content: str, out: _Collector) -> None:
    for number, block in enumerate(re.split(r"\n\s*\n", content), start=1):
        lines = [line for line in block.split("\n") if line.strip()]
        if not lines or lines[0].startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        timing_at = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing_at is None:
            out.warn("cue_skipped", f"Cue {number} has no timing line and was skipped.")
            continue
        timing = _CUE_TIMING.match(lines[timing_at].strip())
        if not timing:
            out.warn("cue_skipped", f"Cue {number} has an unreadable timing line and was skipped.")
            continue
        try:
            start, end = _cue_seconds(timing, "a"), _cue_seconds(timing, "b")
        except ValueError:
            out.warn("cue_skipped", f"Cue {number} has a time out of range and was skipped.")
            continue
        if end < start:
            out.warn(
                "invalid_time", f"Cue {number} ends before it starts; its end time was dropped."
            )
            end = None
        payload = " ".join(lines[timing_at + 1 :])
        voice = _VOICE.search(payload)
        speaker = html.unescape(voice.group("name")).strip() if voice else None
        text = html.unescape(_TAG.sub("", payload)).strip()
        if speaker is None and (labelled := _split_label(text)):
            speaker, text = labelled
        out.add(_Draft(speaker=speaker or None, text=text, start=start, end=end))


def _cue_seconds(match: re.Match[str], side: str) -> float:
    """Seconds from a cue time; minutes and seconds must be below 60."""
    hours = int(match.group(f"{side}h") or 0)
    minutes, seconds = int(match.group(f"{side}m")), int(match.group(f"{side}s"))
    if minutes >= 60 or seconds >= 60:
        raise ValueError("minute or second out of range")
    fraction = match.group(f"{side}f").ljust(3, "0")
    return hours * 3600 + minutes * 60 + seconds + int(fraction) / 1000


def _clock_seconds(value: str) -> float:
    """Seconds from [h:]m:s[.f]; every part after the first must be below 60."""
    parts = [float(part) for part in value.replace(",", ".").split(":")]
    if any(not 0 <= part < 60 for part in parts[1:]):
        raise ValueError("minute or second out of range")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds


# CSV and JSON -------------------------------------------------------------

_COLUMNS: dict[str, tuple[str, ...]] = {
    "text": ("text", "transcript", "utterance", "content", "message", "sentence"),
    "speaker": ("speaker", "speaker_name", "role", "participant", "name", "channel"),
    "start": ("start", "start_time", "start_seconds", "begin", "start_sec"),
    "end": ("end", "end_time", "end_seconds", "stop", "end_sec"),
}


def _field_time(value: object) -> float | None:
    """Seconds from a number or an [h:]mm:ss[.fff] string; None if absent."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("not a time")
    if isinstance(value, int | float):
        seconds = float(value)
    else:
        text = str(value).strip()
        seconds = _clock_seconds(text) if ":" in text else float(text)
    if not seconds >= 0 or seconds == float("inf"):
        raise ValueError("not a time")
    return seconds


def _timed_draft(
    speaker: object, text: object, start: object, end: object, out: _Collector, where: str
) -> _Draft:
    try:
        start_seconds, end_seconds = _field_time(start), _field_time(end)
    except (TypeError, ValueError):
        out.warn("invalid_time", f"{where} has an unreadable time; its times were dropped.")
        start_seconds = end_seconds = None
        # Keep whichever of the two parses.
        for name, value in (("start", start), ("end", end)):
            try:
                parsed = _field_time(value)
            except (TypeError, ValueError):
                continue
            if name == "start":
                start_seconds = parsed
            else:
                end_seconds = parsed
    if start_seconds is not None and end_seconds is not None and end_seconds < start_seconds:
        out.warn("invalid_time", f"{where} ends before it starts; its end time was dropped.")
        end_seconds = None
    label = str(speaker).strip() if speaker not in (None, "") else None
    return _Draft(speaker=label, text=str(text), start=start_seconds, end=end_seconds)


def _parse_csv(content: str, out: _Collector) -> None:
    rows = csv.reader(io.StringIO(content))
    header = next(rows, None)
    if not header:
        return
    names = [name.strip().casefold() for name in header]
    columns = {
        role: next((names.index(alias) for alias in aliases if alias in names), None)
        for role, aliases in _COLUMNS.items()
    }
    if columns["text"] is None:
        raise InputError(
            "csv_no_text_column",
            "The CSV header has no text column; name it one of: " + ", ".join(_COLUMNS["text"]),
        )
    for number, row in enumerate(rows, start=2):
        if not row:
            continue
        if len(row) != len(header):
            out.warn(
                "row_skipped",
                f"Row {number} has {len(row)} fields but the header has {len(header)}; "
                "it was skipped.",
            )
            continue

        def cell(role: str, row: list[str] = row) -> str | None:
            index = columns[role]
            return row[index] if index is not None else None

        out.add(
            _timed_draft(
                cell("speaker"), cell("text"), cell("start"), cell("end"), out, f"Row {number}"
            )
        )


def _parse_json(content: str, out: _Collector) -> None:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        raise InputError("json_invalid", "The file is not valid JSON.") from None
    items: object = data.get("segments") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise InputError(
            "json_not_a_transcript",
            'Expected a list of segments or an object with a "segments" list.',
        )
    for number, item in enumerate(_objects(items), start=1):
        if item is None or not isinstance(item.get("text"), str):
            out.warn("segment_skipped", f"Segment {number} has no text and was skipped.")
            continue

        def pick(role: str, item: dict = item) -> object:
            return next((item[key] for key in _COLUMNS[role] if key in item), None)

        draft = _timed_draft(
            pick("speaker"), item["text"], pick("start"), pick("end"), out, f"Segment {number}"
        )
        out.add(draft)


def _objects(items: Iterable[object]) -> Iterable[dict | None]:
    for item in items:
        yield item if isinstance(item, dict) else None
