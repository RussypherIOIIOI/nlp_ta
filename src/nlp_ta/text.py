"""Text normalisation, sentence splitting and tokenisation.

These are the deterministic, dependency-free defaults. They work for every
script the tier 1 languages use (Latin, Cyrillic, Arabic, Devanagari, Han,
Hiragana, Katakana) and are the fallback when a model-based segmenter such
as wtpsplit SaT is not installed.

Normalisation is deliberately conservative. The legacy application deleted
content words, clock times and line openers while "cleaning"; this module
changes only encoding and spacing, never the words.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections.abc import Iterator
from functools import cache

from nlp_ta.languages import primary_subtag

# Zero-width space, word joiner and byte order mark carry no meaning in a
# transcript. Zero-width joiner and non-joiner (U+200D, U+200C) are kept:
# they change how Devanagari, Arabic-script and emoji sequences render.
_INVISIBLE = {"​", "⁠", "﻿"}
_KEEP_FORMAT = {"‌", "‍"}

# Terminators that end a sentence wherever they appear: CJK full stops and
# marks, the Devanagari danda, the Arabic question mark and the Urdu full stop.
_HARD_TERMINATORS = set("。｡！？।॥؟۔")
# Terminators that end a sentence only when followed by a space or line end.
_SOFT_TERMINATORS = set(".!?…‼⁇⁈⁉")
# Closing quotes and brackets that belong to the sentence they follow.
_CLOSERS = set("\"')]}’”»」』】》）〉")

# Abbreviations that end in a full stop without ending a sentence, compared
# case-insensitively and without their final full stop. Kept short on
# purpose: ambiguous words such as "no" (number or negation) are left out.
_ABBREVIATIONS: dict[str, frozenset[str]] = {
    "common": frozenset({"dr", "prof", "sr", "sra", "srta", "st", "etc", "vs", "ca", "nr", "tel"}),
    "en": frozenset(
        {
            "mr",
            "mrs",
            "ms",
            "jr",
            "e.g",
            "i.e",
            "approx",
            "dept",
            "inc",
            "ltd",
            "corp",
            "co",
            "jan",
            "feb",
            "mar",
            "apr",
            "jun",
            "jul",
            "aug",
            "sep",
            "sept",
            "oct",
            "nov",
            "dec",
        }
    ),
    "es": frozenset({"dra", "ud", "uds", "lic", "ing", "pág", "núm", "aprox", "av", "avda"}),
    "pt": frozenset({"dra", "av", "pág", "núm", "aprox"}),
    "fr": frozenset({"m", "mme", "mlle", "pr", "cf", "env", "av"}),
    "de": frozenset({"z.b", "d.h", "u.a", "usw", "bzw", "evtl", "ggf", "inkl", "str"}),
    "it": frozenset({"sig", "dott", "ecc", "pag", "tel"}),
    "ru": frozenset({"т.е", "т.д", "т.п", "г", "ул", "см", "др"}),
}

# Languages that write ordinals with a full stop ("am 3. Mai"). A number of
# one or two digits followed by a full stop and a month name continues the
# sentence. Other ordinals stay ambiguous with a sentence ending in a number.
_ORDINAL_MONTHS: dict[str, frozenset[str]] = {
    "de": frozenset(
        {
            "januar",
            "jänner",
            "februar",
            "märz",
            "april",
            "mai",
            "juni",
            "juli",
            "august",
            "september",
            "oktober",
            "november",
            "dezember",
            "jan",
            "feb",
            "mär",
            "apr",
            "jun",
            "jul",
            "aug",
            "sep",
            "sept",
            "okt",
            "nov",
            "dez",
        }
    ),
}

_CJK_LANGUAGES = frozenset({"ja", "zh"})


def normalise(text: str, language: str) -> str:
    """Unicode NFC, unified line endings and single spaces; words untouched.

    Works on whole strings with str.translate and regular expressions, never a
    per-character list, so a file at the size limit does not multiply its
    memory. `language` is accepted so per-language rules can be added without
    changing callers; no current rule depends on it.
    """
    del language
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = text.translate(_drop_table())
    text = _HORIZONTAL_SPACE.sub(" ", text)
    return _SPACE_AROUND_NEWLINE.sub("\n", text).strip(" \n")


_HORIZONTAL_SPACE = re.compile(r"[^\S\n]+")
_SPACE_AROUND_NEWLINE = re.compile(r" ?\n ?")


@cache
def _drop_table() -> dict[int, None]:
    """Code points normalise() deletes: invisible marks and control or format
    characters, except whitespace (turned into spaces) and the joiners."""
    table: dict[int, None] = {ord(char): None for char in _INVISIBLE}
    for code in range(sys.maxunicode + 1):
        char = chr(code)
        if (
            unicodedata.category(char) in {"Cc", "Cf"}
            and not char.isspace()
            and char not in _KEEP_FORMAT
        ):
            table[code] = None
    return table


def split_sentences(text: str, language: str) -> list[str]:
    """Split text into sentences. Line breaks always end a sentence."""
    code = primary_subtag(language)
    abbreviations = _ABBREVIATIONS["common"] | _ABBREVIATIONS.get(code, frozenset())
    months = _ORDINAL_MONTHS.get(code, frozenset())
    sentences: list[str] = []
    for line in text.split("\n"):
        sentences.extend(_split_line(line, abbreviations, months))
    return sentences


def _split_line(line: str, abbreviations: frozenset[str], months: frozenset[str]) -> Iterator[str]:
    start = 0
    position = 0
    length = len(line)
    while position < length:
        char = line[position]
        if char not in _HARD_TERMINATORS and char not in _SOFT_TERMINATORS:
            position += 1
            continue
        hard = char in _HARD_TERMINATORS
        end = position + 1
        # Absorb a run of terminators ("?!", "...") and any closing marks.
        while end < length and (line[end] in _HARD_TERMINATORS or line[end] in _SOFT_TERMINATORS):
            hard = hard or line[end] in _HARD_TERMINATORS
            end += 1
        while end < length and line[end] in _CLOSERS:
            end += 1
        at_boundary = end == length or line[end].isspace()
        continues = _is_abbreviation(line, start, position, abbreviations) or _is_ordinal_date(
            line, start, position, end, months
        )
        if hard or (at_boundary and not continues):
            sentence = line[start:end].strip()
            if sentence:
                yield sentence
            start = end
        position = end
    tail = line[start:].strip()
    if tail:
        yield tail


def _is_abbreviation(line: str, start: int, stop: int, abbreviations: frozenset[str]) -> bool:
    """Whether the full stop at `stop` closes an abbreviation or an initial."""
    if line[stop] != ".":
        return False
    word_start = stop
    while word_start > start and not line[word_start - 1].isspace():
        word_start -= 1
    word = line[word_start:stop].lstrip("([{\"'«“‘¿¡")
    if len(word) == 1 and word.isalpha() and word.isupper():
        return True
    return word.casefold() in abbreviations


def _is_ordinal_date(line: str, start: int, stop: int, end: int, months: frozenset[str]) -> bool:
    """Whether "3." at `stop` is an ordinal day followed by a month name."""
    if not months or line[stop] != "." or end != stop + 1:
        return False
    word_start = stop
    while word_start > start and not line[word_start - 1].isspace():
        word_start -= 1
    number = line[word_start:stop]
    if not (number.isdigit() and len(number) <= 2):
        return False
    following = line[end:].split(maxsplit=1)
    return bool(following) and following[0].strip(".,;:").casefold() in months


def _is_word_char(char: str) -> bool:
    # Letters, digits and combining marks. Python's \w misses combining marks,
    # which would cut Devanagari and Arabic words apart.
    return unicodedata.category(char)[0] in {"L", "N", "M"} or char in _KEEP_FORMAT


def _cjk_script(char: str) -> str | None:
    code = ord(char)
    if 0x3040 <= code <= 0x309F:
        return "hiragana"
    if 0x30A0 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF or 0xFF66 <= code <= 0xFF9F:
        return "katakana"
    if (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x2FA1F
        or code == 0x3005
    ):
        return "han"
    return None


def tokens(text: str, language: str) -> list[str]:
    """Case-folded word tokens.

    Chinese and Japanese are not written with spaces, so for them a token is
    a run of one script (Han, Hiragana or Katakana). That is a rough unit, but
    it needs no dictionary; a morphological analyser can replace it later.
    """
    cjk = primary_subtag(language) in _CJK_LANGUAGES
    result: list[str] = []
    current: list[str] = []
    current_script: str | None = None

    def flush() -> None:
        if current:
            result.append("".join(current).casefold())
            current.clear()

    for char in text:
        script = _cjk_script(char) if cjk else None
        if script is not None:
            if script != current_script:
                flush()
            current_script = script
            current.append(char)
        elif _is_word_char(char):
            if current_script is not None:
                flush()
                current_script = None
            current.append(char)
        else:
            flush()
            current_script = None
    flush()
    return result


def count_words(text: str, language: str) -> int:
    """Words in spaced scripts; characters for Chinese and Japanese text."""
    total = 0
    for token in tokens(text, language):
        total += len(token) if _cjk_script(token[0]) is not None else 1
    return total
