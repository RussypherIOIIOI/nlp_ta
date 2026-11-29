"""Redaction of formatted personal identifiers.

These recognizers are deterministic and language-independent in what they
find, so redaction runs for every language tier. Each one validates what it
matches rather than trusting a pattern alone:

- email addresses;
- phone numbers, through libphonenumber metadata (phonenumbers), checked as
  valid numbers for the regions the language suggests or in international
  format anywhere;
- payment card numbers of 13 to 19 digits that pass the Luhn check;
- IBANs that pass the ISO 13616 mod 97 check;
- IPv4 and IPv6 addresses that the standard library parses.

Names and street addresses need a model (GLiNER in the plan) and are not
found here. Matches are replaced with placeholders such as "[PHONE]"; the
original text is never stored, logged or returned.
"""

from __future__ import annotations

import bisect
import ipaddress
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

import phonenumbers
import yaml
from phonenumbers import SUPPORTED_REGIONS

from nlp_ta.languages import canonical_tag

# Most specific first: when two matches overlap, the earlier kind wins.
KINDS: tuple[str, ...] = ("iban", "card", "email", "ip", "phone")
_PRIORITY = {kind: rank for rank, kind in enumerate(KINDS)}

PLACEHOLDER_PATTERN = re.compile(r"\[(?:EMAIL|PHONE|CARD|IBAN|IP|NAME|ADDRESS)(?: \d+)?\]")

# A line break may follow the "@" or a dot, where wrapped text usually
# breaks an address.
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@\n?[\w-]+(?:\.\n?[\w-]+)*\.\n?[^\W\d_]{2,}(?![\w-])")
# Case-insensitive: people type IBANs in lower case too. The mod 97 check
# keeps ordinary words out.
_IBAN = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_CARD = re.compile(r"(?<![\d.,-])\d(?:[ -]?\d){12,18}(?![\d,-]|\.\d)")
_IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
# Two to seven colon groups (a group may be empty, as in "::1"), ending in a
# hex group or an embedded IPv4 address ("::ffff:192.0.2.1"). Candidates are
# validated with the ipaddress module, so times such as 10:30:45 drop out.
_IPV6 = re.compile(
    r"(?<![\w:.])(?:[0-9A-Fa-f]{0,4}:){2,7}(?:(?:\d{1,3}\.){3}\d{1,3}|[0-9A-Fa-f]{0,4})(?![\w:]|\.\d)"
)

# Used when a language has no regions in data/phone_regions.yaml.
_DEFAULT_REGIONS = ("US", "GB")


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    kind: str


def find_pii(text: str, language: str) -> list[Span]:
    """Non-overlapping identifier spans, in text order."""
    candidates = [
        *_emails(text),
        *_ibans(text),
        *_cards(text),
        *_ips(text),
        *_phones(text, language),
    ]
    # Kept sorted by start, so each candidate is checked against its two
    # neighbours only: O(n log n) however many identifiers a text holds.
    chosen: list[Span] = []
    starts: list[int] = []
    for span in sorted(candidates, key=lambda s: (_PRIORITY[s.kind], s.start - s.end, s.start)):
        position = bisect.bisect_left(starts, span.start)
        if position > 0 and chosen[position - 1].end > span.start:
            continue
        if position < len(chosen) and chosen[position].start < span.end:
            continue
        chosen.insert(position, span)
        starts.insert(position, span.start)
    return chosen


def redact(text: str, language: str) -> tuple[str, Counter[str]]:
    """Replace each identifier with a placeholder; return the text and counts by kind."""
    counts: Counter[str] = Counter()
    pieces: list[str] = []
    cursor = 0
    for span in find_pii(text, language):
        pieces.append(text[cursor : span.start])
        pieces.append(f"[{span.kind.upper()}]")
        counts[span.kind] += 1
        cursor = span.end
    pieces.append(text[cursor:])
    return "".join(pieces), counts


def strip_placeholders(text: str) -> str:
    """Blank out placeholders so analysis never treats "[PHONE]" as the word phone."""
    return PLACEHOLDER_PATTERN.sub(" ", text)


class SpeakerRedactor:
    """Redacts speaker labels that are themselves identifiers.

    Conference bridges often label a dial-in speaker with their phone number.
    Each distinct identifier gets its own numbered placeholder ("[PHONE 1]",
    "[PHONE 2]") so different speakers stay distinct after redaction.
    """

    def __init__(self, language: str, reserved: Iterable[str] = ()) -> None:
        self._language = language
        self._labels: dict[str, str] = {}
        # Labels already present in the transcript. A generated placeholder
        # skips these, so a literal "[PHONE 1]" speaker is never merged with a
        # redacted one.
        self._taken: set[str] = set(reserved)
        self._next: Counter[str] = Counter()
        self.counts: Counter[str] = Counter()

    def redact(self, label: str) -> str:
        if label in self._labels:
            return self._labels[label]
        spans = find_pii(label, self._language)
        if not spans:
            replacement = label
        else:
            # A label that contains an identifier is replaced whole: the rest of
            # it ("Dial-in user") rarely helps and may hold a name.
            kind = spans[0].kind
            self.counts[kind] += 1
            while True:
                self._next[kind] += 1
                replacement = f"[{kind.upper()} {self._next[kind]}]"
                if replacement not in self._taken:
                    break
            self._taken.add(replacement)
        self._labels[label] = replacement
        return replacement


def _emails(text: str) -> list[Span]:
    return [Span(m.start(), m.end(), "email") for m in _EMAIL.finditer(text)]


def _ibans(text: str) -> list[Span]:
    spans = []
    for match in _IBAN.finditer(text):
        compact = match.group().replace(" ", "").upper()
        if 15 <= len(compact) <= 34 and _iban_checksum_ok(compact):
            spans.append(Span(match.start(), match.end(), "iban"))
    return spans


def _iban_checksum_ok(iban: str) -> bool:
    rearranged = iban[4:] + iban[:4]
    digits = "".join(str(int(char, 36)) for char in rearranged)
    return int(digits) % 97 == 1


def _cards(text: str) -> list[Span]:
    spans = []
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and set(digits) != {"0"} and _luhn_ok(digits):
            spans.append(Span(match.start(), match.end(), "card"))
    return spans


def _luhn_ok(digits: str) -> bool:
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def _ips(text: str) -> list[Span]:
    spans = []
    for pattern in (_IPV4, _IPV6):
        for match in pattern.finditer(text):
            if not any(char.isalnum() for char in match.group()):
                continue  # a bare "::" is punctuation, not an address
            try:
                ipaddress.ip_address(match.group())
            except ValueError:
                continue
            spans.append(Span(match.start(), match.end(), "ip"))
    return spans


@cache
def _region_table() -> dict[str, tuple[str, ...]]:
    raw = yaml.safe_load(files("nlp_ta").joinpath("data/phone_regions.yaml").read_text("utf-8"))
    return {str(language): tuple(regions) for language, regions in raw.items()}


@cache
def phone_regions(language: str) -> tuple[tuple[str, ...], bool]:
    """Regions whose national formats are tried, and whether any are known.

    A region subtag in the tag ("nl-BE", "es-MX") comes first. When nothing
    is known for the language, US and GB formats are tried and the second
    value is False, so the caller can warn that national formats may be missed.
    """
    parts = canonical_tag(language).split("-")
    regions = list(_region_table().get(parts[0], ()))
    tagged = [p for p in parts[1:] if len(p) == 2 and p.isalpha() and p in SUPPORTED_REGIONS]
    for region in reversed(tagged):
        if region in regions:
            regions.remove(region)
        regions.insert(0, region)
    if not regions:
        return _DEFAULT_REGIONS, False
    return tuple(regions), True


def _phones(text: str, language: str) -> list[Span]:
    regions, _ = phone_regions(language)
    found: set[Span] = set()
    for region in (*regions, "ZZ"):
        matcher = phonenumbers.PhoneNumberMatcher(
            text, region, leniency=phonenumbers.Leniency.VALID
        )
        for match in matcher:
            found.add(Span(match.start, match.end, "phone"))
    return sorted(found)
