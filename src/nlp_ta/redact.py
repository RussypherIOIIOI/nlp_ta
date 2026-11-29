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

import ipaddress
import re
from collections import Counter
from dataclasses import dataclass

import phonenumbers

from nlp_ta.languages import primary_subtag

# Most specific first: when two matches overlap, the earlier kind wins.
KINDS: tuple[str, ...] = ("iban", "card", "email", "ip", "phone")
_PRIORITY = {kind: rank for rank, kind in enumerate(KINDS)}

PLACEHOLDER_PATTERN = re.compile(r"\[(?:EMAIL|PHONE|CARD|IBAN|IP|NAME|ADDRESS)(?: \d+)?\]")

_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[^\W\d_]{2,}(?![\w-])")
_IBAN = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?![A-Za-z0-9])"
)
_CARD = re.compile(r"(?<![\d.,-])\d(?:[ -]?\d){12,18}(?![\d,-]|\.\d)")
_IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
_IPV6 = re.compile(
    r"(?<![\w:])(?:[0-9A-Fa-f]{1,4}:){1,7}:?(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4})*)?(?![\w:])"
)

# Regions whose national number formats are tried for each language, besides
# numbers written in international (+) format, which are found everywhere.
_PHONE_REGIONS: dict[str, tuple[str, ...]] = {
    "en": ("US", "GB", "CA", "AU", "IN"),
    "es": ("ES", "MX", "AR", "CO", "US"),
    "pt": ("BR", "PT"),
    "fr": ("FR", "BE", "CA", "CH"),
    "de": ("DE", "AT", "CH"),
    "it": ("IT", "CH"),
    "ru": ("RU", "KZ", "BY"),
    "ar": ("SA", "AE", "EG", "MA", "JO"),
    "hi": ("IN",),
    "zh": ("CN", "TW", "HK", "SG"),
    "ja": ("JP",),
}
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
    chosen: list[Span] = []
    for span in sorted(candidates, key=lambda s: (_PRIORITY[s.kind], s.start - s.end, s.start)):
        if all(span.end <= other.start or span.start >= other.end for other in chosen):
            chosen.append(span)
    return sorted(chosen)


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

    def __init__(self, language: str) -> None:
        self._language = language
        self._labels: dict[str, str] = {}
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
            replacement = f"[{kind.upper()} {self.counts[kind]}]"
        self._labels[label] = replacement
        return replacement


def _emails(text: str) -> list[Span]:
    return [Span(m.start(), m.end(), "email") for m in _EMAIL.finditer(text)]


def _ibans(text: str) -> list[Span]:
    spans = []
    for match in _IBAN.finditer(text):
        compact = match.group().replace(" ", "")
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
            try:
                ipaddress.ip_address(match.group())
            except ValueError:
                continue
            spans.append(Span(match.start(), match.end(), "ip"))
    return spans


def _phones(text: str, language: str) -> list[Span]:
    regions = _PHONE_REGIONS.get(primary_subtag(language), _DEFAULT_REGIONS)
    found: set[Span] = set()
    for region in (*regions, "ZZ"):
        matcher = phonenumbers.PhoneNumberMatcher(
            text, region, leniency=phonenumbers.Leniency.VALID
        )
        for match in matcher:
            found.add(Span(match.start, match.end, "phone"))
    return sorted(found)
