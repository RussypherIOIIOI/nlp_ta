"""Language tier policy.

"All languages" is not achievable with open models, so the pipeline commits
to tiers instead (see the overhaul plan):

- Tier 1 (FULL): every stage, validated by the evaluation suite.
- Tier 2 (PARTIAL): the text providers support the language, but sentiment
  and entity quality is unmeasured, so those stages are skipped by default.
- Tier 3 (TRANSCRIPTION_ONLY): speech-to-text or language ID only.
- Tier 4 (UNSUPPORTED): language ID runs, so the caller learns what it was.

Tier 1 membership is a deliberate list. Tiers 2 and 3 come from the language
lists of the providers installed at run time, which Build supplies. This
module imports nothing from the rest of the package, so the schema and the
stage plan can both depend on it.
"""

from __future__ import annotations

from collections.abc import Collection
from enum import IntEnum


class LanguageTier(IntEnum):
    """How much of the pipeline is validated for a language."""

    FULL = 1
    PARTIAL = 2
    TRANSCRIPTION_ONLY = 3
    UNSUPPORTED = 4


# The validation targets for tier 1. A language stays on this list only if
# the evaluation phase shows it meets the thresholds in evals/criteria.yaml.
TIER_1_TARGETS: frozenset[str] = frozenset(
    {"en", "es", "fr", "de", "pt", "it", "ja", "zh", "ru", "ar", "hi"}
)

# Order in which tier 1 languages are validated. English first, for parity
# with the legacy application; then the other Latin-script languages, which
# share tokenisation and segmentation behaviour; then Cyrillic, Arabic and
# Devanagari; Chinese and Japanese last, since they need the most
# segmentation work. The owner may reorder.
VALIDATION_ORDER: tuple[str, ...] = (
    "en",
    "es",
    "pt",
    "fr",
    "de",
    "it",
    "ru",
    "ar",
    "hi",
    "zh",
    "ja",
)


def primary_subtag(tag: str) -> str:
    """The language part of a BCP 47 tag, lower-cased: "pt-BR" gives "pt"."""
    return tag.split("-", 1)[0].lower()


def canonical_tag(tag: str) -> str:
    """BCP 47 tags are case-insensitive; return the conventional casing.

    The language subtag is lower case, a 4-letter script subtag is title case,
    a 2-letter region subtag is upper case, and everything else (numeric
    regions such as 419, variants) is lower case: "zh-hant-tw" gives
    "zh-Hant-TW". Validation of the shape happens after this.
    """
    parts = tag.split("-")
    out = [parts[0].lower()]
    for part in parts[1:]:
        if len(part) == 4 and part.isalpha():
            out.append(part.title())
        elif len(part) == 2 and part.isalpha():
            out.append(part.upper())
        else:
            out.append(part.lower())
    return "-".join(out)


def tier_for(
    tag: str,
    *,
    text_supported: Collection[str] = (),
    speech_supported: Collection[str] = (),
) -> LanguageTier:
    """Tier of a language, given the primary subtags the providers support."""
    language = primary_subtag(tag)
    if language in TIER_1_TARGETS:
        return LanguageTier.FULL
    if language in text_supported:
        return LanguageTier.PARTIAL
    if language in speech_supported:
        return LanguageTier.TRANSCRIPTION_ONLY
    return LanguageTier.UNSUPPORTED
