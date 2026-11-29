"""Telecom terms found in a transcript (the domain stage).

The term lists live in data/telecom_terms.yaml so they can be reviewed
without reading code. Matching runs on redacted text with placeholders
removed, so "[PHONE]" never counts as the word phone.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import cache
from importlib.resources import files

import yaml

from nlp_ta.errors import ProviderUnavailable
from nlp_ta.languages import primary_subtag
from nlp_ta.redact import strip_placeholders
from nlp_ta.schema import DomainMention

PROVIDER = "telecom-lexicon"


@cache
def _lexicons() -> dict[str, dict[str, tuple[str, ...]]]:
    raw = yaml.safe_load(files("nlp_ta").joinpath("data/telecom_terms.yaml").read_text("utf-8"))
    return {
        language: {
            category: tuple(str(term) for term in terms) for category, terms in groups.items()
        }
        for language, groups in raw.items()
    }


def has_lexicon(language: str) -> bool:
    return primary_subtag(language) in _lexicons()


@cache
def lexicon_words(language: str) -> frozenset[str]:
    """The language's one-word terms, case-folded.

    Words inside multi-word terms are not included: "plan de datos" must not
    stop "de" from being a stopword.
    """
    groups = _lexicons().get(primary_subtag(language), {})
    return frozenset(
        term.casefold()
        for terms in groups.values()
        for term in terms
        if not re.search(r"[\s-]", term)
    )


@cache
def _matcher(language: str) -> tuple[re.Pattern[str], dict[str, tuple[str, str]]]:
    groups = _lexicons()[primary_subtag(language)]
    lookup: dict[str, tuple[str, str]] = {}
    for category, terms in groups.items():
        for term in terms:
            key = _key(term)
            lookup.setdefault(key, (term, category))
    # Longest first, so "sim card" wins over "sim" at the same position.
    alternatives = sorted(lookup, key=lambda key: (-len(key), key))
    body = "|".join(r"[\s\-]+".join(map(re.escape, key.split(" "))) for key in alternatives)
    return re.compile(rf"(?<!\w)(?:{body})(?!\w)"), lookup


def _key(term: str) -> str:
    """Case-folded term with hyphens and spacing unified to single spaces."""
    return " ".join(re.split(r"[\s-]+", term.casefold()))


def telecom_mentions(text: str, language: str) -> list[DomainMention]:
    """Telecom terms in `text`, most frequent first."""
    if not has_lexicon(language):
        raise ProviderUnavailable(
            "no_lexicon",
            f"No reviewed telecom term list exists for {primary_subtag(language)!r} yet.",
        )
    pattern, lookup = _matcher(language)
    counts: Counter[str] = Counter(
        _key(match.group()) for match in pattern.finditer(strip_placeholders(text).casefold())
    )
    mentions = [
        DomainMention(term=lookup[key][0], category=lookup[key][1], count=count)
        for key, count in counts.items()
    ]
    return sorted(mentions, key=lambda mention: (-mention.count, mention.term))
