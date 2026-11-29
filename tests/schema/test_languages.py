"""The language tier policy decides which stages run for a language.

Tier 1 languages are commitments: they get every stage and are validated
in the evaluation phase. Other languages get what the installed providers
support, and the result says which stages were skipped.
"""

import pytest

from nlp_ta.languages import (
    TIER_1_TARGETS,
    VALIDATION_ORDER,
    LanguageTier,
    canonical_tag,
    primary_subtag,
    tier_for,
)


def test_tier_1_targets_are_the_validation_set():
    assert {"en", "es", "fr", "de", "pt", "it", "ja", "zh", "ru", "ar", "hi"} == TIER_1_TARGETS


def test_validation_order_covers_every_target_once_starting_with_english():
    assert sorted(VALIDATION_ORDER) == sorted(TIER_1_TARGETS)
    assert VALIDATION_ORDER[0] == "en"


@pytest.mark.parametrize(
    ("tag", "expected"), [("en", "en"), ("pt-BR", "pt"), ("zh-Hans", "zh"), ("EN", "en")]
)
def test_primary_subtag(tag, expected):
    assert primary_subtag(tag) == expected


@pytest.mark.parametrize(
    ("tag", "expected"),
    [("EN", "en"), ("pt-br", "pt-BR"), ("ZH-HANT-tw", "zh-Hant-TW"), ("es-419", "es-419")],
)
def test_canonical_tag(tag, expected):
    assert canonical_tag(tag) == expected


def test_tier_1_by_primary_subtag():
    assert tier_for("pt-BR") is LanguageTier.FULL
    assert tier_for("zh-Hant") is LanguageTier.FULL


def test_tier_2_when_text_providers_support_the_language():
    assert tier_for("sw", text_supported={"sw"}) is LanguageTier.PARTIAL


def test_tier_3_when_only_speech_or_language_id_supports_it():
    assert tier_for("lg", speech_supported={"lg"}) is LanguageTier.TRANSCRIPTION_ONLY


def test_unknown_language_is_unsupported():
    assert tier_for("xx") is LanguageTier.UNSUPPORTED
