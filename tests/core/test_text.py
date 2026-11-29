"""Normalisation, sentence splitting and tokenisation across scripts."""

import pytest

from nlp_ta.text import count_words, normalise, split_sentences, tokens


def test_normalise_composes_unicode_and_tidies_whitespace():
    decomposed = "José  llamo\t hoy  \r\nOtra   linea \r"
    assert normalise(decomposed, "es") == "José llamo hoy\nOtra linea"


def test_normalise_removes_invisible_characters_but_keeps_joiners():
    # Zero-width space and byte order mark are noise; ZWJ and ZWNJ change how
    # Devanagari and Persian render, so they stay.
    text = "﻿hel​lo क्‍ष"
    assert normalise(text, "hi") == "hello क्‍ष"


def test_normalise_keeps_digits_punctuation_and_content():
    text = "Order #4521 cost $19.99 (incl. tax) at 5:00 - ok?"
    assert normalise(text, "en") == text


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("Hello there. How are you? Fine!", "en", ["Hello there.", "How are you?", "Fine!"]),
        (
            "Dr. Smith called at 3.30 today. He was late.",
            "en",
            ["Dr. Smith called at 3.30 today.", "He was late."],
        ),
        ("¿Funciona? ¡No! Sr. Pérez llamó.", "es", ["¿Funciona?", "¡No!", "Sr. Pérez llamó."]),
        ("今日は雨です。明日は晴れ！本当？", "ja", ["今日は雨です。", "明日は晴れ！", "本当？"]),
        ("网络断了。我很生气！", "zh", ["网络断了。", "我很生气！"]),
        ("इंटरनेट बंद है। मुझे मदद चाहिए।", "hi", ["इंटरनेट बंद है।", "मुझे मदद चाहिए।"]),
        ("هل يعمل؟ لا يعمل.", "ar", ["هل يعمل؟", "لا يعمل."]),
        ('He said "stop." Then he left.', "en", ['He said "stop."', "Then he left."]),
        ("First line\nSecond line", "en", ["First line", "Second line"]),
        ("Wait... Really?", "en", ["Wait...", "Really?"]),
        ("", "en", []),
    ],
)
def test_split_sentences(text, language, expected):
    assert split_sentences(text, language) == expected


def test_split_keeps_email_and_decimal_intact():
    assert split_sentences("Mail a.b@example.com now. Rate is 2.5 percent.", "en") == [
        "Mail a.b@example.com now.",
        "Rate is 2.5 percent.",
    ]


def test_tokens_for_spaced_scripts_are_casefolded_words():
    assert tokens("Der Straße-Router ist KAPUTT, 2 mal!", "de") == [
        "der",
        "strasse",
        "router",
        "ist",
        "kaputt",
        "2",
        "mal",
    ]


def test_tokens_for_japanese_are_script_runs():
    assert tokens("インターネットが繋がりません", "ja") == [
        "インターネット",
        "が",
        "繋",
        "がりません",
    ]


def test_word_count_counts_characters_for_chinese_and_japanese():
    assert count_words("The router is broken", "en") == 4
    assert count_words("网络断了", "zh") == 4
    assert count_words("ルーター is 壊れた", "ja") == 8


def test_german_ordinal_dates_do_not_end_sentences():
    assert split_sentences("Er kommt am 3. Mai zurück. Dann rufe ich an.", "de") == [
        "Er kommt am 3. Mai zurück.",
        "Dann rufe ich an.",
    ]


def test_numbers_at_the_end_of_a_sentence_still_end_it():
    assert split_sentences("The total was 30. Then he left.", "en") == [
        "The total was 30.",
        "Then he left.",
    ]


def test_normalise_handles_controls_in_large_text_without_per_character_lists():
    text = ("Agent:  hello​ world\x07  \r\n" * 20_000).strip()
    result = normalise(text, "en")
    assert result.splitlines()[0] == "Agent: hello world"
    assert len(result.splitlines()) == 20_000
