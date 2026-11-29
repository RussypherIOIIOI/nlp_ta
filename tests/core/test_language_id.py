"""Offline language identification and the tier each result gets."""

import pytest

from nlp_ta.language_id import UNDETERMINED, detect_language, identify, text_supported_languages
from nlp_ta.languages import LanguageTier

SAMPLES = {
    "en": "My internet has not worked since yesterday and nobody calls me back.",
    "es": "Hola, llamo porque el servicio de internet no funciona desde ayer.",
    "pt": "Olá, a minha internet não funciona desde ontem e ninguém me ajuda.",
    "fr": "Bonjour, ma connexion internet ne fonctionne plus depuis hier soir.",
    "de": "Hallo, mein Internet funktioniert seit gestern nicht mehr richtig.",
    "it": "Buongiorno, la mia connessione internet non funziona da ieri sera.",
    "ru": "Здравствуйте, мой интернет не работает со вчерашнего дня.",
    "ar": "مرحبا، الإنترنت لا يعمل عندي منذ يوم أمس ولا أحد يساعدني.",
    "hi": "नमस्ते, मेरा इंटरनेट कल से काम नहीं कर रहा है।",
    "zh": "你好，我的网络从昨天开始就不能用了，请帮帮我。",
    "ja": "こんにちは、昨日からインターネットが繋がりません。",
}


@pytest.mark.parametrize(("language", "text"), sorted(SAMPLES.items()))
def test_every_tier_1_language_is_identified_offline(language, text):
    detection = detect_language(text)
    assert detection.language == language
    assert detection.tier is LanguageTier.FULL
    assert detection.detector.startswith("py3langid ")


def test_fragments_are_undetermined_rather_than_guessed():
    detection, uncertain = identify("ok")
    assert uncertain is True
    assert detection.language == UNDETERMINED
    assert detection.tier is LanguageTier.UNSUPPORTED


def test_caller_supplied_language_is_used_as_given():
    detection, uncertain = identify("ok", language="pt-br")
    assert (detection.language, detection.confidence, detection.detector) == (
        "pt-BR",
        1.0,
        "caller",
    )
    assert uncertain is False


def test_languages_outside_tier_1_with_text_support_are_partial():
    detection, _ = identify("Hallo, mijn internet werkt al sinds gisteren niet meer.")
    assert detection.language == "nl"
    assert "nl" in text_supported_languages()
    assert detection.tier is LanguageTier.PARTIAL
