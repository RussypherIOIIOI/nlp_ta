"""Deterministic redaction of formatted identifiers (criterion pii-formatted-recall).

The synthetic values are reserved or published test values: Visa and
Mastercard test card numbers, the IBAN examples from the ECBS registry, US
555-01xx and UK Ofcom drama numbers, and documentation IP ranges.
"""

import pytest

from nlp_ta.redact import SpeakerRedactor, find_pii, phone_regions, redact, strip_placeholders

# (text, language, kind, value) for every identifier in the synthetic set.
SYNTHETIC_PII = [
    ("Write to jane.doe+billing@example.com today", "en", "email", "jane.doe+billing@example.com"),
    ("Mi correo es josé.pérez@ejemplo.es", "es", "email", "josé.pérez@ejemplo.es"),
    ("Call me on +1 202-555-0143 please", "en", "phone", "+1 202-555-0143"),
    ("My number is (415) 555-2671", "en", "phone", "(415) 555-2671"),
    ("Ring 020 7946 0958 after five", "en", "phone", "020 7946 0958"),
    ("Llámeme al 612 34 56 78", "es", "phone", "612 34 56 78"),
    ("Mein Handy: +49 30 901820", "de", "phone", "+49 30 901820"),
    ("Mon numéro est le 01 23 45 67 89", "fr", "phone", "01 23 45 67 89"),
    ("電話番号は03-1234-5678です", "ja", "phone", "03-1234-5678"),
    ("Card 4111 1111 1111 1111 expired", "en", "card", "4111 1111 1111 1111"),
    ("Tarjeta 5555-5555-5555-4444 rechazada", "es", "card", "5555-5555-5555-4444"),
    ("Pay 4012888888881881 now", "en", "card", "4012888888881881"),
    ("IBAN GB82 WEST 1234 5698 7654 32 please", "en", "iban", "GB82 WEST 1234 5698 7654 32"),
    ("Konto DE89370400440532013000 belasten", "de", "iban", "DE89370400440532013000"),
    ("Router at 192.0.2.17 is down", "en", "ip", "192.0.2.17"),
    ("Address 2001:db8::8a2e:370:7334 fails", "en", "ip", "2001:db8::8a2e:370:7334"),
]


@pytest.mark.parametrize(("text", "language", "kind", "value"), SYNTHETIC_PII)
def test_redaction_finds_every_formatted_identifier(text, language, kind, value):
    spans = find_pii(text, language)
    assert [(span.kind, text[span.start : span.end]) for span in spans] == [(kind, value)]


@pytest.mark.parametrize(("text", "language", "kind", "value"), SYNTHETIC_PII)
def test_redaction_replaces_the_value_and_counts_it(text, language, kind, value):
    redacted, counts = redact(text, language)
    assert value not in redacted
    assert f"[{kind.upper()}]" in redacted
    assert counts == {kind: 1}


@pytest.mark.parametrize(
    "text",
    [
        "The call was at 10:30 on 2026-11-29 and lasted 12:05 minutes.",
        "Order 12345 cost $1,299.99 and invoice INV-2026-0042 is open.",
        "Version 4.2.1 of the app, ticket #98765, room 101.",
        "Card ending 1111 and 4111 1111 1111 1112 (fails the Luhn check).",
        "The account GB00 WEST 1234 5698 7654 32 has a bad checksum.",
        "Ratio 3:2:1 and the time 10:30:45 are not addresses.",
    ],
)
def test_redaction_leaves_ordinary_numbers_alone(text):
    assert find_pii(text, "en") == []


def test_overlapping_matches_keep_the_most_specific_kind():
    # A card number is also a run of digits phone matching could claim.
    text = "4111111111111111"
    assert [span.kind for span in find_pii(text, "en")] == ["card"]


def test_counts_cover_several_kinds():
    text = "Mail a@example.com or b@example.org, card 4111 1111 1111 1111."
    redacted, counts = redact(text, "en")
    assert redacted == "Mail [EMAIL] or [EMAIL], card [CARD]."
    assert counts == {"email": 2, "card": 1}


def test_placeholders_can_be_stripped_before_analysis():
    assert strip_placeholders("Call [PHONE] about the [CARD] and [PHONE 2]").split() == [
        "Call",
        "about",
        "the",
        "and",
    ]


def test_speaker_labels_with_identifiers_get_stable_numbered_placeholders():
    speakers = SpeakerRedactor("en")
    assert speakers.redact("Agent") == "Agent"
    assert speakers.redact("+1 202-555-0143") == "[PHONE 1]"
    assert speakers.redact("jane@example.com") == "[EMAIL 1]"
    assert speakers.redact("+1 202-555-0143") == "[PHONE 1]"
    assert speakers.redact("+44 20 7946 0958") == "[PHONE 2]"
    assert speakers.counts == {"phone": 2, "email": 1}


# Review fixes ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "language", "value"),
    [
        ("Bel me op 020 1234567 vandaag", "nl", "020 1234567"),
        ("Bel 02 511 11 11 morgen", "nl-BE", "02 511 11 11"),
        ("Zadzwoń pod 512 345 678 jutro", "pl", "512 345 678"),
        ("Ring på 070-123 45 67 i dag", "sv", "070-123 45 67"),
        ("Llame al 55 1234 5678 hoy", "es-MX", "55 1234 5678"),
    ],
)
def test_redaction_uses_national_formats_for_every_supported_language(text, language, value):
    redacted, counts = redact(text, language)
    assert value not in redacted and counts == {"phone": 1}


def test_every_detectable_language_has_phone_regions_or_is_known_to_lack_them():
    from nlp_ta.language_id import _identifier, text_supported_languages

    detectable = set(_identifier().nb_classes) | text_supported_languages()
    unmapped = {code for code in detectable if not phone_regions(code)[1]}
    # Languages with no country of their own.
    assert unmapped == {"eo", "grc", "hbo", "la", "sa", "vo", "zxx"}


def test_phone_regions_are_valid_and_put_the_tag_region_first():
    import phonenumbers

    regions, known = phone_regions("nl-BE")
    assert known and regions[0] == "BE"
    assert phone_regions("und") == (("US", "GB"), False)
    for code in ("nl", "pl", "yue", "sw"):
        assert set(phone_regions(code)[0]) <= phonenumbers.SUPPORTED_REGIONS


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Host 2001:db8::192.0.2.1 down", "2001:db8::192.0.2.1"),
        ("Peer ::ffff:192.0.2.128 seen.", "::ffff:192.0.2.128"),
        ("Loopback ::1 only", "::1"),
    ],
)
def test_ipv6_addresses_are_redacted_whole_including_embedded_ipv4(text, value):
    redacted, counts = redact(text, "en")
    assert counts == {"ip": 1}
    assert value not in redacted and ".0.2." not in redacted


# Second review round ---------------------------------------------------------


def test_lowercase_ibans_are_redacted():
    redacted, counts = redact("iban gb82 west 1234 5698 7654 32 ok", "en")
    assert counts == {"iban": 1} and "1234" not in redacted


@pytest.mark.parametrize(
    "text", ["mail jane.doe@\nexample.com now", "mail jane.doe@example.\ncom now"]
)
def test_emails_wrapped_at_their_natural_break_points_are_redacted(text):
    redacted, counts = redact(text, "en")
    assert counts == {"email": 1} and "jane" not in redacted


def test_generated_speaker_placeholders_never_collide_with_literal_labels():
    speakers = SpeakerRedactor("en", reserved={"[PHONE 1]", "Agent"})
    assert speakers.redact("[PHONE 1]") == "[PHONE 1]"
    assert speakers.redact("+1 202-555-0143") == "[PHONE 2]"


def test_many_identifiers_in_one_text_are_all_redacted():
    text = " ".join(f"user{i}@example.com" for i in range(2000))
    redacted, counts = redact(text, "en")
    assert counts == {"email": 2000} and "@" not in redacted
