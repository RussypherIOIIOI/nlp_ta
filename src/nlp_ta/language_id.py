"""Offline language identification.

The default detector is py3langid (BSD-3-Clause), which ships its model
inside the package: no download, no network, deterministic. GlotLID, the
planned detector for wider coverage, needs a model download and arrives with
the model providers.

A result below LANGUAGE_CONFIDENCE_FLOOR is reported as "und"
(undetermined, BCP 47) with tier UNSUPPORTED, so a fragment such as "ok" is
not analysed as whichever language scored highest.
"""

from __future__ import annotations

import re
from functools import cache
from importlib.metadata import version
from pathlib import Path

import stopwordsiso
from py3langid import langid

from nlp_ta.config import LANGUAGE_CONFIDENCE_FLOOR
from nlp_ta.errors import InputError
from nlp_ta.languages import LanguageTier, canonical_tag, primary_subtag, tier_for
from nlp_ta.schema import LanguageDetection

UNDETERMINED = "und"
# The LanguageTag shape from nlp_ta.schema, checked here so a bad tag from a
# caller is an input error rather than a validation failure deep inside.
_TAG = re.compile(r"[a-z]{2,3}(-[A-Za-z0-9]{2,8})*")
# Enough text to identify a language reliably; longer input adds time only.
_SAMPLE_CHARS = 20_000


@cache
def _identifier() -> langid.LanguageIdentifier:
    model = Path(langid.__file__).parent / langid.MODEL_FILE
    return langid.LanguageIdentifier.from_modelpath(model, norm_probs=True)


@cache
def _detector_name() -> str:
    return f"py3langid {version('py3langid')}"


@cache
def text_supported_languages() -> frozenset[str]:
    """Languages the offline text stages support: those with a stopword list."""
    return frozenset(code for code in stopwordsiso.langs() if len(code) in {2, 3})


def tier(language: str) -> LanguageTier:
    if primary_subtag(language) == UNDETERMINED:
        return LanguageTier.UNSUPPORTED
    return tier_for(language, text_supported=text_supported_languages())


def identify(text: str, language: str | None = None) -> tuple[LanguageDetection, bool]:
    """Detect the language of `text`, or accept the caller's tag.

    Returns the detection and whether it fell below the confidence floor.
    """
    if language:
        tag = canonical_tag(language.strip())
        if not _TAG.fullmatch(tag):
            raise InputError(
                "invalid_language",
                "The language must be a BCP 47 tag such as en, pt-BR or zh-Hant.",
            )
        return LanguageDetection(
            language=tag, confidence=1.0, tier=tier(tag), detector="caller"
        ), False
    code, probability = _identifier().classify(text[:_SAMPLE_CHARS])
    confidence = min(max(float(probability), 0.0), 1.0)
    uncertain = confidence < LANGUAGE_CONFIDENCE_FLOOR
    tag = UNDETERMINED if uncertain else canonical_tag(code)
    detection = LanguageDetection(
        language=tag, confidence=confidence, tier=tier(tag), detector=_detector_name()
    )
    return detection, uncertain


def detect_language(text: str) -> LanguageDetection:
    """The detected language, or "und" when confidence is too low."""
    return identify(text)[0]
