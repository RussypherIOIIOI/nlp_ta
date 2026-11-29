"""Pipeline stages and the plan for one request.

A result records a status for every stage, so a caller can always tell a
stage that ran and found nothing from one that was skipped or failed.
"""

from __future__ import annotations

from enum import StrEnum

from nlp_ta.languages import LanguageTier


class Stage(StrEnum):
    INGEST = "ingest"
    TRANSCRIBE = "transcribe"
    DIARIZE = "diarize"
    LANGUAGE_ID = "language_id"
    SEGMENT = "segment"
    REDACT = "redact"
    SENTIMENT = "sentiment"
    ENTITIES = "entities"
    KEYPHRASES = "keyphrases"
    TOPICS = "topics"
    SUMMARY = "summary"
    DOMAIN = "domain"
    REPORT = "report"


class StageStatus(StrEnum):
    COMPLETED = "completed"
    # Skipped and failed stages need a warning in the result saying why.
    SKIPPED = "skipped"
    FAILED = "failed"
    # The stage does not apply to this input, such as transcription of text.
    NOT_APPLICABLE = "not_applicable"


# Stages every request runs, whatever its language or input. Redaction is
# here because formatted identifiers (phone numbers, cards, emails) can be
# found in any language, and a result must never carry unredacted text.
REQUIRED_STAGES: frozenset[Stage] = frozenset(
    {Stage.INGEST, Stage.LANGUAGE_ID, Stage.REDACT, Stage.REPORT}
)

_AUDIO_STAGES = frozenset({Stage.TRANSCRIBE, Stage.DIARIZE})

_ANALYSIS_BY_TIER: dict[LanguageTier, frozenset[Stage]] = {
    LanguageTier.FULL: frozenset(
        {
            Stage.SEGMENT,
            Stage.SENTIMENT,
            Stage.ENTITIES,
            Stage.KEYPHRASES,
            Stage.TOPICS,
            Stage.SUMMARY,
            Stage.DOMAIN,
        }
    ),
    LanguageTier.PARTIAL: frozenset({Stage.SEGMENT, Stage.KEYPHRASES, Stage.TOPICS, Stage.SUMMARY}),
    LanguageTier.TRANSCRIPTION_ONLY: frozenset(),
    LanguageTier.UNSUPPORTED: frozenset(),
}


def stages_for(tier: LanguageTier, *, audio: bool) -> frozenset[Stage]:
    """Stages that run by default for a request in this tier.

    Audio is transcribed and diarized unless the language is unsupported,
    in which case no speech model can transcribe it.
    """
    plan = set(REQUIRED_STAGES) | _ANALYSIS_BY_TIER[tier]
    if audio and tier is not LanguageTier.UNSUPPORTED:
        plan |= _AUDIO_STAGES
    return frozenset(plan)
