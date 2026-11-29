"""The stage plan for a request: what runs, given the language tier and input."""

from pathlib import Path

import pytest
import yaml

from nlp_ta.languages import LanguageTier
from nlp_ta.stages import REQUIRED_STAGES, Stage, stages_for

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("tier", list(LanguageTier))
@pytest.mark.parametrize("audio", [True, False])
def test_every_plan_ingests_identifies_redacts_and_reports(tier, audio):
    # Redaction is language-independent for formatted identifiers, so it runs
    # for every tier, including unsupported languages.
    assert REQUIRED_STAGES <= stages_for(tier, audio=audio)
    assert {Stage.INGEST, Stage.LANGUAGE_ID, Stage.REDACT, Stage.REPORT} == REQUIRED_STAGES


@pytest.mark.parametrize("tier", list(LanguageTier))
def test_text_input_is_never_transcribed(tier):
    plan = stages_for(tier, audio=False)
    assert Stage.TRANSCRIBE not in plan and Stage.DIARIZE not in plan


@pytest.mark.parametrize(
    "tier", [LanguageTier.FULL, LanguageTier.PARTIAL, LanguageTier.TRANSCRIPTION_ONLY]
)
def test_audio_is_transcribed_and_diarized(tier):
    assert {Stage.TRANSCRIBE, Stage.DIARIZE} <= stages_for(tier, audio=True)


def test_unsupported_audio_is_not_transcribed():
    assert Stage.TRANSCRIBE not in stages_for(LanguageTier.UNSUPPORTED, audio=True)


def test_analysis_stages_shrink_with_tier():
    full = stages_for(LanguageTier.FULL, audio=False)
    partial = stages_for(LanguageTier.PARTIAL, audio=False)
    assert {Stage.SENTIMENT, Stage.ENTITIES, Stage.SUMMARY, Stage.DOMAIN} <= full
    assert Stage.SENTIMENT not in partial and Stage.KEYPHRASES in partial
    assert stages_for(LanguageTier.TRANSCRIPTION_ONLY, audio=False) == REQUIRED_STAGES
    assert stages_for(LanguageTier.UNSUPPORTED, audio=False) == REQUIRED_STAGES


def test_manifest_declares_exactly_the_pipeline_stages():
    manifest = yaml.safe_load((ROOT / "agent.yaml").read_text(encoding="utf-8"))
    assert manifest["stages"] == [stage.value for stage in Stage]
