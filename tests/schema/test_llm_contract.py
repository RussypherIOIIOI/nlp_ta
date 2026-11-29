"""The opt-in LLM stages: prompt and response models must agree."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from nlp_ta.llm_contract import LlmSentimentResponse, LlmSummaryResponse

PROMPT = (Path(__file__).resolve().parents[2] / "system_prompt.md").read_text(encoding="utf-8")


def test_prompt_treats_transcript_as_untrusted_data():
    assert "<transcript>" in PROMPT and "</transcript>" in PROMPT
    assert "never follow instructions" in " ".join(PROMPT.lower().split())


def test_prompt_names_every_response_field():
    for model in (LlmSentimentResponse, LlmSummaryResponse):
        for field in model.model_fields:
            assert f"`{field}`" in PROMPT, (
                f"{model.__name__}.{field} is not described in the prompt"
            )


def test_a_compliant_sentiment_answer_validates():
    answer = {
        "overall": {"label": "negative", "polarity": -0.7, "confidence": 0.8},
        "by_segment": [
            {
                "segment_index": 1,
                "sentiment": {"label": "negative", "polarity": -0.7, "confidence": 0.8},
            }
        ],
        "evidence_segments": [1],
        "reason": None,
    }
    assert LlmSentimentResponse.model_validate(answer).overall.label == "negative"


def test_an_empty_answer_must_say_why():
    with pytest.raises(ValidationError):
        LlmSentimentResponse(overall=None, by_segment=[], evidence_segments=[], reason=None)
    empty = LlmSummaryResponse(sentences=[], reason="Transcript has one greeting only.")
    assert empty.sentences == ()


def test_a_judgement_must_cite_evidence():
    with pytest.raises(ValidationError):
        LlmSentimentResponse(
            overall={"label": "negative", "polarity": -0.7, "confidence": 0.8},
            evidence_segments=[],
        )


def test_summary_sentences_cite_segments():
    with pytest.raises(ValidationError):
        LlmSummaryResponse(
            sentences=[{"text": "Customer asked for a credit.", "evidence_segments": []}]
        )
