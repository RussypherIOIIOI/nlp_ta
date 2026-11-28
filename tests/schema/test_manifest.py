"""The manifest, system prompt and success criteria agree with the package."""

from pathlib import Path

import yaml

import nlp_ta
from nlp_ta.languages import TIER_1_TARGETS

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = yaml.safe_load((ROOT / "agent.yaml").read_text(encoding="utf-8"))
CRITERIA = yaml.safe_load((ROOT / "evals" / "criteria.yaml").read_text(encoding="utf-8"))[
    "criteria"
]


def test_manifest_identity_matches_package():
    assert MANIFEST["name"] == "nlp_ta"
    assert MANIFEST["version"] == nlp_ta.__version__


def test_manifest_files_exist():
    assert (ROOT / MANIFEST["system_prompt"]).is_file()
    assert (ROOT / MANIFEST["result_schema"]).is_file()


def test_manifest_language_targets_match_policy():
    assert set(MANIFEST["languages"]["tier_1_targets"]) == TIER_1_TARGETS


def test_llm_providers_are_opt_in_and_get_redacted_text_only():
    model = MANIFEST["model"]
    assert model["default_provider"] == "offline-stub"
    assert model["llm_enabled_by_default"] is False
    assert model["llm_input"] == "redacted_text_only"


def test_criteria_are_complete_and_unique():
    ids = [criterion["id"] for criterion in CRITERIA]
    assert len(ids) == len(set(ids))
    for criterion in CRITERIA:
        assert {"id", "phase", "description", "metric", "threshold", "verify"} <= set(criterion)
        assert criterion["phase"] in {"build", "tune", "evaluate"}
        assert criterion["verify"].startswith("uv run ")


def test_model_quality_thresholds_are_marked_as_proposed():
    # Quality thresholds need the owner's sign-off before Evaluate; a numeric
    # threshold in that phase without the flag would look settled when it is not.
    for criterion in CRITERIA:
        if criterion["phase"] == "evaluate":
            assert criterion.get("proposed") is True, criterion["id"]
