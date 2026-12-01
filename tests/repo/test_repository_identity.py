"""The repository's GitHub home and the code's own name are recorded and agree.

The repository was renamed on GitHub; the Python package, distribution,
command and manifest keep the name nlp_ta, which a repository name does not
affect. These checks keep the links and the explanation from drifting.
"""

import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "https://github.com/TMC-The-Meredith-Collective/transcript_analysis"


def test_project_metadata_points_at_the_current_repository():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["urls"]["Repository"] == REPOSITORY
    assert project["name"] == "nlp-ta"
    assert project["scripts"]["nlp-ta"] == "nlp_ta.cli:main"


def test_readme_explains_why_the_code_keeps_the_name_nlp_ta():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert REPOSITORY in readme
    assert "RussypherIOIIOI/nlp_ta" in readme  # the former name, for anyone following old links
    assert "## Names" in readme


def test_manifest_keeps_the_agent_name():
    manifest = yaml.safe_load((ROOT / "agent.yaml").read_text(encoding="utf-8"))
    assert manifest["name"] == "nlp_ta"
