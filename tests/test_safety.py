"""Regression tests for the Phase 0 safety fix.

The application must never install software while it runs, must never
download the spaCy model itself, and must never weaken TLS certificate
verification. NLTK's own data fallback (nltk.download, TLS verification on)
is out of scope here and is replaced in the rebuild. The static tests
read the source with ``ast``, so they run without the GUI or NLP dependencies.
The behavioural test imports the module and needs the full install from
requirements.txt; it is skipped when spaCy or PySide6 is missing.
"""

import ast
import importlib
import os
import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "telecom_transcript_analyzer.py"
REQUIREMENTS = PROJECT_ROOT / "requirements.txt"

# Modules that let the application change its own environment or open raw
# network connections. None of them is needed by an analysis tool.
FORBIDDEN_IMPORTS = ("ssl", "subprocess", "urllib.request")

# Attributes whose only use here was to switch off certificate checks or to
# install a process-wide URL opener.
FORBIDDEN_ATTRIBUTES = {
    "_create_unverified_context",
    "_create_default_https_context",
    "CERT_NONE",
    "check_hostname",
    "install_opener",
    "urlretrieve",
}

# Text that tells users to bypass certificate checks.
FORBIDDEN_PHRASES = ("trusted-host", "ssl bypass", "disable ssl")


def _tree() -> ast.Module:
    return ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))


def test_no_process_or_raw_network_modules_imported():
    imported = set()
    for node in ast.walk(_tree()):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    offending = sorted(
        name
        for name in imported
        for forbidden in FORBIDDEN_IMPORTS
        if name == forbidden or name.startswith(forbidden + ".")
    )
    assert offending == []


def test_no_tls_weakening_attributes():
    offending = sorted(
        {
            node.attr
            for node in ast.walk(_tree())
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES
        }
    )
    assert offending == []


def test_no_user_facing_tls_bypass_instructions():
    offending = sorted(
        {
            phrase
            for node in ast.walk(_tree())
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            for phrase in FORBIDDEN_PHRASES
            if phrase in node.value.lower()
        }
    )
    assert offending == []


def _requirement_names() -> set[str]:
    names = set()
    for raw_line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        # A comment starts at a "#" preceded by whitespace; the "#sha256="
        # fragment on a URL requirement has none and is kept.
        line = re.sub(r"\s+#.*$", "", raw_line).strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"[A-Za-z0-9_.\-]+", line)
        if match:
            names.add(match.group(0).lower().replace("_", "-"))
    return names


def test_requirements_drop_unused_packages_and_declare_numpy():
    names = _requirement_names()
    assert "textacy" not in names, (
        "textacy is never imported and blocks Python 3.13 installs"
    )
    assert "gensim" not in names, "gensim is never imported"
    assert "numpy" in names, "numpy is imported directly and must be declared"


def test_spacy_model_is_pinned_by_version_and_sha256():
    text = REQUIREMENTS.read_text(encoding="utf-8")
    pinned = re.search(
        r"^en_core_web_sm @ https://github\.com/explosion/spacy-models/releases/download/"
        r"en_core_web_sm-(?P<version>\d+\.\d+\.\d+)/"
        r"en_core_web_sm-(?P=version)-py3-none-any\.whl#sha256=[0-9a-f]{64}$",
        text,
        flags=re.MULTILINE,
    )
    assert pinned, (
        "en_core_web_sm must be installed from a pinned URL with a sha256 fragment"
    )


def test_missing_spacy_model_falls_back_without_side_effects(monkeypatch):
    pytest.importorskip("spacy")
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(PROJECT_ROOT))
    module = importlib.import_module("telecom_transcript_analyzer")

    # Record, rather than perform, anything that would install software,
    # download files or replace the process-wide TLS and URL settings.
    import ssl
    import subprocess
    import urllib.request

    side_effects = []

    def record(name):
        def recorder(*args, **kwargs):
            side_effects.append(name)

        return recorder

    for target, attribute in (
        (subprocess, "check_call"),
        (subprocess, "run"),
        (subprocess, "Popen"),
        (urllib.request, "urlretrieve"),
        (urllib.request, "urlopen"),
        (urllib.request, "install_opener"),
    ):
        monkeypatch.setattr(target, attribute, record(f"{target.__name__}.{attribute}"))

    def model_not_installed(name, *args, **kwargs):
        raise OSError(f"[E050] Can't find model '{name}'.")

    monkeypatch.setattr(module.spacy, "load", model_not_installed)
    https_context_before = ssl._create_default_https_context

    assert module._try_load_spacy() is None
    assert side_effects == []
    assert ssl._create_default_https_context is https_context_before
