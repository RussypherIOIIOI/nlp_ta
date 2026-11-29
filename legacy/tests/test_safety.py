"""Regression tests for the Phase 0 safety fix.

The application must never install software while it runs, must never
download the spaCy model itself, and must never weaken TLS certificate
verification. NLTK's own data fallback (nltk.download, TLS verification on)
is out of scope here and is replaced in the rebuild. The static tests read
the source with ``ast``, so they run without the GUI or NLP dependencies.
The behavioural tests import the module and need the full install from
requirements.txt; they are skipped when any application dependency is missing.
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

# The checksum Explosion publishes for en_core_web_sm-3.8.0-py3-none-any.whl
# on https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0
# Changing the model pin means changing this value too, on purpose.
EXPECTED_MODEL_URL = (
    "https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
)
EXPECTED_MODEL_SHA256 = (
    "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"
)

# Modules that let the application change its own environment or open
# network connections directly. None of them is needed by an analysis tool.
FORBIDDEN_IMPORTS = (
    "ssl",
    "subprocess",
    "socket",
    "urllib.request",
    "http.client",
    "requests",
    "urllib3",
    "httpx",
)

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

# Functions on ``os`` that run another program.
FORBIDDEN_OS_CALLS = ("system", "popen", "exec", "spawn", "posix_spawn")

# Text that tells users to bypass certificate checks.
FORBIDDEN_PHRASES = ("trusted-host", "ssl bypass", "disable ssl")


def _tree() -> ast.Module:
    return ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))


def test_no_process_or_network_modules_imported():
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


def test_no_os_calls_that_run_programs():
    offending = sorted(
        {
            f"os.{node.attr}"
            for node in ast.walk(_tree())
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
            and node.attr.startswith(FORBIDDEN_OS_CALLS)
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


def test_spacy_model_is_pinned_to_the_published_checksum():
    lines = REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    model_lines = [line for line in lines if line.startswith("en_core_web_sm")]
    assert model_lines == [
        f"en_core_web_sm @ {EXPECTED_MODEL_URL}#sha256={EXPECTED_MODEL_SHA256}"
    ]


@pytest.fixture
def app_module():
    for dependency in ("spacy", "PySide6"):
        pytest.importorskip(dependency)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    try:
        return importlib.import_module("telecom_transcript_analyzer")
    except ModuleNotFoundError as error:
        pytest.skip(f"application dependency not installed: {error.name}")


@pytest.fixture
def side_effects(monkeypatch):
    """Record, rather than perform, anything that would run a program, open a
    network connection, download a file or install a process-wide opener."""
    import socket
    import subprocess
    import urllib.request

    recorded = []

    def record(label):
        def recorder(*args, **kwargs):
            recorded.append(label)

        return recorder

    for target, attribute, label in (
        (subprocess, "check_call", "subprocess.check_call"),
        (subprocess, "run", "subprocess.run"),
        (subprocess, "Popen", "subprocess.Popen"),
        (os, "system", "os.system"),
        (os, "popen", "os.popen"),
        (socket, "create_connection", "socket.create_connection"),
        (socket.socket, "connect", "socket.socket.connect"),
        (urllib.request, "urlretrieve", "urllib.request.urlretrieve"),
        (urllib.request, "urlopen", "urllib.request.urlopen"),
        (urllib.request, "install_opener", "urllib.request.install_opener"),
    ):
        monkeypatch.setattr(target, attribute, record(label))
    return recorded


@pytest.mark.parametrize(
    "failure",
    [
        OSError("[E050] Can't find model 'en_core_web_sm'."),
        ValueError("[E053] Could not read config file."),
        ImportError("cannot import name 'Language'"),
    ],
    ids=["model-missing", "model-corrupt", "model-incompatible"],
)
def test_model_load_failure_falls_back_without_side_effects(
    app_module, side_effects, monkeypatch, failure
):
    import ssl

    def failing_load(name, *args, **kwargs):
        raise failure

    monkeypatch.setattr(app_module.spacy, "load", failing_load)
    https_context_before = ssl._create_default_https_context

    assert app_module._try_load_spacy() is None
    assert side_effects == []
    assert ssl._create_default_https_context is https_context_before
