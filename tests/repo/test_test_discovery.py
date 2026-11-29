"""The default test run must include the legacy application's safety tests.

The legacy app still runs, so its guard against runtime installs and TLS
weakening has to keep running in CI after the move to legacy/.
"""

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_default_run_collects_legacy_safety_tests():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    testpaths = pyproject["tool"]["pytest"]["ini_options"]["testpaths"]
    assert "legacy/tests" in testpaths
    assert (ROOT / "legacy" / "tests" / "test_safety.py").is_file()


def test_default_run_blocks_network_access():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    addopts = pyproject["tool"]["pytest"]["ini_options"]["addopts"]
    assert "--disable-socket" in addopts


def test_network_is_blocked_during_tests():
    import socket

    with pytest.raises(Exception, match="(?i)socket"):
        socket.create_connection(("pypi.org", 443), timeout=1)


def test_model_hubs_are_offline_during_tests():
    import os

    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
