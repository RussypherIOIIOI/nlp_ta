"""Shared test configuration.

Model hubs are forced offline for every test run, so a test that would
download a model fails instead of quietly using the network. pytest-socket
(enabled in pyproject.toml) blocks network sockets as well.
"""

import os

for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[variable] = "1"
