"""ENABLE_DOCS decides whether the API docs are served."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE = """
from fastapi.testclient import TestClient
import main
client = TestClient(main.app)
print("CODES", client.get("/docs").status_code, client.get("/openapi.json").status_code)
"""


@pytest.mark.parametrize("app_env,enable_docs,expected", [
    ("production", "", 404),
    ("production", "false", 404),
    ("production", "true", 200),
    ("development", "", 200),
])
def test_docs_follow_the_switch(app_env, enable_docs, expected):
    # The setting is read at import time, so each case needs its own process.
    env = {**os.environ, "APP_ENV": app_env, "ENABLE_DOCS": enable_docs}
    out = subprocess.run([sys.executable, "-c", CODE], cwd=ROOT, env=env,
                         capture_output=True, text=True, check=True).stdout
    assert f"CODES {expected} {expected}" in out
