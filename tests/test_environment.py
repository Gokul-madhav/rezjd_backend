"""Which settings are used where, and that no secret can reach git."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import environment

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    fake = {}
    monkeypatch.setattr(environment, "os", SimpleNamespace(environ=fake, getenv=fake.get))
    monkeypatch.setattr(environment, "load_dotenv", lambda path: None)
    monkeypatch.setattr(environment.socket, "gethostname", lambda: "My-PC")
    (tmp_path / "environments.json").write_text(json.dumps({
        "local_computers": ["my-pc"], "shared": {"A": "shared", "B": "shared", "BLANK": ""},
        "local": {"B": "local", "FLAG": True}, "production": {"B": "production"}}))
    (tmp_path / "environments.secrets.json").write_text(json.dumps({
        "local": {"KEY": "local-key"}, "production": {"KEY": "production-key"}}))
    return tmp_path, fake


def test_own_computer_uses_local_and_others_use_production(folder, monkeypatch):
    path, env = folder
    assert environment.load_environment(path) == "local"
    assert env == {"A": "shared", "B": "local", "FLAG": "true", "KEY": "local-key"}
    env.clear()
    monkeypatch.setattr(environment.socket, "gethostname", lambda: "ip-10-0-0-1")
    assert environment.load_environment(path) == "production"
    assert env == {"A": "shared", "B": "production", "KEY": "production-key"}


def test_rezjd_env_and_real_variables_win(folder):
    path, env = folder
    env.update(REZJD_ENV="production", B="from the server", KEY="")
    assert environment.load_environment(path) == "production"
    assert env["B"] == "from the server" and env["KEY"] == ""
    env["REZJD_ENV"] = "staging"
    with pytest.raises(RuntimeError):
        environment.load_environment(path)


def test_a_broken_secrets_file_does_not_print_its_contents(folder):
    path, _ = folder
    (path / "environments.secrets.json").write_text('{"local": {"KEY": "sk-very-secret" "x"}}')
    with pytest.raises(RuntimeError) as error:
        environment.load_environment(path)
    assert "sk-very-secret" not in str(error.value) and "line 1" in str(error.value)


def test_committed_settings_hold_no_secrets():
    committed = json.loads((ROOT / "environments.json").read_text(encoding="utf-8"))
    example = json.loads((ROOT / "environments.secrets.example.json").read_text(encoding="utf-8"))
    assert not any(value for section in example.values() for value in section.values())
    used = {name for part in ("shared", "local", "production") for name in committed[part]}
    assert not used & set(example["local"]), "Keys and passwords belong in environments.secrets.json."
    assert not re.search(r"sk-|rzp_|://[^/\s\"]*@|PRIVATE KEY", json.dumps(committed))
    assert "environments.secrets.json" in (ROOT / ".gitignore").read_text().split()
    assert "environments.secrets.json" in (ROOT / ".dockerignore").read_text().split()
    production = {**committed["shared"], **committed["production"]}
    assert production["APP_ENV"] == "production" and production["DEBUG"] == "false"
    assert "localhost" not in production["ALLOWED_ORIGINS"]


@pytest.mark.parametrize("google,expected", [("/etc/key.json", ""), ("", "missing.json")])
def test_a_missing_key_file_does_not_block_the_hosts_own_google_credentials(google, expected):
    env = {**os.environ, "FIREBASE_SERVICE_ACCOUNT_FILE": "secrets/missing.json",
           "GOOGLE_APPLICATION_CREDENTIALS": google}
    out = subprocess.run([sys.executable, "-c", "from app import config; print(config.FIREBASE_SERVICE_ACCOUNT_FILE)"],
                         cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout.strip()
    assert Path(out).name == expected if expected else out == ""
