"""Loads the settings for the environment this process runs in.

``environments.json`` (in git) holds the normal settings. Keys and passwords
are in ``environments.secrets.json`` beside it, which git and Docker ignore.

On a computer listed in ``local_computers`` the "local" settings are used, and
everywhere else "production". Set ``REZJD_ENV`` to choose one yourself.

When a setting is in several places, the first of these wins:
real environment variables, environments.secrets.json, environments.json, .env.
"""
from __future__ import annotations

import json
import os
import socket
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("local", "production")


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as exc:
        # Only the position: the text itself may hold a key.
        where = f" (line {exc.lineno})" if isinstance(exc, json.JSONDecodeError) else ""
        raise RuntimeError(f"{path.name} is not valid JSON{where}.") from None
    if not isinstance(data, dict):
        raise RuntimeError(f"{path.name} must hold a JSON object.")
    return data


def environment_name(settings: dict) -> str:
    chosen = os.getenv("REZJD_ENV", "").strip().lower()
    if chosen:
        if chosen not in NAMES:
            raise RuntimeError(f"REZJD_ENV must be one of: {', '.join(NAMES)}.")
        return chosen
    mine = {str(name).lower() for name in settings.get("local_computers", [])}
    return "local" if socket.gethostname().lower() in mine else "production"


def load_environment(root: Path = ROOT) -> str:
    """Put the settings into ``os.environ`` and return the environment's name."""
    settings = _read(root / "environments.json")
    secrets = _read(root / "environments.secrets.json")
    name = environment_name(settings)
    merged = {**settings.get("shared", {}), **settings.get(name, {})}
    merged.update({key: value for key, value in secrets.get(name, {}).items() if value not in ("", None)})
    for key, value in merged.items():
        if value in ("", None):
            continue  # blank means "not set", so .env or the default applies
        os.environ.setdefault(key, str(value).lower() if isinstance(value, bool) else str(value))
    load_dotenv(root / ".env")
    return name
