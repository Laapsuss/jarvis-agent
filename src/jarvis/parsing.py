"""Turns raw model text into a typed action, or into an error the model can act on."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from jarvis.schemas import ACTION_ADAPTER, Action


class InvalidOutput(ValueError):
    """The model's text does not satisfy the action schema."""


def extract_json(text: str) -> dict[str, Any]:
    """First complete JSON object in the text. Tolerates prose or fences around it."""
    decoder = json.JSONDecoder()
    error = "no JSON object found"
    position = text.find("{")
    if position == -1:
        raise InvalidOutput(error)
    try:
        value, _ = decoder.raw_decode(text, position)
    except json.JSONDecodeError as exc:
        raise InvalidOutput(f"invalid JSON at character {exc.pos}: {exc.msg}") from exc
    if not isinstance(value, dict):  # pragma: no cover - raw_decode at "{" yields a dict
        raise InvalidOutput(error)
    return value


def parse_action(text: str) -> Action:
    payload = extract_json(text)
    try:
        return ACTION_ADAPTER.validate_python(payload)
    except ValidationError as exc:
        issues = [
            f"{'.'.join(str(p) for p in e['loc']) or 'object'}: {e['msg']}" for e in exc.errors()
        ]
        raise InvalidOutput("; ".join(issues[:6])) from exc
