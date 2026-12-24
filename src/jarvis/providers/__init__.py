"""Provider registry. Selecting a runtime is configuration, not code."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping

from jarvis.providers.base import Message, ModelProvider, ModelResponse, ProviderError
from jarvis.providers.fake import FakeProvider, Fault
from jarvis.providers.http import AnthropicProvider, HermesProvider, OpenAICompatibleProvider

PROVIDERS = ("fake", "hermes", "openai", "anthropic")

__all__ = [
    "PROVIDERS",
    "FakeProvider",
    "Fault",
    "Message",
    "ModelProvider",
    "ModelResponse",
    "ProviderError",
    "build_provider",
]


def _require(env: Mapping[str, str], key: str) -> str:
    value = env.get(key)
    if not value:
        raise ProviderError(f"{key} is not set; see .env.example")
    return value


def build_provider(
    name: str, faults: Iterable[Fault] = (), env: Mapping[str, str] | None = None
) -> ModelProvider:
    """Build a runtime. ``faults`` only applies to the fake one: real models bring their own."""
    e = os.environ if env is None else env
    timeout_s = float(e.get("JARVIS_PROVIDER_TIMEOUT_S", "120"))
    price_in = float(e.get("JARVIS_PRICE_INPUT_PER_MTOK", "0"))
    price_out = float(e.get("JARVIS_PRICE_OUTPUT_PER_MTOK", "0"))
    match name:
        case "fake":
            return FakeProvider(faults)
        case "hermes":
            key = _require(e, "HERMES_API_KEY")
            return HermesProvider(
                e.get("HERMES_BASE_URL", "http://127.0.0.1:8642"),
                {"Authorization": f"Bearer {key}"},
                e.get("HERMES_MODEL", "hermes-agent"),
                timeout_s,
                price_in,
                price_out,
            )
        case "openai":
            key = _require(e, "OPENAI_API_KEY")
            return OpenAICompatibleProvider(
                e.get("OPENAI_BASE_URL", "https://api.openai.com"),
                {"Authorization": f"Bearer {key}"},
                _require(e, "JARVIS_OPENAI_MODEL"),
                timeout_s,
                price_in,
                price_out,
            )
        case "anthropic":
            key = _require(e, "ANTHROPIC_API_KEY")
            return AnthropicProvider(
                e.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
                {"x-api-key": key, "anthropic-version": "2023-06-01"},
                _require(e, "JARVIS_ANTHROPIC_MODEL"),
                timeout_s,
                price_in,
                price_out,
            )
        case _:
            raise ProviderError(f"unknown provider {name!r}; choose one of {', '.join(PROVIDERS)}")
