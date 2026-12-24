"""HTTP providers: Hermes Agent (primary), any OpenAI-compatible API, and Anthropic."""

from __future__ import annotations

import time
from typing import Any

import httpx

from jarvis.providers.base import Message, ModelResponse, ProviderError
from jarvis.schemas import Usage

_RETRY_STATUS = {429, 502, 503, 504}


class _HttpProvider:
    name = "http"

    def __init__(
        self,
        base_url: str,
        headers: dict[str, str],
        model: str,
        timeout_s: float,
        price_in: float = 0.0,
        price_out: float = 0.0,
        transport: httpx.BaseTransport | None = None,
        backoff_s: float = 1.0,
    ) -> None:
        self.model = model
        self._price_in, self._price_out = price_in, price_out
        self._backoff_s = backoff_s
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout_s, transport=transport
        )

    def _request(self, method: str, path: str, **kw: Any) -> Any:
        for attempt in range(3):
            try:
                response = self._client.request(method, path, **kw)
            except httpx.HTTPError as exc:
                raise ProviderError(f"{self.name}: {type(exc).__name__}: {exc}") from exc
            if response.status_code in _RETRY_STATUS and attempt < 2:
                time.sleep(self._backoff_s * 2**attempt)
                continue
            if response.is_error:
                raise ProviderError(
                    f"{self.name}: HTTP {response.status_code}: {response.text[:300]}"
                )
            try:
                return response.json()
            except ValueError as exc:
                raise ProviderError(f"{self.name}: response is not JSON") from exc
        raise ProviderError(f"{self.name}: retries exhausted")  # pragma: no cover

    def _usage(self, tokens_in: int, tokens_out: int) -> Usage:
        cost = (tokens_in * self._price_in + tokens_out * self._price_out) / 1_000_000
        return Usage(input_tokens=tokens_in, output_tokens=tokens_out, cost_usd=cost)


class OpenAICompatibleProvider(_HttpProvider):
    name = "openai"
    path = "/v1/chat/completions"

    def _body(self, messages: list[Message]) -> dict[str, Any]:
        return {"model": self.model, "messages": [m.model_dump() for m in messages]}

    def complete(self, messages: list[Message]) -> ModelResponse:
        data = self._request("POST", self.path, json=self._body(messages))
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.name}: unexpected response shape") from exc
        self._check_finish(choice, data)
        usage = data.get("usage") or {}
        return ModelResponse(
            text=text,
            usage=self._usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)),
            model=data.get("model") or self.model,
        )

    def _check_finish(self, choice: dict[str, Any], data: dict[str, Any]) -> None:
        """Hook for runtimes that report failures inside a 200 response."""


class HermesProvider(OpenAICompatibleProvider):
    """Drives Hermes Agent through its documented API server.

    Reference: "API Server" page of the Hermes Agent docs, POST /v1/chat/completions. Hermes runs
    its *own* tools server-side and never hands pending tool calls to the client, so Jarvis uses
    it as the reasoning runtime only: Hermes decides the next action as text and the loop in this
    repository executes it. That is only true if Hermes has no tools enabled for the api_server
    platform, which is why ``preflight`` refuses to start otherwise.
    """

    name = "hermes"

    def _check_finish(self, choice: dict[str, Any], data: dict[str, Any]) -> None:
        reason = choice.get("finish_reason")
        if reason in {"error", "cancelled"}:
            detail = (data.get("hermes") or {}).get("error_code") or choice["message"]["content"]
            raise ProviderError(f"hermes: turn ended with {reason}: {str(detail)[:200]}")

    def enabled_tools(self) -> list[str]:
        data = self._request("GET", "/v1/toolsets")
        rows = data.get("data", []) if isinstance(data, dict) else data
        return sorted({t for row in rows if row.get("enabled") for t in row.get("tools", [])})

    def preflight(self) -> None:
        self._request("GET", "/health")
        tools = self.enabled_tools()
        if tools:
            raise ProviderError(
                "hermes: the api_server platform still has tools enabled "
                f"({', '.join(tools[:6])}). They would run outside Jarvis's allowlist and trace. "
                "Set `platform_toolsets: {api_server: []}` and list what is left in "
                "`agent.disabled_toolsets` in the Hermes config.yaml."
            )


class AnthropicProvider(_HttpProvider):
    name = "anthropic"

    def complete(self, messages: list[Message]) -> ModelResponse:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        body = {
            "model": self.model,
            "max_tokens": 4096,
            "system": system,
            "messages": [m.model_dump() for m in messages if m.role != "system"],
        }
        data = self._request("POST", "/v1/messages", json=body)
        try:
            text = "".join(b["text"] for b in data["content"] if b["type"] == "text")
            usage = data["usage"]
            tokens = self._usage(usage["input_tokens"], usage["output_tokens"])
        except (KeyError, TypeError) as exc:
            raise ProviderError("anthropic: unexpected response shape") from exc
        return ModelResponse(text=text, usage=tokens, model=data.get("model", self.model))
