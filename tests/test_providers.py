from __future__ import annotations

import json

import httpx
import pytest

from jarvis.providers import ProviderError, build_provider
from jarvis.providers.base import Message
from jarvis.providers.http import AnthropicProvider, HermesProvider, OpenAICompatibleProvider

MESSAGES = [Message(role="system", content="rules"), Message(role="user", content="hi")]


def hermes(handler, cls=HermesProvider, **kw):
    return cls(
        "http://hermes.test",
        {"Authorization": "Bearer k"},
        "hermes-agent",
        5,
        transport=httpx.MockTransport(handler),
        backoff_s=0,
        **kw,
    )


def completion(content="ok", finish="stop", **extra):
    return httpx.Response(
        200,
        json={
            "model": "hermes-agent",
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            **extra,
        },
    )


def test_hermes_request_follows_the_documented_contract():
    seen = {}

    def handler(request):
        seen.update(
            path=request.url.path,
            auth=request.headers["authorization"],
            body=json.loads(request.content),
        )
        return completion()

    response = hermes(handler, price_in=1.0, price_out=10.0).complete(MESSAGES)
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["model"] == "hermes-agent"
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"]
    assert response.usage.total_tokens == 110
    assert response.usage.cost_usd == pytest.approx(0.0002)


@pytest.mark.parametrize("finish", ["error", "cancelled"])
def test_hermes_failures_inside_a_200_are_errors(finish):
    with pytest.raises(ProviderError, match=finish):
        hermes(lambda _: completion("oops", finish)).complete(MESSAGES)


def test_hermes_preflight_refuses_when_its_own_tools_are_on():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        rows = [
            {"name": "terminal", "enabled": True, "tools": ["terminal"]},
            {"name": "web", "enabled": False, "tools": ["web_search"]},
        ]
        return httpx.Response(200, json={"data": rows})

    with pytest.raises(ProviderError, match=r"tools enabled \(terminal\)"):
        hermes(handler).preflight()


def test_hermes_preflight_passes_without_tools():
    hermes(lambda _: httpx.Response(200, json=[])).preflight()


def test_retries_on_429_then_succeeds():
    codes = iter([429, 503])

    def handler(_):
        code = next(codes, None)
        return httpx.Response(code, text="busy") if code else completion()

    assert hermes(handler).complete(MESSAGES).text == "ok"


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(401, text="bad key"), "HTTP 401"),
        (httpx.Response(503, text="down"), "HTTP 503"),
        (httpx.Response(200, text="<html>"), "not JSON"),
        (httpx.Response(200, json={}), "unexpected response"),
    ],
)
def test_http_errors_become_provider_errors(response, error):
    with pytest.raises(ProviderError, match=error):
        hermes(lambda _: response, OpenAICompatibleProvider).complete(MESSAGES)


def test_connection_errors_become_provider_errors():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ProviderError, match="ConnectError"):
        hermes(handler).complete(MESSAGES)


def test_anthropic_sends_the_system_prompt_apart():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "hey"}],
                "usage": {"input_tokens": 3, "output_tokens": 4},
            },
        )

    provider = hermes(handler, AnthropicProvider)
    assert provider.complete(MESSAGES).text == "hey"
    assert seen["system"] == "rules"
    assert [m["role"] for m in seen["messages"]] == ["user"]
    with pytest.raises(ProviderError):
        hermes(lambda _: httpx.Response(200, json={}), AnthropicProvider).complete(MESSAGES)


def test_registry():
    assert build_provider("fake").name == "fake"
    assert build_provider("hermes", env={"HERMES_API_KEY": "k"}).name == "hermes"
    env = {
        "OPENAI_API_KEY": "k",
        "ARL_X": "",
        "JARVIS_OPENAI_MODEL": "m",
        "ANTHROPIC_API_KEY": "k",
        "JARVIS_ANTHROPIC_MODEL": "m",
    }
    assert build_provider("openai", env=env).name == "openai"
    assert build_provider("anthropic", env=env).name == "anthropic"
    with pytest.raises(ProviderError, match="HERMES_API_KEY"):
        build_provider("hermes", env={})
    with pytest.raises(ProviderError, match="unknown provider"):
        build_provider("gpt", env={})
