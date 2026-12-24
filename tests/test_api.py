from __future__ import annotations

import hashlib
import hmac
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from jarvis.api import create_app
from jarvis.whatsapp import WhatsAppChannel, WhatsAppConfig

ASK = {"user_id": "alex", "session_id": "s", "message": "Tell Marta that the call is on Thursday"}


@pytest.fixture
def client(jarvis):
    return TestClient(create_app(jarvis=jarvis))


def test_chat_approve_trace(client):
    run = client.post("/v1/chat", json=ASK).json()
    assert run["status"] == "awaiting_approval"
    waiting = client.get("/v1/approvals").json()
    assert [a["id"] for a in waiting] == [run["approval_id"]]
    url = f"/v1/approvals/{run['approval_id']}"
    body = {"decision": "approve", "reviewer": "alex"}
    assert client.post(url, json=body).json()["status"] == "completed"
    assert client.post(url, json=body).status_code == 409
    kinds = [e["kind"] for e in client.get(f"/v1/runs/{run['run_id']}/trace").json()]
    assert "approval_decided" in kinds
    assert client.get(f"/v1/runs/{run['run_id']}").json()["status"] == "completed"
    lines = client.get(f"/v1/runs/{run['run_id']}/trace.jsonl").text.splitlines()
    assert len(lines) == len(kinds)
    assert json.loads(lines[0])["kind"] == "run_started"


def test_memory_endpoints(client):
    client.post("/v1/chat", json={**ASK, "message": "Remember that my dentist is on Fridays"})
    url = "/v1/users/alex/memories"
    assert client.get(url).json()[0]["subject"] == "dentist"
    assert client.delete(url, params={"subject": "dentist"}).json() == {"forgotten": 1}
    assert client.get(url, params={"include_superseded": True}).json() == []


def test_errors(client):
    assert client.get("/v1/runs/nope").status_code == 404
    assert client.post("/v1/chat", json={**ASK, "user_id": "x"}).status_code == 404
    assert client.post("/v1/chat", json={**ASK, "message": ""}).status_code == 422
    assert client.get("/healthz").json()["status"] == "ok"
    assert "/v1/chat" in client.get("/openapi.json").json()["paths"]
    assert client.get("/docs").status_code == 200


def test_api_key(make):
    client = TestClient(create_app(jarvis=make(api_key="k")))
    assert client.post("/v1/chat", json=ASK).status_code == 401
    assert client.get("/healthz").status_code == 200
    headers = {"Authorization": "Bearer k"}
    assert client.post("/v1/chat", json=ASK, headers=headers).status_code == 200


# --- WhatsApp, against a mocked Meta API ------------------------------------------------------
CONFIG = WhatsAppConfig(access_token="t", app_secret="s", verify_token="v", phone_number_id="1")


@pytest.fixture
def whatsapp(jarvis):
    sent = []

    def meta(request):
        sent.append(json.loads(request.content)["text"]["body"])
        return httpx.Response(200, json={})

    channel = WhatsAppChannel(jarvis, CONFIG, httpx.MockTransport(meta))
    client = TestClient(create_app(jarvis=jarvis, whatsapp=channel))

    def post(text, message_id="m1", phone="00055500100", secret=b"s"):
        message = {"id": message_id, "from": phone, "type": "text", "text": {"body": text}}
        value = {"messages": [message, {"id": "x", "from": phone, "type": "image"}]}
        body = json.dumps({"entry": [{"changes": [{"value": value}]}]}).encode()
        signature = "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest()
        headers = {"X-Hub-Signature-256": signature}
        return client.post("/channels/whatsapp", content=body, headers=headers)

    return client, post, sent


def test_whatsapp_conversation_with_approval(whatsapp, jarvis):
    _, post, sent = whatsapp
    assert post(ASK["message"]).status_code == 200
    approval_id = jarvis.pending()[0].id
    assert f"approve {approval_id}" in sent[0]
    post(f"approve {approval_id}", "m2")
    assert sent[1].startswith("I've sent this to Marta Voss")
    post(f"approve {approval_id}", "m3")
    assert "already decided" in sent[2]


def test_whatsapp_rejects_forgeries_strangers_and_repeats(whatsapp):
    _, post, sent = whatsapp
    assert post("hi", secret=b"wrong").status_code == 401
    post("hi", phone="999")
    post("thanks", "same")
    post("thanks", "same")
    assert sent == ["You're welcome."]


def test_whatsapp_verification_handshake(whatsapp):
    client, _, _ = whatsapp
    good = {"hub.mode": "subscribe", "hub.verify_token": "v", "hub.challenge": "42"}
    assert client.get("/channels/whatsapp", params=good).text == "42"
    bad = {**good, "hub.verify_token": "no"}
    assert client.get("/channels/whatsapp", params=bad).status_code == 403


def test_whatsapp_is_off_without_every_variable():
    assert WhatsAppConfig.from_env({"WHATSAPP_APP_SECRET": "s"}) is None
    names = ("ACCESS_TOKEN", "APP_SECRET", "VERIFY_TOKEN", "PHONE_NUMBER_ID", "API_BASE")
    assert WhatsAppConfig.from_env({f"WHATSAPP_{n}": "x" for n in names}).api_base == "x"
