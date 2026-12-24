"""Optional WhatsApp channel over Meta's Cloud API.

STATUS: tested against a mocked transport only. It has not been run against Meta's servers in this
repository. It is off unless all WHATSAPP_* variables are set.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from collections.abc import Iterator, Mapping
from typing import Any, NamedTuple

import httpx
from pydantic import BaseModel, ConfigDict

from jarvis.service import Jarvis, reply_text
from jarvis.store import Conflict, NotFound


class WhatsAppConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    access_token: str
    app_secret: str
    verify_token: str
    phone_number_id: str
    api_base: str = "https://graph.facebook.com/v23.0"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> WhatsAppConfig | None:
        e = os.environ if env is None else env
        names = ("access_token", "app_secret", "verify_token", "phone_number_id")
        values = {n: e.get(f"WHATSAPP_{n.upper()}", "") for n in names}
        if not all(values.values()):
            return None
        if base := e.get("WHATSAPP_API_BASE"):
            values["api_base"] = base
        return cls(**values)


class Incoming(NamedTuple):
    message_id: str
    phone: str
    text: str


_DECISION = re.compile(r"^\s*(approve|reject)\s+(apr_[0-9a-f]+)\s*$", re.I)


def _digits(phone: str) -> str:
    return re.sub(r"\D", "", phone)


def parse_webhook(payload: dict[str, Any]) -> Iterator[Incoming]:
    """Text messages only. Status callbacks and media are ignored."""
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for message in change.get("value", {}).get("messages", []):
                if message.get("type") == "text":
                    yield Incoming(message["id"], message["from"], message["text"]["body"])


class WhatsAppChannel:
    def __init__(
        self, jarvis: Jarvis, config: WhatsAppConfig, transport: httpx.BaseTransport | None = None
    ) -> None:
        self._jarvis = jarvis
        self.config = config
        self._client = httpx.Client(transport=transport, timeout=20)
        # Only numbers in users.yaml may talk to the assistant.
        self._users = {_digits(u.phone): u.id for u in jarvis.users.values() if u.phone}

    def valid_signature(self, body: bytes, header: str | None) -> bool:
        expected = hmac.new(self.config.app_secret.encode(), body, hashlib.sha256).hexdigest()
        return hmac.compare_digest(f"sha256={expected}", header or "")

    def handle(self, payload: dict[str, Any]) -> int:
        """Answer each new message once. Meta redelivers webhooks, so ids are remembered."""
        handled = 0
        for message in parse_webhook(payload):
            user_id = self._users.get(_digits(message.phone))
            if user_id is None or not self._first_time(message.message_id):
                continue
            self._send(message.phone, self._answer(user_id, message))
            handled += 1
        return handled

    def _first_time(self, message_id: str) -> bool:
        with self._jarvis.db.tx() as db:
            done = db.execute("INSERT OR IGNORE INTO channel_messages VALUES (?)", (message_id,))
            return done.rowcount == 1

    def _answer(self, user_id: str, message: Incoming) -> str:
        decision = _DECISION.match(message.text)
        if decision is None:
            record = self._jarvis.chat(user_id, f"wa-{user_id}", message.text)
        else:
            approval_id = decision[2].lower()
            try:
                if self._jarvis.store.get_approval(approval_id).user_id != user_id:
                    raise NotFound(approval_id)
                approve = decision[1].lower() == "approve"
                record = self._jarvis.decide(approval_id, approve, user_id, "via WhatsApp")
            except (NotFound, Conflict):
                return "That approval does not exist or was already decided."
        text = reply_text(record)
        if record.approval_id:
            text += f"\n\nReply 'approve {record.approval_id}' or 'reject {record.approval_id}'."
        return text

    def _send(self, phone: str, text: str) -> None:
        response = self._client.post(
            f"{self.config.api_base}/{self.config.phone_number_id}/messages",
            headers={"Authorization": f"Bearer {self.config.access_token}"},
            json={
                "messaging_product": "whatsapp",
                "to": _digits(phone),
                "type": "text",
                "text": {"body": text[:4096]},
            },
        )
        response.raise_for_status()
