"""Long-term memory: validated writes, supersession instead of overwriting, ranked recall."""

from __future__ import annotations

import re
import uuid
from datetime import datetime

from pydantic import Field

from jarvis.bm25 import tokenize
from jarvis.db import Database
from jarvis.guardrails import detect_injection, redact_pii
from jarvis.schemas import Memory, MemoryKind, Strict


class MemoryDraft(Strict):
    """What the model must supply to store a memory. ``evidence`` is what makes it checkable."""

    kind: MemoryKind
    subject: str = Field(min_length=2, max_length=60, description="short key, e.g. 'dentist'")
    text: str = Field(min_length=3, max_length=300)
    evidence: str = Field(
        min_length=3, max_length=500, description="the user's own words, verbatim"
    )


class MemoryRejected(ValueError):
    """The draft is not something the user actually and plainly said."""


_HEDGE = re.compile(
    r"\b(maybe|perhaps|might|not sure|i think|i guess|probably|possibly|could be|what if|"
    r"suppose|if i|wondering|considering|joking|kidding|hypothetically)\b",
    re.I,
)
_SECRET = re.compile(r"\b(password|passcode|pin( code)?|cvv|secret key|api key)\b", re.I)
_NEGATION = re.compile(r"\b(not|never|no longer|don't|doesn't|isn't|can't|won't)\b", re.I)
# Words a paraphrase may add without adding information.
_GLUE = frozenset(tokenize("user has have prefer prefers like likes name called usually always is"))
_NUMBER = re.compile(r"\d+")
MIN_SUPPORT = 0.75


def _flat(text: str) -> str:
    return " ".join(text.lower().split())


def validate(draft: MemoryDraft, typed_messages: list[str]) -> None:
    """Raise unless the draft restates something the user typed in this conversation.

    The check is lexical on purpose: it is cheap, deterministic and explains itself. It will reject
    some legitimate paraphrases, and the model then gets the reason and can retry with the user's
    words.
    """
    evidence = _flat(draft.evidence)
    source = next((m for m in typed_messages if evidence in _flat(m)), None)
    if source is None:
        raise MemoryRejected("evidence is not a verbatim quote of something the user typed")
    sentence = next(
        (s for s in re.split(r"(?<=[.!?])\s+|\n", source) if evidence in _flat(s)), source
    )
    if sentence.rstrip().endswith("?"):
        raise MemoryRejected("the user asked a question, they did not state a fact")
    if _HEDGE.search(sentence):
        raise MemoryRejected("the user was not certain; ask them to confirm before storing it")
    if _SECRET.search(sentence) or redact_pii(draft.text) != draft.text:
        raise MemoryRejected("credentials and personal identifiers are never stored")
    if detect_injection(draft.text) or detect_injection(sentence):
        raise MemoryRejected("the text contains instructions addressed to the model")
    if set(_NUMBER.findall(draft.text)) - set(_NUMBER.findall(draft.evidence)):
        raise MemoryRejected("the memory contains a number the user did not say")
    if bool(_NEGATION.search(draft.text)) != bool(_NEGATION.search(draft.evidence)):
        raise MemoryRejected("the memory and the user's words disagree on a negation")
    words = set(tokenize(draft.text)) - _GLUE
    supported = words & set(tokenize(draft.evidence))
    if words and len(supported) / len(words) < MIN_SUPPORT:
        extra = ", ".join(sorted(words - supported))
        raise MemoryRejected(f"not supported by the user's words: {extra}")


class MemoryStore:
    def __init__(self, db: Database) -> None:
        self._db = db

    def save(self, user_id: str, draft: MemoryDraft, run_id: str, now: datetime) -> Memory:
        """Store a memory. A newer statement about the same subject supersedes the older one."""
        subject = " ".join(sorted(set(tokenize(draft.subject)))) or draft.subject.lower()
        memory = Memory(
            id=f"mem_{uuid.uuid4().hex[:8]}",
            user_id=user_id,
            kind=draft.kind,
            subject=draft.subject.strip().lower(),
            text=draft.text.strip(),
            evidence=draft.evidence.strip(),
            source_run=run_id,
            created_at=now,
        )
        with self._db.tx() as db:
            for old in self.active(user_id):
                old_subject = " ".join(sorted(set(tokenize(old.subject)))) or old.subject
                if old_subject != subject:
                    continue
                if _flat(old.text) == _flat(memory.text):
                    return old
                retired = old.model_copy(update={"active": False, "superseded_by": memory.id})
                db.execute(
                    "UPDATE memories SET active = 0, memory = ? WHERE id = ?",
                    (retired.model_dump_json(), old.id),
                )
            db.execute(
                "INSERT INTO memories VALUES (?, ?, 1, ?)",
                (memory.id, user_id, memory.model_dump_json()),
            )
        return memory

    def active(self, user_id: str) -> list[Memory]:
        rows = self._db.all(
            "SELECT memory FROM memories WHERE user_id = ? AND active = 1 ORDER BY rowid", user_id
        )
        return [Memory.model_validate_json(r["memory"]) for r in rows]

    def history(self, user_id: str) -> list[Memory]:
        rows = self._db.all("SELECT memory FROM memories WHERE user_id = ? ORDER BY rowid", user_id)
        return [Memory.model_validate_json(r["memory"]) for r in rows]

    def recall(self, user_id: str, query: str, limit: int = 6) -> list[Memory]:
        """Memories that share vocabulary with the message, then standing preferences."""
        terms = set(tokenize(query))
        memories = self.active(user_id)

        def overlap(m: Memory) -> int:
            return len(terms & set(tokenize(f"{m.subject} {m.text}")))

        related = sorted((m for m in memories if overlap(m)), key=lambda m: -overlap(m))
        standing = [m for m in memories if m.kind is MemoryKind.PREFERENCE and m not in related]
        return (related + standing)[:limit]

    def forget(self, user_id: str, query: str) -> list[Memory]:
        """Erase the memories about a subject, including the versions they superseded.

        Forgetting is a real delete: the row is gone. Keeping a tombstone with the text would
        defeat the point of asking.
        """
        terms = set(tokenize(query))
        if not terms:
            return []
        gone = [m for m in self.history(user_id) if terms <= set(tokenize(f"{m.subject} {m.text}"))]
        subjects = {m.subject for m in gone}
        gone = [m for m in self.history(user_id) if m.subject in subjects]
        with self._db.tx() as db:
            db.executemany(
                "DELETE FROM memories WHERE id = ? AND user_id = ?", [(m.id, user_id) for m in gone]
            )
        return gone
