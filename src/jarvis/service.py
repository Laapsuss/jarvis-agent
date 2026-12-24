"""The assistant as the API, the CLI, the channels and the evals see it."""

from __future__ import annotations

import threading
import uuid
from collections import defaultdict
from datetime import datetime, timedelta

import yaml
from pydantic import BaseModel, ConfigDict

from jarvis.agent import Agent, Checkpoint, RunLog, screen_text
from jarvis.corpus import Corpus
from jarvis.db import Database
from jarvis.guardrails import split_pasted
from jarvis.memory import MemoryStore
from jarvis.prompts import user_prompt
from jarvis.providers import ModelProvider, build_provider
from jarvis.providers.base import Message
from jarvis.schemas import (
    Approval,
    ApprovalStatus,
    AuditEntry,
    EventKind,
    RunRecord,
)
from jarvis.settings import Settings
from jarvis.store import NotFound, Store
from jarvis.tools import Tool, build_tools
from jarvis.workspace import Workspace


class User(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    tools: frozenset[str] | None = None  # None means every tool
    phone: str | None = None


class UnknownUser(NotFound):
    pass


_FAILURE_TEXT = "I could not complete that ({kind}). Nothing further was done. Run id: {run_id}"


class Jarvis:
    def __init__(
        self,
        settings: Settings,
        provider: ModelProvider | None = None,
        corpus: Corpus | None = None,
        db: Database | None = None,
        tools: dict[str, Tool] | None = None,
    ) -> None:
        self.settings = settings
        self.db = db or Database(settings.db_path)
        self.store = Store(self.db)
        self.memory = MemoryStore(self.db)
        self.workspace = Workspace(self.db)
        self.corpus = corpus or Corpus.load(settings.data_dir / "documents")
        self.tools = tools or build_tools(self.workspace, self.memory, self.corpus)
        self.provider = provider or build_provider(settings.provider)
        self._agent = Agent(self.provider, settings, self.store, self.corpus, self.tools)
        raw = yaml.safe_load((settings.data_dir / "users.yaml").read_text(encoding="utf-8"))
        self.users = {u["id"]: User.model_validate(u) for u in raw["users"]}
        for user_id in self.users:
            self.workspace.seed(user_id, settings.data_dir / "workspace.yaml")
        # Turns of one user are serialised; different users do not wait for each other.
        self._locks: defaultdict[str, threading.RLock] = defaultdict(threading.RLock)
        self._locks_guard = threading.Lock()

    def close(self) -> None:
        self.db.close()

    @property
    def now(self) -> datetime:
        """The user's local wall-clock time, without a zone, like the calendar entries."""
        return self.settings.now or datetime.now().replace(microsecond=0)

    def user(self, user_id: str) -> User:
        if user_id not in self.users:
            raise UnknownUser(f"user {user_id}")
        return self.users[user_id]

    def _allowed(self, user: User) -> frozenset[str]:
        return frozenset(self.tools) if user.tools is None else user.tools

    def _lock(self, user_id: str) -> threading.RLock:
        with self._locks_guard:
            return self._locks[user_id]

    # --- chat ---------------------------------------------------------------------------------

    def chat(self, user_id: str, session_id: str, message: str) -> RunRecord:
        user = self.user(user_id)
        with self._lock(user_id):
            return self._chat(user, session_id, message)

    def _chat(self, user: User, session_id: str, message: str) -> RunRecord:
        typed, pasted = split_pasted(message)
        turns = self.store.turns(user.id, session_id)
        typed_messages = [split_pasted(t)[0] for role, t in turns if role == "user"] + [typed]
        audit = [a for a in self.store.audit_log(session_id) if a.user_id == user.id]
        state = Checkpoint(
            run_id=uuid.uuid4().hex[:12],
            user_id=user.id,
            session_id=session_id,
            message=message,
            typed_messages=typed_messages,
            messages=[],
            effects={a.tool for a in audit if a.effect},
        )
        log = RunLog(state)
        log.emit(
            EventKind.RUN_STARTED,
            user=user.id,
            session=session_id,
            message=message,
            provider=self.provider.name,
            ablations=self.settings.ablations,
        )
        if pasted:
            enforce = not self.settings.disable_injection_guard
            pasted = screen_text(pasted, "pasted text", log, enforce)
        memories = self.memory.recall(user.id, typed)
        log.emit(EventKind.MEMORY_READ, recalled=[m.text for m in memories])
        keep = self.settings.history_turns * 2
        prompt = user_prompt(
            self.now, memories, turns[-keep:], _digest(turns[:-keep], audit), typed, pasted
        )
        state.messages = [Message(role="user", content=prompt)]
        self.store.add_turn(user.id, session_id, "user", message)
        turn = self._agent.start(state, log, self._allowed(user), self.now)
        return self._finish(turn.record, turn.approval, state, log)

    def _finish(
        self, record: RunRecord, approval: Approval | None, state: Checkpoint, log: RunLog
    ) -> RunRecord:
        self.store.save_run(record, log.events)
        if approval is not None:
            self.store.request_approval(approval, state.model_dump_json())
        self.store.add_turn(record.user_id, record.session_id, "assistant", reply_text(record))
        return record

    # --- approvals ----------------------------------------------------------------------------

    def pending(self, user_id: str | None = None) -> list[Approval]:
        return self.store.approvals(ApprovalStatus.PENDING, user_id)

    def decide(self, approval_id: str, approve: bool, reviewer: str, note: str = "") -> RunRecord:
        """Apply a human decision and let the paused run continue from where it stopped."""
        user = self.user(self.store.get_approval(approval_id).user_id)
        with self._lock(user.id):
            approval, checkpoint = self.store.decide(
                approval_id,
                approve,
                reviewer,
                note,
                ttl=timedelta(hours=self.settings.approval_ttl_hours),
            )
            state = Checkpoint.model_validate_json(checkpoint)
            log = RunLog(state)
            turn = self._agent.resume(state, log, self._allowed(user), self.now, approval, approve)
            created = self.store.get_run(state.run_id).created_at
            record = turn.record.model_copy(update={"created_at": created})
            return self._finish(record, turn.approval, state, log)


def reply_text(record: RunRecord) -> str:
    """What the user reads. A failure is always said out loud."""
    if record.reply is not None:
        return record.reply.text
    kind = record.failure.kind.value if record.failure else "unknown"
    return _FAILURE_TEXT.format(kind=kind, run_id=record.run_id)


def _digest(older: list[tuple[str, str]], audit: list[AuditEntry]) -> str:
    """Compact the turns that no longer fit: what the user asked and what was really done.

    It is built from stored data instead of a model summary, so compaction cannot invent anything.
    """
    if not older:
        return ""
    asked = "; ".join(text[:80] for role, text in older if role == "user")
    done = "; ".join(f"{a.tool} {a.args}" for a in audit if a.effect)
    return f"The user said: {asked}. Actions done so far: {done or 'none'}."
