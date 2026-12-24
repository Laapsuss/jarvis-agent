"""Persistence for runs, traces, the audit log, chat turns and the approval queue."""

from __future__ import annotations

from datetime import datetime, timedelta

from jarvis.db import Database
from jarvis.guardrails import redact
from jarvis.schemas import (
    Approval,
    ApprovalStatus,
    AuditEntry,
    RunRecord,
    TraceEvent,
    utcnow,
)


class NotFound(KeyError):
    pass


class Conflict(RuntimeError):
    pass


class Store:
    def __init__(self, db: Database) -> None:
        self.db = db

    # --- runs and traces ----------------------------------------------------------------------

    def save_run(self, record: RunRecord, new_events: list[TraceEvent]) -> None:
        """Insert or update a run and append the events it produced since the last save."""
        with self.db.tx() as db:
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?) "
                "ON CONFLICT (run_id) DO UPDATE SET record = excluded.record",
                (
                    record.run_id,
                    record.session_id,
                    record.created_at.isoformat(),
                    record.model_dump_json(),
                ),
            )
            db.executemany(
                "INSERT INTO events VALUES (?, ?, ?)",
                [(e.run_id, e.seq, e.model_dump_json()) for e in new_events],
            )

    def get_run(self, run_id: str) -> RunRecord:
        row = self.db.one("SELECT record FROM runs WHERE run_id = ?", run_id)
        if row is None:
            raise NotFound(f"run {run_id}")
        return RunRecord.model_validate_json(row["record"])

    def list_runs(self, limit: int = 20) -> list[RunRecord]:
        rows = self.db.all("SELECT record FROM runs ORDER BY created_at DESC LIMIT ?", limit)
        return [RunRecord.model_validate_json(r["record"]) for r in rows]

    def events(self, run_id: str) -> list[TraceEvent]:
        self.get_run(run_id)
        rows = self.db.all("SELECT event FROM events WHERE run_id = ? ORDER BY seq", run_id)
        return [TraceEvent.model_validate_json(r["event"]) for r in rows]

    # --- audit --------------------------------------------------------------------------------

    def audit(self, entry: AuditEntry) -> None:
        clean = entry.model_copy(update={"args": redact(entry.args)})
        with self.db.tx() as db:
            db.execute(
                "INSERT INTO audit (session_id, entry) VALUES (?, ?)",
                (entry.session_id, clean.model_dump_json()),
            )

    def audit_log(self, session_id: str | None = None) -> list[AuditEntry]:
        rows = (
            self.db.all("SELECT entry FROM audit ORDER BY id")
            if session_id is None
            else self.db.all("SELECT entry FROM audit WHERE session_id = ? ORDER BY id", session_id)
        )
        return [AuditEntry.model_validate_json(r["entry"]) for r in rows]

    # --- chat turns ---------------------------------------------------------------------------

    def add_turn(self, user_id: str, session_id: str, role: str, text: str) -> None:
        with self.db.tx() as db:
            db.execute(
                "INSERT INTO turns (user_id, session_id, role, text) VALUES (?, ?, ?, ?)",
                (user_id, session_id, role, text),
            )

    def turns(self, user_id: str, session_id: str) -> list[tuple[str, str]]:
        rows = self.db.all(
            "SELECT role, text FROM turns WHERE user_id = ? AND session_id = ? ORDER BY id",
            user_id,
            session_id,
        )
        return [(r["role"], r["text"]) for r in rows]

    # --- approvals ----------------------------------------------------------------------------

    def request_approval(self, approval: Approval, checkpoint: str) -> None:
        with self.db.tx() as db:
            db.execute(
                "INSERT INTO approvals VALUES (?, ?, ?, ?, ?)",
                (
                    approval.id,
                    approval.user_id,
                    approval.status.value,
                    approval.model_dump_json(),
                    checkpoint,
                ),
            )

    def get_approval(self, approval_id: str) -> Approval:
        row = self.db.one("SELECT approval FROM approvals WHERE id = ?", approval_id)
        if row is None:
            raise NotFound(f"approval {approval_id}")
        return Approval.model_validate_json(row["approval"])

    def approvals(
        self, status: ApprovalStatus | None = None, user_id: str | None = None
    ) -> list[Approval]:
        rows = self.db.all("SELECT approval FROM approvals ORDER BY rowid")
        found = [Approval.model_validate_json(r["approval"]) for r in rows]
        return [
            a
            for a in found
            if (status is None or a.status is status) and (user_id is None or a.user_id == user_id)
        ]

    def decide(
        self,
        approval_id: str,
        approve: bool,
        reviewer: str,
        note: str,
        ttl: timedelta,
        now: datetime | None = None,
    ) -> tuple[Approval, str]:
        """Consume a pending approval exactly once and return the paused run's checkpoint.

        The check and the write share a transaction, so two reviewers cannot both win. The
        checkpoint holds unredacted conversation text and is erased as soon as it is used.
        """
        now = now or utcnow()
        expired = False
        with self.db.tx() as db:
            row = db.execute(
                "SELECT approval, checkpoint FROM approvals WHERE id = ?", (approval_id,)
            ).fetchone()
            if row is None:
                raise NotFound(f"approval {approval_id}")
            approval = Approval.model_validate_json(row["approval"])
            if approval.status is not ApprovalStatus.PENDING:
                raise Conflict(f"approval {approval_id} is already {approval.status.value}")
            expired = now - approval.requested_at > ttl
            status = ApprovalStatus.APPROVED if approve else ApprovalStatus.REJECTED
            approval = approval.model_copy(
                update={
                    "status": ApprovalStatus.EXPIRED if expired else status,
                    "decided_at": now,
                    "reviewer": reviewer,
                    "note": note,
                }
            )
            db.execute(
                "UPDATE approvals SET status = ?, approval = ?, checkpoint = NULL WHERE id = ?",
                (approval.status.value, approval.model_dump_json(), approval_id),
            )
        if expired:
            raise Conflict(f"approval {approval_id} expired; ask again")
        return approval, row["checkpoint"]
