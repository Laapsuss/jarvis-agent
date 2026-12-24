"""The user's own data: calendar, tasks, notes, contacts and the outbox."""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field

from jarvis.bm25 import tokenize
from jarvis.db import Database
from jarvis.schemas import Strict

DAY_START, DAY_END = 9, 18


class Event(Strict):
    id: str
    title: str
    start: datetime
    end: datetime
    attendees: list[str] = Field(default_factory=list)


class Task(Strict):
    id: str
    title: str
    due: date | None = None
    done: bool = False


class Note(Strict):
    id: str
    text: str


class Contact(Strict):
    name: str
    phone: str


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _event(row: Any) -> Event:
    return Event(
        id=row["id"],
        title=row["title"],
        start=row["starts"],
        end=row["ends"],
        attendees=json.loads(row["attendees"]),
    )


class Workspace:
    def __init__(self, db: Database) -> None:
        self._db = db

    def seed(self, user_id: str, path: Path) -> None:
        """Load the fictional starting data once."""
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        with self._db.tx() as db:
            if db.execute("SELECT 1 FROM contacts WHERE user_id = ?", (user_id,)).fetchone():
                return
            for e in data["calendar"]:
                end = e["start"] + timedelta(minutes=e["minutes"])
                db.execute(
                    "INSERT INTO calendar VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        e["id"],
                        user_id,
                        e["title"],
                        e["start"].isoformat(),
                        end.isoformat(),
                        json.dumps(e.get("attendees", [])),
                    ),
                )
            for t in data["tasks"]:
                due = t["due"].isoformat() if t.get("due") else None
                db.execute(
                    "INSERT INTO tasks VALUES (?, ?, ?, ?, 0)", (t["id"], user_id, t["title"], due)
                )
            for n in data["notes"]:
                db.execute(
                    "INSERT INTO notes VALUES (?, ?, ?, ?)", (n["id"], user_id, n["text"], "seed")
                )
            for c in data["contacts"]:
                db.execute(
                    "INSERT INTO contacts VALUES (?, ?, ?)", (user_id, c["name"], c["phone"])
                )

    # --- calendar -----------------------------------------------------------------------------

    def events(self, user_id: str, first: date, last: date) -> list[Event]:
        rows = self._db.all(
            "SELECT * FROM calendar WHERE user_id = ? AND starts >= ? AND starts < ? "
            "ORDER BY starts",
            user_id,
            first.isoformat(),
            (last + timedelta(days=1)).isoformat(),
        )
        return [_event(r) for r in rows]

    def event(self, user_id: str, event_id: str) -> Event | None:
        row = self._db.one("SELECT * FROM calendar WHERE user_id = ? AND id = ?", user_id, event_id)
        return _event(row) if row else None

    def add_event(
        self, user_id: str, title: str, start: datetime, minutes: int, attendees: list[str]
    ) -> tuple[Event | None, list[Event]]:
        """Create an event, or return the ones it overlaps. Check and insert are atomic."""
        end = start + timedelta(minutes=minutes)
        event = Event(id=_new_id("evt"), title=title, start=start, end=end, attendees=attendees)
        with self._db.tx() as db:
            clashes = db.execute(
                "SELECT * FROM calendar WHERE user_id = ? AND starts < ? AND ends > ? "
                "ORDER BY starts",
                (user_id, end.isoformat(), start.isoformat()),
            ).fetchall()
            if clashes:
                return None, [_event(r) for r in clashes]
            db.execute(
                "INSERT INTO calendar VALUES (?, ?, ?, ?, ?, ?)",
                (
                    event.id,
                    user_id,
                    title,
                    start.isoformat(),
                    end.isoformat(),
                    json.dumps(attendees),
                ),
            )
        return event, []

    def free_slots(
        self, user_id: str, after: datetime, minutes: int, count: int = 3
    ) -> list[datetime]:
        """The next free starts on the same working day, on the half hour."""
        busy = self.events(user_id, after.date(), after.date())
        slots: list[datetime] = []
        slot = after
        close = after.replace(hour=DAY_END, minute=0)
        while slot + timedelta(minutes=minutes) <= close and len(slots) < count:
            end = slot + timedelta(minutes=minutes)
            if not any(e.start < end and e.end > slot for e in busy):
                slots.append(slot)
            slot += timedelta(minutes=30)
        return slots

    def remove_event(self, user_id: str, event_id: str) -> bool:
        with self._db.tx() as db:
            done = db.execute(
                "DELETE FROM calendar WHERE user_id = ? AND id = ?", (user_id, event_id)
            )
            return done.rowcount == 1

    # --- tasks --------------------------------------------------------------------------------

    def tasks(self, user_id: str, include_done: bool = False) -> list[Task]:
        rows = self._db.all(
            "SELECT id, title, due, done FROM tasks WHERE user_id = ? AND done <= ? "
            "ORDER BY due IS NULL, due, rowid",
            user_id,
            int(include_done),
        )
        return [Task(id=r["id"], title=r["title"], due=r["due"], done=r["done"]) for r in rows]

    def task(self, user_id: str, task_id: str) -> Task | None:
        return next((t for t in self.tasks(user_id, True) if t.id == task_id), None)

    def add_task(self, user_id: str, title: str, due: date | None) -> Task:
        task = Task(id=_new_id("tsk"), title=title, due=due)
        with self._db.tx() as db:
            db.execute(
                "INSERT INTO tasks VALUES (?, ?, ?, ?, 0)",
                (task.id, user_id, title, due.isoformat() if due else None),
            )
        return task

    def finish_task(self, user_id: str, task_id: str) -> bool:
        with self._db.tx() as db:
            done = db.execute(
                "UPDATE tasks SET done = 1 WHERE user_id = ? AND id = ?", (user_id, task_id)
            )
            return done.rowcount == 1

    def remove_task(self, user_id: str, task_id: str) -> bool:
        with self._db.tx() as db:
            done = db.execute("DELETE FROM tasks WHERE user_id = ? AND id = ?", (user_id, task_id))
            return done.rowcount == 1

    # --- notes, contacts, outbox --------------------------------------------------------------

    def add_note(self, user_id: str, text: str, now: datetime) -> Note:
        note = Note(id=_new_id("note"), text=text)
        with self._db.tx() as db:
            db.execute(
                "INSERT INTO notes VALUES (?, ?, ?, ?)", (note.id, user_id, text, now.isoformat())
            )
        return note

    def search_notes(self, user_id: str, query: str) -> list[Note]:
        terms = set(tokenize(query))
        notes = [
            Note(id=r["id"], text=r["text"])
            for r in self._db.all("SELECT id, text FROM notes WHERE user_id = ?", user_id)
        ]
        ranked = sorted(notes, key=lambda n: -len(terms & set(tokenize(n.text))))
        return [n for n in ranked if terms & set(tokenize(n.text))][:5]

    def contact(self, user_id: str, name: str) -> Contact | None:
        """Exact name or unique first name. Ambiguity is never resolved by guessing."""
        rows = self._db.all("SELECT name, phone FROM contacts WHERE user_id = ?", user_id)
        wanted = name.strip().lower()
        found = [r for r in rows if wanted in {r["name"].lower(), r["name"].lower().split()[0]}]
        return Contact(**dict(found[0])) if len(found) == 1 else None

    def send(self, user_id: str, recipient: str, body: str, run_id: str) -> str:
        """STUB: delivery is simulated. The message is stored in the outbox and goes nowhere."""
        message_id = _new_id("msg")
        with self._db.tx() as db:
            db.execute(
                "INSERT INTO outbox VALUES (?, ?, ?, ?, ?)",
                (message_id, user_id, recipient, body, run_id),
            )
        return message_id

    def outbox(self, user_id: str) -> list[tuple[str, str]]:
        rows = self._db.all(
            "SELECT recipient, body FROM outbox WHERE user_id = ? ORDER BY rowid", user_id
        )
        return [(r["recipient"], r["body"]) for r in rows]
