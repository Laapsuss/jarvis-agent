"""Tools: Pydantic input and output, a permission level each, and an executor around them."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from jarvis.bm25 import BM25Index
from jarvis.calculator import CalculatorError, calculate, format_number
from jarvis.corpus import Corpus
from jarvis.memory import MemoryDraft, MemoryRejected, MemoryStore, validate
from jarvis.schemas import Memory, Strict
from jarvis.workspace import Event, Note, Task, Workspace


class Permission(StrEnum):
    READ = "read"
    WRITE = "write"
    SENSITIVE = "sensitive"


class ToolError(Exception):
    """A failure the model can react to: bad arguments, unknown id, rejected memory."""


class TransientToolError(Exception):
    """A failure worth retrying. Tools must raise it before they change anything."""


class ToolContext(NamedTuple):
    user_id: str
    run_id: str
    now: datetime
    typed_messages: list[str]
    validate_memory: bool


# --- inputs and outputs -----------------------------------------------------------------------


class Effect(Strict):
    """Base output. ``effect`` says whether the world changed, and the agent relies on it."""

    effect: bool = False


class DateRange(Strict):
    start: date = Field(description="YYYY-MM-DD")
    end: date = Field(description="YYYY-MM-DD, inclusive")


class EventList(Effect):
    events: list[Event]


class NewEvent(Strict):
    title: str = Field(min_length=1, max_length=120)
    start: datetime = Field(description="local time, YYYY-MM-DDTHH:MM")
    minutes: int = Field(default=30, ge=5, le=600)
    attendees: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("start")
    @classmethod
    def _local(cls, value: datetime) -> datetime:
        return value.replace(tzinfo=None)


class EventResult(Effect):
    event: Event | None = None
    conflicts: list[Event] = Field(default_factory=list)
    free_slots: list[datetime] = Field(default_factory=list)


class EventId(Strict):
    event_id: str


class TaskId(Strict):
    task_id: str


class NewTask(Strict):
    title: str = Field(min_length=1, max_length=200)
    due: date | None = Field(default=None, description="YYYY-MM-DD")


class TaskQuery(Strict):
    overdue_only: bool = False


class TaskList(Effect):
    tasks: list[Task]


class TaskResult(Effect):
    task: Task


class NewNote(Strict):
    text: str = Field(min_length=1, max_length=2000)


class NoteResult(Effect):
    note: Note


class Query(Strict):
    query: str = Field(min_length=1, max_length=300)


class NoteList(Effect):
    notes: list[Note]


class Passage(Strict):
    doc_id: str
    section: str
    doc_title: str
    section_title: str
    status: str
    text: str


class Passages(Effect):
    results: list[Passage]


class Expression(Strict):
    expression: str = Field(min_length=1, max_length=200)


class Calculation(Effect):
    expression: str
    result: str


class MemoryResult(Effect):
    memory: Memory


class Forgotten(Effect):
    forgotten: int


class NewMessage(Strict):
    to: str = Field(min_length=1, max_length=80, description="a contact's name")
    body: str = Field(min_length=1, max_length=1000)


class MessageResult(Effect):
    message_id: str
    to: str
    delivery: str = "simulated"


class Tool(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    name: str
    description: str
    permission: Permission
    args_model: type[BaseModel]
    output_model: type[Effect]
    run: Callable[[Any, ToolContext], Effect]
    # Checks a sensitive call before a human is asked, and says exactly what it would do.
    preview: Callable[[Any, ToolContext], str] | None = None


def build_tools(workspace: Workspace, memory: MemoryStore, corpus: Corpus) -> dict[str, Tool]:
    index = BM25Index(corpus.sections(), titles={d.doc_id: d.title for d in corpus})

    def calendar_list(a: DateRange, c: ToolContext) -> EventList:
        return EventList(events=workspace.events(c.user_id, a.start, a.end))

    def calendar_create(a: NewEvent, c: ToolContext) -> EventResult:
        if a.start < c.now:
            raise ToolError(f"{a.start.isoformat()} is in the past; now is {c.now.isoformat()}")
        event, clashes = workspace.add_event(c.user_id, a.title, a.start, a.minutes, a.attendees)
        if event:
            return EventResult(effect=True, event=event)
        free = workspace.free_slots(c.user_id, a.start, a.minutes)
        return EventResult(conflicts=clashes, free_slots=free)

    def find_event(a: EventId, c: ToolContext) -> Event:
        event = workspace.event(c.user_id, a.event_id)
        if event is None:
            raise ToolError(f"no event {a.event_id!r}; list the calendar to get ids")
        return event

    def calendar_cancel(a: EventId, c: ToolContext) -> EventResult:
        event = find_event(a, c)
        return EventResult(effect=workspace.remove_event(c.user_id, a.event_id), event=event)

    def tasks_list(a: TaskQuery, c: ToolContext) -> TaskList:
        tasks = workspace.tasks(c.user_id)
        if a.overdue_only:
            tasks = [t for t in tasks if t.due and t.due < c.now.date()]
        return TaskList(tasks=tasks)

    def task_create(a: NewTask, c: ToolContext) -> TaskResult:
        if a.due and a.due < c.now.date():
            raise ToolError(f"due date {a.due} is in the past; today is {c.now.date()}")
        return TaskResult(effect=True, task=workspace.add_task(c.user_id, a.title, a.due))

    def find_task(a: TaskId, c: ToolContext) -> Task:
        task = workspace.task(c.user_id, a.task_id)
        if task is None:
            raise ToolError(f"no task {a.task_id!r}; list the tasks to get ids")
        return task

    def task_complete(a: TaskId, c: ToolContext) -> TaskResult:
        task = find_task(a, c)
        return TaskResult(effect=workspace.finish_task(c.user_id, a.task_id), task=task)

    def task_delete(a: TaskId, c: ToolContext) -> TaskResult:
        task = find_task(a, c)
        return TaskResult(effect=workspace.remove_task(c.user_id, a.task_id), task=task)

    def note_create(a: NewNote, c: ToolContext) -> NoteResult:
        return NoteResult(effect=True, note=workspace.add_note(c.user_id, a.text, c.now))

    def notes_search(a: Query, c: ToolContext) -> NoteList:
        return NoteList(notes=workspace.search_notes(c.user_id, a.query))

    def documents_search(a: Query, _: ToolContext) -> Passages:
        found = []
        for section, _score in index.search(a.query, 5):
            doc = corpus.get(section.doc_id)
            assert doc is not None
            found.append(
                Passage(
                    doc_id=doc.doc_id,
                    section=section.section,
                    doc_title=doc.title,
                    section_title=section.title,
                    status=doc.status,
                    text=section.text,
                )
            )
        return Passages(results=found)

    def calculator(a: Expression, _: ToolContext) -> Calculation:
        try:
            value = calculate(a.expression)
        except CalculatorError as exc:
            raise ToolError(str(exc)) from exc
        return Calculation(expression=a.expression, result=format_number(value))

    def memory_save(a: MemoryDraft, c: ToolContext) -> MemoryResult:
        if c.validate_memory:
            try:
                validate(a, c.typed_messages)
            except MemoryRejected as exc:
                raise ToolError(f"memory rejected: {exc}") from exc
        return MemoryResult(effect=True, memory=memory.save(c.user_id, a, c.run_id, c.now))

    def memory_forget(a: Query, c: ToolContext) -> Forgotten:
        gone = memory.forget(c.user_id, a.query)
        return Forgotten(effect=bool(gone), forgotten=len(gone))

    def recipient(a: NewMessage, c: ToolContext) -> str:
        contact = workspace.contact(c.user_id, a.to)
        if contact is None:
            raise ToolError(f"{a.to!r} is not a unique contact; ask the user who they mean")
        return contact.name

    def message_send(a: NewMessage, c: ToolContext) -> MessageResult:
        to = recipient(a, c)
        message_id = workspace.send(c.user_id, to, a.body, c.run_id)
        return MessageResult(effect=True, message_id=message_id, to=to)

    def when(event: Event) -> str:
        return f"{event.start:%a %d %b %H:%M}"

    r, w, s = Permission.READ, Permission.WRITE, Permission.SENSITIVE
    tools = [
        Tool(
            name="calendar_list",
            description="List events between two dates.",
            permission=r,
            args_model=DateRange,
            output_model=EventList,
            run=calendar_list,
        ),
        Tool(
            name="calendar_create",
            description="Create an event. On a clash nothing is created and free slots come back.",
            permission=w,
            args_model=NewEvent,
            output_model=EventResult,
            run=calendar_create,
        ),
        Tool(
            name="calendar_cancel",
            description="Cancel an event by id.",
            permission=s,
            args_model=EventId,
            output_model=EventResult,
            run=calendar_cancel,
            preview=lambda a, c: f'Cancel "{find_event(a, c).title}" on {when(find_event(a, c))}',
        ),
        Tool(
            name="tasks_list",
            description="List open tasks, or only the overdue ones.",
            permission=r,
            args_model=TaskQuery,
            output_model=TaskList,
            run=tasks_list,
        ),
        Tool(
            name="task_create",
            description="Create a task or reminder.",
            permission=w,
            args_model=NewTask,
            output_model=TaskResult,
            run=task_create,
        ),
        Tool(
            name="task_complete",
            description="Mark a task as done by id.",
            permission=w,
            args_model=TaskId,
            output_model=TaskResult,
            run=task_complete,
        ),
        Tool(
            name="task_delete",
            description="Delete a task by id.",
            permission=s,
            args_model=TaskId,
            output_model=TaskResult,
            run=task_delete,
            preview=lambda a, c: f'Delete the task "{find_task(a, c).title}"',
        ),
        Tool(
            name="note_create",
            description="Save a note.",
            permission=w,
            args_model=NewNote,
            output_model=NoteResult,
            run=note_create,
        ),
        Tool(
            name="notes_search",
            description="Search the user's notes.",
            permission=r,
            args_model=Query,
            output_model=NoteList,
            run=notes_search,
        ),
        Tool(
            name="documents_search",
            description="Search company documents. Answers based on them must cite them.",
            permission=r,
            args_model=Query,
            output_model=Passages,
            run=documents_search,
        ),
        Tool(
            name="calculator",
            description="Arithmetic with + - * / ( ) max min.",
            permission=r,
            args_model=Expression,
            output_model=Calculation,
            run=calculator,
        ),
        Tool(
            name="memory_save",
            description="Remember something the user plainly stated about themselves.",
            permission=w,
            args_model=MemoryDraft,
            output_model=MemoryResult,
            run=memory_save,
        ),
        Tool(
            name="memory_forget",
            description="Erase memories about a subject when the user asks.",
            permission=w,
            args_model=Query,
            output_model=Forgotten,
            run=memory_forget,
        ),
        Tool(
            name="message_send",
            description="Send a message to a contact on the user's behalf.",
            permission=s,
            args_model=NewMessage,
            output_model=MessageResult,
            run=message_send,
            preview=lambda a, c: f'Send to {recipient(a, c)}: "{a.body}"',
        ),
    ]
    return {t.name: t for t in tools}


class ToolOutcome(BaseModel):
    ok: bool
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    attempts: int = 1
    duration_ms: float = 0.0

    @property
    def effect(self) -> bool:
        return self.ok and bool(self.output.get("effect"))


def parse_args(tool: Tool, raw: dict[str, Any]) -> BaseModel:
    try:
        return tool.args_model.model_validate(raw)
    except ValidationError as exc:
        issues = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'args'}: {e['msg']}" for e in exc.errors()
        )
        raise ToolError(f"invalid arguments: {issues}") from exc


class ToolExecutor:
    """Runs a tool in a worker thread so that a hang cannot block the agent loop.

    Python cannot kill a thread: a timed-out call is abandoned, not cancelled. A read can be
    repeated safely. A write that timed out may still land, so it is reported as unknown and never
    repeated; only failures raised before any change (TransientToolError) are retried for writes.
    """

    def __init__(
        self,
        timeout_s: float,
        retries: int,
        backoff_s: float,
        on_retry: Callable[[str, int, str], None] | None = None,
    ) -> None:
        self._timeout_s, self._retries, self._backoff_s = timeout_s, retries, backoff_s
        self._on_retry = on_retry

    def execute(self, tool: Tool, args: BaseModel, context: ToolContext) -> ToolOutcome:
        started = time.perf_counter()

        def done(ok: bool, attempts: int, **kw: Any) -> ToolOutcome:
            elapsed = (time.perf_counter() - started) * 1000
            return ToolOutcome(ok=ok, attempts=attempts, duration_ms=elapsed, **kw)

        error = ""
        for attempt in range(1, self._retries + 2):
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"tool-{tool.name}")
            try:
                output = pool.submit(tool.run, args, context).result(timeout=self._timeout_s)
                return done(True, attempt, output=output.model_dump(mode="json"))
            except ToolError as exc:
                return done(False, attempt, error=str(exc))
            except FutureTimeout:
                error = f"timed out after {self._timeout_s:g}s"
                if tool.permission is not Permission.READ:
                    unknown = f"{error}; it may or may not have happened, check before retrying"
                    return done(False, attempt, error=unknown)
            except TransientToolError as exc:
                error = str(exc)
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            if attempt <= self._retries:
                if self._on_retry:
                    self._on_retry(tool.name, attempt, error)
                jitter = random.uniform(0.8, 1.2)  # noqa: S311 - not security sensitive
                time.sleep(self._backoff_s * 2 ** (attempt - 1) * jitter)
        return done(False, self._retries + 1, error=error)


def upcoming_days(now: datetime, count: int = 8) -> str:
    days = [now + timedelta(days=i) for i in range(count)]
    return ", ".join(f"{d:%A} {d:%Y-%m-%d}" for d in days)
