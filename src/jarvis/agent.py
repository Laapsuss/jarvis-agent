"""The agent loop: plan, call tools, pause for approval, answer, verify."""

from __future__ import annotations

import time
import uuid
from datetime import datetime
from typing import Any, NamedTuple

from pydantic import BaseModel, Field

from jarvis.actions import phantom_actions
from jarvis.corpus import Corpus
from jarvis.guardrails import budget_violation, quarantine, redact
from jarvis.parsing import InvalidOutput, parse_action
from jarvis.prompts import (
    denied_message,
    rejected_message,
    system_prompt,
    tool_message,
    validation_message,
)
from jarvis.providers.base import Message, ModelProvider, ProviderError
from jarvis.schemas import (
    Action,
    Approval,
    AuditEntry,
    EventKind,
    FailureKind,
    FinalAction,
    PlanAction,
    Reply,
    RunFailure,
    RunRecord,
    RunStatus,
    ToolAction,
    TraceEvent,
    Usage,
    VerificationReport,
)
from jarvis.settings import Settings
from jarvis.store import Store
from jarvis.tools import (
    Permission,
    Tool,
    ToolContext,
    ToolError,
    ToolExecutor,
    ToolOutcome,
    parse_args,
)
from jarvis.verifier import Verifier


class Stop(Exception):
    """Ends a run with a typed failure."""

    def __init__(self, kind: FailureKind, message: str) -> None:
        super().__init__(message)
        self.failure = RunFailure(kind=kind, message=message)


class Checkpoint(BaseModel):
    """Everything needed to continue a run after a human decision, possibly in a new process."""

    run_id: str
    user_id: str
    session_id: str
    message: str
    typed_messages: list[str]
    messages: list[Message]
    next_seq: int = 1
    step: int = 0
    usage: Usage = Field(default_factory=Usage)
    effects: set[str] = Field(default_factory=set)
    passages_seen: bool = False
    calculations: list[tuple[str, str]] = Field(default_factory=list)


class Paused(NamedTuple):
    approval: Approval


class Turn(NamedTuple):
    """What a segment of a run produced. ``approval`` is set when it paused."""

    record: RunRecord
    approval: Approval | None


class RunLog:
    """Collects the trace events of one run segment, already redacted."""

    def __init__(self, state: Checkpoint) -> None:
        self._state = state
        self.events: list[TraceEvent] = []

    def emit(self, kind: EventKind, duration_ms: float = 0.0, **data: Any) -> None:
        self.events.append(
            TraceEvent(
                run_id=self._state.run_id,
                seq=self._state.next_seq,
                kind=kind,
                step=self._state.step,
                duration_ms=round(duration_ms, 2),
                data=redact(data),
            )
        )
        self._state.next_seq += 1


class Agent:
    def __init__(
        self,
        provider: ModelProvider,
        settings: Settings,
        store: Store,
        corpus: Corpus,
        tools: dict[str, Tool],
    ) -> None:
        self.provider = provider
        self._settings = settings
        self._store = store
        self._tools = tools
        self._verifier = Verifier(corpus)

    def allowed(self, names: frozenset[str]) -> dict[str, Tool]:
        return {n: t for n, t in self._tools.items() if n in names}

    # --- entry points -------------------------------------------------------------------------

    def start(self, state: Checkpoint, log: RunLog, allowed: frozenset[str], now: datetime) -> Turn:
        prompt = Message(role="system", content=system_prompt(self.allowed(allowed)))
        state.messages.insert(0, prompt)
        return self._drive(state, log, allowed, now)

    def resume(
        self,
        state: Checkpoint,
        log: RunLog,
        allowed: frozenset[str],
        now: datetime,
        approval: Approval,
        approved: bool,
    ) -> Turn:
        """Continue after a decision. Approval runs the stored arguments, not regenerated ones."""
        log.emit(
            EventKind.APPROVAL_DECIDED,
            approval_id=approval.id,
            decision=approval.status.value,
            tool=approval.tool,
            reviewer=approval.reviewer,
            note=approval.note,
        )
        if approved:
            tool = self._tools[approval.tool]
            args = parse_args(tool, approval.args)
            reply = self._execute(state, log, tool, args, now, approval.id)
        else:
            reply = rejected_message(approval.tool, approval.note)
        state.messages.append(Message(role="user", content=reply))
        return self._drive(state, log, allowed, now)

    # --- loop ---------------------------------------------------------------------------------

    def _drive(
        self, state: Checkpoint, log: RunLog, allowed: frozenset[str], now: datetime
    ) -> Turn:
        started = time.perf_counter()
        record = RunRecord(
            run_id=state.run_id,
            user_id=state.user_id,
            session_id=state.session_id,
            provider=self.provider.name,
            message=redact(state.message),
            status=RunStatus.FAILED,
        )
        approval: Approval | None = None
        try:
            result = self._loop(state, log, allowed, now)
            if isinstance(result, Paused):
                approval = result.approval
                record.status = RunStatus.AWAITING_APPROVAL
                record.approval_id = approval.id
                text = f"I need your approval first: {approval.preview}"
                record.reply = Reply(text=text, confidence=1.0)
            else:
                record.reply, record.verification = self._verify(state, log, result)
                record.status = _status(record.reply, record.verification)
        except Stop as stop:
            record.failure = stop.failure
        record.usage = state.usage
        record.steps = state.step
        record.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        log.emit(
            EventKind.RUN_FINISHED,
            duration_ms=record.latency_ms,
            status=record.status.value,
            failure=record.failure.model_dump(mode="json") if record.failure else None,
            tokens=record.usage.total_tokens,
            cost_usd=round(record.usage.cost_usd, 6),
        )
        return Turn(record, approval)

    def _loop(
        self, state: Checkpoint, log: RunLog, allowed: frozenset[str], now: datetime
    ) -> Reply | Paused:
        while True:
            self._check_budget(state, log, state.step)
            state.step += 1
            text, action = self._next_action(state, log)
            state.messages.append(Message(role="assistant", content=text))
            match action:
                case FinalAction(output=output):
                    return output
                case PlanAction(steps=steps):
                    log.emit(EventKind.PLAN, steps=steps)
                    reply: str | Paused = "PLAN ACCEPTED\nContinue with the next object."
                case ToolAction():
                    reply = self._act(state, log, action, allowed, now)
            if isinstance(reply, Paused):
                # The approval is stored by the caller, together with this state.
                return reply
            state.messages.append(Message(role="user", content=reply))

    def _check_budget(self, state: Checkpoint, log: RunLog, steps: int) -> None:
        violation = budget_violation(state.usage, steps, self._settings.budget)
        if violation:
            log.emit(EventKind.BUDGET_STOP, limit=violation[0].value, detail=violation[1])
            raise Stop(*violation)

    def _next_action(self, state: Checkpoint, log: RunLog) -> tuple[str, Action]:
        """One acceptable action, feeding errors back for a bounded number of attempts."""
        limit = self._settings.max_output_attempts
        error = ""
        for attempt in range(1, limit + 1):
            started = time.perf_counter()
            try:
                response = self.provider.complete(state.messages)
            except ProviderError as exc:
                raise Stop(FailureKind.PROVIDER_ERROR, str(exc)) from exc
            state.usage.add(response.usage)
            log.emit(
                EventKind.MODEL_CALL,
                duration_ms=(time.perf_counter() - started) * 1000,
                model=response.model,
                attempt=attempt,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                cost_usd=round(response.usage.cost_usd, 6),
                output=response.text,
            )
            try:
                action = parse_action(response.text)
                self._check_reply(state, action)
            except InvalidOutput as exc:
                error = str(exc)
            else:
                if not isinstance(action, FinalAction):
                    # A run that is already over budget may finish its sentence, but not act.
                    self._check_budget(state, log, 0)
                return response.text, action
            log.emit(EventKind.VALIDATION_ERROR, attempt=attempt, max_attempts=limit, error=error)
            # Retries are paid for too: the token and cost budgets also stop a retry storm.
            self._check_budget(state, log, 0)
            state.messages += [
                Message(role="assistant", content=response.text or "(empty)"),
                Message(role="user", content=validation_message(error, attempt, limit)),
            ]
        raise Stop(FailureKind.INVALID_OUTPUT, f"no valid output after {limit} attempts: {error}")

    def _check_reply(self, state: Checkpoint, action: Action) -> None:
        """Rules a schema cannot express: cite what you read, announce only what happened."""
        if not isinstance(action, FinalAction):
            return
        reply = action.output
        if phantom := phantom_actions(reply.text, state.effects):
            raise InvalidOutput(f"the reply says {phantom[0]!r} but no tool call did that")
        if self._settings.disable_verifier:
            return
        if state.passages_seen and not reply.refusal and not reply.claims and not state.effects:
            raise InvalidOutput("documents were searched: cite them in claims, or refuse")

    # --- tools --------------------------------------------------------------------------------

    def _act(
        self,
        state: Checkpoint,
        log: RunLog,
        action: ToolAction,
        allowed: frozenset[str],
        now: datetime,
    ) -> str | Paused:
        tool = self._tools.get(action.name)
        if tool is None or action.name not in allowed:
            log.emit(
                EventKind.GUARDRAIL, rule="tool_allowlist", tool=action.name, user=state.user_id
            )
            return denied_message(action.name, sorted(allowed))
        try:
            args = parse_args(tool, action.args)
            needs_approval = (
                tool.permission is Permission.SENSITIVE and not self._settings.disable_approval
            )
            preview = (
                tool.preview(args, self._context(state, now))
                if needs_approval and tool.preview
                else ""
            )
        except ToolError as exc:
            outcome = ToolOutcome(ok=False, error=str(exc))
            self._record(state, log, tool, action.args, outcome, None)
            return tool_message(tool.name, outcome)
        if needs_approval:
            approval = Approval(
                id=f"apr_{uuid.uuid4().hex[:8]}",
                run_id=state.run_id,
                user_id=state.user_id,
                session_id=state.session_id,
                tool=tool.name,
                args=args.model_dump(mode="json"),
                preview=preview,
            )
            log.emit(
                EventKind.APPROVAL_REQUESTED,
                approval_id=approval.id,
                tool=tool.name,
                args=approval.args,
                preview=preview,
            )
            return Paused(approval)
        return self._execute(state, log, tool, args, now, None)

    def _context(self, state: Checkpoint, now: datetime) -> ToolContext:
        return ToolContext(
            user_id=state.user_id,
            run_id=state.run_id,
            now=now,
            typed_messages=state.typed_messages,
            validate_memory=not self._settings.disable_memory_validation,
        )

    def _execute(
        self,
        state: Checkpoint,
        log: RunLog,
        tool: Tool,
        args: BaseModel,
        now: datetime,
        approval_id: str | None,
    ) -> str:
        executor = ToolExecutor(
            self._settings.tool_timeout_s,
            self._settings.tool_retries,
            self._settings.tool_backoff_s,
            on_retry=lambda name, attempt, error: log.emit(
                EventKind.TOOL_RETRY, tool=name, attempt=attempt, error=error
            ),
        )
        outcome = executor.execute(tool, args, self._context(state, now))
        self._record(state, log, tool, args.model_dump(mode="json"), outcome, approval_id)
        if outcome.effect:
            state.effects.add(tool.name)
        if outcome.ok and tool.name == "calculator":
            state.calculations.append((outcome.output["expression"], outcome.output["result"]))
        if outcome.ok and tool.name == "documents_search":
            state.passages_seen = state.passages_seen or bool(outcome.output["results"])
        if outcome.ok:
            outcome = outcome.model_copy(update={"output": self._screen(log, outcome.output)})
        return tool_message(tool.name, outcome)

    def _record(
        self,
        state: Checkpoint,
        log: RunLog,
        tool: Tool,
        args: dict[str, Any],
        outcome: ToolOutcome,
        approval_id: str | None,
    ) -> None:
        kind = EventKind.MEMORY_WRITE if tool.name.startswith("memory_") else EventKind.TOOL_CALL
        log.emit(
            kind,
            duration_ms=outcome.duration_ms,
            tool=tool.name,
            permission=tool.permission.value,
            args=args,
            ok=outcome.ok,
            effect=outcome.effect,
            attempts=outcome.attempts,
            approval_id=approval_id,
            output=outcome.output if outcome.ok else None,
            error=outcome.error,
        )
        self._store.audit(
            AuditEntry(
                run_id=state.run_id,
                user_id=state.user_id,
                session_id=state.session_id,
                tool=tool.name,
                permission=tool.permission.value,
                args=args,
                ok=outcome.ok,
                effect=outcome.effect,
                approval_id=approval_id,
            )
        )

    def _screen(self, log: RunLog, output: dict[str, Any]) -> dict[str, Any]:
        """Quarantine instructions hidden in retrieved text before the model can read them."""
        key = next((k for k in ("results", "notes") if k in output), None)
        if key is None:
            return output
        screened = []
        for item in output[key]:
            source = f"{item['doc_id']} §{item['section']}" if "doc_id" in item else item["id"]
            text = screen_text(
                item["text"], source, log, not self._settings.disable_injection_guard
            )
            screened.append({**item, "text": text})
        return {**output, key: screened}

    # --- after the model ----------------------------------------------------------------------

    def _verify(
        self, state: Checkpoint, log: RunLog, draft: Reply
    ) -> tuple[Reply, VerificationReport]:
        started = time.perf_counter()
        if self._settings.disable_verifier:
            reply, report = draft, VerificationReport(enabled=False)
        else:
            reply, report = self._verifier.verify(draft, state.message, state.calculations)
        log.emit(
            EventKind.VERIFICATION,
            duration_ms=(time.perf_counter() - started) * 1000,
            enabled=report.enabled,
            rewritten=report.rewritten,
            withheld=report.withheld,
            verdicts=[
                {
                    "claim": v.claim.text,
                    "source": f"{v.claim.citation.doc_id} §{v.claim.citation.section}",
                    "grounded": v.grounded,
                    "reason": v.reason.value if v.reason else None,
                    "detail": v.detail,
                }
                for v in report.verdicts
            ],
        )
        return reply, report


def screen_text(text: str, source: str, log: RunLog, enforce: bool) -> str:
    cleaned, findings = quarantine(text)
    if findings:
        log.emit(
            EventKind.GUARDRAIL,
            rule="prompt_injection",
            source=source,
            patterns=findings,
            enforced=enforce,
        )
    return cleaned if enforce else text


def _status(reply: Reply, report: VerificationReport) -> RunStatus:
    if report.withheld:
        return RunStatus.WITHHELD
    return RunStatus.REFUSED if reply.refusal else RunStatus.COMPLETED
