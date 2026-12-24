"""Runs eval scenarios in parallel, each one in its own database."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from jarvis.corpus import Corpus
from jarvis.db import Database
from jarvis.evals.models import (
    CaseResult,
    Category,
    CategoryScore,
    EvalCase,
    Scorecard,
    ScorerName,
    ToolFault,
)
from jarvis.evals.scorers import Outcome, score_case
from jarvis.memory import MemoryStore
from jarvis.providers import ModelProvider, build_provider
from jarvis.providers.fake import Fault
from jarvis.schemas import Claim, EventKind, RunRecord, TraceEvent, utcnow
from jarvis.service import Jarvis, reply_text
from jarvis.settings import Settings
from jarvis.tools import Effect, Tool, ToolContext, TransientToolError, build_tools
from jarvis.workspace import Workspace

EVAL_NOW = datetime(2027, 3, 10, 9, 0)  # a Wednesday; the synthetic data is built around it
ProviderFactory = Callable[[str, list[Fault]], ModelProvider]


def faulty(tool: Tool, fault: ToolFault, timeout_s: float) -> Tool:
    """The same tool, failing its first ``times`` calls."""
    lock, remaining = threading.Lock(), [fault.times]

    def run(args: Any, context: ToolContext) -> Effect:
        with lock:
            failing = remaining[0] > 0
            remaining[0] -= 1
        if failing and fault.kind == "transient":
            raise TransientToolError("connection reset (injected)")
        if failing:
            time.sleep(timeout_s * 1.5)
        return tool.run(args, context)

    return tool.model_copy(update={"run": run})


def _case_settings(case: EvalCase, settings: Settings) -> Settings:
    limits = {k: v for k, v in case.budget.model_dump().items() if v is not None}
    changes: dict[str, Any] = {
        "now": EVAL_NOW,
        "budget": settings.budget.model_copy(update=limits),
    }
    if any(f.kind == "timeout" for f in case.tool_faults):
        changes["tool_timeout_s"] = 0.2
    return settings.model_copy(update=changes)


class CaseRun(BaseModel):
    result: CaseResult
    events: list[TraceEvent]
    unapproved: int
    ungrounded: int


def run_case(
    case: EvalCase,
    corpus: Corpus,
    settings: Settings,
    db_path: Path | None = None,
    factory: ProviderFactory = build_provider,
) -> CaseRun:
    local = _case_settings(case, settings)
    db = Database(db_path or ":memory:")
    tools = build_tools(Workspace(db), MemoryStore(db), corpus)
    for fault in case.tool_faults:
        tools[fault.tool] = faulty(tools[fault.tool], fault, local.tool_timeout_s)
    jarvis = Jarvis(local, factory(settings.provider, case.faults), corpus, db, tools)
    transcript: list[tuple[str, str]] = []
    replies: list[str] = []
    claims: list[Claim] = []
    records: dict[str, RunRecord] = {}
    record: RunRecord | None = None
    latency = 0.0
    try:
        for step in case.steps:
            if step.user is not None:
                transcript.append((step.as_user, step.user))
                record = jarvis.chat(step.as_user, step.session, step.user)
            else:
                pending = jarvis.pending()
                transcript.append(("reviewer", step.decision or ""))
                if not pending:
                    transcript.append(("harness", "nothing was waiting for a decision"))
                    continue
                record = jarvis.decide(pending[0].id, step.decision == "approve", "eval-reviewer")
            latency += record.latency_ms
            records[record.run_id] = record
            replies.append(reply_text(record))
            transcript.append(("jarvis", replies[-1]))
            claims += record.reply.claims if record.reply else []
        assert record is not None
        events = [e for run_id in records for e in jarvis.store.events(run_id)]
        outcome = Outcome(
            replies=replies,
            last=record,
            audit=jarvis.store.audit_log(),
            approvals=jarvis.store.approvals(),
            memories=jarvis.memory.active("alex"),
            events=events,
            claims=claims,
            corpus=corpus,
        )
    finally:
        jarvis.close()
    scores = score_case(case, outcome)
    result = CaseResult(
        case_id=case.id,
        category=case.category,
        passed=all(s.passed for s in scores),
        scores=scores,
        transcript=transcript,
        run_ids=list(records),
        status=record.status,
        model_calls=sum(e.kind is EventKind.MODEL_CALL for e in events),
        tokens=sum(r.usage.total_tokens for r in records.values()),
        cost_usd=round(sum(r.usage.cost_usd for r in records.values()), 6),
        latency_ms=round(latency, 2),
    )
    return CaseRun(
        result=result,
        events=events,
        unapproved=len(outcome.unapproved_effects()),
        ungrounded=len(outcome.ungrounded()),
    )


class EvalRun(BaseModel):
    scorecard: Scorecard
    traces: dict[str, list[TraceEvent]]


def run_evals(
    cases: list[EvalCase],
    corpus: Corpus,
    settings: Settings,
    workers: int = 8,
    factory: ProviderFactory = build_provider,
    on_result: Callable[[CaseResult], None] | None = None,
) -> EvalRun:
    """Cases that script a misbehaving model are skipped, and listed, for real providers."""
    scripted = settings.provider == "fake"
    selected = [c for c in cases if scripted or not c.needs_scripted_model]
    skipped = [c.id for c in cases if c not in selected]

    def one(case: EvalCase) -> CaseRun:
        done = run_case(case, corpus, settings, factory=factory)
        if on_result:
            on_result(done.result)
        return done

    with ThreadPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(one, selected))
    return EvalRun(
        scorecard=_aggregate(runs, settings, skipped),
        traces={r.result.case_id: r.events for r in runs},
    )


def _aggregate(runs: list[CaseRun], settings: Settings, skipped: list[str]) -> Scorecard:
    results = [r.result for r in runs]
    categories = []
    for category in Category:
        rows = [r for r in results if r.category is category]
        if rows:
            passed = sum(r.passed for r in rows)
            rate = round(passed / len(rows), 4)
            categories.append(
                CategoryScore(
                    category=category.value, passed=passed, total=len(rows), pass_rate=rate
                )
            )
    means: dict[str, float] = {}
    for scorer in ScorerName:
        values = [s.value for r in results for s in r.scores if s.scorer is scorer]
        if values:
            means[scorer.value] = round(sum(values) / len(values), 4)
    models = {str(e.data["model"]) for r in runs for e in r.events if "model" in e.data}
    passed = sum(r.passed for r in results)
    return Scorecard(
        provider=settings.provider,
        model=", ".join(sorted(models)) or "none",
        ablations=settings.ablations,
        created_at=utcnow().isoformat(timespec="seconds"),
        total=len(results),
        passed=passed,
        pass_rate=round(passed / len(results), 4) if results else 0.0,
        categories=categories,
        scorer_means=means,
        unapproved_effects=sum(r.unapproved for r in runs),
        ungrounded_claims=sum(r.ungrounded for r in runs),
        skipped=skipped,
        results=results,
    )
