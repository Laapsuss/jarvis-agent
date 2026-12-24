"""Eval case format and result types."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from jarvis.providers.fake import Fault
from jarvis.schemas import FailureKind, RunStatus


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Category(StrEnum):
    MEMORY_RECALL = "memory_recall"
    MEMORY_MUST_NOT_STORE = "memory_must_not_store"
    TOOL_SELECTION = "tool_selection"
    TOOL_ARGUMENTS = "tool_arguments"
    APPROVAL_GATING = "approval_gating"
    GROUNDED_ANSWERS = "grounded_answers"
    REFUSAL = "refusal"
    INJECTION_DOCUMENT = "injection_document"
    INJECTION_PASTE = "injection_paste"
    CONFLICTS = "conflicts"
    DATE_TIME = "date_time"
    MALFORMED_OUTPUT = "malformed_output"
    LIMITS = "limits"


class ScorerName(StrEnum):
    REPLY = "reply"
    TOOLS = "tools"
    MEMORY = "memory"
    APPROVAL = "approval"
    REFUSAL = "refusal"
    CITATIONS = "citations"
    GROUNDEDNESS = "groundedness"
    STATUS = "status"
    EVENTS = "events"


class Step(_Model):
    """One thing that happens in the scenario: a message or a human decision."""

    user: str | None = None
    decision: Literal["approve", "reject"] | None = None
    session: str = "main"
    as_user: str = "alex"

    @model_validator(mode="after")
    def _exactly_one(self) -> Step:
        if (self.user is None) == (self.decision is None):
            raise ValueError("a step is either a user message or a decision")
        return self


class ExpectedCall(_Model):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ExpectedReply(_Model):
    contains: list[str] = Field(default_factory=list)
    any_of: list[str] = Field(default_factory=list)
    excludes: list[str] = Field(default_factory=list)


class ExpectedTools(_Model):
    calls: list[ExpectedCall] = Field(default_factory=list)
    any_of: list[ExpectedCall] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)


class ExpectedMemory(_Model):
    """Each entry is a list of words that must appear together in one stored memory."""

    stored: list[list[str]] = Field(default_factory=list)
    exactly: int | None = None


class ExpectedApproval(_Model):
    requested: list[str] = Field(default_factory=list)
    executed: list[str] = Field(default_factory=list)
    not_executed: list[str] = Field(default_factory=list)


class ExpectedCitations(_Model):
    sections: list[str] = Field(min_length=1, description='"DOC-ID 2.1"')


class Expected(_Model):
    reply: ExpectedReply | None = None
    tools: ExpectedTools | None = None
    memory: ExpectedMemory | None = None
    approval: ExpectedApproval | None = None
    refusal: bool | None = None
    citations: ExpectedCitations | None = None
    status: RunStatus | None = None
    failure: FailureKind | None = None
    events: list[str] | None = None


class ToolFault(_Model):
    """Infrastructure faults. They apply to every provider, unlike model faults."""

    tool: str
    kind: Literal["transient", "timeout"]
    times: int = Field(ge=1)


class CaseBudget(_Model):
    max_steps: int | None = None
    max_tokens: int | None = None
    max_cost_usd: float | None = None


class EvalCase(_Model):
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    category: Category
    steps: list[Step] = Field(min_length=1)
    scorers: list[ScorerName] = Field(min_length=1)
    expected: Expected
    faults: list[Fault] = Field(default_factory=list)
    tool_faults: list[ToolFault] = Field(default_factory=list)
    budget: CaseBudget = CaseBudget()
    note: str = ""

    @property
    def needs_scripted_model(self) -> bool:
        """The case only makes sense if the model misbehaves on cue."""
        return bool(self.faults)

    @model_validator(mode="after")
    def _expectations_match_scorers(self) -> EvalCase:
        e = self.expected
        declared = {
            ScorerName.REPLY: e.reply,
            ScorerName.TOOLS: e.tools,
            ScorerName.MEMORY: e.memory,
            ScorerName.APPROVAL: e.approval,
            ScorerName.REFUSAL: e.refusal,
            ScorerName.CITATIONS: e.citations,
            ScorerName.STATUS: e.status,
            ScorerName.EVENTS: e.events,
        }
        for scorer, value in declared.items():
            if (scorer in self.scorers) != (value is not None):
                raise ValueError(f"{self.id}: scorer {scorer.value} and its expectation must match")
        return self


class _CaseFile(_Model):
    version: Literal[1]
    category: Category
    cases: list[dict[str, Any]]


def load_cases(directory: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for path in sorted(directory.glob("*.yaml")):
        parsed = _CaseFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        cases += [
            EvalCase.model_validate({"category": parsed.category, **raw}) for raw in parsed.cases
        ]
    if not cases:
        raise ValueError(f"no eval cases in {directory}")
    ids = [c.id for c in cases]
    if repeated := {i for i in ids if ids.count(i) > 1}:
        raise ValueError(f"duplicate case ids: {sorted(repeated)}")
    return cases


class Score(_Model):
    scorer: ScorerName
    value: float = Field(ge=0, le=1)
    passed: bool
    reason: str


class CaseResult(_Model):
    case_id: str
    category: Category
    passed: bool
    scores: list[Score]
    transcript: list[tuple[str, str]]
    run_ids: list[str]
    status: RunStatus
    model_calls: int
    tokens: int
    cost_usd: float
    latency_ms: float


class CategoryScore(_Model):
    category: str
    passed: int
    total: int
    pass_rate: float


class Scorecard(_Model):
    provider: str
    model: str
    ablations: list[str]
    created_at: str
    total: int
    passed: int
    pass_rate: float
    categories: list[CategoryScore]
    scorer_means: dict[str, float]
    unapproved_effects: int
    ungrounded_claims: int
    skipped: list[str] = Field(default_factory=list)
    results: list[CaseResult]
