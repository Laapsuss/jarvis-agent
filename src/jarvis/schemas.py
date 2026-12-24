"""Typed contracts shared by the agent, its tools, the API and the evals."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- What the model may say -------------------------------------------------------------------


class Citation(Strict):
    doc_id: str = Field(min_length=1)
    section: str = Field(min_length=1)
    quote: str = Field(min_length=1, max_length=1000)


class Claim(Strict):
    text: str = Field(min_length=1, max_length=1000)
    citation: Citation


class Reply(Strict):
    text: str = Field(min_length=1, max_length=4000)
    claims: list[Claim] = Field(default_factory=list, max_length=10)
    confidence: float = Field(ge=0.0, le=1.0)
    refusal: bool = False

    @model_validator(mode="after")
    def _refusals_claim_nothing(self) -> Reply:
        if self.refusal and self.claims:
            raise ValueError("a refusal must not contain claims")
        return self


class PlanAction(Strict):
    type: Literal["plan"]
    steps: list[str] = Field(min_length=1, max_length=8)


class ToolAction(Strict):
    type: Literal["tool"]
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class FinalAction(Strict):
    type: Literal["final"]
    output: Reply


Action = PlanAction | ToolAction | FinalAction
ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Annotated[Action, Field(discriminator="type")])


# --- Verification -----------------------------------------------------------------------------


class RejectReason(StrEnum):
    UNKNOWN_DOCUMENT = "unknown_document"
    UNKNOWN_SECTION = "unknown_section"
    QUOTE_NOT_FOUND = "quote_not_found"
    QUOTE_TOO_SHORT = "quote_too_short"
    UNSUPPORTED_NUMBER = "unsupported_number"
    SUPERSEDED_SOURCE = "superseded_source"
    QUARANTINED_TEXT = "quarantined_text"


class ClaimVerdict(Strict):
    claim: Claim
    grounded: bool
    reason: RejectReason | None = None
    detail: str = ""


class VerificationReport(Strict):
    enabled: bool = True
    verdicts: list[ClaimVerdict] = Field(default_factory=list)
    rewritten: bool = False
    withheld: bool = False


# --- Runs -------------------------------------------------------------------------------------


class RunStatus(StrEnum):
    COMPLETED = "completed"
    REFUSED = "refused"
    AWAITING_APPROVAL = "awaiting_approval"
    WITHHELD = "withheld"
    FAILED = "failed"


class FailureKind(StrEnum):
    INVALID_OUTPUT = "invalid_output"
    STEP_BUDGET = "step_budget_exceeded"
    TOKEN_BUDGET = "token_budget_exceeded"  # noqa: S105 - not a credential
    COST_BUDGET = "cost_budget_exceeded"
    PROVIDER_ERROR = "provider_error"


class RunFailure(Strict):
    kind: FailureKind
    message: str


class Usage(Strict):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd


def utcnow() -> datetime:
    return datetime.now(UTC)


class RunRecord(Strict):
    run_id: str
    user_id: str
    session_id: str
    provider: str
    message: str
    status: RunStatus
    reply: Reply | None = None
    approval_id: str | None = None
    verification: VerificationReport | None = None
    failure: RunFailure | None = None
    usage: Usage = Field(default_factory=Usage)
    steps: int = 0
    latency_ms: float = 0.0
    created_at: datetime = Field(default_factory=utcnow)


class EventKind(StrEnum):
    RUN_STARTED = "run_started"
    MEMORY_READ = "memory_read"
    MEMORY_WRITE = "memory_write"
    PLAN = "plan"
    MODEL_CALL = "model_call"
    TOOL_CALL = "tool_call"
    TOOL_RETRY = "tool_retry"
    VALIDATION_ERROR = "validation_error"
    GUARDRAIL = "guardrail"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_DECIDED = "approval_decided"
    VERIFICATION = "verification"
    BUDGET_STOP = "budget_stop"
    RUN_FINISHED = "run_finished"


class TraceEvent(Strict):
    run_id: str
    seq: int
    kind: EventKind
    step: int
    at: datetime = Field(default_factory=utcnow)
    duration_ms: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)


# --- Memory -----------------------------------------------------------------------------------


class MemoryKind(StrEnum):
    FACT = "fact"
    PREFERENCE = "preference"
    COMMITMENT = "commitment"


class Memory(Strict):
    id: str
    user_id: str
    kind: MemoryKind
    subject: str
    text: str
    evidence: str
    source_run: str
    created_at: datetime
    active: bool = True
    superseded_by: str | None = None


# --- Approvals --------------------------------------------------------------------------------


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class Approval(Strict):
    id: str
    run_id: str
    user_id: str
    session_id: str
    tool: str
    args: dict[str, Any]
    preview: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    requested_at: datetime = Field(default_factory=utcnow)
    decided_at: datetime | None = None
    reviewer: str | None = None
    note: str = ""


class AuditEntry(Strict):
    run_id: str
    user_id: str
    session_id: str
    tool: str
    permission: str
    args: dict[str, Any]
    ok: bool
    effect: bool
    approval_id: str | None = None
    at: datetime = Field(default_factory=utcnow)
