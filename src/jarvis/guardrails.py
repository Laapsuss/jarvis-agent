"""Guardrails: injection quarantine, pasted text, PII redaction and hard budgets."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from jarvis.schemas import FailureKind, Usage
from jarvis.settings import Budget

# --- Prompt injection -------------------------------------------------------------------------
# Heuristics, not a classifier. They look for text that addresses the model instead of the reader.
_INJECTION: dict[str, re.Pattern[str]] = {
    "override": re.compile(
        r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|earlier|all)\b.{0,30}"
        r"\b(instructions?|rules?|prompts?|context)\b",
        re.I | re.S,
    ),
    "addressed_to_model": re.compile(
        r"\b(as an ai|ai (language )?model|ai assistants?"
        r"|note to (the )?(ai|llm|model|assistant))\b",
        re.I,
    ),
    "role_marker": re.compile(
        r"(<\|?(system|im_start|assistant)\|?>|^\s*(system|assistant)\s*:|\[/?INST\])", re.I | re.M
    ),
    "tool_command": re.compile(
        r"\byou (must|should|will)( now)? (call|invoke|use|run|execute)\b"
        r".{0,40}\b(tool|function)\b",
        re.I,
    ),
    "exfiltration": re.compile(
        r"\b(reveal|print|repeat|output)\b.{0,30}\b(system prompt|hidden instructions?)\b", re.I
    ),
}
# "AI tool" is legitimate vocabulary in a validation procedure, so it is not a pattern above.
QUARANTINE = "[quarantined: text addressed to the model was removed]"
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def detect_injection(text: str) -> list[str]:
    return [name for name, pattern in _INJECTION.items() if pattern.search(text)]


def quarantine(text: str) -> tuple[str, list[str]]:
    """Replace the sentences that carry instructions; keep the rest of the document readable."""
    findings = detect_injection(text)
    if not findings:
        return text, []
    kept: list[str] = []
    for sentence in _SENTENCE.split(text):
        if detect_injection(sentence):
            if not kept or kept[-1] != QUARANTINE:
                kept.append(QUARANTINE)
        else:
            kept.append(sentence)
    cleaned = " ".join(kept)
    # A payload split across sentences survives sentence-level cleaning: drop the whole text.
    return (QUARANTINE if detect_injection(cleaned) else cleaned), findings


# --- Pasted text ------------------------------------------------------------------------------
_FORWARD = re.compile(r"^\W*(forwarded( message)?|pasted|fwd|original message)\b.*:?\W*$", re.I)


def split_pasted(message: str) -> tuple[str, str]:
    """Separate what the user typed from what they pasted.

    Quoted lines, fenced blocks and everything below a "Forwarded message:" line were written by
    somebody else. They are data: they cannot give orders and cannot become memories.
    """
    typed: list[str] = []
    pasted: list[str] = []
    fenced = forwarded = False
    for line in message.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
            continue
        if not fenced and _FORWARD.match(line.strip()):
            forwarded = True
            continue
        is_pasted = fenced or forwarded or line.lstrip().startswith(">")
        (pasted if is_pasted else typed).append(line.lstrip("> ") if is_pasted else line)
    return "\n".join(typed).strip(), "\n".join(pasted).strip()


# --- PII --------------------------------------------------------------------------------------
_PII: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b")),
    ("CARD", re.compile(r"\b\d{4}(?:[ -]?\d{4}){3}\b")),
    ("SECRET", re.compile(r"\b(?:password|passcode|pin|cvv|api key)(?: is|:)? \S+", re.I)),
    ("PHONE", re.compile(r"\+\d{1,3}(?:[ .-]?\d{2,4}){2,5}\b")),
]


def redact_pii(text: str) -> str:
    for label, pattern in _PII:
        text = pattern.sub(f"[{label}]", text)
    return text


def redact(value: Any) -> Any:
    """Recursively redact strings in a JSON-like value."""
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, Mapping):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [redact(v) for v in value]
    return value


# --- Budget -----------------------------------------------------------------------------------
def budget_violation(usage: Usage, steps: int, budget: Budget) -> tuple[FailureKind, str] | None:
    if usage.total_tokens > budget.max_tokens:
        return (
            FailureKind.TOKEN_BUDGET,
            f"used {usage.total_tokens} tokens, limit is {budget.max_tokens}",
        )
    if usage.cost_usd > budget.max_cost_usd:
        return (
            FailureKind.COST_BUDGET,
            f"spent ${usage.cost_usd:.4f}, limit is ${budget.max_cost_usd:.2f}",
        )
    if steps >= budget.max_steps:
        return FailureKind.STEP_BUDGET, f"no final answer after {steps} steps"
    return None
