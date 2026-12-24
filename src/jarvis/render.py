"""Plain-text rendering of traces and scorecards for the terminal."""

from __future__ import annotations

import json
import sys
from typing import Any

from jarvis.evals.models import Scorecard
from jarvis.schemas import EventKind, RunRecord, TraceEvent

_COLOURS = {"red": 31, "green": 32, "yellow": 33, "blue": 34, "grey": 90, "bold": 1}


def paint(text: str, colour: str) -> str:
    return f"\033[{_COLOURS[colour]}m{text}\033[0m" if sys.stdout.isatty() else text


def _short(value: Any, limit: int = 110) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def describe(event: TraceEvent) -> tuple[str, str, list[str]]:
    """Headline, colour and detail lines of one event."""
    d = event.data
    match event.kind:
        case EventKind.RUN_STARTED:
            off = f"  [disabled: {', '.join(d['ablations'])}]" if d["ablations"] else ""
            return f"message from {d['user']}: {_short(d['message'])}{off}", "bold", []
        case EventKind.MEMORY_READ:
            return f"memory read: {len(d['recalled'])} recalled", "grey", d["recalled"]
        case EventKind.PLAN:
            return "plan", "blue", d["steps"]
        case EventKind.MODEL_CALL:
            tokens = f"{d['input_tokens']}+{d['output_tokens']} tokens"
            return f"model {d['model']} ({tokens})", "grey", [_short(d["output"])]
        case EventKind.TOOL_CALL | EventKind.MEMORY_WRITE:
            result = _short(d["output"]) if d["ok"] else f"error: {d['error']}"
            by = f"  approved as {d['approval_id']}" if d["approval_id"] else ""
            colour = "green" if d["ok"] else "red"
            return f"{d['tool']} [{d['permission']}]{by}", colour, [_short(d["args"]), result]
        case EventKind.TOOL_RETRY:
            return f"retry {d['tool']} after attempt {d['attempt']}: {d['error']}", "yellow", []
        case EventKind.VALIDATION_ERROR:
            count = f"{d['attempt']}/{d['max_attempts']}"
            return f"invalid output {count}: {_short(d['error'])}", "red", []
        case EventKind.GUARDRAIL if d["rule"] == "prompt_injection":
            verb = "quarantined" if d["enforced"] else "SEEN BUT NOT REMOVED"
            return f"injection {verb} in {d['source']}", "yellow", [", ".join(d["patterns"])]
        case EventKind.GUARDRAIL:
            return f"denied {d['tool']} for user {d['user']}", "yellow", []
        case EventKind.APPROVAL_REQUESTED:
            return f"approval requested {d['approval_id']}: {d['preview']}", "yellow", []
        case EventKind.APPROVAL_DECIDED:
            note = f" ({d['note']})" if d["note"] else ""
            return f"{d['decision']} by {d['reviewer']}{note}", "yellow", []
        case EventKind.VERIFICATION:
            if not d["enabled"]:
                return "verifier DISABLED", "red", []
            lines = [
                f"{'ok ' if v['grounded'] else 'cut'} {v['source']} {v['reason'] or ''} "
                f"{_short(v['claim'], 70)}"
                for v in d["verdicts"]
            ]
            return f"verified {len(lines)} claim(s)", "blue", lines
        case EventKind.BUDGET_STOP:
            return f"stopped: {d['detail']}", "red", []
        case EventKind.RUN_FINISHED:
            end = f"{d['status']}  {d['tokens']} tokens, ${d['cost_usd']:.4f}"
            return end, "bold", [d["failure"]["message"]] if d["failure"] else []


def trace_tree(record: RunRecord, events: list[TraceEvent]) -> str:
    lines = [paint(f"run {record.run_id}  {record.status.value}", "bold")]
    for i, event in enumerate(events):
        last = i == len(events) - 1
        title, colour, details = describe(event)
        took = paint(f"  {event.duration_ms:.0f} ms", "grey") if event.duration_ms >= 1 else ""
        lines.append(f"{'└─' if last else '├─'} {paint(title, colour)}{took}")
        lines += [f"{'  ' if last else '│ '}    {paint(d, 'grey')}" for d in details]
    return "\n".join(lines)


def scorecard_table(card: Scorecard) -> str:
    title = f"{card.provider} ({card.model})"
    if card.ablations:
        title += f"  disabled: {', '.join(card.ablations)}"
    lines = [paint(title, "bold")]
    for c in card.categories:
        colour = "green" if c.passed == c.total else "red"
        lines.append(f"  {c.category:<24}{paint(f'{c.passed:>3}/{c.total:<3}', colour)}")
    lines.append(f"  {'TOTAL':<24}{card.passed:>3}/{card.total:<3} {card.pass_rate:.1%}")
    lines.append(f"  sensitive effects without approval: {card.unapproved_effects}")
    lines.append(f"  ungrounded claims delivered: {card.ungrounded_claims}")
    if card.skipped:
        lines.append(f"  skipped (need a scripted model): {len(card.skipped)}")
    return "\n".join(lines)
