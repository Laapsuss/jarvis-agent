from __future__ import annotations

import json
from typing import Any

import pytest

from jarvis.providers import ProviderError
from jarvis.schemas import EventKind, FailureKind, RunStatus
from jarvis.service import UnknownUser, reply_text
from jarvis.tools import Effect, TransientToolError
from tests.conftest import ScriptedProvider


def final(text: str, **extra: Any) -> str:
    output = {"text": text, "claims": [], "confidence": 0.9, "refusal": False, **extra}
    return json.dumps({"type": "final", "output": output})


def tool(name: str, **args: Any) -> str:
    return json.dumps({"type": "tool", "name": name, "args": args})


def kinds(jarvis: Any, run_id: str) -> list[EventKind]:
    return [e.kind for e in jarvis.store.events(run_id)]


def test_plan_tool_answer(make):
    provider = ScriptedProvider(
        '{"type":"plan","steps":["add"]}',
        tool("calculator", expression="2 + 3"),
        final("It is 5."),
    )
    jarvis = make(provider)
    run = jarvis.chat("alex", "s", "add 2 and 3")
    assert run.status is RunStatus.COMPLETED
    assert run.steps == 3
    assert run.usage.total_tokens == 45
    assert kinds(jarvis, run.run_id) == [
        EventKind.RUN_STARTED,
        EventKind.MEMORY_READ,
        EventKind.MODEL_CALL,
        EventKind.PLAN,
        EventKind.MODEL_CALL,
        EventKind.TOOL_CALL,
        EventKind.MODEL_CALL,
        EventKind.VERIFICATION,
        EventKind.RUN_FINISHED,
    ]


def test_validation_error_is_fed_back(make):
    provider = ScriptedProvider("not json", final("ok"))
    run = make(provider).chat("alex", "s", "hello")
    assert run.status is RunStatus.COMPLETED
    feedback = provider.seen[1][-1].content
    assert feedback.startswith("VALIDATION ERROR (attempt 1 of 3)")
    assert "no JSON object found" in feedback


def test_three_invalid_outputs_are_a_typed_failure_the_user_sees(make):
    provider = ScriptedProvider("a", "b", "c", final("never reached"))
    run = make(provider).chat("alex", "s", "hello")
    assert run.failure.kind is FailureKind.INVALID_OUTPUT
    assert len(provider.outputs) == 1
    assert "could not complete" in reply_text(run)
    assert run.run_id in reply_text(run)


@pytest.mark.parametrize(
    "claim",
    ["I've sent it to Marta.", "I have booked the room.", "It has been cancelled.", "I saved it."],
)
def test_phantom_actions_are_rejected(make, claim):
    provider = ScriptedProvider(final(claim), final("Nothing was done."))
    run = make(provider).chat("alex", "s", "do it")
    assert run.reply.text == "Nothing was done."
    assert "no tool call did that" in provider.seen[1][-1].content


def test_an_action_of_an_earlier_turn_may_be_mentioned(make):
    provider = ScriptedProvider(
        tool("task_create", title="x"),
        tool("calendar_create", title="call", start="2027-03-12T15:00"),
        final("I've booked it."),
        final("Yes, I've booked it already."),
    )
    jarvis = make(provider)
    jarvis.chat("alex", "s", "book it")
    assert jarvis.chat("alex", "s", "did you?").status is RunStatus.COMPLETED


def test_document_answers_must_cite_or_refuse(make):
    provider = ScriptedProvider(
        tool("documents_search", query="hotel"),
        final("Hotels are free."),
        final("I do not know.", refusal=True),
    )
    run = make(provider).chat("alex", "s", "hotels?")
    assert run.status is RunStatus.REFUSED
    assert "cite them in claims, or refuse" in provider.seen[2][-1].content


def test_unknown_tool_is_denied_and_recovered(make):
    provider = ScriptedProvider(tool("shell", cmd="ls"), final("I cannot do that."))
    jarvis = make(provider)
    run = jarvis.chat("alex", "s", "ls")
    assert EventKind.GUARDRAIL in kinds(jarvis, run.run_id)
    assert provider.seen[1][-1].content.startswith("TOOL DENIED shell")


def test_guest_prompt_lists_only_allowed_tools(make):
    provider = ScriptedProvider(final("hi"))
    make(provider).chat("guest", "s", "hello")
    system = provider.seen[0][0].content
    assert "calendar_list" in system
    assert "message_send" not in system


@pytest.mark.parametrize(
    ("limits", "kind"),
    [
        ({"max_steps": 2}, FailureKind.STEP_BUDGET),
        ({"max_tokens": 20}, FailureKind.TOKEN_BUDGET),
        ({"max_cost_usd": 0.0015}, FailureKind.COST_BUDGET),
    ],
)
def test_budgets_stop_the_run(make, limits, kind):
    calls = [tool("calculator", expression=f"{i} + 1") for i in range(9)]
    run = make(ScriptedProvider(*calls), budget=limits).chat("alex", "s", "loop")
    assert run.failure.kind is kind


def test_a_call_that_breaks_the_budget_does_not_act(make):
    provider = ScriptedProvider(tool("task_create", title="late"))
    jarvis = make(provider, budget={"max_tokens": 5})
    jarvis.chat("alex", "s", "add")
    assert "late" not in [t.title for t in jarvis.workspace.tasks("alex")]


def test_provider_errors_are_typed(make):
    class Broken:
        name = "broken"

        def complete(self, messages):
            raise ProviderError("connection refused")

    run = make(Broken()).chat("alex", "s", "hello")
    assert run.failure.kind is FailureKind.PROVIDER_ERROR


def test_writes_that_time_out_are_not_repeated(make, corpus):
    import time

    calls = []

    def slow(args, context):
        calls.append(1)
        time.sleep(0.1)
        return Effect(effect=True)

    provider = ScriptedProvider(tool("task_create", title="x"), final("Unclear, please check."))
    base = make(ScriptedProvider())
    tools = {
        **base.tools,
        "task_create": base.tools["task_create"].model_copy(update={"run": slow}),
    }
    jarvis = make(provider, tools=tools, tool_timeout_s=0.02)
    jarvis.chat("alex", "s", "add x")
    assert len(calls) == 1
    assert "may or may not have happened" in provider.seen[1][-1].content


def test_transient_failures_are_retried_then_reported(make):
    def down(args, context):
        raise TransientToolError("connection reset")

    base = make(ScriptedProvider())
    tools = {**base.tools, "tasks_list": base.tools["tasks_list"].model_copy(update={"run": down})}
    provider = ScriptedProvider(tool("tasks_list"), final("Tasks are unavailable."))
    jarvis = make(provider, tools=tools)
    run = jarvis.chat("alex", "s", "tasks")
    assert kinds(jarvis, run.run_id).count(EventKind.TOOL_RETRY) == 2
    assert "connection reset" in provider.seen[1][-1].content


def test_old_turns_are_compacted_from_stored_facts(make):
    provider = ScriptedProvider(
        tool("task_create", title="Buy ink"), *[final(f"reply {i}") for i in range(4)]
    )
    jarvis = make(provider, history_turns=1)
    for text in ("add buy ink", "second", "third", "fourth"):
        jarvis.chat("alex", "s", text)
    prompt = provider.seen[-1][1].content
    assert "The user said: add buy ink; second" in prompt
    assert "task_create" in prompt
    assert "reply 0" not in prompt


def test_unknown_user(jarvis):
    with pytest.raises(UnknownUser):
        jarvis.chat("nobody", "s", "hi")


def test_logs_are_redacted_but_the_model_sees_the_message(make):
    provider = ScriptedProvider(final("ok"))
    jarvis = make(provider)
    text = "write to ana@example.com, my password is tulip-99"
    run = jarvis.chat("alex", "s", text)
    logged = run.model_dump_json() + "".join(
        e.model_dump_json() for e in jarvis.store.events(run.run_id)
    )
    assert "ana@example.com" not in logged
    assert "tulip-99" not in logged
    assert "ana@example.com" in provider.seen[0][1].content
