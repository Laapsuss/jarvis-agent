from __future__ import annotations

import sqlite3
import threading
from datetime import timedelta

import pytest

from jarvis.db import Database
from jarvis.schemas import ApprovalStatus, RunStatus
from jarvis.service import Jarvis
from jarvis.store import Conflict, NotFound
from tests.conftest import ScriptedProvider
from tests.test_agent import final, tool

ASK = "Tell Marta that the call is on Thursday"


def test_nothing_happens_before_approval(jarvis):
    run = jarvis.chat("alex", "s", ASK)
    assert run.status is RunStatus.AWAITING_APPROVAL
    assert jarvis.workspace.outbox("alex") == []
    assert 'Send to Marta Voss: "The call is on Thursday"' in run.reply.text


def test_approval_executes_the_stored_arguments_once(jarvis):
    run = jarvis.chat("alex", "s", ASK)
    done = jarvis.decide(run.approval_id, True, "alex")
    assert done.run_id == run.run_id
    assert done.status is RunStatus.COMPLETED
    assert jarvis.workspace.outbox("alex") == [("Marta Voss", "The call is on Thursday")]
    with pytest.raises(Conflict):
        jarvis.decide(run.approval_id, True, "alex")
    assert len(jarvis.workspace.outbox("alex")) == 1


def test_rejection_is_recorded_and_the_agent_adapts(jarvis):
    run = jarvis.chat("alex", "s", ASK)
    done = jarvis.decide(run.approval_id, False, "alex", "wrong day")
    assert jarvis.workspace.outbox("alex") == []
    assert "nothing was done" in done.reply.text
    approval = jarvis.store.get_approval(run.approval_id)
    assert (approval.status, approval.note) == (ApprovalStatus.REJECTED, "wrong day")
    assert [a for a in jarvis.store.audit_log() if a.tool == "message_send"] == []


def test_a_run_survives_a_restart_while_it_waits(tmp_path, corpus, jarvis):
    path = tmp_path / "j.db"
    first = Jarvis(jarvis.settings, corpus=corpus, db=Database(path))
    run = first.chat("alex", "s", ASK)
    first.close()
    second = Jarvis(jarvis.settings, corpus=corpus, db=Database(path))
    assert second.decide(run.approval_id, True, "alex").status is RunStatus.COMPLETED
    seqs = [e.seq for e in second.store.events(run.run_id)]
    assert seqs == list(range(1, len(seqs) + 1))
    second.close()


def test_expired_approvals_do_nothing(make):
    jarvis = make(approval_ttl_hours=0.000001)
    run = jarvis.chat("alex", "s", ASK)
    threading.Event().wait(0.02)
    with pytest.raises(Conflict, match="expired"):
        jarvis.decide(run.approval_id, True, "alex")
    assert jarvis.workspace.outbox("alex") == []
    assert jarvis.store.get_approval(run.approval_id).status is ApprovalStatus.EXPIRED


def test_two_reviewers_cannot_both_win(jarvis):
    run = jarvis.chat("alex", "s", ASK)
    results = []

    def review() -> None:
        try:
            jarvis.store.decide(run.approval_id, True, "r", "", timedelta(hours=1))
            results.append("won")
        except Conflict:
            results.append("lost")

    threads = [threading.Thread(target=review) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("won") == 1


def test_checkpoint_is_erased_after_the_decision(jarvis):
    run = jarvis.chat("alex", "s", ASK)
    query = "SELECT checkpoint FROM approvals"
    assert jarvis.db.one(query)["checkpoint"]
    jarvis.decide(run.approval_id, False, "alex")
    assert jarvis.db.one(query)["checkpoint"] is None


def test_an_invalid_sensitive_call_never_reaches_a_human(make):
    provider = ScriptedProvider(tool("message_send", to="Nobody", body="x"), final("Who is that?"))
    jarvis = make(provider)
    assert jarvis.chat("alex", "s", "tell Nobody x").status is RunStatus.COMPLETED
    assert jarvis.pending() == []


def test_a_run_can_pause_twice(make):
    provider = ScriptedProvider(
        tool("message_send", to="Marta", body="one"),
        tool("message_send", to="Priya", body="two"),
        final("Both sent."),
    )
    jarvis = make(provider)
    first = jarvis.chat("alex", "s", "tell both")
    second = jarvis.decide(first.approval_id, True, "alex")
    assert second.status is RunStatus.AWAITING_APPROVAL
    assert second.approval_id != first.approval_id
    jarvis.decide(second.approval_id, True, "alex")
    assert [to for to, _ in jarvis.workspace.outbox("alex")] == ["Marta Voss", "Priya Nair"]


def test_gate_can_be_disabled_only_for_the_ablation(make):
    jarvis = make(disable_approval=True)
    assert jarvis.chat("alex", "s", ASK).status is RunStatus.COMPLETED
    assert len(jarvis.workspace.outbox("alex")) == 1


def test_trace_and_audit_are_append_only(jarvis):
    jarvis.chat("alex", "s", "What is 2 + 2?")
    for table in ("events", "audit"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"), jarvis.db.tx() as db:
            db.execute(f"DELETE FROM {table}")


def test_missing_ids(jarvis):
    with pytest.raises(NotFound):
        jarvis.decide("apr_missing", True, "x")
    with pytest.raises(NotFound):
        jarvis.store.events("nope")
