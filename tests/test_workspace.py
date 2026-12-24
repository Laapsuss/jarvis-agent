from __future__ import annotations

from datetime import date, datetime

import pytest

from jarvis.providers.fake import parse_date, parse_minutes, parse_time
from jarvis.tools import ToolContext, ToolError, parse_args

NOW = datetime(2027, 3, 10, 9)


@pytest.fixture
def call(jarvis):
    context = ToolContext("alex", "run", NOW, [], True)

    def run(name, **args):
        tool = jarvis.tools[name]
        return tool.run(parse_args(tool, args), context)

    return run


def test_overlap_is_exclusive_of_the_edges(call):
    clash = call("calendar_create", title="x", start="2027-03-11T10:59", minutes=30)
    assert [e.title for e in clash.conflicts] == ["Budget review"]
    assert not clash.effect
    assert call("calendar_create", title="x", start="2027-03-11T11:00", minutes=30).effect


def test_free_slots_skip_busy_time_and_stay_in_the_day(jarvis, call):
    slots = call("calendar_create", title="x", start="2027-03-11T10:00", minutes=240).free_slots
    assert slots == [datetime(2027, 3, 11, 11)]  # only 11:00 to 15:00 is free for four hours
    slots = call("calendar_create", title="x", start="2027-03-11T14:45", minutes=60).free_slots
    assert slots == [
        datetime(2027, 3, 11, 15, 45),
        datetime(2027, 3, 11, 16, 15),
        datetime(2027, 3, 11, 16, 45),
    ]


@pytest.mark.parametrize(
    ("name", "args", "error"),
    [
        ("calendar_create", {"title": "x", "start": "2027-03-01T10:00"}, "in the past"),
        ("calendar_create", {"title": "x", "start": "soon"}, "invalid arguments"),
        ("calendar_cancel", {"event_id": "evt_x"}, "no event"),
        ("task_create", {"title": "x", "due": "2020-01-01"}, "in the past"),
        ("task_delete", {"task_id": "nope"}, "no task"),
        ("message_send", {"to": "Ana", "body": "x"}, "not a unique contact"),
        ("calculator", {"expression": "a + b"}, "unsupported"),
        ("tasks_list", {"nope": 1}, "invalid arguments"),
        (
            "memory_save",
            {"kind": "fact", "subject": "xx", "text": "abc", "evidence": "abc"},
            "rejected",
        ),
    ],
)
def test_tool_errors_are_readable(call, name, args, error):
    with pytest.raises(ToolError, match=error):
        call(name, **args)


def test_ids_of_another_user_do_not_work(jarvis):
    task = jarvis.workspace.add_task("guest", "secret", None)
    assert jarvis.workspace.task("alex", task.id) is None
    assert not jarvis.workspace.remove_task("alex", task.id)


def test_tasks_and_notes(call):
    assert [t.id for t in call("tasks_list", overdue_only=True).tasks] == ["tsk_invoice"]
    assert call("task_complete", task_id="tsk_invoice").effect
    assert call("tasks_list", overdue_only=True).tasks == []
    call("note_create", text="The boat is blue")
    assert call("notes_search", query="boat").notes[0].text == "The boat is blue"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("tomorrow", date(2027, 3, 11)),
        ("day after tomorrow", date(2027, 3, 12)),
        ("on Wednesday", date(2027, 3, 17)),
        ("next Monday", date(2027, 3, 15)),
        ("in 3 days", date(2027, 3, 13)),
        ("in two weeks", date(2027, 3, 24)),
        ("January 5", date(2028, 1, 5)),
        ("5 of April", date(2027, 4, 5)),
        ("2027-06-01", date(2027, 6, 1)),
        ("someday", None),
    ],
)
def test_fake_model_dates(text, expected):
    assert parse_date(text, NOW) == expected


def test_fake_model_times():
    assert [parse_time(t) for t in ("at 9:30", "3 pm", "12 am", "noon", "later")] == [
        (9, 30),
        (15, 0),
        (0, 0),
        (12, 0),
        None,
    ]
    assert [
        parse_minutes(t)
        for t in ("for 2 hours", "for 45 minutes", "for an hour", "half an hour", "")
    ] == [
        120,
        45,
        60,
        30,
        30,
    ]
