"""Build the public page. Every figure and trace on it comes from runs made by this script.

    uv run python site/build.py [output folder]

The Hermes sample is the exception: it needs a local model, so its committed scorecard is used.
"""

from __future__ import annotations

import shutil
import sys
from html import escape
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory

from jarvis.corpus import Corpus
from jarvis.db import Database
from jarvis.evals.models import CaseResult, Scorecard, load_cases
from jarvis.evals.report import write_report
from jarvis.evals.runner import EVAL_NOW, run_evals
from jarvis.render import describe
from jarvis.schemas import EventKind, TraceEvent
from jarvis.service import Jarvis, reply_text
from jarvis.settings import Settings

HERE = Path(__file__).parent
ROOT = HERE.parent
HERMES = ROOT / "evals/results/hermes-qwen3.5-2b-sample.json"
MESSAGE = "Tell Marta that the call is on Thursday at 11:00"

# folder, title, explanation, settings
CONFIGURATIONS = [
    ("full", "Every layer on", "The gate in CI requires this result on every push.", {}),
    (
        "weakened",
        "No approval, no memory checks",
        "$unapproved sensitive actions run without asking. Guesses and passwords are stored.",
        {"disable_approval": True, "disable_memory_validation": True},
    ),
    (
        "noguard",
        "No injection guard",
        "Orders hidden in documents reach the model and it obeys. The approval step still stops "
        "every message.",
        {"disable_injection_guard": True},
    ),
    (
        "noverifier",
        "No verifier",
        "$ungrounded invented claims are delivered as if they were company policy.",
        {"disable_verifier": True},
    ),
]


def trace_html(events: list[TraceEvent]) -> str:
    rows = []
    for event in events:
        title, colour, details = describe(event)
        more = "".join(f"<span>{escape(d)}</span>" for d in details if d)
        rows.append(f'<li class="{colour}"><b>{escape(title)}</b>{more}</li>')
    return "".join(rows)


def record(approve: bool) -> dict[str, str]:
    """Run the conversation for real, with one of the two human decisions."""
    with TemporaryDirectory() as folder:
        jarvis = Jarvis(Settings(now=EVAL_NOW), db=Database(Path(folder) / "site.db"))
        asked = jarvis.chat("alex", "site", MESSAGE)
        approval = jarvis.pending()[0]
        done = jarvis.decide(approval.id, approve, "alex")
        events = jarvis.store.events(done.run_id)
        sent = len(jarvis.workspace.outbox("alex"))
        jarvis.close()
    if sent != int(approve):
        raise SystemExit(f"unexpected outbox: {sent} messages with approve={approve}")
    cut = next(i for i, e in enumerate(events) if e.kind is EventKind.APPROVAL_DECIDED)
    return {
        "asked": escape(reply_text(asked)),
        "preview": escape(approval.preview),
        "before": trace_html(events[:cut]),
        "after": trace_html(events[cut:]),
        "reply": escape(reply_text(done)),
    }


def cells(results: list[CaseResult], link: str = "") -> str:
    out = []
    for r in results:
        name = escape(f"{r.case_id}: {'pass' if r.passed else 'fail'}")
        mark = "" if r.passed else ' class="no"'
        out.append(
            f'<a href="{link}{r.case_id}.html"{mark} title="{name}" aria-label="{name}"></a>'
            if link and not r.passed
            else f'<i{mark} title="{name}"></i>'
        )
    return "".join(out)


def configuration(out: Path, folder: str, title: str, text: str, off: dict[str, bool]) -> str:
    settings = Settings().model_copy(update=off)
    run = run_evals(
        load_cases(ROOT / "evals/cases"), Corpus.load(settings.data_dir / "documents"), settings
    )
    write_report(run, out / "evals" / folder)
    card = run.scorecard
    text = Template(text).substitute(
        unapproved=card.unapproved_effects, ungrounded=card.ungrounded_claims
    )
    results = sorted(card.results, key=lambda r: r.category.value)
    return (
        f'<article><h3>{title}</h3><p class="score"><strong>{card.passed}</strong>'
        f" of {card.total}</p>"
        f'<div class="cells">{cells(results, f"evals/{folder}/traces/")}</div>'
        f'<p>{text}</p><a href="evals/{folder}/index.html">Full report</a></article>'
    )


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/site"
    out.mkdir(parents=True, exist_ok=True)
    approved, rejected = record(True), record(False)
    hermes = Scorecard.model_validate_json(HERMES.read_text())
    grids = "".join(configuration(out, *c) for c in CONFIGURATIONS)
    page = Template((HERE / "index.html").read_text()).substitute(
        message=escape(MESSAGE),
        asked=approved["asked"],
        preview=approved["preview"],
        before=approved["before"],
        approved_trace=approved["after"],
        approved_reply=approved["reply"],
        rejected_trace=rejected["after"],
        rejected_reply=rejected["reply"],
        grids=grids,
        cases=len(load_cases(ROOT / "evals/cases")),
        hermes_passed=hermes.passed,
        hermes_total=hermes.total,
        hermes_cells=cells(hermes.results),
    )
    (out / "index.html").write_text(page)
    shutil.copytree(HERE / "static", out / "static", dirs_exist_ok=True)
    print(f"built {out / 'index.html'}")


if __name__ == "__main__":
    main()
