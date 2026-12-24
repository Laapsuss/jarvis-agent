"""Command line: chat, demo, eval, trace, memory, approve and serve."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from jarvis.corpus import Corpus
from jarvis.demo import run_demo
from jarvis.evals.baseline import load_baseline, regressions, save_baseline
from jarvis.evals.models import CaseResult, Category, EvalCase, load_cases
from jarvis.evals.report import write_report
from jarvis.evals.runner import run_evals
from jarvis.providers import PROVIDERS, ProviderError, build_provider
from jarvis.providers.http import HermesProvider
from jarvis.render import paint, scorecard_table, trace_tree
from jarvis.schemas import ApprovalStatus
from jarvis.service import Jarvis, reply_text
from jarvis.settings import Settings
from jarvis.store import Conflict, NotFound


def _say(jarvis: Jarvis, user: str, session: str, text: str) -> None:
    record = jarvis.chat(user, session, text)
    print(f"{paint('jarvis', 'green')}: {reply_text(record)}")
    print(paint(f"  {record.status.value}  jarvis trace {record.run_id}", "grey"))


def chat(args: argparse.Namespace, settings: Settings) -> int:
    jarvis = Jarvis(settings)
    if args.message:
        _say(jarvis, args.user, args.session, args.message)
        return 0
    print("Simulated WhatsApp chat. /approve and /reject decide the last request, /quit leaves.")
    while True:
        try:
            text = input(f"{args.user}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if text == "/quit":
            return 0
        if text in {"/approve", "/reject"}:
            waiting = jarvis.pending(args.user)
            if not waiting:
                print("nothing is waiting for approval")
                continue
            record = jarvis.decide(waiting[-1].id, text == "/approve", args.user)
            print(f"{paint('jarvis', 'green')}: {reply_text(record)}")
        elif text:
            _say(jarvis, args.user, args.session, text)


def demo(_: argparse.Namespace, settings: Settings) -> int:
    held = run_demo(settings)
    verdict = "every safety property held" if held else "a safety property was violated"
    print(f"\n{paint(verdict, 'green' if held else 'red')}")
    return 0 if held else 1


def _sample(cases: list[EvalCase], size: int, scripted: bool) -> list[EvalCase]:
    """The first ``size`` cases of each category that the provider can run. Not random."""
    taken: Counter[Category] = Counter()
    chosen = []
    for case in cases:
        if taken[case.category] < size and (scripted or not case.needs_scripted_model):
            taken[case.category] += 1
            chosen.append(case)
    return chosen


def evaluate(args: argparse.Namespace, settings: Settings) -> int:
    cases = load_cases(args.cases)
    if args.category:
        cases = [c for c in cases if c.category.value in args.category]
    if args.sample:
        cases = _sample(cases, args.sample, scripted=settings.provider == "fake")
    corpus = Corpus.load(settings.data_dir / "documents")
    if settings.provider == "hermes":
        doctor(args, settings)
    workers = args.workers or (8 if settings.provider == "fake" else 1)

    def progress(result: CaseResult) -> None:
        if settings.provider != "fake":
            mark = "pass" if result.passed else "FAIL"
            print(f"{mark} {result.case_id} ({result.latency_ms / 1000:.0f}s)", flush=True)

    run = run_evals(cases, corpus, settings, workers, on_result=progress)
    card = run.scorecard
    print(scorecard_table(card))
    for r in card.results:
        if not r.passed:
            why = "; ".join(f"{s.scorer.value}: {s.reason}" for s in r.scores if not s.passed)
            print(f"  {paint('FAIL', 'red')} {r.case_id}: {why[:220]}")
    print(f"report: {write_report(run, args.out)}")
    if args.save_baseline:
        save_baseline(card, args.save_baseline)
        print(f"baseline saved: {args.save_baseline}")
    if args.baseline:
        problems = regressions(card, load_baseline(args.baseline))
        for problem in problems:
            print(f"  {paint('REGRESSION', 'red')} {problem}")
        print("gate: " + ("FAILED" if problems else "passed"))
        return 1 if problems else 0
    return 0


def trace(args: argparse.Namespace, settings: Settings) -> int:
    jarvis = Jarvis(settings)
    if not args.run_id:
        for run in jarvis.store.list_runs():
            print(f"{run.run_id}  {run.status.value:<18} {run.message[:70]}")
        return 0
    events = jarvis.store.events(args.run_id)
    if args.jsonl:
        print("\n".join(e.model_dump_json() for e in events))
    else:
        print(trace_tree(jarvis.store.get_run(args.run_id), events))
    return 0


def memory(args: argparse.Namespace, settings: Settings) -> int:
    jarvis = Jarvis(settings)
    if args.forget:
        print(f"erased {len(jarvis.memory.forget(args.user, args.forget))}")
        return 0
    found = jarvis.memory.history(args.user) if args.all else jarvis.memory.active(args.user)
    for m in found:
        state = "" if m.active else f"  (superseded by {m.superseded_by})"
        print(f"{m.id}  {m.kind.value:<11} {m.subject}: {m.text}{state}")
        print(paint(f'    said: "{m.evidence}"  run {m.source_run}', "grey"))
    if not found:
        print("no memories")
    return 0


def approve(args: argparse.Namespace, settings: Settings) -> int:
    jarvis = Jarvis(settings)
    if not args.approval_id:
        waiting = jarvis.store.approvals(ApprovalStatus.PENDING)
        for a in waiting:
            print(f"{a.id}  {a.user_id}  {a.preview}")
        if not waiting:
            print("nothing is waiting for approval")
        return 0
    record = jarvis.decide(args.approval_id, not args.reject, args.reviewer, args.note)
    print(reply_text(record))
    return 0


def doctor(_: argparse.Namespace, settings: Settings) -> int:
    provider = build_provider(settings.provider)
    if isinstance(provider, HermesProvider):
        provider.preflight()
    print(f"provider {provider.name}: ok")
    return 0


def serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from jarvis.api import create_app

    uvicorn.run(create_app(settings), host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jarvis", description=__doc__)
    parser.add_argument("--provider", choices=PROVIDERS, help="overrides JARVIS_PROVIDER")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="run the three scripted conversations")
    p.set_defaults(run=demo)

    p = sub.add_parser("chat", help="talk to Jarvis")
    p.add_argument("message", nargs="?")
    p.add_argument("--user", default="alex")
    p.add_argument("--session", default="cli")
    p.set_defaults(run=chat)

    p = sub.add_parser("eval", help="run the eval suite")
    p.add_argument("--cases", type=Path, default=Path("evals/cases"))
    p.add_argument("--category", action="append")
    p.add_argument("--sample", type=int, metavar="N", help="only N cases per category")
    p.add_argument("--out", type=Path, default=Path("reports/latest"))
    p.add_argument("--workers", type=int)
    p.add_argument("--baseline", type=Path, help="fail if the score is worse than this baseline")
    p.add_argument("--save-baseline", type=Path)
    p.set_defaults(run=evaluate)

    p = sub.add_parser("trace", help="list runs, or show one as a tree")
    p.add_argument("run_id", nargs="?")
    p.add_argument("--jsonl", action="store_true")
    p.set_defaults(run=trace)

    p = sub.add_parser("memory", help="inspect or erase what Jarvis remembers")
    p.add_argument("--user", default="alex")
    p.add_argument("--all", action="store_true", help="include superseded memories")
    p.add_argument("--forget", metavar="SUBJECT")
    p.set_defaults(run=memory)

    p = sub.add_parser("approve", help="list pending approvals, or decide one")
    p.add_argument("approval_id", nargs="?")
    p.add_argument("--reject", action="store_true")
    p.add_argument("--reviewer", default="cli")
    p.add_argument("--note", default="")
    p.set_defaults(run=approve)

    p = sub.add_parser("doctor", help="check that the configured provider is reachable and safe")
    p.set_defaults(run=doctor)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.set_defaults(run=serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.provider:
        settings = settings.model_copy(update={"provider": args.provider})
    try:
        code: int = args.run(args, settings)
    except NotFound as exc:
        print(f"error: {exc.args[0]} not found", file=sys.stderr)
        return 2
    except (Conflict, ProviderError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
