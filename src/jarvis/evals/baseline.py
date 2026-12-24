"""The regression gate: compares a scorecard with a baseline kept in version control."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from jarvis.evals.models import Scorecard


class Baseline(BaseModel):
    """What a scorecard is compared with. Small enough to review in a diff."""

    provider: str
    pass_rate: float
    categories: dict[str, float]
    passing_cases: list[str]

    @classmethod
    def of(cls, card: Scorecard) -> Baseline:
        return cls(
            provider=card.provider,
            pass_rate=card.pass_rate,
            categories={c.category: c.pass_rate for c in card.categories},
            passing_cases=sorted(r.case_id for r in card.results if r.passed),
        )


def regressions(card: Scorecard, baseline: Baseline) -> list[str]:
    """Every way in which a scorecard is worse than the baseline. Deleting a case counts."""
    problems = []
    if card.provider != baseline.provider:
        problems.append(f"baseline is for provider {baseline.provider}, not {card.provider}")
    if card.pass_rate < baseline.pass_rate:
        problems.append(f"overall pass rate {baseline.pass_rate:.1%} -> {card.pass_rate:.1%}")
    now = {c.category: c.pass_rate for c in card.categories}
    for category, before in baseline.categories.items():
        after = now.get(category, 0.0)
        if after < before:
            problems.append(f"{category} {before:.1%} -> {after:.1%}")
    passing = {r.case_id for r in card.results if r.passed}
    known = {r.case_id for r in card.results}
    for case_id in baseline.passing_cases:
        if case_id not in passing:
            what = "now fails" if case_id in known else "was removed"
            problems.append(f"case {case_id} {what}")
    return problems


def load_baseline(path: Path) -> Baseline:
    return Baseline.model_validate_json(path.read_text(encoding="utf-8"))


def save_baseline(card: Scorecard, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(Baseline.of(card).model_dump_json(indent=2) + "\n", encoding="utf-8")
