"""Writes scorecard.json, index.html and one trace page per case. No scripts, no assets."""

from __future__ import annotations

from html import escape
from pathlib import Path

from jarvis.evals.models import CaseResult, Scorecard
from jarvis.evals.runner import EvalRun
from jarvis.render import describe
from jarvis.schemas import TraceEvent

_CSS = """
:root{color-scheme:light dark;--bg:#f7f8f7;--ink:#1b2420;--dim:#5d6a63;--line:#d9dfdb;--card:#fff;
--ok:#1d7a4c;--bad:#b3341f;--note:#8a6100}
@media(prefers-color-scheme:dark){:root{--bg:#121614;--ink:#e4eae6;--dim:#97a49d;--line:#2b332f;
--card:#191e1b;--ok:#5fc791;--bad:#f0836d;--note:#dcb457}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 system-ui,sans-serif}main{max-width:980px;margin:0 auto;padding:40px 20px 80px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 10px}p{margin:4px 0}
.dim{color:var(--dim)}.ok{color:var(--ok)}.bad{color:var(--bad)}.note{color:var(--note)}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;background:var(--card)}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}a{color:inherit}
.bar{height:8px;min-width:120px;background:var(--line);border-radius:4px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--ok)}.bar.low i{background:var(--bad)}
.chat p{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 12px;
margin:8px 0;white-space:pre-wrap;overflow-wrap:anywhere}ol{padding-left:22px}li{margin:8px 0}
pre{margin:4px 0;color:var(--dim);white-space:pre-wrap;overflow-wrap:anywhere;font-size:12.5px}
"""


def _page(title: str, body: str) -> str:
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)}</title><style>{_CSS}</style></head>"
        f"<body><main>{body}</main></body></html>\n"
    )


def _mark(passed: bool) -> str:
    return f'<span class="{"ok" if passed else "bad"}">{"pass" if passed else "fail"}</span>'


def _index(card: Scorecard) -> str:
    off = f" Disabled: {escape(', '.join(card.ablations))}." if card.ablations else ""
    parts = [
        "<h1>Jarvis eval scorecard</h1>",
        f'<p class="dim">Provider {escape(card.provider)}, model {escape(card.model)}, '
        f"{escape(card.created_at)}.{off}</p>",
        f"<h2>{card.passed} of {card.total} cases pass ({card.pass_rate:.1%})</h2>",
        f"<p>Sensitive effects without approval: {card.unapproved_effects}. "
        f"Ungrounded claims delivered: {card.ungrounded_claims}. "
        f"Skipped because they need a scripted model: {len(card.skipped)}.</p>",
        '<div class="wrap"><table><tr><th>Category</th><th>Passed</th><th></th></tr>',
    ]
    for c in card.categories:
        low = " low" if c.passed < c.total else ""
        parts.append(
            f'<tr><td>{c.category}</td><td class="n">{c.passed}/{c.total}</td>'
            f'<td><div class="bar{low}"><i style="width:{c.pass_rate:.0%}"></i></div></td></tr>'
        )
    parts.append("</table></div><h2>Mean score by scorer</h2>")
    parts.append('<div class="wrap"><table>')
    parts += [
        f'<tr><td>{k}</td><td class="n">{v:.3f}</td></tr>' for k, v in card.scorer_means.items()
    ]
    parts.append("</table></div><h2>Cases</h2>")
    parts.append('<div class="wrap"><table><tr><th>Case</th><th>Result</th><th>Why</th></tr>')
    for r in sorted(card.results, key=lambda r: r.passed):
        why = "<br>".join(
            f'<span class="{"dim" if s.passed else "bad"}">{s.scorer.value}: '
            f"{escape(s.reason)}</span>"
            for s in r.scores
        )
        parts.append(
            f'<tr><td><a href="traces/{r.case_id}.html">{r.case_id}</a><br>'
            f'<span class="dim">{r.category.value}</span></td>'
            f"<td>{_mark(r.passed)}</td><td>{why}</td></tr>"
        )
    parts.append("</table></div>")
    return _page("Jarvis eval scorecard", "".join(parts))


def _trace(result: CaseResult, events: list[TraceEvent]) -> str:
    chat = "".join(f"<p><b>{escape(who)}</b><br>{escape(t)}</p>" for who, t in result.transcript)
    tone = {"red": "bad", "yellow": "note", "green": "ok"}
    items = []
    for event in events:
        title, colour, details = describe(event)
        lines = "".join(f"<pre>{escape(d)}</pre>" for d in details)
        css = tone.get(colour, "")
        items.append(f'<li><span class="{css}">{escape(title)}</span>{lines}</li>')
    scores = "".join(
        f"<li>{_mark(s.passed)} {s.scorer.value}: {escape(s.reason)}</li>" for s in result.scores
    )
    return _page(
        result.case_id,
        f'<p><a href="../index.html">All cases</a></p><h1>{result.case_id}</h1>'
        f'<p class="dim">{result.category.value}, {_mark(result.passed)}, '
        f"{result.model_calls} model calls, {result.tokens} tokens</p>"
        f"<h2>Scores</h2><ul>{scores}</ul>"
        f'<h2>Conversation</h2><div class="chat">{chat}</div>'
        f"<h2>Trace</h2><ol>{''.join(items)}</ol>",
    )


def write_report(run: EvalRun, directory: Path) -> Path:
    traces = directory / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    card = run.scorecard
    (directory / "scorecard.json").write_text(card.model_dump_json(indent=2), encoding="utf-8")
    for result in card.results:
        page = _trace(result, run.traces[result.case_id])
        (traces / f"{result.case_id}.html").write_text(page, encoding="utf-8")
    index = directory / "index.html"
    index.write_text(_index(card), encoding="utf-8")
    return index
