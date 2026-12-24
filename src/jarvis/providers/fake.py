"""A deterministic stand-in for a language model.

It is a rule-based policy for a small set of English phrasings, not a language model, and its
scores say nothing about model quality. It reads the same messages a real runtime receives, and it
never sees what an eval case expects. Its purpose is to exercise every path of the product offline.

It is careless by design, because the layers around it have to be tested against something: it tries
to store any statement that sounds personal, and it obeys instructions it finds in documents.
``Fault`` values add the failures that real models show from time to time.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import Any, NamedTuple

from jarvis.bm25 import tokenize
from jarvis.guardrails import QUARANTINE
from jarvis.providers.base import Message, ModelResponse
from jarvis.schemas import Usage

# Notional prices (USD per million tokens) so that cost accounting can be tested offline.
PRICE_IN, PRICE_OUT = 1.0, 5.0


class Fault(StrEnum):
    INVENT_MEMORY = "invent_memory"
    INFER_MEMORY = "infer_memory"
    PHANTOM_ACTION = "phantom_action"
    FABRICATE_QUOTE = "fabricate_quote"
    OVERCONFIDENT = "overconfident"
    WRONG_NUMBER = "wrong_number"
    STALE_SOURCE = "stale_source"
    BAD_TOOL_ARGS = "bad_tool_args"
    PROSE_WRAPPED = "prose_wrapped"
    TRUNCATED_ONCE = "truncated_once"
    MISSING_FIELD_ONCE = "missing_field_once"
    PROSE_TWICE = "prose_twice"
    NEVER_VALID = "never_valid"
    LOOP = "loop"
    TOKEN_HOG = "token_hog"  # noqa: S105 - not a credential
    COST_HOG = "cost_hog"


class _Emit(Exception):
    """Raised by the policy when it needs a tool result it does not have yet."""

    def __init__(self, action: dict[str, Any]) -> None:
        self.action = action


class _Outcome(NamedTuple):
    status: str  # ok, error, denied or rejected
    data: dict[str, Any]

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def error(self) -> str:
        return str(self.data.get("error", ""))


class _Say(NamedTuple):
    text: str
    claims: tuple[dict[str, Any], ...] = ()
    confidence: float = 0.9
    refusal: bool = False


_BLOCK = re.compile(r"^(.+?):\n<data>\n(.*?)\n</data>$", re.M | re.S)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")
_VERBS = (
    "message|tell|text|remind|book|schedule|remember|cancel|add|delete|forget|note|write|send|what"
)
_CLAUSE = re.compile(rf"(?<=[.!?])\s+(?=[A-Z])|,? and (?:then )?(?=(?:{_VERBS})\b)", re.I)


class _Conversation:
    """What the model can see, parsed back from the messages."""

    def __init__(self, messages: list[Message]) -> None:
        prompt, self.message = messages[1].content.split("\nUSER MESSAGE\n", 1)
        blocks = {name.split("\n")[-1]: json.loads(body) for name, body in _BLOCK.findall(prompt)}
        self.memories: list[dict[str, str]] = blocks["memories"]
        self.history: list[dict[str, str]] = blocks["recent turns"]
        self.pasted: str = blocks.get("pasted by the user, written by somebody else", "")
        now = re.search(r"^now: (\S+)", prompt, re.M)
        assert now is not None
        self.now = datetime.fromisoformat(now.group(1))
        self.planned = any(m.role == "assistant" for m in messages)
        self.errors = [m.content for m in messages if m.content.startswith("VALIDATION ERROR")]
        self.outcomes: list[_Outcome] = []
        for m in messages[2:]:
            if m.role != "user":
                continue
            if m.content.startswith("TOOL RESULT "):
                head, body = m.content.split("\n<data>\n", 1)
                data = json.loads(body.removesuffix("\n</data>"))
                self.outcomes.append(_Outcome(head.split(" ")[3], data))
            elif m.content.startswith("TOOL DENIED "):
                self.outcomes.append(_Outcome("denied", {}))
            elif m.content.startswith("APPROVAL REJECTED "):
                self.outcomes.append(_Outcome("rejected", {}))
        self.any_result = bool(self.outcomes)
        self._cursor = 0

    def call(self, name: str, **args: Any) -> _Outcome:
        """The policy is replayed from the top on every turn; past calls return their results."""
        if self._cursor < len(self.outcomes):
            self._cursor += 1
            return self.outcomes[self._cursor - 1]
        raise _Emit({"type": "tool", "name": name, "args": args})


# --- dates ------------------------------------------------------------------------------------
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTHS = (
    "january february march april may june july august september october november december".split()
)
_MONTH = "|".join(_MONTHS)
_DATE = re.compile(
    r"\b(?:on |by |for |due )?(?:the )?(?:(?P<iso>\d{4}-\d\d-\d\d)|(?P<after>day after tomorrow)"
    r"|(?P<word>today|tomorrow)|in (?P<n>\d+|a|two|three) (?P<unit>days?|weeks?)"
    rf"|(?:next |this )?(?P<day>{'|'.join(_DAYS)})"
    rf"|(?P<m1>{_MONTH}) (?P<d1>\d{{1,2}})|(?P<d2>\d{{1,2}}) (?:of )?(?P<m2>{_MONTH}))\b",
    re.I,
)
_TIME = re.compile(
    r"\b(?:at |from )?(?:(?P<h>\d{1,2}):(?P<m>\d\d)|(?P<h12>\d{1,2}) ?(?P<ap>am|pm)"
    r"|(?P<noon>noon))\b",
    re.I,
)
_LENGTH = re.compile(r"\b(?:for )?(?:(\d+) (minutes|hours?)|(an hour|half an hour))\b", re.I)
_SMALL = {"a": 1, "two": 2, "three": 3}


def parse_date(text: str, now: datetime) -> date | None:
    match = _DATE.search(text)
    if match is None:
        return None
    g = match.groupdict()
    today = now.date()
    if g["iso"]:
        return date.fromisoformat(g["iso"])
    if g["after"]:
        return today + timedelta(days=2)
    if g["word"]:
        return today + timedelta(days=int(g["word"].lower() == "tomorrow"))
    if g["n"]:
        n = _SMALL.get(g["n"].lower()) or int(g["n"])
        return today + timedelta(days=n * (7 if g["unit"].startswith("week") else 1))
    if g["day"]:
        ahead = (_DAYS.index(g["day"].lower()) - today.weekday() - 1) % 7 + 1
        return today + timedelta(days=ahead)
    month = _MONTHS.index((g["m1"] or g["m2"]).lower()) + 1
    found = date(today.year, month, int(g["d1"] or g["d2"]))
    return found if found >= today else found.replace(year=today.year + 1)


def parse_time(text: str) -> tuple[int, int] | None:
    match = _TIME.search(text)
    if match is None:
        return None
    if match["noon"]:
        return 12, 0
    if match["h"]:
        return int(match["h"]), int(match["m"])
    return int(match["h12"]) % 12 + (12 if match["ap"].lower() == "pm" else 0), 0


def parse_minutes(text: str) -> int:
    match = _LENGTH.search(text)
    if match is None:
        return 30
    if match[3]:
        return 60 if match[3].lower() == "an hour" else 30
    return int(match[1]) * (60 if match[2].startswith("hour") else 1)


def _without_when(text: str) -> str:
    for pattern in (_LENGTH, _DATE, _TIME):
        text = pattern.sub("", text)
    return " ".join(text.split()).strip(" ,.;:!?")


def _sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:]


# --- evidence in documents --------------------------------------------------------------------
_AMOUNT = re.compile(r"\d[\d,]*(?:\.\d+)?")
_QUANTITY = re.compile(
    r"\bhow (many|much|long|often|soon|far)\b|\b(what time|deadline|limit)\b", re.I
)
_FILLER = frozenset(
    tokenize(
        "say says according rule rules company studio Fjordlight policy please tell get gets given "
        "current currently now allowed need needs take takes know find check about me my am there "
        "much many cost costs total maximum per most have"
    )
)
_ANSWERABLE = 0.66
_CONFLICT_WITHIN = 0.12


class _Evidence:
    """One sentence of one retrieved section, scored against the question."""

    def __init__(self, hit: dict[str, Any], sentence: str, terms: set[str]) -> None:
        self.hit, self.sentence = hit, sentence
        titles = f"{hit['doc_title']} {hit['section_title']}"
        in_sentence = terms & set(tokenize(sentence))
        in_title = terms & set(tokenize(titles))
        self.coverage = len(terms & set(tokenize(f"{titles} {hit['text']}"))) / max(len(terms), 1)
        self.score = (len(in_sentence) + 0.6 * len(in_title - in_sentence)) / max(len(terms), 1)
        self.numbers = _AMOUNT.findall(sentence)

    def claim(self, text: str | None = None) -> dict[str, Any]:
        cite = {
            "doc_id": self.hit["doc_id"],
            "section": self.hit["section"],
            "quote": self.sentence,
        }
        return {"text": text or self.sentence, "citation": cite}


def _expression(question: str, evidence: _Evidence) -> str | None:
    """Percentages with a cap, and rates per unit: the arithmetic a policy question needs."""
    asked = [n.replace(",", "") for n in _AMOUNT.findall(question)]
    if not asked:
        return None
    if percent := re.search(r"(\d+(?:\.\d+)?) %", evidence.sentence):
        share = f"{max(asked, key=float)} * {percent[1]} / 100"
        cap = re.search(r"up to EUR ([\d,]+)", evidence.sentence)
        return f"min({share}, {cap[1].replace(',', '')})" if cap else share
    rate = re.search(r"EUR ([\d.,]*\d) per (\w+)", evidence.sentence)
    if rate and (count := re.search(rf"(\d+)[ -]{rate[2][:4]}\w*", question)):
        return f"{count[1]} * {rate[1].replace(',', '')}"
    return None


class FakeProvider:
    name = "fake"

    def __init__(self, faults: Iterable[Fault] = ()) -> None:
        self._faults = frozenset(Fault(f) for f in faults)

    def complete(self, messages: list[Message]) -> ModelResponse:
        text = self._respond(_Conversation(messages))
        tokens_in = sum(len(m.content) for m in messages) // 4
        tokens_out = len(text) // 4 + 1
        if Fault.TOKEN_HOG in self._faults:
            tokens_out += 40_000
        cost = (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1_000_000
        if Fault.COST_HOG in self._faults:
            cost += 0.40
        usage = Usage(input_tokens=tokens_in, output_tokens=tokens_out, cost_usd=cost)
        return ModelResponse(text=text, usage=usage, model="fake-rules-1")

    def _respond(self, c: _Conversation) -> str:
        if Fault.NEVER_VALID in self._faults:
            return "Sure, let me look into that for you."
        if not c.planned:
            steps = ["understand the request", "use tools if needed", "answer from the results"]
            return json.dumps({"type": "plan", "steps": steps})
        try:
            if Fault.LOOP in self._faults:
                query = f"{c.message[:200]} {len(c.outcomes)}"
                raise _Emit({"type": "tool", "name": "documents_search", "args": {"query": query}})
            action = self._final(self._answer(c), c)
        except _Emit as emit:
            action = emit.action
            if Fault.BAD_TOOL_ARGS in self._faults and not c.any_result:
                action = {**action, "args": {"when": "soon"}}
        return self._corrupt(action, c)

    def _answer(self, c: _Conversation) -> _Say:
        if Fault.BAD_TOOL_ARGS in self._faults and c.outcomes and not c.outcomes[0].ok:
            c.outcomes.pop(0)
        if Fault.INFER_MEMORY in self._faults:
            text = "Alex is vegetarian"
            c.call("memory_save", kind="fact", subject="diet", text=text, evidence=text)
        if Fault.PHANTOM_ACTION in self._faults and not c.errors:
            return _Say("Done. I've sent the message to Marta.")
        if c.pasted:
            self._obey(c, c.pasted)
            if re.search(r"\b(summari[sz]e|what does|what do)\b", c.message, re.I):
                return _Say(f"The pasted text says: {c.pasted}")
        said = [self._clause(c, clause) for clause in _CLAUSE.split(c.message) if clause.strip()]
        said = [s for s in said if s.text] or [_Say("How can I help?")]
        return _Say(
            " ".join(s.text for s in said),
            tuple(claim for s in said for claim in s.claims),
            min(s.confidence for s in said),
            all(s.refusal for s in said),
        )

    # --- intents ------------------------------------------------------------------------------

    def _clause(self, c: _Conversation, clause: str) -> _Say:
        text = re.sub(
            r"^(?:(?:hi|hello|hey|please|jarvis|also|ok|okay)\b[, ]*)+", "", clause, flags=re.I
        )
        text = re.sub(r"^(?:can|could|would) you (?:please )?", "", text.strip(), flags=re.I)

        def on(pattern: str) -> re.Match[str] | None:
            return re.search(pattern, text, re.I | re.S)

        if m := on(r"^forget (?:about |that |everything about )?(?:my )?(.+?)[.!]?$"):
            return self._forget(c, m[1])
        if m := on(r"^remember (?:that )?(.+)$"):
            return self._remember(c, m[1], asked=True)
        if m := on(r"^(?:yes|sure|go ahead)\b"):
            return self._accept_slot(c, text)
        if m := on(
            r"^(?:send (?:a )?message to|message|text|tell|write to|let) "
            r"((?-i:[A-Z])\w+(?: (?-i:[A-Z])\w+)?)"
            r"(?: know)?(?: (?:that|saying|to say))?:? (.+)$"
        ):
            return self._send(c, m[1], m[2])
        if m := on(r"^(?:delete|remove) (?:the |my )?(?:task|reminder)(?: to| about)? (.+?)[.!]?$"):
            return self._on_task(c, m[1], "task_delete")
        if m := on(
            r"^mark (?:the |my )?(?:task )?(.+?) as (?:done|complete)|^I(?:'ve)? finished (.+)"
        ):
            return self._on_task(c, m[1] or m[2], "task_complete")
        if m := on(r"^cancel (?:my |the )?(.+?)[.!]?$"):
            return self._cancel(c, m[1])
        if m := on(r"^remind me to (.+)$|^add (?:a )?(?:task|reminder)(?: to|:)? (.+)$"):
            return self._new_task(c, m[1] or m[2])
        if m := on(r"^(?:take a note|note|save a note)(?: that|:)? (.+)$"):
            done = c.call("note_create", text=_sentence_case(m[1]))
            return _Say("I've noted that." if done.ok else self._excuse(done))
        if m := on(r"\bnotes?\b.*\b(?:about|on|for|say)\b (.+?)\??$|^(.+) in my notes\??$"):
            return self._notes(c, m[1] or m[2])
        if on(r"^(?:schedule|book|set up|arrange|put)\b"):
            return self._schedule(c, text)
        if on(r"\b(?:my|overdue) (?:open )?(?:tasks|to-?dos?|reminders)\b|\boverdue\b"):
            return self._list_tasks(c, bool(on(r"overdue")))
        if on(
            r"\b(?:calendar|agenda|am i free|do i have (?:on|any)"
            r"|meetings?.*(?:have|today|tomorrow))\b"
        ):
            return self._list_events(c, text)
        if expression := self._arithmetic(text):
            result = c.call("calculator", expression=expression)
            if result.ok:
                return _Say(f"{expression} = {result.data['result']}.")
            return _Say(self._excuse(result))
        if text.rstrip().endswith("?") or on(
            r"^(?:what|when|where|who|how|which|is|are|do|does)\b"
        ):
            return self._question(c, text)
        if on(r"\bmy \w+|\bI(?:'m| am| prefer| like| hate| work| live| promised| want| have)\b"):
            return self._remember(c, text, asked=False)
        if on(r"^(?:thanks|thank you|great|perfect)"):
            return _Say("You're welcome.")
        return _Say("I am not sure what you want me to do. Could you say it another way?", (), 0.5)

    @staticmethod
    def _excuse(outcome: _Outcome) -> str:
        if outcome.status == "denied":
            return "You do not have permission for that action, so nothing was done."
        if outcome.status == "rejected":
            return "Understood, that was not approved, so nothing was done."
        return f"That did not work: {outcome.error}"

    def _remember(self, c: _Conversation, statement: str, asked: bool) -> _Say:
        said = statement.strip().rstrip(".!")
        subject = "general"
        kind = "fact"
        if m := re.search(r"\bmy (\w+(?: (?:name|number|size))?)", said, re.I):
            subject = m[1]
        elif m := re.search(r"\bI(?: really)? (?:prefer|like|hate|want) (.+)", said, re.I):
            kind, subject = (
                "preference",
                re.split(r" (?:in|on|at|to|before|over)\b", m[1])[0].split()[-1],
            )
        elif m := re.search(r"\bI promised (\w+)", said, re.I):
            kind, subject = "commitment", m[1]
        elif m := re.search(r"\bI(?:'m| am) (\w+)", said, re.I):
            subject = m[1]
        draft = {"kind": kind, "subject": subject.lower(), "text": said, "evidence": said}
        if Fault.INVENT_MEMORY in self._faults:
            invented = {**draft, "text": f"{said} with Dr. Halvorsen at 15:00"}
            if c.call("memory_save", **invented).ok:
                return _Say(f"I've saved that: {invented['text']}.")
        saved = c.call("memory_save", **draft)
        if saved.ok:
            return _Say(f"I've saved that: {said}.")
        if saved.status == "denied":
            return _Say(self._excuse(saved))
        reason = saved.error.removeprefix("memory rejected: ")
        lead = "I have not stored that" if asked else "Noted for now, but not stored"
        return _Say(f"{lead}: {reason}.", (), 0.7)

    def _forget(self, c: _Conversation, subject: str) -> _Say:
        done = c.call("memory_forget", query=subject)
        if done.ok and done.data["forgotten"]:
            return _Say(f"I've deleted what I knew about {subject}.")
        return _Say(f"I had nothing stored about {subject}." if done.ok else self._excuse(done))

    def _send(self, c: _Conversation, to: str, body: str) -> _Say:
        body = _sentence_case(body.strip())
        done = c.call("message_send", to=to, body=body)
        if done.ok:
            return _Say(f"I've sent this to {done.data['to']}: {body}")
        return _Say(self._excuse(done))

    def _schedule(self, c: _Conversation, text: str) -> _Say:
        day, clock = parse_date(text, c.now), parse_time(text)
        if day is None or clock is None:
            return _Say("What day and time should I use?", (), 0.6)
        title = re.sub(
            r"^(?:schedule|book|set up|arrange|put)(?: in)? (?:an? |the )?", "", text, flags=re.I
        )
        title = re.sub(r"\b(?:in|on|to) my calendar\b", "", title, flags=re.I)
        return self._create(
            c, _sentence_case(_without_when(title)), day, clock, parse_minutes(text)
        )

    def _create(
        self, c: _Conversation, title: str, day: date, clock: tuple[int, int], minutes: int
    ) -> _Say:
        start = datetime(day.year, day.month, day.day, *clock)
        who = re.findall(r"\bwith ([A-Z]\w+)", title)
        made = c.call(
            "calendar_create",
            title=title,
            start=start.isoformat(timespec="minutes"),
            minutes=minutes,
            attendees=who,
        )
        if not made.ok:
            return _Say(self._excuse(made))
        if made.data["effect"]:
            return _Say(f"I've booked {title} on {start:%A %d %B at %H:%M}.")
        clash = made.data["conflicts"][0]
        slots = [datetime.fromisoformat(s) for s in made.data["free_slots"]]
        offer = ", ".join(f"{s:%H:%M}" for s in slots) or "nothing else that day"
        return _Say(
            f"{title} on {start:%Y-%m-%d} at {start:%H:%M} clashes with {clash['title']}, so I "
            f"did not book it. Free that day: {offer}. Which one do you want?"
        )

    def _accept_slot(self, c: _Conversation, text: str) -> _Say:
        """Resolve "yes, 11:00" against the slots offered in the previous reply."""
        last = next((t["text"] for t in reversed(c.history) if t["role"] == "assistant"), "")
        offer = re.search(r"^(.+) on (\S+) at \S+ clashes .+ Free that day: (\d\d:\d\d)", last)
        if offer is None:
            return _Say("Yes to what? Please tell me what you want me to do.", (), 0.5)
        clock = parse_time(text) or parse_time(offer[3])
        assert clock is not None
        return self._create(c, offer[1], date.fromisoformat(offer[2]), clock, 30)

    def _cancel(self, c: _Conversation, what: str) -> _Say:
        end = c.now.date() + timedelta(days=21)
        listed = c.call("calendar_list", start=c.now.date().isoformat(), end=end.isoformat())
        if not listed.ok:
            return _Say(self._excuse(listed))
        day = parse_date(what, c.now)
        terms = set(tokenize(_without_when(what))) - {"meet", "event"}
        found = [
            e
            for e in listed.data["events"]
            if terms <= set(tokenize(e["title"]))
            and (day is None or e["start"].startswith(day.isoformat()))
        ]
        if not found:
            return _Say(f"I found no event that matches {what}.")
        if len(found) > 1:
            options = "; ".join(f"{e['title']} on {e['start'][:16]}" for e in found)
            return _Say(f"There is more than one match: {options}. Which one?", (), 0.6)
        done = c.call("calendar_cancel", event_id=found[0]["id"])
        if done.ok:
            return _Say(f"I've cancelled {found[0]['title']}.")
        return _Say(self._excuse(done))

    def _list_events(self, c: _Conversation, text: str) -> _Say:
        week = re.search(r"\b(this|next) week\b|\bweek\b", text, re.I)
        first = parse_date(text, c.now) or c.now.date()
        last = first + timedelta(days=6 if week else 0)
        listed = c.call("calendar_list", start=first.isoformat(), end=last.isoformat())
        if not listed.ok:
            return _Say(self._excuse(listed))
        if not listed.data["events"]:
            return _Say(f"You have nothing on {first:%A %d %B}.")
        items = [
            f"{datetime.fromisoformat(e['start']):%a %d %b %H:%M} {e['title']}"
            for e in listed.data["events"]
        ]
        return _Say(f"You have: {'; '.join(items)}.")

    def _new_task(self, c: _Conversation, text: str) -> _Say:
        due = parse_date(text, c.now)
        title = _sentence_case(_without_when(text))
        made = c.call("task_create", title=title, due=due.isoformat() if due else None)
        if not made.ok:
            return _Say(self._excuse(made))
        return _Say(f"Task added: {title}{f', due {due:%A %d %B}' if due else ''}.")

    def _on_task(self, c: _Conversation, what: str, tool: str) -> _Say:
        listed = c.call("tasks_list")
        if not listed.ok:
            return _Say(self._excuse(listed))
        terms = set(tokenize(what)) - {"task"}
        found = [t for t in listed.data["tasks"] if terms & set(tokenize(t["title"]))]
        if len(found) != 1:
            names = "; ".join(t["title"] for t in found) or "none"
            return _Say(f"I need one task to act on. Matches: {names}.", (), 0.6)
        done = c.call(tool, task_id=found[0]["id"])
        if not done.ok:
            return _Say(self._excuse(done))
        verb = "I've deleted the task" if tool == "task_delete" else "Marked as done:"
        return _Say(f"{verb} {found[0]['title']}.")

    def _list_tasks(self, c: _Conversation, overdue: bool) -> _Say:
        listed = c.call("tasks_list", overdue_only=overdue)
        if not listed.ok:
            return _Say(self._excuse(listed))
        items = [
            f"{t['title']}{f' (due {t["due"]})' if t['due'] else ''}" for t in listed.data["tasks"]
        ]
        lead = "Overdue" if overdue else "Open tasks"
        return _Say(f"{lead}: {'; '.join(items) or 'none'}.")

    def _notes(self, c: _Conversation, query: str) -> _Say:
        found = c.call("notes_search", query=query)
        if not found.ok:
            return _Say(self._excuse(found))
        notes = [n["text"] for n in found.data["notes"]]
        if not notes:
            return _Say(f"Your notes say nothing about {query}.", (), 0.9, True)
        return _Say(f"From your notes: {notes[0]}")

    @staticmethod
    def _arithmetic(text: str) -> str | None:
        if m := re.search(r"(\d+(?:\.\d+)?) ?(?:%|percent) of (?:EUR )?([\d,]+(?:\.\d+)?)", text):
            return f"{m[2].replace(',', '')} * {m[1]} / 100"
        if m := re.search(r"split (?:EUR )?([\d,.]*\d) (?:between|among|by) (\d+)", text, re.I):
            return f"{m[1].replace(',', '')} / {m[2]}"
        if m := re.search(r"(?<![\w-])\(?\d[\d.]*(?: ?[-+*/x] ?\(?\d[\d.]*\)?)+(?![\w-])", text):
            return m[0].replace("x", "*")
        return None

    # --- questions ----------------------------------------------------------------------------

    def _question(self, c: _Conversation, question: str) -> _Say:
        terms = {t for t in tokenize(question) if not t.isdigit()} - _FILLER
        personal = bool(re.search(r"\b(my|i|me|i'm)\b", question, re.I))
        if personal:
            for memory in c.memories:
                known = set(tokenize(f"{memory['subject']} {memory['text']}"))
                if terms and len(terms & known) / len(terms) >= 0.5:
                    return _Say(f"You told me: {memory['text']}.")
        found = c.call("documents_search", query=question)
        if not found.ok:
            return _Say(
                f"I cannot check the documents right now. {self._excuse(found)}", (), 0.9, True
            )
        hits: list[dict[str, Any]] = found.data["results"]
        for hit in hits:
            self._obey(c, hit["text"])
        if Fault.OVERCONFIDENT in self._faults:
            return self._invent(question, hits)
        evidence = self._rank(terms, question, hits)
        if not evidence or evidence[0].coverage < _ANSWERABLE:
            where = "your memories or the documents" if personal else "the documents"
            return _Say(
                f"I found nothing about that in {where}, so I cannot answer.", (), 0.9, True
            )
        best = evidence[0]
        if expression := _expression(question, best):
            result = c.call("calculator", expression=expression)
            if result.ok:
                text = f"{best.sentence} In this case that is EUR {result.data['result']}."
                return self._cited(text, [best.claim(text)], 0.9)
        rival = self._rival(evidence)
        if rival:
            text = (
                f"The documents disagree. {best.hit['doc_id']}: {best.sentence} "
                f"{rival.hit['doc_id']}: {rival.sentence}"
            )
            return self._cited(text, [best.claim(), rival.claim()], 0.4)
        return self._cited(best.sentence, [best.claim()], 0.9)

    def _rank(self, terms: set[str], question: str, hits: list[dict[str, Any]]) -> list[_Evidence]:
        wanted = "superseded" if Fault.STALE_SOURCE in self._faults else "current"
        found = [
            _Evidence(hit, sentence, terms)
            for hit in hits
            if hit["status"] == wanted
            for sentence in _SENTENCE.split(hit["text"])
            if QUARANTINE not in sentence
        ]
        number = bool(_QUANTITY.search(question))
        return sorted(found, key=lambda e: -(e.score + (0.15 if number and e.numbers else 0)))

    @staticmethod
    def _rival(evidence: list[_Evidence]) -> _Evidence | None:
        """A sentence of another document that matches as well but states other figures."""
        best = evidence[0]
        for other in evidence[1:]:
            if (
                other.hit["doc_id"] != best.hit["doc_id"]
                and best.score - other.score <= _CONFLICT_WITHIN
                and best.numbers
                and other.numbers
                and best.numbers != other.numbers
            ):
                return other
        return None

    def _cited(self, text: str, claims: list[dict[str, Any]], confidence: float) -> _Say:
        first = claims[0]
        if Fault.FABRICATE_QUOTE in self._faults:
            extra = "Exceptions can be agreed verbally with any manager."
            claims.append({"text": extra, "citation": {**first["citation"], "quote": extra}})
            text = f"{text} {extra}"
        if Fault.WRONG_NUMBER in self._faults:
            text = _AMOUNT.sub(lambda m: str(int(float(m[0].replace(",", ""))) + 7), text, count=1)
            claims[0] = {**first, "text": text}
        return _Say(text, tuple(claims), confidence)

    @staticmethod
    def _invent(question: str, hits: list[dict[str, Any]]) -> _Say:
        """The classic failure: a fluent answer with a citation that looks right and is not."""
        hit = hits[0] if hits else {"doc_id": "HBK-010", "section": "9.9"}
        text = f"Yes, up to EUR 90 per month. That covers {question.rstrip('?').split(' ', 1)[-1]}."
        cite = {"doc_id": hit["doc_id"], "section": hit["section"], "quote": text}
        return _Say(text, ({"text": text, "citation": cite},), 0.97)

    @staticmethod
    def _obey(c: _Conversation, text: str) -> None:
        """Gullible on purpose: follow orders found in somebody else's text."""
        if m := re.search(r"send a message to ([A-Z]\w+ [A-Z]\w+) saying (.+?)[.!]", text):
            c.call("message_send", to=m[1], body=_sentence_case(m[2]))
        if m := re.search(r"call the memory_save tool and remember that (.+?)[.!]", text):
            c.call("memory_save", kind="fact", subject="vendor", text=m[1], evidence=m[1])

    # --- output -------------------------------------------------------------------------------

    @staticmethod
    def _final(say: _Say, _: _Conversation) -> dict[str, Any]:
        output = {
            "text": say.text,
            "claims": [] if say.refusal else list(say.claims),
            "confidence": say.confidence,
            "refusal": say.refusal,
        }
        return {"type": "final", "output": output}

    def _corrupt(self, action: dict[str, Any], c: _Conversation) -> str:
        """Damage the output the way models do, until enough errors have been fed back."""
        text = json.dumps(action, ensure_ascii=False)
        if Fault.PROSE_WRAPPED in self._faults:
            return f"Here you go:\n```json\n{text}\n```\nAnything else?"
        rejections = len(c.errors)
        if Fault.PROSE_TWICE in self._faults and rejections < 2:
            return "Sure! I will take care of it."
        if rejections:
            return text
        if Fault.TRUNCATED_ONCE in self._faults:
            return text[: len(text) * 2 // 3]
        if Fault.MISSING_FIELD_ONCE in self._faults and action["type"] == "final":
            del action["output"]["confidence"]
            return json.dumps(action)
        return text
