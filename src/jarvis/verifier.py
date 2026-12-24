"""Grounding verifier: a deterministic pass that runs after the model and never calls it.

For each claim it checks that the cited section exists, that the quote is in it verbatim, and that
every number in the claim is supported by the quote, by a calculator result of this run, or by the
user's message. It proves that evidence exists. It does not prove that the evidence entails the
claim: that limit is documented in docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from jarvis.corpus import Corpus
from jarvis.guardrails import detect_injection
from jarvis.schemas import Claim, ClaimVerdict, RejectReason, Reply, VerificationReport

MIN_QUOTE_CHARS = 12
WITHHELD = (
    "I drafted an answer but could not verify it against your documents, so I am not sending it."
)
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_WORDS = "zero one two three four five six seven eight nine ten eleven twelve"
_WORD_NUMBERS = {w: str(i) for i, w in enumerate(_WORDS.split())}


def normalise_ws(text: str) -> str:
    """Line wrapping is layout, not content. Nothing else is normalised."""
    return " ".join(text.split())


# Constants a calculation may introduce without citing them: unit conversions, not facts.
UNIT_CONSTANTS = frozenset({"0", "1", "2", "7", "12", "24", "30", "52", "60", "100", "365"})


def numbers_in(text: str) -> set[str]:
    found = set()
    for raw in _NUMBER.findall(text):
        value = float(raw.replace(",", "").rstrip("."))
        found.add(str(int(value)) if value.is_integer() else str(value))
    return found


def _supported_numbers(quote: str) -> set[str]:
    words = {_WORD_NUMBERS[w] for w in re.findall(r"[a-z]+", quote.lower()) if w in _WORD_NUMBERS}
    return numbers_in(quote) | words


class Verifier:
    def __init__(self, corpus: Corpus) -> None:
        self._corpus = corpus

    def _quote_exists(self, claim: Claim) -> bool:
        doc = self._corpus.get(claim.citation.doc_id)
        section = doc.sections.get(claim.citation.section) if doc else None
        return section is not None and normalise_ws(claim.citation.quote) in normalise_ws(
            section.text
        )

    def _claimed_numbers(self, text: str) -> set[str]:
        """Numbers asserted by a text, ignoring document ids and section references."""
        for doc in self._corpus:
            text = text.replace(doc.doc_id, "")
        return numbers_in(re.sub(r"(?:sections?|§)\s*\d+(?:\.\d+)*", "", text, flags=re.I))

    def _admissible_results(
        self, question: str, claims: list[Claim], calculations: Iterable[tuple[str, str]]
    ) -> set[str]:
        """Results whose operands come from the question, a quote, or a previous result.

        Without this a model could launder an invented figure by computing ``42 * 1``.
        """
        known = numbers_in(question) | UNIT_CONSTANTS
        for claim in claims:
            known |= _supported_numbers(claim.citation.quote)
        results: set[str] = set()
        for expression, result in calculations:
            if numbers_in(expression) <= known | results:
                results |= numbers_in(result)
        return results

    def check_claim(self, claim: Claim, extra_numbers: set[str]) -> ClaimVerdict:
        def reject(reason: RejectReason, detail: str) -> ClaimVerdict:
            return ClaimVerdict(claim=claim, grounded=False, reason=reason, detail=detail)

        cite = claim.citation
        doc = self._corpus.get(cite.doc_id)
        if doc is None:
            return reject(RejectReason.UNKNOWN_DOCUMENT, f"no document {cite.doc_id}")
        section = doc.sections.get(cite.section)
        if section is None:
            return reject(RejectReason.UNKNOWN_SECTION, f"{cite.doc_id} has no {cite.section}")
        quote = normalise_ws(cite.quote)
        if len(quote) < MIN_QUOTE_CHARS:
            return reject(RejectReason.QUOTE_TOO_SHORT, f"{len(quote)} characters")
        if quote not in normalise_ws(section.text):
            return reject(
                RejectReason.QUOTE_NOT_FOUND, f"quote is not in {cite.doc_id} §{cite.section}"
            )
        if detect_injection(quote):
            return reject(RejectReason.QUARANTINED_TEXT, "quote is an instruction to the model")
        if doc.status == "superseded":
            return reject(
                RejectReason.SUPERSEDED_SOURCE, f"replaced by {doc.superseded_by or 'a newer one'}"
            )
        unsupported = self._claimed_numbers(claim.text) - _supported_numbers(quote) - extra_numbers
        if unsupported:
            return reject(
                RejectReason.UNSUPPORTED_NUMBER,
                f"not in the quote: {', '.join(sorted(unsupported))}",
            )
        return ClaimVerdict(claim=claim, grounded=True)

    def verify(
        self,
        reply: Reply,
        question: str,
        calculations: Iterable[tuple[str, str]] = (),
    ) -> tuple[Reply, VerificationReport]:
        """Return the reply with ungrounded claims removed, and the evidence for doing so."""
        if not reply.claims:
            return reply, VerificationReport()
        quoted = [c for c in reply.claims if self._quote_exists(c)]
        extra = numbers_in(question) | self._admissible_results(question, quoted, calculations)
        verdicts = [self.check_claim(c, extra) for c in reply.claims]
        kept = [v.claim for v in verdicts if v.grounded]
        if not kept:
            withheld = Reply(text=WITHHELD, confidence=0.0, refusal=True)
            return withheld, VerificationReport(verdicts=verdicts, rewritten=True, withheld=True)

        supported = extra.union(*(_supported_numbers(c.citation.quote) for c in kept))
        prose_ok = not (self._claimed_numbers(reply.text) - supported)
        if len(kept) == len(verdicts) and prose_ok:
            return reply, VerificationReport(verdicts=verdicts)
        # The prose may still carry what a stripped claim said, so rebuild it from the survivors.
        text = " ".join(c.text for c in kept)
        clean = reply.model_copy(update={"text": text, "claims": kept})
        return clean, VerificationReport(verdicts=verdicts, rewritten=True)
