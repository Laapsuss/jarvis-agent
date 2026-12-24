"""Loads the document corpus: Markdown files with YAML front matter and numbered sections."""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

_SECTION = re.compile(r"^## (\d+(?:\.\d+)*) (.+)$", re.MULTILINE)


class CorpusError(ValueError):
    """The corpus on disk is malformed."""


class Section(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    section: str
    title: str
    text: str


class Document(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    title: str
    version: str
    status: Literal["current", "superseded"]
    effective: date
    type: str
    supersedes: str | None = None
    superseded_by: str | None = None
    sections: dict[str, Section] = Field(default_factory=dict)


def parse_document(raw: str, source: str) -> Document:
    parts = raw.split("---\n", 2)
    if len(parts) != 3 or parts[0].strip():
        raise CorpusError(f"{source}: missing front matter")
    meta = yaml.safe_load(parts[1])
    body = parts[2]
    matches = list(_SECTION.finditer(body))
    if not matches:
        raise CorpusError(f"{source}: no numbered sections")
    sections: dict[str, Section] = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        number = match.group(1)
        if number in sections:
            raise CorpusError(f"{source}: duplicate section {number}")
        sections[number] = Section(
            doc_id=meta["doc_id"],
            section=number,
            title=match.group(2).strip(),
            text=body[match.end() : end].strip(),
        )
    return Document(**meta, sections=sections)


class Corpus:
    def __init__(self, documents: list[Document]) -> None:
        self._docs: dict[str, Document] = {}
        for doc in documents:
            if doc.doc_id in self._docs:
                raise CorpusError(f"duplicate doc_id {doc.doc_id}")
            self._docs[doc.doc_id] = doc

    @classmethod
    def load(cls, directory: Path) -> Corpus:
        paths = sorted(directory.glob("*.md"))
        if not paths:
            raise CorpusError(f"no documents found in {directory}")
        return cls([parse_document(p.read_text(encoding="utf-8"), p.name) for p in paths])

    def __len__(self) -> int:
        return len(self._docs)

    def __iter__(self) -> Iterator[Document]:
        return iter(self._docs.values())

    def get(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    def sections(self) -> Iterator[Section]:
        for doc in self:
            yield from doc.sections.values()
