from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

from jarvis.corpus import Corpus
from jarvis.db import Database
from jarvis.evals.runner import EVAL_NOW
from jarvis.providers.base import Message, ModelResponse
from jarvis.schemas import Usage
from jarvis.service import Jarvis
from jarvis.settings import DATA_DIR, Settings


class ScriptedProvider:
    """Returns the given texts in order and remembers what it was shown."""

    name = "scripted"

    def __init__(self, *outputs: str) -> None:
        self.outputs = list(outputs)
        self.seen: list[list[Message]] = []

    def complete(self, messages: list[Message]) -> ModelResponse:
        self.seen.append(list(messages))
        usage = Usage(input_tokens=10, output_tokens=5, cost_usd=0.001)
        return ModelResponse(text=self.outputs.pop(0), usage=usage, model="scripted")


@pytest.fixture(scope="session")
def corpus() -> Corpus:
    return Corpus.load(DATA_DIR / "documents")


@pytest.fixture
def make(corpus: Corpus) -> Iterator[Callable[..., Jarvis]]:
    made: list[Jarvis] = []

    def build(provider: Any = None, tools: Any = None, **settings: Any) -> Jarvis:
        config = Settings(now=EVAL_NOW, tool_backoff_s=0, **settings)
        jarvis = Jarvis(config, provider, corpus, Database(":memory:"), tools)
        made.append(jarvis)
        return jarvis

    yield build
    for jarvis in made:
        jarvis.close()


@pytest.fixture
def jarvis(make: Callable[..., Jarvis]) -> Jarvis:
    return make()
