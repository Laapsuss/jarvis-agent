"""Provider boundary. A provider turns messages into text; it never runs tools or sees the trace."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

from jarvis.schemas import Usage


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


class ModelResponse(BaseModel):
    text: str
    usage: Usage
    model: str


class ProviderError(RuntimeError):
    """The runtime could not produce a completion."""


class ModelProvider(Protocol):
    @property
    def name(self) -> str: ...

    def complete(self, messages: list[Message]) -> ModelResponse: ...
