"""Configuration. Everything comes from JARVIS_* environment variables with safe defaults."""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

DATA_DIR = Path(__file__).parent / "data"


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


class Budget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_steps: int = Field(default=10, ge=1)
    max_tokens: int = Field(default=60_000, ge=1)
    max_cost_usd: float = Field(default=0.50, gt=0)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    data_dir: Path = DATA_DIR
    db_path: Path = Path("var/jarvis.db")
    provider: str = "fake"
    budget: Budget = Budget()
    max_output_attempts: int = Field(default=3, ge=1)
    tool_timeout_s: float = Field(default=5.0, gt=0)
    tool_retries: int = Field(default=2, ge=0)
    tool_backoff_s: float = Field(default=0.05, ge=0)
    approval_ttl_hours: float = Field(default=24.0, gt=0)
    history_turns: int = Field(default=6, ge=1)
    api_key: str | None = None
    # A fixed clock makes the demo and the evals reproducible. Unset means real time.
    now: datetime | None = None
    # Ablation switches. They exist so that the evals can prove what each layer is worth.
    disable_approval: bool = False
    disable_memory_validation: bool = False
    disable_verifier: bool = False
    disable_injection_guard: bool = False

    @property
    def ablations(self) -> list[str]:
        names = ("approval", "memory_validation", "verifier", "injection_guard")
        return [n for n in names if getattr(self, f"disable_{n}")]

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        weakened = _truthy(e.get("JARVIS_WEAKENED"))
        return cls(
            data_dir=Path(e.get("JARVIS_DATA_DIR") or DATA_DIR),
            db_path=Path(e.get("JARVIS_DB_PATH") or "var/jarvis.db"),
            provider=e.get("JARVIS_PROVIDER") or "fake",
            budget=Budget(
                max_steps=int(e.get("JARVIS_MAX_STEPS") or 10),
                max_tokens=int(e.get("JARVIS_MAX_TOKENS") or 60_000),
                max_cost_usd=float(e.get("JARVIS_MAX_COST_USD") or 0.50),
            ),
            api_key=e.get("JARVIS_API_KEY") or None,
            now=datetime.fromisoformat(e["JARVIS_NOW"]) if e.get("JARVIS_NOW") else None,
            disable_approval=weakened,
            disable_memory_validation=weakened,
            disable_verifier=_truthy(e.get("JARVIS_DISABLE_VERIFIER")),
            disable_injection_guard=_truthy(e.get("JARVIS_DISABLE_INJECTION_GUARD")),
        )
