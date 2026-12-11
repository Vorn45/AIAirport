"""Token usage ledger and per-run token budget shared by every provider call of a run."""

from __future__ import annotations

import threading
from typing import Any

from backend.providers.base import ProviderError


class BudgetExceeded(ProviderError):
    """Raised before a model call when the run's token budget is used up (never retried)."""


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token) used when a provider does not report real usage."""
    return max(1, len(text) // 4) if text else 0


class UsageTracker:
    """Thread-safe token counter grouped by role, with an optional hard budget."""

    def __init__(self, budget_tokens: int = 0) -> None:
        self.budget_tokens = max(0, budget_tokens)  # 0 = unlimited
        self._lock = threading.Lock()
        self._by_role: dict[str, dict[str, Any]] = {}

    def check_budget(self) -> None:
        if self.budget_tokens and self.total_tokens >= self.budget_tokens:
            raise BudgetExceeded(
                f"Token budget of {self.budget_tokens:,} reached ({self.total_tokens:,} used). "
                "Raise `max_run_tokens` in the team config to continue."
            )

    def record(
        self,
        role_id: str,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        estimated: bool,
    ) -> None:
        with self._lock:
            row = self._by_role.setdefault(
                role_id,
                {"provider": provider, "model": model, "calls": 0, "input_tokens": 0,
                 "output_tokens": 0, "estimated": False},
            )
            row["calls"] += 1
            row["input_tokens"] += int(input_tokens)
            row["output_tokens"] += int(output_tokens)
            row["estimated"] = row["estimated"] or estimated

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return sum(r["input_tokens"] + r["output_tokens"] for r in self._by_role.values())

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            roles = {k: dict(v) for k, v in self._by_role.items()}
        return {
            "budget_tokens": self.budget_tokens,
            "total_tokens": sum(r["input_tokens"] + r["output_tokens"] for r in roles.values()),
            "total_calls": sum(r["calls"] for r in roles.values()),
            "by_role": roles,
        }

    def summary_line(self) -> str:
        snap = self.snapshot()
        parts = [
            f"{rid}[{r['provider']}/{r['model']}] {r['calls']} calls, "
            f"{r['input_tokens']:,} in / {r['output_tokens']:,} out"
            for rid, r in snap["by_role"].items()
        ]
        approx = " (approx.)" if any(r["estimated"] for r in snap["by_role"].values()) else ""
        budget = f" of {snap['budget_tokens']:,} budget" if snap["budget_tokens"] else ""
        return f"Tokens used{approx}: {snap['total_tokens']:,}{budget}. " + "; ".join(parts)
