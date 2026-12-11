"""LLM provider interface and JSON extraction utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import re
from typing import Any


class ProviderError(RuntimeError):
    """Raised when an LLM provider call fails or returns invalid output."""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model text, handling markdown code fences."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProviderError(f"Model did not return valid JSON: {exc}\nRaw: {raw_text[:400]}") from exc
    if not isinstance(parsed, dict):
        raise ProviderError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


class LLMProvider(ABC):
    """Base interface for Leader and Staff AI model adapters."""

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate a structured JSON response for a Leader or Staff prompt."""
