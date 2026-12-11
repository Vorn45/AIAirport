"""LLM provider interface and JSON extraction utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import json
from pathlib import Path
import random
import re
import time
from typing import Any, Callable

import httpx


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def extract_image_attachments(
    context: dict[str, Any] | None,
    max_images: int = 4,
    max_bytes: int = 6_000_000,
) -> list[dict[str, str]]:
    """Read attached image files from context['attachments'] for multimodal LLM calls."""
    if not context:
        return []
    raw_items = context.get("attachments") or []
    images: list[dict[str, str]] = []
    for item in raw_items:
        if len(images) >= max_images:
            break
        if isinstance(item, dict):
            filename = str(item.get("filename", ""))
            ctype = str(item.get("content_type", ""))
            stored = str(item.get("stored_path", ""))
        else:
            filename = str(getattr(item, "filename", ""))
            ctype = str(getattr(item, "content_type", ""))
            stored = str(getattr(item, "stored_path", ""))
        ext = Path(filename or stored).suffix.lower()
        is_image = ctype.startswith("image/") or ext in IMAGE_EXTS
        if not is_image or not stored:
            continue
        path = Path(stored)
        if not path.exists() or not path.is_file():
            continue
        raw_bytes = path.read_bytes()
        if len(raw_bytes) > max_bytes:
            continue
        mime = ctype if ctype.startswith("image/") else f"image/{'jpeg' if ext in {'.jpg', '.jpeg'} else ext.lstrip('.') or 'png'}"
        images.append(
            {
                "filename": filename or path.name,
                "mime_type": mime,
                "base64": base64.b64encode(raw_bytes).decode("ascii"),
                "stored_path": str(path),
            }
        )
    return images


class ProviderError(RuntimeError):
    """Raised when an LLM provider call fails or returns invalid output.

    `retryable` marks transient failures (rate limits, 5xx, timeouts, malformed JSON);
    `invalid_json` additionally tells the retry wrapper to ask the model to fix its output.
    """

    def __init__(self, message: str, retryable: bool = False, invalid_json: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable or invalid_json
        self.invalid_json = invalid_json


TRANSIENT_HTTP_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


def http_error(provider: str, status_code: int, body: str) -> ProviderError:
    """Build a ProviderError for an HTTP failure, flagging transient statuses as retryable."""
    return ProviderError(
        f"{provider} API error {status_code}: {body[:500]}",
        retryable=status_code in TRANSIENT_HTTP_STATUS,
    )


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
        raise ProviderError(
            f"Model did not return valid JSON: {exc}\nRaw: {raw_text[:400]}", invalid_json=True
        ) from exc
    if not isinstance(parsed, dict):
        raise ProviderError(f"Expected JSON object, got {type(parsed).__name__}", invalid_json=True)
    return parsed


class LLMProvider(ABC):
    """Base interface for Leader and Staff AI model adapters."""

    def __init__(self, model: str) -> None:
        self.model = model
        # Real token counts reported by the API for the last call: {"input": n, "output": n}.
        self.last_usage: dict[str, int] | None = None

    @abstractmethod
    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate a structured JSON response for a Leader or Staff prompt."""


class ResilientProvider(LLMProvider):
    """Wraps a provider with retry + exponential backoff, and a JSON-repair retry.

    Transient failures (rate limits, 5xx, timeouts, network errors) are retried with backoff.
    If the model returns malformed JSON, the next attempt tells it to return valid JSON only.
    """

    def __init__(
        self,
        inner: LLMProvider,
        max_attempts: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 20.0,
        sleep: Callable[[float], None] = time.sleep,
        usage: Any = None,
        role_id: str = "",
        provider_name: str = "",
    ) -> None:
        super().__init__(model=inner.model)
        self.inner = inner
        self.usage = usage  # backend.control.usage.UsageTracker (duck-typed to avoid an import cycle)
        self.role_id = role_id or "unknown"
        self.provider_name = provider_name
        self.max_attempts = max(1, max_attempts)
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prompt = user_prompt
        last_exc: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            if self.usage is not None:
                self.usage.check_budget()  # raises BudgetExceeded (not retryable)
            self.inner.last_usage = None
            try:
                result = self.inner.complete_json(system_prompt, prompt, context)
                self._record(system_prompt, prompt, json.dumps(result, default=str))
                return result
            except ProviderError as exc:
                if not exc.retryable:
                    raise
                last_exc = exc
                if exc.invalid_json:
                    self._record(system_prompt, prompt, "")
                    prompt = (
                        user_prompt
                        + "\n\nYOUR PREVIOUS REPLY WAS NOT VALID JSON. Return ONLY one valid JSON "
                        "object matching the schema: no prose, no markdown, no trailing text."
                    )
            except httpx.TransportError as exc:  # timeouts, connection resets, DNS
                last_exc = ProviderError(
                    f"Network error talking to model '{self.model}': {exc}", retryable=True
                )
            if attempt < self.max_attempts:
                delay = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
                self._sleep(delay + random.uniform(0, delay * 0.25))
        assert last_exc is not None
        if isinstance(last_exc, ProviderError):
            raise ProviderError(
                f"{last_exc} (gave up after {self.max_attempts} attempts)",
                retryable=False,
            ) from last_exc
        raise last_exc

    def _record(self, system_prompt: str, prompt: str, output: str) -> None:
        if self.usage is None:
            return
        real = self.inner.last_usage
        if real:
            tokens_in, tokens_out, estimated = real.get("input", 0), real.get("output", 0), False
        else:
            tokens_in = max(1, (len(system_prompt) + len(prompt)) // 4)
            tokens_out = len(output) // 4
            estimated = True
        self.usage.record(
            self.role_id, self.provider_name, self.model, tokens_in, tokens_out, estimated
        )
