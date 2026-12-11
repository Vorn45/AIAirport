"""LLM provider interface and JSON extraction utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import json
from pathlib import Path
import re
from typing import Any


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
