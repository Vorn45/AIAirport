"""Anthropic (Claude) provider adapter via REST API."""

from __future__ import annotations

from typing import Any
import httpx

from backend.config import settings
from backend.providers.base import (
    LLMProvider,
    ProviderError,
    extract_image_attachments,
    extract_json_object,
    http_error,
)


class AnthropicProvider(LLMProvider):
    """Calls Anthropic Messages API for Claude models."""

    API_URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str = "claude-sonnet-4-20250514", api_key: str | None = None) -> None:
        super().__init__(model=model)
        self.api_key = api_key or settings.anthropic_api_key

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ProviderError(
                "ANTHROPIC_API_KEY is not set. Set it in .env or switch role provider to 'mock'."
            )
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        images = extract_image_attachments(context)
        if images:
            content: list[dict[str, Any]] | str = [
                *[
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": img["mime_type"],
                            "data": img["base64"],
                        },
                    }
                    for img in images
                ],
                {"type": "text", "text": user_prompt},
            ]
        else:
            content = user_prompt
        payload = {
            "model": self.model,
            "max_tokens": 4096,
            "temperature": 0.2,
            "system": system_prompt + "\n\nRespond with a valid JSON object only.",
            "messages": [{"role": "user", "content": content}],
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(self.API_URL, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise http_error("Anthropic", resp.status_code, resp.text)
        data = resp.json()
        u = data.get("usage") or {}
        if u:
            self.last_usage = {
                "input": int(u.get("input_tokens", 0))
                + int(u.get("cache_creation_input_tokens", 0) or 0)
                + int(u.get("cache_read_input_tokens", 0) or 0),
                "output": int(u.get("output_tokens", 0)),
            }
        blocks = data.get("content", [])
        text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        return extract_json_object(text)
