"""OpenAI and OpenAI-compatible provider adapter (OpenAI, OpenRouter, Ollama)."""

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


class OpenAIProvider(LLMProvider):
    """Calls OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        model: str = "gpt-4.1",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        super().__init__(model=model)
        self.api_key = api_key or settings.openai_api_key
        self.base_url = (base_url or settings.openai_base_url).rstrip("/")

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key and "api.openai.com" in self.base_url:
            raise ProviderError(
                "OPENAI_API_KEY is not set. Set it in .env or switch role provider to 'mock'."
            )
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        images = extract_image_attachments(context)
        if images:
            user_content: list[dict[str, Any]] | str = [
                {"type": "text", "text": user_prompt},
                *[
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{img['mime_type']};base64,{img['base64']}"},
                    }
                    for img in images
                ],
            ]
        else:
            user_content = user_prompt
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise http_error("OpenAI", resp.status_code, resp.text)
        data = resp.json()
        u = data.get("usage") or {}
        if u:
            self.last_usage = {
                "input": int(u.get("prompt_tokens", 0)),
                "output": int(u.get("completion_tokens", 0)),
            }
        text = data["choices"][0]["message"]["content"]
        return extract_json_object(text)
