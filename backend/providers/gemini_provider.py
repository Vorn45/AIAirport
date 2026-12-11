"""Google Gemini provider adapter via REST API."""

from __future__ import annotations

import time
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


class GeminiProvider(LLMProvider):
    """Calls Google Gemini generateContent API."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, model: str = "gemini-3.5-flash-lite", api_key: str | None = None) -> None:
        super().__init__(model=model)
        self.api_key = api_key or settings.gemini_api_key

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ProviderError(
                "GEMINI_API_KEY is not set. Set it in .env or switch role provider to 'mock'."
            )
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        user_parts: list[dict[str, Any]] = [{"text": user_prompt}]
        for img in extract_image_attachments(context):
            user_parts.append(
                {"inlineData": {"mimeType": img["mime_type"], "data": img["base64"]}}
            )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": user_parts}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }
        transient = {429, 500, 502, 503, 504}
        candidates_models = [self.model]
        for fb in ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-flash-latest"):
            if fb not in candidates_models:
                candidates_models.append(fb)

        resp: httpx.Response | None = None
        for idx, model_name in enumerate(candidates_models):
            url = f"{self.BASE_URL}/{model_name}:generateContent"
            max_tries = 2
            for attempt in range(max_tries):
                with httpx.Client(timeout=120.0) as client:
                    resp = client.post(url, headers=headers, json=payload)
                if resp.status_code not in transient:
                    break
                if attempt < max_tries - 1:
                    time.sleep(2 if idx == 0 else 1.5)
            if resp is not None and resp.status_code < 400:
                break
            if resp is not None and resp.status_code not in transient:
                break
        assert resp is not None
        if resp.status_code >= 400:
            raise http_error("Gemini", resp.status_code, resp.text)
        data = resp.json()
        u = data.get("usageMetadata") or {}
        if u:
            self.last_usage = {
                "input": int(u.get("promptTokenCount", 0)),
                "output": int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0) or 0),
            }
        candidates = data.get("candidates", [])
        if not candidates:
            raise ProviderError(f"Gemini returned no candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "\n".join(p.get("text", "") for p in parts if "text" in p)
        return extract_json_object(text)
