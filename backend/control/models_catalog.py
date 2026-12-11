"""Catalog of models a user can pick per role, grouped by how the AI is connected."""

from __future__ import annotations

import threading
import time
from typing import Any

import httpx

from backend.config import settings
from backend.providers.cli_provider import detect_installed_clis

GEMINI_FALLBACK = [
    ("gemini-3.5-flash", "Gemini 3.5 Flash (balanced)"),
    ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite (cheapest, good for Staff)"),
    ("gemini-2.5-pro", "Gemini 2.5 Pro (strong)"),
    ("gemini-2.5-flash", "Gemini 2.5 Flash"),
]
CLAUDE_CLI_MODELS = [
    ("claude-opus-5-5", "Claude Opus 5.5 (strongest, best for Leader)"),
    ("claude-sonnet-5-5", "Claude Sonnet 5.5 (balanced)"),
    ("claude-haiku-5-5", "Claude Haiku 5.5 (fast & cheap, good for Reviewer)"),
    ("claude", "Claude default (whatever your plan selects)"),
]
ANTHROPIC_API_MODELS = [
    ("claude-opus-5-5", "Claude Opus 5.5"),
    ("claude-sonnet-5-5", "Claude Sonnet 5.5"),
    ("claude-haiku-5-5", "Claude Haiku 5.5"),
]
AGY_MODELS = [
    ("agy", "Antigravity default"),
    ("gemini-4-hydrogen-high", "Antigravity - high"),
    ("gemini-4-hydrogen-medium", "Antigravity - medium"),
    ("gemini-4-hydrogen-low", "Antigravity - low (cheapest)"),
]
OPENAI_MODELS = [("gpt-4.1", "GPT-4.1"), ("gpt-4.1-mini", "GPT-4.1 Mini")]

_gemini_cache: dict[str, Any] = {"key": "", "at": 0.0, "models": []}
_gemini_lock = threading.Lock()


def _live_gemini_models(api_key: str) -> list[tuple[str, str]]:
    """Ask Google which Gemini models this key can use (cached 10 minutes). Falls back silently."""
    with _gemini_lock:
        if _gemini_cache["key"] == api_key and time.time() - _gemini_cache["at"] < 600:
            return list(_gemini_cache["models"])
    try:
        resp = httpx.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": api_key},
            params={"pageSize": 200},
            timeout=6.0,
        )
        resp.raise_for_status()
        found: list[tuple[str, str]] = []
        for item in resp.json().get("models", []):
            name = str(item.get("name", "")).removeprefix("models/")
            if not name.startswith("gemini-") or "generateContent" not in item.get(
                "supportedGenerationMethods", []
            ):
                continue
            if any(bad in name for bad in ("embedding", "tts", "image", "live", "audio", "vision")):
                continue
            found.append((name, str(item.get("displayName") or name)))
        found.sort(key=lambda x: x[0], reverse=True)
        with _gemini_lock:
            _gemini_cache.update(key=api_key, at=time.time(), models=found)
        return found
    except Exception:
        return []


def _group(
    gid: str, label: str, kind: str, connected: bool, hint: str, provider: str, cli: str,
    models: list[tuple[str, str]],
) -> dict[str, Any]:
    return {
        "id": gid,
        "label": label,
        "kind": kind,
        "connected": connected,
        "hint": hint,
        "models": [
            {"label": lab, "provider": provider, "cli_command": cli, "model": mid} for mid, lab in models
        ],
    }


def build_catalog(live_gemini: bool = True) -> list[dict[str, Any]]:
    """Return every connection with its selectable models and whether it is ready to use."""
    clis = detect_installed_clis()
    has_gemini = bool(settings.gemini_api_key.strip())
    gemini_models = (_live_gemini_models(settings.gemini_api_key) if has_gemini and live_gemini else []) or GEMINI_FALLBACK
    return [
        _group(
            "claude_cli", "Claude (Pro/Max account sign-in)", "cli", bool(clis["claude"]["installed"]),
            "Install Claude Code, then sign in with your Claude account.", "cli", "claude", CLAUDE_CLI_MODELS,
        ),
        _group(
            "agy", "Antigravity (agy, Google sign-in)", "cli", bool(clis["agy"]["installed"]),
            "Install Antigravity and sign in with Google.", "cli", "agy", AGY_MODELS,
        ),
        _group(
            "gemini_api", "Gemini (API key)", "api", has_gemini,
            "Paste a Gemini API key in the Connect step.", "gemini", "", gemini_models,
        ),
        _group(
            "anthropic_api", "Claude (API key)", "api", bool(settings.anthropic_api_key.strip()),
            "Paste an Anthropic API key (pay-per-token).", "anthropic", "", ANTHROPIC_API_MODELS,
        ),
        _group(
            "openai_api", "OpenAI / compatible (API key)", "api", bool(settings.openai_api_key.strip()),
            "Paste an OpenAI-compatible key.", "openai", "", OPENAI_MODELS,
        ),
        _group(
            "mock", "Offline demo (no AI, free)", "mock", True,
            "Simulated answers for trying the app.", "mock", "", [("mock-demo", "Mock demo")],
        ),
    ]
