"""Provider factory and registry."""

from __future__ import annotations

from typing import Any

from backend.models import AgentRole, ProviderName
from backend.providers.anthropic_provider import AnthropicProvider
from backend.providers.base import LLMProvider, ResilientProvider
from backend.providers.cli_provider import CLIProvider
from backend.providers.gemini_provider import GeminiProvider
from backend.providers.mock_provider import MockProvider
from backend.providers.openai_provider import OpenAIProvider


def create_provider(role: AgentRole, usage: Any = None) -> LLMProvider:
    """Instantiate the configured LLMProvider for a role, with retries and token accounting."""
    if role.provider == ProviderName.ANTHROPIC:
        inner: LLMProvider = AnthropicProvider(model=role.model)
        attempts = 3
    elif role.provider == ProviderName.GEMINI:
        inner, attempts = GeminiProvider(model=role.model), 3
    elif role.provider == ProviderName.OPENAI:
        inner, attempts = OpenAIProvider(model=role.model), 3
    elif role.provider == ProviderName.CLI:
        inner, attempts = CLIProvider(model=role.model, cli_command=role.cli_command), 2
    else:
        inner, attempts = MockProvider(model=role.model), 1
    return ResilientProvider(
        inner,
        max_attempts=attempts,
        usage=usage,
        role_id=role.id,
        provider_name=role.provider.value,
    )
