"""Provider factory and registry."""

from __future__ import annotations

from backend.models import AgentRole, ProviderName
from backend.providers.anthropic_provider import AnthropicProvider
from backend.providers.base import LLMProvider
from backend.providers.cli_provider import CLIProvider
from backend.providers.gemini_provider import GeminiProvider
from backend.providers.mock_provider import MockProvider
from backend.providers.openai_provider import OpenAIProvider


def create_provider(role: AgentRole) -> LLMProvider:
    """Instantiate the configured LLMProvider for a Leader or Staff role."""
    if role.provider == ProviderName.ANTHROPIC:
        return AnthropicProvider(model=role.model)
    if role.provider == ProviderName.GEMINI:
        return GeminiProvider(model=role.model)
    if role.provider == ProviderName.OPENAI:
        return OpenAIProvider(model=role.model)
    if role.provider == ProviderName.CLI:
        return CLIProvider(model=role.model, cli_command=role.cli_command)
    return MockProvider(model=role.model)
