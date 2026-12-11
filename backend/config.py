"""Application configuration and environment settings."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    agentctl_state_dir: str = ".agentctl_state"
    agentctl_default_workspace: str = "."

    def state_path(self, base_dir: Path | None = None) -> Path:
        """Return resolved directory path for storing runs, locks, and team config."""
        raw = Path(self.agentctl_state_dir)
        if raw.is_absolute():
            return raw
        root = base_dir or Path.cwd()
        return (root / raw).resolve()


settings = Settings()
