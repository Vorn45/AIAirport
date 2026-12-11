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

    # --- API hardening ---
    # If set, every /api request (except /api/health) must carry this token as
    # `Authorization: Bearer <token>`, `X-API-Token: <token>`, or `?token=<token>` (for SSE).
    agentctl_api_token: str = ""
    # Comma-separated browser origins allowed to call the API (CORS).
    agentctl_allowed_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000"
    )
    agentctl_max_upload_bytes: int = 15_000_000

    # --- Execution limits ---
    # "allowlist" restricts the Staff `run_command` skill to known dev tools and blocks shell
    # chaining/redirection. "open" restores unrestricted shell commands (not recommended).
    agentctl_run_command_policy: str = "allowlist"
    agentctl_verify_timeout: int = 60
    agentctl_cli_timeout: int = 180

    def allowed_origins(self) -> list[str]:
        return [o.strip() for o in self.agentctl_allowed_origins.split(",") if o.strip()]

    def state_path(self, base_dir: Path | None = None) -> Path:
        """Return resolved directory path for storing runs, locks, and team config."""
        raw = Path(self.agentctl_state_dir)
        if raw.is_absolute():
            return raw
        root = base_dir or Path.cwd()
        return (root / raw).resolve()


settings = Settings()
