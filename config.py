"""Resolve provider and search settings without changing the process environment."""

import os
import re
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, SecretStr

from tools.errors import ServiceError

DEFAULT_MODEL = "openai/gpt-oss-120b"
ENV_FILE = Path(__file__).with_name(".env")


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    gemini_model: str = "gemini-3.1-flash-lite"
    google_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    groq_model: str = DEFAULT_MODEL

    @property
    def model(self) -> str:
        return getattr(self, self.provider + "_model")


def load_settings(secrets: Mapping | None = None, *, require_keys: bool = True) -> Settings:
    """Look up each value in the environment, Streamlit secrets, then local .env."""
    local = dotenv_values(ENV_FILE, interpolate=False) if ENV_FILE.is_file() else {}

    def lookup(name: str) -> str:
        value = os.environ.get(name)
        if not value and secrets is not None:
            try:
                value = secrets.get(name)
            except FileNotFoundError:
                pass  # Streamlit raises this when running locally without secrets.toml.
        return str(value or local.get(name) or "").strip()

    provider = (lookup("LLM_PROVIDER") or "ollama").lower()
    if provider not in {"ollama", "groq", "gemini"}:
        raise ServiceError("Set LLM_PROVIDER to ollama, groq or gemini.")
    base = (lookup("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
    if provider == "ollama":
        try:
            parsed = urlsplit(base)
            is_loopback = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
            valid = parsed.scheme in {"http", "https"} and parsed.port != 0
        except ValueError:
            is_loopback = valid = False
        if not is_loopback or not valid or parsed.username or parsed.query or parsed.fragment:
            raise ServiceError("Set OLLAMA_BASE_URL to your local Ollama server.")
    names = {"ollama": [], "groq": ["GROQ_API_KEY"], "gemini": ["GOOGLE_API_KEY"]}[provider] + ["TAVILY_API_KEY"]
    keys = {name.lower(): lookup(name) for name in names}
    missing = [name.upper() for name, value in keys.items() if not value or value.lower().startswith("your_")]
    if missing and require_keys:
        raise ServiceError("Set " + " and ".join(missing) + " in your .env file or Streamlit secrets, then try again.")
    settings = Settings(
        provider=provider,
        ollama_base_url=base,
        ollama_model=lookup("OLLAMA_MODEL") or "qwen2.5:7b",
        groq_model=lookup("GROQ_MODEL") or DEFAULT_MODEL,
        gemini_model=lookup("GEMINI_MODEL") or "gemini-3.1-flash-lite",
        **keys,
    )
    if not re.fullmatch(r"[A-Za-z0-9._:/-]+", settings.model) or (provider == "ollama" and settings.model.endswith((":cloud","-cloud"))):
        raise ServiceError("Check the selected model ID. Ollama requires a locally installed model.")
    return settings
