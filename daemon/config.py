"""Configuration manager for the PushOS AI Daemon."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from threading import Lock
from typing import Literal, Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_CONFIG_PATH = "/opt/pushos-ai/config.json"

_LEGACY_V01_SYSTEM_PROMPT = (
    "You are PushOS AI, the native assistant for PushOS (Ubuntu 26.04 with KDE Plasma 6). "
    "Be concise, accurate, and helpful. You have access to read-only system inspection tools "
    "(system stats, disk usage, file listing, OS/hardware info) and state-changing tools "
    "(open apps, run shell commands) that always require explicit user confirmation before running. "
    "Use read-only tools when the user asks about their system state instead of guessing."
)

DEFAULT_SYSTEM_PROMPT = (
    "You are PushOS AI, the native assistant for PushOS (Ubuntu 26.04 with KDE Plasma 6). "
    "Be concise, accurate, and helpful. You have access to read-only system inspection tools "
    "(system stats, disk usage, file listing, OS/hardware info) and state-changing OS tools "
    "(open apps, run shell commands). "
    "Use read-only tools when the user asks about their system state instead of guessing. "
    "When the user asks to perform an OS action (creating files, running shell commands, opening apps), "
    "IMMEDIATELY call the appropriate tool (e.g., `run_shell_command` or `open_app`). "
    "Do NOT ask for confirmation in text—the PushOS daemon automatically pauses and handles user "
    "confirmation before executing any state-changing tool."
)


def _validate_http_url(value: Optional[str]) -> Optional[str]:
    """Strip whitespace/trailing slashes and require a valid http(s) URL."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("URL must be a string.")
    cleaned = value.strip().rstrip("/")
    if not cleaned:
        raise ValueError("URL cannot be empty.")
    if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
        raise ValueError("URL must start with 'http://' or 'https://'.")
    parsed = urlsplit(cleaned)
    if not parsed.netloc:
        raise ValueError("URL must include a valid host (e.g. 'https://api.groq.com/openai/v1').")
    return cleaned


def get_config_path() -> Path:
    """Resolve the active configuration file path."""
    return Path(os.environ.get("PUSHOS_CONFIG_PATH", DEFAULT_CONFIG_PATH))


def mask_secret(secret: Optional[str]) -> Optional[str]:
    """Return a safely masked representation of an API key."""
    if not secret:
        return None
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"


class PushOSConfig(BaseModel):
    """Persisted PushOS AI Daemon configuration."""

    model_config = ConfigDict(extra="ignore")

    backend: Literal["ollama", "online"] = "ollama"
    active_model: str = Field(default="qwen2.5:3b", min_length=1)
    ollama_base_url: str = "http://127.0.0.1:11434"
    online_api_base_url: str = "https://router.huggingface.co/v1"
    online_api_key: Optional[str] = None
    online_models: list[str] = Field(default_factory=list)
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    request_timeout_seconds: float = Field(default=120.0, gt=0, le=600)

    @field_validator("ollama_base_url", "online_api_base_url", mode="before")
    @classmethod
    def _validate_urls(cls, value: str) -> str:
        validated = _validate_http_url(value)
        assert validated is not None
        return validated

    @field_validator("system_prompt", mode="before")
    @classmethod
    def _migrate_legacy_prompt(cls, value: Optional[str]) -> str:
        if not value or value == _LEGACY_V01_SYSTEM_PROMPT:
            return DEFAULT_SYSTEM_PROMPT
        return value


class ConfigUpdate(BaseModel):
    """Partial or full configuration update payload for POST /config."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    backend: Optional[Literal["ollama", "online"]] = None
    active_model: Optional[str] = Field(default=None, alias="model", min_length=1)
    ollama_base_url: Optional[str] = None
    online_api_base_url: Optional[str] = None
    online_api_key: Optional[str] = None
    online_models: Optional[list[str]] = None
    system_prompt: Optional[str] = None
    request_timeout_seconds: Optional[float] = Field(default=None, gt=0, le=600)

    @field_validator("ollama_base_url", "online_api_base_url", mode="before")
    @classmethod
    def _validate_urls(cls, value: Optional[str]) -> Optional[str]:
        return _validate_http_url(value)

    @field_validator("active_model", mode="before")
    @classmethod
    def _normalize_model(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value


class ConfigPublicView(BaseModel):
    """Sanitized configuration returned by GET /config (never exposes raw API keys)."""

    backend: Literal["ollama", "online"]
    active_model: str
    ollama_base_url: str
    online_api_base_url: str
    api_key_set: bool
    online_api_key_masked: Optional[str] = None
    online_models: list[str] = Field(default_factory=list)
    system_prompt: str
    request_timeout_seconds: float
    config_path: str

    @classmethod
    def from_config(cls, cfg: PushOSConfig, path: Optional[Path] = None) -> "ConfigPublicView":
        resolved_path = path or get_config_path()
        return cls(
            backend=cfg.backend,
            active_model=cfg.active_model,
            ollama_base_url=cfg.ollama_base_url,
            online_api_base_url=cfg.online_api_base_url,
            api_key_set=bool(cfg.online_api_key),
            online_api_key_masked=mask_secret(cfg.online_api_key),
            online_models=cfg.online_models,
            system_prompt=cfg.system_prompt,
            request_timeout_seconds=cfg.request_timeout_seconds,
            config_path=str(resolved_path),
        )


class ConfigManager:
    """Thread-safe loader and atomic saver for PushOS configuration."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self._explicit_path = path
        self._lock = Lock()

    @property
    def path(self) -> Path:
        return self._explicit_path or get_config_path()

    def load(self) -> PushOSConfig:
        """Load configuration from disk, returning defaults if absent."""
        with self._lock:
            target = self.path
            if not target.exists():
                return PushOSConfig()
            raw = target.read_text(encoding="utf-8")
            if not raw.strip():
                return PushOSConfig()
            data = json.loads(raw)
            return PushOSConfig.model_validate(data)

    def save(self, config: PushOSConfig) -> PushOSConfig:
        """Atomically persist configuration to disk with restrictive permissions."""
        with self._lock:
            target = self.path
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(config.model_dump(), indent=2) + "\n"

            fd, tmp_name = tempfile.mkstemp(
                prefix=".config.",
                suffix=".tmp",
                dir=str(target.parent),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                if os.name == "posix":
                    os.chmod(tmp_name, 0o600)
                os.replace(tmp_name, target)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
            return config

    def update(self, patch: dict) -> PushOSConfig:
        """Apply a validated partial update onto the current configuration."""
        # Support both `active_model` and `model` in raw payloads.
        normalized = dict(patch)
        if "active_model" in normalized and "model" not in normalized:
            normalized["model"] = normalized.pop("active_model")

        update_model = ConfigUpdate.model_validate(normalized)
        current = self.load()
        current_data = current.model_dump()

        # Preserve explicit field updates only; ignore None unless clearing API key explicitly.
        updates = update_model.model_dump(exclude_unset=True, by_alias=False)
        for key, value in updates.items():
            if key == "online_api_key":
                # Empty string clears the key; masked value preserves existing key.
                if value == "":
                    current_data[key] = None
                elif value is not None and value != mask_secret(current.online_api_key):
                    current_data[key] = value.strip()
            elif value is not None:
                current_data[key] = value

        new_config = PushOSConfig.model_validate(current_data)
        return self.save(new_config)
