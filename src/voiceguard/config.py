"""Configuration, loaded from VOICEGUARD_* environment variables (or a local .env).

Only settings that are actually used are defined; new ones are added with the phase
that needs them so the surface stays honest.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VOICEGUARD_", env_file=".env", extra="ignore", frozen=True
    )

    database_url: str = "sqlite:///data/voiceguard.db"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True
    # Bump whenever detection rules/model change: it is part of the idempotency key, so
    # re-evaluating under a new ruleset is a distinct, auditable evaluation.
    ruleset_version: str = Field(default="0.1.0", min_length=1, max_length=32)
    sqlite_busy_timeout_ms: int = Field(default=5000, ge=0, le=60_000)

    policy_pack_path: str = "policies/default_policy_pack.yaml"
    models_dir: str = "data/models"  # trained ML artifacts (reproducible, git-ignored)

    # Ingestion limits. Exceeding one REJECTS the record visibly (never silent truncation:
    # truncating could hide the very violation we are looking for).
    max_turns: int = Field(default=2000, ge=1, le=100_000)
    max_turn_chars: int = Field(default=20_000, ge=1, le=1_000_000)
    max_payload_chars: int = Field(default=2_000_000, ge=1_000, le=50_000_000)

    # Processing. A claimed job carries a lease; an expired lease means the worker is
    # presumed dead and the job is requeued (or FAILED once attempts are exhausted).
    max_attempts: int = Field(default=3, ge=1, le=10)
    lease_seconds: int = Field(default=120, ge=1, le=3600)
    batch_size: int = Field(default=100, ge=1, le=5000)

    @field_validator("database_url")
    @classmethod
    def _sqlite_only(cls, value: str) -> str:
        # Postgres is the documented 10x remediation, not a supported backend yet.
        if not value.startswith("sqlite:///"):
            raise ValueError("only sqlite:/// URLs are supported in this version")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
