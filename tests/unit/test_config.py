import pytest
from pydantic import ValidationError

from voiceguard.config import Settings


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DATABASE_URL", "LOG_LEVEL", "LOG_JSON", "RULESET_VERSION"):
        monkeypatch.delenv(f"VOICEGUARD_{name}", raising=False)
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.database_url.startswith("sqlite:///")
    assert s.log_level == "INFO"
    assert s.ruleset_version == "0.1.0"


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICEGUARD_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("VOICEGUARD_RULESET_VERSION", "9.9.9")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.log_level == "DEBUG"
    assert s.ruleset_version == "9.9.9"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"log_level": "TRACE"},
        {"database_url": "postgresql://x/y"},
        {"ruleset_version": ""},
        {"sqlite_busy_timeout_ms": -1},
    ],
)
def test_invalid_settings_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **kwargs)  # type: ignore[call-arg]


def test_settings_are_immutable() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        s.log_level = "ERROR"  # type: ignore[misc]
