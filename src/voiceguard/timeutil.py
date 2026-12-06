"""Single source of timestamps so tests can reason about them."""

from datetime import UTC, datetime, timedelta


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string (lexicographically sortable)."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


def utc_iso_in(seconds: float) -> str:
    """UTC time `seconds` from now, same format as utc_now_iso (comparable as strings)."""
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat(timespec="microseconds")
