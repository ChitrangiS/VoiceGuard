import json
import logging

from voiceguard.logging_setup import (
    JsonFormatter,
    configure_logging,
    reset_correlation_id,
    set_correlation_id,
)


def _record(msg: str = "hello", **extra: object) -> logging.LogRecord:
    rec = logging.LogRecord("voiceguard.t", logging.INFO, __file__, 1, msg, (), None)
    for k, v in extra.items():
        setattr(rec, k, v)
    return rec


def test_json_output_includes_extras_and_correlation_id() -> None:
    token = set_correlation_id("abc123")
    try:
        out = json.loads(JsonFormatter().format(_record(submission_id=7)))
    finally:
        reset_correlation_id(token)
    assert out["msg"] == "hello" and out["level"] == "INFO"
    assert out["correlation_id"] == "abc123" and out["submission_id"] == 7


def test_no_correlation_id_when_unset() -> None:
    assert "correlation_id" not in json.loads(JsonFormatter().format(_record()))


def test_exception_is_serialised() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        rec = _record()
        rec.exc_info = sys.exc_info()
    assert "boom" in json.loads(JsonFormatter().format(rec))["exc"]


def test_configure_logging_is_idempotent() -> None:
    configure_logging("INFO", True)
    configure_logging("INFO", True)
    tagged = [h for h in logging.getLogger().handlers if getattr(h, "_voiceguard_handler", False)]
    assert len(tagged) == 1
