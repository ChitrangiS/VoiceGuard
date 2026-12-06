import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from voiceguard.api.app import create_app
from voiceguard.cli import main
from voiceguard.config import Settings, get_settings
from voiceguard.errors import InvalidInputError, VoiceGuardError


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    app = create_app(settings)

    @app.get("/_raise_input")
    def _raise_input() -> None:
        raise InvalidInputError("bad record")

    @app.get("/_raise_domain")
    def _raise_domain() -> None:
        raise VoiceGuardError("internal")

    with TestClient(app) as c:
        yield c


def test_health_ok(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["db"] == "ok" and body["schema_version"] == 2


def test_request_id_is_generated_and_echoed(client: TestClient) -> None:
    assert client.get("/health").headers["X-Request-ID"]
    assert (
        client.get("/health", headers={"X-Request-ID": "trace-1"}).headers["X-Request-ID"]
        == "trace-1"
    )


def test_domain_errors_map_to_structured_responses(client: TestClient) -> None:
    r = client.get("/_raise_input")
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_input"
    r = client.get("/_raise_domain")
    assert r.status_code == 500 and r.json()["error"]["code"] == "voiceguard_error"


def test_health_reports_degraded_instead_of_raising(client: TestClient) -> None:
    client.app.state.engine = object()  # type: ignore[attr-defined]  # simulate dead DB
    r = client.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "degraded"


def test_cli_check_and_verify_audit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys: pytest.CaptureFixture[str],  # type: ignore[no-untyped-def]
) -> None:
    monkeypatch.setenv("VOICEGUARD_DATABASE_URL", f"sqlite:///{tmp_path}/cli.db")
    get_settings.cache_clear()
    try:
        assert main(["check"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert (
            report["audit_chain_ok"] is True
            and report["integrity_ok"] is True
            and report["schema_version"] == 2
        )
        assert main(["verify-audit"]) == 0
    finally:
        get_settings.cache_clear()
