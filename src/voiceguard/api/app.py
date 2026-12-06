"""FastAPI application factory. Routes stay thin: no business logic lives here."""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy import text

from voiceguard import __version__
from voiceguard.config import Settings, get_settings
from voiceguard.errors import InvalidInputError, VoiceGuardError
from voiceguard.logging_setup import (
    configure_logging,
    get_logger,
    new_correlation_id,
    reset_correlation_id,
    set_correlation_id,
)
from voiceguard.storage.db import create_db_engine, get_schema_version, init_db

log = get_logger("api")


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(cfg.log_level, cfg.log_json)
        engine = create_db_engine(cfg)
        init_db(engine)
        app.state.engine = engine
        app.state.settings = cfg
        log.info("startup complete", extra={"ruleset_version": cfg.ruleset_version})
        yield
        engine.dispose()

    app = FastAPI(title="VoiceGuard", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def correlation_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        cid = request.headers.get("X-Request-ID") or new_correlation_id()
        token = set_correlation_id(cid)
        try:
            response = await call_next(request)
        finally:
            reset_correlation_id(token)
        response.headers["X-Request-ID"] = cid
        return response

    @app.exception_handler(VoiceGuardError)
    async def domain_error_handler(_request: Request, exc: VoiceGuardError) -> JSONResponse:
        status = 422 if isinstance(exc, InvalidInputError) else 500
        return JSONResponse(
            status_code=status, content={"error": {"code": exc.code, "message": str(exc)}}
        )

    @app.get("/health")
    def health(request: Request) -> JSONResponse:
        body: dict[str, object] = {
            "version": __version__,
            "ruleset_version": cfg.ruleset_version,
        }
        try:
            engine = request.app.state.engine
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            body.update(status="ok", db="ok", schema_version=get_schema_version(engine))
            return JSONResponse(status_code=200, content=body)
        except Exception:  # health must report, never raise
            log.exception("health check failed")
            body.update(status="degraded", db="unavailable")
            return JSONResponse(status_code=503, content=body)

    return app
