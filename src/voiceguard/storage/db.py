"""Engine creation and schema initialisation (SQLite, WAL)."""

from pathlib import Path

from sqlalchemy import Engine, create_engine, event, insert, select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import make_url

from voiceguard.config import Settings
from voiceguard.errors import ConfigurationError
from voiceguard.storage.schema import SCHEMA_VERSION, metadata, schema_meta


def create_db_engine(settings: Settings) -> Engine:
    database = make_url(settings.database_url).database
    if database and database != ":memory:":
        Path(database).parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(settings.database_url)
    busy_timeout = settings.sqlite_busy_timeout_ms

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_connection, _record):  # type: ignore[no-untyped-def]
        # Take transaction control away from the driver so we can issue BEGIN IMMEDIATE.
        dbapi_connection.isolation_level = None
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute(f"PRAGMA busy_timeout={int(busy_timeout)}")
        cursor.close()

    @event.listens_for(engine, "begin")
    def _on_begin(connection):  # type: ignore[no-untyped-def]
        # BEGIN IMMEDIATE takes the write lock up front. Read-modify-write sequences
        # (e.g. "read last audit hash, insert next entry") are therefore serialised and
        # cannot interleave across workers. Trade-off: one writer at a time.
        connection.exec_driver_sql("BEGIN IMMEDIATE")

    return engine


def init_db(engine: Engine) -> None:
    """Create tables, apply additive migrations, and reject incompatible schemas."""
    metadata.create_all(engine)
    with engine.begin() as conn:
        found = conn.execute(
            select(schema_meta.c.value).where(schema_meta.c.key == "schema_version")
        ).scalar_one_or_none()
        if found is None:
            conn.execute(
                sqlite_insert(schema_meta).values(key="schema_version", value=str(SCHEMA_VERSION))
            )
        elif int(found) not in (1, SCHEMA_VERSION):
            raise ConfigurationError(f"database schema v{found} != expected v{SCHEMA_VERSION}")

        # Triggers add enforcement to existing v1 tables without rebuilding user data.
        conn.exec_driver_sql(
            "CREATE TRIGGER IF NOT EXISTS submissions_processing_lease_insert "
            "BEFORE INSERT ON submissions "
            "WHEN NEW.status = 'PROCESSING' AND "
            "(NEW.lease_expires_at IS NULL OR NEW.lease_expires_at NOT GLOB "
            "'[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:"
            "[0-9][0-9].[0-9][0-9][0-9][0-9][0-9][0-9]+00:00' "
            "OR julianday(NEW.lease_expires_at) IS NULL "
            "OR julianday(NEW.lease_expires_at) <= julianday('now')) "
            "BEGIN SELECT RAISE(ABORT, 'PROCESSING requires a future lease'); END"
        )
        conn.exec_driver_sql(
            "CREATE TRIGGER IF NOT EXISTS submissions_processing_lease_update "
            "BEFORE UPDATE OF status, lease_expires_at ON submissions "
            "WHEN NEW.status = 'PROCESSING' AND "
            "(NEW.lease_expires_at IS NULL OR NEW.lease_expires_at NOT GLOB "
            "'[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:"
            "[0-9][0-9].[0-9][0-9][0-9][0-9][0-9][0-9]+00:00' "
            "OR julianday(NEW.lease_expires_at) IS NULL "
            "OR (OLD.status != 'PROCESSING' "
            "AND julianday(NEW.lease_expires_at) <= julianday('now'))) "
            "BEGIN SELECT RAISE(ABORT, 'PROCESSING requires a future lease'); END"
        )
        if found is not None and int(found) == 1:
            conn.execute(
                update(schema_meta)
                .where(schema_meta.c.key == "schema_version")
                .values(value=str(SCHEMA_VERSION))
            )

    found_version = get_schema_version(engine)
    if found_version != SCHEMA_VERSION:
        raise ConfigurationError(f"database schema v{found_version} != expected v{SCHEMA_VERSION}")


def get_schema_version(engine: Engine) -> int:
    with engine.connect() as conn:
        value = conn.execute(
            select(schema_meta.c.value).where(schema_meta.c.key == "schema_version")
        ).scalar_one_or_none()
    return int(value) if value is not None else -1


__all__ = ["create_db_engine", "init_db", "get_schema_version", "insert"]
