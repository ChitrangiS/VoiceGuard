from collections.abc import Iterator

import pytest
from sqlalchemy import Engine

from voiceguard.config import Settings
from voiceguard.storage.db import create_db_engine, init_db


@pytest.fixture
def settings(tmp_path) -> Settings:  # type: ignore[no-untyped-def]
    return Settings(database_url=f"sqlite:///{tmp_path}/test.db", log_json=False)


@pytest.fixture
def engine(settings: Settings) -> Iterator[Engine]:
    eng = create_db_engine(settings)
    init_db(eng)
    yield eng
    eng.dispose()
