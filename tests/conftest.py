from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

# Settings.VECTOR_DB_URL has no default (see app.core.config) -- on a clean
# clone, with no .env and no real env var, get_settings() raises a
# ValidationError the moment anything calls it, which now includes every
# test that builds an app via app.main.create_app() (see its docstring for
# why Settings is read there, not at import time), not just the DB
# integration tests under tests/integration/. setdefault() only fills the
# gap: a real VECTOR_DB_URL (.env, or an actual env var) still wins, and
# this dummy value is never meant to be a reachable database -- tests that
# actually need one already use the db_session fixture below, which opens
# its own real connection and fails loudly if that URL isn't real. This
# must run before anything imports get_settings() (it's @lru_cache'd, so
# whichever value is in the environment on its first call wins for the
# rest of the process) -- conftest.py is collected before any test module,
# so module scope here is early enough.
os.environ.setdefault("VECTOR_DB_URL", "postgresql://u:p@localhost/db")

from app.core.database import get_sqlalchemy_url


@pytest.fixture
def db_session() -> Iterator[Session]:
    engine = create_engine(get_sqlalchemy_url())
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()
        engine.dispose()
