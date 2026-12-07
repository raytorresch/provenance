from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import get_sqlalchemy_url

# Settings.VECTOR_DB_URL has no default (see app.core.config) -- on a clean
# clone, with no .env and no real env var, get_settings() raises a
# ValidationError the moment anything calls it, which now includes every
# test that builds an app via app.main.create_app() (see its docstring for
# why Settings is read there, not at import time), not just the DB
# integration tests under tests/integration/.
#
# The fallback below only fires inside the `except` -- it must NOT be an
# unconditional os.environ.setdefault() before this. A real VECTOR_DB_URL
# set only in .env (not exported into the shell) is invisible to
# os.environ, so setdefault() would see the key as "absent" and inject the
# dummy value into os.environ regardless -- and pydantic-settings resolves
# an actual environment variable *before* its own .env file, so that dummy
# would silently outrank and replace a perfectly real .env value for the
# whole session. That's exactly what broke every tests/integration/ test
# against a real local Postgres the first time this was tried. Only
# setting the fallback after get_settings() has already failed to resolve
# a real one guarantees a real .env/env var always wins.
try:
    get_settings()
except ValidationError:
    os.environ.setdefault("VECTOR_DB_URL", "postgresql://u:p@localhost/db")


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
