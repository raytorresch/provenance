from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.adapters.inbound.api.v1.api import api_router
from app.core.config import get_settings
from app.core.database import close_db_pool, init_db_pool


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    await init_db_pool()
    yield
    await close_db_pool()


def create_app() -> FastAPI:
    """Builds and returns the FastAPI app. Settings is read here, inside
    create_app(), not at module import time: importing app.main (a test
    wiring up its own app via dependency_overrides, a script inspecting
    routes, ...) must not itself require a configured VECTOR_DB_URL --
    only actually building an app should. There's deliberately no
    module-level `app` to import; run this with
    `uvicorn app.main:create_app --factory`."""
    settings = get_settings()
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        lifespan=lifespan,
    )
    app.include_router(api_router, prefix=settings.API_V1_STR)
    return app
