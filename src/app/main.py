from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.adapters.inbound.api.v1.api import api_router
from app.adapters.inbound.mcp.mcp import mcp_server
from app.core.config import get_settings
from app.core.database import close_db_pool, init_db_pool

# mcp_server isn't used below -- it's re-exported so `mcp dev
# src/app/main.py:mcp_server` resolves (see the comment near its import).
# __all__ tells ruff's F401 that's deliberate, not a stale import.
__all__ = ["create_app", "mcp_server"]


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


# mcp_server is built in app.adapters.inbound.mcp.mcp (its tools registered
# there too, see tools/ask.py) and just re-exported here -- the same
# relationship create_app() above has with api_router, except there's no
# create_mcp_server() factory to call: mcp dev (mcp[cli]==2.3.0) has no
# --factory flag like uvicorn's, so `file:object` must already be an
# MCPServer instance. Run with `uv run mcp dev src/app/main.py:mcp_server`.