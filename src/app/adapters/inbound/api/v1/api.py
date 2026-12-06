from fastapi import APIRouter

from app.adapters.inbound.api.v1.routes.ask import router as ask_router
from app.adapters.inbound.api.v1.routes.health import router as health_router

api_router = APIRouter()
api_router.include_router(health_router, prefix="/health", tags=["health"])
api_router.include_router(ask_router, prefix="/ask", tags=["ask"])
