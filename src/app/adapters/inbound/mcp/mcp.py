"""MCP inbound adapter, built the same way app.adapters.inbound.api.v1.api
builds api_router: this module owns constructing and populating the
MCPServer, so app.main only ever imports an already-finished object --
include_router(api_router, ...) there, a straight re-export of mcp_server
here. No settings dependency: like api_router, mcp_server is cheap to
build and needs nothing from Settings, so it can stay a plain module-level
object instead of a create_app()-style factory."""

from __future__ import annotations

from mcp.server import MCPServer

from app.adapters.inbound.mcp.tools.ask import register as register_ask_tool

mcp_server = MCPServer("provenance")
register_ask_tool(mcp_server)
