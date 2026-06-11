from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import Any

from backend.core.settings import settings


class MCPBridgeError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def get_mcp_mode() -> str:
    return settings.mcp_mode


@lru_cache(maxsize=1)
def get_mcp_base_url() -> str:
    return settings.mcp_server_base_url.rstrip("/")


@lru_cache(maxsize=1)
def _local_tools():
    from mcp_server import tools as local_tools

    return local_tools


async def _call_mcp_tool(tool_name: str, arguments: dict[str, Any] | None = None) -> Any:
    try:
        from fastmcp import Client
    except Exception as exc:  # pragma: no cover - import/runtime guard
        raise MCPBridgeError(f"无法导入 fastmcp 客户端: {exc}") from exc

    args = arguments or {}
    try:
        async with Client(get_mcp_base_url()) as client:
            result = await client.call_tool(tool_name, args)
    except Exception as exc:
        raise MCPBridgeError(f"MCP HTTP 调用失败: {exc}") from exc

    if hasattr(result, "data"):
        return result.data
    return result


def _call_mcp_tool_sync(tool_name: str, arguments: dict[str, Any] | None = None) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_call_mcp_tool(tool_name, arguments))

    raise MCPBridgeError(
        "当前环境已存在运行中的事件循环，无法同步调用 MCP。"
        "请将调用方改为异步，或在独立线程中调用。"
    )


def rag_summarize(query: str) -> str:
    if get_mcp_mode() == "http":
        data = _call_mcp_tool_sync("rag_summarize", {"query": query})
        return str(data)
    return str(_local_tools().tool_rag_summarize(query))


def get_user_location() -> str:
    if get_mcp_mode() == "http":
        data = _call_mcp_tool_sync("get_user_location")
        return str(data)
    return str(_local_tools().tool_get_user_location())


def get_weather(region: str) -> str:
    if get_mcp_mode() == "http":
        data = _call_mcp_tool_sync("get_weather", {"region": region})
        return str(data)
    return str(_local_tools().tool_get_weather(region))


def get_current_time_all() -> str:
    if get_mcp_mode() == "http":
        data = _call_mcp_tool_sync("get_current_time_all")
        return str(data)
    return str(_local_tools().tool_get_current_time_all())


def calculate_relative_date(days_offset: int) -> str:
    if get_mcp_mode() == "http":
        data = _call_mcp_tool_sync("calculate_relative_date", {"days_offset": days_offset})
        return str(data)
    return str(_local_tools().tool_calculate_relative_date(days_offset))


def get_user_id() -> str:
    if get_mcp_mode() == "http":
        data = _call_mcp_tool_sync("get_user_id")
        return str(data)
    return str(_local_tools().tool_get_user_id())


def fetch_external_data(user_id: str, month: str) -> str:
    if get_mcp_mode() == "http":
        data = _call_mcp_tool_sync("fetch_external_data", {"user_id": user_id, "month": month})
        return str(data)
    return str(_local_tools().tool_fetch_external_data(user_id, month))


def knowledge_ingest() -> str:
    if get_mcp_mode() == "http":
        data = _call_mcp_tool_sync("knowledge_ingest")
        return str(data)
    return str(_local_tools().tool_knowledge_ingest())
