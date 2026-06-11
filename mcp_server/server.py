from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from starlette.responses import JSONResponse

from fastmcp import FastMCP

from mcp_server.tools import (
    tool_calculate_relative_date,
    tool_fetch_external_data,
    tool_get_current_time_all,
    tool_get_user_id,
    tool_get_user_location,
    tool_get_weather,
    tool_knowledge_ingest,
    tool_rag_summarize,
)


load_dotenv()

mcp = FastMCP("agent-mcp-server")


@mcp.tool
def rag_summarize(query: str) -> str:
    """从向量库 + Agentic RAG 中检索并总结回答。"""

    return tool_rag_summarize(query)


@mcp.tool
def get_user_location() -> str:
    """通过高德地图 API 获取当前用户的地理位置信息（省/市/adcode）。"""

    return tool_get_user_location()


@mcp.tool
def get_weather(region: str) -> str:
    """获取指定城市名或 adcode 的实时天气信息。"""

    return tool_get_weather(region)


@mcp.tool
def get_current_time_all() -> str:
    """获取系统当前精确日期时间（YYYY-MM-DD HH:MM:SS）。"""

    return tool_get_current_time_all()


@mcp.tool
def calculate_relative_date(days_offset: int) -> str:
    """根据偏移量计算相对日期（负数代表过去，正数代表未来）。"""

    return tool_calculate_relative_date(days_offset)


@mcp.tool
def get_user_id() -> str:
    """获取一个用户 ID（演示用）。"""

    return tool_get_user_id()


@mcp.tool
def fetch_external_data(user_id: str, month: str) -> str:
    """从外部系统（CSV 模拟）获取指定用户在指定月份的使用记录（JSON 字符串）。"""

    return tool_fetch_external_data(user_id, month)


@mcp.tool
def knowledge_ingest() -> str:
    """触发知识库入库（含 MD5 去重 + 可选 BM25 索引重建），返回统计信息（JSON 字符串）。"""

    return tool_knowledge_ingest()


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(_request):
    required_env = {
        "DASHSCOPE_API_KEY": bool(os.getenv("DASHSCOPE_API_KEY")),
        "AMAP_KEY": bool(os.getenv("AMAP_KEY")),
        "TAVILY_API_KEY": bool(os.getenv("TAVILY_API_KEY")),
    }
    return JSONResponse({"ok": True, "env": required_env})


# ASGI app for HTTP/SSE deployment
app: FastAPI = mcp.http_app()

