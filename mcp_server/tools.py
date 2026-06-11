from __future__ import annotations

import json
from typing import Any

from agent.tools import agent_tools


def _jsonable(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(val) for k, val in v.items()}
    return str(v)


def tool_rag_summarize(query: str) -> str:
    return str(agent_tools.rag_summarize.invoke({"query": query}))


def tool_get_user_location() -> str:
    return str(agent_tools.get_user_location.invoke({}))


def tool_get_weather(region: str) -> str:
    return str(agent_tools.get_weather.invoke({"region": region}))


def tool_get_current_time_all() -> str:
    return str(agent_tools.get_current_time_all.invoke({}))


def tool_calculate_relative_date(days_offset: int) -> str:
    return str(agent_tools.calculate_relative_date.invoke({"days_offset": days_offset}))


def tool_get_user_id() -> str:
    return str(agent_tools.get_user_id.invoke({}))


def tool_fetch_external_data(user_id: str, month: str) -> str:
    res = agent_tools.fetch_external_data.invoke({"user_id": user_id, "month": month})
    # 兼容当前实现可能返回 dict 或 str
    if isinstance(res, (dict, list)):
        return json.dumps(_jsonable(res), ensure_ascii=False)
    return str(res)


def tool_knowledge_ingest() -> str:
    from rag.vector_store import VectorStoreService

    stats = VectorStoreService().load_document()
    return json.dumps(_jsonable(stats), ensure_ascii=False)

