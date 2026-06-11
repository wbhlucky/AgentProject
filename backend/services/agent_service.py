from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable, Iterator

from agentic_rag.graph.graph import app as rag_app



@lru_cache(maxsize=1)
def get_agent() -> Any:
    """
    保持向后兼容的统一入口。

    当前后端默认接入 agentic_rag 的 LangGraph 工作流，后续如果需要切换
    到其它 agent 实现，只需要替换这一层适配逻辑。
    """
    return rag_app


def _build_graph_state(prompt: str) -> dict[str, Any]:
    return {
        "question": prompt,
        "generation": "",
        "web_search": False,
        "documents": [],
        "task_type": "chat",
        "user_context": {},
        "ragas_context": [],
    }


def _extract_answer(result: Any) -> str:
    if isinstance(result, dict):
        for key in ("generation", "answer", "final_answer", "output"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    if isinstance(result, str):
        return result.strip()
    return str(result).strip()


def stream_answer(prompt: str) -> Iterable[str]:
    """
    当前先提供事件流式输出：先发送开始事件，再发送最终答案，再发送结束事件。

    这样可以先接入 SSE 链路，后续如果 graph 内部增加 token 级 stream，
    这里可以直接升级为更细粒度的输出。
    """
    agent = get_agent()
    state = _build_graph_state(prompt)

    yield "[event] start"
    result = agent.invoke(state)
    yield _extract_answer(result)
    yield "[event] done"


def answer(prompt: str) -> str:
    chunks = []
    for chunk in stream_answer(prompt):
        if chunk.startswith("[event]"):
            continue
        chunks.append(chunk)
    return "".join(chunks).strip()

