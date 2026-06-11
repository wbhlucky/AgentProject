from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def get_rag():
    from rag.rag_service import RagSummarizeService

    return RagSummarizeService()


def summarize(query: str) -> str:
    return get_rag().rag_summarize(query)

