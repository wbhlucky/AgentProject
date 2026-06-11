from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def get_vector_store():
    from rag.vector_store import VectorStoreService

    return VectorStoreService()


def ingest() -> dict:
    return get_vector_store().load_document()

