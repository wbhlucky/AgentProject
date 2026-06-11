from __future__ import annotations

from threading import Lock

from rag.vector_store import VectorStoreService
from utils.logger_handler import logger

# 仅保留轻量单例管理，避免在 import 阶段触发重型初始化/网络下载/全量入库。
_vector_service: VectorStoreService | None = None
_vector_service_lock = Lock()


def get_vector_service() -> VectorStoreService:
    """
    线程安全懒加载 VectorStoreService。

    设计目标：
    1. 避免模块导入即执行重型逻辑（阻塞首问）
    2. 仅在真正需要检索时初始化
    3. 初始化失败时抛出异常，让上层统一兜底
    """
    global _vector_service

    if _vector_service is not None:
        return _vector_service

    with _vector_service_lock:
        if _vector_service is not None:
            return _vector_service

        logger.info("[vector_service_initialization] --- 初始化 VectorStoreService 服务（懒加载）---")
        _vector_service = VectorStoreService()
        return _vector_service


def ensure_knowledge_ingested() -> dict:
    """
    显式触发知识库扫描与入库。
    给管理端/手动任务调用，避免在请求路径上隐式执行重任务。
    """
    service = get_vector_service()
    logger.info("[data_ingestion] --- 开始扫描文件并存入向量库 ---")
    return service.load_document()
