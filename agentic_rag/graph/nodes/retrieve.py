# agentic_rag/graph/nodes/retrieve.py
from typing import Any, Dict

from agentic_rag.graph.state import GraphState
from agentic_rag.ingestion import get_vector_service
from utils.logger_handler import logger


def retrieve(state: GraphState) -> Dict[str, Any]:
    """
    执行【混合检索】+【重排序】的 Two-stage 检索流程
    """
    logger.info("[retrieve] --- 正在启动混合检索 (Hybrid Search) ---")
    question = state["question"]

    vector_service = get_vector_service()

    # 1. 步骤一：多路召回 (召回 20-30 条，保证召回率 Recall)
    # 这里直接调用封装好的 get_hybrid_retriever，它内部自动合并了 Vector 和 BM25
    hybrid_retriever = vector_service.get_hybrid_retriever()
    initial_docs = hybrid_retriever.invoke(question)

    logger.info(f"[retrieve] 混合召回完成，获取候选文档数: {len(initial_docs)}")

    # 2. 步骤二：执行重排序 (精排，保证准确率 Precision)
    # 调用你 VectorStoreService 里的 rerank 方法，利用 BGE-Reranker 打分
    # 这一步会将 initial_docs 重新排序，并只截取前 K 个（如配置里的 3-5 个）
    final_documents = vector_service.rerank(question, initial_docs)

    logger.info(f"[retrieve] 重排序完成，最终进入 LLM 的文档数: {len(final_documents)}")

    # 3. 记录效果（面试时如果你能展示这种 Trace 日志，非常加分）
    if final_documents:
        logger.info(f"[retrieve] Top 1 相关度分数: {final_documents[0].metadata.get('rerank_score', 'N/A')}")
        logger.info(f"[retrieve] 预览: {final_documents[0].page_content[:50]}...")

    return {"documents": final_documents, "question": question}