from typing import Any, Dict

from agentic_rag.graph.chains.generation import generation_chain
from agentic_rag.graph.state import GraphState
from utils.logger_handler import logger  # 引入日志模块


def generate(state: GraphState) -> Dict[str, Any]:
    """
    基于检索到的上下文生成回答。

    参数:
        state (dict): 当前的图状态（Graph State）

    返回:
        state (dict): 更新后的状态，包含生成的回答
    """

    # 记录生成过程开始
    logger.info("[generate] ---正在生成回答---")

    question = state["question"]
    documents = state["documents"]

    # 记录问题和文档信息
    logger.info(f"[generate] 用户问题: {question}")
    logger.info(f"[generate] 检索到的文档: {documents}")

    # 这里会调用你之前定义的包含“三句话以内、简洁、诚实”约束的中文 Prompt
    generation = generation_chain.invoke({"context": documents, "question": question})

    # 记录生成的回答
    logger.info(f"[generate] 生成的回答: {generation}")

    return {"documents": documents, "question": question, "generation": generation}
