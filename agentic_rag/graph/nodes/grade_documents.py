from typing import Any, Dict

from agentic_rag.graph.chains.retrieval_grader import retrieval_grader
from agentic_rag.graph.state import GraphState
from utils.logger_handler import logger  # 引入日志模块


def grade_documents(state: GraphState) -> Dict[str, Any]:
    """
    确定检索到的文档是否与问题相关。
    如果任何文档不相关，我们将设置一个标志位以运行网络搜索。

    参数:
        state (dict): 当前的图状态（Graph State）

    返回:
        state (dict): 过滤掉不相关文档并更新 web_search 状态
    """

    # 记录文档检查开始
    logger.info("[grade_documents] ---检查文档与问题的相关性---")

    question = state["question"]
    documents = state["documents"]

    # 记录问题和文档数量
    logger.info(f"[grade_documents] 用户问题: {question}")
    logger.info(f"[grade_documents] 检索到的文档数量: {len(documents)}")

    filtered_docs = []
    web_search = False

    for d in documents:
        # 记录文档评分前
        logger.info(f"[grade_documents] 正在评分文档: {d.page_content[:100]}...")  # 只打印文档的前100个字符

        # 这里的调用逻辑与你之前修改的中文版 retrieval_grader 完美衔接
        score = retrieval_grader.invoke(
            {"question": question, "document": d.page_content}
        )
        grade = score.binary_score

        # 记录评分结果
        logger.info(f"[grade_documents] 评分结果: {grade}")

        if grade.lower() == "yes":
            logger.info("[grade_documents] ---评分: 文档相关---")
            filtered_docs.append(d)
        else:
            logger.info("[grade_documents] ---评分: 文档不相关---")
            # 只要有一个文档不相关，就标记需要通过 web_search 补充信息
            web_search = True
            continue

    # 记录最终结果
    logger.info(f"[grade_documents] 过滤后的文档数量: {len(filtered_docs)}")
    logger.info(f"[grade_documents] 是否需要进行 web_search: {web_search}")

    return {"documents": filtered_docs, "question": question, "web_search": web_search}
