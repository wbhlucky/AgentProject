from typing import List, TypedDict
from langchain_core.documents import Document


class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: question
        generation: LLM generation
        web_search: whether to add search
        documents: list of documents
    """

    question: str
    generation: str
    web_search: bool
    documents: List[Document]
    # 新增：记录当前决策要执行的任务类型
    task_type: str
    user_context: dict  # 新增：存储用户 ID、位置等信息
    # 新增：专门给 Ragas 准备的字符串上下文列表
    ragas_context: List[str]
