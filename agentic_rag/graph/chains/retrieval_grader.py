from langchain_core.prompts import ChatPromptTemplate
from model.factory import chat_model
from pydantic import BaseModel, Field
from utils.logger_handler import logger  # 引入日志模块

llm = chat_model


class GradeDocuments(BaseModel):
    """针对检索到的文档进行相关性检查的二元评分。"""

    binary_score: str = Field(
        description="文档与问题是否相关，'yes' 或 'no'"
    )


structured_llm_grader = llm.with_structured_output(GradeDocuments)

# --- 修改后的中文提示词 ---
system = """你是一个评分员，负责判断检索到的扫地机技术文档是否能解决用户的问题。
如果文档包含与问题相关的关键词或语义含义，请将其评为相关。
请给出二元评分 'yes' 或 'no'，以指示该文档是否与问题相关。
比如如果用户问“怎么清理边刷”，而文档提到了“边刷拆卸步骤”，评为 'yes'。
如果文档只是通用的“产品介绍”而无具体操作，评为 'no'。"""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "检索到的文档: \n\n {document} \n\n 用户问题: {question}"),
    ]
)


# 调用日志记录
def log_document_and_grade(document: str, question: str, grade: str):
    """记录文档和评分"""
    logger.info(f"[log_document_and_grade] 检索到的文档: {document}")
    logger.info(f"[log_document_and_grade] 用户问题: {question}")
    logger.info(f"[log_document_and_grade] 二元评分: {grade}")


# 调用 LLM 和评分决策
retrieval_grader = grade_prompt | structured_llm_grader


# 在执行评分决策时加入日志
def grade_with_logging(document: str, question: str):
    """处理评分并记录日志"""
    # 获取评分决策
    grade = retrieval_grader.invoke({"document": document, "question": question})

    # 记录日志
    log_document_and_grade(document, question, grade.binary_score)

    return grade
