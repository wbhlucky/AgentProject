from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from pydantic import BaseModel, Field
from model.factory import chat_model
from utils.logger_handler import logger  # 引入日志模块

llm = chat_model


class GradeHallucinations(BaseModel):
    """用于评估生成回答中是否存在幻觉的二元评分。"""

    # 注意：虽然描述改成了中文，但为了兼容 Pydantic 校验逻辑，
    # 建议保留字段名 binary_score
    binary_score: str = Field(
        description="回答是否基于事实依据，'yes' 或 'no'"
    )


structured_llm_grader = llm.with_structured_output(GradeHallucinations)

# --- 修改后的中文提示词 ---
system = """你是一个评分员，负责评估 LLM 生成的回答是否基于一组检索到的事实依据。
请给出二元评分 'yes' 或 'no'。
'yes' 表示该回答完全基于事实依据，或得到了事实依据的支持。"""

hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "事实依据集合: \n\n {documents} \n\n LLM 生成的回答: {generation}"),
    ]
)


# 调用日志记录
def log_generation_and_evaluation(documents: str, generation: str, grade: str):
    """记录生成回答和评估结果"""
    logger.info(f"[log_generation_and_evaluation] 事实依据集合: {documents}")
    logger.info(f"[log_generation_and_evaluation] LLM 生成的回答: {generation}")
    logger.info(f"[log_generation_and_evaluation] 二元评分: {grade}")


# 调用 LLM 和评分决策
hallucination_grader: RunnableSequence = hallucination_prompt | structured_llm_grader


# 在执行评分决策时加入日志
def grade_with_logging(documents: str, generation: str):
    """处理评分并记录日志"""
    # 获取评分决策
    grade = hallucination_grader.invoke({"documents": documents, "generation": generation})

    # 记录日志
    log_generation_and_evaluation(documents, generation, grade.binary_score)

    return grade
