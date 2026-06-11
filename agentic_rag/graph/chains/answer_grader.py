from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from model.factory import chat_model
from pydantic import BaseModel, Field
from utils.logger_handler import logger  # 引入日志模块


class GradeAnswer(BaseModel):
    # 使用 binary_score 也可以，但我们要在 Prompt 里明确 True=Yes
    binary_score: str = Field(
        description="答案是否解决了问题, 'yes' (解决) 或 'no' (未解决)"
    )


llm = chat_model
structured_llm_grader = llm.with_structured_output(GradeAnswer)

system = """你是一名专业的问答质量评估员。
你的任务是判断生成的答案是否**真正回答**了用户的问题。

评分标准：
1. 如果回答是“我不知道”、“没有相关信息”或“文档未提及”，请务必给出 'no'。
2. 只要回答中包含实质性的知识点或操作建议，即使不完美，也请给出 'yes'。
3. 你的目标是确保用户得到了有用的信息，而不是一个礼貌的拒绝。"""

answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
    ]
)


# 调用日志记录
def log_question_and_evaluation(question: str, generation: str, grade: str):
    """记录问题、生成回答和评分"""
    logger.info(f"[log_question_and_evaluation] 用户问题: {question}")
    logger.info(f"[log_question_and_evaluation] LLM 生成的回答: {generation}")
    logger.info(f"[log_question_and_evaluation] 评分结果: {grade}")


# 调用 LLM 和评分决策
answer_grader: RunnableSequence = answer_prompt | structured_llm_grader


# 在执行评分决策时加入日志
def grade_with_logging(question: str, generation: str):
    """处理评分并记录日志"""
    # 获取评分决策
    grade = answer_grader.invoke({"question": question, "generation": generation})

    # 记录日志
    log_question_and_evaluation(question, generation, grade.binary_score)

    return grade
