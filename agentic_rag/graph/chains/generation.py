from langchainhub.client import Client
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from model.factory import chat_model
from utils.logger_handler import logger  # 引入日志模块

# 1. 手动定义 Prompt（中文版）
# 保持了 rlm/rag-prompt 的核心逻辑
template = """你是一个扫地机器人专业智能客服。
请使用检索到的背景信息来回答问题。
如果你不知道答案，直接说不知道即可，不要试图编造答案。
回答限制在三句话以内，并保持简洁。
问题: {question} 
背景信息: {context} 
回答:"""

prompt = ChatPromptTemplate.from_template(template)


# 调用日志记录
def log_question_and_response(question: str, context: str, response: str):
    """记录问题、背景信息和生成的回答"""
    logger.info(f"[log_question_and_response] 问题: {question}")
    logger.info(f"[log_question_and_response] 背景信息: {context}")
    logger.info(f"[log_question_and_response] 生成的回答: {response}")


# 后续代码保持不变
llm = chat_model
generation_chain = prompt | llm | StrOutputParser()


# 在生成回答时加入日志
def generate_with_logging(question: str, context: str):
    """生成回答并记录日志"""
    # 获取生成的回答
    response = generation_chain.invoke({"question": question, "context": context})

    # 记录日志
    log_question_and_response(question, context, response)

    return response
