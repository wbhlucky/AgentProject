from typing import Literal
from model.factory import chat_model
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from utils.logger_handler import logger  # 引入日志模块


class RouteQuery(BaseModel):
    """将用户查询路由到最相关的数据源或操作工具。"""

    datasource: Literal["vectorstore", "websearch", "tools"] = Field(
        ...,
        description="针对用户问题，选择将其路由至网络搜索（web search）或内部知识库（vectorstore）或外部工具操作(tools)。",
    )


llm = chat_model
structured_llm_router = llm.with_structured_output(RouteQuery)

# --- 修改后的中文提示词 ---
system = """你是一个扫地机器人客服路由专家，负责将用户问题引导至向量库（vectorstore）或网络搜索（web search）或外部工具操作(tools)。
1.向量库 (vectorstore)：包含扫地机器人的说明书、故障排查、维护保养、配网指南、耗材更换等内部专业文档。
对于涉及这些主题的问题，请使用向量库。对于其他所有问题，请使用网络搜索。
2.tools (功能工具)：涉及查询实时天气、获取当前位置、获取当前日期/时间、生成/查询个人使用报告。
3.网络搜索 (websearch)：涉及非本品牌机器的通用对比、实时天气、最新家电新闻或超出说明书范围的通用生活常识。
对于所有关于扫地机操作、报错（如红灯闪烁）、清洁建议的问题，必须使用向量库。
**优先级警告**：只要用户提到“报告”或者“统计”，无论是否涉及故障，必须分流到 tools 节点，严禁分流到 vectorstore！
注意：
- 如果用户问“今天天气怎么样”或“我的位置”，选 tools。
- 如果用户问“帮我写一份上个月的报告”，选 tools。
- 如果用户问“边刷怎么拆”，选 vectorstore。"""

route_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "{question}"),
    ]
)


# 调用日志记录
def log_question_and_route_decision(question: str, decision: str):
    """记录用户问题及路由决策"""
    logger.info(f"[log_question_and_route_decision] 用户问题: {question}")
    logger.info(f"[log_question_and_route_decision] 路由决策: {decision}")


# 调用 LLM 和路由决策
question_router = route_prompt | structured_llm_router


# 在执行路由决策时加入日志
def route_with_logging(question: str):
    """处理问题并记录日志"""
    # 获取路由决策
    decision = question_router.invoke({"question": question})

    # 记录日志
    log_question_and_route_decision(question, decision.datasource)

    return decision
