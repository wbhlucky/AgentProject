from typing import Any, Dict, List
from langchain_core.messages import HumanMessage, ToolMessage
from agentic_rag.graph.state import GraphState
from langchain_core.documents import Document
from model.factory import chat_model
from utils.logger_handler import logger  # 引入日志模块


def execute_tools(state: GraphState) -> Dict[str, Any]:
    """
    智能工具执行节点：它不仅仅是执行一个函数，
    而是根据当前状态，自主决定执行哪些工具来补全信息。
    """
    from agent.tools.agent_tools import (
        get_user_id, fetch_external_data, fill_context_for_report,
        get_current_time_all, calculate_relative_date,
        get_user_location, get_weather, rag_summarize
    )

    # 定义工具列表
    tools = [
        get_user_id, fetch_external_data, fill_context_for_report,
        get_current_time_all, calculate_relative_date,
        get_user_location, get_weather, rag_summarize
    ]

    # 将工具绑定到模型
    llm_with_tools = chat_model.bind_tools(tools)

    # 记录工具中心启动
    logger.info("[execute_tools] --- 正在进入智能工具中心 (Smart Tool Hub) ---")

    question = state["question"]

    # 存储工具产生的输出
    tool_outputs = []

    # --- 核心修改：报告逻辑优先级控制 ---
    # 如果用户提到了“报告”，强制首先触发 fill_context_for_report
    # 这会触发你 middleware.py 中的逻辑：request.runtime.context["report"] = True
    if "报告" in question:
        logger.info("[execute_tools] --- 检测到报告请求：强制注入报告上下文 ---")
        fill_context_for_report.invoke({})  # 执行注入动作
        tool_outputs.append("系统提示：已成功切换至‘报告生成’专用上下文模式。")

    # 构造当前对话的上下文（如果之前有 documents，也喂给模型参考）
    context = f"用户问题: {question}\n"
    if state.get("documents"):
        context += f"当前掌握的资料: {state['documents']}\n"
    if tool_outputs:
        context += f"当前系统状态: {tool_outputs[0]}\n"

    # 记录上下文信息
    logger.info(f"[execute_tools] 当前上下文: {context}")

    # 1. 让 LLM 思考第一步该调什么工具
    # 注意：这里我们给模型一个明确的指令，要求它输出工具调用
    response = llm_with_tools.invoke([HumanMessage(content=context)])

    # 记录 LLM 的响应
    logger.info(f"[execute_tools] LLM 响应: {response.content}")

    # 2. 循环处理工具调用（处理依赖关系，如：位置 -> 天气）
    # 为防止死循环，限制最多 3 次内部迭代
    for i in range(3):
        if not response.tool_calls:
            break

        logger.info(
            f"[execute_tools] --- 内部思考迭代 {i + 1}: 决定调用工具 {[t['name'] for t in response.tool_calls]} ---")

        # 执行所有识别到的工具调用
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            # 找到对应的函数并执行
            available_tools = {
                "get_user_id": get_user_id,
                "fetch_external_data": fetch_external_data,
                "fill_context_for_report": fill_context_for_report,
                "get_current_time_all": get_current_time_all,
                "calculate_relative_date": calculate_relative_date,
                "get_user_location": get_user_location,
                "get_weather": get_weather,
                "rag_summarize": rag_summarize
            }

            func = available_tools.get(tool_name)
            if func:
                result = func.invoke(tool_args)
                logger.info(f"[execute_tools] --- 工具 [{tool_name}] 返回结果: {result} ---")
                tool_outputs.append(f"工具[{tool_name}]结果: {result}")

        # 将结果反馈给模型，看它是否需要下一步操作
        # 构建消息流，包含之前的调用和结果
        messages = [
            HumanMessage(content=context),
            response
        ]
        for tool_call, output in zip(response.tool_calls, tool_outputs[-len(response.tool_calls):]):
            messages.append(ToolMessage(content=str(output), tool_call_id=tool_call["id"]))

        response = llm_with_tools.invoke(messages)

        # 记录新的 LLM 响应
        logger.info(f"[execute_tools] LLM 新的响应: {response.content}")

    # 3. 将工具执行的所有结果整合。
    # 这里我们把工具结果封装成 Document 形式，方便后续 generate 节点统一处理
    new_docs = [Document(page_content="\n".join(tool_outputs), metadata={"source": "tools"})]
    # 如果原本已有 documents（来自 RAG），则合并
    current_docs = state.get("documents") or []
    current_docs.extend(new_docs)

    # 记录最终的文档内容
    logger.info(f"[execute_tools] 生成的文档内容: {new_docs}")

    return {
        "documents": current_docs,
        "generation": response.content  # 如果模型最后给出了直接回答，存入 generation
    }
