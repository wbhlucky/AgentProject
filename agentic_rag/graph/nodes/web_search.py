from typing import Any, Dict
import os
from langchain_community.tools.tavily_search import TavilySearchResults
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_tavily import TavilySearch

from agentic_rag.graph.state import GraphState
from utils.logger_handler import logger  # 引入日志模块

load_dotenv()

# 手动获取，如果获取不到，直接把字符串贴在这里测试
api_key = os.getenv("TAVILY_API_KEY")

# 这里的参数名必须是 tavily_api_key（这是 Pydantic 校验的字段名）
if not api_key:
    logger.warning("[web_search] 未配置 TAVILY_API_KEY，将无法使用联网搜索节点")
web_search_tool = TavilySearch(tavily_api_key=api_key or "", max_results=3)


def web_search(state: GraphState) -> Dict[str, Any]:
    print("---WEB SEARCH---")

    # 记录搜索过程开始
    logger.info("[web_search] ---开始WEB搜索---")

    question = state["question"]
    documents = state.get("documents") or []  # 优雅处理 None 情况

    # 记录问题和当前文档数量
    logger.info(f"[web_search] 用户问题: {question}")
    logger.info(f"[web_search] 当前已有文档数量: {len(documents)}")

    # 核心修改：增加业务前缀，强制搜索引擎在扫地机器人领域寻找答案
    # 这样即使问“E21错误”，搜出来的也是扫地机的E21，而不是佳能打印机的E21
    enhanced_query = f"扫地机器人 故障解决 (Robot Vacuum troubleshooting): {question}"

    # 记录增强后的查询
    logger.info(f"[web_search] 增强后的查询: {enhanced_query}")

    # 1. 尝试直接获取
    search_result = web_search_tool.invoke({"query": enhanced_query})

    # 记录搜索结果
    logger.info(f"[web_search] 搜索结果: {search_result}")

    # 2. 兼容性解析逻辑
    if isinstance(search_result, list):
        # 针对返回是 List[dict] 或 List[Document] 的情况
        texts = []
        for res in search_result:
            if isinstance(res, dict):
                texts.append(res.get("content", ""))
            else:
                texts.append(res.page_content)
        joined_tavily_result = "\n".join(texts)
    elif isinstance(search_result, dict) and "results" in search_result:
        joined_tavily_result = "\n".join([res["content"] for res in search_result["results"]])
    else:
        joined_tavily_result = str(search_result)

    # 记录最终拼接的搜索结果
    logger.info(f"[web_search] 拼接后的搜索结果: {joined_tavily_result}")

    # 3. 封装并合并文档
    web_results = Document(page_content=joined_tavily_result)
    documents.append(web_results)

    # 记录合并后的文档数量
    logger.info(f"[web_search] 合并后的文档数量: {len(documents)}")

    return {"documents": documents, "question": question}


if __name__ == "__main__":
    web_search(state={"question": "agent memory", "documents": None})
