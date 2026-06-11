from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

from agentic_rag.graph.chains.answer_grader import answer_grader
from agentic_rag.graph.chains.hallucination_grader import hallucination_grader
from agentic_rag.graph.chains.router import RouteQuery, question_router
from utils.config_handler import rag_conf
# from agentic_rag.graph.consts import GENERATE, GRADE_DOCUMENTS, RETRIEVE, WEBSEARCH
from agentic_rag.graph.nodes import generate, grade_documents, retrieve, web_search
from agentic_rag.graph.state import GraphState
from agentic_rag.graph.nodes.tools_node import execute_tools
from utils.logger_handler import logger  # 引入日志模块

load_dotenv()


def decide_to_generate(state):
    """
    决定是进行生成还是进行网页搜索。
    """
    # 记录决策开始
    logger.info("[decide_to_generate] --- 评估已评分的文档 ---")

    # 如果 web_search 标记为 True（即存在不相关文档）或者 documents 为空
    if state["web_search"] or not state["documents"]:
        logger.info("[decide_to_generate] --- 决策：并非所有文档都与问题相关，加入网页搜索 ---")
        return rag_conf['WEBSEARCH']
    else:
        logger.info("[decide_to_generate] --- 决策：直接生成回答 ---")
        return rag_conf['GENERATE']


def grade_generation_grounded_in_documents_and_question(state: GraphState) -> str:
    """
    检查生成的内容是否基于文档（无幻觉）以及是否回答了问题。
    """
    # 记录检查幻觉开始
    logger.info("[grade_generation_grounded_in_documents_and_question] --- 检查幻觉 ---")

    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]

    # 调用之前定义的中文版幻觉评分器
    score = hallucination_grader.invoke(
        {"documents": documents, "generation": generation}
    )

    if score.binary_score == "yes":
        logger.info("[grade_generation_grounded_in_documents_and_question] --- 决策：生成内容基于文档事实 ---")
        logger.info("[grade_generation_grounded_in_documents_and_question] --- 评分：生成内容 vs 问题 ---")

        # 评估回答是否真正解决了用户的问题
        score = answer_grader.invoke({"question": question, "generation": generation})
        if score.binary_score == "yes":
            logger.info("[grade_generation_grounded_in_documents_and_question] --- 决策：回答解决了用户问题 ---")
            return "useful"
        else:
            logger.info("[grade_generation_grounded_in_documents_and_question] --- 决策：回答未解决用户问题 ---")
            return "not useful"
    else:
        logger.info(
            "[grade_generation_grounded_in_documents_and_question] --- 决策：生成内容并非基于文档（存在幻觉），重试 ---")
        return "not supported"


def decide_after_tools(state: GraphState):
    """
    工具执行后的决策：
    1. 如果工具已经拿到了最终结果（如：天气、报告），直接生成回答。
    2. 如果工具反馈的信息暗示需要专业知识（如：获取了报错代码），则去 RAG 检索。
    """
    # 记录工具执行结果评估开始
    logger.info("[decide_after_tools] --- 评估工具执行结果 ---")

    docs_content = "".join([d.page_content for d in state["documents"]])

    # 逻辑 A：如果问题涉及“如何、为什么、故障排查”等需要查手册的操作
    # 或者是工具返回了类似“报错代码 E1”这种需要查说明书的信息
    if any(word in state["question"] for word in ["怎么", "故障", "原理", "说明"]) or "报错" in docs_content:
        logger.info("[decide_after_tools] --- 决策：工具信息尚不足，需要前往向量库检索专业操作指引 ---")
        return rag_conf['RETRIEVE']

    # 逻辑 B：如果工具已经返回了具体数据（如天气、报告内容），则直接去润色生成
    logger.info("[decide_after_tools] --- 决策：工具信息已足够，进入生成阶段 ---")
    return rag_conf['GENERATE']


def route_question(state: GraphState) -> str:
    """
    根据问题内容路由到不同的数据源。
    """
    # 记录路由问题过程开始
    logger.info("[route_question] --- 路由问题 ---")

    question = state["question"]
    source: RouteQuery = question_router.invoke({"question": question})

    if source.datasource == "tools":
        logger.info("[route_question] --- 将问题路由至：工具操作 ---")
        return rag_conf['TOOLS']
    elif source.datasource == rag_conf['WEBSEARCH']:
        logger.info("[route_question] --- 将问题路由至：网络搜索 ---")
        return rag_conf['WEBSEARCH']
    else:
        logger.info("[route_question] --- 将问题路由至：向量库检索 ---")
        return rag_conf['RETRIEVE']


# 构建工作流图
workflow = StateGraph(GraphState)

# 添加节点
workflow.add_node(rag_conf['RETRIEVE'], retrieve)
workflow.add_node(rag_conf['TOOLS'], execute_tools)  # 新节点
workflow.add_node(rag_conf['GRADE_DOCUMENTS'], grade_documents)
workflow.add_node(rag_conf['GENERATE'], generate)
workflow.add_node(rag_conf['WEBSEARCH'], web_search)

# 设置条件入口
workflow.set_conditional_entry_point(
    route_question,
    {
        rag_conf['TOOLS']: rag_conf['TOOLS'],
        rag_conf['WEBSEARCH']: rag_conf['WEBSEARCH'],
        rag_conf['RETRIEVE']: rag_conf['RETRIEVE'],
    },
)

# 3. 核心改进：工具节点后的分支
workflow.add_conditional_edges(
    rag_conf['TOOLS'],
    decide_after_tools,  # 使用我们定义的决策函数
    {
        rag_conf['RETRIEVE']: rag_conf['RETRIEVE'],  # 拿着工具结果去查库
        rag_conf['GENERATE']: rag_conf['GENERATE'],  # 直接去汇总回答
    },
)

# 定义边和条件边
workflow.add_edge(rag_conf['RETRIEVE'], rag_conf['GRADE_DOCUMENTS'])
workflow.add_conditional_edges(
    rag_conf['GRADE_DOCUMENTS'],
    decide_to_generate,
    {
        rag_conf['WEBSEARCH']: rag_conf['WEBSEARCH'],
        rag_conf['GENERATE']: rag_conf['GENERATE'],
    },
)

workflow.add_conditional_edges(
    rag_conf['GENERATE'],
    grade_generation_grounded_in_documents_and_question,
    {
        "not supported": rag_conf['GENERATE'],  # 存在幻觉则重新生成
        "useful": END,  # 有用则结束
        "not useful": rag_conf['WEBSEARCH'],  # 没用则尝试搜索网页
    },
)

workflow.add_edge(rag_conf['WEBSEARCH'], rag_conf['GENERATE'])
# 注意：原代码末尾有一行 workflow.add_edge(GENERATE, END)，
# 由于上面已经定义了条件边处理 GENERATE -> END，这一行通常会被覆盖或导致逻辑冲突，
# 建议以条件边的逻辑为准。

app = workflow.compile()

# 保存架构图（可选，避免在服务启动时触发额外阻塞/失败）
if __name__ == "__main__":
    try:
        app.get_graph().draw_mermaid_png(output_file_path="graph.png")
    except Exception as e:
        logger.warning(f"[graph] 绘制流程图失败，已忽略: {e}")
