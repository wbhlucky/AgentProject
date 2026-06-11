import pandas as pd
from ragas import evaluate
from datasets import Dataset
from agentic_rag.graph.graph import app
from ragas.llms import LangchainLLMWrapper
from model.factory import chat_model, embed_model
# --- 修复 1：使用新版导入路径，减少警告 ---
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
# 包装模型
ragas_llm = LangchainLLMWrapper(chat_model)
ragas_emb = embed_model
# --- 修复 2：构建黄金数据集（包含 reference） ---
golden_data = [
    # --- 故障排除类 (来自《故障排除.txt》) ---
    {
        "question": "机器人清扫时有焦糊味怎么办？",
        "reference": "清扫时有焦糊味可能是主板短路或毛发卷入电机烧毁，必须立即关机并送修，严禁继续使用。"
    },
    {
        "question": "回充失败需要检查哪些地方？",
        "reference": "检查底座前方1.5米内是否有杂物，擦拭底座信号发射窗，并清理极片氧化层。"
    },
    {
        "question": "机器人指示灯闪烁红灯怎么处理？",
        "reference": "根据语音播报定位错误编号，查看说明书故障码，或尝试长按电源键10秒强制重启。"
    },
    {
        "question": "LDS激光头受阻怎么办？",
        "reference": "检查顶罩内是否有发丝缠绕，用棉签轻轻拨动看转动是否顺畅。"
    },
    {
        "question": "机器人清扫时发出金属敲击声？",
        "reference": "通常是主刷卷入螺丝、订书钉等异物，需立即停止清扫并清理。"
    },
    {
        "question": "如何校准电量显示异常？",
        "reference": "充满电后不拔电源，持续静置24小时进行电池校准。"
    },
    {
        "question": "机器人穿过深色地砖报错怎么办？",
        "reference": "这是由于悬崖传感器误判导致。可用白贴纸封住传感器，但注意此操作后无法防跌落。"
    },
    {
        "question": "机器人清扫时有尖锐摩擦声？",
        "reference": "可能是万向轮或边刷轴承干涩，建议点入少量硅油润滑。"
    },
    {
        "question": "机器人无法更新固件的原因？",
        "reference": "电量需大于50%才能更新；若失败，请重置网络环境再次尝试。"
    },
    {
        "question": "主刷卷入地毯流苏无法脱困？",
        "reference": "需手动反向旋转主刷取出流苏，建议在APP中将地毯区域设置为禁区。"
    },

    # --- 100问与常见问题类 (来自《扫地机器人100问2.txt》) ---
    {
        "question": "扫地机器人能吸积水吗？",
        "reference": "严禁吸水。吸入液体会直接烧毁主板和风机。"
    },
    {
        "question": "建图不完整或地图错乱怎么解决？",
        "reference": "删除旧地图，清理环境中的反光物（如镜面、抛光地砖），确保充电座不再移动，重新完整建图。"
    },
    {
        "question": "APP显示机器人离线是怎么回事？",
        "reference": "需检查WiFi信号强度，或确认机器人是否因电量耗尽自动关机导致断连。"
    },
    {
        "question": "建图时需要开灯吗？",
        "reference": "视觉导航（vSLAM）建议开灯以保证精度；激光导航（LDS）对光线无要求，可在全黑环境下工作。"
    },
    {
        "question": "为什么机器人清扫时反复清扫同一区域？",
        "reference": "可能在进行路径规划调整或重定位；若重复次数过多，需检查底部轮子是否有异物。"
    },
    {
        "question": "扫地机器人可以添加清洁剂吗？",
        "reference": "仅限使用官方专用低泡清洁剂，严禁加入洗洁精、洗衣粉等，否则会产生大量气泡损坏内部水泵。"
    },
    {
        "question": "地图突然发生旋转或重叠怎么办？",
        "reference": "确保机器人从充电座启动；清扫过程中严禁搬动机器人或移动充电座位置。"
    },
    {
        "question": "扫地机器人可以清扫阳台吗？",
        "reference": "可以，但需确保阳台地面无积水，且台阶高度大于8cm以触发防跌落，或设置虚拟墙。"
    },

    # --- 维护保养类 (来自《维护保养.txt》) ---
    {
        "question": "传感器窗口内部起雾怎么处理？",
        "reference": "若传感器进水起雾，请放置在通风干燥处自然阴干，严禁使用热风吹干。"
    },
    {
        "question": "全景建图前需要做哪些准备？",
        "reference": "建图时应收起地面上的拖鞋、接线板，避免将其永久标记为障碍物。"
    },
    {
        "question": "污水箱有恶臭怎么办？",
        "reference": "污水箱必须每次倒完后用刷子清洗并晾干，也可加入少量除臭药剂，缩短倒水间隔。"
    },
    {
        "question": "多层地图如何切换？",
        "reference": "搬动到新楼层前，需先在APP中手动选择对应的地图，防止地图重叠。"
    },
    {
        "question": "镜面反射干扰雷达建图怎么办？",
        "reference": "建议在落地镜底部15cm处贴上磨砂贴纸，解决雷达建图重影问题。"
    },
    {
        "question": "吸力出现风啸音是什么原因？",
        "reference": "通常是滤网未安装紧密导致漏气，需重新锁紧尘盒并检查密封胶条。"
    },
    {
        "question": "悬崖传感器多久清洁一次？",
        "reference": "建议每周用干棉签擦拭机底4-6个悬崖传感器窗口，防止误报跌落。"
    },

    # --- 选购指南类 (来自《选购指南.txt》) ---
    {
        "question": "激光导航和视觉导航哪个好？",
        "reference": "优先选激光导航（LDS），其建图快、定位准，全黑环境下也能工作；视觉导航受光线影响大，暗光易迷路。"
    },
    {
        "question": "什么是断点续扫功能？",
        "reference": "断点续扫是大户型必选功能，指没电回充后，机器人能自动回到上次清扫停止的地方继续工作。"
    },
    {
        "question": "购买扫地机器人要注意什么保修政策？",
        "reference": "行业标配通常为整机1年，核心电机和主板保修2年。建议高端机型购买延保。"
    },
    {
        "question": "dToF导航有什么优势？",
        "reference": "dToF是激光导航进阶版，探测距离更远（可达10米），扫描频率高，建图比普通LDS更精细。"
    },
    {
        "question": "为什么不建议买海外版本的扫地机器人？",
        "reference": "别买海外版，因为在国内使用可能会遇到地理围栏导致锁区，无法连接APP。"
    }
]
# 3. 运行 Agent 收集数据
results = []
print("--- 开始运行 Agent 测试 ---")
for item in golden_data:
    q = item["question"]
    # 运行你的 LangGraph
    final_state = app.invoke({"question": q})
    # 提取生成的回答和上下文
    # Ragas 要求 contexts 必须是字符串列表: List[str]
    current_contexts = [doc.page_content for doc in final_state.get("documents", [])]
    current_answer = final_state.get("generation", "未能生成回答")
    results.append({
        "question": q,
        "answer": current_answer,
        "contexts": current_contexts,
        "reference": item["reference"]  # 必须包含这一列，否则 precision 指标会报错
    })
# 4. 转换为 Dataset
df = pd.DataFrame(results)
dataset = Dataset.from_pandas(df)
# --- 修复 3：执行评估 ---
print("--- 开始 Ragas 评估 ---")
score = evaluate(
    dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ],
    llm=ragas_llm,
    embeddings=ragas_emb,
    # 如果遇到上传失败，可以尝试设置 raise_exception=False
)
# 5. 输出结果
# --- 修复后的输出代码 ---
print("\n--- 评估得分表 ---")
# 默认 score.to_pandas() 只包含得分
results_df = score.to_pandas()
print(results_df)
# 如果你非要看 question 列，需要手动把原始数据集拼回去，或者直接看得分
# 通常直接打印 results_df 就能看到各指标的平均分和每一行的得分了
print("\n--- Ragas 平均得分 ---")
# 1. 打印各指标的全局平均分（EvaluationResult 对象支持直接 print）
print(score)