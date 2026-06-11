import os, re
from utils.logger_handler import logger
from langchain_core.tools import tool
from rag.rag_service import RagSummarizeService
import random
from utils.config_handler import agent_conf
from utils.path_tool import get_abs_path
import datetime
import requests
from backend.core.settings import settings

AMAP_KEY = os.getenv("AMAP_KEY")
rag = RagSummarizeService()

user_ids = ["1001", "1002", "1003", "1004", "1005", "1006", "1007", "1008", "1009", "1010"]
month_arr = ["2025-01","2025-02","2025-03","2025-04","2025-05","2025-06",
              "2025-07","2025-08","2025-09","2025-10","2025-11","2025-12"]

external_data = {}

@tool(description="从向量存储中检索参考资料")
def rag_summarize(query: str) -> str:
    return rag.rag_summarize(query)

# @tool(description="获取指定城市的天气，以消息字符串的形式返回")
# def get_weather(city: str) -> str:
#     return f"城市{city}天气为晴天，气温26摄氏度，空气湿度50%，南风1级，AQI21，最近6小时降雨概率极低"

# @tool(description="获取用户所在城市的名称，以纯字符串形式返回")
# def get_user_location() -> str:
#     return random.choice(["深圳","合肥","杭州"])

@tool(description="获取用户的ID，以纯字符串形式返回")
def get_user_id() -> str:
    return random.choice(user_ids)

# @tool(description="获取当前月份，以纯字符串形式返回")
# def get_current_month() -> str:
#     return random.choice(month_arr)

def generate_external_data():
    """
    {
        "user_id": {
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            ...
        },
    }
    :return:
    """
    if not external_data:
        external_data_path = get_abs_path(agent_conf["external_data_path"])

        if not os.path.exists(external_data_path):
            raise FileNotFoundError(f"外部数据文件{external_data_path}不存在")

        with open(external_data_path, "r", encoding="utf-8") as f:
            for line in f.readlines()[1:]:
                arr: list[str] = line.strip().split(",")

                user_id: str = arr[0].replace('"',"")
                feature: str = arr[1].replace('"',"")
                efficiency: str = arr[2].replace('"', "")
                consumables: str = arr[3].replace('"', "")
                comparison: str = arr[4].replace('"', "")
                time: str = arr[5].replace('"', "")

                if user_id not in external_data:
                    external_data[user_id] = {}

                external_data[user_id][time] = {
                    "特征": feature,
                    "效率": efficiency,
                    "耗材": consumables,
                    "对比": comparison
                }

@tool(description="从外部系统中获取指定用户在指定月份的使用记录，乙醇字符串形式返回，如果为检索到返回空字符串")
def fetch_external_data(user_id: str, month: str) -> str:
    generate_external_data()

    try:
        return external_data[user_id][month]
    except KeyError:
        logger.warning(f"[fetch_external_data]未能检索到用户： {user_id}在{month}的使用记录数据")
        return ""

@tool(description="无入参，无返回值，调用后触发中间件自动为报告生成的场景动态注入上下文信息，为后续提示词切换提供上下文信息")
def fill_context_for_report():
    return "fill_context_for_report已调用"


# if __name__ == "__main__":
#     print(fetch_external_data("1001", "2025-01"))

#=============================
#======     新工具      =======
#=============================

@tool(description="获取系统当前精确的日期和时间，返回格式为 YYYY-MM-DD HH:MM:SS。该工具是系统中唯一合法的时间来源。它能返回当前真实的年、月、日、时、分、秒（格式：YYYY-MM-DD HH:MM:SS）。当用户提问包含“现在”、“今天”、“今年”、“几点了”、“几号”或任何需要基于当前时间进行推算的逻辑（如“昨天的报告”、“上个月的电量”）时，必须首先调用此工具作为逻辑起点。")
def get_current_time_all() -> str:
    """
    实时读取系统时钟，获取当前最精确的时间点。
    返回示例: "2026-02-26 10:30:15"
    """
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool(description="根据偏移量计算相对日期。入参 days_offset 为整数，负数代表过去，正数代表未来。")
def calculate_relative_date(days_offset: int) -> str:
    """
    根据给定的天数偏移量计算目标日期。
    days_offset: 整数。例如 -7 代表一周前，1 代表明天。
    """
    # 获取当前时间
    now = datetime.datetime.now()
    # 进行日期偏移计算
    target_date = now + datetime.timedelta(days=days_offset)

    # 星期映射表
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    weekday_str = weekdays[target_date.weekday()]

    # 返回格式：YYYY-MM-DD 星期X
    return target_date.strftime("%Y-%m-%d") + f" ({weekday_str})"


@tool(description="通过高德地图 API 精准获取当前用户的地理位置信息。返回包含省份、城市及 6 位行政区划代码 (adcode) 的字符串。")
def get_user_location() -> str:
    """基于当前请求 IP 获取高德标准地理位置"""
    AMAP_KEY = os.getenv("AMAP_KEY")
    if not AMAP_KEY:
        logger.warning("[get_user_location] 未配置 AMAP_KEY，已降级")
        return "未知区域"

    url = f"https://restapi.amap.com/v3/ip?key={AMAP_KEY}"
    try:
        response = requests.get(url, timeout=settings.external_request_timeout_sec).json()
        # 调试日志：看看接口到底回了什么
        logger.debug(f"[get_user_location] 高德原始返回: {response}")
        if response.get('status') == '1':
            province = response.get('province')
            city = response.get('city')
            adcode = response.get('adcode')
            # 核心优化：判断字段是否真的有内容
            # 如果省份和城市都拿不到，说明 IP 定位失败（可能是本地开发环境）
            if not province or isinstance(province, list):  # 有时API会返回空列表 []
                logger.warning("[get_user_location]无法通过当前IP获取具体位置")
                return "未知区域"  # 建议设一个你常用的默认值，或者返回“未知区域”
            # 正常拼接返回
            res = f"{province}{city}({adcode})"
            logger.info(f"[get_user_location]定位成功: {res}")
            return res
        logger.error(f"[get_user_location] 位接口业务逻辑失败: {response.get('info')}")
        return "未知区域"
    except Exception as e:
        logger.error(f"[get_user_location] 高德IP定位插件报错: {e}")
        return "未知区域"

@tool(description="获取实时天气。支持传入城市名或 6 位行政区划码（adcode），返回详细的天气信息字符串。")
def get_weather(region: str) -> str:
    """查询天气，优先解析字符串中的 adcode，并记录详细日志"""
    AMAP_KEY = os.getenv("AMAP_KEY")
    if not AMAP_KEY:
        logger.warning("[get_weather] 未配置 AMAP_KEY，已降级")
        return "天气服务未配置（缺少 AMAP_KEY）"

    url = "https://restapi.amap.com/v3/weather/weatherInfo"
    # 1. 提取 adcode 或使用原始城市名
    adcode_match = re.search(r'(\d{6})', region)
    query_param = adcode_match.group(1) if adcode_match else region
    logger.info(f"[get_weather] 收到请求参数: {region}, 解析出的查询关键词: {query_param}")
    params = {
        "key": AMAP_KEY,
        "city": query_param,
        "extensions": "base",
        "output": "json"
    }
    try:
        response = requests.get(url, params=params, timeout=settings.external_request_timeout_sec)
        response.raise_for_status()  # 检查 HTTP 状态
        data = response.json()
        if data.get("status") == "1":
            lives = data.get("lives", [])
            if not lives:
                logger.warning(f"[get_weather] 高德 API 返回成功但无数据，输入: {query_param}")
                return f"未找到 '{region}' 的天气信息，请检查名称是否准确。"
            # 提取第一条结果
            info = lives[0]
            result = (f"【{info['province']}-{info['city']}】"
                      f"天气：{info['weather']}, 气温：{info['temperature']}°C, "
                      f"风力：{info['windpower']}级, 湿度：{info['humidity']}%")

            logger.info(f"[get_weather]查询成功: {result}")
            return result
        else:
            info_msg = data.get('info', '未知错误')
            logger.error(f"[get_weather]高德API业务失败: {info_msg}")
            return f"查询失败：{info_msg}"
    except requests.exceptions.RequestException as e:
        logger.error(f"[get_weather] 网络请求异常: {str(e)}")
        return f"网络连接失败，请稍后再试。"
    except Exception as e:
        logger.error(f"[get_weather] 处理数据时发生未知错误: {str(e)}", exc_info=True)
        return f"天气服务解析异常。"