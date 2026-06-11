from utils.config_handler import prompts_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger

def load_system_prompts():
    try:
        system_prompt_path = get_abs_path(prompts_conf["main_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_system_prompts]在yaml配置项中没有main_prompt_path配置项")
        raise e

    try:
        return open(system_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_system_prompts]解析系统提示词出错,{str(e)}")
        raise e

'''
✅ 情况 A：链式调用（你的写法，安全）
# 文件对象没有名字，用完即焚，自动关闭
content = open('file.txt', 'r').read() 
结果：安全。读取完成后，临时对象被回收，文件关闭。
❌ 情况 B：赋值给变量（不安全，如果忘记 close）
# 文件对象被赋值给了 f，它一直活着
f = open('file.txt', 'r') 
content = f.read()
# 如果这里忘了写 f.close()，文件会一直保持打开状态，直到程序结束或垃圾回收触发
# 在高并发或长运行程序中，这会导致 "Too many open files" 错误
'''

def load_rag_prompts():
    try:
        system_prompt_path = get_abs_path(prompts_conf["rag_summarize_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_rag_prompts]在yaml配置项中没有rag_summarize_prompt_path配置项")
        raise e

    try:
        return open(system_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_rag_prompts]解析系统提示词出错,{str(e)}")
        raise e

def load_report_prompts():
    try:
        system_prompt_path = get_abs_path(prompts_conf["report_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_report_prompts]在yaml配置项中没有report_prompt_path配置项")
        raise e

    try:
        return open(system_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_report_prompts]解析系统提示词出错,{str(e)}")
        raise e

if __name__ == "__main__":
    print(load_system_prompts())