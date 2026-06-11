import logging
from datetime import datetime

from utils.path_tool import get_abs_path
import os

# 日志保存的根目录
LOG_ROOT = get_abs_path("logs")

# 确保日志的目录存在
os.makedirs(LOG_ROOT, exist_ok=True)    #加上这个参数后，存在就跳过，不存在就创建   os.makedirs文件路径不存在时，可直接创建多级文件夹

# 日志的格式配置 error info debug
DEFAULT_LOG_FORMAT = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
)

def get_logger(
        name: str = "agent",
        console_level: int = logging.INFO,
        file_level: int = logging.DEBUG,
        log_file = None
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)    # 如果你把总门岗 logger 设为 INFO，那么 DEBUG 信号在第一关就死掉了，文件处理器永远收不到 DEBUG。所以，通常我们会把 logger（总门岗）设为最低级别 DEBUG，然后把拦截权限交给各个 Handler。

                                      # debug及以上都显示
    # 避免重复添加Handler
    if logger.handlers:     # logger.handlers是个列表，空列表返回False,非空列表返回True
        return logger

    #控制台Handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)

    logger.addHandler(console_handler)

    #文件Handler
    if not log_file:    #日志文件的存放路径         log_file = None 等价于 False（没料）  not 的作用是 翻转（黑变白，假变真）  所以，if not log_file: 这句话在 Python 翻译官眼里是这样的： “如果（if）‘log_file 没料’这件事是真的（not False），那就进屋执行赋值。”
        log_file = os.path.join(LOG_ROOT, f"{name}_{datetime.now().strftime('%Y%m%d')}.log")

    file_handler = logging.FileHandler(log_file,encoding="utf-8")
    file_handler.setLevel(file_level)
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)

    logger.addHandler(file_handler)

    return logger

"""
  if xxx / not xxx:   只有当条件为true执行。意思是： 如果xxx为none是真的就执行。   【默认值中：none代表false，not none代表true。  如果是none的情况：只有not xxx才触发，即就是如果xxx是none（没料）这件事是真的就执行。如果是true的情况：如果xxx触发，即就是如果xxx是true（有料）这件事是真的就执行】
  if xxx is NONE / TRUE:        意思是：如果xxx的值时none或者true就执行。
"""

# 快捷获取日志器
logger = get_logger()

if __name__ =='__main__':
    logger.info("信息日志")
    logger.error("错误日志")
    logger.warning("警告日志")
    logger.debug("调试日志")