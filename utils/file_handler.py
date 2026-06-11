import os,hashlib
from langchain_core.documents import Document
from utils.logger_handler import logger
from utils.path_tool import get_abs_path
from langchain_community.document_loaders import PyPDFLoader,TextLoader

def get_file_md5_hex(filepath: str,encoding= "utf-8"):    # 获取文件的md5的十六进制字符串

    if not os.path.exists(filepath):
        logger.error(f"[md5计算]文件{filepath}不存在")
        return None            #  return 等同于 return None

    if not os.path.isfile(filepath):
        logger.error(f"[md5计算]路径{filepath}不是文件")
        return None

    md5_obj = hashlib.md5()

    #   【学习】分片读取的固定写法
    chunk_size = 4096     # 4KB分片，避免文件过大爆内存
    try:
        with open(filepath, "rb") as f:          # 必须二进制读取
            while chunk := f.read(chunk_size):
                md5_obj.update(chunk)
            """
            chunk = f.read(chunk_size)
            while chunk:
                md5_obj.update(chunk)
                chunk = f.read(chunk_size)
            """
            md5_hex = md5_obj.hexdigest()            # digest意思是摘要，digest（）返回二进制摘要，hexdigest（）返回十六进制摘要
            return md5_hex
    except Exception as e:
        logger.error(f"计算文件{filepath}md5失败,{str(e)}")
        return None


def listdir_with_allowed_type(path: str, allowed_types: tuple[str]):         #返回文件夹的文件列表（允许的文件后缀）
    files = []                                          # tuple是()包起来的，但是规定类型统一用【】，这是因为用tuple(a)会有歧义，容易误以为是转为tuple类型

    if not os.path.isdir(path):
        logger.error(f"[listdir_with_allowed_type]{path}不是文件夹")
        return allowed_types

    for f in os.listdir(path):        #  路径所有文件的列表  os.listdir()
        if f.endswith(allowed_types):         #  endswith()可以接str，也可以接tuple  当 endswith() 接收一个元组时，它的逻辑会变成 “或（OR）”：只要字符串以元组中的任何一个元素结尾，就返回 True。
            files.append(os.path.join(path, f))

    return tuple(files)    #tuple一旦赋值好后，结构不可改变，因此可用tuple这一特性来保护传的内容不被更改


def pdf_loader(filepath: str, passwd=None) -> list[Document]:
    return PyPDFLoader(filepath, passwd).load()


def txt_loader(file_path: str) -> list[Document]:
    return TextLoader(file_path, encoding="utf-8").load()
