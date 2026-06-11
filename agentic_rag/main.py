from dotenv import load_dotenv

load_dotenv()

from graph.graph import app

if __name__ == "__main__":
    print("你好，高级 RAG 系统已启动")
    # 将测试问题改为中文，触发你之前配置的中文 Prompt 流程
    print(app.invoke(input={"question": "什么是智能体的记忆（agent memory）？"}))