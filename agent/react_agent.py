from langchain.agents import create_agent
from model.factory import chat_model
from utils.prompt_loader import load_system_prompts
from agent.tools.middleware import monitor_tool,log_before_model,report_prompt_switch
from agent.tools.agent_tools import (get_weather,get_user_id,get_user_location,get_current_time_all,
                                     calculate_relative_date,fetch_external_data,fill_context_for_report,rag_summarize)

class ReactAgent(object):
    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            tools=[get_weather,get_user_id,get_user_location,get_current_time_all,
                   calculate_relative_date,fetch_external_data,fill_context_for_report,rag_summarize],
            system_prompt=load_system_prompts(),
            middleware=[monitor_tool,log_before_model,report_prompt_switch]
        )

    def execute_stream(self, query):
        input_dict = {
                "messages": [
                    {"role": "user","content": query}
                ]
            }

        # 第三个参数context就是上下文runtime中的信息，就是我们做提示词切换的标记
        for chunk in self.agent.stream(input_dict, stream_mode= "values", context= {"report": False}):
            latest_message = chunk["messages"][-1]
            if latest_message.content:
                yield latest_message.content.strip() + "\n"

if __name__ == "__main__":
    reactag = ReactAgent()
    # for chunk in reacta.execute_stream("扫地机器人在我这个地区这个天气这个时间怎么使用？"):
    for chunk in reactag.execute_stream("扫地机器人在我这个地区这个天气这个时间怎么使用？"):
        print(chunk, end="", flush= True)
