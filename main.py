import os
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI

load_dotenv()  # 自动读取当前目录 .env

print(os.getenv("DEEPSEEK_API_KEY"))
deepseek_llm = ChatDeepSeek(
    model="deepseek-v4-pro",
    api_key=os.getenv("DEEPSEEK_API_KEY"),  # 可省略，默认也会读同名环境变量
)

# gpt_llm = ChatOpenAI(
#     model="gpt-5.4",
#     api_key=os.getenv("OPENAI_API_KEY"),    # 可省略
# )

print(deepseek_llm.invoke("你好").content)
# print(gpt_llm.invoke("你好").content)
