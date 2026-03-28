import google.generativeai as genai
import os
from dotenv import load_dotenv  # 导入加载 env 的库

# 1. 加载 .env 文件中的变量
load_dotenv()

# 从环境变量中获取配置
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
HTTP_PROXY = os.getenv("HTTP_PROXY")
HTTPS_PROXY = os.getenv("HTTPS_PROXY")

# 2. 应用代理配置（如果 env 中有的话）
if HTTP_PROXY:
    os.environ["http_proxy"] = HTTP_PROXY
if HTTPS_PROXY:
    os.environ["https_proxy"] = HTTPS_PROXY

# 3. 检查并配置 Google Generative AI
if not GOOGLE_API_KEY:
    print("错误：未在 .env 文件中找到 GOOGLE_API_KEY，请检查文件内容。")
else:
    # 保持使用 transport='rest' 以确保代理兼容性
    genai.configure(api_key=GOOGLE_API_KEY, transport='rest')

    print(f"--- 正在通过 REST 协议查询模型 (Key: {GOOGLE_API_KEY[:6]}***) ---")
    try:
        models = list(genai.list_models())
        if not models:
            print("查询成功，但未发现可用模型（可能是区域受限或 Key 权限问题）。")
        
        for m in models:
            if 'generateContent' in m.supported_generation_methods:
                print(f"生成模型: {m.name}")
            if 'embedContent' in m.supported_generation_methods:
                print(f"嵌入模型: {m.name}")
                
    except Exception as e:
        print(f"查询失败，具体原因: {e}")