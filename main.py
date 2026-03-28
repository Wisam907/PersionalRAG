import os
import gc
import yaml
import streamlit as st
from dotenv import load_dotenv
from typing import Dict, Any

# --- 1. 配置加载 ---
load_dotenv()

def load_config():
    if not os.path.exists("config.yaml"):
        st.error("未找到 config.yaml 配置文件！")
        st.stop()
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

config = load_config()

# 应用代理设置
proxy_cfg = config.get("proxy", {})
if proxy_cfg.get("http_proxy"):
    os.environ["http_proxy"] = proxy_cfg["http_proxy"]
if proxy_cfg.get("https_proxy"):
    os.environ["https_proxy"] = proxy_cfg["https_proxy"]

# 延迟导入 LangChain 基础组件
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- 2. 模型工厂模式 ---

class EmbeddingFactory:
    """Embedding 实例化工厂"""
    @staticmethod
    def get_embedding(cfg: Dict[str, Any]):
        p = cfg['embedding']
        provider = p['provider'].lower()
        
        if provider == "gemini":
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            key = os.getenv("GOOGLE_API_KEY")
            if not key: raise ValueError("未找到 GOOGLE_API_KEY")
            return GoogleGenerativeAIEmbeddings(model=p['model_name'], google_api_key=key, transport="rest")
        
        elif provider in ["openai", "deepseek"]:
            from langchain_openai import OpenAIEmbeddings
            key = os.getenv("OPENAI_API_KEY")
            if not key: raise ValueError("未找到 OPENAI_API_KEY")
            return OpenAIEmbeddings(model=p['model_name'], openai_api_key=key, base_url=p.get('base_url'))
        
        elif provider == "ollama":
            from langchain_ollama import OllamaEmbeddings
            return OllamaEmbeddings(model=p['model_name'])
        
        raise ValueError(f"不支持的 Embedding 供应商: {provider}")

class LLMFactory:
    """LLM 实例化工厂"""
    @staticmethod
    def get_llm(cfg: Dict[str, Any]):
        p = cfg['llm']
        provider = p['provider'].lower()
        
        if provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            key = os.getenv("GOOGLE_API_KEY")
            if not key: raise ValueError("未找到 GOOGLE_API_KEY")
            return ChatGoogleGenerativeAI(model=p['model_name'], temperature=p['temperature'], google_api_key=key)
        
        elif provider in ["openai", "deepseek"]:
            from langchain_openai import ChatOpenAI
            key = os.getenv("OPENAI_API_KEY")
            if not key: raise ValueError("未找到 OPENAI_API_KEY")
            return ChatOpenAI(model=p['model_name'], temperature=p['temperature'], openai_api_key=key, base_url=p.get('base_url'))
        
        elif provider == "ollama":
            from langchain_ollama import ChatOllama
            return ChatOllama(model=p['model_name'], temperature=p['temperature'])
            
        raise ValueError(f"不支持的 LLM 供应商: {provider}")

# 初始化模型实例
try:
    embeddings = EmbeddingFactory.get_embedding(config)
    llm = LLMFactory.get_llm(config)
except Exception as e:
    st.error(f"模型初始化失败: {e}")
    st.stop()

DATA_PATH = config['paths']['data_path']
DB_PATH = config['paths']['db_path']

# --- 3. 向量数据库核心逻辑 ---

def update_vector_db():
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        st.warning(f"请在 {DATA_PATH} 文件夹中放入 .txt 或 .md 文件。")
        return None

    # 释放 Windows 文件句柄锁
    if "vectordb" in st.session_state and st.session_state.vectordb is not None:
        st.session_state.vectordb = None
        gc.collect()

    loader = DirectoryLoader(
        DATA_PATH, 
        glob="**/*.[tm][xd]*", 
        loader_cls=TextLoader,
        loader_kwargs={'encoding': 'utf-8'}
    )
    
    try:
        documents = loader.load()
    except Exception as e:
        st.error(f"加载文档失败: {str(e)}")
        return None
    
    if not documents:
        st.error("未找到有效文档！")
        return None

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, 
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )
    texts = text_splitter.split_documents(documents)

    if os.path.exists(DB_PATH):
        vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
        ids = vector_db.get()['ids']
        if ids: vector_db.delete(ids=ids)
        vector_db.add_documents(texts)
    else:
        vector_db = Chroma.from_documents(
            documents=texts,
            embedding=embeddings,
            persist_directory=DB_PATH
        )
    return vector_db

# --- 4. Streamlit UI 布局 ---

st.set_page_config(page_title="通用 RAG 助手", layout="wide")
st.title(f"🚀 {config['llm']['provider'].title()} 知识库助手")

# 初始化 Session State 中的数据库
if "vectordb" not in st.session_state:
    if os.path.exists(DB_PATH):
        st.session_state.vectordb = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    else:
        st.session_state.vectordb = None

with st.sidebar:
    st.header("系统管理")
    st.info(f"模型: {config['llm']['model_name']}")
    st.info(f"Embedding: {config['embedding']['model_name']}")
    
    if st.button("同步本地文档"):
        with st.spinner("正在构建索引..."):
            new_db = update_vector_db()
            if new_db: 
                st.session_state.vectordb = new_db
                st.success("同步成功！")

# 聊天历史显示
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 5. RAG 问答逻辑 ---

if prompt := st.chat_input("输入您的问题..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if st.session_state.vectordb is None:
            st.error("知识库为空，请先同步文档。")
        else:
            with st.spinner("思考中..."):
                try:
                    # 检索参数
                    TOP_K = config['retrieval'].get('top_k', 5)
                    MIN_RELEVANCE_SCORE = config['retrieval'].get('threshold', 60.0)

                    # 提示词模板
                    template = """你是一个专业的知识库助手。请根据提供的上下文回答问题。
                    上下文: {context}
                    问题: {question}
                    要求：严谨回答，若上下文中无答案请直说不知道。使用 Markdown 格式。
                    """
                    prompt_template = ChatPromptTemplate.from_template(template)

                    # 构建检索器
                    retriever = st.session_state.vectordb.as_retriever(search_kwargs={"k": TOP_K})

                    # LCEL 链
                    rag_chain = (
                        {"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)), 
                         "question": RunnablePassthrough()}
                        | prompt_template
                        | llm
                        | StrOutputParser()
                    )

                    # 生成回答
                    full_response = rag_chain.invoke(prompt)
                    st.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                    
                    # 来源追溯与阈值过滤
                    with st.expander("🔍 查看精准匹配的知识片段"):
                        docs_with_scores = st.session_state.vectordb.similarity_search_with_score(prompt, k=3)
                        found_any = False
                        
                        for i, (doc, score) in enumerate(docs_with_scores):
                            # Chroma 的 score 为欧氏距离，转换百分制匹配度
                            relevance = max(0, 100 - (score * 100))

                            if relevance < MIN_RELEVANCE_SCORE:
                                continue

                            found_any = True
                            source_file = os.path.basename(doc.metadata.get('source', '未知'))
                            st.markdown(f"**📄 来源 {i+1}：`{source_file}`** (匹配度: {relevance:.1f}%)")
                            st.info(doc.page_content)
                            st.divider()

                        if not found_any:
                            st.warning(f"未发现满足阈值(≥{MIN_RELEVANCE_SCORE}%)的知识片段。")

                except Exception as e:
                    st.error(f"处理失败: {str(e)}")