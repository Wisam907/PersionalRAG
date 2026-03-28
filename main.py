import os
import shutil
import gc  # 新增：用于强制释放文件句柄
import streamlit as st
from dotenv import load_dotenv

# --- 1. 配置加载 ---
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
HTTP_PROXY = os.getenv("HTTP_PROXY")
HTTPS_PROXY = os.getenv("HTTPS_PROXY")

# 应用代理设置
if HTTP_PROXY:
    os.environ["http_proxy"] = HTTP_PROXY
if HTTPS_PROXY:
    os.environ["https_proxy"] = HTTPS_PROXY

if not GOOGLE_API_KEY:
    st.error("未找到 GOOGLE_API_KEY！请检查 .env 文件。")
    st.stop()

# 导入其余库
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- 初始化 Embedding ---
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    task_type="retrieval_document",
    transport="rest"
)

# --- 初始化 LLM ---
# 建议使用稳定版 gemini-1.5-flash 或你测试通过的 2.0 版本
llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash", # 使用你列表中出现的 2.0 版本，稳定且快
    temperature=0.3,
    # transport="rest"
)

DATA_PATH = "./data"
DB_PATH = "./db"

# --- 2. 向量数据库核心功能 ---
def update_vector_db():
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        st.warning("请在 data 文件夹中放入 .txt 或 .md 文件。")
        return None

    # 【关键修复】：如果当前内存中已加载数据库，先手动清理它以释放 Windows 文件锁
    if "vectordb" in st.session_state and st.session_state.vectordb is not None:
        st.session_state.vectordb = None
        gc.collect()  # 强制执行垃圾回收，关闭文件句柄

    # 加载支持 .txt 和 .md 的文件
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
        st.error("data 目录下没找到任何有效的 .txt 或 .md 文件！")
        return None

    # Markdown 语义感知切分
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, 
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", "", "#", "##", "###"]
    )
    texts = text_splitter.split_documents(documents)

    # 1. 如果数据库已经存在，先加载它
    if os.path.exists(DB_PATH):
        vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
        # 2. 清空当前数据库中的所有内容（不删除文件夹，只删数据）
        # 注意：这在 Chroma 中通常通过 delete_collection 或 delete 所有的 ids
        ids = vector_db.get()['ids']
        if ids:
            vector_db.delete(ids=ids)
        # 3. 写入新数据
        vector_db.add_documents(texts)
    else:
        # 第一次创建
        vector_db = Chroma.from_documents(
            documents=texts,
            embedding=embeddings,
            persist_directory=DB_PATH
        )
    return vector_db

# --- 3. Streamlit 界面 ---
st.set_page_config(page_title="Gemini RAG 助手", layout="wide")
st.title("🚀 Gemini 工作知识库 (支持 Markdown)")

# 初始化 session_state 中的数据库对象
if "vectordb" not in st.session_state:
    if os.path.exists(DB_PATH):
        # 启动时如果文件夹存在，自动加载
        st.session_state.vectordb = Chroma(
            persist_directory=DB_PATH, 
            embedding_function=embeddings
        )
    else:
        st.session_state.vectordb = None

with st.sidebar:
    st.header("知识库管理")
    if st.button("同步本地文档"):
        with st.spinner("正在读取并重新构建索引..."):
            new_db = update_vector_db()
            if new_db: 
                st.session_state.vectordb = new_db
                st.success("同步成功！已更新知识库。")

# 聊天记录管理
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 4. 核心 RAG 逻辑 (LCEL 写法) ---
if prompt := st.chat_input("输入你的问题..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # 检查数据库是否已加载
        if st.session_state.vectordb is None:
            st.error("知识库为空，请先在侧边栏点击“同步本地文档”。")
        else:
            with st.spinner("正在检索并生成答案..."):
                try:
                    # 提示词模板
                    template = """你是一个专业的知识库助手。请根据提供的上下文回答问题。
                    
                    要求：
                    1. 如果上下文中没有答案，请直说不知道。
                    2. 请务必使用 Markdown 格式（如列表、加粗、代码块）使回答更专业易读。
                    3. 回答必须严格基于上下文，不要自由发挥。
                    4. 请仔细辨别提供的上下文。如果某些上下文虽然提到了关键词但与问题的主题完全无关，请忽略它们，只根据真正相关的部分回答。
                    
                    上下文: {context}
                    问题: {question}
                    """
                    prompt_template = ChatPromptTemplate.from_template(template)

                    # 构建检索器
                    retriever = st.session_state.vectordb.as_retriever(search_kwargs={"k": 5})

                    def format_docs(docs):
                        return "\n\n".join(doc.page_content for doc in docs)

                    # 构建 LCEL 链
                    rag_chain = (
                        {"context": retriever | format_docs, "question": RunnablePassthrough()}
                        | prompt_template
                        | llm
                        | StrOutputParser()
                    )

                    # 执行并显示
                    full_response = rag_chain.invoke(prompt)
                    st.markdown(full_response)
                    
# 来源追溯
                    with st.expander("🔍 查看精准匹配的知识片段"):
                        docs_with_scores = st.session_state.vectordb.similarity_search_with_score(prompt, k=3)

                        # 设置门槛：匹配度低于 45% 的不显示
                        MIN_RELEVANCE_SCORE = 60.0 

                        found_any = False
                        for i, (doc, score) in enumerate(docs_with_scores):
                            # 将距离转换为百分制匹配度
                            relevance = max(0, 100 - (score * 100))

                            # 【修复点】：检查单位，现在使用 45.0 进行比较
                            if relevance < MIN_RELEVANCE_SCORE:
                                continue

                            found_any = True
                            source_file = os.path.basename(doc.metadata.get('source', '未知'))
                            
                            st.markdown(f"**📄 来源 {i+1}：`{source_file}`**")
                            st.caption(f"匹配程度：{relevance:.1f}%")
                            st.info(doc.page_content)
                            st.divider()

                        if not found_any:
                            # 【修复点】：修正了字符串拼接报错
                            st.warning(f"未发现关联度高的知识片段，当前关联度阈值为 ≥{MIN_RELEVANCE_SCORE}%")
                except Exception as e:
                    st.error(f"查询出错: {str(e)}")