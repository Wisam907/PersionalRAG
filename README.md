# Gemini RAG 工作知识库

基于 Google Gemini 和 LangChain 构建的 RAG（检索增强生成）系统，支持 Markdown 文档的语义搜索与问答。

## 功能特性

- 📄 **多格式支持**：自动加载 `data` 目录下的 `.txt` 和 `.md` 文件
- 🔍 **语义检索**：基于 Chroma 向量数据库实现精准语义搜索
- 🤖 **智能问答**：结合检索结果与 Gemini 生成高质量回答
- 📊 **来源追溯**：显示匹配的知识片段及其关联度
- 🎨 **Markdown 渲染**：回答内容自动格式化为 Markdown

## 技术栈

- **LLM**: Google Gemini (gemini-2.5-flash)
- **Embedding**: models/gemini-embedding-001
- **向量数据库**: Chroma
- **框架**: LangChain + Streamlit
- **环境管理**: python-dotenv

## 项目结构

```
rag/
├── main.py           # 主程序 (Streamlit 应用)
├── check_models.py    # 模型检查脚本
├── .env               # 环境变量配置 (API Key 等)
├── data/              # 知识库文档目录
│   ├── *.txt
│   └── *.md
├── db/                # 向量数据库 (自动生成，纳入版本控制)
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install streamlit langchain-google-genai langchain-community langchain-chroma python-dotenv
```

### 2. 配置环境变量

创建 `.env` 文件，添加以下配置：

```env
# Google API Key (必需)
GOOGLE_API_KEY=your_api_key_here

# 网络代理 (可选，根据网络环境配置)
HTTP_PROXY=http://127.0.0.1:7890
HTTPS_PROXY=http://127.0.0.1:7890
```

> ⚠️ **注意**: `.env` 文件包含敏感信息，已配置 `.gitignore` 忽略，请勿将真实的 API Key 提交到版本库。

### 3. 准备知识库文档

将 `.txt` 或 `.md` 文件放入 `data/` 目录。

### 4. 启动应用

```bash
streamlit run main.py
```

应用默认运行在 `http://localhost:8501`。

## 使用流程

1. **首次使用**：启动应用后，点击侧边栏的「同步本地文档」按钮构建索引
2. **更新知识库**：添加或修改 `data/` 目录下的文档后，重新点击「同步本地文档」
3. **开始问答**：在输入框输入问题，系统将基于知识库内容生成回答

## 注意事项

- `db/` 目录由程序自动生成，包含向量索引数据
- 建议关联度阈值设为 60%，低于此值的匹配结果不会显示
- 文档切分大小为 500 字符，Overlap 为 50 字符
