# LangChain Agent 项目

基于 LangChain 的智能助手，支持 RAG 知识库检索、联网搜索、天气查询等多种工具调用能力。

## 功能特性

- 🤖 **智能 Agent**: 基于 ReAct 模式的自主决策 Agent
- 📚 **RAG 知识库**: 支持本地文档向量化检索
- 🔍 **联网搜索**: DuckDuckGo 实时搜索
- 🌤️ **天气查询**: 支持当前天气和预报查询
- 🧠 **对话记忆**: 支持多轮对话和用户偏好记忆
- ✨ **反思机制**: 可选的回答质量反思优化

## 项目结构

```
agent_langchain/
├── config.py              # 配置文件（API Key 等）
├── llm_spark.py           # 讯飞星火 LLM 封装
├── embedding_zhipu.py     # 智谱 Embedding 封装
├── main.py               # 主程序入口
├── init_rag.py           # RAG 知识库初始化
├── tools/                # 工具模块
│   ├── rag_tool.py       # RAG 检索工具
│   ├── search_tool.py    # 联网搜索工具
│   └── weather_tool.py  # 天气查询工具
├── memory/               # 对话记忆
│   ├── history.py        # 标准记忆
│   └── light_memory.py  # 轻量记忆
├── agent/                # Agent 核心
│   ├── smart_assistant.py          # 基础 Agent
│   └── self_reflective_assistant.py # 带反思的 Agent
├── docs/                 # 知识库文档（放置 PDF）
└── chroma_db/            # 向量数据库存储
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

复制配置文件模板：

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入你的 API Key：

```env
# 讯飞星火 LLM
SPARK_API_KEY=your_spark_api_key
SPARK_APP_ID=your_app_id
SPARK_API_SECRET=your_api_secret

# 智谱 Embedding
ZHIPU_API_KEY=your_zhipu_api_key
```

### 3. 初始化知识库（可选）

将 PDF 文档放入 `docs/` 目录，然后运行：

```bash
python init_rag.py
```

### 4. 运行程序

```bash
python main.py
```

## 使用命令

| 命令 | 说明 |
|------|------|
| `/help` | 显示帮助 |
| `/reset` | 重置对话历史 |
| `/history` | 显示对话历史 |
| `/stats` | 查看知识库状态 |
| `/reflection` | 切换反思机制 |
| `/quit` | 退出程序 |

## API 申请

### 讯飞星火 LLM

1. 访问 [讯飞开放平台](https://xinghuo.xfyun.cn/)
2. 注册账号并创建应用
3. 获取 API Key、App ID、API Secret

### 智谱 Embedding

1. 访问 [智谱 AI 开放平台](https://open.bigmodel.cn/)
2. 注册账号
3. 获取 API Key

## 学习资源

- [LangChain 官方文档](https://python.langchain.com/docs)
- [讯飞星火 API 文档](https://www.xfyun.cn/doc/spark/)
- [智谱 AI 文档](https://open.bigmodel.cn/dev/api#/)

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！
