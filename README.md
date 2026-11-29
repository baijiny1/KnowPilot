# KnowPilot

KnowPilot 是一个按工作区组织文档和对话的 AI 知识库。上传 PDF、Markdown 或 TXT 后，可以用自然语言提问，在回答下方展开引用，核对原文片段、文件名和可用的 PDF 页码。

## 从上传到有出处的回答

以一份差旅报销手册为例。

1. 在网页左下角创建或选择工作区，进入「知识库文档」上传手册。后端保存原文件，将处理任务放入 Redis 队列，Celery Worker 从队列中取出任务。
2. Worker 提取文本，按最多 1,000 个字符切块，相邻块的目标重叠长度为 200 个字符。它调用宿主机上的 Ollama 生成向量，把文本、元数据和向量写入 PostgreSQL 的 `document_chunks` 表。文档状态变为 `completed` 后即可检索。
3. 在同一工作区提问「根据报销手册，出差回来后几天内要提交申请？」。LangGraph 路由器将文档内容问题交给知识库 Agent，检索工具把问题转为向量，在本工作区已处理完成的文档中按余弦距离取回最相关的片段。
4. 检索工具为片段分配 `[1]`、`[2]` 等来源编号。网页通过 SSE（服务器发送事件）接收回答与来源，展开「引用来源」即可检查所引片段是否支持回答。

如果只想检查检索质量，可直接调用 `POST /api/workspaces/{workspace_id}/search`，请求体为 `{"query":"差旅报销时限","top_k":5}`。`top_k` 可取 1 至 20，默认 5。结果包含片段正文、文档 ID、向量排名、余弦距离及相似度。排序只使用向量距离，返回结构中的关键词和 RRF 字段为兼容字段。[检索实现](backend/app/services/retrieval_service.py) · [引用生成](backend/app/services/citation_service.py)

## 对话如何执行

每轮对话先经过路由器。路由器根据意图选择一条路径，结果汇合到 Chat 节点生成最终答复。路由器和各 Agent 共用 DeepSeek 模型配置。[主图定义](backend/app/graphs/main_graph.py)

| 用户请求 | 执行方式 |
| --- | --- |
| 普通对话 | 直接进入 Chat 节点。 |
| 查文档内容 | Knowledge Agent 调用工作区向量检索，返回原文和引用编号。 |
| 查有哪些文档、是否处理完成 | Document Agent 查询文档记录和处理状态。文档页也可查看切块并重试失败任务。 |
| 记住个人偏好或项目约定 | Memory Agent 将用户级记忆按用户 ID 保存，可跨工作区使用。工作区级记忆属于当前工作区，可在后续会话中读取。 |
| 查时间、天气或 GitHub | External Agent 同时连接本地 stdio MCP 和 GitHub HTTP MCP。前者提供时区时间和 Open-Meteo 天气，后者以只读方式查询仓库、Issue 和 PR。 |
| 在对话中删除文档 | 主图确定目标后暂停，网页显示确认卡。批准后执行删除，拒绝则保留文档。文档页的删除按钮会先将请求填入对话框。直接调用 REST 删除接口会立即执行，因此 API 调用方需自行处理确认。 |

PostgreSQL 分别保存聊天记录、LangGraph 检查点和长期记忆。聊天记录用于重开历史对话，检查点用于恢复暂停的流程，长期记忆用于在新对话中沿用用户偏好和工作区约定。

## 使用 Docker Compose 启动

需要 Docker Compose、宿主机上的 Ollama，以及可用的 DeepSeek API Key。以下命令均在仓库根目录执行。

**1. 配置模型和数据库**

首次运行时，将 [.env.example](.env.example) 复制为 `.env`。已有部署继续使用原来的 `.env` 和数据库凭据。

| 配置项 | 用途 |
| --- | --- |
| `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL` | 对话与路由使用的密钥和模型名。模型名填写账号可调用的模型。 |
| `POSTGRES_USER`、`POSTGRES_PASSWORD`、`POSTGRES_DB` | 首次初始化 PostgreSQL 并连接应用数据库。 |
| `EMBEDDING_MODEL_NAME`、`EMBEDDING_DIMENSION` | 默认 `qwen3-embedding:4b`、1,024 维。已有库的向量列维度须与模型输出一致。 |
| `GITHUB_PERSONAL_ACCESS_TOKEN` | 使用外部工具时填写。当前 External Agent 会同时打开两个 MCP 连接，时间和天气请求也依赖 GitHub MCP 可用。 |

启动宿主机的 Ollama 服务，拉取默认模型。Compose 中的后端和 Worker 都通过 `host.docker.internal:11434` 访问它，需确保该地址从容器内可达。

```sh
ollama pull qwen3-embedding:4b
```

**2. 初始化空数据库**

后端在导入向量检索服务时就会检查 `document_chunks` 表。首次使用空库时，先启用 pgvector 扩展并创建业务表，再启动后端。

```sh
docker compose up -d --wait postgres
echo 'CREATE EXTENSION IF NOT EXISTS vector' | docker compose exec -T postgres sh -c 'psql -v ON_ERROR_STOP=1 -U $POSTGRES_USER -d $POSTGRES_DB'
docker compose build backend
docker compose run --rm --no-deps backend python -c "import backend.app.models; from backend.app.db.database import Base, engine; Base.metadata.create_all(engine)"
```

**3. 启动服务**

```sh
docker compose up -d --build
docker compose ps
```

打开 [KnowPilot 网页](http://localhost:3000) 创建工作区。后端提供 [交互式 API 文档](http://localhost:8000/docs) 和 [健康检查](http://localhost:8000/api/health)。若文档处理失败，可用 `docker compose logs --tail=100 worker` 查看解析或 Ollama 调用错误。

可选的 HNSW 索引可用 `docker compose exec backend python -m scripts.create_vector_index` 创建。脚本会先检查同名索引。上传原件位于 `data/uploads/`，PostgreSQL 使用独立命名卷。停止服务用 `docker compose down`，保留卷供下次启动。[Compose 配置](docker-compose.yml)

## 开发与验证

| 入口 | 内容 |
| --- | --- |
| [frontend/src](frontend/src) | React、TypeScript、Vite 实现的对话页和文档页。 |
| [backend/app/api/routes](backend/app/api/routes) | FastAPI 路由，覆盖工作区、文档、检索、对话、历史记录与记忆。 |
| [backend/app/graphs](backend/app/graphs) · [backend/app/agents](backend/app/agents) | LangGraph 路由、专职 Agent、删除确认和恢复流程。 |
| [backend/app/tasks](backend/app/tasks) · [backend/app/services](backend/app/services) | Celery 文档任务、解析、向量检索、引用和持久化。 |
| [backend/tests](backend/tests) | 记忆作用域和删除目标解析的单元测试。在后端服务就绪后运行 `docker compose exec backend python -m unittest discover -s backend/tests -v`。 |

前端可在 `frontend/` 下执行 `npm ci` 和 `npm run dev`，通过 Vite 代理连接本机 8000 端口的后端。生产构建命令为 `npm run build`。本工作区另有一套已配置的 [Windows 本地启动说明](LOCAL_RUN.md)。

**历史评测。** 2026-10-18 在提交 `d7853fde9293` 上记录了两组固定子集结果。MIRACL 中文检索使用 50 个问题和 2,000 个候选段落，前五条至少命中一条相关段落的问题占 96%，nDCG@10 为 0.807。HotpotQA 问答使用 50 个问题，答案严格匹配 28/50，答案 F1 为 74.78%。这些数字仅描述该版本、语料与评测设置。[评测方法与结果文件说明](evals/README.md)
