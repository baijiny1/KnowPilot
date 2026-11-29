# 本地运行

在 PowerShell 中进入项目根目录后执行以下命令。

```powershell
.\local.ps1 start
.\local.ps1 status
.\local.ps1 stop
```

`start` 会在后台启动 PostgreSQL、Redis、Ollama、后端、Celery Worker 和前端。重复启动会复用已有进程。`stop` 保留数据库、文件和模型。

- 网页：<http://127.0.0.1:5173>
- API 文档：<http://127.0.0.1:8000/docs>
- Python 环境：`D:\anaconda3\envs\nodagent`，Python 3.11。可用 `conda activate nodagent` 激活。
- Python 与数据库依赖安装在此独立 Conda 环境中，前端依赖在 `frontend/node_modules` 中。
- 服务仅监听本机回环地址。

## 配置与数据

模型服务和数据库配置位于 `.env`。修改后执行一次 `stop` 和 `start`。此文件包含凭据，已由项目的 `.gitignore` 排除。

| 内容 | 位置 |
| --- | --- |
| PostgreSQL 数据 | `.venv/postgres-data` |
| Redis 数据 | `.venv/redis-data` |
| Ollama 程序 | `.venv/ollama` |
| `qwen3-embedding:4b` 模型 | `.venv/ollama-models` |
| 上传文件 | `data/uploads` |
| 服务日志 | `logs` |
| 本地服务进程记录 | `.venv/local-processes.json` |

不要删除上述数据目录来停止服务。请使用 `local.ps1 stop`。

## Windows 运行适配

`scripts/run_windows.py` 使用 psycopg 异步 PostgreSQL 连接要求的 Windows Selector event loop。Celery 使用 `solo` 模式。启动脚本优先使用 IPv4，并让回环地址通过 `NO_PROXY` 直连，避免本机 IPv6 解析与系统代理导致的连接问题。

GitHub 外部工具尚未配置，需要另外提供 `GITHUB_PERSONAL_ACCESS_TOKEN` 并启动 GitHub MCP 服务；当前时间、天气与 GitHub 共用 External Agent 路径，因此该外部工具路径也暂不可用。本地 stdio MCP 在 Windows Selector event loop 下另有子进程兼容限制。普通对话、文档处理和知识库检索不依赖这条路径。

## 已验证

2026-10-16 本机验证：前端构建通过，Python 依赖检查通过，项目自带的 9 项后端测试通过；网页流式对话、服务停止后重新启动、聊天记录持久化、真实 1024 维 Embedding、Celery 文档处理、向量检索及带来源引用的知识库回答均已验证。

工作区 `Local Workspace` 中保留了一份人工编写的测试文档 `local-verification.txt` 和验证会话，供首次体验使用。详细检查结果在 `logs/runtime-verification.json`。

模型约 2.5 GB，已按官方 Ollama 清单下载并验证 SHA256。当前网络的代理 DNS 会影响 Ollama 原生拉取流程，已下载的这个模型可直接使用；后续添加模型时可能需要先处理代理 DNS 配置。
