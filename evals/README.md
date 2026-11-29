# KnowPilot 实际评测

所有下载、缓存、临时文件、评测依赖和报告均保存在当前项目内。

本次运行计划：

1. MIRACL 中文开发集：固定抽取 50 个问题，约 2,000 个原始候选段落；包含所选问题的全部已标注相关段落，使用 KnowPilot 的真实检索接口。报告 Hit@5、Recall@10、nDCG@10、耗时和请求失败。
2. HotpotQA distractor 验证集：固定抽取 50 个问题，各题独立 Workspace，使用其原始候选文章和 KnowPilot 的真实聊天接口。报告答案与证据得分、引用有效性、实际执行路径、耗时和模型调用用量。
3. 使用 Ragas 对实际回答补充证据忠实度与语义正确性评分，保存评分明细；模型评分不是人工核验结果。
4. 复跑现有测试，并补充当前项目的删除确认、记忆范围和文档处理检查。

边界：这是适配子集上的项目评测，不能与官方全量榜单直接比较。保留原始数据、选题清单、文件哈希、模型配置、逐题输出、运行错误和报告。不修改业务模型、提示词或检索策略来提高本次成绩。LangSmith 没有凭据时，保存本地执行记录，并明确报告未接入。

运行过程中每完成一个案例就保存结果，意外中断后只继续尚未完成的案例，不重复调用已经完成的模型请求。请求失败和评分失败单独记录，不作为成功案例。

## 结果文件

- `results/report.html`：可以直接打开的中文报告。
- `results/report.md`：同一份报告的文本版本。
- `results/summary.json`：完整指标、评分覆盖数量和限制。
- `results/hotpot-details.csv`：逐题参考答案、实际答案和成绩。
- `results/hotpot/`、`results/miracl/`：真实接口的原始返回。
- `results/ragas/`、`results/judge-api/`：Ragas及引用支持评分明细、实际裁判返回和用量。
- `results/traces/`：模型及工具的本地执行记录。
- `results/functional.json`：真实上传、记忆、SSE及删除确认检查。
- `results/completion-audit.json`：最终完整性核查。
- `results/langsmith-readback.json`：从平台回读执行记录和评分的核查结果。

## 本次使用的程序

先在项目根目录执行 `. ./evals/env.ps1`，让缓存与临时文件保存在本项目中。

| 程序 | 作用 | 使用的Python |
|---|---|---|
| `prepare.py --suite hotpot` | 固定抽取公开问答数据 | 原项目Conda环境 |
| `corpus_fallback.py` | 下载校验MIRACL原始文件并提取固定子集 | 原项目Conda环境 |
| `ingest.py hotpot` / `ingest.py miracl` | 使用项目原有模型和数据结构入库 | 原项目Conda环境 |
| `server.py` | 在本机18000端口运行带记录的原项目接口 | 原项目Conda环境 |
| `run.py hotpot` / `run.py miracl` | 批量请求真实接口并逐题保存 | 原项目Conda环境 |
| `judge.py` | 对已保存回答运行Ragas及引用支持评分 | `evals/.venv/Scripts/python.exe` |
| `functional.py` | 使用专用测试资料检查实际流程 | 原项目Conda环境 |
| `score.py` | 使用官方答案评分算法与ir-measures汇总报告 | `evals/.venv/Scripts/python.exe` |
| `publish.py` | 将本地实际记录及评分导入LangSmith | 原项目Conda环境 |
| `verify.py` | 检查题目数量、来源、评分及结果完整性 | 评测独立环境或原项目Conda环境 |

原项目Python为 `D:/anaconda3/envs/nodagent/python.exe`。评分依赖安装在当前目录的 `evals/.venv`，版本见 `requirements-scoring.txt`；没有全局安装，也没有替换原项目的依赖。

这些入口会保留已完成案例，用于本次运行和中断续跑。重新评测改动后的项目时，需要使用新的结果目录和独立会话，不能把旧的缓存成绩当成新成绩。

## LangSmith

连接配置由用户在项目根目录 `.env` 中填写。报告和代码中不保存API Key。

本次问答执行记录从本地真实记录导入，保留原始时间和模型/工具调用，子调用层级经过简化；这不是重新运行模型得到的第二次成绩。自动记录新请求也另做了真实验证。模型辅助评分使用配置中的同一个DeepSeek模型，存在同模型判断偏差；这些分数不等于人工判定正确率。
