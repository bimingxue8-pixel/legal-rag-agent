# legal-rag-agent

劳动法知识库 + ReAct Agent 智能问答系统（后端）。面向劳动法咨询的可溯源、防幻觉、多租户 RAG 问答服务，提供 FastAPI REST 接口与 SSE 流式问答。

## 主要模块

| 文件 | 说明 |
|---|---|
| `main.py` | FastAPI 入口，18 个 REST 端点 + SSE 流式问答 |
| `legal_service.py` | 核心链路：向量 + BM25 混合检索、RRF 融合、bge-reranker 精排、ReAct Agent |
| `legal_tools.py` | 工作年限、加班工资、最低工资三个确定性计算工具 |
| `db.py` / `auth.py` | MySQL 多租户存储、bcrypt + JWT 鉴权与角色管理 |
| `config.py` | 路径、模型、数据库与运行开关，密钥一律从环境变量读取 |
| `diagnose_latency.py` / `migrate_chroma_to_milvus.py` | 延迟排查与向量库迁移脚本 |
| `项目介绍.md` | 完整项目介绍、设计与面试讲解材料 |

## 快速开始

```bash
pip install -r requirements.txt
python main.py
```

默认 `MOCK_MODE=true`，无需模型和 API 密钥即可跑通完整交互演示。接入真实链路时，在项目根目录创建 `.env`（该文件已被 Git 忽略），配置 `GLM_API_KEY`、`DEEPSEEK_API_KEY`、`MILVUS_URI`、`MYSQL_*` 等变量，并将 `MOCK_MODE` 设为 `false`。

> 请勿把密钥写进代码或提交到仓库。运行数据目录 `data/` 与 IDE 配置 `.idea/` 也已加入 `.gitignore`。
