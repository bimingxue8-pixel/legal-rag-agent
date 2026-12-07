"""
全局配置。
所有路径、密钥、运行开关集中在此，便于在不同机器上一处修改。

默认 MOCK_MODE=true：即使没有本地模型 / API 密钥，也能把前端完整跑通并演示
全部交互（检索阶段、流式输出、来源展示、拒答卡片、条款高亮等）。
要接入真实 RAG 链路时，把 MOCK_MODE 设为 false 即可（需 .venv 内已装依赖 + 真实密钥）。
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 项目根目录：notebook / 模型 / 文档所在位置
PROJECT_DIR = Path(os.getenv("PROJECT_DIR", r"D:\trae_prj\trae_project1")).resolve()

# 资源路径
DOCS_DIR = PROJECT_DIR / "docs"
RERANKER_PATH = PROJECT_DIR / "bge-reranker-v2-m3"
EMBEDDING_PATH = PROJECT_DIR / "bert_base"
CHAT_STORE_PATH = PROJECT_DIR / "chat_store.json"

# ----------------------------- 向量库（Milvus Standalone） -----------------------------
# 默认连本机 Docker 中的 Milvus（D:\Milvus\docker-compose.yml）；也可用环境变量指向远端集群
MILVUS_URI = os.getenv("MILVUS_URI", "http://localhost:19530")
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", "")
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "legal_kb")
# GLM embedding-2 输出 1024 维；更换 embedding 模型必须同步改这里并重建集合
MILVUS_DIM = int(os.getenv("MILVUS_DIM", "1024"))
# L2 与原 Chroma collection 默认的 hnsw:space=l2 对齐，避免迁移后排序漂移
MILVUS_SIMILARITY_METRIC = os.getenv("MILVUS_SIMILARITY_METRIC", "L2")
# BM25 需要原始文本节点：向量库不持有 docstore，节点由迁移脚本导出成快照
MILVUS_NODES_PATH = PROJECT_DIR / "milvus_store" / "nodes.jsonl"

# 历史 Chroma 数据：仅供 migrate_chroma_to_milvus.py 迁移使用，服务运行时不再读取
CHROMA_LEGACY_PATH = PROJECT_DIR / "chroma_store" / "falvtiaoli"
CHROMA_LEGACY_COLLECTION = "collection_2nd"

# 运行态数据（会话元数据 / 历史 / 反馈）
DATA_DIR = PROJECT_DIR / "backend" / "data"
SESSIONS_META_PATH = DATA_DIR / "sessions.json"
HISTORY_PATH = DATA_DIR / "history.json"
FEEDBACK_DB_PATH = DATA_DIR / "feedback.db"

# 密钥统一放在项目根目录的 .env（notebook 中变量名为 GLM_API_KEY / DS_API_KEY；
# .env 中实际为 DEEPSEEK_API_KEY / DEEPSEEK_URL）。
# 注意：os.getenv 的第二个参数只是「环境变量不存在时的兜底值」。
# 换 key 请改 .env，不要在这里填明文，也不要改这里的默认值。
load_dotenv(PROJECT_DIR / ".env")

GLM_API_KEY = os.getenv("GLM_API_KEY", "")
GLM_URL = os.getenv("GLM_URL", "https://open.bigmodel.cn/api/paas/v4/")
DS_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DS_URL = os.getenv("DEEPSEEK_URL", "https://api.deepseek.com")

# ----------------------------- 大模型（LLM）-----------------------------
# 主 LLM 选择：
#   auto      启动预热时探测 DeepSeek，key 失效/不可达则自动降级到 GLM（默认）
#   deepseek  强制使用 DeepSeek
#   glm       强制使用 GLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").lower()
DS_MODEL = os.getenv("DS_MODEL", "deepseek-flash")
# 降级模型：glm-5.3-flashx-legal 实测能稳定输出规范的 ReAct Thought/Action，
# 并严格按知识库内容作答。glm-4.5-air 关闭思考后会自行编造 Observation（幻觉），不用。
# 注意 flashx 系列「始终思考」，必须给足 max_tokens，否则思维链吃光预算、content 为空。
GLM_CHAT_MODEL = os.getenv("GLM_CHAT_MODEL", "glm-5.3-flashx-legal")
# 仅对支持该参数的智谱模型生效；留空表示不发送 thinking 字段
GLM_THINKING = os.getenv("GLM_THINKING", "")
GLM_EMBEDDING_MODEL = os.getenv("GLM_EMBEDDING_MODEL", "embedding-2")

# OpenAI SDK 默认 timeout=600s、max_retries=2：模型服务异常时会让请求挂十几分钟。
# 这里显式收紧，失败快速暴露，配合上面的自动降级。
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "1"))
LLM_PROBE_TIMEOUT = float(os.getenv("LLM_PROBE_TIMEOUT", "4"))
# LlamaIndex 用它估算 prompt 可用空间（metadata 语义），别设太大
LLM_NUM_OUTPUT = int(os.getenv("LLM_NUM_OUTPUT", "1024"))
# 实际发给 API 的 max_tokens：推理型模型的思维链与正式回答共享这个预算，
# 实测 synthesis 阶段思维链可达约 4000 字符，给 3072 才不会把 content 挤空。
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "3072"))
LLM_CONTEXT_WINDOW = int(os.getenv("LLM_CONTEXT_WINDOW", "16384"))

# 运行开关
MOCK_MODE = os.getenv("MOCK_MODE", "true").lower() in ("1", "true", "yes")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

# ----------------------------- 数据库（MySQL） -----------------------------
# 用户 / 会话 / 历史统一落 MySQL，实现多租户隔离与权限控制。
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "root")
MYSQL_DB = os.getenv("MYSQL_DB", "legal_kb")
# 建库用的连接（无具体库名），仅用于首次 CREATE DATABASE
MYSQL_ROOT_DB = os.getenv("MYSQL_ROOT_DB", "mysql")

# ----------------------------- 认证 -----------------------------
# JWT 密钥：生产务必通过环境变量覆盖；此处仅为本地演示默认值。
JWT_SECRET = os.getenv("JWT_SECRET", "dev-only-change-me-in-prod")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = int(os.getenv("JWT_EXPIRE_HOURS", "72"))

# 启动种子管理员（仅当 users 表为空时创建）
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "admin@local")

# 是否开放自助注册（普通用户）。设为 false 时只能由管理员在后台创建账号。
OPEN_REGISTER = os.getenv("OPEN_REGISTER", "true").lower() in ("1", "true", "yes")

# 业务参数
TOKEN_LIMIT = 4096
REFUSAL_PREFIX = "根据现有本地资料，无法回答"

# ----------------------------- 性能 -----------------------------
# 真实模式首次构建 pipeline 需加载 bge-reranker（约 2.2G）到 CPU，实测 ~25s。
# 启动时后台预热，把这段耗时从「首次提问」挪到「后端启动」，用户提问即可直接进入检索。
PREWARM_PIPELINE = os.getenv("PREWARM_PIPELINE", "true").lower() in ("1", "true", "yes")

# 检索规模：CPU 上 bge-reranker-v2-m3 约 0.3s/条，缩小候选可明显缩短重排耗时。
# 默认保持原有召回质量；如追求更快响应可整体调小（如 10/10/8/4）。
VECTOR_TOP_K = int(os.getenv("VECTOR_TOP_K", "20"))
BM25_TOP_K = int(os.getenv("BM25_TOP_K", "20"))
FUSION_TOP_K = int(os.getenv("FUSION_TOP_K", "15"))
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "5"))

# 单次问答最长等待（秒），超时后返回明确错误而不是无限转圈
CHAT_TIMEOUT = float(os.getenv("CHAT_TIMEOUT", "180"))

# 流式节奏：把已生成的完整答案切成小块逐步下发，制造“逐字输出”的观感
STREAM_DELAY = float(os.getenv("STREAM_DELAY", "0.012"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "3"))
