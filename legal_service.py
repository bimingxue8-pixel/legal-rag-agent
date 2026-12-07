"""
RAG 链路封装 + 会话管理。

职责：
1. 把 notebook 里的 engine / agent 初始化抽成模块级单例（build_pipeline）。
2. 用 session_id 作为 chat_store_key，替代 notebook 中硬编码的 user_001，实现多用户 / 多会话隔离。
3. 提供 chat_stream()：以 SSE 事件序列（stage → token… → done）流式返回答案、来源与拒答标记。
4. 维护会话元数据（sessions.json）与可被前端恢复的历史（history.json）。

注意：真实模式下 build_pipeline 需加载 bge-reranker 到 CPU（实测约 25s）。
默认由 main.py 在启动时后台预热（PREWARM_PIPELINE），首次提问不再承担这段耗时；
未预热时仍会在首次请求懒加载，但会持续推送带等待秒数的阶段事件，不会界面空转。
Milvus 需先启动（D:\Milvus\start.bat），并用 migrate_chroma_to_milvus.py 完成历史数据迁移。
"""
import os
import sys
import re
import json
import time
import uuid
import queue
import threading
from datetime import datetime, timezone
from pathlib import Path

import config as cfg
from sse import sse
import db as dbmod
from db import ConversationSession, Message, User

# ----------------------------- 通用工具 -----------------------------
DATA_DIR = cfg.DATA_DIR
DATA_DIR.mkdir(parents=True, exist_ok=True)

REFUSAL_PREFIX = cfg.REFUSAL_PREFIX
# 匹配答案里的条款引用： [《中华人民共和国劳动法》第二条]
CITATION_RE = re.compile(r"\[(《[^》]+》[^\[\]]*?)\]")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def chunk_text(text: str, size: int = cfg.CHUNK_SIZE):
    """把完整答案切成小块，便于逐字流式下发。"""
    for i in range(0, len(text), size):
        yield text[i:i + size]


def load_json(path, default):
    p = Path(path)
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ----------------------------- 持久化（会话 / 历史，全部落 MySQL，按 owner_id 隔离） -----------------------------
def _msg_to_dict(m: Message) -> dict:
    return {
        "id": f"{m.session_id}-{m.seq}",
        "role": m.role,
        "content": m.content or "",
        "sources": json.loads(m.sources) if m.sources else [],
        "citations": json.loads(m.citations) if m.citations else [],
        "is_refusal": bool(m.is_refusal),
        "created_at": m.created_at.isoformat() if m.created_at else None,
    }


def _touch_session(db, sid: str, owner_id: int, title: str):
    """确保会话存在并返回其实例（不提交，由调用方提交）。"""
    s = db.get(ConversationSession, sid)
    if s is None:
        s = ConversationSession(
            id=sid, owner_id=owner_id, title=title,
            created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
        )
        db.add(s)
    return s


def _ensure_session_meta(sid: str, first_message: str, owner_id: int):
    db = dbmod.SessionLocal()
    try:
        title = (first_message[:18] + "…") if len(first_message) > 18 else first_message
        s = db.get(ConversationSession, sid)
        if s is None:
            db.add(ConversationSession(
                id=sid, owner_id=owner_id, title=title,
                created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
            ))
        else:
            s.updated_at = datetime.now(timezone.utc)
        db.commit()
    finally:
        db.close()


def _record_user(sid: str, message: str, owner_id: int):
    """追加一条 user 历史记录，并刷新会话计数。"""
    db = dbmod.SessionLocal()
    try:
        s = _touch_session(db, sid, owner_id, message[:18])
        seq = db.query(Message).filter(Message.session_id == sid).count() + 1
        db.add(Message(session_id=sid, owner_id=owner_id, seq=seq, role="user",
                       content=message, created_at=datetime.now(timezone.utc)))
        db.flush()
        s.message_count = db.query(Message).filter(
            Message.session_id == sid, Message.role == "user").count()
        s.updated_at = datetime.now(timezone.utc)
        db.commit()
    finally:
        db.close()


def _finalize(sid: str, answer: str, sources, citations, is_refusal: bool, owner_id: int):
    """追加一条 assistant 历史记录，并刷新会话计数。"""
    db = dbmod.SessionLocal()
    try:
        title = (answer[:18] + "…") if len(answer) > 18 else answer
        s = _touch_session(db, sid, owner_id, title)
        seq = db.query(Message).filter(Message.session_id == sid).count() + 1
        db.add(Message(
            session_id=sid, owner_id=owner_id, seq=seq, role="assistant",
            content=answer,
            sources=json.dumps(sources or [], ensure_ascii=False),
            citations=json.dumps(citations or [], ensure_ascii=False),
            is_refusal=bool(is_refusal),
            created_at=datetime.now(timezone.utc),
        ))
        db.flush()
        s.message_count = db.query(Message).filter(
            Message.session_id == sid, Message.role == "user").count()
        s.updated_at = datetime.now(timezone.utc)
        db.commit()
    finally:
        db.close()


def list_sessions(owner_id: int):
    """只返回当前用户自己的会话（多租户隔离的核心）。"""
    db = dbmod.SessionLocal()
    try:
        rows = db.query(ConversationSession).filter(
            ConversationSession.owner_id == owner_id).all()
        items = [{
            "id": s.id,
            "title": s.title,
            "created_at": s.created_at.isoformat() if s.created_at else "",
            "message_count": s.message_count,
            "updated_at": s.updated_at.isoformat() if s.updated_at else "",
        } for s in rows]
        items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        return items
    finally:
        db.close()


def get_history(sid: str, owner_id: int):
    """返回会话历史；会话不存在或不属于当前用户 → 403（管理员同样受限）。"""
    db = dbmod.SessionLocal()
    try:
        s = db.get(ConversationSession, sid)
        if s is None or s.owner_id != owner_id:
            from fastapi import HTTPException, status as _st
            raise HTTPException(status_code=_st.HTTP_403_FORBIDDEN, detail="无权访问该会话")
        msgs = db.query(Message).filter(Message.session_id == sid).order_by(Message.seq).all()
        return [_msg_to_dict(m) for m in msgs]
    finally:
        db.close()


def delete_session(sid: str, owner_id: int):
    db = dbmod.SessionLocal()
    try:
        s = db.get(ConversationSession, sid)
        if s is None or s.owner_id != owner_id:
            from fastapi import HTTPException, status as _st
            raise HTTPException(status_code=_st.HTTP_403_FORBIDDEN, detail="无权删除该会话")
        db.delete(s)  # 级联删除 messages
        db.commit()
    finally:
        db.close()
    if _pipeline:
        _pipeline["chat_store"].store.pop(f"{owner_id}:{sid}", None)
        _safe_persist(_pipeline["chat_store"])


def clear_session(sid: str, owner_id: int):
    db = dbmod.SessionLocal()
    try:
        s = db.get(ConversationSession, sid)
        if s is None or s.owner_id != owner_id:
            from fastapi import HTTPException, status as _st
            raise HTTPException(status_code=_st.HTTP_403_FORBIDDEN, detail="无权操作该会话")
        db.query(Message).filter(Message.session_id == sid).delete()
        s.message_count = 0
        s.updated_at = datetime.now(timezone.utc)
        db.commit()
    finally:
        db.close()
    if _pipeline:
        _pipeline["chat_store"].store.pop(f"{owner_id}:{sid}", None)
        _safe_persist(_pipeline["chat_store"])


def rename_session(sid: str, title: str, owner_id: int):
    db = dbmod.SessionLocal()
    try:
        s = db.get(ConversationSession, sid)
        if s is None or s.owner_id != owner_id:
            from fastapi import HTTPException, status as _st
            raise HTTPException(status_code=_st.HTTP_403_FORBIDDEN, detail="无权操作该会话")
        s.title = title
        s.updated_at = datetime.now(timezone.utc)
        db.commit()
    finally:
        db.close()


# ----------------------------- 真实 RAG 链路（懒加载单例） -----------------------------
_pipeline = None
_pipeline_lock = threading.Lock()
_sessions = {}          # session_id -> {"agent":..., "memory":...}
_sessions_lock = threading.Lock()

_rag_executor = None
_rag_executor_lock = threading.Lock()


def get_rag_executor():
    """所有 RAG 工作固定由同一个专用线程执行。

    pymilvus 2.5 的 `http://` 连接底层是 async-http，绑定「创建它的线程 + event loop」；
    若在预热线程建连接、却在请求线程里检索，会报
    `Failed to search collection`，ReAct Agent 随后重试直至 `Reached max iterations`。
    单线程执行器同时也避免多个请求并发争抢 CPU 上的 bge-reranker。
    """
    global _rag_executor
    with _rag_executor_lock:
        if _rag_executor is None:
            from concurrent.futures import ThreadPoolExecutor
            _rag_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="rag-worker"
            )
        return _rag_executor

LEGAL_QA_TMPL = (
    "你是一名严谨的劳动法律师。请严格依据以下检索到的法律条文或政策文本回答问题。\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "回答规则：\n"
    "1. 如果上下文足以回答问题，请先给出结论，再在结论后以方括号标注所依据的条款编号，"
    "例如：[《中华人民共和国劳动法》第二条]。\n"
    "2. 如果上下文完全没有涉及该问题，请只输出：根据现有本地资料，无法回答该问题。"
    "不要使用你自己的先验知识进行补充或推测。\n"
    "3. 如果上下文只涉及部分内容，请明确说明“现有资料仅涉及……，其余部分无法确认”，"
    "不要编造未出现的条款或结论。\n"
    "4. 使用中文回答，保持法律文本的严谨性，避免口语化表达。\n\n"
    "问题：{query_str}\n"
    "回答："
)

LEGAL_REACT_SYSTEM = """
你是一个严谨的劳动法知识库助手。

你必须遵守以下规则：

1. 当用户询问劳动法、劳动合同、就业政策、工资标准等相关问题时，
   必须调用 laodong_engine 工具查询本地知识库。

2. 回答必须以 laodong_engine 返回的检索资料为依据。
   不得使用模型自身的法律知识补充本地资料中没有的结论。

3. 如果工具返回“根据现有本地资料，无法回答该问题”，
   必须原样输出这句话，不得继续推测或补充答案。

4. 如果检索结果只支持部分结论，必须明确说明哪些内容无法从现有资料确认。

5. 如果工具返回了法律名称、条款编号或政策名称，
   应在最终回答中保留相关引用信息。

6. 如果用户的问题与劳动法知识库无关，
   不调用工具，直接回答：
   这个问题不在当前劳动法知识库的范围内。

7. 最终回答使用中文，面向用户表达。
   不得把内部思考过程、工具调用指令或原始 ReAct 格式展示给用户。

8. 调用工具后，必须根据工具的实际返回结果生成最终回答。
   不得将工具调用指令本身当作最终答案。

9. 当用户询问工作年限时，优先调用 calculate_work_years 工具。
   需要向用户询问入职日期与截止日期（格式 YYYY-MM-DD）。

10. 当用户询问加班工资计算时，优先调用 calculate_overtime_pay 工具。
    需要向用户询问月工资、加班时数与加班类型（工作日/休息日/法定节假日）。

11. 当用户询问最低工资标准时，优先调用 query_minimum_wage 工具。
    需要向用户询问省份与地区类别（一类/二类/三类地区）。

12. 涉及劳动法判断和计算的综合问题，应结合 laodong_engine 和相应的
    FunctionTool，分别获取法律依据和计算结果。

13. 如果计算所需参数缺失，应向用户询问，不得自行编造参数。
"""


def load_bm25_nodes(vector_store=None):
    """为 BM25Retriever 准备原始文本节点。

    VectorStoreIndex.from_vector_store() 只持有向量库引用，docstore 是空的，
    不能再像 notebook 里那样从 index.docstore.docs 取节点（原 Chroma 版在此处有隐患）。
    优先读迁移脚本导出的节点快照；快照缺失时从 Milvus 全量拉回节点重建。
    """
    from llama_index.core.schema import TextNode
    from llama_index.core.vector_stores.utils import metadata_dict_to_node

    snapshot = Path(cfg.MILVUS_NODES_PATH)
    if snapshot.exists():
        nodes = []
        with open(snapshot, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    nodes.append(TextNode.model_validate_json(line))
        if nodes:
            return nodes

    if vector_store is None:
        raise RuntimeError(
            f"BM25 节点快照不存在：{snapshot}，请先运行 migrate_chroma_to_milvus.py"
        )

    rows = vector_store.client.query(
        collection_name=cfg.MILVUS_COLLECTION,
        filter='id != ""',
        output_fields=["*"],
        limit=10000,
    )
    return [metadata_dict_to_node(row) for row in rows]


# ----------------------------- 主 LLM 选择与健壮调用 -----------------------------
def _probe_deepseek() -> bool:
    """探测 DeepSeek key 是否有效。用 /models 列表接口，不消耗 token。"""
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=cfg.DS_API_KEY,
            base_url=cfg.DS_URL,
            timeout=cfg.LLM_PROBE_TIMEOUT,
            max_retries=0,
        )
        client.models.list()
        return True
    except Exception as exc:  # noqa: BLE001
        print(
            f"[llm] DeepSeek 不可用（{type(exc).__name__}: {str(exc)[:120]}），"
            f"自动降级到 GLM {cfg.GLM_CHAT_MODEL}",
            flush=True,
        )
        return False


def _pick_llm_spec():
    """返回 (model, api_key, base_url, label)。auto 模式下按探测结果选主 LLM。"""
    provider = cfg.LLM_PROVIDER
    if provider == "deepseek":
        use_ds = True
    elif provider == "glm":
        use_ds = False
    else:
        use_ds = _probe_deepseek()
    if use_ds:
        return cfg.DS_MODEL, cfg.DS_API_KEY, cfg.DS_URL, "DeepSeek"
    return cfg.GLM_CHAT_MODEL, cfg.GLM_API_KEY, cfg.GLM_URL, "GLM"


def prewarm_pipeline():
    """把约 30s 的 CPU 模型加载从首次提问挪到启动阶段。

    只向 RAG 专用线程投递任务，函数本身立即返回；失败只记日志，不影响服务启动。
    """
    if cfg.MOCK_MODE or not cfg.PREWARM_PIPELINE:
        return

    def task():
        started = time.time()
        print("[prewarm] 开始预构建 RAG 链路…", flush=True)
        try:
            get_pipeline()
            print(f"[prewarm] RAG 链路就绪，耗时 {time.time() - started:.1f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[prewarm] 预热失败（将在首次请求时重试）：{type(exc).__name__}: {exc}",
                flush=True,
            )

    get_rag_executor().submit(task)


def build_pipeline():
    """依据 notebook 逻辑构建 RAG 链路单例。仅在非 MOCK 模式、首次请求时执行。"""
    proj = str(cfg.PROJECT_DIR)
    if proj not in sys.path:
        sys.path.insert(0, proj)

    from core.model import ChatGLM, ChatGLMEmbeddings, to_message_dicts
    from llama_index.core.llms import ChatMessage, ChatResponse, CompletionResponse, MessageRole
    from llama_index.core import Settings, VectorStoreIndex
    from llama_index.vector_stores.milvus import MilvusVectorStore
    from llama_index.core.postprocessor import SentenceTransformerRerank
    from llama_index.core.retrievers import VectorIndexRetriever, QueryFusionRetriever
    from llama_index.core.query_engine import RetrieverQueryEngine
    from llama_index.core.tools import QueryEngineTool, ToolMetadata
    from llama_index.retrievers.bm25 import BM25Retriever
    from llama_index.core import PromptTemplate
    from llama_index.core.response_synthesizers import get_response_synthesizer
    from llama_index.core.storage.chat_store import SimpleChatStore
    from llama_index.core.memory import ChatMemoryBuffer
    from llama_index.core.agent import ReActAgent
    from llama_index.core.agent.react.formatter import ReActChatFormatter
    from llama_index.core.agent.react.prompts import CONTEXT_REACT_CHAT_SYSTEM_HEADER
    from llama_index.core.tools import FunctionTool
    from legal_tools import TOOL_FUNCS

    class RobustChatGLM(ChatGLM):
        """修正 core.model.ChatGLM 的两个会拖垮请求的问题。

        1. 原 complete() 捕获异常后 `return rsp`，而 rsp 未赋值 -> UnboundLocalError，
           把真正的 401/超时错误掩盖成莫名其妙的报错；这里让异常直接上抛。
        2. 原 OpenAI 客户端未设 timeout / max_retries，服务异常时单次调用可挂 600s
           并重试 2 次；这里显式收紧到 cfg.LLM_TIMEOUT。
        """

        def _get_client(self):
            if self._client is None:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=cfg.LLM_TIMEOUT,
                    max_retries=cfg.LLM_MAX_RETRIES,
                )
            return self._client

        def _chat(self, messages, stream=False):
            # 推理型模型会先产出 reasoning_content，若不显式给足 max_tokens，
            # 思维链可能吃光预算使 content 为空，ReAct 解析失败并耗尽迭代次数。
            kwargs = {
                "model": self.model,
                "messages": messages,
                "top_p": self.top_p,
                "temperature": self.temperature,
                "max_tokens": cfg.LLM_MAX_TOKENS,
            }
            # 部分智谱模型支持关闭/降低思考；默认留空不发送（flashx 系列始终思考）。
            # DeepSeek 不识别该参数，因此按 base_url 区分。
            if cfg.GLM_THINKING and (self.base_url or "").rstrip("/") == cfg.GLM_URL.rstrip("/"):
                kwargs["extra_body"] = {"thinking": {"type": cfg.GLM_THINKING}}
            response = self._get_client().chat.completions.create(**kwargs)
            if os.getenv("LLM_DEBUG") and not stream:
                msg = response.choices[0].message
                print(
                    f"[llm] reasoning_len={len(getattr(msg, 'reasoning_content', '') or '')} "
                    f"content_len={len(msg.content or '')} content={(msg.content or '')[:600]!r}",
                    flush=True,
                )
            return response

        def complete(self, prompt: str, **kwargs) -> CompletionResponse:
            response = self._chat([{"role": "user", "content": prompt}])
            text = response.choices[0].message.content or ""
            return CompletionResponse(text=str(text), raw=response, additional_kwargs={})

        def chat(self, messages, **kwargs) -> ChatResponse:
            response = self._chat(to_message_dicts(messages))
            msg = response.choices[0].message
            return ChatResponse(
                message=ChatMessage(content=msg.content or "", role=MessageRole(msg.role)),
                raw=response,
                additional_kwargs={},
            )

    class RobustEmbeddings(ChatGLMEmbeddings):
        """查询 embedding 同样需要超时保护，避免外部 API 卡住整个检索。"""

        def _get_client(self):
            if self._client is None:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=cfg.LLM_TIMEOUT,
                    max_retries=cfg.LLM_MAX_RETRIES,
                )
            return self._client

    # auto 模式下若 DeepSeek key 失效（当前实测 401），自动改用已验证可用的 GLM
    model, api_key, base_url, label = _pick_llm_spec()
    main_llm = RobustChatGLM(
        model=model, api_key=api_key, base_url=base_url,
        num_output=cfg.LLM_NUM_OUTPUT,
        context_window=cfg.LLM_CONTEXT_WINDOW,
    )
    Settings.llm = main_llm
    print(f"[llm] 主模型：{label} / {model}（timeout={cfg.LLM_TIMEOUT}s）", flush=True)

    # 注意：Milvus 里存的是 GLM embedding-2 的 1024 维向量，查询必须用同一模型。
    # 原代码还加载了 bert_base(1.3G) 却从未使用，已移除，可省下加载时间与内存。
    glm_embeddings = RobustEmbeddings(
        model=cfg.GLM_EMBEDDING_MODEL, api_key=cfg.GLM_API_KEY, base_url=cfg.GLM_URL
    )

    vector_store = MilvusVectorStore(
        uri=cfg.MILVUS_URI,
        token=cfg.MILVUS_TOKEN,
        collection_name=cfg.MILVUS_COLLECTION,
        dim=cfg.MILVUS_DIM,
        similarity_metric=cfg.MILVUS_SIMILARITY_METRIC,
        overwrite=False,
    )
    index = VectorStoreIndex.from_vector_store(
        vector_store, embed_model=glm_embeddings
    )

    # BM25 需要原始节点：向量库不持有 docstore，改从节点快照 / Milvus 取回
    base_nodes = load_bm25_nodes(vector_store)

    vector_retriever = VectorIndexRetriever(
        index=index, similarity_top_k=cfg.VECTOR_TOP_K
    )
    bm25_retriever = BM25Retriever.from_defaults(
        nodes=base_nodes, similarity_top_k=cfg.BM25_TOP_K
    )
    # num_queries=1 时融合检索器不会调用 LLM 生成查询变体，不产生额外网络开销
    hybrid_retriever = QueryFusionRetriever(
        [vector_retriever, bm25_retriever],
        similarity_top_k=cfg.FUSION_TOP_K,
        num_queries=1,
        mode="reciprocal_rerank",
        llm=main_llm,
    )

    response_synthesizer = get_response_synthesizer(
        llm=main_llm,
        response_mode="compact",
        text_qa_template=PromptTemplate(LEGAL_QA_TMPL),
    )
    laodong_engine = RetrieverQueryEngine(
        retriever=hybrid_retriever,
        response_synthesizer=response_synthesizer,
        node_postprocessors=[
            SentenceTransformerRerank(
                model=str(cfg.RERANKER_PATH), top_n=cfg.RERANK_TOP_N
            )
        ],
    )

    qe_tools = [
        QueryEngineTool(
            query_engine=laodong_engine,
            metadata=ToolMetadata(name="laodong_engine", description="劳动合同知识库"),
        )
    ]

    # 把知识库检索工具与三个 FunctionTool 合并为 agent 的完整工具集
    func_tools = [
        FunctionTool.from_defaults(
            fn=fn,
            name=name,
            description=(
                "计算工作年限，入参 start_date、end_date（YYYY-MM-DD）"
                if name == "calculate_work_years" else
                "计算加班工资估算，入参 monthly_salary、overtime_hours、overtime_type"
                if name == "calculate_overtime_pay" else
                "查询最低工资标准，入参 province、category（一类/二类/三类地区）"
            ),
        )
        for name, fn in TOOL_FUNCS.items()
    ]
    all_tools = qe_tools + func_tools

    formatter = ReActChatFormatter.from_defaults(
        system_header=CONTEXT_REACT_CHAT_SYSTEM_HEADER,
        context=LEGAL_REACT_SYSTEM,
    )

    chat_store = _load_chat_store(SimpleChatStore, ChatMessage)

    return {
        "main_llm": main_llm,
        "llm_label": label,
        "laodong_engine": laodong_engine,
        "qe_tools": qe_tools,
        "all_tools": all_tools,
        "formatter": formatter,
        "chat_store": chat_store,
        "SimpleChatStore": SimpleChatStore,
        "ChatMemoryBuffer": ChatMemoryBuffer,
        "ReActAgent": ReActAgent,
    }


def _ensure_event_loop():
    """MilvusVectorStore 构造时会创建 pymilvus 的 AsyncMilvusClient，后者要取当前
    线程的 event loop。后台预热线程默认没有，会报
    'There is no current event loop in thread ...'。这里为该线程补一个。
    """
    import asyncio
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())


def get_pipeline():
    global _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            _ensure_event_loop()
            _pipeline = build_pipeline()
        return _pipeline


def get_session(pipe, sid: str, owner_id: int):
    """按 session_id + owner_id 获取 / 创建隔离的 agent + memory。

    RAG 记忆键统一命名空间为 '{owner_id}:{sid}'，彻底杜绝跨用户串话。
    """
    key = f"{owner_id}:{sid}"
    with _sessions_lock:
        if key in _sessions:
            return _sessions[key]
        memory = pipe["ChatMemoryBuffer"].from_defaults(
            token_limit=cfg.TOKEN_LIMIT,
            chat_store=pipe["chat_store"],
            chat_store_key=key,
        )
        agent = pipe["ReActAgent"](
            tools=pipe["all_tools"],
            llm=pipe["main_llm"],
            memory=memory,
            max_iterations=5,
            react_chat_formatter=pipe["formatter"],
            verbose=False,
        )
        _sessions[key] = {"agent": agent, "memory": memory}
        return _sessions[key]


def _safe_persist(chat_store):
    """清洗 additional_kwargs 后全量持久化。

    llama-index-core 0.12 的 SimpleChatStore 用 WrapSerializer 序列化 ChatMessage，
    与安装 pymilvus 后升级到的 pydantic 2.14 不兼容，会抛
    PydanticSerializationError 并把 chat_store.json 截断成空文件、打断 SSE 连接。
    这里改为手写中性 JSON + 原子替换，绕开该序列化器。
    """
    data = {"store": {}}
    for key, messages in chat_store.store.items():
        rows = []
        for msg in messages:
            rows.append({
                "role": getattr(msg.role, "value", str(msg.role)),
                "content": msg.content or "",
                "additional_kwargs": {},
            })
        data["store"][key] = rows
    path = Path(cfg.CHAT_STORE_PATH)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _load_chat_store(SimpleChatStore, ChatMessage):
    """加载会话记忆；文件缺失、空文件或格式损坏时安全回退到空记忆。"""
    store = SimpleChatStore()
    path = Path(cfg.CHAT_STORE_PATH)
    if not path.exists():
        return store
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        for key, rows in (raw.get("store") or {}).items():
            for row in rows:
                store.add_message(
                    key,
                    ChatMessage(
                        role=row.get("role", "user"),
                        content=row.get("content") or "",
                        additional_kwargs={},
                    ),
                )
    except Exception as exc:  # noqa: BLE001
        print(f"[chat] chat_store.json 不可读，改用空记忆：{exc}", flush=True)
        return SimpleChatStore()
    return store


def extract_sources(source_nodes):
    out = []
    for n in source_nodes:
        node = n.node if hasattr(n, "node") else n
        meta = node.metadata or {}
        score = getattr(n, "score", None)
        if score is None:
            score = meta.get("score")
        text = node.get_content() if hasattr(node, "get_content") else str(getattr(node, "text", ""))
        out.append({
            "id": getattr(node, "node_id", None) or str(uuid.uuid4()),
            "file_name": meta.get("file_name") or meta.get("file_path") or "未知来源",
            "text": text,
            "score": float(score) if score is not None else None,
        })
    return out


def extract_citations(text: str):
    return [m.group(1) for m in CITATION_RE.finditer(text or "")]


# ----------------------------- 流式对话主流程 -----------------------------
def chat_stream(session_id: str, message: str, owner_id: int):
    """生成器：按 SSE 事件序列逐步产出回答。"""
    start = time.time()
    _ensure_session_meta(session_id, message, owner_id)
    _record_user(session_id, message, owner_id)

    if cfg.MOCK_MODE:
        yield sse("stage", {"stage": "retrieval", "label": "正在检索相关法律条文…"})
        yield sse("stage", {"stage": "rerank", "label": "正在重排检索结果…"})
        from mock import mock_chat
        yield from mock_chat(session_id, message, start, owner_id)
        return

    # 真实模式：agent.chat() 是一次同步阻塞调用（内部含检索、重排、多轮 LLM）。
    # 放到后台线程执行，主线程持续消费事件队列并推送进度/心跳，避免界面长时间空转。
    events = queue.Queue()
    current = {"stage": "prepare", "label": "正在准备检索…"}

    def put_stage(name, label):
        events.put(("stage", {
            "stage": name,
            "label": label,
            "elapsed_ms": int((time.time() - start) * 1000),
        }))

    def worker():
        try:
            if _pipeline is None:
                put_stage("prepare", "首次使用正在加载检索模型…")
            pipe = get_pipeline()
            sess = get_session(pipe, session_id, owner_id)
            put_stage("retrieval", "正在检索并生成法律回答…")
            response = sess["agent"].chat(message)
            events.put(("answer", (response, pipe)))
        except Exception as exc:  # noqa: BLE001
            events.put(("error", exc))

    # 与预热共用同一个专用线程，保证 Milvus async 连接始终在它被创建的线程里使用
    get_rag_executor().submit(worker)

    response = None
    pipe = None
    last_beat = 0.0
    while True:
        try:
            kind, payload = events.get(timeout=1.0)
        except queue.Empty:
            waited = time.time() - start
            if waited > cfg.CHAT_TIMEOUT:
                yield sse("error", {
                    "message": f"处理超时（超过 {int(cfg.CHAT_TIMEOUT)} 秒），请稍后重试或切换到演示模式。"
                })
                return
            if waited - last_beat >= 3:
                last_beat = waited
                yield sse("stage", {
                    "stage": current["stage"],
                    "label": f"{current['label']}（已等待 {int(waited)} 秒）",
                    "elapsed_ms": int(waited * 1000),
                    "tick": True,
                })
            continue

        if kind == "stage":
            current = payload
            yield sse("stage", payload)
        elif kind == "error":
            detail = str(payload)
            hint = ""
            if "401" in detail or "Authentication" in detail or "api key" in detail.lower():
                hint = "（模型 API 密钥无效，请检查 .env 或切换到演示模式）"
            yield sse("error", {
                "message": f"检索 / 生成失败：{detail[:300]}{hint}"
            })
            return
        else:
            response, pipe = payload
            break

    answer = response.response or ""
    is_refusal = answer.startswith(REFUSAL_PREFIX)

    yield sse("stage", {"stage": "generation", "label": "正在生成回答…"})
    for chunk in chunk_text(answer):
        yield sse("token", {"text": chunk})
        time.sleep(cfg.STREAM_DELAY)

    sources = extract_sources(getattr(response, "source_nodes", []) or [])
    citations = extract_citations(answer)
    elapsed = int((time.time() - start) * 1000)
    yield sse("done", {
        "session_id": session_id,
        "sources": sources,
        "citations": citations,
        "is_refusal": is_refusal,
        "elapsed_ms": elapsed,
        "source_count": len(sources),
    })

    try:
        _safe_persist(pipe["chat_store"])
    except Exception as exc:  # noqa: BLE001
        # 会话记忆持久化失败不应影响已经完整下发的回答
        print(f"[chat] 会话持久化失败（不影响本次回答）：{exc}", flush=True)
    _finalize(session_id, answer, sources, citations, is_refusal, owner_id)
