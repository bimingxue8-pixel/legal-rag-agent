# -*- coding: utf-8 -*-
"""分阶段测量真实 RAG 链路耗时，定位「正在思考...」卡在哪一环。

只读诊断：不修改任何业务数据，不写 Milvus / MySQL。
用法：
    D:\trae_prj\trae_project1\.venv\Scripts\python.exe D:\www34\backend\diagnose_latency.py
"""
import sys
import time

sys.path.insert(0, r"D:\www34\backend")
sys.path.insert(0, r"D:\trae_prj\trae_project1")

import config as cfg  # noqa: E402
from openai import OpenAI  # noqa: E402

QUERY = "用人单位不签劳动合同要承担什么责任?"


def timed(label, fn, detail=None):
    start = time.time()
    try:
        result = fn()
        cost = time.time() - start
        extra = detail(result) if detail else ""
        print(f"[{cost:7.2f}s] {label:<38} OK  {extra}", flush=True)
        return result
    except Exception as exc:  # noqa: BLE001
        cost = time.time() - start
        print(
            f"[{cost:7.2f}s] {label:<38} FAIL {type(exc).__name__}: {str(exc)[:180]}",
            flush=True,
        )
        return None


print("=" * 78, flush=True)
print("阶段 A：外部模型 API 单次调用（带 15s 超时，避免挂死）", flush=True)
print("=" * 78, flush=True)

glm_raw = OpenAI(api_key=cfg.GLM_API_KEY, base_url=cfg.GLM_URL,
                 timeout=15.0, max_retries=0)
ds_raw = OpenAI(api_key=cfg.DS_API_KEY, base_url=cfg.DS_URL,
                timeout=15.0, max_retries=0)

timed("GLM embedding-2 单条", lambda: glm_raw.embeddings.create(
    model="embedding-2", input=QUERY),
    lambda r: f"dim={len(r.data[0].embedding)}")

timed("GLM glm-5.3 极短对话", lambda: glm_raw.chat.completions.create(
    model="glm-5.3", messages=[{"role": "user", "content": "hi"}], max_tokens=5),
    lambda r: repr(r.choices[0].message.content[:40]))

timed("DeepSeek deepseek-flash 极短对话", lambda: ds_raw.chat.completions.create(
    model="deepseek-flash", messages=[{"role": "user", "content": "hi"}], max_tokens=5),
    lambda r: repr(r.choices[0].message.content[:40]))

print(flush=True)
print("=" * 78, flush=True)
print("阶段 B：本地 RAG 组件（首次构建会加载本地模型）", flush=True)
print("=" * 78, flush=True)

import legal_service as svc  # noqa: E402

pipe = timed("build_pipeline() 全量构建", svc.get_pipeline,
             lambda p: "keys=" + ",".join(sorted(p.keys())))
if pipe is None:
    print("pipeline 构建失败，后续阶段跳过", flush=True)
    sys.exit(1)

engine = pipe["laodong_engine"]
retriever = engine.retriever
reranker = engine._node_postprocessors[0]

from core.model import ChatGLMEmbeddings  # noqa: E402
from llama_index.core.schema import QueryBundle  # noqa: E402

timed("GLM embedding（经 LlamaIndex 封装）",
      lambda: ChatGLMEmbeddings(model="embedding-2", api_key=cfg.GLM_API_KEY,
                                base_url=cfg.GLM_URL).get_query_embedding(QUERY),
      lambda v: f"dim={len(v)}")

nodes = timed("hybrid retriever 召回（Milvus+BM25）",
              lambda: retriever.retrieve(QUERY),
              lambda ns: f"nodes={len(ns)}")

if nodes:
    print(f"       召回节点样例: {[n.node_id[:8] for n in nodes[:5]]}", flush=True)
    timed("SentenceTransformerRerank 重排（首次含加载）",
          lambda: reranker.postprocess_nodes(nodes, query_bundle=QueryBundle(QUERY)),
          lambda ns: f"top_n={len(ns)}")
    timed("SentenceTransformerRerank 重排（模型已缓存）",
          lambda: reranker.postprocess_nodes(nodes, query_bundle=QueryBundle(QUERY)),
          lambda ns: f"top_n={len(ns)}")

timed("laodong_engine.query 完整检索+生成",
      lambda: engine.query(QUERY),
      lambda r: f"answer={str(r)[:60]!r}")

print(flush=True)
print("=" * 78, flush=True)
print("阶段 C：ReActAgent 单次 chat（前端实际走的路径）", flush=True)
print("=" * 78, flush=True)
print("注意：agent 最多 5 轮迭代，每轮一次 LLM；用 90s 上限守护", flush=True)

import os  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

sess = svc.get_session(pipe, "latency-probe", 999999)
pool = ThreadPoolExecutor(max_workers=1)
fut = pool.submit(sess["agent"].chat, QUERY)
start = time.time()
try:
    resp = fut.result(timeout=90)
    print(f"[{time.time() - start:7.2f}s] agent.chat 返回: "
          f"{str(resp.response)[:120]!r}", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[{time.time() - start:7.2f}s] agent.chat 超时/失败: "
          f"{type(exc).__name__}: {str(exc)[:180]}", flush=True)

print("=" * 78, flush=True)
print("诊断结束", flush=True)
# 超时后后台线程仍可能阻塞在 socket 上，强制退出避免被 join 卡住
sys.stdout.flush()
os._exit(0)
