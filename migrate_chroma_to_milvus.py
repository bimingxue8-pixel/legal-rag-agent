"""
把历史 Chroma 集合（collection_2nd）迁移到 Milvus Standalone。

前置条件：
1. Milvus 已启动（D:\\Milvus\\start.bat 或 docker compose up -d）；
2. 使用项目 .venv 运行（已装 chromadb / pymilvus / llama-index-vector-stores-milvus）：
   D:\\trae_prj\\trae_project1\\.venv\\Scripts\\python.exe D:\\www34\\backend\\migrate_chroma_to_milvus.py

设计要点：
- 直接复用 Chroma 里已算好的 GLM embedding-2 向量（1024 维），不重新调用 embedding API，
  既省额度又保证迁移前后向量完全一致；
- Chroma metadata 里的 `_node_content` 是 LlamaIndex TextNode 的完整序列化，用它重建节点，
  保住 doc_id / 分块前后关系 / 来源字段；正文取自 Chroma 的 documents 字段；
- 额外导出 BM25 节点快照（config.MILVUS_NODES_PATH）。向量库不持有 docstore，
  build_pipeline() 的 BM25Retriever 依赖这份快照拿到原始节点；
- 重复运行会 drop 并重建 Milvus 集合（Chroma 只读，不会被修改）。
"""
import json
from pathlib import Path

import chromadb
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.vector_stores.milvus import MilvusVectorStore
from pymilvus import MilvusClient

import config as cfg


def read_chroma_nodes():
    """从 Chroma 读出全部记录并还原成带 embedding 的 TextNode。"""
    client = chromadb.PersistentClient(path=str(cfg.CHROMA_LEGACY_PATH))
    collection = client.get_collection(cfg.CHROMA_LEGACY_COLLECTION)
    data = collection.get(include=["documents", "metadatas", "embeddings"])

    nodes = []
    for node_id, text, meta, embedding in zip(
        data["ids"], data["documents"], data["metadatas"], data["embeddings"]
    ):
        meta = dict(meta or {})
        raw_node = meta.pop("_node_content", None)
        vector = [float(x) for x in embedding]

        if raw_node:
            # 保留原节点的 id_ / relationships / excluded_* 等，只补正文与向量
            node = TextNode.model_validate_json(raw_node)
            node.text = text or ""
            node.embedding = vector
        else:
            node = TextNode(
                id_=node_id,
                text=text or "",
                embedding=vector,
                metadata={k: v for k, v in meta.items() if not k.startswith("_")},
            )
        nodes.append(node)
    return collection, nodes


def main():
    chroma_collection, nodes = read_chroma_nodes()
    if not nodes:
        raise RuntimeError("Chroma 集合为空，无需迁移")
    dim = len(nodes[0].embedding)
    print(f"[1/5] 读取 Chroma: {len(nodes)} 个节点, 向量维度 {dim}")
    if dim != cfg.MILVUS_DIM:
        raise RuntimeError(
            f"维度不一致: Chroma={dim}, config.MILVUS_DIM={cfg.MILVUS_DIM}，请检查 embedding 模型"
        )

    store = MilvusVectorStore(
        uri=cfg.MILVUS_URI,
        token=cfg.MILVUS_TOKEN,
        collection_name=cfg.MILVUS_COLLECTION,
        dim=cfg.MILVUS_DIM,
        similarity_metric=cfg.MILVUS_SIMILARITY_METRIC,
        overwrite=True,
    )
    print(f"[2/5] 连接 Milvus: {cfg.MILVUS_URI}, 集合 {cfg.MILVUS_COLLECTION}")

    ids = store.add(nodes, force_flush=True)
    print(f"[3/5] 写入 Milvus: {len(ids)} 条")

    snapshot = Path(cfg.MILVUS_NODES_PATH)
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with open(snapshot, "w", encoding="utf-8") as f:
        for node in nodes:
            f.write(node.model_dump_json() + "\n")
    print(f"[4/5] 导出 BM25 节点快照: {snapshot}")

    # 校验：条数一致 + 用同一条向量在两边各查 top3，验证迁移前后召回一致
    cli = MilvusClient(uri=cfg.MILVUS_URI, token=cfg.MILVUS_TOKEN)
    row_count = int(cli.get_collection_stats(cfg.MILVUS_COLLECTION)["row_count"])
    probe = nodes[0].embedding
    chroma_hits = chroma_collection.query(
        query_embeddings=[probe], n_results=3, include=[]
    )["ids"][0]
    milvus_result = store.query(
        VectorStoreQuery(query_embedding=probe, similarity_top_k=3)
    )
    milvus_hits = list(milvus_result.ids or [])
    print(f"[5/5] 校验: Milvus row_count={row_count} / Chroma={len(nodes)}")
    print(f"      Chroma top3 : {chroma_hits}")
    print(f"      Milvus top3 : {milvus_hits}")

    if row_count != len(nodes):
        raise RuntimeError("条数不一致，迁移可能未完全落盘")
    if chroma_hits[0] != milvus_hits[0]:
        raise RuntimeError("首条召回不一致，请检查 similarity_metric 设置")
    print("[OK] 迁移完成，向量与召回结果一致。")


if __name__ == "__main__":
    main()
