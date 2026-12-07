"""SSE 事件格式化工具。

所有流式事件统一为：
    event: <type>\n
    data: <json>\n\n
前端用 fetch + ReadableStream 手动解析。
"""
import json


def sse(event: str, data) -> str:
    """把一个事件打包成 SSE 文本块。"""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"
