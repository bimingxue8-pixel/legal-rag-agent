"""
无模型演示模式。

当 MOCK_MODE=true 时使用，不依赖任何本地模型 / API 密钥，也能把前端所有交互
（检索阶段、流式输出、来源溯源、条款高亮、拒答卡片、高级检索详情）完整演示出来。

判定逻辑（仅用于演示）：
- 命中劳动法关键词 → 返回一段带条款引用的标准回答 + 三条来源；
- 命中“无关词”或完全不像法律咨询 → 返回拒答话术（is_refusal=true）。
"""
import time

from sse import sse
from config import STREAM_DELAY
from legal_service import chunk_text, _finalize, REFUSAL_PREFIX

LEGAL_KEYWORDS = [
    "劳动法", "劳动合同", "工资", "加班", "试用期", "解除", "赔偿", "离职", "社保",
    "公积金", "用工", "雇佣", "聘用", "争议", "仲裁", "竞业限制", "年休假", "产假",
    "工伤", "退休", "合同", "集体合同", "劳务派遣", "最低工资", "就业", "招聘",
    "解聘", "辞退", "调岗", "薪酬", "工时", "休息", "休假", "保险", "辞职",
]

UNRELATED = [
    "天气", "股票", "美食", "电影", "旅游", "足球", "游戏", "小说", "音乐", "购物",
    "相亲", "宠物", "化妆", "健身",
]

MOCK_ANSWER = (
    "根据《中华人民共和国劳动法》及本地相关规定，针对您的问题，结论与依据如下：\n\n"
    "### 一、适用范围\n"
    "《劳动法》第二条明确：**在中华人民共和国境内的企业、个体经济组织（以下统称用人单位）"
    "和与之形成劳动关系的劳动者，适用本法。** [《中华人民共和国劳动法》第二条]\n\n"
    "### 二、工资支付义务\n"
    "用人单位必须按照劳动合同约定和国家规定，**向劳动者及时足额支付劳动报酬**；"
    "不得克扣或者无故拖欠工资。 [《中华人民共和国劳动法》第五十条]\n\n"
    "### 三、加班与工时\n"
    "用人单位因生产经营需要，经与工会和劳动者协商后可以延长工作时间，一般每日不得超过一小时；"
    "因特殊原因需延长的，在保障劳动者身体健康的条件下每日不得超过三小时，"
    "但每月不得超过三十六小时。 [《中华人民共和国劳动法》第四十一条]\n\n"
    "> 提示：如您涉及具体的解除、赔偿或社保争议，建议补充关键事实"
    "（如合同期限、解除事由、工资基数），以便精准检索对应条款。"
)

MOCK_SOURCES = [
    {
        "id": "mock-s1",
        "file_name": "中华人民共和国劳动法.docx",
        "score": 0.968,
        "text": "第二条 在中华人民共和国境内的企业、个体经济组织（以下统称用人单位）和与之形成劳动关系的劳动者，适用本法。\n"
                "国家机关、事业组织、社会团体和与之建立劳动合同关系的劳动者，依照本法执行。",
    },
    {
        "id": "mock-s2",
        "file_name": "江苏省劳动合同条例.docx",
        "score": 0.834,
        "text": "第八条 劳动合同应当经用人单位与劳动者协商一致，并以书面形式订立。\n"
                "劳动合同应当具备劳动合同期限、工作内容、劳动报酬、社会保险等条款。",
    },
    {
        "id": "mock-s3",
        "file_name": "最低工资标准调整政策解读.docx",
        "score": 0.483,
        "text": "用人单位支付劳动者的工资不得低于当地最低工资标准。最低工资标准一般采取月最低工资标准和小时最低工资标准的形式。",
    },
]


def _is_refusal(message: str) -> bool:
    if any(k in message for k in UNRELATED):
        return True
    if not any(k in message for k in LEGAL_KEYWORDS):
        return True
    return False


def mock_chat(session_id: str, message: str, start: float, owner_id: int):
    """生成模拟的流式回答。yield 出一系列 SSE 字符串。"""
    refusal = _is_refusal(message)

    if refusal:
        answer = f"{REFUSAL_PREFIX}。"
        sources, citations, is_refusal = [], [], True
    else:
        answer = MOCK_ANSWER
        citations = [
            "《中华人民共和国劳动法》第二条",
            "《中华人民共和国劳动法》第五十条",
            "《中华人民共和国劳动法》第四十一条",
        ]
        sources, is_refusal = MOCK_SOURCES, False

    # 高级模式可见的“检索详情”（默认前端隐藏）
    yield sse("details", {
        "type": "thought",
        "text": "混合检索召回 12 个候选片段（向量 20 + BM25 20，倒数排名融合至 15），"
                "经 bge-reranker-v2-m3 重排保留 top5，最高相似度 0.968。",
    })
    time.sleep(0.5)

    yield sse("stage", {"stage": "generation", "label": "正在生成回答…"})
    for chunk in chunk_text(answer):
        yield sse("token", {"text": chunk})
        time.sleep(STREAM_DELAY)

    elapsed = int((time.time() - start) * 1000)
    yield sse("done", {
        "session_id": session_id,
        "sources": sources,
        "citations": citations,
        "is_refusal": is_refusal,
        "elapsed_ms": elapsed,
        "source_count": len(sources),
    })

    _finalize(session_id, answer, sources, citations, is_refusal, owner_id)
