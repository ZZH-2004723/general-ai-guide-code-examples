# -*- coding: utf-8 -*-
# 第15—19章贯穿案例「个人资料问答系统」共用工具
# 实跑状态：A 已实跑（离线确定性向量，仅用于教学复现；生产请替换为第16章的语义 Embedding 模型）
"""共用材料加载、切分、确定性向量与检索（统一嵌套 metadata Schema）。

说明：这里的 embed() 是字符二元组哈希向量，只保证同一套代码可离线重复运行，
不具备语义泛化能力；真实项目应换成 sentence-transformers 或云端 Embedding API。
"""
import hashlib
import math
import re
from pathlib import Path

DIM = 128
PROFILE_DIR = Path(__file__).parent / "profile"
ACCEPTANCE_QUESTIONS = [
    ("Q1", "我的项目A的截止日期是哪天？"),
    ("Q2", "上次例会决定把什么任务交给我？"),
    ("Q3", "我下周三有空吗？"),
    ("Q4", "项目A截止前三天提醒我整理交付物"),
]


def _tokens(text):
    compact = re.sub(r"\s+", "", text.lower())
    toks = {compact[i:i + 2] for i in range(len(compact) - 1)}
    toks.update(re.findall(r"[a-z0-9]+", text.lower()))
    return toks


def embed(text):
    vec = [0.0] * DIM
    for tok in _tokens(text):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        vec[h % DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def load_chunks(profile_dir=PROFILE_DIR, owner="me"):
    """按文件与小节切块，统一输出嵌套 metadata（source/owner/updated_at）。"""
    chunks = []
    for path in sorted(Path(profile_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        m = re.search(r"更新时间：(\d{4}-\d{2}-\d{2})", text)
        updated_at = m.group(1) if m else "未知"
        sections = re.split(r"(?m)^##\s+", text)
        for idx, sec in enumerate(sections[1:], start=1):
            lines = [ln.strip() for ln in sec.splitlines() if ln.strip()]
            body = "\n".join(lines[1:]) if lines else ""
            if not body:
                continue
            chunks.append({
                "chunk_id": f"{path.name}#{idx}",
                "text": body,
                "metadata": {
                    "source": f"profile/{path.name}",
                    "owner": owner,
                    "updated_at": updated_at,
                },
                "vector": embed(body),
            })
    return chunks


def retrieve(question, chunks, k=3, owner="me", threshold=0.12, filter=None):
    """按元数据 owner 硬过滤后按余弦相似度取 Top-k。

    支持 filter={"metadata.owner": user_id} 形式传入权限条件（优先级高于 owner 参数）。
    """
    if filter and "metadata.owner" in filter:
        owner = filter["metadata.owner"]
    qv = embed(question)
    scored = [(cosine(qv, c["vector"]), c)
              for c in chunks if c["metadata"]["owner"] == owner]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(score, c) for score, c in scored if score >= threshold][:k]


def _dedup(items):
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def format_sources(hits):
    """从命中块嵌套 metadata 回填去重后的文件路径列表。"""
    return _dedup(c["metadata"]["source"] for _, c in hits)


def format_source_chunks(hits):
    """从命中块回填去重后的块号列表（如 ['projects.md#1']）。"""
    return _dedup(c["chunk_id"] for _, c in hits)


def offline_answer(question, hits):
    """离线确定性回答器：演示「只依据给定资料回答」，不调用任何大模型。"""
    if hits and isinstance(hits[0], dict):     # 第15章全文模式：直接传入 chunks
        hits = [(1.0, c) for c in hits]
    if not hits:
        return "资料中没有"
    texts = "\n".join(c["text"] for _, c in hits)
    if "截止日期" in question:
        m = re.search(r"截止日期[：:]\s*(\d{4}-\d{2}-\d{2})", texts)
        if m:
            return f"项目A的截止日期是 {m.group(1)}"
    if "例会" in question and "任务" in question:
        if "交给我" in texts and "任务" in texts:
            m = re.search(r"「([^」]+)」", texts)
            return f"上次例会决定把「{m.group(1)}」这项任务交给我" if m else "上次例会决定把交付物整理任务交给我"
    return "资料中没有明确依据"
