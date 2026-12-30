# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 16 章正文片段（小节锚点 ch16-s01）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
def chunk_markdown(doc_id, source, text, owner="me", size=500, overlap=50):
    chunks, stack, buf, page = [], [], [], 1
    def flush():
        body = "".join(buf).strip()
        buf.clear()
        if not body:
            return
        step = max(1, size - overlap)
        for start in range(0, len(body), step):
            piece = body[start:start + size].strip()
            if len(piece) >= 12:
                chunks.append({"chunk_id": f"{source}#{len(chunks)+1}", "doc_id": doc_id,
                               "source": source, "owner": owner, "page": page,
                               "heading_path": " > ".join(stack), "text": piece})
    for line in text.splitlines(True):
        page += line.count("\f")
        if line.startswith("## "):
            flush(); stack = [line[3:].strip()]
        elif line.startswith("# "):
            flush(); stack = [line[2:].strip()]
        else:
            buf.append(line)
    flush()
    return chunks
