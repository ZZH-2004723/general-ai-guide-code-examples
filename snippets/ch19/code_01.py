# -*- coding: utf-8 -*-
# 对应《AI：从认知到创造》第 19 章正文片段（小节锚点 ch19-s02）
# 本文件主体与书中代码片段逐行一致（核对日期 2026-12-29）。
import hashlib, hmac, os, time
SECRET = os.environ["WEBHOOK_SECRET"].encode()  # 生产必须环境变量注入强随机密钥

def verify_hook(headers: dict, raw_body: bytes, seen_ids: set) -> tuple[bool, str]:
    ts = headers.get("X-Timestamp", "")
    if not ts.isdigit() or abs(time.time() - int(ts)) > 300:
        return False, "时间戳超出允许窗口（疑似重放）"
    expect = hmac.new(SECRET, f"{ts}.".encode() + raw_body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(headers.get("X-Signature", ""), expect):
        return False, "HMAC 签名不匹配"
    event_id = headers.get("X-Event-Id", "")
    if not event_id or event_id in seen_ids:  # 生产改用数据库 UNIQUE 原子 INSERT
        return False, "重复或缺失 event_id"
    seen_ids.add(event_id)
    return True, "ok"
