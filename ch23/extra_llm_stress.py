# 实跑状态：C｜2026-12-29 语法编译通过；本机离线空目录下 25 秒未跑完（需模型权重/推理服务/GPU/网络条件），未标已实跑
"""OpenAI 兼容流式推理压测客户端（纯 Python 标准库，带本地模拟 SSE 自测模式）。

对应章节：第 22 章（22.3 工具链选择与本地五步上手 / 推理引擎吞吐压测）
核对日期：2026-12-29
下次复核：2027-06-30

功能与口径：
1. 以 stream=True 调用 OpenAI 兼容的 /v1/chat/completions（Ollama / llama.cpp / vLLM / SGLang 均适用）；
2. 逐请求测量 TTFT（发出请求到收到首个非空内容增量）、TPOT/ITL（首 Token 之后平均每 Token 间隔）、
   端到端延迟 E2E、错误/超时/中断次数与吞吐 Tokens/s；
3. 按并发阶梯（--concurrencies，如 1,4,8）加压，先跑 --warmup 预热请求不计入统计；
   固定 max_tokens 并控制输入长度分布，避免拿不同输出长度的吞吐数字互比；
4. 超时控制：--timeout 秒；未建立流之前失败可按 --max-retries 有限重试，
   一旦流式输出已经开始后中断只记错误不盲目重发（防重复扣费与重复副作用）。
   注意：纯计算模拟不调用任何外部收费服务；请只压你自己的本地推理端点。

运行方式：
  A. 本地模拟 SSE 服务端自测（无需安装 Ollama，验证压测客户端逻辑与分位计算口径）：
     python -X utf8 extra_llm_stress.py --self-test
  B. 压本地真实模型服务（示例 Ollama 或 vLLM）：
     python -X utf8 extra_llm_stress.py --base-url http://127.0.0.1:11434/v1 --model 你的模型标签 --concurrencies 1,4,8 --requests 24
"""

import argparse
import concurrent.futures
import json
import math
import statistics
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def summarize(vals: list[float]) -> dict:
    s = sorted(vals)
    return {
        "mean_ms": round(statistics.mean(s) * 1000, 2) if s else None,
        "p50_ms": round(percentile(s, 50) * 1000, 2) if s else None,
        "p95_ms": round(percentile(s, 95) * 1000, 2) if s else None,
        "p99_ms": round(percentile(s, 99) * 1000, 2) if s else None,
    }


def run_one_request(base_url: str, model: str, prompt: str, max_tokens: int, timeout: float, max_retries: int) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode("utf-8")

    attempt = 0
    while True:
        t0 = time.perf_counter()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        stream_started = False
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ttft = None
                first_tok_t = None
                last_tok_t = None
                out_tokens = 0
                usage_completion = None
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    stream_started = True
                    try:
                        obj = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj.get("usage"), dict):
                        usage_completion = obj["usage"].get("completion_tokens")
                    for ch in obj.get("choices", []):
                        delta = ch.get("delta") or {}
                        piece = delta.get("content") or ""
                        if piece:
                            now = time.perf_counter()
                            if ttft is None:
                                ttft = now - t0
                                first_tok_t = now
                            last_tok_t = now
                            out_tokens += 1  # 估算值（SSE 分块通常接近 token 粒度；有 usage 时优先用 usage）
                t_end = time.perf_counter()
                final_tokens = usage_completion if isinstance(usage_completion, int) and usage_completion > 0 else out_tokens
                decode_dur = (last_tok_t - first_tok_t) if (first_tok_t and last_tok_t and last_tok_t > first_tok_t) else 0.0
                denom_tokens = max(1, (usage_completion - 1) if isinstance(usage_completion, int) and usage_completion > 1 else (out_tokens - 1))
                tpot = (decode_dur / denom_tokens) if (decode_dur > 0 and final_tokens > 1) else 0.0
                return {
                    "ok": ttft is not None,
                    "ttft": ttft if ttft is not None else 0.0,
                    "tpot": tpot,
                    "e2e": t_end - t0,
                    "out_tokens": final_tokens,
                    "error": None if ttft is not None else "empty stream",
                }
        except Exception as e:  # noqa: BLE001 - 压测客户端需捕获网络/超时/HTTP错误统一统计
            err_name = f"{type(e).__name__}: {e}"
            # 未开始流的网络/连接错误才允许有限重试；已开始流或 HTTP 4xx 不重试
            is_transient = not stream_started and not isinstance(e, urllib.error.HTTPError)
            if is_transient and attempt < max_retries:
                attempt += 1
                time.sleep(min(2.0 ** (attempt - 1), 8.0) * 0.5)
                continue
            return {"ok": False, "ttft": 0.0, "tpot": 0.0, "e2e": time.perf_counter() - t0, "out_tokens": 0, "error": err_name[:120]}


def run_level(base_url: str, model: str, concurrency: int, total_requests: int, input_chars: int, max_tokens: int,
              timeout: float, max_retries: int, warmup: int = 1) -> dict:
    # 预热
    for _ in range(warmup):
        run_one_request(base_url, model, "你好，请简单介绍自己。", min(32, max_tokens), timeout, 0)

    filler = "请基于以下背景材料回答问题。" * max(1, input_chars // 14)
    prompts = [f"{filler} 编号{i}: 用简短要点说明。" for i in range(total_requests)]

    t_start = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(run_one_request, base_url, model, p, max_tokens, timeout, max_retries) for p in prompts]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wall = time.perf_counter() - t_start

    ok_res = [r for r in results if r["ok"]]
    n_ok = len(ok_res)
    total_out_tokens = sum(r["out_tokens"] for r in ok_res)
    # 聚合吞吐 = 所有成功请求输出 Token 总数 / 压测墙钟时间
    agg_tps = total_out_tokens / wall if wall > 0 else 0.0
    # 单流解码速度（TPOT 倒数，TPOT=0 时跳过）均值
    decode_rates = [1.0 / r["tpot"] for r in ok_res if r["tpot"] > 0]

    return {
        "concurrency": concurrency,
        "requests": total_requests,
        "success": n_ok,
        "errors": total_requests - n_ok,
        "wall_s": round(wall, 3),
        "aggregate_output_tokens_per_s": round(agg_tps, 2),
        "avg_single_stream_decode_tokens_per_s": round(statistics.mean(decode_rates), 2) if decode_rates else None,
        "ttft": summarize([r["ttft"] for r in ok_res]),
        "tpot": summarize([r["tpot"] for r in ok_res]),
        "e2e": summarize([r["e2e"] for r in ok_res]),
        "sample_errors": list({r["error"] for r in results if r["error"]})[:3],
    }


class _MockSSEHandler(BaseHTTPRequestHandler):
    """本地模拟 OpenAI SSE 服务：prefill 延迟与 input 长度成正比，decode 每个 token 固定小间隔。"""

    prefill_base_s = 0.04
    prefill_per_kchar_s = 0.015
    decode_per_token_s = 0.006

    def log_message(self, format: str, *args) -> None:  # 静音访问日志
        pass

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        msgs = body.get("messages", [])
        prompt_text = "".join(m.get("content", "") for m in msgs)
        max_tokens = int(body.get("max_tokens", 32))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        time.sleep(self.prefill_base_s + (len(prompt_text) / 1000.0) * self.prefill_per_kchar_s)
        for i in range(max_tokens):
            chunk = {
                "id": "mock-1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": f"字{i} "}, "finish_reason": None}],
            }
            if i == max_tokens - 1:
                chunk["choices"][0]["finish_reason"] = "stop"
                chunk["usage"] = {"completion_tokens": max_tokens, "prompt_tokens": len(prompt_text) // 2}
            try:
                self.wfile.write(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.flush()
            except BrokenPipeError:
                break
            time.sleep(self.decode_per_token_s)
        try:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except BrokenPipeError:
            pass


def run_self_test(concurrencies: list[int], requests_per_level: int) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockSSEHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        print(f"[自测] 已启动本地模拟 SSE 服务 {base_url}（注意：以下耗时反映模拟服务的固定 sleep 参数与线程调度，非真实 GPU 推理速度）")
        for c in concurrencies:
            res = run_level(base_url, "mock-model", c, max(requests_per_level, c), input_chars=200, max_tokens=32,
                            timeout=10.0, max_retries=1, warmup=2)
            print(json.dumps(res, ensure_ascii=False))
    finally:
        server.shutdown()
        server.server_close()


def main() -> None:
    p = argparse.ArgumentParser(description="OpenAI 兼容流式推理压测客户端")
    p.add_argument("--self-test", action="store_true", help="启动内置模拟 SSE 服务端做逻辑自测（不调用真实模型）")
    p.add_argument("--base-url", default="http://127.0.0.1:11434/v1", help="OpenAI 兼容基础 URL（不带 /chat/completions）")
    p.add_argument("--model", default="qwen2.5:7b", help="模型标签（原书演示标签，请换成本地已拉取的模型）")
    p.add_argument("--concurrencies", default="1,4,8", help="并发阶梯，逗号分隔")
    p.add_argument("--requests", type=int, default=24, help="每个并发阶梯的请求数")
    p.add_argument("--input-chars", type=int, default=300, help="构造输入的大致字符数")
    p.add_argument("--max-tokens", type=int, default=128, help="每请求 max_tokens（对比时必须固定或按同分布控制）")
    p.add_argument("--timeout", type=float, default=60.0, help="单请求超时秒数")
    p.add_argument("--max-retries", type=int, default=0, help="流建立前瞬时错误最大重试次数（默认 0）")
    args = p.parse_args()

    concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    if args.self_test:
        run_self_test(concs, args.requests)
        return

    print(f"开始压测 {args.base_url} 模型 {args.model}，并发阶梯 {concs}，固定 max_tokens={args.max_tokens}")
    print("提示：对比不同引擎/量化档位时，请保持同硬件、同模型版本、同输入输出长度分布、同并发阶梯。")
    for c in concs:
        res = run_level(args.base_url, args.model, c, max(args.requests, c), args.input_chars, args.max_tokens,
                        args.timeout, args.max_retries, warmup=2)
        print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
