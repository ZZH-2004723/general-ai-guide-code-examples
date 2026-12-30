# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""推理显存预算与 KV 缓存计算脚本（纯 Python 标准库）。

对应章节：第 22 章（22.2 量化原理、显存估算与硬件选型）
核对日期：2026-12-29
下次复核：2027-06-30

运行方式：
    python -X utf8 extra_vram_budget.py

核心口径：
1. 裸权重显存（GiB，除以 1024^3）= 参数量 × 每参数字节数；量化 scale/zero-point 另加约 5%~15%。
2. KV 缓存显存公式（与正文逐字一致）：
   KV 缓存显存 ≈ 2×层数×批量×缓存 Token 数×KV 头数×头维度×每元素字节数
   （系数 2 来自 Key 和 Value 两份缓存；GQA/MQA 减少 KV 头数直接等比缩小 KV 缓存。）
3. MoE（Mixture-of-Experts）：单 token 只激活部分专家，计算量接近激活参数规模，
   但总专家权重通常仍需全部装入显存（除非把专家 offload 到 CPU 内存，代价是搬运延迟）。
4. 标称显存 GB 与二进制 GiB 换算：显卡标称 16 GB = 16,000,000,000 字节 ≈ 14.90 GiB。
"""

GIB = 1024 ** 3


def weight_bytes(params: int, bits: int, scale_overhead_ratio: float = 0.0) -> int:
    raw = params * bits / 8.0
    return int(raw * (1.0 + scale_overhead_ratio))


def kv_cache_bytes(layers: int, batch: int, tokens: int, kv_heads: int, head_dim: int, bytes_per_elem: int = 2) -> int:
    return 2 * layers * batch * tokens * kv_heads * head_dim * bytes_per_elem


def full_budget_gib(params_b: float, weight_bits: int, layers: int, kv_heads: int, head_dim: int,
                    batch: int = 1, context_tokens: int = 8192, kv_bytes_per_elem: int = 2,
                    scale_overhead: float = 0.08, cuda_ctx_gib: float = 1.2,
                    workspace_and_act_gib: float = 1.5, safety_margin_ratio: float = 0.10) -> dict:
    w_gib = weight_bytes(int(params_b * 1e9), weight_bits, scale_overhead) / GIB
    kv_one_gib = kv_cache_bytes(layers, 1, context_tokens, kv_heads, head_dim, kv_bytes_per_elem) / GIB
    kv_total_gib = kv_one_gib * batch
    subtotal = w_gib + kv_total_gib + cuda_ctx_gib + workspace_and_act_gib
    total = subtotal * (1 + safety_margin_ratio)
    return {
        "weights_gib": round(w_gib, 2),
        "kv_per_seq_gib": round(kv_one_gib, 4),
        "kv_total_gib": round(kv_total_gib, 2),
        "cuda_ctx_gib": cuda_ctx_gib,
        "workspace_act_gib": workspace_and_act_gib,
        "safety_margin_ratio": safety_margin_ratio,
        "budget_total_gib": round(total, 2),
        "fits_nominal_16GB": total <= (16 * 1e9 / GIB) * 0.97,
    }


def main() -> None:
    print("== 1. 裸权重显存：7B（70 亿参数）在不同位宽下的字节与 GiB ==")
    p7 = 7_000_000_000
    for bits in (32, 16, 8, 4):
        b = weight_bytes(p7, bits)
        print(f"{bits:2d}-bit: 7,000,000,000 x {bits/8:g} = {b:,} 字节 = {b / GIB:.4f} GiB (约 {b / GIB:.2f} GiB)")
    b4_ov = weight_bytes(p7, 4, 0.08)
    print(f"4-bit 加 8% scale/zero-point 开销: {b4_ov:,} 字节 ≈ {b4_ov / GIB:.2f} GiB")

    print("\n== 2. KV 缓存公式核验（公式本身与正文一致） ==")
    print("KV 缓存显存 ≈ 2×层数×批量×缓存 Token 数×KV 头数×头维度×每元素字节数")
    base_kv = kv_cache_bytes(32, 1, 8192, 8, 128, 2)
    assert base_kv == 1_073_741_824, f"KV 字节数不符: {base_kv}"
    print(f"32层 x 批量1 x 8192 Token x 8 KV头 x 头维128 x 2字节 = {base_kv:,} 字节 = {base_kv / GIB:.2f} GiB")
    print(f"并发批量=8（GQA 8 KV头）: {kv_cache_bytes(32, 8, 8192, 8, 128, 2) / GIB:.2f} GiB")
    print(f"满 32 KV 头（不用 GQA）、批量 1: {kv_cache_bytes(32, 1, 8192, 32, 128, 2) / GIB:.2f} GiB")
    print(f"满 32 KV 头（不用 GQA）、批量 8: {kv_cache_bytes(32, 8, 8192, 32, 128, 2) / GIB:.2f} GiB")
    print(f"MQA（1 个 KV 头）、批量 8: {kv_cache_bytes(32, 8, 8192, 1, 128, 2) / GIB:.2f} GiB")
    print(f"INT8 KV 缓存（GQA 8 头、批量 8）: {kv_cache_bytes(32, 8, 8192, 8, 128, 1) / GIB:.2f} GiB")

    print("\n== 3. MoE 显存结论：Mixtral 8x7B（总参数约 47B，单 token 激活约 13B） ==")
    moe_4bit_raw = weight_bytes(47_000_000_000, 4)
    moe_4bit_ov = weight_bytes(47_000_000_000, 4, 0.08)
    print(f"4-bit 纯权重: {moe_4bit_raw / 1e9:.2f} GB = {moe_4bit_raw / GIB:.2f} GiB；加 8% scale 后约 {moe_4bit_ov / 1e9:.2f} GB ≈ {moe_4bit_ov / GIB:.2f} GiB（原书取整口径约 24GB）")
    print(f"对比：若只看激活的 13B 按 4-bit 估算仅 {13e9 * 0.5 / GIB:.2f} GiB——但推理时必须装入全部专家权重，不能按 13B 买显卡！")

    print("\n== 4. 完整显存预算（为什么 16GB 显卡跑约 13.04 GiB 的 7B FP16 也可能 OOM） ==")
    for label, kw in [
        ("7B FP16, 并发1, 上下文8192", dict(params_b=7, layers=32, weight_bits=16, scale_overhead=0.0, batch=1)),
        ("7B FP16, 并发8, 上下文8192", dict(params_b=7, layers=32, weight_bits=16, scale_overhead=0.0, batch=8)),
        ("14B INT4(含scale), 并发4, 上下文8192", dict(params_b=14, layers=40, weight_bits=4, scale_overhead=0.08, batch=4)),
    ]:
        d = full_budget_gib(layers=kw.pop("layers"), kv_heads=8, head_dim=128, **kw)
        print(f"{label:36s} -> 预算合计 {d['budget_total_gib']:.2f} GiB（权重 {d['weights_gib']} + KV {d['kv_total_gib']} + 上下文 {d['cuda_ctx_gib']} + 工作区 {d['workspace_act_gib']}，再加 10% 余量）；"
              f"标称 16GB 卡（{16e9 / GIB:.2f} GiB）能否容纳: {d['fits_nominal_16GB']}")


if __name__ == "__main__":
    main()
