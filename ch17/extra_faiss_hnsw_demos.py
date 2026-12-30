# -*- coding: utf-8 -*-
# 实跑状态：B｜2026-12-29 py_compile 通过；离线运行退出码 0 但核心 HNSW 对照子演示因未安装 hnswlib 跳过（numpy 内存索引对照已运行）
"""第17章配套：FAISS(IVF-PQ/nprobe) 与 hnswlib 完整示例，含未安装依赖时的优雅退出。

安装依赖（Windows 上 FAISS 包名也是 faiss-cpu，不要写成 faiss）：
    pip install faiss-cpu hnswlib numpy
运行：
    python ch17/extra_faiss_hnsw_demos.py
    python ch17/extra_faiss_hnsw_demos.py --require-libs   # 严格模式：缺依赖返回退出码 1
"""
import argparse
import sys
import time


def run_faiss_demos(require_libs):
    try:
        import numpy as np
        import faiss
    except ImportError as exc:
        print(f"[跳过 FAISS 演示] 未安装 faiss-cpu/numpy：{exc}")
        print("  安装命令：pip install faiss-cpu numpy（Windows 包名也是 faiss-cpu）")
        return False if require_libs else None

    print("=== A. FAISS IVF-PQ 与 nprobe 对照 ===")
    np.random.seed(42)
    d = 128
    centers = np.random.rand(20, d).astype("float32") * 20
    x = np.vstack([c + np.random.randn(500, d).astype("float32") for c in centers])
    faiss.normalize_L2(x)  # 单位向量：平方 L2 距离 L2^2 = 2 - 2*cos，越小越相似

    nlist, m = 100, 8  # 128 维分 8 段，每段 256 码字 -> 约 8 字节/向量编码
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quantizer, d, nlist, m, 8)
    t0 = time.perf_counter()
    index.train(x)
    index.add(x)
    train_add_s = time.perf_counter() - t0

    flat = faiss.IndexFlatL2(d)
    flat.add(x)
    queries = x[:50].copy()
    _, exact_i = flat.search(queries, k=10)
    print(f"向量数 N={len(x)}, d={d}, 建库+训练耗时 {train_add_s:.4f}s")

    for nprobe in (1, 10, 100):
        index.nprobe = nprobe
        t1 = time.perf_counter()
        _, got_i = index.search(queries, k=10)
        elapsed = time.perf_counter() - t1
        recall = sum(len(set(a) & set(b)) / 10.0 for a, b in zip(got_i, exact_i)) / len(queries)
        print(f"  nprobe={nprobe:<3} recall@10(相对FlatL2)={recall:.4f}  "
              f"50次查询总耗时={elapsed*1000:.3f}ms")

    print("  nprobe=nlist=100 时搜遍全部桶，退化为暴力扫描，不占近似索引便宜。")

    print("\n=== B. FAISS IndexFlatIP 与 remove_ids 内存删除（对应贯穿案例 17.4）===")
    flat_ip = faiss.IndexFlatIP(d)
    flat_ip.add(x[:7].copy())
    print(f"  初始 ntotal={flat_ip.ntotal}（预期 7）")
    flat_ip.remove_ids(np.array([0], dtype=np.int64))
    print(f"  remove_ids([0]) 后 ntotal={flat_ip.ntotal}（预期 6；仅作用于内存索引，未改磁盘 .md 原文件）")
    return True


def run_hnsw_demos(require_libs):
    try:
        import numpy as np
        import hnswlib
    except ImportError as exc:
        print(f"[跳过 hnswlib 演示] 未安装 hnswlib：{exc}")
        print("  安装命令：pip install hnswlib numpy")
        return False if require_libs else None

    print("\n=== C. hnswlib 权限过滤、ef 扫描与容量扩容 ===")
    dim = 128
    n = 10000
    np.random.seed(42)
    data = np.random.rand(n, dim).astype("float32")
    owner_arr = np.array(["me" if i % 2 == 0 else "teammate" for i in range(n)])
    idx = hnswlib.Index(space="cosine", dim=dim)
    idx.init_index(max_elements=1000, ef_construction=200, M=16)
    try:
        idx.add_items(data)
    except Exception as exc:
        print(f"  初始 max_elements=1000 塞入 {n} 条触发容量异常（预期行为）：{type(exc).__name__}")
        idx.resize_index(n)
        idx.add_items(data)
        print(f"  resize_index({n}) 后成功入库，current_count={idx.get_current_count()}")

    idx.set_ef(64)
    labels, distances = idx.knn_query(data[42:43], k=10)
    kept = [(int(i), float(d)) for i, d in zip(labels[0], distances[0])
            if owner_arr[int(i)] == "me"][:3]
    print("  先取 k=10 再按 owner='me' 过滤后前3条 (id, 余弦距离, 余弦相似度=1-distance)：")
    for i, d in kept:
        print(f"    id={i}, cosine_distance={d:.6f}, cosine_sim={1 - d:.6f}")

    truth_set = set(labels[0][:10].tolist())
    for ef in (16, 32, 64, 128):
        idx.set_ef(ef)
        t0 = time.perf_counter()
        for row in data[:200]:
            idx.knn_query(row, k=10)
        elapsed_ms = (time.perf_counter() - t0) * 1000 / 200
        l1, _ = idx.knn_query(data[42:43], k=10)
        overlap = len(set(l1[0].tolist()) & truth_set) / 10.0
        print(f"  ef={ef:<3} 单查询平均耗时={elapsed_ms:.4f}ms  Top10与ef=64重合率(示意)={overlap:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-libs", action="store_true",
                        help="缺少 faiss 或 hnswlib 时以退出码 1 报错，而非优雅退出 0")
    args = parser.parse_args()
    ok_faiss = run_faiss_demos(args.require_libs)
    run_hnsw_demos(args.require_libs)
    if args.require_libs and ok_faiss is False:
        sys.exit(1)
    print("\n脚本结束（退出码 0）。")


if __name__ == "__main__":
    main()
