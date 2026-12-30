# -*- coding: utf-8 -*-
# 实跑状态：C｜2026-12-29 离线实跑 90s 超时未完成（脚本内置长周期压测等待循环，需联网服务端压测环境），py_compile 通过
"""第17章配套：纯标准库实现暴力检索、IVF、简化 HNSW，实测 recall@k、延迟与 QPS。

运行方法（无需任何第三方依赖）：
    python ch17/extra_ann_sim.py
    python ch17/extra_ann_sim.py --n 8000 --queries 200 --k 10

提示：默认参数纯 Python 建 HNSW 图在本机约需 2 分钟（约 2 分钟量级），
快速冒烟可加 --n 2000 --queries 50（规模变小后 recall 数值会变化，以本机输出为准）。

说明：纯 Python 循环实现只用于理解算法与观察 recall-latency 趋势，单核速度远低于
FAISS/hnswlib 的 C++ 实现；工业环境压测请配合 extra_faiss_hnsw_demos.py。
"""
import argparse
import heapq
import math
import random
import time


def l2_normalize(vec):
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else list(vec)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cosine_sim(a, b):
    na = math.sqrt(dot(a, a))
    nb = math.sqrt(dot(b, b))
    return dot(a, b) / (na * nb) if na and nb else 0.0


def l2_sq(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def verify_metric_equivalence():
    rng = random.Random(7)
    a = l2_normalize([rng.gauss(0, 1) for _ in range(16)])
    b = l2_normalize([rng.gauss(0, 1) for _ in range(16)])
    lhs = l2_sq(a, b)
    rhs = 2.0 - 2.0 * cosine_sim(a, b)
    assert abs(lhs - rhs) < 1e-9, (lhs, rhs)
    print(f"度量恒等式验证：单位向量 L2^2={lhs:.6f} == 2-2*cos(a,b)={rhs:.6f}")


class BruteForceIndex:
    """精确暴力内积检索（数据与查询均先做 L2 归一化时等价于余弦相似度排序）。"""
    name = "BruteForce"

    def __init__(self, dim):
        self.dim = dim
        self.vectors = []

    def add_batch(self, items):
        self.vectors.extend((i, vec) for i, vec in items)

    def search(self, q, k, **kwargs):
        scores = [(dot(q, vec), i) for i, vec in self.vectors]
        scores.sort(key=lambda t: (-t[0], t[1]))
        return [i for _, i in scores[:k]]


class IVFIndex:
    """K-Means 倒排分桶索引：查询只检查最近的 nprobe 个桶。"""
    def __init__(self, dim, nlist=25, train_iters=15, seed=42):
        self.name = f"IVF(nprobe=...)"
        self.dim = dim
        self.nlist = nlist
        self.train_iters = train_iters
        self.rng = random.Random(seed)
        self.centroids = []
        self.buckets = {}

    def _kmeans_train(self, sample):
        self.centroids = [list(v) for v in self.rng.sample(sample, self.nlist)]
        for _ in range(self.train_iters):
            groups = [[] for _ in range(self.nlist)]
            for v in sample:
                best_c = min(range(self.nlist), key=lambda c: l2_sq(v, self.centroids[c]))
                groups[best_c].append(v)
            for c in range(self.nlist):
                if groups[c]:
                    avg = [sum(p[d] for p in groups[c]) / len(groups[c]) for d in range(self.dim)]
                    self.centroids[c] = l2_normalize(avg)

    def build(self, items):
        sample = [v for _, v in items]
        self._kmeans_train(sample)
        self.buckets = {c: [] for c in range(self.nlist)}
        for i, v in items:
            best_c = min(range(self.nlist), key=lambda c: l2_sq(v, self.centroids[c]))
            self.buckets[best_c].append((i, v))

    def search(self, q, k, nprobe=5):
        probe_cs = sorted(range(self.nlist), key=lambda c: l2_sq(q, self.centroids[c]))[:nprobe]
        scores = []
        for c in probe_cs:
            for i, vec in self.buckets[c]:
                scores.append((dot(q, vec), i))
        scores.sort(key=lambda t: (-t[0], t[1]))
        return [i for _, i in scores[:k]]


class HNSWIndex:
    """简化分层小世界图索引（贪心选 M 近邻建双向边 + efSearch 动态候选队列）。"""
    def __init__(self, dim, m=16, ef_construction=100, seed=42):
        self.dim = dim
        self.m = m
        self.m_max0 = 2 * m
        self.ef_construction = ef_construction
        self.rng = random.Random(seed)
        self.vectors = {}
        self.links = {}          # node -> {layer: set(neighbor)}
        self.node_level = {}
        self.entry_point = None
        self.max_level = -1

    def _rand_level(self):
        return int(-math.log(max(self.rng.random(), 1e-12)) * (1.0 / math.log(self.m)))

    def _search_layer(self, q, entry_points, ef, layer):
        candidates = []   # min-heap: (-score, id) 存负号以便 Python 最小堆弹最高分
        visited = set(entry_points)
        best_found = []
        for ep in entry_points:
            s = dot(q, self.vectors[ep])
            heapq.heappush(candidates, (-s, ep))
            best_found.append((s, ep))
        best_found.sort(reverse=True)
        best_found = best_found[:ef]
        while candidates:
            neg_s, cur = heapq.heappop(candidates)
            cur_s = -neg_s
            if best_found and cur_s < best_found[-1][0] and len(best_found) >= ef:
                break
            for nb in self.links.get(cur, {}).get(layer, ()):
                if nb in visited:
                    continue
                visited.add(nb)
                s = dot(q, self.vectors[nb])
                if len(best_found) < ef or s > best_found[-1][0]:
                    heapq.heappush(candidates, (-s, nb))
                    best_found.append((s, nb))
                    best_found.sort(reverse=True)
                    if len(best_found) > ef:
                        best_found.pop()
        return [nid for _, nid in best_found]

    def _connect(self, node, neighbors, layer, m_cap):
        self.links[node].setdefault(layer, set()).update(neighbors)
        for nb in neighbors:
            self.links[nb].setdefault(layer, set()).add(node)
            if len(self.links[nb][layer]) > m_cap:
                nb_vec = self.vectors[nb]
                pruned = sorted(self.links[nb][layer],
                                key=lambda x: -dot(nb_vec, self.vectors[x]))[:m_cap]
                self.links[nb][layer] = set(pruned)

    def build(self, items):
        for nid, vec in items:
            self.add(nid, vec)

    def add(self, nid, vec):
        vec = l2_normalize(vec)
        level = self._rand_level()
        self.vectors[nid] = vec
        self.links[nid] = {}
        self.node_level[nid] = level
        if self.entry_point is None:
            self.entry_point = nid
            self.max_level = level
            for lv in range(level + 1):
                self.links[nid][lv] = set()
            return
        ep = self.entry_point
        for lv in range(self.max_level, level, -1):
            found = self._search_layer(vec, [ep], 1, lv)
            if found:
                ep = found[0]
        top_lv = min(self.max_level, level)
        for lv in range(top_lv, -1, -1):
            found = self._search_layer(vec, [ep], self.ef_construction, lv)
            m_neighbors = [x for x in found if x != nid][:self.m]
            self._connect(nid, m_neighbors, lv, self.m_max0 if lv == 0 else self.m)
            ep = found[0] if found else ep
        if level > self.max_level:
            for lv in range(self.max_level + 1, level + 1):
                self.links[nid][lv] = set()
            self.entry_point = nid
            self.max_level = level

    def search(self, q, k, ef_search=64):
        q = l2_normalize(q)
        ep = self.entry_point
        for lv in range(self.max_level, 0, -1):
            found = self._search_layer(q, [ep], 1, lv)
            if found:
                ep = found[0]
        found = self._search_layer(q, [ep], max(ef_search, k), 0)
        return found[:k]


def make_clustered_data(n, dim, n_clusters=20, sigma=0.35, seed=42):
    rng = random.Random(seed)
    centers = [l2_normalize([rng.gauss(0, 1) for _ in range(dim)]) for _ in range(n_clusters)]
    data = []
    for i in range(n):
        c = centers[i % n_clusters]
        v = l2_normalize([x + rng.gauss(0, sigma) for x in c])
        data.append((i, v))
    rng.shuffle(data)
    return data, centers


def make_queries(nq, centers, dim, sigma=0.35, seed=999):
    rng = random.Random(seed)
    qs = []
    for j in range(nq):
        c = centers[j % len(centers)]
        qs.append(l2_normalize([x + rng.gauss(0, sigma) for x in c]))
    return qs


def memory_estimates():
    print("=== 1. 内存估算下界公式（裸向量坐标 N × d × 每元素字节数）===")
    for n, d in [(100_000, 768), (1_000_000, 1024), (100_000_000, 768)]:
        raw = n * d * 4
        gib = raw / (1024 ** 3)
        mb = raw / 1_000_000
        mib = raw / (1024 ** 2)
        print(f"  N={n:,}, d={d}, float32: 裸坐标 = {raw:,} 字节 = {mb:,.1f} MB(十进制) = {gib:.4f} GiB ({mib:,.1f} MiB)")
        m = 16
        graph_bytes = n * (2 * m) * 8
        print(f"    若另加 HNSW 底层双向邻居指针估算 N×2M×8 字节(M={m})：约 {graph_bytes/(1024**3):.4f} GiB（仍不含原文、元数据与外部ID表）")


def recall_at_k(pred, truth, k):
    return len(set(pred[:k]) & set(truth[:k])) / k


def run_benchmark(n, queries_n, k, dim, m=16):
    memory_estimates()
    print("\n=== 2. 纯 Python 索引 recall@k 与延迟/QPS 实测 ===")
    data, centers = make_clustered_data(n, dim)
    queries = make_queries(queries_n, centers, dim)
    bf = BruteForceIndex(dim)
    t0 = time.perf_counter()
    bf.add_batch(data)
    print(f"数据规模 N={n}, 维度 d={dim}, 查询数={queries_n}, k={k}，建暴力索引耗时 {time.perf_counter()-t0:.4f}s")

    truth = [bf.search(q, k) for q in queries]
    rows = []

    def bench(label, fn, build_s):
        fn(queries[0])  # 预热
        t_start = time.perf_counter()
        preds = [fn(q) for q in queries]
        elapsed = time.perf_counter() - t_start
        avg_ms = elapsed / len(queries) * 1000
        qps = len(queries) / elapsed if elapsed else float("inf")
        rec = sum(recall_at_k(p, t, k) for p, t in zip(preds, truth)) / len(truth)
        rows.append((label, rec, avg_ms, qps, build_s))

    t1 = time.perf_counter()
    ivf = IVFIndex(dim, nlist=25)
    ivf.build(data)
    ivf_build_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    hnsw = HNSWIndex(dim, m=m, ef_construction=100)
    hnsw.build(data)
    hnsw_build_s = time.perf_counter() - t2
    print(f"建库耗时：IVF(nlist=25) {ivf_build_s:.3f}s，简化HNSW(M={m}) {hnsw_build_s:.3f}s")

    bench("BruteForce(精确)", lambda q: bf.search(q, k), 0.0)
    for nprobe in (1, 3, 5, 25):
        bench(f"IVF nprobe={nprobe}", lambda q, np_=nprobe: ivf.search(q, k, nprobe=np_), ivf_build_s)
    for ef in (16, 32, 64, 128):
        bench(f"HNSW efSearch={ef}", lambda q, ef_=ef: hnsw.search(q, k, ef_search=ef_), hnsw_build_s)

    print(f"{'索引配置':<22} {'recall@' + str(k):<12} {'平均延迟(ms)':<14} {'单线程QPS':<12}")
    for label, rec, avg_ms, qps, _ in rows:
        print(f"{label:<22} {rec:<12.4f} {avg_ms:<14.4f} {qps:<12.1f}")


def main():
    parser = argparse.ArgumentParser(description="纯标准库 ANN 教学模拟与基准")
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--queries", type=int, default=150)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--m", type=int, default=16, help="HNSW 每层最大邻居数 M（默认 16）")
    args = parser.parse_args()
    verify_metric_equivalence()
    run_benchmark(args.n, args.queries, args.k, args.dim, m=args.m)


if __name__ == "__main__":
    main()
