# 第17章 ANN 检索基准与内存估算实测记录

- 对应章节：第 17 章（17.1 近似最近邻原理、17.3 内存估算与增量运维）
- 配套脚本：代码仓库 `ch17/extra_ann_sim.py` 与 `ch17/extra_faiss_hnsw_demos.py`（GitHub: https://github.com/ZZH-2004723/general-ai-guide-code-examples ）
- 核对日期：2026-12-29
- 下次复核：2027-06-30
- 运行环境：Windows x64，Python 3.12.14（MSC v.1944 64 bit，dsh-primary-runtime），纯标准库实现（`extra_ann_sim.py` 无任何第三方依赖；计时为单线程 `time.perf_counter()` 实测）。
- 数据与查询分布：`make_clustered_data` 生成 N=5000、d=64 的 20 簇单位向量（簇内高斯噪声标准差 0.35 后 L2 归一化），查询为另外独立生成的 150 个同分布新样本（避免拿已入库点自身做查询导致结果虚高），金标为 `BruteForceIndex` 精确 Top-10，指标为 `recall@10`（近似索引返回结果与暴力精确结果的重合比例，区别于第 16 章相对人工金标块的 Recall@K）。

## 1. 纯 Python 教学索引实测原始输出

命令：`python -X utf8 ch17/extra_ann_sim.py`（退出码 0）

```text
度量恒等式验证：单位向量 L2^2=2.035388 == 2-2*cos(a,b)=2.035388
=== 1. 内存估算下界公式（裸向量坐标 N × d × 每元素字节数）===
  N=100,000, d=768, float32: 裸坐标 = 307,200,000 字节 = 307.2 MB(十进制) = 0.2861 GiB (293.0 MiB)
    若另加 HNSW 底层双向邻居指针估算 N×2M×8 字节(M=16)：约 0.0238 GiB（仍不含原文、元数据与外部ID表）
  N=1,000,000, d=1024, float32: 裸坐标 = 4,096,000,000 字节 = 4,096.0 MB(十进制) = 3.8147 GiB (3,906.2 MiB)
    若另加 HNSW 底层双向邻居指针估算 N×2M×8 字节(M=16)：约 0.2384 GiB（仍不含原文、元数据与外部ID表）
  N=100,000,000, d=768, float32: 裸坐标 = 307,200,000,000 字节 = 307,200.0 MB(十进制) = 286.1023 GiB (292,968.8 MiB)
    若另加 HNSW 底层双向邻居指针估算 N×2M×8 字节(M=16)：约 23.8419 GiB（仍不含原文、元数据与外部ID表）

=== 2. 纯 Python 索引 recall@k 与延迟/QPS 实测 ===
数据规模 N=5000, 维度 d=64, 查询数=150, k=10，建暴力索引耗时 0.0021s
建库耗时：IVF(nlist=25) 23.236s，简化HNSW(M=16) 99.606s
索引配置                   recall@10    平均延迟(ms)       单线程QPS      
BruteForce(精确)         1.0000       34.8297        28.7        
IVF nprobe=1           0.3480       1.7046         586.7       
IVF nprobe=3           0.5660       4.3490         229.9       
IVF nprobe=5           0.6940       7.1971         138.9       
IVF nprobe=25          1.0000       35.7763        28.0        
HNSW efSearch=16       0.6333       6.3171         158.3       
HNSW efSearch=32       0.7907       10.0007        100.0       
HNSW efSearch=64       0.9133       17.3076        57.8        
HNSW efSearch=128      0.9840       29.8017        33.6
```

## 2. 怎样解读这张表（正文结论依据）

- **召回—延迟曲线单调此消彼长**：IVF `nprobe` 从 1→3→5→25，recall@10 从 0.3480→0.5660→0.6940→1.0000 上升，单查询平均延迟从 1.70 ms→35.78 ms 同步上涨；`nprobe=25`（等于桶总数 nlist）召回回到精确的 1.0000，延迟 35.78 ms 与暴力扫描的 34.83 ms 相当——搜遍所有桶就失去了近似索引的意义。
- **HNSW 的 efSearch 旋钮同理**：`efSearch` 从 16→32→64→128，recall@10 从 0.6333 提升到 0.9840，平均延迟从 6.32 ms 涨到 29.80 ms；`efSearch=128` 相比 `efSearch=64` 召回只多约 7 个百分点，延迟却多花约 72%，已逼近暴力扫描耗时，体现收益递减。
- **为什么本表纯 Python 加速倍数不算夸张**：纯 Python 版 HNSW 的堆维护、排序与字典查表本身占不少 CPU 时间，且 N=5000 尚小；在 C++ 实现的 FAISS / hnswlib 及百万级以上数据量中，跳过全表扫描带来的加速通常是几十倍到上千倍。建库耗时（IVF 23.236s、简化 HNSW 99.606s）为纯 Python 未优化实现的本机记录，不是工业 C++ 建库速度。
- **内存恒等式验证**：单位向量满足 `||a-b||² = 2 - 2×cos(a,b)`，本机实测 `2.035388` 两边完全一致。

## 3. FAISS 与 hnswlib 脚本冒烟测试（本机未安装对应包，验证优雅退出）

命令：`python -X utf8 ch17/extra_faiss_hnsw_demos.py`（退出码 0，不抛 Traceback）

```text
[跳过 FAISS 演示] 未安装 faiss-cpu/numpy：No module named 'faiss'
  安装命令：pip install faiss-cpu numpy（Windows 包名也是 faiss-cpu）
[跳过 hnswlib 演示] 未安装 hnswlib：No module named 'hnswlib'
  安装命令：pip install hnswlib numpy

脚本结束（退出码 0）。
```

读者本机若执行 `pip install faiss-cpu hnswlib numpy` 后重跑上述命令，即可看到 `nprobe=1/10/100` 在 `IndexIVFPQ` 与 `IndexFlatL2` 对照下的 recall@10，以及 `hnswlib` 的 `max_elements` 扩容、owner 过滤与余弦距离换算实测。原书使用 FAISS/hnswlib 的手动操作与调参示例已完整迁移到该脚本，不在此编造未在本机跑出的 C++ 计时小数。

## 4. 贯穿案例 17.4 离线函数真实返回值（本机未装 faiss-cpu）

命令逻辑：在临时目录复制 `case_study/`，调用 `stage17_vector("我的项目A的截止日期是哪天？", chunks, user_id='me', k=5, use_faiss=False)` 与 `use_faiss=True`。

关键真实字段（完整 JSON 字段值）：

- `use_faiss=False`：`index_backend` = `"pure_python_cosine（纯 Python 余弦循环）"`，`incremental` = `"纯 Python 内存列表剔除 projects.md#1（剩 6 块，无独立索引对象、未写回磁盘）"`，`after_delete_chunk_ids` 为 `["notes.md#1","notes.md#2","notes.md#3","projects.md#2","schedule.md#1","schedule.md#2"]`（共 6 块，不含 `projects.md#1`）。Top-5 命中为 `projects.md#1`（score 0.371）、`projects.md#2`（0.369）、`notes.md#2`（0.367）、`schedule.md#2`（0.348）、`schedule.md#1`（0.258）——第 4、5 名是字面重叠带来的无关日程块，印证了哈希向量不等于真实语义嵌入。
- `use_faiss=True`（未安装 faiss-cpu 时）：`index_backend` = `"pure_python_cosine（未装 faiss，回退纯 Python）"`，`incremental` = `"未安装 faiss-cpu，回退纯 Python：仅在内存列表剔除 projects.md#1（未写回磁盘）"`。若本机已装 `faiss-cpu`，则走 `faiss.IndexFlatIP`（精确暴力内积索引）并调用 `remove_ids` 从内存索引删除该向量，同样不写回磁盘 `.md` 原文件。

## 5. 二次复跑确认（2026-12-29 同日另一时段）

- 复跑命令：`python -X utf8 ch17/extra_ann_sim.py`（默认 N=5000、d=64、150 条独立查询、M=16、ef_construction=100），退出码 0，无 stderr。
- 确定性指标完全一致：`recall@10` 与第 1 节逐项相同——IVF `nprobe=1/3/5/25` 均为 `0.3480 / 0.5660 / 0.6940 / 1.0000`，HNSW `efSearch=16/32/64/128` 均为 `0.6333 / 0.7907 / 0.9133 / 0.9840`，暴力检索恒为 `1.0000`（随机种子固定、算法确定性执行）。
- 计时指标随机器负载波动（复跑时本机有其他并发进程）：IVF 建库 `20.429s`、HNSW 建库 `124.357s`；暴力检索平均延迟 `40.6683 ms`（24.6 QPS），IVF `nprobe=1` 为 `1.7427 ms`（573.8 QPS），HNSW `efSearch=64` 为 `22.2025 ms`（45.0 QPS），HNSW `efSearch=128` 为 `41.5060 ms`（24.1 QPS）。因此正文只引用稳定的 `recall@10` 趋势与量级对比，具体毫秒/建库秒数以读者本机实测为准。
