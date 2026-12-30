# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第11章 · 纯 NumPy 自注意力原理、手算复核与机制实验。

功能：
1. 复跑原稿 4×8 随机投影单头因果注意力；
2. 复核正文 3×3 二维 Q/K/V 手算例（q1=[1,0] 的缩放分数、exp 归一化、加权输出）；
3. 核对因果掩码、置换等变（无位置编码时自注意力对顺序置换等变）与同一输入投影出 Q/K/V；
4. 缩放因子实验：d_k=512 时除以 sqrt(d_k) 与不除的分数方差、最大权重与梯度范数对比；
5. 多头切分拼接形状、KV 缓存增量计算等价性、正弦位置编码与 RoPE 相对距离内积核对。

依赖：numpy（pip install numpy）
运行：python extra_attention_numpy.py
核验状态：2026-12-29 于本机 Python 3.12.14 + numpy 2.3.5（CPU）实测通过；完整输出见 online/lab_results_ch10_14.md。
"""
import numpy as np


def softmax(s, axis=-1):
    z = s - np.max(s, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def attention(Q, K, V, causal=True, scale=True):
    d_k = Q.shape[-1]
    scores = Q @ K.T
    if scale:
        scores = scores / np.sqrt(d_k)
    if causal:
        mask = np.triu(np.full((Q.shape[0], K.shape[0]), -np.inf), k=1)
        scores = scores + mask
    weights = softmax(scores, axis=-1)
    return weights @ V, weights, scores


def rope_rotate(vec, pos, base=10000.0):
    """对二维向量对应用 RoPE 旋转：第 i 对维度旋转 pos * theta_i。"""
    d = vec.shape[-1]
    out = vec.copy()
    half = d // 2
    for i in range(half):
        theta = base ** (-2.0 * i / d)
        ang = pos * theta
        c, s = np.cos(ang), np.sin(ang)
        a, b = vec[..., 2 * i], vec[..., 2 * i + 1]
        out[..., 2 * i] = a * c - b * s
        out[..., 2 * i + 1] = a * s + b * c
    return out


def main():
    print("== 1. 原稿 4x8 随机投影单头注意力（seed=0）==")
    np.random.seed(0)
    seq_len, d_k = 4, 8
    X = np.random.randn(seq_len, d_k)
    Wq, Wk, Wv = [np.random.randn(d_k, d_k) * 0.1 for _ in range(3)]
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    out, weights, _ = attention(Q, K, V, causal=True, scale=True)
    print("注意力权重（保留2位小数）：\n", np.round(weights, 2))
    print("每行权重之和：", np.round(weights.sum(axis=1), 6))
    print("右上三角未来位置最大权重：", float(np.triu(weights, k=1).max()), "输出形状：", out.shape)
    print("X 与投影后 Q 是否相同（验证 Q 来自 Wq 变换）：", bool(np.allclose(X, Q)))

    print("\n== 2. 正文手算例复核：q1=[1,0], K=[[1,0],[1,1],[0,1]], V=[[1,0],[0,2],[1,1]] ==")
    q1 = np.array([1.0, 0.0])
    Kh = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    Vh = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    dots = Kh @ q1
    scaled = dots / np.sqrt(2.0)
    exps_shift = np.exp(scaled - scaled.max())
    exps_raw = np.exp(scaled)
    wh = exps_shift / exps_shift.sum()
    oh = wh @ Vh
    print(f"点积={dots.tolist()}, 除以 sqrt(2)={np.round(scaled, 6).tolist()}")
    print(f"未减最大值直接取 exp={np.round(exps_raw, 6).tolist()}, 总和={exps_raw.sum():.6f}")
    print(f"精确权重=[{wh[0]:.6f}, {wh[1]:.6f}, {wh[2]:.6f}], 3位小数={np.round(wh, 3).tolist()}")
    print(f"加权和输出=[{oh[0]:.6f}, {oh[1]:.6f}]（3位小数 {np.round(oh, 3).tolist()}）")
    # 手算捷径验证：w1=w2，故 out[0]=w1*1+w3*1=1-w2，out[1]=2*w2+w3=w2+(w2+w3)=1.0
    print(f"手算捷径恒等式核对：1-w2={1 - wh[1]:.6f}（对应第1维），2*w2+w3={2 * wh[1] + wh[2]:.6f}（对应第2维）")

    print("\n== 3. 掩码、置换等变与查询对准实验 ==")
    # 让位置 0 的查询对准位置 2（未来位置）：K 取互相正交的 4 倍单位向量
    Q_eye = np.zeros((4, 8))
    K_eye = np.zeros((4, 8))
    for i in range(4):
        K_eye[i, i] = 4.0
    Q_eye[0] = K_eye[2]  # 第 1 个词想去看第 3 个词（索引 2）
    V_eye = np.arange(32, dtype=float).reshape(4, 8)
    out_m, w_m, _ = attention(Q_eye, K_eye, V_eye, causal=True, scale=True)
    out_nm, w_nm, _ = attention(Q_eye, K_eye, V_eye, causal=False, scale=True)
    print(f"Q[0]=K[2]（分数约 {4*4/np.sqrt(8):.2f}）加掩码第0行: {np.round(w_m[0], 4).tolist()}")
    print(f"Q[0]=K[2] 去掩码第0行: {np.round(w_nm[0], 4).tolist()}, 未来位置总权重={w_nm[0, 1:].sum():.6f}")

    # 置换等变：无位置编码、无掩码时，把投影后的 Q/K/V 同步打乱行序，输出也只按同一顺序重排
    rng = np.random.default_rng(3)
    perm = rng.permutation(4)
    out_base = attention(Q, K, V, causal=False, scale=True)[0]
    out_perm = attention(Q[perm], K[perm], V[perm], causal=False, scale=True)[0]
    eq_diff = float(np.max(np.abs(out_perm - out_base[perm])))
    print(f"无位置编码时打乱输入行序的置换等变误差: {eq_diff:.3e}（接近 0 表示输出只随输入重排，注意力本身不分辨谁先谁后）")

    print("\n== 4. 缩放因子 sqrt(d_k) 与 Softmax 饱和（seq_len=8, d_k=512, K 尺度放大2倍, seed=42）==")
    rng = np.random.default_rng(42)
    n_tok, dk_big = 8, 512
    qs = rng.standard_normal((n_tok, dk_big))
    ks = rng.standard_normal((n_tok, dk_big)) * 2.0
    vs = rng.standard_normal((n_tok, dk_big))
    labels = np.arange(n_tok) % 4  # 固定的目标类别（与分数 argmax 无关）
    for do_scale in (True, False):
        out_b, w_b, s_b = attention(qs, ks, vs, causal=False, scale=do_scale)
        # 平方损失 L = 1/2 * mean_n sum_j (A_nj - Y_nj)^2 对送入 Softmax 的分数 s 的梯度：
        # dL/ds = A * ( (A - Y) - sum(A*(A-Y), axis=-1) ) / n
        diff = w_b - np.eye(n_tok)[labels]
        dLs = w_b * (diff - np.sum(w_b * diff, axis=1, keepdims=True)) / n_tok
        mse = 0.5 * np.mean(np.sum(diff ** 2, axis=1))
        ent = -np.sum(w_b * np.log(w_b + 1e-300), axis=1).mean()
        print(f"scale={do_scale}: 分数标准差={s_b.std():.4f}, 平均最大权重={w_b.max(axis=1).mean():.6f}, "
              f"平均熵={ent:.6f} nats, 平方损失MSE={mse:.4f}, 分数梯度L2范数={np.linalg.norm(dLs):.3e}")

    print("\n== 5. 多头、KV 缓存、位置编码机制核对 ==")
    rng = np.random.default_rng(5)
    Xm = rng.standard_normal((4, 16))
    Wq4 = rng.standard_normal((16, 16)) * 0.2
    Wk4 = rng.standard_normal((16, 16)) * 0.2
    Wv4 = rng.standard_normal((16, 16)) * 0.2
    Wo = rng.standard_normal((16, 16)) * 0.2
    Qm, Km, Vm = Xm @ Wq4, Xm @ Wk4, Xm @ Wv4
    heads = [attention(Qm[:, h*4:(h+1)*4], Km[:, h*4:(h+1)*4], Vm[:, h*4:(h+1)*4], causal=True)[0] for h in range(4)]
    concat = np.concatenate(heads, axis=1)
    print("多头拼接形状:", concat.shape, "乘 Wo 后形状:", (concat @ Wo).shape)

    # KV 缓存：先用前 3 个 token 得到缓存 K_cache/V_cache，第 4 个 token 只算自己的 q_new 与缓存拼接
    K_cache, V_cache = Km[:3], Vm[:3]
    q_new, k_new, v_new = Qm[3:4], Km[3:4], Vm[3:4]
    k_all = np.concatenate([K_cache, k_new], axis=0)
    v_all = np.concatenate([V_cache, v_new], axis=0)
    scores_inc = (q_new @ k_all.T) / np.sqrt(Km.shape[1])
    w_inc = softmax(scores_inc, axis=-1)
    out_inc = w_inc @ v_all
    out_full = attention(Qm, Km, Vm, causal=True)[0][3:4]
    print(f"KV 缓存增量计算与整句重算最大误差: {np.max(np.abs(out_inc - out_full)):.3e}")

    # RoPE 相对距离性质：<R_m q, R_n k> = <R_0 q, R_{n-m} k>
    q0 = rng.standard_normal(8)
    k0 = rng.standard_normal(8)
    ip_m_n = float(rope_rotate(q0, 7) @ rope_rotate(k0, 10))
    ip_0_rel = float(rope_rotate(q0, 0) @ rope_rotate(k0, 3))
    print(f"RoPE 内积只取决于相对距离: (m=7,n=10) 内积={ip_m_n:.6f}, (m=0,n=3) 内积={ip_0_rel:.6f}, 差={abs(ip_m_n - ip_0_rel):.3e}")

    # 正弦位置编码公式核对
    pos = np.array([0, 1, 2])[:, None]
    i = np.arange(0, 8, 2)[None, :]
    pe = np.zeros((3, 8))
    pe[:, 0::2] = np.sin(pos / 10000 ** (2 * i / 8))
    pe[:, 1::2] = np.cos(pos / 10000 ** (2 * i / 8))
    print("正弦位置编码前3行形状:", pe.shape, "第0行:", np.round(pe[0], 3).tolist())


if __name__ == "__main__":
    main()
