# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第13章 · 卷积手算、感受野、ViT 切块与深层残差对照实验（纯 NumPy）。

功能：
1. 4×4 输入配 3×3 卷积核：输出完整手算复核、深度学习“卷积”（互相关，不翻转核）与数学卷积（翻转核）区别、
   stride/padding 输出尺寸公式核对、2×2 最大池化；
2. 两层 3×3 卷积的感受野 3→5 精确支撑集核对（用单位基输入构造线性响应矩阵，无近似误差）；
3. ViT 224×224 图像按 16×16 切出 196 个 patch、线性投影、位置编码与 cls token 拼接得到 196+1=197 序列；
4. 20 个 Linear+ReLU 子层的残差 vs 普通直连对照（同种子、同初始化、同 Adam 超参，手工反向传播并经差分校验）。

依赖：numpy（pip install numpy）
运行：
    python extra_conv_vit_numpy.py                      # 全部实验
    python extra_conv_vit_numpy.py --sublayers 40        # 子层数翻倍对照
核验状态：2026-12-29 于本机 Python 3.12.14 + numpy 2.3.5（CPU）实测通过；完整输出见 online/lab_results_ch10_14.md。
"""
import argparse
import time
import numpy as np


def cross_correlate_2d(x, k, stride=1, pad=0):
    if pad > 0:
        x = np.pad(x, pad_width=pad, mode="constant")
    h, w = x.shape
    kh, kw = k.shape
    oh = (h - kh) // stride + 1
    ow = (w - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            window = x[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = np.sum(window * k)
    return out


def apply_linear_conv_stack(x, kernels, stride=1, pad=1):
    h = x
    for k in kernels:
        h = cross_correlate_2d(h, k, stride=stride, pad=pad)
    return h


def receptive_field_support(kernels):
    """利用单层线性算子的精确性：用 7×7 上的 49 个单位基输入求输出中心像素的完整输入权重支撑。"""
    n = 7
    center_out = (3, 3)
    col = []
    for idx in range(n * n):
        basis = np.zeros((n, n))
        basis[idx // n, idx % n] = 1.0
        out = apply_linear_conv_stack(basis, kernels, stride=1, pad=1)
        col.append(out[center_out])
    weights = np.array(col).reshape(n, n)
    nz = np.argwhere(np.abs(weights) > 1e-12)
    rmin, cmin = nz.min(axis=0)
    rmax, cmax = nz.max(axis=0)
    return rmax - rmin + 1, cmax - cmin + 1, int(len(nz))


def patchify_numpy(img, patch=16):
    """img: (1, 3, H, W)。reshape -> transpose -> reshape 得到 (1, num_patches, C*P*P)。"""
    n, c, h, w = img.shape
    p = patch
    nh, nw = h // p, w // p
    x = img.reshape(n, c, nh, p, nw, p)
    x = x.transpose(0, 2, 4, 1, 3, 5)  # (N, nh, nw, C, P, P)
    return x.reshape(n, nh * nw, c * p * p)


def run_conv_and_vit():
    print("== 1. 3×3 卷积核在 4×4 输入上的手算与互相关/卷积区分 ==")
    X = np.array([
        [1.0, 2.0, 3.0, 1.0],
        [0.0, 1.0, 2.0, 1.0],
        [2.0, 1.0, 0.0, 2.0],
        [1.0, 3.0, 1.0, 0.0],
    ])
    K = np.array([
        [1.0, 0.0, -1.0],
        [1.0, 0.0, -1.0],
        [1.0, 0.0, -1.0],
    ])
    win00 = X[0:3, 0:3]
    prods = win00 * K
    print("左上角 3×3 窗口：\n", win00.astype(int).tolist())
    print("逐位置乘积矩阵：\n", prods.tolist())
    print("逐行乘积之和：", np.sum(prods, axis=1).tolist(), "全部相加（含偏置 0）= ", float(prods.sum()))
    y_corr = cross_correlate_2d(X, K, stride=1, pad=0)
    y_math = cross_correlate_2d(X, K[::-1, ::-1], stride=1, pad=0)
    print("S=1, P=0 完整输出特征图（深度学习互相关）=\n", y_corr.tolist(), "形状", y_corr.shape)
    print("S=1, P=0 数学卷积（核旋转180°）输出 =\n", y_math.tolist())
    for (s, p) in [(1, 0), (1, 1), (2, 0), (2, 1)]:
        out_s = cross_correlate_2d(X, K, stride=s, pad=p)
        formula = (4 - 3 + 2 * p) // s + 1
        print(f"S={s}, P={p}: 代码输出形状={out_s.shape}，公式 floor((4-3+2*{p})/{s})+1 = {formula}")
    pool_in = np.array([[1.0, 3.0], [5.0, 2.0]])
    print(f"2×2 最大池化示例 {pool_in.astype(int).tolist()} -> {float(pool_in.max())}（1×1）")

    print("\n== 2. 感受野随卷积层扩大精确核对 ==")
    rng = np.random.default_rng(3)
    ka = rng.normal(size=(3, 3))
    kb = rng.normal(size=(3, 3))
    rf1, _, cnt1 = receptive_field_support([ka])
    rf2, _, cnt2 = receptive_field_support([ka, kb])
    print(f"一层 3×3 卷积（S=1,P=1）中心神经元支撑：{rf1}×{rf1}，非零输入点数={cnt1}")
    print(f"两层 3×3 卷积（S=1）中心神经元支撑：{rf2}×{rf2}，非零输入点数={cnt2}（理论 RF2=RF1+(K-1)*S_prev=3+2=5）")

    print("\n== 3. ViT patch 切分、投影、cls token 与位置编码 ==")
    img = np.random.default_rng(0).standard_normal((1, 3, 224, 224))
    patches = patchify_numpy(img, patch=16)
    print(f"224/16 = {224 // 16}，{224 // 16}×{224 // 16} = {(224 // 16) * (224 // 16)} 个 patch")
    print("patch 张量形状：", patches.shape, "（每个 patch 维度 = 3×16×16 =", 3 * 16 * 16, "）")
    # 与直接切片核对若干位置，验证 reshape+transpose 顺序无误
    max_patch_err = 0.0
    for r, c in [(0, 0), (0, 13), (13, 0), (13, 13), (5, 7)]:
        ref = img[:, :, r * 16:(r + 1) * 16, c * 16:(c + 1) * 16].reshape(1, 768)
        got = patches[:, r * 14 + c, :]
        max_patch_err = max(max_patch_err, float(np.max(np.abs(ref - got))))
    print("按行优先顺序与直接图像切片核对最大误差：", max_patch_err)

    for d_model in (64, 768):
        proj = np.random.default_rng(1).standard_normal((768, d_model)) / np.sqrt(768)
        tok = patches @ proj  # (1, 196, d_model)
        cls = np.random.default_rng(2).standard_normal((1, 1, d_model))
        seq = np.concatenate([cls, tok], axis=1)  # (1, 197, d_model)
        pos_emb = np.random.default_rng(4).standard_normal((1, 197, d_model)) * 0.02
        seq_with_pos = seq + pos_emb
        print(f"d_model={d_model}: 投影后 patch 形状={tok.shape}，拼 cls 并加位置编码后 seq 形状={seq_with_pos.shape}，"
              f"序列长度 = 196+1 = {seq_with_pos.shape[1]}")


def deep_mlp_step_forward(params, x, use_residual):
    """params: [(W,b)] * depth + [(W_head, b_head)]。前 depth 层 Linear+ReLU，可选残差 h + F(h)。"""
    depth = len(params) - 1
    h = x
    cache = []
    for i in range(depth):
        w, b = params[i]
        h_in = h
        z = h_in @ w + b
        a = np.maximum(0.0, z)
        h = h_in + a if use_residual else a
        cache.append((h_in, z))
    wh, bh = params[-1]
    logits = h @ wh + bh
    return logits, cache, h


def softmax(x):
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def deep_mlp_loss_grad(params, x, y, use_residual):
    depth = len(params) - 1
    logits, cache, h_last = deep_mlp_step_forward(params, x, use_residual)
    probs = softmax(logits)
    n = len(y)
    # 稳定 log-sum-exp 交叉熵：即使 p_y 小到 1e-40 也不会被平滑常数截断
    lse = np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)) + logits.max(axis=1)
    loss = float((lse - logits[np.arange(n), y]).mean())
    dz = probs.copy()
    dz[np.arange(n), y] -= 1.0
    dz /= n
    wh, _ = params[-1]
    grads = [None] * len(params)
    grads[-1] = (h_last.T @ dz, dz.sum(axis=0))
    dh = dz @ wh.T
    for i in range(depth - 1, -1, -1):
        h_in, z = cache[i]
        dz_sub = dh * (z > 0).astype(float)
        w, _ = params[i]
        grads[i] = (h_in.T @ dz_sub, dz_sub.sum(axis=0))
        # 残差支路 h_in 还直接收到上游 dh；非残差只有 dz_sub @ w.T
        dh = (dh if use_residual else 0.0) + dz_sub @ w.T
    return float(loss), grads


def run_residual(sublayers=20, steps=300, lr=1e-3):
    print(f"\n== 4. 深层普通网络 vs 残差连接对照（{sublayers} 个 Linear+ReLU 子层，宽度32，4类，Adam lr={lr}，{steps} 步）==")
    rng = np.random.default_rng(0)
    X = rng.standard_normal((512, 32))
    y = (X @ rng.standard_normal((32, 4))).argmax(axis=1)
    # 与 PyTorch nn.Linear 默认均匀初始化 U(-1/sqrt(fan_in), 1/sqrt(fan_in)) 保持一致
    for use_residual in (True, False):
        r_init = np.random.default_rng(0)
        params = []
        for _ in range(sublayers):
            limit = 1.0 / np.sqrt(32)
            params.append((r_init.uniform(-limit, limit, (32, 32)), r_init.uniform(-limit, limit, 32)))
        limit_h = 1.0 / np.sqrt(32)
        params.append((r_init.uniform(-limit_h, limit_h, (32, 4)), r_init.uniform(-limit_h, limit_h, 4)))

        # 数值梯度校验一次（仅首层随机两个位置），确认手工残差反向无误
        loss0, grads0 = deep_mlp_loss_grad(params, X, y, use_residual)
        eps = 1e-5
        errs = []
        for a, b in [(0, 0), (1, 3)]:
            tp = [(w.copy(), bb.copy()) for w, bb in params]
            tm = [(w.copy(), bb.copy()) for w, bb in params]
            tp[0][0][a, b] += eps
            tm[0][0][a, b] -= eps
            lp = deep_mlp_loss_grad(tp, X, y, use_residual)[0]
            lm = deep_mlp_loss_grad(tm, X, y, use_residual)[0]
            errs.append(abs((lp - lm) / (2 * eps) - grads0[0][0][a, b]))
        g0_norm = float(np.linalg.norm(grads0[0][0]))

        m = [(np.zeros_like(w), np.zeros_like(bb)) for w, bb in params]
        v = [(np.zeros_like(w), np.zeros_like(bb)) for w, bb in params]
        t0 = time.perf_counter()
        for t in range(1, steps + 1):
            loss, grads = deep_mlp_loss_grad(params, X, y, use_residual)
            for k in range(len(params)):
                for j in (0, 1):
                    g = grads[k][j]
                    m[k][j][:] = 0.9 * m[k][j] + 0.1 * g
                    v[k][j][:] = 0.999 * v[k][j] + 0.001 * g * g
                    params[k][j][:] -= lr * (m[k][j] / (1 - 0.9 ** t)) / (np.sqrt(v[k][j] / (1 - 0.999 ** t)) + 1e-8)
        elapsed = time.perf_counter() - t0
        fl, fg = deep_mlp_loss_grad(params, X, y, use_residual)
        acc = float((deep_mlp_step_forward(params, X, use_residual)[0].argmax(axis=1) == y).mean())
        print(f"使用残差={use_residual}: 初始 loss={loss0:.4f}, 最终 loss={fl:.4f}, 训练准确率={acc:.4f}, "
              f"第1层W梯度L2范数(初始/最终)={g0_norm:.3e}/{np.linalg.norm(fg[0][0]):.3e}, "
              f"初始差分梯度最大误差={max(errs):.2e}, 耗时={elapsed:.2f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sublayers", type=int, default=20)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    run_conv_and_vit()
    run_residual(sublayers=args.sublayers, steps=args.steps)


if __name__ == "__main__":
    main()
