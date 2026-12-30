# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第12章 · 预训练交叉熵、SFT 提示掩码、灾难性遗忘与 DPO 原理实验（纯 NumPy）。

功能：
1. 预训练：小词表马尔可夫语料上的下一 Token 交叉熵训练，实测交叉熵与困惑度 PPL=exp(H) 下降；
2. SFT：指令-回答序列训练，对提示部分设 0 损失权重（只对回答 Token 计损失），对比混入通用回放数据与否对
   通用验证集 PPL 的影响（演示窄域微调的灾难性遗忘与回放缓解）；
3. DPO：直接用偏好对（y_w 优于 y_l）优化 DPO 损失，先做解析梯度与数值梯度核对，再观察损失下降、偏好方向准确率上升。

依赖：numpy（pip install numpy）
运行：
    python extra_training_alignment_numpy.py                 # 全部实验（默认 SFT 学习率 0.5）
    python extra_training_alignment_numpy.py --sft-lr 0.05   # 小学习率对照：观察遗忘减轻与 SFT 拟合变慢
核验状态：2026-12-29 于本机 Python 3.12.14 + numpy 2.3.5（CPU）实测通过；完整输出见 online/lab_results_ch10_14.md。
"""
import argparse
import time
import numpy as np


def softmax(x, axis=-1):
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(x, axis=-1):
    z = x - x.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))


def make_general_corpus(v_answer=12, n_seq=600, seq_len=9, seed=0):
    """在 token 0..11 内构造有规律的马尔可夫语料：每个 token 倾向转移到一个固定后继。"""
    rng = np.random.default_rng(seed)
    succ = (np.arange(v_answer) + rng.integers(1, 4, size=v_answer)) % v_answer
    # 让后继映射不撞车：直接用循环移位 +2（11→1 等），保证确定性强
    succ = (np.arange(v_answer) + 2) % v_answer
    seqs = np.zeros((n_seq, seq_len), dtype=int)
    for s in range(n_seq):
        t = int(rng.integers(0, v_answer))
        for p in range(seq_len):
            seqs[s, p] = t
            if rng.random() < 0.9:
                t = int(succ[t])
            else:
                t = int((t + rng.integers(1, v_answer)) % v_answer)
    return seqs


class BigramLM:
    """用矩阵 W(vocab, vocab) 表示每个当前 token 对下一 token 的 logits。"""

    def __init__(self, vocab=20, seed=0):
        self.rng = np.random.default_rng(seed)
        self.W = self.rng.normal(0.0, 0.05, size=(vocab, vocab))

    def batch_loss_grad(self, seqs, pos_weights=None):
        """seqs: (N, L)。pos_weights: 长度 L-1，指定每个预测位置的损失权重（用于 SFT 屏蔽提示）。"""
        n, l = seqs.shape
        x = seqs[:, :-1].reshape(-1)
        y = seqs[:, 1:].reshape(-1)
        w = np.ones((1, l - 1)) if pos_weights is None else np.asarray(pos_weights, dtype=float)[None, :]
        w_flat = np.broadcast_to(w, (n, l - 1)).reshape(-1)
        w_sum = w_flat.sum()
        logits = self.W[x]
        probs = softmax(logits, axis=1)
        logp = log_softmax(logits, axis=1)
        loss = -(w_flat * logp[np.arange(len(x)), y]).sum() / w_sum
        dlogits = probs.copy()
        dlogits[np.arange(len(x)), y] -= 1.0
        dlogits *= (w_flat / w_sum)[:, None]
        dW = np.zeros_like(self.W)
        np.add.at(dW, x, dlogits)
        return float(loss), dW


def run_pretrain_and_sft(sft_lr=0.5):
    vocab = 20  # 0..11 为通用内容 token，12..14 为三种指令 token
    model = BigramLM(vocab, seed=0)

    train_seqs = make_general_corpus(12, n_seq=800, seq_len=9, seed=1)
    val_seqs = make_general_corpus(12, n_seq=300, seq_len=9, seed=2)
    # 通用验证只评估内容 token（0..11）之间的转移
    def general_ce(m):
        x = val_seqs[:, :-1].reshape(-1)
        y = val_seqs[:, 1:].reshape(-1)
        logp = log_softmax(m.W, axis=1)[x, y]
        return float(-logp.mean())

    lr_pre, steps_pre = 0.8, 150
    t0 = time.perf_counter()
    print("== 1. 预训练：下一 Token 交叉熵与困惑度 PPL = exp(H) ==")
    print(f"初始均匀参考：ln(V_content=12)={np.log(12):.4f} nats（对应 PPL=12）；全词表均匀 PPL={vocab}")
    for step in range(steps_pre + 1):
        if step in (0, 30, 60, 150):
            ce = general_ce(model)
            print(f"  step={step:3d}: 通用验证交叉熵 H={ce:.4f} nats, PPL={np.exp(ce):.3f}")
        if step < steps_pre:
            loss, dW = model.batch_loss_grad(train_seqs)
            model.W -= lr_pre * dW
    W_pre = model.W.copy()
    t_pre = time.perf_counter() - t0

    print("\n== 2. SFT：只对回答 Token 计损失 + 灾难性遗忘与回放对照 ==")
    # 三种指令模板：每个指令 token 12/13/14 对应固定的回答序列（长度6，取自 0..11）
    templates = {
        12: np.array([1, 3, 5, 7, 9, 11]),
        13: np.array([11, 9, 7, 5, 3, 1]),
        14: np.array([2, 4, 6, 8, 10, 0]),
    }
    sft_seqs = []
    for p_tok, resp in templates.items():
        prompt = np.array([p_tok, p_tok, p_tok])
        for _ in range(20):
            sft_seqs.append(np.concatenate([prompt, resp]))
    sft_seqs = np.array(sft_seqs)
    # 序列位置 0,1,2 是提示 Token；转移 0->1、1->2 预测提示内 Token（权重 0），
    # 转移 2->3 由最后一个提示 Token 预测第一个回答 Token（权重 1），其余回答转移权重也为 1。
    prompt_mask_weights = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    print(f"提示/回答损失掩码权重（8个转移位置）: {prompt_mask_weights.tolist()}")
    print("含义：前两个位置在预测提示 Token，不计 SFT 损失；从最后提示位置预测首个回答开始计损失。")

    for arm, replay in (("纯窄域SFT（不回放）", 0.0), ("SFT + 50%通用回放", 0.5)):
        m = BigramLM(vocab, seed=0)
        m.W = W_pre.copy()
        gen_ce_before = general_ce(m)
        sft_l0, _ = m.batch_loss_grad(sft_seqs, prompt_mask_weights)
        rng = np.random.default_rng(7)
        n_sft = len(sft_seqs)
        for step in range(260):
            idx = rng.choice(n_sft, size=12, replace=False)
            _, dsft = m.batch_loss_grad(sft_seqs[idx], prompt_mask_weights)
            if replay > 0:
                gidx = rng.choice(len(train_seqs), size=48, replace=False)
                _, dgen = m.batch_loss_grad(train_seqs[gidx])
                dW = (1 - replay) * dsft + replay * dgen
            else:
                dW = dsft
            m.W -= sft_lr * dW
        sft_l1, _ = m.batch_loss_grad(sft_seqs, prompt_mask_weights)
        gen_ce_after = general_ce(m)
        # 指令响应准确率：在每个指令最后一个提示位置取 argmax 序列逐步贪心接龙
        hits = 0
        for p_tok, resp in templates.items():
            cur = p_tok
            pred = []
            for _ in range(6):
                cur = int(np.argmax(m.W[cur]))
                pred.append(cur)
            if np.array_equal(np.array(pred), resp):
                hits += 1
        print(f"[{arm}] 指令-回答损失: {sft_l0:.4f} -> {sft_l1:.4f}；模板完全命中数: {hits}/3")
        print(f"    通用验证交叉熵: {gen_ce_before:.4f} -> {gen_ce_after:.4f} nats，"
              f"通用 PPL: {np.exp(gen_ce_before):.3f} -> {np.exp(gen_ce_after):.3f}"
              f"（变化率 {(np.exp(gen_ce_after)/np.exp(gen_ce_before)-1)*100:+.1f}%）")
    print(f"（预训练段耗时 {t_pre:.3f} s）")


def dpo_loss_and_grad(theta, theta_ref, ctx_idx, y_w, y_l, beta):
    """logπ(y_w)-logπ(y_l) = theta[x, y_w] - theta[x, y_l]，配分函数在差分中抵消。"""
    diff_pi = theta[ctx_idx, y_w] - theta[ctx_idx, y_l]
    diff_ref = theta_ref[ctx_idx, y_w] - theta_ref[ctx_idx, y_l]
    margin = beta * (diff_pi - diff_ref)
    # -log sigmoid(margin) = softplus(-margin)
    loss = float(np.logaddexp(0.0, -margin).mean())
    n = len(margin)
    coeff = -beta * (1.0 / (1.0 + np.exp(np.clip(margin, -50, 50)))) / n
    dtheta = np.zeros_like(theta)
    for k in range(len(ctx_idx)):
        dtheta[ctx_idx[k], y_w[k]] += coeff[k]
        dtheta[ctx_idx[k], y_l[k]] -= coeff[k]
    return loss, dtheta, margin


def run_dpo():
    print("\n== 3. DPO：直接偏好优化（无需显式奖励模型）==")
    rng = np.random.default_rng(11)
    n_ctx, n_cand, beta = 32, 6, 0.5
    # 隐藏人类偏好效用 u*：候选 4 最高、0 最低等随机结构
    u_true = rng.normal(0, 1.0, size=(n_ctx, n_cand))
    theta_ref = rng.normal(0, 0.6, size=(n_ctx, n_cand))  # 初始参考策略带有部分偏好偏差
    ctx_idx = np.arange(n_ctx)
    # 构造偏好对：每个上下文取效用最高的作 y_w、最低或次低的作 y_l（模拟带噪偏好标注）
    order = np.argsort(-u_true, axis=1)
    y_w = order[:, 0]
    y_l = order[np.arange(n_ctx), rng.choice([1, 2, 3], size=n_ctx)]

    theta0 = theta_ref.copy()
    loss_chk, grad_ana, _ = dpo_loss_and_grad(theta0, theta_ref, ctx_idx, y_w, y_l, beta)
    # 数值梯度核对前 3 个参数
    eps = 1e-6
    num_grads = []
    ana_grads = []
    for c, y in [(0, int(y_w[0])), (0, int(y_l[0])), (1, int(y_w[1]))]:
        tp = theta0.copy(); tp[c, y] += eps
        tm = theta0.copy(); tm[c, y] -= eps
        lp, _, _ = dpo_loss_and_grad(tp, theta_ref, ctx_idx, y_w, y_l, beta)
        lm, _, _ = dpo_loss_and_grad(tm, theta_ref, ctx_idx, y_w, y_l, beta)
        num_grads.append((lp - lm) / (2 * eps))
        ana_grads.append(grad_ana[c, y])
    max_g_err = float(np.max(np.abs(np.array(num_grads) - np.array(ana_grads))))
    print(f"解析梯度 vs 中心差分最大误差: {max_g_err:.3e}（应接近 1e-9 量级）")

    theta = theta_ref.copy()
    adam_m = np.zeros_like(theta)
    adam_v = np.zeros_like(theta)
    for t in range(1, 121):
        loss, dtheta, margin = dpo_loss_and_grad(theta, theta_ref, ctx_idx, y_w, y_l, beta)
        if t in (1, 20, 60, 120):
            agree = float((margin > 0).mean())
            mean_r = float(margin.mean())
            # 策略自身偏好正确率：theta[x, y_w] > theta[x, y_l]
            pol_pref_acc = float((theta[ctx_idx, y_w] > theta[ctx_idx, y_l]).mean())
            print(f"  step={t:3d}: DPO loss={loss:.4f}, 平均隐式奖励差 β·Δ={mean_r:.4f}, "
                  f"相对参考模型偏好方向占比={agree:.4f}, 策略本身选对偏好对比例={pol_pref_acc:.4f}")
        adam_m[:] = 0.9 * adam_m + 0.1 * dtheta
        adam_v[:] = 0.999 * adam_v + 0.001 * dtheta ** 2
        theta -= 0.15 * (adam_m / (1 - 0.9 ** t)) / (np.sqrt(adam_v / (1 - 0.999 ** t)) + 1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-lr", type=float, default=0.5, help="SFT 学习率（用于观察遗忘与拟合速度权衡）")
    args = parser.parse_args()
    run_pretrain_and_sft(args.sft_lr)
    run_dpo()


if __name__ == "__main__":
    main()
