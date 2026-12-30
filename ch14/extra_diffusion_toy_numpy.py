# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""
第14章配套脚本：纯 numpy 二维玩具扩散模型（不依赖 GPU 或深度学习框架），用最小规模真实演示：
1) 前向加噪闭式 q(x_t | x_0) = N(sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)；
2) 训练去噪 MLP 预测噪声 epsilon，直接最小化 L_simple = E ||epsilon - epsilon_theta(x_t, t)||^2；
3) 从纯高斯噪声出发用 DDIM（eta=0）在 50 / 25 / 10 / 5 步下反向去噪生成新样本，
   量化“采样步数 vs 分布还原质量与耗时”的权衡。

依赖：仅 numpy。纯 CPU 约数秒到十余秒跑完（视机器性能）。
运行：python -X utf8 ch14/extra_diffusion_toy_numpy.py --steps 1500 --batch 128
核验说明：纯 numpy 脚本，已在 2026-12-29 本机 CPU 复跑通过（精确数值见 online/lab_results_ch10_14.md）。
"""
import argparse
import time

import numpy as np


def softmax_last(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class DenoiserMLP:
    """输入 [x(2), t/T, sin(pi t/T), cos(pi t/T)] -> 隐层64 ReLU -> 隐层64 ReLU -> epsilon_hat(2)。"""

    def __init__(self, t_max: int = 50, seed: int = 0):
        self.t_max = t_max
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / 5), (5, 64))
        self.b1 = np.zeros(64)
        self.W2 = rng.normal(0, np.sqrt(2.0 / 64), (64, 64))
        self.b2 = np.zeros(64)
        self.W3 = rng.normal(0, np.sqrt(1.0 / 64) * 0.5, (64, 2))
        self.b3 = np.zeros(2)

    def features(self, x: np.ndarray, t: int | np.ndarray) -> np.ndarray:
        tt = np.asarray(t, dtype=np.float64)
        if tt.ndim == 0:
            tt = np.full(len(x), tt)
        u = tt / self.t_max
        return np.stack([x[:, 0], x[:, 1], u, np.sin(np.pi * u), np.cos(np.pi * u)], axis=-1)

    def forward(self, x: np.ndarray, t) -> np.ndarray:
        z_in = self.features(x, t)
        z1 = z_in @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0.0, z2)
        out = a2 @ self.W3 + self.b3
        self._cache = (z_in, z1, a1, z2, a2)
        return out

    def backward(self, grad_out: np.ndarray) -> list[np.ndarray]:
        # 注意：传入的 grad_out = dLoss/dOutput 已经包含 1/(batch*2) 平均因子，这里只链式前传，不再除 m
        z_in, z1, a1, z2, a2 = self._cache
        dW3 = a2.T @ grad_out
        db3 = grad_out.sum(axis=0)
        da2 = grad_out @ self.W3.T
        dz2 = da2 * (z2 > 0)
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0)
        dW1 = z_in.T @ dz1
        db1 = dz1.sum(axis=0)
        return [dW1, db1, dW2, db2, dW3, db3]


def sample_true(n: int, rng: np.random.Generator, centers: np.ndarray, std: float = 0.4) -> np.ndarray:
    labels = rng.integers(0, len(centers), size=n)
    return centers[labels] + rng.normal(0, std, size=(n, 2))


def nearest_center_dist(samples: np.ndarray, centers: np.ndarray) -> float:
    d2 = ((samples[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
    return float(np.sqrt(d2.min(axis=1)).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description="纯 numpy 二维玩具扩散训练与采样步数权衡")
    parser.add_argument("--steps", type=int, default=1500, help="训练迭代步数")
    parser.add_argument("--batch", type=int, default=128, help="每步训练批大小")
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    t_train = 50
    betas = np.linspace(0.01, 0.2, t_train)
    alphas = 1.0 - betas
    ab = np.cumprod(alphas)  # alpha_bar_t，索引 0 对应 t=1
    ab_t = np.concatenate([[1.0], ab])  # 方便用 t=0..50 索引

    print("== 1. 前向加噪核对 q(x_t | x_0) = N(sqrt(alpha_bar_t) x_0, (1 - alpha_bar_t) I) ==")
    centers = np.array([[3.0, 3.0], [-3.0, 3.0], [0.0, -3.0]])
    data_pool = sample_true(4096, rng, centers)
    x0_check = data_pool[:1000]
    eps_check = rng.standard_normal(x0_check.shape)
    for t in (1, 10, 25, 50):
        xt = np.sqrt(ab_t[t]) * x0_check + np.sqrt(1.0 - ab_t[t]) * eps_check
        emp_mean = xt.mean(axis=0)
        emp_std = xt.std(axis=0)
        print(f"  t={t:2d}: sqrt(alpha_bar_t)={np.sqrt(ab_t[t]):.4f}, sqrt(1-alpha_bar_t)={np.sqrt(1 - ab_t[t]):.4f}, "
              f"经验均值=({emp_mean[0]:+.3f},{emp_mean[1]:+.3f}), 经验标准差=({emp_std[0]:.3f},{emp_std[1]:.3f})")

    model = DenoiserMLP(t_max=t_train, seed=0)
    params = [model.W1, model.b1, model.W2, model.b2, model.W3, model.b3]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]

    # 先做一次数值梯度核对，确保 MSE 扩散损失手工反传正确
    xb0 = data_pool[:16]
    tb0 = np.full(16, 17, dtype=int)
    eb0 = rng.standard_normal(xb0.shape)
    xb_t = np.sqrt(ab_t[tb0])[:, None] * xb0 + np.sqrt(1.0 - ab_t[tb0])[:, None] * eb0
    pred0 = model.forward(xb_t, tb0)
    g_out = 2.0 * (pred0 - eb0) / (16 * 2)
    grads = model.backward(g_out)
    eps_fd = 1e-6
    ana_g = grads[0][0, 0]
    model.W1[0, 0] += eps_fd
    lp = ((model.forward(xb_t, tb0) - eb0) ** 2).mean()
    model.W1[0, 0] -= 2 * eps_fd
    lm = ((model.forward(xb_t, tb0) - eb0) ** 2).mean()
    model.W1[0, 0] += eps_fd
    num_g = (lp - lm) / (2 * eps_fd)
    print(f"\n== 2. 训练去噪网络预测噪声 epsilon：L_simple = E||eps - eps_theta(x_t, t)||^2 ==")
    print(f"训练前解析梯度与中心差分误差（W1[0,0]）: 解析={ana_g:.8f}, 差分={num_g:.8f}, 绝对误差={abs(ana_g - num_g):.2e}")

    print_interval = args.steps // 5
    t_start = time.perf_counter()
    loss_ema = None
    for step in range(1, args.steps + 1):
        idx = rng.integers(0, len(data_pool), size=args.batch)
        x0 = data_pool[idx]
        t = rng.integers(1, t_train + 1, size=args.batch)
        eps = rng.standard_normal(x0.shape)
        xt = np.sqrt(ab_t[t])[:, None] * x0 + np.sqrt(1.0 - ab_t[t])[:, None] * eps
        pred = model.forward(xt, t)
        loss = float(((pred - eps) ** 2).mean())
        loss_ema = loss if loss_ema is None else 0.98 * loss_ema + 0.02 * loss
        g_out = 2.0 * (pred - eps) / (args.batch * 2)
        grads = model.backward(g_out)
        for k in range(len(params)):
            m_adam[k][:] = 0.9 * m_adam[k] + 0.1 * grads[k]
            v_adam[k][:] = 0.999 * v_adam[k] + 0.001 * (grads[k] ** 2)
            params[k][:] -= args.lr * (m_adam[k] / (1 - 0.9 ** step)) / (np.sqrt(v_adam[k] / (1 - 0.999 ** step)) + 1e-8)
        if step == 1 or step % print_interval == 0 or step == args.steps:
            print(f"  step={step:4d}: 逐维平均 MSE={loss:.4f}, 滑动平均 MSE={loss_ema:.4f}（按坐标取均值，恒输出0的基线≈1.0）")
    train_sec = time.perf_counter() - t_start

    print(f"\n== 3. 反向去噪采样：从纯噪声 x_T ~ N(0,I) 出发（DDIM eta=0，训练耗时 {train_sec:.2f}s）==")
    n_gen = 3000
    true_eval = sample_true(3000, np.random.default_rng(999), centers)
    # 真实样本自身的簇心平均距离作为参考基准
    true_dist = nearest_center_dist(true_eval, centers)
    true_nearest_dist = float(np.sqrt(((true_eval[:500, None, :] - true_eval[500:1000][None, :, :]) ** 2)
                                      .sum(axis=-1).min(axis=1)).mean())
    print(f"真实留出样本基准：距最近真实簇心平均距离={true_dist:.4f}，500点平均最近邻距离={true_nearest_dist:.4f}")

    for n_steps in (50, 25, 10, 5):
        # 在 1..50 中等距选取 n_steps 个时间点（从大到小）
        t_seq = np.unique(np.linspace(1, t_train, n_steps).round().astype(int))[::-1]
        x = rng.standard_normal((n_gen, 2))
        ts0 = time.perf_counter()
        for i, t in enumerate(t_seq):
            t_next = int(t_seq[i + 1]) if i + 1 < len(t_seq) else 0
            eps_hat = model.forward(x, int(t))
            a_t = ab_t[t]
            a_next = ab_t[t_next]
            x0_hat = (x - np.sqrt(1.0 - a_t) * eps_hat) / np.sqrt(a_t)
            x0_hat = np.clip(x0_hat, -6.0, 6.0)
            x = np.sqrt(a_next) * x0_hat + np.sqrt(1.0 - a_next) * eps_hat
        gen_sec = time.perf_counter() - ts0
        gen_dist = nearest_center_dist(x, centers)
        # 生成点相对真实留出集的最近邻距离（衡量样本贴进真实分布而非远离）
        nn_d2 = ((x[:, None, :] - true_eval[None, :, :]) ** 2).sum(axis=-1).min(axis=1)
        nn_dist = float(np.sqrt(nn_d2).mean())
        # 最近簇分配比例（真实分布接近 1/3, 1/3, 1/3）
        assign = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1).argmin(axis=1)
        prop = np.bincount(assign, minlength=3) / n_gen
        print(f"  采样步数={n_steps:2d}: 生成耗时={gen_sec:.3f}s, 生成点平均簇心距离={gen_dist:.4f}, "
              f"到真实集最近邻均距={nn_dist:.4f}, 三簇占比={np.round(prop, 3).tolist()}")

    print("结论提示：随采样步数从几十步减到极少步，单步去噪误差累积与离散跳步近似变大，样本质量下降；"
          "具体小数随机器/种子略有波动，趋势稳定。")


if __name__ == "__main__":
    main()
