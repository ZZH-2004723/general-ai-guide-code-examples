# -*- coding: utf-8 -*-
# 实跑状态：A｜2026-12-29 Python 3.12.14 隔离空目录离线实跑通过（退出码 0，输出真实计算结果）
"""第10章 · 纯 NumPy 多层感知机与梯度教学实验（无需 PyTorch）。

功能：
1. 三分类 MLP（前向传播、交叉熵、手工链式法则反向传播、SGD 更新）与训练/验证/测试集划分；
2. 学习率三档对照（默认 0.001 / 0.1 / 5.0，支持 --lr 自定义单跑）；
3. 打乱训练标签制造噪声记忆（过拟合：训练准确率上升、验证/测试接近随机）；
4. Sigmoid 与 ReLU 在不同深度下的第一层梯度量级对照（梯度消失）；
5. 书中两步链式法则手算例与非线性必要性的 2×2 矩阵复合核对。

依赖：numpy（pip install numpy）
运行：
    python extra_mlp_numpy.py                    # 跑全部教学实验
    python extra_mlp_numpy.py --mode single --lr 0.5 --epochs 200   # 单学习率训练曲线
    python extra_mlp_numpy.py --mode single --lr 0.1 --random-labels --epochs 3000 --hidden 64
核验状态：2026-12-29 于本机 Python 3.12.14 + numpy 2.3.5（CPU）实测通过；完整输出见 online/lab_results_ch10_14.md。
"""
import argparse
import time
import numpy as np


def make_dataset(seed=0, n=300):
    """构造三个中心相距较远的二维高斯簇，切分 180 训练 / 60 验证 / 60 测试并标准化。"""
    rng = np.random.default_rng(seed)
    centers = np.array([[3.0, 0.0], [-3.0, 0.0], [0.0, 3.0]])
    y = np.repeat(np.arange(3), n // 3)
    X = centers[y] + 0.6 * rng.standard_normal((n, 2))
    perm = rng.permutation(n)
    X, y = X[perm], y[perm]
    X_tr, X_val, X_te = X[:180], X[180:240], X[240:]
    y_tr, y_val, y_te = y[:180], y[180:240], y[240:]
    mu, sigma = X_tr.mean(axis=0), X_tr.std(axis=0)
    return (X_tr - mu) / sigma, y_tr, (X_val - mu) / sigma, y_val, (X_te - mu) / sigma, y_te


def relu(z):
    return np.maximum(0.0, z)


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(params, x):
    """params 为 [(W1, b1), ..., (Wk, bk)]，前 L-1 层 ReLU，末层线性 logits。"""
    activations = [x]
    zs = []
    h = x
    for i, (w, b) in enumerate(params):
        z = h @ w + b
        zs.append(z)
        h = z if i == len(params) - 1 else relu(z)
        activations.append(h)
    return h, activations, zs


def loss_and_grads(params, x, y):
    logits, acts, zs = forward(params, x)
    probs = softmax(logits)
    n = len(y)
    loss = -np.log(probs[np.arange(n), y] + 1e-15).mean()
    dz = probs.copy()
    dz[np.arange(n), y] -= 1.0
    dz /= n
    grads = [None] * len(params)
    for i in range(len(params) - 1, -1, -1):
        a_prev = acts[i]
        dw = a_prev.T @ dz
        db = dz.sum(axis=0)
        grads[i] = (dw, db)
        if i > 0:
            dh = dz @ params[i][0].T
            dz = dh * (zs[i - 1] > 0).astype(float)
    return loss, probs, grads


def accuracy(params, x, y):
    logits, _, _ = forward(params, x)
    return float((logits.argmax(axis=1) == y).mean())


def init_mlp(sizes, seed=0):
    rng = np.random.default_rng(seed)
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        # 与常见线性层默认初始化同量级的均匀分布，避免人为制造极端缩放
        limit = np.sqrt(1.0 / fan_in)
        w = rng.uniform(-limit, limit, size=(fan_in, fan_out))
        b = np.zeros(fan_out)
        params.append((w, b))
    return params


def train_one(lr, epochs, hidden=16, random_labels=False, seed=0):
    (x_tr, y_tr_orig, x_val, y_val, x_te, y_te) = make_dataset(seed)
    y_tr = np.random.default_rng(seed + 99).permutation(y_tr_orig) if random_labels else y_tr_orig
    params = init_mlp([2, hidden, 3], seed)
    init_loss, _, _ = loss_and_grads(params, x_tr, y_tr)
    first20 = []
    max_loss_seen = init_loss
    nan_seen = False
    t0 = time.perf_counter()
    for step in range(epochs):
        loss, _, grads = loss_and_grads(params, x_tr, y_tr)
        max_loss_seen = max(max_loss_seen, float(loss))
        if not np.isfinite(loss):
            nan_seen = True
            first20.append(float("nan"))
            break
        if step < 20:
            first20.append(float(loss))
        for (w, b), (dw, db) in zip(params, grads):
            w -= lr * dw
            b -= lr * db
    elapsed = time.perf_counter() - t0
    final_loss, _, _ = loss_and_grads(params, x_tr, y_tr) if not nan_seen else (float("nan"), None, None)
    if not np.isfinite(final_loss):
        nan_seen = True
    val_l, _, _ = loss_and_grads(params, x_val, y_val) if not nan_seen else (float("nan"), None, None)
    return {
        "init_loss": float(init_loss),
        "loss_step19": first20[19] if len(first20) > 19 else float("nan"),
        "final_train_loss": float(final_loss),
        "val_loss": float(val_l),
        "max_train_loss": float(max_loss_seen),
        "train_acc": accuracy(params, x_tr, y_tr) if not nan_seen else 0.0,
        "val_acc": accuracy(params, x_val, y_val) if not nan_seen else 0.0,
        "test_acc": accuracy(params, x_te, y_te) if not nan_seen else 0.0,
        "nan_seen": nan_seen,
        "elapsed_sec": elapsed,
    }


def train_adam(lr, steps, sizes=(2, 128, 64, 3), random_labels=False, seed=0):
    """用 Adam 优化多层 MLP（默认 2-128-64-3），测试小网络在随机标签上的死记能力。"""
    (x_tr, y_tr_orig, x_val, y_val, x_te, y_te) = make_dataset(seed)
    y_tr = np.random.default_rng(99).permutation(y_tr_orig) if random_labels else y_tr_orig
    params = init_mlp(list(sizes), seed)
    m = [(np.zeros_like(w), np.zeros_like(b)) for w, b in params]
    v = [(np.zeros_like(w), np.zeros_like(b)) for w, b in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    loss_first = None
    for t in range(1, steps + 1):
        loss, _, grads = loss_and_grads(params, x_tr, y_tr)
        if t == 1:
            loss_first = float(loss)
        for k in range(len(params)):
            m[k][0][:] = b1 * m[k][0] + (1 - b1) * grads[k][0]
            m[k][1][:] = b1 * m[k][1] + (1 - b1) * grads[k][1]
            v[k][0][:] = b2 * v[k][0] + (1 - b2) * grads[k][0] ** 2
            v[k][1][:] = b2 * v[k][1] + (1 - b2) * grads[k][1] ** 2
            params[k][0][:] -= lr * (m[k][0] / (1 - b1 ** t)) / (np.sqrt(v[k][0] / (1 - b2 ** t)) + eps)
            params[k][1][:] -= lr * (m[k][1] / (1 - b1 ** t)) / (np.sqrt(v[k][1] / (1 - b2 ** t)) + eps)
    final_loss, _, _ = loss_and_grads(params, x_tr, y_tr)
    return {
        "init_loss": loss_first,
        "final_train_loss": float(final_loss),
        "train_acc_on_fit": accuracy(params, x_tr, y_tr),
        "val_acc_on_true": accuracy(params, x_val, y_val),
        "test_acc_on_true": accuracy(params, x_te, y_te),
    }


def vanishing_depth_test(hidden_layers, act_name, seed=0):
    """构造多层网络，测第一层权重梯度的平均绝对值。"""
    sizes = [16] * (hidden_layers + 1) + [2]
    params = init_mlp(sizes, seed)
    rng = np.random.default_rng(seed + 7)
    x = rng.standard_normal((32, 16))
    y = rng.integers(0, 2, size=32)
    # 把中间隐藏层激活替换为 sigmoid 或 relu 做前向与手工反向
    is_sigmoid = act_name == "sigmoid"
    zs, acts = [], [x]
    h = x
    for i, (w, b) in enumerate(params):
        z = h @ w + b
        zs.append(z)
        if i == len(params) - 1:
            h = z
        else:
            h = 1.0 / (1.0 + np.exp(-z)) if is_sigmoid else np.maximum(0.0, z)
        acts.append(h)
    probs = softmax(h)
    loss = -np.log(probs[np.arange(32), y]).mean()
    dz = probs.copy()
    dz[np.arange(32), y] -= 1.0
    dz /= 32
    first_dw = None
    for i in range(len(params) - 1, -1, -1):
        dw = acts[i].T @ dz
        if i == 0:
            first_dw = dw
        if i > 0:
            if is_sigmoid:
                s = 1.0 / (1.0 + np.exp(-zs[i - 1]))
                act_grad = s * (1.0 - s)
            else:
                act_grad = (zs[i - 1] > 0).astype(float)
            dz = (dz @ params[i][0].T) * act_grad
    return float(loss), float(np.abs(first_dw).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["all", "single"], default="all")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--random-labels", action="store_true")
    args = parser.parse_args()

    if args.mode == "single":
        r = train_one(args.lr, args.epochs, args.hidden, args.random_labels)
        print(f"single run lr={args.lr} epochs={args.epochs} hidden={args.hidden} random_labels={args.random_labels}")
        print(f"  init_loss={r['init_loss']:.6f}, loss_step19={r['loss_step19']:.6f}, "
              f"final_train_loss={r['final_train_loss']:.6g}, val_loss={r['val_loss']:.6g}")
        print(f"  max_train_loss={r['max_train_loss']:.6g}, nan_seen={r['nan_seen']}, "
              f"train_acc={r['train_acc']:.4f}, val_acc={r['val_acc']:.4f}, test_acc={r['test_acc']:.4f}")
        return

    print("== 0. 链式法则手算核对（ReLU 链路 w1=0.5, w2=0.4, x=1, y=1）==")
    x, target, w1, w2, lr = 1.0, 1.0, 0.5, 0.4, 0.1
    h = max(0.0, w1 * x)
    yhat = w2 * h
    err = yhat - target
    dw2 = err * h
    dw1 = err * w2 * (1.0 if w1 * x > 0 else 0.0) * x
    w1_new, w2_new = w1 - lr * dw1, w2 - lr * dw2
    new_yhat = w2_new * max(0.0, w1_new * x)
    print(f"h={h:.4f}, yhat={yhat:.4f}, loss={0.5 * err ** 2:.6f}, dw2={dw2:.4f}, dw1={dw1:.4f}")
    print(f"lr={lr} 更新后 w1={w1_new:.4f}, w2={w2_new:.4f}, new_yhat={new_yhat:.6f} (约 {new_yhat:.3f})")

    print("== 0b. 非线性必要性：两层线性变换的矩阵复合 == ")
    W1 = np.array([[1.0, 1.0], [0.0, 1.0]])
    b1 = np.array([0.0, 1.0])
    W2 = np.array([[2.0, 0.0], [1.0, 1.0]])
    b2 = np.array([1.0, 0.0])
    Weq, beq = W2 @ W1, W2 @ b1 + b2
    print("W2 @ W1 =", Weq.tolist(), "W2 @ b1 + b2 =", beq.tolist())

    print("== 1. 学习率对照（训练 180 / 验证 60 / 测试 60，隐藏层 16，200 epochs）==")
    for lr in (0.001, 0.1, 5.0, 20.0, 50.0):
        r = train_one(lr, 200, 16, False, seed=0)
        print(f"lr={lr:<5}: init={r['init_loss']:.4f}, step19={r['loss_step19']:.4f}, "
              f"final_train_loss={r['final_train_loss']:.4g}, max_train_loss={r['max_train_loss']:.4g}, "
              f"train_acc={r['train_acc']:.4f}, val_acc={r['val_acc']:.4f}, test_acc={r['test_acc']:.4f}, nan={r['nan_seen']}")
    # 打印大学习率组的关键步损失轨迹以展示上下震荡
    for lr in (0.001, 0.1, 20.0, 50.0):
        x_tr, y_tr, *_ = make_dataset(0)
        params = init_mlp([2, 16, 3], 0)
        pts = []
        for step in range(200):
            loss, _, grads = loss_and_grads(params, x_tr, y_tr)
            if step in (0, 5, 10, 20, 50, 100, 199):
                pts.append((step, round(float(loss), 4)))
            for (w, b), (dw, db) in zip(params, grads):
                w -= lr * dw
                b -= lr * db
        print(f"lr={lr} 训练损失轨迹(step, loss) = {pts}")

    print("== 2. 随机标签死记对照（结构 2-128-64-3 + Adam lr=0.01 2500步，真标签 vs 打乱训练标签）==")
    for flag in (False, True):
        r = train_adam(0.01, 2500, sizes=(2, 128, 64, 3), random_labels=flag, seed=0)
        print(f"random_labels={flag}: init_loss={r['init_loss']:.4f}, final_train_loss={r['final_train_loss']:.4f}, "
              f"train_acc_on_fit={r['train_acc_on_fit']:.4f}, "
              f"val_acc_on_true={r['val_acc_on_true']:.4f}, test_acc_on_true={r['test_acc_on_true']:.4f}")

    print("== 3. 梯度消失：不同深度 Sigmoid vs ReLU 第一层权重平均绝对梯度 ==")
    for depth in (2, 6, 8, 10):
        _, gs = vanishing_depth_test(depth, "sigmoid")
        _, gr = vanishing_depth_test(depth, "relu")
        print(f"hidden_layers={depth:2d}: sigmoid={gs:.3e}, relu={gr:.3e}, ratio={gr / max(gs, 1e-300):.2e}")


if __name__ == "__main__":
    main()
