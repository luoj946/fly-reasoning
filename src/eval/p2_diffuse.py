"""P2 第一步：L2 的算法规格验证 —— 扩散 + 收敛

背景（v0.1.4）：
   可达性任务在「计数 + 位置」特征下 test 0.495，与随机标签对照无法区分。
   → 线性不可分，必须靠一个能「沿边传播直到稳定」的机制。

本脚本先验证**算法语义**（不涉及 SNN 实现）：
   ① 把每条边当作无向连接
   ② 从源点扩散，二值化防止爆炸
   ③ 攻击到不动点即「收敛」
   ④ 目标点是否被点亮 = 可达性判定

如果这一步能到 1.0，说明「扩散+收敛」是正确的 L2 语义；
P3 要做的才是把它换成神经元实现。
"""
from __future__ import annotations

import os
import random
import sys

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")

import numpy as np  # noqa: E402

SYMS = list("ABCDEF")


def diffuse(adj, src, dst, max_iter=20):
    """BFS 式扩散，返回 (是否可达, 迭代次数)。"""
    h = np.zeros(adj.shape[0], dtype=bool)
    h[src] = True
    for it in range(1, max_iter + 1):
        h2 = h | ((adj @ h.astype(np.int32)) > 0)
        if np.array_equal(h2, h):
            return bool(h[dst]), it
        h = h2
    return bool(h[dst]), max_iter


def gen(rng):
    """50% 连通 / 50% 断开，二分类。"""
    n = len(SYMS)
    adj = np.zeros((n, n), dtype=np.int32)
    if rng.random() < 0.5:
        a, b, c = rng.sample(range(n), 3)
        adj[a, b] = adj[b, a] = 1
        adj[b, c] = adj[c, b] = 1
        return adj, a, c, 1
    a, b, c, d = rng.sample(range(n), 4)
    adj[a, b] = adj[b, a] = 1
    adj[c, d] = adj[d, c] = 1
    return adj, a, d, 0


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 70)
    print("P2 步骤 1：扩散 + 收敛的算法验证（可达性任务）")
    print("=" * 70)

    for n_test, seed in [(200, 10_000), (2000, 20_000)]:
        rng = random.Random(seed)
        hits, steps_hit, steps_all = 0, [], []
        by_class = {0: [0, 0], 1: [0, 0]}
        for _ in range(n_test):
            adj, s, t, label = gen(rng)
            ok, it = diffuse(adj, s, t)
            pred = int(ok)
            hits += (pred == label)
            steps_all.append(it)
            by_class[label][1] += 1
            if pred == label:
                by_class[label][0] += 1
            if label == 1:
                steps_hit.append(it)
        print(f"\nn={n_test:<6} 准确率 {hits/n_test:.4f}   "
              f"平均迭代 {np.mean(steps_all):.2f}   "
              f"连通样本平均 {np.mean(steps_hit):.2f}")
        print(f"  连通样本准确率 {by_class[1][0]/by_class[1][1]:.4f}   "
              f"断开样本准确率 {by_class[0][0]/by_class[0][1]:.4f}")

    # 对照：同样的任务，用「计数+位置」式线性特征（复现 P1b 的失败）
    print("\n" + "-" * 70)
    print("对照：线性特征（每个符号的度数 + 是否在问题里）")
    from itertools import combinations

    def lin_feat(adj, s, t):
        deg = adj.sum(1)
        f = list(deg)                      # 6 个度数
        f += [1 if i == s else 0 for i in range(6)]
        f += [1 if i == t else 0 for i in range(6)]
        return f

    def fit_ridge(X, Y, lam=1e-2):
        Xb = np.hstack([X, np.ones((len(X), 1))])
        A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
        return np.linalg.solve(A, Xb.T @ Y)

    rng = random.Random(42)
    Xtr, Ytr = [], []
    for _ in range(500):
        adj, s, t, y = gen(rng)
        Xtr.append(lin_feat(adj, s, t)); Ytr.append(y)
    rng = random.Random(10_000)
    Xte, Yte = [], []
    for _ in range(200):
        adj, s, t, y = gen(rng)
        Xte.append(lin_feat(adj, s, t)); Yte.append(y)
    Xtr, Xte = np.array(Xtr), np.array(Xte)
    Ytr, Yte = np.array(Ytr), np.array(Yte)
    W = fit_ridge(Xtr, Ytr)
    a_tr = (((np.hstack([Xtr, np.ones((len(Xtr), 1))]) @ W) > 0.5) == Ytr).mean()
    a_te = (((np.hstack([Xte, np.ones((len(Xte), 1))]) @ W) > 0.5) == Yte).mean()
    print(f"  线性特征:  train {a_tr:.3f}   test {a_te:.3f}   （应 ≈0.5，复现 P1b）")

    print("\n" + "=" * 70)
    print("判读：扩散+收敛 → 1.0；线性特征 → 0.5")
    print("  两者差的就是「一个能停下来的传播过程」，即 L2 的语义")
    print("=" * 70)


if __name__ == "__main__":
    main()
