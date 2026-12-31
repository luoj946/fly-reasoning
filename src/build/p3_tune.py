"""P3b：调 w_edge 让活动能扩散

上一轮诊断（p3_wc.py 第 [3] 段）：
    连通样本准确率 0.0000 / 断开样本 1.0000
    → 模型**永远回答"不可达"**，边根本没传过去。

原因：w_edge=0.8 ≈ w_ee=0.8，而全局抑制 w_ei=1.5 在源群激活后立即抬升，
      把相邻群压住了。抑制压倒了传播。

本脚本在 w_ei 各档下扫 w_edge，直接报「连通 / 断开」两类准确率，
找出「能扩散、但不全亮」的工作区。
"""
from __future__ import annotations

import itertools
import random
import sys

import numpy as np

G = 6
TAU, DT, A, THETA = 1.0, 0.1, 4.0, 1.0


def sig(x):
    return 1.0 / (1.0 + np.exp(-A * (x - THETA))) - 1.0 / (1.0 + np.exp(A * THETA))


class L2:
    def __init__(self, w_ee, w_ei, w_ie, w_edge):
        self.w_ee, self.w_ei, self.w_ie, self.w_edge = w_ee, w_ei, w_ie, w_edge
        self.edge = np.zeros((G, G))

    def set_edges(self, pairs):
        self.edge[:] = 0.0
        for a, b in pairs:
            self.edge[a, b] = self.edge[b, a] = 1.0

    def run(self, src, drive=2.0, max_iter=60, tol=1e-3):
        E, I = np.zeros(G), 0.0
        d = np.zeros(G)
        d[src] = drive
        for it in range(1, max_iter + 1):
            inp = self.w_ee * E + self.w_edge * (self.edge @ E) - self.w_ei * I + d
            En = E + DT / TAU * (-E + sig(inp))
            I = I + DT / TAU * (-I + sig(self.w_ie * En.sum()))
            delta = np.abs(En - E).max()
            E = En
            if delta < tol:
                return E, it, True
        return E, max_iter, False


def gen(rng):
    if rng.random() < 0.5:
        a, b, c = rng.sample(range(G), 3)
        return [(a, b), (b, c)], a, c, 1
    a, b, c, d = rng.sample(range(G), 4)
    return [(a, b), (c, d)], a, d, 0


def acc2(l2, n=300, seed=10_000):
    rng = random.Random(seed)
    tp = {0: [0, 0], 1: [0, 0]}
    lit_sum = 0
    for _ in range(n):
        pairs, s, t, label = gen(rng)
        l2.set_edges(pairs)
        E, _, _ = l2.run(s)
        pred = int(E[t] > 0.5)
        lit_sum += int((E > 0.5).sum())
        tp[label][1] += 1
        if pred == label:
            tp[label][0] += 1
    a1 = tp[1][0] / tp[1][1]
    a0 = tp[0][0] / tp[0][1]
    return a1, a0, (a1 + a0) / 2, lit_sum / n


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 82)
    print("P3b：扫 w_edge × w_ei（固定 w_ee=0.8, w_ie=1.5, drive=2.0）")
    print("=" * 82)
    print(f"{'w_edge':>7}{'w_ei':>6}{'连通':>8}{'断开':>8}{'均值':>8}{'平均点亮群':>11}  判定")
    print("-" * 82)

    best = None
    for w_ei, w_edge in itertools.product([0.8, 1.2, 1.6, 2.0, 2.5],
                                          [1.5, 2.0, 2.5, 3.5, 5.0, 8.0]):
        l2 = L2(0.8, w_ei, 1.5, w_edge)
        a1, a0, am, lit = acc2(l2)
        ok = "✅" if (am > 0.85 and 1.2 <= lit <= 4.5) else ""
        print(f"{w_edge:>7.1f}{w_ei:>6.1f}{a1:>8.3f}{a0:>8.3f}{am:>8.3f}{lit:>11.2f}  {ok}")
        if ok and (best is None or am > best[2]):
            best = (w_ei, w_edge, am)

    print("\n" + "=" * 82)
    if best:
        print(f"最佳工作点：w_ei={best[0]}  w_edge={best[1]}  均值准确率 {best[2]:.4f}")
    else:
        print("没有任何组合同时满足「准确率高」和「点亮群数合理」。")
        print("→ 说明 Wilson-Cowan 的全局抑制形式做不到「沿边选择性扩散」")
        print("→ 下一步应换成「局部抑制」（每个群自带抑制中间神经元）")
    print("=" * 82)


if __name__ == "__main__":
    main()
