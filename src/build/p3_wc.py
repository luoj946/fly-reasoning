"""P3：把扩散装进神经元 —— Wilson-Cowan 群体模型

为什么用 Wilson-Cowan 而不是 LIF：
   LIF 是单细胞级，6 个"节点"要各用一群 LIF，参数耦合多、容易全灭或爆炸。
   Wilson-Cowan 是**群体级神经模型**（兴奋群 E + 抑制群 I，sigmoid 非线性），
   本身就是神经动力学标准模型，6 个 E 群正好对应 6 个符号节点。
   它保留了"传播 + 抑制 + 收敛"三件事，但自由度低、可分析。

结构（每个符号一个 E 群，共 6 个；一个全局 I 群）：
    τ dE_g/dt = -E_g + f( w_ee·E_g + Σ_h w_edge[g,h]·E_h − w_ei·I + drive_g )
    τ dI/dt   = -I   + f( w_ie·Σ_g E_g )

    w_ee    群内自兴奋（维持活动）
    w_edge  群间（任务写入，这是"可编程的边"）
    w_ei/w_ie  兴奋-抑制回路（保证不爆炸、保证会停）

收敛判据：max|E(t+1) − E(t)| < 1e-3 → 停
读出：E[target] > 0.5 → 可达
"""
from __future__ import annotations

import itertools
import random
import sys

import numpy as np

G = 6
TAU = 1.0
DT = 0.1
A = 4.0
THETA = 1.0


def sig(x):
    return 1.0 / (1.0 + np.exp(-A * (x - THETA))) - 1.0 / (1.0 + np.exp(A * THETA))


class L2:
    def __init__(self, w_ee=1.5, w_ei=2.5, w_ie=2.5, w_edge=1.2):
        self.w_ee, self.w_ei, self.w_ie, self.w_edge = w_ee, w_ei, w_ie, w_edge
        self.edge = np.zeros((G, G))

    def set_edges(self, pairs):
        self.edge[:] = 0.0
        for a, b in pairs:
            self.edge[a, b] = self.edge[b, a] = 1.0

    def run(self, src, drive=2.0, max_iter=40, tol=1e-3):
        E = np.zeros(G)
        I = 0.0
        d = np.zeros(G)
        d[src] = drive
        hist = [0]
        for it in range(1, max_iter + 1):
            inp = self.w_ee * E + self.w_edge * (self.edge @ E) - self.w_ei * I + d
            E_new = E + DT / TAU * (-E + sig(inp))
            I = I + DT / TAU * (-I + sig(self.w_ie * E_new.sum()))
            delta = np.abs(E_new - E).max()
            E = E_new
            hist.append(delta)
            if delta < tol:
                return E, it, True
        return E, max_iter, False

    def answer(self, src, dst, **kw):
        E, it, conv = self.run(src, **kw)
        return int(E[dst] > 0.5), it, conv, E


def gen(rng):
    if rng.random() < 0.5:
        a, b, c = rng.sample(range(G), 3)
        return [(a, b), (b, c)], a, c, 1
    a, b, c, d = rng.sample(range(G), 4)
    return [(a, b), (c, d)], a, d, 0


def eval_task(l2, n=500, seed=10_000, **kw):
    rng = random.Random(seed)
    hits, iters, convs = 0, [], 0
    for _ in range(n):
        pairs, s, t, label = gen(rng)
        l2.set_edges(pairs)
        pred, it, conv, _ = l2.answer(s, t, **kw)
        hits += (pred == label)
        iters.append(it)
        convs += conv
    return hits / n, float(np.mean(iters)), convs / n


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 74)
    print("P3：Wilson-Cowan 实现的 L2（6 个 E 群 + 1 个全局 I 群）")
    print("=" * 74)
    print(f"sigmoid: a={A} θ={THETA}   dt={DT} τ={TAU}")

    # ---- 1) 参数扫描：找"单点能维持、但不扩散到无关群"的工作点
    print(f"\n[1] 参数扫描（激励 1 个群，看有几个群被点亮 / 是否收敛）")
    print(f"{'w_ee':>6}{'w_ei':>7}{'w_ie':>7}{'w_edge':>8}{'点亮群数':>9}{'迭代':>7}{'收敛':>6}")
    print("-" * 74)
    good = []
    for w_ee, w_ei, w_ie, w_edge in itertools.product(
            [0.8, 1.5, 2.5], [1.5, 2.5, 3.5], [1.5, 2.5], [0.8, 1.2]):
        l2 = L2(w_ee, w_ei, w_ie, w_edge)
        l2.set_edges([])                       # 无边，只看单点维持
        E, it, conv = l2.run(0, drive=2.0)
        lit = int((E > 0.5).sum())
        tag = "✅" if (lit == 1 and conv) else ""
        print(f"{w_ee:>6.1f}{w_ei:>7.1f}{w_ie:>7.1f}{w_edge:>8.1f}{lit:>9}{it:>7}"
              f"{str(conv):>6}  {tag}")
        if lit == 1 and conv:
            good.append((w_ee, w_ei, w_ie, w_edge))

    if not good:
        print("\n未找到「单点维持」的工作点。")
        return

    # ---- 2) 用第一个工作点跑可达性
    print(f"\n[2] 可达性任务（用工作点 {good[0]}）")
    l2 = L2(*good[0])
    for n in (200, 2000):
        acc, it, cv = eval_task(l2, n=n)
        print(f"  n={n:<5} 准确率 {acc:.4f}   平均迭代 {it:.2f}   收敛率 {cv:.3f}")

    # ---- 3) 对照：断开时是否会误判为可达
    print(f"\n[3] 分类别准确率")
    rng = random.Random(30_000)
    tpc = {0: [0, 0], 1: [0, 0]}
    for _ in range(1000):
        pairs, s, t, label = gen(rng)
        l2.set_edges(pairs)
        pred, _, _, _ = l2.answer(s, t)
        tpc[label][1] += 1
        if pred == label:
            tpc[label][0] += 1
    print(f"  连通样本 {tpc[1][0]/tpc[1][1]:.4f}   断开样本 {tpc[0][0]/tpc[0][1]:.4f}")

    print("\n" + "=" * 74)
    print("对照：算法版 1.0000（2.44 迭代）/ 线性版 0.495")
    print("=" * 74)


if __name__ == "__main__":
    main()
