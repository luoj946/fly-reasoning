"""P8：全局抑制 vs 局部抑制 vs 两者并存

问题：L2 的最小结构是什么？全局抑制是必需品吗？

三种结构（其余完全相同）：
    global  1 个抑制单元，接收所有兴奋群的总和        ← 已测，1.0000 / 5.85τ
    local   每群 1 个抑制单元，只接收本群              ← 本次新增
    both    两者并存

预测（可证伪）：
    局部抑制是"逐点衰减"，信号每跳都被自己那群的抑制压一次
    → 深度上限应当**浅于**全局抑制（全局是总量控制，不针对具体某一跳）
    → 若局部抑制深度反而更深，说明全局抑制在拖后腿

判据：
    准确率（连通/断开分开报）+ 最长可传链长 + 收敛步数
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
    def __init__(self, mode="global", w_ee=0.8, w_ei=0.8, w_ie=1.5, w_edge=2.0):
        assert mode in ("global", "local", "both")
        self.mode = mode
        self.w_ee, self.w_ei, self.w_ie, self.w_edge = w_ee, w_ei, w_ie, w_edge

    def run(self, edge, src, dst, drive=2.0, max_iter=120, tol=1e-3):
        E = np.zeros(G)
        I_loc = np.zeros(G)                 # 每群自己的抑制
        I_glob = 0.0                        # 全局抑制
        d = np.zeros(G)
        d[src] = drive

        for it in range(1, max_iter + 1):
            inh = np.zeros(G)
            if self.mode in ("local", "both"):
                inh += self.w_ei * I_loc
            if self.mode in ("global", "both"):
                inh += self.w_ei * I_glob

            inp = self.w_ee * E + self.w_edge * (edge @ E) - inh + d
            En = E + DT / TAU * (-E + sig(inp))

            if self.mode in ("local", "both"):
                I_loc = I_loc + DT / TAU * (-I_loc + sig(self.w_ie * En))
            if self.mode in ("global", "both"):
                I_glob = I_glob + DT / TAU * (-I_glob + sig(self.w_ie * En.sum()))

            delta = np.abs(En - E).max()
            E = En
            if delta < tol:
                return int(E[dst] > 0.5), it, True, E
        return int(E[dst] > 0.5), max_iter, False, E


def gen(rng, L=2, extra_edge=None):
    """连通：链 nodes[0]..nodes[L-1]（距离 L-1），问两端 → 1
       断开：两条独立边（跨分量），问 nodes[0] 与 nodes[3] → 0

    修正记录（v0.7.1）：旧版把「断开」也写成一条 L+1 长的链，
    实际是可连通的，但标成 0 → 标签错误，导致断开类准确率恒为 0。
    """
    edge = np.zeros((G, G))
    if rng.random() < 0.5:
        nodes = rng.sample(range(G), L)
        for i in range(L - 1):
            edge[nodes[i], nodes[i + 1]] = edge[nodes[i + 1], nodes[i]] = 1.0
        return edge, nodes[0], nodes[-1], 1
    # 断开：两条互不相连的边
    nodes = rng.sample(range(G), 4)
    edge[nodes[0], nodes[1]] = edge[nodes[1], nodes[0]] = 1.0
    edge[nodes[2], nodes[3]] = edge[nodes[3], nodes[2]] = 1.0
    return edge, nodes[0], nodes[3], 0


def eval_acc(l2, n=300, seed=10_000, L=2):
    rng = random.Random(seed)
    tp = {0: [0, 0], 1: [0, 0]}
    its = []
    for _ in range(n):
        edge, s, t, label = gen(rng, L)
        pred, it, conv, _ = l2.run(edge, s, t)
        its.append(it)
        tp[label][1] += 1
        if pred == label:
            tp[label][0] += 1
    a1 = tp[1][0] / tp[1][1]
    a0 = tp[0][0] / tp[0][1]
    return a1, a0, (a1 + a0) / 2, float(np.mean(its))


def max_depth(mode, w_ei, w_edge, w_ee=0.8, w_ie=1.5):
    """链长 L，问首尾，返回能传到的最大 L。

    ⚠️ 已知缺陷（见 CHANGELOG v0.9.0）：本模块 G 硬编码为 6，
       循环 range(2, G+1) → L 最多到 6，链最多 5 跳。
       因此本函数输出的「最长链」是**被 G 封顶的假值**，不能用来比较
       global 与 local 的深度差异（两者都会顶到 6）。

    深度结论请以 src/build/p11_local_scale.py 为准（G 可扩到 20+）：
      实测 局部抑制 L=18 仍 1.0000（未触机制上限），
           全局抑制 L=3~4 断崖 → 局部深 4–6 倍。
    """
    l2 = L2(mode, w_ee, w_ei, w_ie, w_edge)
    best = 1
    for L in range(2, G + 1):
        edge = np.zeros((G, G))
        for i in range(L - 1):
            edge[i, i + 1] = edge[i + 1, i] = 1.0
        pred, _, _, E = l2.run(edge, 0, L - 1)
        if pred == 1:
            best = L
        else:
            break
    return best


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 84)
    print("P8：全局抑制 vs 局部抑制 vs 并存")
    print("=" * 84)
    print("固定 w_ee=0.8  w_ie=1.5   扫 w_ei × w_edge；任务 = 可达性（L=2）")
    print()

    for mode in ("global", "local", "both"):
        print(f"\n── mode = {mode} " + "─" * 60)
        print(f"{'w_ei':>6}{'w_edge':>8}{'连通':>8}{'断开':>8}{'均值':>8}{'迭代':>8}{'最长链':>8}  判定")
        print("-" * 84)
        best = None
        for w_ei, w_edge in itertools.product([0.4, 0.8, 1.2, 1.8],
                                              [1.5, 2.0, 3.0, 4.0]):
            l2 = L2(mode, 0.8, w_ei, 1.5, w_edge)
            a1, a0, am, it = eval_acc(l2)
            md = max_depth(mode, w_ei, w_edge)
            ok = "✅" if am >= 0.95 else ""
            print(f"{w_ei:>6.1f}{w_edge:>8.1f}{a1:>8.3f}{a0:>8.3f}{am:>8.3f}{it:>8.1f}{md:>8}  {ok}")
            if ok and (best is None or (md, -it) > (best[2], -best[3])):
                best = (w_ei, w_edge, md, it)
        if best:
            print(f"  最佳：w_ei={best[0]}  w_edge={best[1]}  "
                  f"最长链={best[2]}  迭代={best[3]:.1f}")
        else:
            print("  该结构下没有 ≥0.95 的组合")

    print("\n" + "=" * 84)
    print("判读：")
    print("  局部抑制若最长链 < 全局抑制  → 全局抑制在深度上是必要的")
    print("  局部抑制若最长链 ≥ 全局抑制  → 全局抑制可以省掉，L2 能更接近皮层结构")
    print("=" * 84)


if __name__ == "__main__":
    main()
