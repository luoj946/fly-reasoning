"""P7：传播深度上限（与子任务的"节点数上限"互补）

问的问题不一样：
    子任务 A：节点数从 6 扩到 100，还能不能判断（**宽度**）
    本任务：一条链能传多长，抑制在几跳后把信号压死（**深度**）

这正是 §13.5 那个 24 倍代价的另一面：
    如果 w_ei 小到能传 5 跳，收敛就慢；
    如果想收敛快（w_ei 大），链就传不长。
深度和速度之间的取舍，很可能就是这个 L2 的根本限制。

设计：
    G=6 固定，链长 L ∈ {2,3,4,5,6}（L=6 时用满全部节点）
    w_ei ∈ {0.3, 0.5, 0.8, 1.0, 1.2}
    判据：链头点亮后，链尾是否被点亮
"""
from __future__ import annotations

import itertools
import sys

import numpy as np

G = 6
TAU, DT, A, THETA = 1.0, 0.1, 4.0, 1.0


def sig(x):
    return 1.0 / (1.0 + np.exp(-A * (x - THETA))) - 1.0 / (1.0 + np.exp(A * THETA))


def diffuse_chain(L, w_ee, w_ei, w_ie, w_edge, drive=2.0, max_iter=120, tol=1e-3):
    """链 0-1-2-...-(L-1)，从 0 激发，看 L-1 是否点亮。"""
    edge = np.zeros((G, G))
    for i in range(L - 1):
        edge[i, i + 1] = edge[i + 1, i] = 1.0
    E, I = np.zeros(G), 0.0
    d = np.zeros(G)
    d[0] = drive
    for it in range(1, max_iter + 1):
        inp = w_ee * E + w_edge * (edge @ E) - w_ei * I + d
        En = E + DT / TAU * (-E + sig(inp))
        I = I + DT / TAU * (-I + sig(w_ie * En.sum()))
        delta = np.abs(En - E).max()
        E = En
        if delta < tol:
            return float(E[L - 1]), it, True
    return float(E[L - 1]), max_iter, False


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 76)
    print("P7：传播深度上限（G=6，链长 2–6）")
    print("=" * 76)
    print("表内数值 = 链尾 E 值（>0.5 视为传到）  括号内 = 迭代数")
    print()

    w_ee, w_ie, w_edge = 0.8, 1.5, 2.0
    Ls = [2, 3, 4, 5, 6]

    header = f"{'w_ei':>6}" + "".join(f"{'L='+str(L):>16}" for L in Ls)
    print(header)
    print("-" * 76)

    reach = {}
    for w_ei in [0.3, 0.5, 0.8, 1.0, 1.2]:
        row = f"{w_ei:>6.1f}"
        reached = []
        for L in Ls:
            v, it, conv = diffuse_chain(L, w_ee, w_ei, w_ie, w_edge)
            mark = "✓" if v > 0.5 else "✗"
            row += f"{mark+f'{v:.2f}({it})':>16}"
            if v > 0.5:
                reached.append(L)
        print(row)
        reach[w_ei] = max(reached) if reached else 0

    print("\n" + "=" * 76)
    print("能传播到的最长链：")
    for k, v in reach.items():
        print(f"  w_ei={k:.1f}  →  最长链长 {v}")
    print("\n判读：w_ei 越大，能传的链越短 —— 这就是深度与收敛速度的取舍")
    print("=" * 76)


if __name__ == "__main__":
    main()
