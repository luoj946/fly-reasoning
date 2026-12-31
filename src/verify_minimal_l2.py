"""验证 docs/MINIMAL_L2.md §7 的伪代码是否真的能跑出 1.0000

规格书如果自己跑不通，就是废纸。这个脚本存在的唯一目的就是排除这种情况。

直接抄 §7 的 reachable()，一个字不改，只加任务生成和统计。
"""
from __future__ import annotations

import random
import sys

import numpy as np

# ===== 以下到 reachable() 结束，与 MINIMAL_L2.md §7 完全一致 =====
G = 6
TAU, DT, A_S, THETA = 1.0, 0.1, 4.0, 1.0
W_EE, W_EI, W_IE, W_EDGE = 0.8, 1.2, 1.5, 2.0

def f(x):
    return 1/(1+np.exp(-A_S*(x-THETA))) - 1/(1+np.exp(A_S*THETA))

def reachable(edges, src, dst, drive=2.0, max_iter=120, tol=1e-3):
    """edges: [(a,b), ...]  src/dst: 群索引。返回 src 能否传到 dst。"""
    A = np.zeros((G, G))
    for a, b in edges:
        A[a, b] = A[b, a] = 1.0

    E, I = np.zeros(G), np.zeros(G)
    d = np.zeros(G); d[src] = drive

    for _ in range(max_iter):
        inp = W_EE*E + W_EDGE*(A @ E) - W_EI*I + d
        E_new = E + DT/TAU * (-E + f(inp))
        I = I + DT/TAU * (-I + f(W_IE * E_new))   # 局部：逐群
        done = np.abs(E_new - E).max() < tol
        E = E_new
        if done:
            break

    return bool(E[dst] > 0.5)
# ===== 规格书代码到此结束 =====


def gen(rng, L=2):
    """连通：一条链；断开：两条互不相连的边（问跨分量）。"""
    if rng.random() < 0.5:
        nodes = rng.sample(range(G), L)
        edges = [(nodes[i], nodes[i+1]) for i in range(L-1)]
        return edges, nodes[0], nodes[-1], 1
    nodes = rng.sample(range(G), 4)
    edges = [(nodes[0], nodes[1]), (nodes[2], nodes[3])]
    return edges, nodes[0], nodes[3], 0


def bfs(edges, src, dst):
    """独立真值：BFS 验证，不用模型。"""
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen, stack = {src}, [src]
    while stack:
        n = stack.pop()
        if n == dst:
            return True
        for m in adj.get(n, []):
            if m not in seen:
                seen.add(m)
                stack.append(m)
    return False


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 70)
    print("验证 docs/MINIMAL_L2.md §7 的伪代码")
    print("=" * 70)

    rng = random.Random(4242)
    n = 300
    tp = {0: [0, 0], 1: [0, 0]}
    label_mismatch = 0
    mismatches = []

    for _ in range(n):
        edges, s, t, label = gen(rng)
        truth = bfs(edges, s, t)
        if truth != bool(label):
            label_mismatch += 1          # 生成器自检：标签必须等于 BFS 真值
        pred = reachable(edges, s, t)
        tp[label][1] += 1
        if pred == bool(label):
            tp[label][0] += 1
        else:
            if len(mismatches) < 5:
                mismatches.append((edges, s, t, label, pred))

    a1 = tp[1][0] / tp[1][1]
    a0 = tp[0][0] / tp[0][1]
    print(f"连通类准确率  {a1:.4f}  ({tp[1][0]}/{tp[1][1]})")
    print(f"断开类准确率  {a0:.4f}  ({tp[0][0]}/{tp[0][1]})")
    print(f"总准确率      {(a1+a0)/2:.4f}")
    print(f"生成器标签错  {label_mismatch}/{n}   ← 必须为 0")

    if mismatches:
        print("\n前 5 个错例：")
        for e, s, t, lb, pd in mismatches:
            print(f"  edges={e} src={s} dst={t} 真值={lb} 预测={int(pd)}")

    ok = (a1 >= 0.99 and a0 >= 0.99 and label_mismatch == 0)
    print("\n" + ("✅ 规格书代码可用" if ok else "❌ 规格书与实测不符"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
