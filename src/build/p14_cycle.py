"""P14：循环图上的中继相还在吗？（P13 结论的唯一未验证前提）

P13 的 r ≡ 1 建立在「链状无环图、内部入度恒 2」上。真实皮层是循环的、入度不固定。
本实验把拓扑逐步换成循环结构，看中继相是否幸存。

四种拓扑（同一模型、同一参数）：
    A  chain    无环链（baseline，复现 P13）
    B  cycle    链 + 末端回指起点的反馈边（形成大环）
    C  mesh     每个内部节点额外接收 k 个上游（入度 k+1）
    D  random   随机有向图，边密度 p

三个失败模式要分开看（不能混成"准确率掉了"）：
    ① 衰减      r < 1，跳数越远 E 越小     → 中继相被破坏
    ② 自激      全图点亮，pred 恒 1        → 反馈导致失控
    ③ 崩溃      全图沉默，pred 恒 0        → 抑制累积过度
"""
from __future__ import annotations

import sys

import numpy as np

TAU, DT, A_S, THETA = 1.0, 0.1, 4.0, 1.0
W_EE, W_EI, W_IE, W_EDGE = 0.8, 1.2, 1.5, 2.0

G = 40


def f(x):
    return 1.0 / (1.0 + np.exp(-A_S * (x - THETA))) - 1.0 / (1.0 + np.exp(A_S * THETA))


def run(edge, src, dst, max_iter=2000, tol=1e-3, w_edge=W_EDGE):
    """局部抑制版。返回 (是否点亮, 迭代, t50, 最终E, 收敛, ptp)。"""
    E = np.zeros(G)
    I = np.zeros(G)
    d = np.zeros(G)
    d[src] = 2.0
    t50 = None
    hist_min, hist_max = 0.0, 0.0
    for it in range(1, max_iter + 1):
        inp = W_EE * E + w_edge * (edge @ E) - W_EI * I + d
        En = E + DT / TAU * (-E + f(inp))
        I = I + DT / TAU * (-I + f(W_IE * En))
        if t50 is None and En[dst] > 0.5:
            t50 = it
        delta = np.abs(En - E).max()
        E = En
        if it > max_iter - 200:
            hist_min = min(hist_min, E[dst])
            hist_max = max(hist_max, E[dst])
        if delta < tol:
            return bool(E[dst] > 0.5), it, t50, E, True, hist_max - hist_min
    return bool(E[dst] > 0.5), max_iter, t50, E, False, hist_max - hist_min


# ── 四种拓扑 ──────────────────────────────────────────────
def topo_chain(L):
    e = np.zeros((G, G))
    for i in range(L - 1):
        e[i, i + 1] = e[i + 1, i] = 1.0
    return e


def topo_cycle(L):
    e = topo_chain(L)
    e[L - 1, 0] = e[0, L - 1] = 1.0      # 末端回指起点，形成大环
    return e


def topo_mesh(L, k):
    """每节点额外连到前面 k 个邻居（入度变 k+1）。"""
    e = topo_chain(L)
    for i in range(L):
        for j in range(1, k + 1):
            t = i - j
            if t >= 0:
                e[i, t] = e[t, i] = 1.0
            t = i + j
            if t < L:
                e[i, t] = e[t, i] = 1.0
    return e


def topo_random(n, p, rng):
    e = np.zeros((G, G))
    for i in range(n):
        for j in range(n):
            if i != j and rng.random() < p:
                e[i, j] = e[j, i] = 1.0
    return e


def fit_r(E, L, trim=3):
    """只在平台内部拟合（k=trim..L-trim），端点边界层必须剔掉。"""
    idx = np.arange(trim, max(trim + 3, L - trim))
    vals = E[idx]
    if len(vals) < 3 or vals[0] <= 1e-9:
        return float("nan")
    # log-linear 斜率 → r = exp(slope)
    slope = np.polyfit(idx, np.log(np.clip(vals, 1e-9, None)), 1)[0]
    return float(np.exp(slope))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 100)
    print("P14：循环图上的中继相还在吗？")
    print("=" * 100)
    print(f"参数 w_ee={W_EE} w_ei={W_EI} w_ie={W_IE} w_edge={W_EDGE}  G={G}")
    print("失败模式分开判：① 衰减 r<1  ② 自激 pred恒1  ③ 崩溃 pred恒0")
    print()

    # ── A/B：链 vs 环 ──────────────────────────────────────
    print("─" * 100)
    print("[A/B] 无环链 vs 加大环（末端回指起点）")
    print(f"{'拓扑':>8}{'L':>5}{'连通':>8}{'t50':>7}{'E[dst]':>9}{'r(平台)':>10}{'点亮数':>8}{'收敛':>6}{'ptp':>8}  判定")
    print("-" * 100)

    for name, fn in (("chain", topo_chain), ("cycle", topo_cycle)):
        for L in (10, 15, 20, 25, 30):
            mi = max(2000, 60 * L)
            e = fn(L)
            ok, it, t50, E, conv, ptp = run(e, 0, L - 1, max_iter=mi)
            r = fit_r(E, L)
            n_on = int((E > 0.5).sum())
            verdict = "中继相" if (ok and r > 0.999) else ("衰减" if not ok else "r<1")
            if n_on > L + 2:
                verdict = "⚠自激"
            print(f"{name:>8}{L:>5}{1.0 if ok else 0.0:>8.2f}{(t50 or -1):>7}"
                  f"{E[L-1]:>9.4f}{r:>10.6f}{n_on:>8}{'是' if conv else '否':>6}{ptp:>8.3f}  {verdict}")

    # ── C：高入度网格 ─────────────────────────────────────
    print()
    print("─" * 100)
    print("[C] 高入度网格（每节点额外连 k 个邻居，入度 = k+1）")
    print(f"{'k':>4}{'L':>5}{'连通':>8}{'t50':>7}{'E[dst]':>9}{'r(平台)':>10}{'点亮数':>8}{'收敛':>6}  判定")
    print("-" * 100)
    for k in (1, 2, 3, 5):
        L = 20
        mi = max(2000, 60 * L)
        e = topo_mesh(L, k)
        ok, it, t50, E, conv, ptp = run(e, 0, L - 1, max_iter=mi)
        r = fit_r(E, L)
        n_on = int((E > 0.5).sum())
        verdict = "中继相" if (ok and r > 0.999) else ("衰减" if not ok else "r<1")
        if n_on > L + 2:
            verdict = "⚠自激"
        print(f"{k:>4}{L:>5}{1.0 if ok else 0.0:>8.2f}{(t50 or -1):>7}"
              f"{E[L-1]:>9.4f}{r:>10.6f}{n_on:>8}{'是' if conv else '否':>6}  {verdict}")

    # ── D：随机图 ─────────────────────────────────────────
    print()
    print("─" * 100)
    print("[D] 随机图（n=30 节点，边密度 p；问 0→29 是否可达，用 BFS 定真值）")
    print(f"{'p':>6}{'平均度':>8}{'边数':>7}{'预测':>7}{'BFS':>6}{'t50':>7}{'E[dst]':>9}{'点亮数':>8}{'收敛':>6}  判定")
    print("-" * 100)
    for p in (0.05, 0.10, 0.20, 0.30):
        rng = np.random.default_rng(7)
        e = topo_random(30, p, rng)
        # BFS 真值
        adj = [[j for j in range(30) if e[i, j] > 0] for i in range(30)]
        seen, stack = {0}, [0]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        truth = 29 in seen
        ok, it, t50, E, conv, ptp = run(e, 0, 29, max_iter=3000)
        n_on = int((E > 0.5).sum())
        ne = int(e.sum() / 2)
        deg = 2 * ne / 30
        flag = "对" if ok == truth else "错"
        verdict = f"{flag} / {'收敛' if conv else '振荡'}"
        print(f"{p:>6.2f}{deg:>8.1f}{ne:>7}{'可达' if ok else '不可达':>7}"
              f"{'可达' if truth else '不可达':>6}{(t50 or -1):>7}{E[29]:>9.4f}{n_on:>8}"
              f"{'是' if conv else '否':>6}  {verdict}")

    print()
    print("=" * 100)
    print("判读：")
    print("  若 chain 与 cycle 的 r 都 ≈1 且不自激 → 中继相对单个反馈环免疫，P13 可外推")
    print("  若 cycle 出现自激 → 反馈会累积，需要门控（对应红线 R4）")
    print("  若 mesh/random 出现衰减 → 入度增加带来抑制累积，中继相有拓扑条件")
    print("=" * 100)


if __name__ == "__main__":
    main()
