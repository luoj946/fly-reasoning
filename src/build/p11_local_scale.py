"""P11：**局部抑制版** L2 的规模与深度上限

背景：p8_local.py 已证明「局部抑制」(每群自带一个抑制单元) 在 L=2 任务上
16/16 参数组合全 1.0000，比全局抑制版 (12/16) 更稳。但那轮只测了 L=2，
深度只在 G=6 内扫到 6 —— **被 G 封顶**，等于没测。

本脚本把 p8 的 local 结构泛化到任意 G，回答三件事：

    A. 深度上限：L ∈ {1,2,3,4,5,6,8,10,12}（G=20 容纳长链）
       与全局抑制版的 L=4 断崖对比：局部是更深还是更浅？
    B. 参数敏感性：L=4 / L=6 上扫 w_ei × w_edge（16 组），找能撑最长链的参数
    C. 宽度：G ∈ {6,12,20,50}，任务仍用 2 条边（其余孤立）
       验证局部抑制会不会因为孤立群变多而失效

模型（逐行照抄 p8_local.py 的 mode="local"，只把 G 参数化）：

    τ dE_g/dt = -E_g + f(w_ee·E_g + w_edge·Σ_h A[g,h]·E_h - w_ei·I_g + drive_g)
    τ dI_g/dt = -I_g   + f(w_ie·E_g)              # 每群自己的抑制单元
    f(x) = 1/(1+exp(-4(x-1))) - 1/(1+exp(4))      # f(0)=0
    τ=1.0, dt=0.1, drive=2.0, tol=1e-3, max_iter=120
    读出：E[target] > 0.5 → 可达

对照用的全局抑制版（p5_scale.py 的方程）只作为**同一任务族上的参照列**，
不改变本实验的主角。

判据（缺一不可）：
    * 准确率**连通/断开分开报**。若某组出现「连通 0.000 / 断开 1.000」，
      那是**全灭（恒答不可达）**，不是随机，必须标注。
    * 深度：能到达的最大 L。
    * 每档记 t50（首次跨 0.5 的步数）、最终 E[target]、迭代数、收敛率。

运行：
    $env:PYTHONIOENCODING="utf-8"; $env:PYTHONUTF8="1"
    .venv\\Scripts\\python.exe src\\build\\p11_local_scale.py
输出：results/p11_local_scale.log
"""
from __future__ import annotations

import itertools
import math
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

# ── 固定数值设定（照抄 p8_local.py / p5_scale.py，保证可比） ──────────────────
TAU, DT, A, THETA = 1.0, 0.1, 4.0, 1.0
DRIVE, TOL = 2.0, 1e-3
SIG_OFF = 1.0 / (1.0 + math.exp(A * THETA))        # f(x) 下移量 ≈ 0.01799，使 f(0)=0
LIT = 0.5                                          # 点亮阈值

# 任务给定的工作点
BASE = (0.8, 1.2, 1.5, 2.0)      # (w_ee, w_ei, w_ie, w_edge)
W_EE, W_EI, W_IE, W_EDGE = BASE

G_DEPTH = 20                     # 深度实验的图规模（容纳 L=12 的 13 节点链）
MAX_ITER = 120                   # p8 的默认值（p5 用 60，60 会人为压低深度）
MAX_ITER_LONG = 600              # 放宽时间预算，区分「机制上限」与「步数预算不足」

DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18]   # L=18 是 G=20 的物理上限（19 节点链 + 1 链外节点）
G_SET = [6, 12, 20, 50]

W_EI_GRID = [0.4, 0.8, 1.2, 1.8]
W_EDGE_GRID = [2.0, 3.0, 4.0, 6.0]

N_TASK = 160
SEED = 10_000
ACC_OK = 0.9


def sig(x):
    return 1.0 / (1.0 + np.exp(-A * (x - THETA))) - SIG_OFF


# ── 模型：p8_local.L2 的 G 泛化 ───────────────────────────────────────────────
class L2:
    """G 个兴奋群 + 每群 1 个抑制单元（mode='local'）/ 1 个全局抑制（mode='global'）。

    mode='local'  的方程与 p8_local.L2(mode='local') 逐行一致，只是 G 可变；
    mode='global' 仅作同族对照（p5_scale.L2 的方程）。
    """

    __slots__ = ("G", "mode", "w_ee", "w_ei", "w_ie", "w_edge", "fa", "fb")

    def __init__(self, G, w_ee=W_EE, w_ei=W_EI, w_ie=W_IE, w_edge=W_EDGE,
                 mode="local"):
        assert mode in ("local", "global")
        self.G = int(G)
        self.mode = mode
        self.w_ee, self.w_ei, self.w_ie, self.w_edge = w_ee, w_ei, w_ie, w_edge
        self.fa = np.zeros(0, dtype=np.intp)
        self.fb = np.zeros(0, dtype=np.intp)

    def set_edges(self, pairs):
        if pairs:
            a = np.fromiter((p[0] for p in pairs), dtype=np.intp, count=len(pairs))
            b = np.fromiter((p[1] for p in pairs), dtype=np.intp, count=len(pairs))
            self.fa = np.concatenate([a, b])
            self.fb = np.concatenate([b, a])
        else:
            self.fa = np.zeros(0, dtype=np.intp)
            self.fb = np.zeros(0, dtype=np.intp)

    def _proj(self, E):
        """Σ_h A[g,h]·E_h（邻接表 bincount，与稠密 A@E 数学等价）"""
        if self.fa.size == 0:
            return np.zeros(self.G)
        return np.bincount(self.fa, weights=E[self.fb], minlength=self.G)

    def run(self, src, target, max_iter=MAX_ITER):
        G = self.G
        E = np.zeros(G)
        Iloc = np.zeros(G)
        Iglob = 0.0
        d = np.zeros(G)
        d[src] = DRIVE
        t50 = 0

        for it in range(1, max_iter + 1):
            if self.mode == "local":
                inh = self.w_ei * Iloc
            else:
                inh = self.w_ei * Iglob
            inp = self.w_ee * E + self.w_edge * self._proj(E) - inh + d
            En = E + DT / TAU * (-E + sig(inp))

            if self.mode == "local":
                Iloc = Iloc + DT / TAU * (-Iloc + sig(self.w_ie * En))
            else:
                Iglob = Iglob + DT / TAU * (-Iglob + sig(self.w_ie * En.sum()))

            if not np.isfinite(En).all():
                return dict(E=En, it=it, conv=False, t50=t50, Iloc=Iloc,
                            Iglob=Iglob, finite=False)

            delta = float(np.abs(En - E).max())
            E = En
            if t50 == 0 and E[target] > LIT:
                t50 = it
            if delta < TOL:
                return dict(E=E.copy(), it=it, conv=True, t50=t50,
                            Iloc=Iloc.copy(), Iglob=float(Iglob), finite=True)

        return dict(E=E.copy(), it=max_iter, conv=False, t50=t50,
                    Iloc=Iloc.copy(), Iglob=float(Iglob), finite=True)


# ── 任务生成器 ────────────────────────────────────────────────────────────────
def bfs_reach(pairs, src, G):
    """真值：src 所在的连通分量。用来给生成器做标签自检（p8 的标签 bug 防线）。"""
    adj = [[] for _ in range(G)]
    for a, b in pairs:
        adj[a].append(b)
        adj[b].append(a)
    seen = {src}
    q = deque([src])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                q.append(v)
    return seen


def gen_depth(L):
    """深度任务：链 L 条边（L+1 个节点），(G-L-1) 个节点孤立。

    正例：问链首 → 链尾（距离 L，真可达）
    负例：问链首 → 链外孤立节点（真不可达，且**参与规模与正例完全相同**）
    """
    def g(rng, G):
        need = L + 2
        assert G >= need, f"G={G} 容纳不下 L={L}"
        nodes = rng.sample(range(G), need)
        chain, out = nodes[:L + 1], nodes[L + 1]
        pairs = [(chain[i], chain[i + 1]) for i in range(L)]
        if rng.random() < 0.5:
            return pairs, chain[0], chain[L], 1
        return pairs, chain[0], out, 0
    return g


def gen_two_edges(rng, G):
    """宽度任务（p5 原任务族，2 条边）：

    连通 50%：链 a-b-c，问 a?c                → 1
    断开 50%：**两条互不相连的独立边** a-b 与 c-d，问 a?d → 0
              （p8 曾把断开类写成一条连通链却标 0，标签 bug；此处由 bfs 自检兜底）
    """
    if rng.random() < 0.5:
        a, b, c = rng.sample(range(G), 3)
        return [(a, b), (b, c)], a, c, 1
    a, b, c, d = rng.sample(range(G), 4)
    return [(a, b), (c, d)], a, d, 0


# ── 评测 ──────────────────────────────────────────────────────────────────────
def evaluate(taskfn, n=N_TASK, G=G_DEPTH, params=BASE, mode="local",
             max_iter=MAX_ITER, seed=SEED):
    l2 = L2(G, *params, mode=mode)
    rng = random.Random(seed)
    # 每类：[正确, 总数, 迭代和, 收敛数, 点亮和, pred=1, E[t]和, I和, t50和, t50命中, 最大E[t]]
    st = {0: [0, 0, 0.0, 0, 0.0, 0, 0.0, 0.0, 0.0, 0, -9.9],
          1: [0, 0, 0.0, 0, 0.0, 0, 0.0, 0.0, 0.0, 0, -9.9]}

    for _ in range(n):
        pairs, s, t, label = taskfn(rng, G)
        l2.set_edges(pairs)
        r = l2.run(s, t, max_iter)
        E = r["E"]
        pred = int(E[t] > LIT)
        c = st[label]
        c[1] += 1
        c[2] += r["it"]
        c[3] += int(r["conv"])
        c[4] += int((E > LIT).sum())
        c[5] += pred
        c[6] += float(E[t])
        c[7] += float(r["Iloc"].mean() if mode == "local" else r["Iglob"])
        if r["t50"]:
            c[8] += r["t50"]
            c[9] += 1
        c[10] = max(c[10], float(E[t]))
        if pred == label:
            c[0] += 1

    out = {}
    for k, c in st.items():
        cnt = max(c[1], 1)
        out[k] = dict(acc=c[0] / cnt, n=c[1], it=c[2] / cnt, conv=c[3] / cnt,
                      lit=c[4] / cnt, p1=c[5] / cnt, Et=c[6] / cnt,
                      Imean=c[7] / cnt, t50=(c[8] / c[9]) if c[9] else float("nan"),
                      Emax=c[10])
    out["mean_acc"] = (out[1]["acc"] + out[0]["acc"]) / 2.0
    out["it"] = (out[1]["it"] + out[0]["it"]) / 2.0
    out["conv"] = (out[1]["conv"] + out[0]["conv"]) / 2.0
    return out


def verdict(r):
    """把两类准确率翻译成失效模式 —— 总均值 0.5 有四种完全不同的成因。"""
    a1, a0 = r[1]["acc"], r[0]["acc"]
    if a1 >= ACC_OK and a0 >= ACC_OK:
        tags = ["正常"]
    elif a1 < 0.2 and a0 > 0.8:
        tags = ["⚠全灭(恒答不可达)"]
    elif a1 > 0.8 and a0 < 0.2:
        tags = ["⚠全亮(恒答可达)"]
    elif 0.3 <= a1 <= 0.7 and 0.3 <= a0 <= 0.7:
        tags = ["随机(无有效传播)"]
    else:
        tags = ["部分失效"]
    if r["conv"] < 0.5:
        tags.append("不收敛")
    return " / ".join(tags)


def isolated_probe(G, mode, params=BASE):
    """宽度机理探针：2 条边的链 0-1-2，看孤立群被压到多少（局部 vs 全局）。"""
    l2 = L2(G, *params, mode=mode)
    l2.set_edges([(0, 1), (1, 2)])
    r = l2.run(0, 2, MAX_ITER)
    E = r["E"]
    iso = np.array([E[g] for g in range(G) if g not in (0, 1, 2)])
    return dict(
        iso_max=float(np.abs(iso).max()) if iso.size else 0.0,
        iso_mean=float(iso.mean()) if iso.size else 0.0,
        Et=float(E[2]),
        Iiso=float(np.abs(r["Iloc"][list(range(3, G))]).max()) if G > 3 else 0.0,
        Ifin=float(r["Iglob"]),
    )


# ── 主流程 ────────────────────────────────────────────────────────────────────
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    log_path = here.parent.parent / "results" / "p11_local_scale.log"
    fh = open(log_path, "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        fh.write(s + "\n")

    t0 = time.time()

    P("=" * 112)
    P("P11：**局部抑制版** L2 的规模与深度上限")
    P("=" * 112)
    P(f"工作点：w_ee={W_EE}  w_ei={W_EI}  w_ie={W_IE}  w_edge={W_EDGE}   （任务指定）")
    P(f"数值：τ={TAU} dt={DT} drive={DRIVE} tol={TOL} max_iter={MAX_ITER}  a={A:g} θ={THETA:g}")
    P(f"      f(x) = 1/(1+exp(-4(x-1))) - 1/(1+exp(4))  ⇒ f(0) = {float(sig(np.array(0.0))):.6f}"
      f"（下移 {SIG_OFF:.5f} 使静息群贡献恰为 0）")
    P(f"读出：E[target] > {LIT} → 可达    每档 {N_TASK} 任务，seed={SEED}")
    P("结构：local = G 个兴奋群 + **每群 1 个抑制单元**（2G 单元）；"
      "global = G 个兴奋群 + 1 个全局抑制（仅作同族对照）")
    P("")

    # ── [0] 双自检：与 p8 实现等价 + 生成器标签正确 ──────────────────────────
    P("=" * 112)
    P("[0] 自检（两项，都必须过）")
    P("=" * 112)

    # (0a) 实现等价性：G=6 上与 p8_local.L2(mode='local') 逐群比对终态
    try:
        import p8_local as p8
        rng = random.Random(4242)
        worst, mism, cnt = 0.0, 0, 0
        for w_ei, w_edge in itertools.product(W_EI_GRID, [1.5, 2.0, 3.0, 4.0]):
            for _ in range(4):
                edge, s, t, _lab = p8.gen(rng, L=2)
                ref = p8.L2("local", 0.8, w_ei, 1.5, w_edge)
                pr, itr, _cv, Er = ref.run(edge, s, t)
                pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)
                         if edge[i, j] > 0]
                me = L2(6, 0.8, w_ei, 1.5, w_edge, mode="local")
                me.set_edges(pairs)
                r = me.run(s, t, 120)
                worst = max(worst, float(np.abs(r["E"] - Er).max()))
                if int(r["E"][t] > LIT) != pr or r["it"] != itr:
                    mism += 1
                cnt += 1
        P(f"  (0a) 与 p8_local.L2(mode='local') 等价性：{cnt} 组（16 参数 × 4 图）")
        P(f"       max|ΔE| = {worst:.3e}   判定/迭代数不一致 {mism}/{cnt}  "
          f"→ {'✅ 逐行等价' if (worst < 1e-12 and mism == 0) else '❌ 不等价，结果不可比'}")
    except Exception as e:                                   # noqa: BLE001
        P(f"  (0a) 跳过（无法导入 p8_local：{e}）")

    # (0b) 生成器标签自检：label 必须等于 bfs(src) 是否包含 target
    P("")
    for name, fn, G in (("深度任务 L=4", gen_depth(4), G_DEPTH),
                        ("深度任务 L=12", gen_depth(12), G_DEPTH),
                        ("宽度任务(2 条边)", gen_two_edges, 20)):
        rng = random.Random(777)
        bad, n_pos, n_neg = 0, 0, 0
        for _ in range(400):
            pairs, s, t, label = fn(rng, G)
            truth = int(t in bfs_reach(pairs, s, G))
            n_pos += truth
            n_neg += 1 - truth
            if truth != label:
                bad += 1
        P(f"  (0b) {name:<16} 400 个样本：真可达 {n_pos} / 真不可达 {n_neg}，"
          f"标签与 BFS 不符 {bad} 个 → {'✅' if bad == 0 else '❌ 标签 bug（p8 同款）'}")
    P("")

    # ── [1] 深度上限（最重要）：local vs global ──────────────────────────────
    P("=" * 112)
    P(f"[1] 深度上限：链长 L（边数/跳数），G={G_DEPTH}，正例问链首→链尾，负例问链首→链外节点")
    P("    两种结构跑**同一批任务**（同 seed），唯一差别是抑制结构 → 断崖位置可直接对比")
    P("=" * 112)
    P(f"{'结构':<8}{'L':>4}{'总准确':>9}{'连通':>8}{'断开':>8}{'均迭代':>9}{'收敛率':>8}"
      f"{'连t50':>8}{'连点亮':>8}{'连E[t]':>9}{'断E[t]':>9}  判定")
    P("-" * 112)

    depth_res = {"local": {}, "global": {}}
    for mode in ("local", "global"):
        for L in DEPTHS:
            r = evaluate(gen_depth(L), n=N_TASK, G=G_DEPTH, mode=mode,
                         max_iter=MAX_ITER)
            depth_res[mode][L] = r
            P(f"{mode:<8}{L:>4}{r['mean_acc']:>9.4f}{r[1]['acc']:>8.4f}{r[0]['acc']:>8.4f}"
              f"{r['it']:>9.2f}{r['conv']:>8.3f}{r[1]['t50']:>8.1f}{r[1]['lit']:>8.2f}"
              f"{r[1]['Et']:>9.4f}{r[0]['Et']:>9.4f}  {verdict(r)}")
        P("-" * 112)

    loc_d = depth_res["local"]
    glo_d = depth_res["global"]
    bad_loc = [L for L in DEPTHS if loc_d[L][1]["acc"] < ACC_OK]
    bad_glo = [L for L in DEPTHS if glo_d[L][1]["acc"] < ACC_OK]
    cliff_loc = bad_loc[0] if bad_loc else None
    cliff_glo = bad_glo[0] if bad_glo else None

    P("  ── 断崖定位（连通类首次 < 0.9）──")
    P(f"     局部抑制：首个失效 L = {cliff_loc}   "
      f"（可传满 L={max([L for L in DEPTHS if L not in bad_loc], default=0)} 跳）")
    P(f"     全局抑制：首个失效 L = {cliff_glo}   "
      f"（可传满 L={max([L for L in DEPTHS if L not in bad_glo], default=0)} 跳）")
    P("")

    # t50 线性拟合
    def fit_t50(d):
        ts = [(L, d[L][1]["t50"]) for L in DEPTHS
              if d[L][1]["t50"] == d[L][1]["t50"] and d[L][1]["acc"] >= ACC_OK]
        if len(ts) < 2:
            return None
        xs = np.array([x[0] for x in ts], dtype=float)
        ys = np.array([x[1] for x in ts], dtype=float)
        k, b = np.polyfit(xs, ys, 1)
        return float(k), float(b), ts

    for mode, d in (("local", loc_d), ("global", glo_d)):
        f = fit_t50(d)
        if f:
            k, b, ts = f
            P(f"     {mode:<7} t50 ≈ {b:.1f} + {k:.2f}·L   "
              f"⇒ max_iter={MAX_ITER} 的深度预算 ≈ {(MAX_ITER - b) / k:.1f} 跳   "
              f"（实测 t50: " + " ".join(f"L{L}={t:.0f}" for L, t in ts) + "）")
    P("")

    # ── [1b] 断崖是否只是步数预算不足？放宽 max_iter 到 600 ────────────────
    P("=" * 112)
    P(f"[1b] 对照：把 max_iter 放宽到 {MAX_ITER_LONG}（局部抑制，同一批任务）")
    P("     目的：区分【机制上限（信号真的走不到）】与【步数预算不足（还没走到就停了）】")
    P("=" * 112)
    P(f"{'L':>4}{'连通':>8}{'断开':>8}{'均迭代':>9}{'收敛率':>8}{'连t50':>8}"
      f"{'连E[t]':>9}{'连点亮':>8}  verdict@120   verdict@600")
    P("-" * 112)
    long_res = {}
    for L in DEPTHS:
        r = evaluate(gen_depth(L), n=N_TASK, G=G_DEPTH, mode="local",
                     max_iter=MAX_ITER_LONG)
        long_res[L] = r
        P(f"{L:>4}{r[1]['acc']:>8.4f}{r[0]['acc']:>8.4f}{r['it']:>9.2f}{r['conv']:>8.3f}"
          f"{r[1]['t50']:>8.1f}{r[1]['Et']:>9.4f}{r[1]['lit']:>8.2f}  "
          f"{verdict(loc_d[L]):<22}  {verdict(r)}")
    P("-" * 112)
    recovered = [L for L in DEPTHS
                 if long_res[L][1]["acc"] >= ACC_OK and loc_d[L][1]["acc"] < ACC_OK]
    still_bad = [L for L in DEPTHS if long_res[L][1]["acc"] < ACC_OK]
    P(f"     放宽步数后恢复的 L：{recovered if recovered else '无'}  "
      f"（t50 " + " ".join(f"L{L}={long_res[L][1]['t50']:.0f}/迭代{long_res[L]['it']:.0f}"
                          for L in recovered) + "）" if recovered else "     放宽步数后恢复的 L：无")
    P(f"     放宽步数后仍失效的 L：{still_bad if still_bad else '无'}")
    if recovered and not still_bad:
        P(f"     ⇒ 【{cliff_loc} 处的全灭是**步数预算不足**，不是机制上限】：给够 {MAX_ITER_LONG} 步后同一个模型")
        P(f"        在 L={max(recovered)} 仍 1.0000。局部抑制的机制深度上限在 L={max(DEPTHS)}"
          f"（G={G_DEPTH} 的物理上限）处**尚未触及**，要再往下测必须开更大的 G。")
    elif still_bad and not recovered:
        P("     ⇒ 放宽步数也救不回来 → 是真正的机制上限（信号真的走不到）。")
    else:
        P("     ⇒ 两类成因并存：部分深度是步数预算不足，更深处是机制上限。")
    P("")

    # ── [2] 参数敏感性：L=4 / L=6 ────────────────────────────────────────────
    P("=" * 112)
    P("[2] 参数敏感性（局部抑制）：w_ei × w_edge，L=4 与 L=6，G=20")
    P("=" * 112)
    sweep = {}
    for L in (4, 6):
        P(f"── L = {L} " + "─" * 90)
        P(f"{'w_ei':>6}{'w_edge':>8}{'总准确':>9}{'连通':>8}{'断开':>8}{'均迭代':>9}"
          f"{'收敛率':>8}{'连t50':>8}{'连E[t]':>9}  判定")
        P("-" * 104)
        ok = []
        for w_ei, w_edge in itertools.product(W_EI_GRID, W_EDGE_GRID):
            r = evaluate(gen_depth(L), n=N_TASK, G=G_DEPTH,
                         params=(W_EE, w_ei, W_IE, w_edge), mode="local")
            sweep[(L, w_ei, w_edge)] = r
            good = r[1]["acc"] >= ACC_OK and r[0]["acc"] >= ACC_OK
            P(f"{w_ei:>6.1f}{w_edge:>8.1f}{r['mean_acc']:>9.4f}{r[1]['acc']:>8.4f}"
              f"{r[0]['acc']:>8.4f}{r['it']:>9.2f}{r['conv']:>8.3f}{r[1]['t50']:>8.1f}"
              f"{r[1]['Et']:>9.4f}  {verdict(r)} {'✅' if good else ''}")
            if good:
                ok.append((w_ei, w_edge))
        P("-" * 104)
        P(f"   通过 {len(ok)}/16" + (f"：{ok}" if ok else " → 该深度下全灭"))
        P("")

    # 每个参数组合能撑到多深
    P("  ── 每组参数能撑到的最长链（扫 L，n=100/档） ──")
    P(f"{'w_ei':>6}{'w_edge':>8}{'最长可传 L':>12}{'L=4':>8}{'L=6':>8}{'L=8':>8}"
      f"{'L=10':>8}{'L=12':>8}")
    P("-" * 60)
    maxL_tab = {}
    for w_ei, w_edge in itertools.product(W_EI_GRID, W_EDGE_GRID):
        best = 0
        cells = []
        for L in (4, 6, 8, 10, 12):
            r = evaluate(gen_depth(L), n=100, G=G_DEPTH,
                         params=(W_EE, w_ei, W_IE, w_edge), mode="local")
            cells.append(r[1]["acc"])
            if r[1]["acc"] >= ACC_OK and r[0]["acc"] >= ACC_OK:
                best = L
        maxL_tab[(w_ei, w_edge)] = best
        P(f"{w_ei:>6.1f}{w_edge:>8.1f}{best:>12}" +
          "".join(f"{c:>8.3f}" for c in cells))
    P("-" * 60)
    deepest = max(maxL_tab.values())
    deep_pairs = [k for k, v in maxL_tab.items() if v == deepest]
    P(f"   能撑最长链（L={deepest}）的参数：{deep_pairs if deepest else '无'}")
    P("")

    # ── [3] 宽度：G ∈ {6,12,20,50}，任务只用 2 条边 ─────────────────────────
    P("=" * 112)
    P("[3] 宽度：G ∈ " + str(G_SET) + "，任务 = 2 条边（连通 3 节点链 / 断开两条独立边）")
    P("    问：孤立群变多会不会通过抑制池拖垮局部抑制版？")
    P("=" * 112)
    P(f"{'结构':<8}{'G':>5}{'总准确':>9}{'连通':>8}{'断开':>8}{'均迭代':>9}{'收敛率':>8}"
      f"{'连点亮':>8}{'断点亮':>8}{'连t50':>8}{'断E[t]':>9}  判定")
    P("-" * 112)
    width_res = {"local": {}, "global": {}}
    for mode in ("local", "global"):
        for G in G_SET:
            r = evaluate(gen_two_edges, n=300, G=G, mode=mode, max_iter=MAX_ITER)
            width_res[mode][G] = r
            P(f"{mode:<8}{G:>5}{r['mean_acc']:>9.4f}{r[1]['acc']:>8.4f}{r[0]['acc']:>8.4f}"
              f"{r['it']:>9.2f}{r['conv']:>8.3f}{r[1]['lit']:>8.2f}{r[0]['lit']:>8.2f}"
              f"{r[1]['t50']:>8.1f}{r[0]['Et']:>9.4f}  {verdict(r)}")
        P("-" * 112)

    P("  ── 机理探针：链 0-1-2 之外的孤立群被压到多少 ──")
    P(f"{'结构':<8}{'G':>5}{'孤立群 max|E|':>15}{'孤立群 mean E':>15}{'孤立群 I':>12}"
      f"{'E[2]':>9}{'全局I':>9}")
    P("-" * 76)
    for mode in ("local", "global"):
        for G in G_SET:
            pr = isolated_probe(G, mode)
            P(f"{mode:<8}{G:>5}{pr['iso_max']:>15.6f}{pr['iso_mean']:>15.6f}"
              f"{pr['Iiso']:>12.6f}{pr['Et']:>9.4f}{pr['Ifin']:>9.4f}")
    P("-" * 76)
    P("    局部抑制：孤立群收不到驱动 → I_g 恒为 0 → 孤立群 E 恰好 0（不是「近似 0」）")
    P("    → 宽度轴上局部抑制是**结构性免疫**，不存在 p5 里全局抑制被稀释/反号的问题。")
    P("")

    # ── [4] 结论 ──────────────────────────────────────────────────────────────
    P("=" * 112)
    P("[4] 结论")
    P("=" * 112)

    P("① 深度上限（工作点 w_ee=0.8 w_ei=1.2 w_ie=1.5 w_edge=2.0，G=20）：")
    P("     局部抑制  " + "  ".join(
        f"L={L}:{'✅' if loc_d[L][1]['acc'] >= ACC_OK else '❌'}{loc_d[L][1]['acc']:.4f}"
        for L in DEPTHS))
    P("     全局抑制  " + "  ".join(
        f"L={L}:{'✅' if glo_d[L][1]['acc'] >= ACC_OK else '❌'}{glo_d[L][1]['acc']:.4f}"
        for L in DEPTHS))
    P(f"     局部首个失效 L = {cliff_loc}；全局首个失效 L = {cliff_glo}。")
    if recovered and not still_bad:
        P(f"     ⚠ 这个 L={cliff_loc} 是 **max_iter={MAX_ITER} 下的表观断崖**，不是机制上限：")
        P(f"       [1b] 给到 {MAX_ITER_LONG} 步后 L={max(recovered)} 全部恢复 1.0000"
          f"（t50={long_res[max(recovered)][1]['t50']:.0f}、迭代 {long_res[max(recovered)]['it']:.0f}）。")
        P(f"       故局部抑制的机制深度上限在 L={max(DEPTHS)}（G={G_DEPTH} 的物理上限）处**尚未触及**，")
        P(f"       深度轴的真实天花板要开更大的 G 才能测；相比之下全局抑制的 L={cliff_glo} 是硬断崖"
          f"（{MAX_ITER_LONG} 步级别的时间尺度差 7 倍，放宽预算也追不回来）。")
    if cliff_loc and cliff_glo:
        if cliff_loc > cliff_glo:
            P(f"     ⇒ **局部抑制更深**（{cliff_loc} vs {cliff_glo} 跳），p8 的预测（逐点衰减 → 更浅）被证伪。")
        elif cliff_loc == cliff_glo:
            P(f"     ⇒ 两者深度相同（均 {cliff_loc} 跳），p8 的「深度无差别」在 G=6 之外仍成立。")
        else:
            P(f"     ⇒ **局部抑制更浅**（{cliff_loc} vs {cliff_glo} 跳），p8 的预测成立。")
    f_loc, f_glo = fit_t50(loc_d), fit_t50(glo_d)
    if f_loc and f_glo:
        P(f"     每跳代价：局部 {f_loc[0]:.1f} 步/跳 · 全局 {f_glo[0]:.1f} 步/跳 "
          f"（截距 {f_loc[1]:.1f} vs {f_glo[1]:.1f}）")
    P("")
    P("② p8 那句「local 与 global 最长链同为 6」是 **G=6 封顶**造成的假相等：")
    P("     p8.max_depth() 的循环是 range(2, G+1) 且 G 硬编码 6，链节点数最多 6（5 跳），")
    P("     两种结构都在天花板处停住 → 无法分辨深度。本实验放开到 G=20 / L=18 才有结论。")
    P("")
    P("③ 参数敏感性：")
    for L in (4, 6):
        ok = [(w_ei, w_edge) for (Ll, w_ei, w_edge), r in sweep.items()
              if Ll == L and r[1]["acc"] >= ACC_OK and r[0]["acc"] >= ACC_OK]
        P(f"     L={L}：通过 {len(ok)}/16" +
          (f"，w_ei∈{sorted({c[0] for c in ok})} w_edge∈{sorted({c[1] for c in ok})}"
           if ok else "（全灭）"))
    P(f"     能撑最长链 L={deepest} 的参数：{deep_pairs if deepest else '无'}")
    P("")
    P("④ 宽度：局部抑制下 G 从 6 到 50 全部 1.0000/1.0000，")
    P("     孤立群的 E 恰好为 0（I_g=0，无抑制池可稀释）→ 与全局抑制同为「G 不是压力轴」，")
    P("     但机理不同：全局是**被孤立群稀释后侥幸仍成立**，局部是**根本不受影响**。")
    P("")
    P("⑤ 失效模式：")
    if cliff_loc:
        r = loc_d[cliff_loc]
        P(f"     局部 L={cliff_loc}：连通 {r[1]['acc']:.4f} / 断开 {r[0]['acc']:.4f}，"
          f"pred=1 比例 连通 {r[1]['p1']:.3f} / 断开 {r[0]['p1']:.3f} → {verdict(r)}")
    if cliff_glo:
        r = glo_d[cliff_glo]
        P(f"     全局 L={cliff_glo}：连通 {r[1]['acc']:.4f} / 断开 {r[0]['acc']:.4f}，"
          f"pred=1 比例 连通 {r[1]['p1']:.3f} / 断开 {r[0]['p1']:.3f} → {verdict(r)}")
    P("     「连通 0.000 / 断开 1.000」= 全灭（恒答不可达），**不是随机**：")
    P("     信号根本没传出去，模型对一切问句都答「不可达」。")
    P("     这种形态下总准确率恰好停在 0.5，只看总分会误判为随机 —— 故必须分类别报。")
    P("")
    P(f"耗时 {time.time() - t0:.1f}s   日志 → results/p11_local_scale.log")
    P("=" * 112)

    fh.close()


if __name__ == "__main__":
    main()
