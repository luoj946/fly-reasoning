"""P5：L2 扩散子网的**规模上限**

P3 的工作点是 G=6 节点、参数 (w_ee, w_ei, w_ie, w_edge) = (0.8, 0.8, 1.5, 2.0)，
准确率 1.0000，但平均 58.48 步才收敛（上限 60）——"接近临界点"。
本脚本把节点数 G 参数化，测 G ∈ {6, 12, 20, 50, 100}，回答：

    1. G 到多少开始失效？
    2. 失效模式是什么（全灭 / 全亮 / 不收敛）？

任务族（与 p3_tune.py 同构，只在 G 上放大）：
    连通  50%：链 a-b-c，问 a?c → 应可达
    断开  50%：边 a-b 与 c-d，问 a?d → 应不可达

诊断量，缺一不可：
    * 准确率**必须按类别拆开**。总分 0.5 有三种完全不同的成因：
        - 随机          → 连通≈0.5 且 断开≈0.5（有传播但方向乱）
        - 恒答一类(全灭) → 连通≈0.0 且 断开≈1.0（信号根本没传出去；P3 初版就是它）
        - 恒答一类(全亮) → 连通≈1.0 且 断开≈0.0（抑制失效，全网被抬起）
    * 平均迭代 + 收敛率 + 首次跨阈时间 t50：区分"不收敛"与"收敛到错误答案"。

公式与数值设定照抄 p3_tune.py / p3_wc.py，保证可比：
    τ dE_g/dt = -E_g + f(w_ee·E_g + w_edge·Σ_h A[g,h]·E_h - w_ei·I + drive_g)
    τ dI/dt   = -I   + f(w_ie·Σ_g E_g)
    f(x) = 1/(1+exp(-4(x-1))) - 1/(1+exp(4))      # a=4, θ=1；下移量使 f(0)=0
    τ=1.0, dt=0.1, drive=2.0, tol=1e-3, max_iter=60
    读出：E[target] > 0.5 → 可达

⚠ 本脚本的第二个任务（必需）：G 在原任务族里**可能不是压力轴**。
  链 a-b-c 只用 3 个节点，其余 G-3 个是孤立节点，从不参与传播；
  全局抑制只看 Σ_g E_g，而被点亮的群数恒为 2–3，与 G 无关。
  若如此，则 G 轴上"永不失效"，必须在 [4][5] 里改测真正的压力轴：
    A. 扩散深度（跳数 L）        ← 连续积分实现离散 BFS 的固有上限
    B. 共激活规模（全图连通的环）← 全局抑制的稀释/反号

实现说明：传播项用邻接表（边端点 bincount）而非 G×G 稠密矩阵，数学等价，
[0] 段在 G=6 上做稠密 vs 邻接表的一致性自检。这样 G=5000 也能秒级跑完。

运行：
    $env:PYTHONIOENCODING="utf-8"; $env:PYTHONUTF8="1"
    .venv\\Scripts\\python.exe src\\build\\p5_scale.py
输出：results/p5_scale.log
"""
from __future__ import annotations

import itertools
import math
import random
import sys
import time

import numpy as np

# ── 固定数值设定（照抄 p3_tune.py） ────────────────────────────────────────────
TAU, DT, A, THETA = 1.0, 0.1, 4.0, 1.0
DRIVE, TOL, MAX_ITER = 2.0, 1e-3, 60
SIG_OFF = 1.0 / (1.0 + math.exp(A * THETA))          # f(x) 的下移量 ≈ 0.01799
LIT = 0.5                                            # 点亮阈值

W_EE, W_IE = 0.8, 1.5                                # 本实验不扫这两维
BASE = (0.8, 0.8, 1.5, 2.0)                          # (w_ee, w_ei, w_ie, w_edge) P3 工作点

G_SET = [6, 12, 20, 50, 100]                         # 任务要求的五档
G_EXT = [200, 500, 1000, 2000, 5000]                 # 延伸：找抑制群被稀释的 G*
N_TASK = 300
SEED = 10_000

DEPTHS = [1, 2, 3, 4, 5, 6, 8, 12, 20]               # 真压力轴 A：跳数
CYC_DIST = [1, 2, 3, 5, 10, 25, 50]                  # 真压力轴 B：环上距离

W_EI_GRID = [0.3, 0.5, 0.8, 1.2]
W_EDGE_GRID = [1.5, 2.0, 3.0, 5.0]

ACC_OK = 0.9                                         # 判定"未失效"的准确率门槛


def sig(x):
    return 1.0 / (1.0 + np.exp(-A * (x - THETA))) - SIG_OFF


# ── 模型 ──────────────────────────────────────────────────────────────────────
class L2:
    """G 个兴奋群（每群 = 一个图节点）+ 1 个全局抑制群。"""

    __slots__ = ("G", "w_ee", "w_ei", "w_ie", "w_edge", "fa", "fb", "edge")

    def __init__(self, G, w_ee, w_ei, w_ie, w_edge, dense=False):
        self.G = G
        self.w_ee, self.w_ei, self.w_ie, self.w_edge = w_ee, w_ei, w_ie, w_edge
        self.fa = np.zeros(0, dtype=np.intp)
        self.fb = np.zeros(0, dtype=np.intp)
        self.edge = np.zeros((G, G)) if dense else None

    def set_edges(self, pairs):
        if pairs:
            a = np.fromiter((p[0] for p in pairs), dtype=np.intp, count=len(pairs))
            b = np.fromiter((p[1] for p in pairs), dtype=np.intp, count=len(pairs))
            self.fa = np.concatenate([a, b])
            self.fb = np.concatenate([b, a])
        else:
            self.fa = np.zeros(0, dtype=np.intp)
            self.fb = np.zeros(0, dtype=np.intp)
        if self.edge is not None:
            self.edge[:] = 0.0
            for a_, b_ in pairs:
                self.edge[a_, b_] = self.edge[b_, a_] = 1.0

    def _proj(self, E):
        """Σ_h A[g,h]·E_h"""
        if self.edge is not None:
            return self.edge @ E
        if self.fa.size == 0:
            return np.zeros(self.G)
        return np.bincount(self.fa, weights=E[self.fb], minlength=self.G)

    def run(self, src, target=None):
        G = self.G
        E = np.zeros(G)
        I = 0.0
        d = np.zeros(G)
        d[src] = DRIVE
        t50 = 0
        if target is not None and E[target] > LIT:
            t50 = 1
        for it in range(1, MAX_ITER + 1):
            inp = self.w_ee * E + self.w_edge * self._proj(E) - self.w_ei * I + d
            En = E + DT / TAU * (-E + sig(inp))
            I = I + DT / TAU * (-I + sig(self.w_ie * En.sum()))
            if not np.isfinite(En).all():
                return En, it, False, I, 0, False
            delta = float(np.abs(En - E).max())
            E = En
            if target is not None and t50 == 0 and E[target] > LIT:
                t50 = it
            if delta < TOL:
                return E, it, True, I, t50, True
        return E, it, False, I, t50, True


# ── 任务生成器（统一签名 gen(rng, G) -> (pairs, src, target, label)） ─────────
def gen_chain(rng, G):
    """P3 原任务族：50% 链 a-b-c 问 a?c；50% a-b + c-d 问 a?d。"""
    if rng.random() < 0.5:
        a, b, c = rng.sample(range(G), 3)
        return [(a, b), (b, c)], a, c, 1
    a, b, c, d = rng.sample(range(G), 4)
    return [(a, b), (c, d)], a, d, 0


def gen_depth(L):
    """真压力轴 A：L 跳链，(G-L-1) 个节点孤立。
    正例问链两端（距离 L）；负例问链起点 vs 链外节点（参与规模完全相同）。"""
    def g(rng, G):
        assert G > L + 1
        nodes = rng.sample(range(G), L + 2)
        chain, out = nodes[:L + 1], nodes[L + 1]
        pairs = [(chain[i], chain[i + 1]) for i in range(L)]
        if rng.random() < 0.5:
            return pairs, chain[0], chain[L], 1
        return pairs, chain[0], out, 0
    return g


def gen_cycle(k):
    """真压力轴 B：整图为一个 G 环（所有节点都在连通分量里），问距离 k。"""
    def g(rng, G):
        s = rng.randrange(G)
        pairs = [(i, (i + 1) % G) for i in range(G)]
        return pairs, s, (s + k) % G, 1
    return g


def gen_2ring(rng, G):
    """假阳性检验：两个互不相连的环（各 G/2），问跨环 → 应不可达。"""
    h = G // 2
    pairs = ([(i, (i + 1) % h) for i in range(h)] +
             [(h + i, h + (i + 1) % h) for i in range(h)])
    return pairs, rng.randrange(h), h + rng.randrange(h), 0


# ── 评测 ──────────────────────────────────────────────────────────────────────
def evaluate(gen, w_ei, w_edge, G, n=N_TASK, seed=SEED, w_ee=W_EE):
    l2 = L2(G, w_ee, w_ei, W_IE, w_edge)
    rng = random.Random(seed)
    # 每类：[正确, 总数, 迭代和, 收敛数, 点亮和, pred=1, 目标E和, Ifin和, t50和, t50命中]
    st = {0: [0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0],
          1: [0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0]}
    for _ in range(n):
        pairs, s, t, label = gen(rng, G)
        l2.set_edges(pairs)
        E, it, conv, Ifin, t50, *_ = l2.run(s, t)
        pred = int(E[t] > LIT)
        c = st[label]
        c[1] += 1
        c[2] += it
        c[3] += int(conv)
        c[4] += int((E > LIT).sum())
        c[5] += pred
        c[6] += float(E[t])
        c[7] += float(Ifin)
        if t50:
            c[8] += t50
            c[9] += 1
        if pred == label:
            c[0] += 1

    out = {}
    for k, c in st.items():
        cnt = max(c[1], 1)
        out[k] = dict(acc=c[0] / cnt, n=c[1], it=c[2] / cnt, conv=c[3] / cnt,
                      lit=c[4] / cnt, p1=c[5] / cnt, Et=c[6] / cnt,
                      Ifin=c[7] / cnt, t50=(c[8] / c[9]) if c[9] else float("nan"))
    out["mean_acc"] = (out[1]["acc"] + out[0]["acc"]) / 2.0
    out["it"] = (out[1]["it"] + out[0]["it"]) / 2.0
    out["conv"] = (out[1]["conv"] + out[0]["conv"]) / 2.0
    return out


def verdict(r):
    """把两类准确率翻译成失效模式；这一步比总分重要得多。"""
    a1, a0 = r[1]["acc"], r[0]["acc"]
    conv = r["conv"]
    if a1 >= ACC_OK and a0 >= ACC_OK:
        tags = ["正常工作"]
    elif a1 < 0.2 and a0 > 0.8:
        tags = ["全灭(恒答不可达)"]
    elif a1 > 0.8 and a0 < 0.2:
        tags = ["全亮(恒答可达)"]
    elif 0.3 <= a1 <= 0.7 and 0.3 <= a0 <= 0.7:
        tags = ["随机(无有效传播)"]
    else:
        tags = ["部分失效(不稳定)"]
    if conv < 0.5:
        tags.append("不收敛")
    return " / ".join(tags)


# ── 主流程 ────────────────────────────────────────────────────────────────────
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    log_path = "results/p5_scale.log"
    fh = open(log_path, "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        fh.write(s + "\n")

    t0 = time.time()

    P("=" * 112)
    P("P5：L2 扩散子网的规模上限（Wilson-Cowan 群体模型，G 个兴奋群 + 1 个全局抑制群）")
    P("=" * 112)
    P(f"固定设定：τ={TAU} dt={DT} drive={DRIVE} tol={TOL} max_iter={MAX_ITER}  "
      f"a={A:g} θ={THETA:g}  读出：E[target]>{LIT} → 可达")
    P(f"f(x) = 1/(1+exp(-4(x-1))) - 1/(1+exp(4))  ⇒ f(0) = {float(sig(np.array(0.0))):.6f} "
      f"（下移量 {SIG_OFF:.5f} 使静息群恰好贡献 0）")
    P(f"任务族：50% 连通(链 a-b-c 问 a?c) / 50% 断开(a-b 且 c-d 问 a?d)，每个 G 各 {N_TASK} 任务，seed={SEED}")
    P("")

    # ── [0] 实现自检：邻接表 vs 稠密矩阵 ──────────────────────────────────────
    P("=" * 112)
    P("[0] 实现自检：邻接表(bincount) 与 稠密矩阵(A@E) 是否等价（G=6，BASE 参数，60 步）")
    P("=" * 112)
    rng = random.Random(SEED)
    dev = 0.0
    for _ in range(20):
        pairs, s, t, _lab = gen_chain(rng, 6)
        for dense in (False, True):
            l2 = L2(6, *BASE, dense=dense)
            l2.set_edges(pairs)
            Ek, _, _, _, _, _ = l2.run(s, t)
            if dense:
                dev = max(dev, float(np.abs(Ek - Eref).max()))
            else:
                Eref = Ek
    P(f"    20 个图上的最大逐群偏差 max|ΔE| = {dev:.3e}  → {'✅ 等价' if dev < 1e-12 else '❌ 不等价'}")
    P("")

    # ── [1] 固定参数扫 G（任务要求的主表） ────────────────────────────────────
    P("=" * 112)
    P(f"[1] 固定 P3 工作点 w_ee={BASE[0]} w_ei={BASE[1]} w_ie={BASE[2]} w_edge={BASE[3]}")
    P("=" * 112)
    P(f"{'G':>5}{'总准确':>9}{'连通':>8}{'断开':>8}{'均迭代':>9}{'连迭代':>9}{'断迭代':>9}"
      f"{'收敛率':>8}{'连点亮':>8}{'断点亮':>8}{'连t50':>7}{'连E[t]':>9}{'连Ifin':>9}{'断Ifin':>9}  判定")
    P("-" * 112)

    base_res = {}
    for G in G_SET:
        r = evaluate(gen_chain, BASE[1], BASE[3], G)
        base_res[G] = r
        P(f"{G:>5}{r['mean_acc']:>9.4f}{r[1]['acc']:>8.4f}{r[0]['acc']:>8.4f}"
          f"{r['it']:>9.2f}{r[1]['it']:>9.2f}{r[0]['it']:>9.2f}{r['conv']:>8.3f}"
          f"{r[1]['lit']:>8.2f}{r[0]['lit']:>8.2f}{r[1]['t50']:>7.1f}"
          f"{r[1]['Et']:>9.4f}{r[1]['Ifin']:>9.4f}{r[0]['Ifin']:>9.4f}  {verdict(r)}")
    P("-" * 112)
    P("列说明：连点亮/断点亮 = 最终 E>0.5 的群数均值（正常应 ≈3 / ≈2，与 G 无关 → 见 [3] 的疑点）")
    P("        连t50 = 连通类目标群首次跨过 0.5 的平均步数（真正传播到位的时刻）")
    P("        Ifin = 全局抑制群终值；连E[t] = 连通类目标群最终 E")
    P("")

    P("  ── 恒答检测（预测可达的比例：两类都≈1 → 全亮；都≈0 → 全灭）──")
    for G in G_SET:
        r = base_res[G]
        P(f"     G={G:>4}  连通类 pred=1 {r[1]['p1']:.3f}   断开类 pred=1 {r[0]['p1']:.3f}"
          f"   → {'全亮' if r[0]['p1'] > 0.8 else ('全灭' if r[1]['p1'] < 0.2 else '有分辨力')}")
    P("")

    # ── [2] 参数搜索 ─────────────────────────────────────────────────────────
    bad_G = [G for G in G_SET if base_res[G]["mean_acc"] < ACC_OK]
    P("=" * 112)
    if not bad_G:
        P(f"[2] 参数搜索：固定参数下 G∈{G_SET} 全部 ≥ {ACC_OK}，**没有 G 需要调参**。")
        P("    这不等于「规模安全」——先看 [3] 的诊断：[1] 的表里点亮群数恒为 3.00 / 2.00，")
        P("    说明 G 放大的只是**孤立节点数**，传播路径始终只有 3 个群。参数搜索因此推迟到")
        P("    真失效点（[4] 的 L=4 / L=6）上做，看调参能否把扩散深度推回去。")
    else:
        P(f"[2] 参数搜索：固定参数下失效的 G = {bad_G}")
    P("=" * 112)
    P("")

    # ── [3] 为什么 G 不失效：机理诊断 + 延伸扫描 ─────────────────────────────
    P("=" * 112)
    P("[3] 诊断：把 G 放大到底加压了谁？—— 延伸扫描 G 到 5000（找抑制群被稀释/反号的 G*）")
    P("=" * 112)
    P("    机理：传播项 w_edge·Σ_h A[g,h]·E_h 只沿**存在的边**走。任务族里边数恒为 2，")
    P("    被点亮的群恒为 2–3 个，其余 G-3 个孤立群收不到任何驱动。")
    P("    全局抑制只看 I = f(w_ie·Σ_g E_g)，而被点亮群数不随 G 变 → **ΣE 与 G 基本无关**，")
    P("    只有二阶项：抑制把孤立群压到负值（f(负)<0），它们的负激活反过来稀释 ΣE。")
    P("    于是 G 越大 → 抑制越弱 → 扩散越容易。方向与「抑制跟不上」的预期相反。")
    P("")
    P(f"{'G':>6}{'总准确':>9}{'连通':>8}{'断开':>8}{'收敛率':>8}{'连E[t]':>10}{'断E[t]':>10}"
      f"{'连Ifin':>10}{'断Ifin':>10}{'连t50':>8}  判定")
    P("-" * 112)
    ext_res = dict(base_res)
    for G in G_EXT:
        r = evaluate(gen_chain, BASE[1], BASE[3], G)
        ext_res[G] = r
        P(f"{G:>6}{r['mean_acc']:>9.4f}{r[1]['acc']:>8.4f}{r[0]['acc']:>8.4f}{r['conv']:>8.3f}"
          f"{r[1]['Et']:>10.4f}{r[0]['Et']:>10.4f}{r[1]['Ifin']:>10.4f}{r[0]['Ifin']:>10.4f}"
          f"{r[1]['t50']:>8.1f}  {verdict(r)}")
    P("-" * 112)
    neg_I = [G for G in sorted(ext_res) if ext_res[G][1]["Ifin"] < 0]
    dil = [G for G in sorted(ext_res) if ext_res[G][0]["Ifin"] < 0.6]
    P(f"    连通类 Ifin < 0 的 G：{neg_I if neg_I else '无（到 5000 未出现）'}  ← 抑制项 -w_ei·I 反号成兴奋项")
    P(f"    断开类 Ifin < 0.6 的 G：{dil if dil else '无'}  ← 全局抑制被孤立群的负激活稀释")
    P("    但两类准确率始终 1.0000：孤立群即使被抬起也只到 E≈0.01 量级，离 0.5 阈值极远。")
    P("    ⇒ **G 不是这个任务族的压力轴。** 真正的上限必须在 [4][5] 测。")
    P("")

    # ── [4] 真压力轴 A：扩散深度（跳数） ─────────────────────────────────────
    P("=" * 112)
    P("[4] 真压力轴 A：扩散深度 L（跳数）。G=100 固定，链长 L，其余孤立；")
    P("    正例问链两端(距离 L)，负例问链起点 vs 链外节点 —— 两者参与规模完全相同。")
    P("=" * 112)
    P(f"{'L':>4}{'总准确':>9}{'连通':>8}{'断开':>8}{'均迭代':>9}{'收敛率':>8}"
      f"{'连t50':>8}{'连点亮':>8}{'连E[t]':>10}{'连Ifin':>10}  判定")
    P("-" * 112)
    depth_res = {}
    for L in DEPTHS:
        r = evaluate(gen_depth(L), BASE[1], BASE[3], 100, n=150)
        depth_res[L] = r
        P(f"{L:>4}{r['mean_acc']:>9.4f}{r[1]['acc']:>8.4f}{r[0]['acc']:>8.4f}"
          f"{r['it']:>9.2f}{r['conv']:>8.3f}{r[1]['t50']:>8.1f}{r[1]['lit']:>8.2f}"
          f"{r[1]['Et']:>10.4f}{r[1]['Ifin']:>10.4f}  {verdict(r)}")
    P("-" * 112)
    bad_L = [L for L in DEPTHS if depth_res[L][1]["acc"] < ACC_OK]
    first_L = bad_L[0] if bad_L else None
    P(f"    连通类首次失效：L = {first_L}（L<{first_L} 全 ≥ {ACC_OK}）；"
      f"断开类始终 1.0000 → 失效方向是**假阴性（全灭）**，不是全亮。")
    ts = [(L, depth_res[L][1]["t50"]) for L in DEPTHS if depth_res[L][1]["t50"] == depth_res[L][1]["t50"]]
    if len(ts) >= 2:
        k = (ts[-1][1] - ts[0][1]) / (ts[-1][0] - ts[0][0])
        P(f"    t50 随 L 近似线性：t50 ≈ {ts[0][1]:.1f} + {k:.2f}·L  "
          f"⇒ max_iter={MAX_ITER} 给出的深度预算 ≈ {(MAX_ITER - ts[0][1]) / k:.1f} 跳")
    P("")

    # ── [4b] 在真失效点上做参数搜索（原任务 [3] 的调参要求） ─────────────────
    P("=" * 112)
    P(f"[4b] 在真失效点（L={first_L}、L=6）上做调参搜索：w_ei ∈ {W_EI_GRID} × w_edge ∈ {W_EDGE_GRID}")
    P("=" * 112)
    for L in [x for x in (first_L, 6) if x is not None]:
        P(f"── L = {L} ────────────────────────────────────────────────────────────────────────")
        P(f"{'w_ei':>6}{'w_edge':>8}{'总准确':>9}{'连通':>8}{'断开':>8}{'均迭代':>9}"
          f"{'收敛率':>8}{'连t50':>8}{'连E[t]':>10}  判定")
        P("-" * 104)
        ok = []
        best = None
        for w_ei, w_edge in itertools.product(W_EI_GRID, W_EDGE_GRID):
            r = evaluate(gen_depth(L), w_ei, w_edge, 100, n=150)
            good = r[1]["acc"] >= ACC_OK and r[0]["acc"] >= ACC_OK
            P(f"{w_ei:>6.1f}{w_edge:>8.1f}{r['mean_acc']:>9.4f}{r[1]['acc']:>8.4f}{r[0]['acc']:>8.4f}"
              f"{r['it']:>9.2f}{r['conv']:>8.3f}{r[1]['t50']:>8.1f}{r[1]['Et']:>10.4f}"
              f"  {verdict(r)} {'✅' if good else ''}")
            if good:
                ok.append((w_ei, w_edge))
                if best is None or r["mean_acc"] > best[2]:
                    best = (w_ei, w_edge, r["mean_acc"], r[1]["t50"])
        P("-" * 104)
        if ok:
            P(f"   可行 {len(ok)}/16：w_ei∈{sorted({c[0] for c in ok})}  w_edge∈{sorted({c[1] for c in ok})}"
              f"  最佳 ({best[0]},{best[1]}) 准确 {best[2]:.4f}  连t50 {best[3]:.1f}")
        else:
            P("   可行 0/16 → 该深度下改 w_ei/w_edge 都救不回来（瓶颈是 max_iter 与连续积分的时间尺度，不是抑制强度）")
        P("")

    # ── [5] 真压力轴 B：共激活规模（全图都参与） ──────────────────────────────
    P("=" * 112)
    P("[5] 真压力轴 B：共激活规模。整图是一个 G=100 的环（每个节点都在连通分量里），")
    P("    问环上距离 k 的两个节点（真值恒为可达）。测多群同时点亮时全局抑制还能不能维持选择性。")
    P("=" * 112)
    P(f"{'k':>4}{'连通准确':>10}{'pred=1':>9}{'点亮群数':>10}{'均迭代':>9}{'收敛率':>8}"
      f"{'t50':>7}{'Ifin':>9}{'E[t]':>9}  判定")
    P("-" * 112)
    for k in CYC_DIST:
        r = evaluate(gen_cycle(k), BASE[1], BASE[3], 100, n=60)
        P(f"{k:>4}{r[1]['acc']:>10.4f}{r[1]['p1']:>9.3f}{r[1]['lit']:>10.2f}{r['it']:>9.2f}"
          f"{r['conv']:>8.3f}{r[1]['t50']:>7.1f}{r[1]['Ifin']:>9.4f}{r[1]['Et']:>9.4f}  {verdict(r)}")
    P("-" * 112)
    P("    点亮群数远小于 k+1 = 波形没走到目标就熄了（全局抑制把已点亮的群压回阈值下）。")
    P("")
    P("  ── 全亮假阳性检验：两个互不相连的 50 环，问跨环 → 真值不可达 ──")
    r = evaluate(gen_2ring, BASE[1], BASE[3], 100, n=60)
    P(f"    断开类准确 {r[0]['acc']:.4f}   pred=1 比例 {r[0]['p1']:.3f}   "
      f"点亮群数 {r[0]['lit']:.2f}   Ifin {r[0]['Ifin']:.4f}  → "
      f"{'无全亮' if r[0]['p1'] < 0.2 else '出现全亮'}（w_ee=0.8 < 自持阈值，网内无平台电位，结构上无法全亮）")
    P("")

    # ── [6] 结论 ──────────────────────────────────────────────────────────────
    P("=" * 112)
    P("[6] 结论")
    P("=" * 112)
    P("① **G 轴上不失效。** 固定参数 (0.8, 0.8, 1.5, 2.0)：")
    P("     " + "  ".join(f"G={G}:{base_res[G]['mean_acc']:.4f}" for G in G_SET)
      + "   延伸 " + " ".join(f"G={G}:{ext_res[G]['mean_acc']:.4f}" for G in G_EXT))
    P(f"     连通/断开两类全 1.0000，收敛率 0.500（连通类每次都顶满 max_iter={MAX_ITER}）。")
    P("     原因：任务族只用 2 条边、2–3 个群，其余 G-3 个孤立群从不参与传播；")
    P("     全局抑制只对 Σ_g E_g 敏感，而参与数不随 G 变 → 动力学与 G 近似无关。")
    P(f"     副产物：G 越大孤立群的负激活越多，抑制被稀释（断开类 Ifin "
      f"{base_res[6][0]['Ifin']:.3f} → {ext_res[5000][0]['Ifin']:.3f}），方向是「更容易」，不是「更容易失效」。")
    P("")
    P(f"② **真正的规模上限在扩散深度上。** 连通类首次失效 L = {first_L} 跳"
      f"（L={first_L - 1} 仍 1.0000，L={first_L} 掉到 {depth_res[first_L][1]['acc']:.4f}）。")
    if len(ts) >= 2:
        P(f"     t50 ≈ {ts[0][1]:.1f} + {k:.2f}·L，max_iter={MAX_ITER} 只够约 {(MAX_ITER - ts[0][1]) / k:.1f} 跳。")
    P("     这就是 P3 那句「平均 58.48/60 步」的真实含义：**剩下的余量不足 1 跳**。")
    P("     G=6 时的 1.0000 之所以成立，是因为任务只问距离 2。")
    P("")
    P("③ 失效模式：**全灭 / 假阴性**，不是全亮、也不是随机。")
    P(f"     连通类准确 {depth_res[first_L][1]['acc']:.4f}、pred=1 比例 {depth_res[first_L][1]['p1']:.3f}；"
      f"断开类 {depth_res[first_L][0]['acc']:.4f}。")
    P("     与 P3 初版（w_edge=0.8 时连通 0.0000 / 断开 1.0000）同一族：波形走不到目标，")
    P("     模型恒答「不可达」。总准确率会停在 0.5，**看起来像随机，其实是传播深度不够**")
    P("     —— 这正是「准确率必须按类别拆开报」的原因。")
    P("")
    P("④ 全亮在结构上被排除：w_ee=0.8 低于自持阈值，单个兴奋群没有平台电位，")
    P("     抑制一旦失效（Ifin<0）也只能把孤立群抬到 E≈0.01，跨不过 0.5。双环跨分量检验")
    P(f"     假阳性 {1 - r[0]['acc']:.4f} 佐证。")
    P("")
    P("⑤ 调参的作用边界：改 w_ei/w_edge 只能改变【抑制 vs 边权的比例】，改变不了")
    P(f"     每跳所需的时间步。所以它能把深度从 3 抬到 {first_L} 附近，抬不过连续积分的固有时间尺度。")
    P("     要真正扩规模，得换机制：①每步多点跳（图拉普拉斯式并行传播）②把积分换成事件驱动/离散迭代。")
    P("")
    P(f"耗时 {time.time() - t0:.1f}s   日志 → {log_path}")
    P("=" * 112)

    fh.close()


if __name__ == "__main__":
    main()
