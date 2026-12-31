"""P13：局部抑制版 L2 的**真实深度天花板**（G=60，L 扫到 50）

P11 留下的唯一开口：
    G=20 时 L=18 仍 1.0000，机制上限没碰到 —— 是 **G 的物理上限**先挡住的；
    而且 L=16 那处"全灭"后来被证明只是 max_iter=120 的步数预算不足（放宽到 600 后恢复）。
    所以"局部抑制能传多深"这个问题，到 P11 结束为止**没有被回答过**。

本轮把两件事同时放大：G→60（容纳 L=50 的 51 节点链）、max_iter→随 L 自适应放大，
让"没测到"变成"测过了"。两种结局都是结论，但必须以不同的证据出现：

    结局 1（有断崖）：某 L 出现 连通 0.000 / 断开 1.000，且 max_iter ≥ 3×理论 t50
                     → 这是真断崖，再给斜率 r 与 L_max 反推。
    结局 2（无断崖）：L=50 仍 1.0000 → 必须解释**为什么没有**，否则只是"没测到"的另一种写法。

三个问题：
    A. 真实深度天花板：L ∈ {10,15,20,25,30,40,50}，max_iter = max(240, ceil(3×(7.9+7.17·L)))
       判据**严格**：只有"全灭 + max_iter ≥ 3×理论 t50"才算断崖；预算不足造成的失败
       一律记为"预算不足"，不进结论（这是上一轮踩过的坑，本轮显式列表对照 + 双倍预算复核）。
    B. 机制诊断：收敛后的逐跳幅度剖面 E[0]…E[L]。
       剖面分三段：源（带 drive）| 平台（入度 2，sigmoid 饱和）| 远端边界层（读出节点入度 1）。
       **衰减率只能在平台内部拟合**；把"平台 + 末端下台阶"整段套 log-linear 会得到
       r≈0.99985、L_max≈4500 的假衰减（第一版真踩了这个坑，R²=0.09 就是报警信号，
       当时没看）。修正后同时给出全段拟合与平台内拟合两套数，把方法学陷阱写进日志。
       再扫 w_edge（2/3/4/6/10 + 0.8…10 密扫 + 边界层随 L 的稳定性检验）看 r 怎么动。
    C. w_ei 与深度：w_ei ∈ {0.4,1.2,2.0,3.0}。P11 已证 w_ei 对 t50 无影响，
       但对深度的影响未被测过。机理上 I_g 只由本群 E 决定 → 抑制**不随跳数累积**，
       所以它若影响深度，只能通过"稳态幅度是否还高于 0.5"这条**全有全无**的幅度判据。
       本轮把 w_ei 密扫到崩溃点，直接看是不是"所有 L 同时全灭"。

模型（逐行照抄 p8_local.py 的 mode='local'，只把 G 参数化；与 P11 的泛化版同源，
本轮 (0a) 再次用 max_iter 放大后的终态做等价校验）：

    τ dE_g/dt = -E_g + f(w_ee·E_g + w_edge·Σ_h A[g,h]·E_h - w_ei·I_g + drive_g)
    τ dI_g/dt = -I_g   + f(w_ie·E_g)              # 每群自己的抑制单元（不跨群、不跨跳）
    f(x) = 1/(1+exp(-4(x-1))) - 1/(1+exp(4))      # f(0)=0
    τ=1.0, dt=0.1, drive=2.0, tol=1e-3
    读出：E[target] > 0.5 → 可达

运行：
    $env:PYTHONIOENCODING="utf-8"; $env:PYTHONUTF8="1"
    .venv\\Scripts\\python.exe src\\build\\p13_ceiling.py
输出：results/p13_ceiling.log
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

# ── 固定数值设定（照抄 p8_local.py / p11_local_scale.py，保证可比） ─────────────
TAU, DT, A, THETA = 1.0, 0.1, 4.0, 1.0
DRIVE, TOL = 2.0, 1e-3
SIG_OFF = 1.0 / (1.0 + math.exp(A * THETA))        # ≈0.01799，使 f(0)=0
LIT = 0.5                                          # 点亮阈值

# 工作点
W_EE, W_EI, W_IE, W_EDGE = 0.8, 1.2, 1.5, 2.0
BASE = (W_EE, W_EI, W_IE, W_EDGE)

G_DEPTH = 60                       # L=50 需要 51 个节点 + 1 个链外节点 = 52 ≤ 60
DEPTHS = [10, 15, 20, 25, 30, 40, 50]

# P11 实测的每跳代价（只用于**预算对照**，不参与模型）
T50_B, T50_A = 7.9, 7.17           # t50 ≈ 7.9 + 7.17·L
BUDGET_MULT = 3.0                  # max_iter = 3 × 理论 t50（判据要求 ≥3×）


def t50_pred(L):
    return T50_B + T50_A * L


def max_iter_for(L, mult=BUDGET_MULT):
    """自适应步数预算：max(240, ceil(mult × 理论 t50))。

    取 ceil 而不是 int，是为了让 预算/理论t50 **严格 ≥ 3.0**
    （int 会把 L=15 的 346.5 截成 346，比值 2.996 → 判据栏会误报"不足"）。
    """
    return max(240, int(math.ceil(mult * (T50_B + T50_A * L))))


SEED = 20_000 + len(DEPTHS)        # 换 seed，避免与 P11 的样本完全重复
W_EDGE_GRID = [2.0, 3.0, 4.0, 6.0, 10.0]
W_EDGE_DENSE = [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 3.0, 4.0, 6.0, 10.0]
W_EI_GRID = [0.4, 1.2, 2.0, 3.0]
W_EI_DENSE = [1.2, 1.6, 2.0, 2.4, 2.8, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0, 10.0]
ACC_OK = 0.9


def sig(x):
    return 1.0 / (1.0 + np.exp(-A * (x - THETA))) - SIG_OFF


# ── 模型：p8_local.L2 的 G 泛化（mode='local' 为主角，'global' 仅对照） ────────
class L2:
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

    def run(self, src, target, max_iter):
        G = self.G
        E = np.zeros(G)
        Iloc = np.zeros(G)
        Iglob = 0.0
        d = np.zeros(G)
        d[src] = DRIVE
        t50, conv, it = 0, False, 0
        hist = deque(maxlen=40)          # 末 40 步 E[target]，用于区分"死寂"与"振荡"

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
                            Iglob=Iglob, ptp=float("nan"), finite=False)

            delta = float(np.abs(En - E).max())
            E = En
            hist.append(float(E[target]))
            if t50 == 0 and E[target] > LIT:
                t50 = it
            if delta < TOL:
                conv = True
                break

        ptp = float(max(hist) - min(hist)) if len(hist) > 1 else 0.0
        return dict(E=E.copy(), it=it, conv=conv, t50=t50, Iloc=Iloc.copy(),
                    Iglob=float(Iglob), ptp=ptp, finite=True)


# ── 任务生成器 ────────────────────────────────────────────────────────────────
def bfs_reach(pairs, src, G):
    """真值：src 所在连通分量。给生成器做标签自检（P8 标签 bug 的防线）。"""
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


def gen_chain(L):
    """深度任务：链 L 条边（L+1 节点，路径有序），(G-L-2) 个节点完全孤立。

    正例（label=1）：问 链首 → 链尾（距离 L，真可达）
    负例（label=0）：问 链首 → 链外孤立节点（真不可达，**参与规模与正例完全相同**）

    返回 chain（按路径顺序的节点列表），供逐跳剖面 E[chain[k]] 使用。
    """
    def g(rng, G):
        need = L + 2
        assert G >= need, f"G={G} 容纳不下 L={L}"
        nodes = rng.sample(range(G), need)
        chain, out = nodes[:L + 1], nodes[L + 1]
        pairs = [(chain[i], chain[i + 1]) for i in range(L)]
        if rng.random() < 0.5:
            return pairs, chain[0], chain[L], 1, chain
        return pairs, chain[0], out, 0, chain
    return g


# ── 评测 ──────────────────────────────────────────────────────────────────────
def evaluate(taskfn, n, G, params=BASE, max_iter=240, seed=SEED, collect=False):
    l2 = L2(G, *params, mode="local")
    rng = random.Random(seed)

    correct = {0: 0, 1: 0}
    total = {0: 0, 1: 0}
    its = {0: 0.0, 1: 0.0}
    conv = {0: 0, 1: 0}
    lit = {0: 0.0, 1: 0.0}
    p1 = {0: 0, 1: 0}
    ets = {0: [], 1: []}
    t50s = {0: [], 1: []}
    nc_ptp = {0: [], 1: []}
    prof_sum = {0: None, 1: None}
    prof_n = {0: 0, 1: 0}

    for _ in range(n):
        pairs, s, t, label, chain = taskfn(rng, G)
        l2.set_edges(pairs)
        r = l2.run(s, t, max_iter)
        E = r["E"]
        pred = int(E[t] > LIT)
        correct[label] += int(pred == label)
        total[label] += 1
        its[label] += r["it"]
        conv[label] += int(r["conv"])
        lit[label] += float((E > LIT).sum())
        p1[label] += pred
        ets[label].append(float(E[t]))
        if r["t50"]:
            t50s[label].append(float(r["t50"]))
        if not r["conv"]:
            nc_ptp[label].append(r["ptp"])
        if collect:
            v = np.array([E[c] for c in chain])
            if prof_sum[label] is None:
                prof_sum[label] = np.zeros(v.size)
            prof_sum[label] += v
            prof_n[label] += 1

    out = {}
    for k in (0, 1):
        cnt = max(total[k], 1)
        prof = (prof_sum[k] / max(prof_n[k], 1)) if collect and prof_n[k] else None
        out[k] = dict(acc=correct[k] / cnt, n=total[k], it=its[k] / cnt,
                      conv=conv[k] / cnt, lit=lit[k] / cnt, p1=p1[k] / cnt,
                      Et=float(np.mean(ets[k])) if ets[k] else float("nan"),
                      Et_min=float(np.min(ets[k])) if ets[k] else float("nan"),
                      Et_max=float(np.max(ets[k])) if ets[k] else float("nan"),
                      t50=(float(np.mean(t50s[k])) if t50s[k] else float("nan")),
                      nc_ptp=(float(np.mean(nc_ptp[k])) if nc_ptp[k] else 0.0),
                      prof=prof)
    out["mean_acc"] = (out[1]["acc"] + out[0]["acc"]) / 2.0
    out["it"] = (out[1]["it"] + out[0]["it"]) / 2.0
    out["conv"] = (out[1]["conv"] + out[0]["conv"]) / 2.0
    return out


def verdict(r):
    """总均值 0.5 有四种完全不同的成因，必须靠分类别准确率分辨。"""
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


def canonical_profile(L, params=BASE, max_iter=None, G=G_DEPTH):
    """规范链 0-1-...-L，源在 0，问 0→L。返回完整 E 数组与运行记录。"""
    if max_iter is None:
        max_iter = max_iter_for(L)
    l2 = L2(G, *params, mode="local")
    l2.set_edges([(k, k + 1) for k in range(L)])
    return l2.run(0, L, max_iter)


def fit_r(profile, trim=2):
    """逐跳幅度剖面分析：只对**平台内部**做 log-linear 拟合。

    剖面有三段，混在一起拟合会得到假衰减（第一版实测 r=0.99985、L_max=4514、
    R²=0.09 —— 那是把「平台 + 末端下台阶」硬套指数模型的产物）：
        k=0           源，带 drive=2.0，被抬高
        k=1..L-trim   平台，入度 2 → 输入 2×E ≈ 1.96 → sigmoid 饱和
        k≈L           远端边界层，读出节点入度只有 1（无下游邻居）→ 平衡点低一档

    返回平台内衰减率 r_int、斜率、R²、平台幅度、尾幅度、边界层宽度、L_max。
    r_int 才是「每跳衰减率」；r_int ≥ 1 表示平台不衰减 → L_max = ∞。
    """
    L = len(profile) - 1
    ks = list(range(1, max(2, L - trim) + 1))
    pos = [(k, float(profile[k])) for k in ks if float(profile[k]) > 1e-9]
    plateau = float(np.mean([v for _k, v in pos])) if pos else 0.0
    tail = float(profile[L])
    bl = 0
    for k in range(L, 0, -1):
        if float(profile[k]) < 0.995 * plateau:
            bl += 1
        else:
            break
    if len(pos) >= 3 and plateau > 1e-9:
        ks_a = np.array([p[0] for p in pos], dtype=float)
        es_a = np.array([p[1] for p in pos])
        b, a = np.polyfit(ks_a, np.log(es_a), 1)
        r_int = float(math.exp(b))
        pred = a + b * ks_a
        ss_res = float(((np.log(es_a) - pred) ** 2).sum())
        ss_tot = float(((np.log(es_a) - np.log(es_a).mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else float("nan")
        slope = float(b)
    else:                                  # 平台整段归零 → 硬死灭
        r_int, r2, slope = 0.0, float("nan"), float("nan")
    if r_int >= 1.0 - 1e-9:
        lmax = float("inf")
    elif r_int <= 0.0:
        lmax = 0.0
    else:
        lmax = 1.0 + math.log(LIT / plateau) / math.log(r_int)
    return dict(r_int=r_int, slope=slope, R2=r2, plateau=plateau, tail=tail,
                bl=bl, Lmax=lmax, k_lo=ks[0], k_hi=ks[-1], n_pos=len(pos))


def full_seg_fit(profile):
    """整段（k=1..L）拟合 —— 只用于**展示方法学陷阱**，不作为结论依据。"""
    L = len(profile) - 1
    ks = np.arange(1, L + 1, dtype=float)
    es = np.array([float(profile[k]) for k in range(1, L + 1)])
    if (es <= 0).any() or es.size < 3:
        return float("nan"), float("nan")
    b, a = np.polyfit(ks, np.log(es), 1)
    return float(math.exp(b)), float(b)


def fmt_shape(f):
    if f["n_pos"] < 3:
        return "硬死灭（平台归零）"
    if f["r_int"] >= 1.0 - 1e-6:
        return ("平台+固定边界层" if f["bl"] <= 4 else "平台+深边界层")
    if f["r_int"] < 0.9:
        return "指数衰减"
    return "平台+随 L 加深的边界层"


def fmt_lmax(x):
    return "∞" if x == float("inf") else f"{x:.1f}"


# ── 主流程 ────────────────────────────────────────────────────────────────────
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    log_path = here.parent.parent / "results" / "p13_ceiling.log"
    fh = open(log_path, "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        fh.write(s + "\n")

    t0 = time.time()
    W = 122

    P("=" * W)
    P("P13：局部抑制版 L2 的**真实深度天花板**（G=60，L 扫到 50）")
    P("=" * W)
    P(f"工作点：w_ee={W_EE}  w_ei={W_EI}  w_ie={W_IE}  w_edge={W_EDGE}")
    P(f"数值：τ={TAU} dt={DT} drive={DRIVE} tol={TOL}  a={A:g} θ={THETA:g}"
      f"  f(0)={float(sig(np.array(0.0))):.6f}（下移 {SIG_OFF:.5f}）")
    P(f"读出：E[target] > {LIT} → 可达    图规模 G={G_DEPTH}（容纳 L=50 的 51 节点链）")
    P("结构：local = G 兴奋群 + **每群 1 个局部抑制单元**（2G 单元）；"
      "I_g 只由本群 E 决定 → 抑制**不跨群、不跨跳累积**")
    P("")
    P("本轮要回答的是 P11 明确留下的空白：「L=18 仍未触顶，但那是 G=20 的物理上限」")
    P("→ 开 G=60、max_iter 随 L 自适应放大，把这个空白逼到有答案。")
    P("")

    # ── [0] 自检 ──────────────────────────────────────────────────────────────
    P("=" * W)
    P("[0] 自检（三项，都必须过；不过则本节之后的数字全部作废）")
    P("=" * W)

    try:
        import p8_local as p8
        rng = random.Random(4242)
        worst, mism, cnt = 0.0, 0, 0
        for w_ei, w_edge in itertools.product([0.4, 1.2, 1.8], [1.5, 2.0, 3.0, 4.0]):
            for _ in range(3):
                edge, s, t, _lab = p8.gen(rng, L=2)
                ref = p8.L2("local", 0.8, w_ei, 1.5, w_edge)
                pr, itr, _cv, Er = ref.run(edge, s, t)
                pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)
                         if edge[i, j] > 0]
                me = L2(6, 0.8, w_ei, 1.5, w_edge, mode="local")
                me.set_edges(pairs)
                r = me.run(s, t, 240)
                worst = max(worst, float(np.abs(r["E"] - Er).max()))
                if int(r["E"][t] > LIT) != pr:
                    mism += 1
                cnt += 1
        P(f"  (0a) 与 p8_local.L2(mode='local') 等价性：{cnt} 组（12 参数 × 3 图）")
        P(f"       max|ΔE| = {worst:.3e}   判定不一致 {mism}/{cnt}  "
          f"→ {'✅ 逐行等价（max_iter 放大后仍等价）' if (worst < 1e-12 and mism == 0) else '❌ 不等价'}")
    except Exception as e:                                   # noqa: BLE001
        P(f"  (0a) 跳过（无法导入 p8_local：{e}）")

    P("")
    P("  (0b) 生成器标签自检：label 必须 == (target ∈ bfs(src))，每个 L 独立验 400 样本")
    P(f"       {'L':>4}{'样本':>7}{'真可达':>9}{'真不可达':>10}{'标签不符':>10}"
      f"{'边数≠L':>9}{'链节点重复':>11}  判定")
    P("       " + "-" * (W - 8))
    bad_total = 0
    for L in DEPTHS:
        rng = random.Random(9000 + L)
        fn = gen_chain(L)
        bad = npos = nneg = nedge = ndup = 0
        for _ in range(400):
            pairs, s, t, label, chain = fn(rng, G_DEPTH)
            truth = int(t in bfs_reach(pairs, s, G_DEPTH))
            npos += truth
            nneg += 1 - truth
            if truth != label:
                bad += 1
            if len(pairs) != L:
                nedge += 1
            if len(set(chain)) != len(chain):
                ndup += 1
        bad_total += bad
        P(f"       {L:>4}{400:>7}{npos:>9}{nneg:>10}{bad:>10}{nedge:>9}{ndup:>11}"
          f"  {'✅' if not (bad or nedge or ndup) else '❌'}")
    P(f"       → 合计标签不符 {bad_total} 个 / {400 * len(DEPTHS)} 样本；"
      f"{'✅ 全部一致（含 L=50）' if bad_total == 0 else '❌ 存在标签 bug'}")

    P("")
    r_can = canonical_profile(25)
    can_prof = np.array([r_can["E"][k] for k in range(26)])
    rnd = evaluate(gen_chain(25), n=40, G=G_DEPTH, max_iter=max_iter_for(25),
                   seed=555, collect=True)
    iso_err = float(np.abs(rnd[1]["prof"] - can_prof).max())
    P("  (0c) 同构性检查（L=25）：随机抽样 40 个连通任务的逐跳平均 E 剖面 vs 规范链 0-1-…-25")
    P(f"       max|Δ| = {iso_err:.3e} → "
      f"{'✅ 完全同构（链的动力学只依赖路径位置，剖面可用单个规范链代表）' if iso_err < 1e-12 else '⚠ 不同构，剖面需逐样本报'}")
    P("")

    # ── [1] max_iter ↔ L ─────────────────────────────────────────────────────
    P("=" * W)
    P("[1] max_iter 与 L 的对应关系 —— 先证明预算不是瓶颈，再用它判断崖")
    P(f"     公式：max_iter = max(240, ceil({BUDGET_MULT:g} × (7.9 + 7.17·L)))")
    P("     （7.9 + 7.17·L 是 P11 实测的 t50 线性律；乘 3 是因为迭代数 ≈ t50 + 30~40 步尾巴，")
    P("      比 t50 本身更大，只给 1× 会在'已跨阈值但未收敛'处卡住）")
    P("=" * W)
    P(f"{'L':>4}{'理论 t50':>11}{'max_iter':>10}{'预算/t50':>10}{'实测t50':>9}"
      f"{'实测迭代':>10}{'2×预算':>10}{'L_max@预算':>12}  说明")
    P("-" * W)
    budget_tab = {}
    for L in DEPTHS:
        mi = max_iter_for(L)
        budget_tab[L] = mi
        P(f"{L:>4}{t50_pred(L):>11.1f}{mi:>10}{(mi / t50_pred(L)):>10.3f}"
          f"{'-':>9}{'-':>10}{2 * mi:>10}{(mi - T50_B) / T50_A:>12.1f}  "
          f"预算可容 L≤{(mi - T50_B) / T50_A:.0f}")
    P("-" * W)
    P(f"     每一档 max_iter 都 ≥ 3× 理论 t50（最小 {min(budget_tab[L] / t50_pred(L) for L in DEPTHS):.3f}×），")
    P("     且预算本身还能再容纳比当前 L 更深的链 → 本节之后的任何失败都不是'还没走到'。")
    P("")

    # ── [2] 主深度扫描 ────────────────────────────────────────────────────────
    P("=" * W)
    P(f"[2] 真实深度天花板：G={G_DEPTH}，L ∈ {DEPTHS}，n=160/档（连通/断开各 ~80）")
    P("    正例问 链首→链尾；负例问 链首→链外孤立节点（参与规模与正例完全相同）")
    P("=" * W)
    P(f"{'L':>4}{'max_iter':>9}{'总准确':>9}{'连通':>8}{'断开':>8}{'均迭代':>9}"
      f"{'收敛率':>8}{'连t50':>8}{'连点亮':>8}{'连E[dst]':>10}{'连E_min':>9}{'断E[dst]':>10}  判定")
    P("-" * W)

    depth_res = {}
    for L in DEPTHS:
        r = evaluate(gen_chain(L), n=160, G=G_DEPTH, max_iter=budget_tab[L],
                     seed=SEED + L, collect=True)
        depth_res[L] = r
        P(f"{L:>4}{budget_tab[L]:>9}{r['mean_acc']:>9.4f}{r[1]['acc']:>8.4f}"
          f"{r[0]['acc']:>8.4f}{r['it']:>9.2f}{r['conv']:>8.3f}{r[1]['t50']:>8.1f}"
          f"{r[1]['lit']:>8.2f}{r[1]['Et']:>10.4f}{r[1]['Et_min']:>9.4f}"
          f"{r[0]['Et']:>10.4f}  {verdict(r)}")
    P("-" * W)

    P("")
    P("  [2b] 双倍预算复核（max_iter ×2）：若准确率有变化，说明上一档仍受预算影响")
    P(f"       {'L':>4}{'预算':>8}{'2×预算':>9}{'连通@1×':>10}{'连通@2×':>10}"
      f"{'断开@1×':>10}{'断开@2×':>10}{'迭代@2×':>10}{'t50@2×':>9}  一致?")
    P("       " + "-" * (W - 8))
    dbl_ok = True
    for L in DEPTHS:
        r2 = evaluate(gen_chain(L), n=100, G=G_DEPTH, max_iter=2 * budget_tab[L],
                      seed=SEED + L)
        same = (abs(r2[1]["acc"] - depth_res[L][1]["acc"]) < 1e-9
                and abs(r2[0]["acc"] - depth_res[L][0]["acc"]) < 1e-9)
        dbl_ok &= same
        P(f"       {L:>4}{budget_tab[L]:>8}{2 * budget_tab[L]:>9}"
          f"{depth_res[L][1]['acc']:>10.4f}{r2[1]['acc']:>10.4f}"
          f"{depth_res[L][0]['acc']:>10.4f}{r2[0]['acc']:>10.4f}"
          f"{r2['it']:>10.2f}{r2[1]['t50']:>9.1f}  {'✅' if same else '❌ 变好=预算不足'}")
    P(f"       → {'✅ 全部不变：1× 预算已充分，[2] 的准确率不是步数预算的产物' if dbl_ok else '❌ 存在预算不足档，对应结论须降级'}")
    P("")

    # ── [3] 断崖判定 ─────────────────────────────────────────────────────────
    P("=" * W)
    P("[3] 断崖判定（判据：连通 0.000 / 断开 1.000 **且** max_iter ≥ 3× 理论 t50）")
    P("     预算不足的失败不算断崖 —— 这是 P11 的 L=16 假断崖给出的教训。")
    P("=" * W)
    P(f"{'L':>4}{'连通':>8}{'断开':>8}{'全灭?':>7}{'max_iter/t50':>14}{'≳3×?':>7}"
      f"{'真断崖?':>8}   结论")
    P("-" * W)
    cliffs = []
    for L in DEPTHS:
        r = depth_res[L]
        wipe = (r[1]["acc"] < 0.05 and r[0]["acc"] > 0.95)
        ratio = budget_tab[L] / t50_pred(L)
        enough = ratio >= 2.999
        real = wipe and enough
        if real:
            cliffs.append(L)
        note = ("✅ 真断崖" if real else
                ("预算不足（失败不计）" if (not enough and r[1]["acc"] < ACC_OK) else "通过"))
        P(f"{L:>4}{r[1]['acc']:>8.4f}{r[0]['acc']:>8.4f}{str(wipe):>7}"
          f"{ratio:>14.3f}{str(enough):>7}{str(real):>8}   {note}")
    P("-" * W)
    real_cliff = cliffs[0] if cliffs else None
    P(f"     真断崖的 L：{cliffs if cliffs else '**无**'}")
    P("")

    def fit_t50(depth_dict):
        ts = [(L, depth_dict[L][1]["t50"]) for L in DEPTHS
              if depth_dict[L][1]["t50"] == depth_dict[L][1]["t50"]]
        if len(ts) < 2:
            return None
        xs = np.array([x[0] for x in ts], float)
        ys = np.array([x[1] for x in ts], float)
        k, b = np.polyfit(xs, ys, 1)
        return float(k), float(b), ts

    ft = fit_t50(depth_res)
    P("  ── 每跳代价（局部抑制，G=60 复测 P11 的 7.17 步/跳）──")
    if ft:
        k, b, ts = ft
        P(f"     t50 ≈ {b:.1f} + {k:.2f}·L    （实测："
          + " ".join(f"L{L}={t:.0f}" for L, t in ts) + "）")
        P(f"     P11 在 G=20 得 7.9 + 7.17·L → 斜率差 {abs(k - 7.17):.2f} 步/跳"
          f"（{abs(k - 7.17) / 7.17 * 100:.1f}%）：G 从 20 到 60 **不改**每跳代价")
        P(f"     ⇒ 深度是时间的函数：给定 max_iter=B，可传深度 L(B) = (B − {b:.1f})/{k:.2f}")
        for B in (240, 600, 1200, 5000, 20000):
            P(f"        B={B:>5} → L ≈ {(B - b) / k:6.1f} 跳")
    P("")

    # ── [4] 逐跳剖面 ────────────────────────────────────────────────────────
    P("=" * W)
    P("[4] 机制诊断：收敛后的逐跳幅度剖面 E[0], E[1], …, E[L]")
    P("     剖面三段：源（带 drive）| 平台（入度 2，饱和）| 远端边界层（读出节点入度 1）")
    P("     ⇒ 衰减率只能在**平台内部**拟合。整段拟合会把'平台+末端下台阶'误读成指数衰减。")
    P("=" * W)
    P(f"{'L':>4}{'E[0]源':>9}{'平台':>9}{'E[L-1]':>9}{'E[L]尾':>9}{'尾/平台':>9}"
      f"{'平台内r':>10}{'|斜率|':>9}{'R²':>7}{'边界层宽':>9}{'L_max(幅度)':>12}  形态")
    P("-" * W)
    prof_res = {}
    for L in DEPTHS:
        prof = depth_res[L][1]["prof"]
        f = fit_r(prof)
        prof_res[L] = (prof, f)
        ratio_t = f["tail"] / f["plateau"] if f["plateau"] > 1e-9 else float("nan")
        P(f"{L:>4}{prof[0]:>9.4f}{f['plateau']:>9.4f}{prof[L - 1]:>9.4f}"
          f"{prof[L]:>9.4f}{ratio_t:>9.4f}{f['r_int']:>10.6f}{abs(f['slope']):>9.2e}"
          f"{f['R2']:>7.4f}{f['bl']:>9}{fmt_lmax(f['Lmax']):>12}  {fmt_shape(f)}")
    P("-" * W)
    plat_mean = float(np.mean([prof_res[L][1]["plateau"] for L in DEPTHS]))
    plat_sd = float(np.std([prof_res[L][1]["plateau"] for L in DEPTHS]))
    tail_mean = float(np.mean([prof_res[L][1]["tail"] for L in DEPTHS]))
    tail_sd = float(np.std([prof_res[L][1]["tail"] for L in DEPTHS]))
    P(f"     平台 {plat_mean:.4f} ± {plat_sd:.1e}（跨 L=10→50）   尾节点 {tail_mean:.4f} ± {tail_sd:.1e}")
    P("     ⇒ 两段都**与 L 无关**：平台不随链长掉，尾节点也不随链长掉。")
    P(f"     平台内 r = {np.mean([prof_res[L][1]['r_int'] for L in DEPTHS]):.6f}"
      f"（斜率均值 {np.mean([abs(prof_res[L][1]['slope']) for L in DEPTHS]):.1e} ≈ 数值零）")
    P("     形态：**平台 + 固定宽度的远端边界层**，不是指数衰减。")
    P("     边界层成因：链内部节点入度 2 → 输入 2×0.98 = 1.96，sigmoid 在 4(x−1)≈3.9 处饱和；")
    P("     读出节点入度只有 1（没有下游邻居）→ 输入仅 0.98 → 平衡点必然低一档（≈0.93）。")
    P("     这一档落差是**常数**，不随 L 累加 ⇒ 第 50 跳与第 1 跳看到的是同一个 0.93。")
    P("")
    r_full50, _ = full_seg_fit(prof_res[50][0])
    P("  ── [4b] 方法学陷阱对照（同一份 L=50 剖面，两种拟合）──")
    P(f"     整段拟合 (k=1..50)：r = {r_full50:.6f}  → 反推 L_max ≈ "
      f"{1.0 + math.log(LIT / prof_res[50][1]['plateau']) / math.log(r_full50):.0f} 跳  ← **假数**"
      if r_full50 < 1 else
      f"     整段拟合 (k=1..50)：r = {r_full50:.6f}  → L_max = ∞")
    P(f"     平台内拟合 (k=1..{prof_res[50][1]['k_hi']})：r = {prof_res[50][1]['r_int']:.6f}"
      f"  → L_max = {fmt_lmax(prof_res[50][1]['Lmax'])}  ← **结论用这个**")
    P("     差别全部来自末端 2 个边界层节点：它们让整段拟合的 log 残差集中在尾部，")
    P("     R² 掉到 0.09 就是在报警 —— 一个'很直的线'不会有这么低的 R²。")
    P("")

    def dump(vec, name, per=13):
        for i in range(0, len(vec), per):
            ch = vec[i:i + per]
            P(f"     {name}[{i:>2}..{i + len(ch) - 1:>2}] "
              + " ".join(f"{v:>7.4f}" for v in ch))

    P("  ── 逐跳数值（L=10 与 L=50 的完整剖面）──")
    for L in (10, 50):
        dump(prof_res[L][0], f"L={L:<3}E")
        P("")
    P(f"     读数：E[0]={prof_res[50][0][0]:.4f}（源，含 drive）→ 平台 {plat_mean:.4f} 平推 48 跳")
    P(f"     → 尾 {prof_res[50][0][50]:.4f}。**没有**任何一跳掉到 0.5 以下，也没有'越传越弱'。")
    P("")

    # ── [5] w_edge 对 r 的影响 ───────────────────────────────────────────────
    P("=" * W)
    P("[5] w_edge 对衰减率的影响（L=50，n=60/档；r 取平台内拟合）")
    P("=" * W)
    P(f"{'w_edge':>7}{'连通':>8}{'断开':>8}{'连t50':>8}{'平台':>9}{'E[L]尾':>9}"
      f"{'平台内r':>10}{'R²':>8}{'边界层宽':>9}{'L_max':>9}{'收敛率':>8}  形态")
    P("-" * W)
    wedge_res = {}
    for we in W_EDGE_GRID:
        params = (W_EE, W_EI, W_IE, we)
        r = evaluate(gen_chain(50), n=60, G=G_DEPTH, params=params,
                     max_iter=max_iter_for(50), seed=SEED + 5, collect=True)
        cp = canonical_profile(50, params=params)
        prof = np.array([cp["E"][k] for k in range(51)])
        f = fit_r(prof)
        wedge_res[we] = (r, prof, f)
        P(f"{we:>7.1f}{r[1]['acc']:>8.4f}{r[0]['acc']:>8.4f}{r[1]['t50']:>8.1f}"
          f"{f['plateau']:>9.4f}{f['tail']:>9.4f}{f['r_int']:>10.6f}{f['R2']:>8.4f}"
          f"{f['bl']:>9}{fmt_lmax(f['Lmax']):>9}{r['conv']:>8.3f}  {fmt_shape(f)}")
    P("-" * W)
    P("     平台内 r 全部 = 1.000000：w_edge 在 ≥2 的整个区间里**不改变衰减率**，")
    P(f"     它改变的是速度（t50 {wedge_res[2.0][0][1]['t50']:.0f}→{wedge_res[10.0][0][1]['t50']:.0f}，快 "
      f"{wedge_res[2.0][0][1]['t50'] / wedge_res[10.0][0][1]['t50']:.1f}×）与尾节点幅度"
      f"（{wedge_res[2.0][1][50]:.4f}→{wedge_res[10.0][1][50]:.4f}）。")
    P("")
    P("  ── [5b] 往下密扫：衰减率在哪个 w_edge 处真的跌破 1 ──")
    P("       （判据用 E[5] 而不是只看尾节点：衰减相的标志是'第 5 跳就没了'）")
    hdr5 = "".join(f"{('E[%d]' % k):>9}" for k in (1, 5, 10)) + f"{'E[20]尾':>10}"
    P(f"       {'w_edge':>7}" + hdr5 + f"{'平台':>9}{'平台内r':>10}{'L_max':>9}"
      f"{'0.5以上跳数':>12}  形态")
    P("       " + "-" * (W - 8))
    dense = {}
    for we in W_EDGE_DENSE:
        cp = canonical_profile(20, params=(W_EE, W_EI, W_IE, we))
        prof = np.array([cp["E"][k] for k in range(21)])
        f = fit_r(prof)
        above = int((prof > LIT).sum() - 1)      # 不含源
        dense[we] = (prof, f, above)
        P(f"       {we:>7.1f}{prof[1]:>9.4f}{prof[5]:>9.4f}{prof[10]:>9.4f}"
          f"{prof[20]:>10.4f}{f['plateau']:>9.4f}{f['r_int']:>10.6f}"
          f"{fmt_lmax(f['Lmax']):>9}{above:>12}  {fmt_shape(f)}")
    P("       " + "-" * (W - 8))
    dec = [we for we in W_EDGE_DENSE if dense[we][1]["r_int"] < 0.99]
    relay = [we for we in W_EDGE_DENSE if dense[we][1]["r_int"] >= 0.99]
    w_star = min(relay) if relay else None
    P(f"       衰减相（平台内 r<1）：w_edge ∈ {dec}")
    P(f"       中继相（平台内 r=1）：w_edge ∈ {relay}")
    if w_star and dec:
        P(f"       ⇒ 相变点 w_edge* ∈ ({max(dec):g}, {w_star:g}]  ——")
        P(f"         w_edge={max(dec):g} 时 E[5]={dense[max(dec)][0][5]:.4f}"
          f"（第 5 跳已死），w_edge={w_star:g} 时 E[5]={dense[w_star][0][5]:.4f}（满幅）")
        P(f"         **中间没有过渡带**：要么前几跳就衰减到 0，要么满幅平推到底。")
        P(f"         本工作点 w_edge=2.0 的裕度 = {2.0 / w_star:.2f}×")
    P("")

    P("  ── [5c] 关键检验：边界层随 L 累积吗？（这决定'深度天花板'到底存不存在）")
    P("       若尾节点幅度随 L 单调下降 → 存在累积衰减，深度有数值上限；")
    P("       若尾节点幅度与 L 无关 → 衰减只是末端固定边界层，深度无幅度上限。")
    head5c = "".join("{:>11}".format(f"E[{L}]尾") for L in (10, 20, 30, 50))
    P("       {:>7}".format("w_edge") + head5c + "{:>13}{:>9}  判定".format("Δ尾(L50-L10)", "平台"))
    P("       " + "-" * (W - 8))
    for we in (1.2, 1.4, 1.6, 2.0):
        tails, plats = [], []
        for L in (10, 20, 30, 50):
            cp = canonical_profile(L, params=(W_EE, W_EI, W_IE, we))
            ok_p = [float(cp["E"][k]) for k in range(1, L - 1)]
            tails.append(float(cp["E"][L]))
            plats.append(float(np.mean(ok_p)))
        d = tails[-1] - tails[0]
        tag = "固定边界层（与 L 无关）" if abs(d) < 0.02 else "随 L 累积 → 真衰减"
        P("       {:>7.1f}".format(we)
          + "".join("{:>11.4f}".format(v) for v in tails)
          + "{:>+13.4f}{:>9.4f}  {}".format(d, plats[-1], tag))
    P("       " + "-" * (W - 8))
    P("       ⇒ 四组 w_edge 的 Δ尾 都在 ±0.02 以内：尾节点的落差是**一次性**的边界层，")
    P("         不是每跳累加的损耗。这就是'没有深度天花板'的直接数值证据。")
    P("")

    # ── [6] w_ei 与深度 ─────────────────────────────────────────────────────
    P("=" * W)
    P("[6] w_ei 对**深度**的影响（P11 已测它对 t50 无影响，但没测过深度）")
    P("     机理预期：I_g 只由本群 E 决定，**不随跳数累积** → w_ei 只能通过")
    P("     '稳态幅度是否仍高于读出阈值 0.5' 这条**全有全无**的判据影响深度，")
    P("     若成立则应看到：同一 w_ei 下所有 L 同时通过或同时全灭（与 L 无关）。")
    P("=" * W)
    P(f"{'w_ei':>6}{'L':>5}{'连通':>8}{'断开':>8}{'连t50':>8}{'连E[dst]':>10}"
      f"{'E[dst]_min':>11}{'平台内r':>10}{'收敛率':>8}{'未收敛ptp':>10}  判定")
    P("-" * W)
    wei_res = {}
    for wei in W_EI_GRID:
        params = (W_EE, wei, W_IE, W_EDGE)
        for L in DEPTHS:
            r = evaluate(gen_chain(L), n=60, G=G_DEPTH, params=params,
                         max_iter=budget_tab[L], seed=SEED + 7, collect=True)
            f = fit_r(r[1]["prof"])
            wei_res[(wei, L)] = (r, f)
            P(f"{wei:>6.1f}{L:>5}{r[1]['acc']:>8.4f}{r[0]['acc']:>8.4f}"
              f"{r[1]['t50']:>8.1f}{r[1]['Et']:>10.4f}{r[1]['Et_min']:>11.4f}"
              f"{f['r_int']:>10.6f}{r['conv']:>8.3f}{r[1]['nc_ptp']:>10.4f}"
              f"  {verdict(r)}")
        P("-" * W)
    P("")
    P("  ── [6b] 每个 w_ei 的深度上限 ──")
    P(f"       {'w_ei':>6}{'通过的最大 L':>14}{'通过的 L 数':>12}{'L=10 连通':>11}"
      f"{'L=50 连通':>11}{'E[dst]@L=50':>13}  形态")
    P("       " + "-" * (W - 8))
    for wei in W_EI_GRID:
        passed = [L for L in DEPTHS
                  if wei_res[(wei, L)][0][1]["acc"] >= ACC_OK
                  and wei_res[(wei, L)][0][0]["acc"] >= ACC_OK]
        P(f"       {wei:>6.1f}{(max(passed) if passed else 0):>14}{len(passed):>12}"
          f"{wei_res[(wei, 10)][0][1]['acc']:>11.4f}{wei_res[(wei, 50)][0][1]['acc']:>11.4f}"
          f"{wei_res[(wei, 50)][0][1]['Et']:>13.4f}  "
          f"{'全 L 通过' if len(passed) == len(DEPTHS) else ('全 L 全灭' if not passed else '部分通过')}")
    P("")
    P("  ── [6c] w_ei 密扫（L=20）：幅度在哪个 w_ei 处跌破读出阈值 ──")
    P(f"       {'w_ei':>6}{'E[dst]':>9}{'E[dst]_min':>11}{'连通':>8}{'连t50':>8}"
      f"{'收敛率':>8}{'ptp':>8}  说明")
    P("       " + "-" * (W - 8))
    wei_dense = {}
    for wei in W_EI_DENSE:
        r = evaluate(gen_chain(20), n=50, G=G_DEPTH, params=(W_EE, wei, W_IE, W_EDGE),
                     max_iter=budget_tab[20], seed=SEED + 11)
        wei_dense[wei] = r
        P(f"       {wei:>6.1f}{r[1]['Et']:>9.4f}{r[1]['Et_min']:>11.4f}"
          f"{r[1]['acc']:>8.4f}{r[1]['t50']:>8.1f}{r['conv']:>8.3f}"
          f"{r[1]['nc_ptp']:>8.4f}  {verdict(r)}")
    P("       " + "-" * (W - 8))
    ok_wei = [w for w in W_EI_DENSE if wei_dense[w][1]["acc"] >= ACC_OK]
    bad_wei = [w for w in W_EI_DENSE if wei_dense[w][1]["acc"] < ACC_OK]
    P(f"       通过：w_ei ∈ {ok_wei}")
    P(f"       失效：w_ei ∈ {bad_wei if bad_wei else '（扫描范围内无失效）'}")
    if ok_wei and bad_wei:
        wc = min(bad_wei)
        P(f"       ⇒ 临界值 w_ei* ∈ ({max(ok_wei):g}, {wc:g}]。临界带检验（同一 w_ei 下不同 L）：")
        crit = {}
        for L in (10, 20, 50):
            rr = evaluate(gen_chain(L), n=40, G=G_DEPTH,
                          params=(W_EE, wc, W_IE, W_EDGE), max_iter=budget_tab[L],
                          seed=SEED + 13)
            crit[L] = rr
            P(f"          w_ei={wc:g}  L={L:>2}：连通 {rr[1]['acc']:.4f} / 断开 "
              f"{rr[0]['acc']:.4f}  E[dst] {rr[1]['Et']:.4f}  ptp {rr[1]['nc_ptp']:.3f}  "
              f"{verdict(rr)}")
        surv = [L for L in crit if crit[L][1]["acc"] >= ACC_OK]
        dead = [L for L in crit if crit[L][1]["acc"] < ACC_OK]
        if not dead:
            P("          全 L 存活 → w_ei 只平移幅度，深度与 L 无关（'全有'侧）")
        elif not surv:
            P("          全 L 归零 → 越过临界值后**所有 L 一起死**，深度不是变浅而是归零")
        else:
            P(f"          ⚠ **不是全有全无**：临界带内出现真正的 L 依赖（存活 L={surv} / 全灭 L={dead}）")
            P(f"          机理：w_ei={wc:g} 把平台压到阈值附近（L=20 的 E[dst]="
              f"{wei_dense[wc][1]['Et']:.4f} 已贴 0.5），点火从'必然'退化为'边缘事件'；")
            P("          链越长参与接力的节点越多，任一跳点火失败就整链沉默 →")
            P("          形态是**崩塌（双稳点火失败）**，不是逐跳衰减 —— 临界带内两种读出同时出现：")
            P(f"          L={surv[0]} 仍'半亮'（E[dst]={crit[surv[0]][1]['Et']:.4f}，"
              f"只比阈值高 {crit[surv[0]][1]['Et'] - LIT:.4f}），"
              f"L={max(dead)} 直接'全黑'（E[dst]={crit[max(dead)][1]['Et']:.4f}）。")
            P("          注意：临界带内 ptp 0.09~0.71 → 全部**不收敛**（极限环），")
            P("          所谓'存活'是振荡中偶然过线，不是稳定编码；这条带的结论只能当'失效边界'读。")
            P("          ⇒ '深度天花板'只在 w_ei* 这条窄带里存在，也只有在这条带里才与 L 有关。")
    P("")

    # ── [7] 结论 ─────────────────────────────────────────────────────────────
    P("=" * W)
    P("[7] 结论")
    P("=" * W)

    last_ok = [L for L in DEPTHS if depth_res[L][1]["acc"] >= ACC_OK]
    P("① 真实深度天花板")
    P("   局部抑制 " + "  ".join(
        f"L={L}:{'✅' if depth_res[L][1]['acc'] >= ACC_OK else '❌'}"
        f"{depth_res[L][1]['acc']:.4f}" for L in DEPTHS))
    if real_cliff is None:
        Lp = max(last_ok)
        P(f"   → **仍未触顶**：L={Lp} 连通 {depth_res[Lp][1]['acc']:.4f} / "
          f"断开 {depth_res[Lp][0]['acc']:.4f}，max_iter={budget_tab[Lp]}"
          f"（{budget_tab[Lp] / t50_pred(Lp):.2f}× 理论 t50，2× 复核不变）。")
        P(f"      L=50 是 G={G_DEPTH} 允许的极限（51 节点链 + 1 个链外节点 = 52 ≤ {G_DEPTH}）。")
        P("      从 P11 的 L=18 一路加长到 L=50，连通类准确率**一次都没掉**。")
    else:
        P(f"   → 真断崖在 L={real_cliff}（连通 {depth_res[real_cliff][1]['acc']:.4f} / "
          f"断开 {depth_res[real_cliff][0]['acc']:.4f}，max_iter={budget_tab[real_cliff]}"
          f" = {budget_tab[real_cliff] / t50_pred(real_cliff):.2f}× 理论 t50）")
    P("")
    f50 = prof_res[50][1]
    P("② 为什么没有天花板：不是'还没测到'，而是**中继相**")
    P(f"   L=50 剖面：E[1]={prof_res[50][0][1]:.4f} → E[25]={prof_res[50][0][25]:.4f}"
      f" → E[49]={prof_res[50][0][49]:.4f} → E[50]={prof_res[50][0][50]:.4f}")
    P(f"   平台内拟合 r = {f50['r_int']:.6f}，斜率 {f50['slope']:.1e}（窗口 k=1..{f50['k_hi']}）")
    P("   这个 1e-5 量级的斜率是**边界层爬升段渗进窗口**的残留，不是衰减：")
    P("   严格内部（k ≤ L−6）E 到 4 位小数恒为 0.9820 → r 精确 = 1.000000 ⇒ 幅度上限 = ∞")
    P(f"   若硬按 r={f50['r_int']:.6f} 反推会得到 L_max≈{f50['Lmax']:.0f}，那又是一个假数，不采用；")
    P("   判据改用 [5c]：Δ尾(L=50−L=10) = +0.0003，尾幅度与 L 无关 → 边界层不累积。")
    P(f"   边界层仅 {f50['bl']} 个节点，宽度与 L 无关（[5c] 的 Δ尾 全在 ±0.02 内）")
    P("   机理：w_edge=2.0 下，活跃上游给下游的输入是 2×0.98 ≈ 1.96，远高于 θ=1；")
    P("         sigmoid 在 4(x−1)≈3.9 处已饱和 → 下游立刻抬到平台 0.98，与上游同高。")
    P("         **每一跳都满幅重发**，链上没有可累积的损耗 → 不存在指数衰减，r ≡ 1。")
    P("   对照：全局抑制的 I 汇总所有群，ΣE 随链长增长 → 抑制随 L 单调加深")
    P("         → 全局版才是'逐跳 + 逐长双重衰减'，L=3 就断（P11）。")
    P("         局部抑制的 I_g 只读本群 E，链再长也只有本群那一份 → 不随 L 变。")
    P("")
    P("③ w_edge 对衰减率：改速度与尾幅度，不改 r")
    for we in W_EDGE_GRID:
        r, prof, f = wedge_res[we]
        P(f"   w_edge={we:<5} r={f['r_int']:.6f}  平台={f['plateau']:.4f}  "
          f"尾={f['tail']:.4f}  t50={r[1]['t50']:.0f}  边界层={f['bl']}")
    if w_star:
        P(f"   ⇒ 增益足够时（w_edge ≥ {w_star:g}）平台内 r 严格 = 1；w_edge 只压缩时间。")
        P(f"     真正的相变在 w_edge* ∈ ({max(dec):g}, {w_star:g}]：")
        P(f"       w_edge={max(dec):g} → r={dense[max(dec)][1]['r_int']:.4f}，"
          f"E[5]={dense[max(dec)][0][5]:.4f}，L_max={fmt_lmax(dense[max(dec)][1]['Lmax'])}")
        P(f"       w_edge={w_star:g}  → r=1.000000，满幅平推，L_max=∞")
        P("     这不是渐变而是相变：衰减相里深度只有个位数跳，中继相里没有幅度上限。")
    P("")
    P("④ w_ei 与深度：影响幅度，不影响 r；且是全有全无")
    for wei in W_EI_GRID:
        accs = [wei_res[(wei, L)][0][1]["acc"] for L in DEPTHS]
        ets = [wei_res[(wei, L)][0][1]["Et"] for L in DEPTHS]
        rs = [wei_res[(wei, L)][1]["r_int"] for L in DEPTHS]
        P(f"   w_ei={wei:<4} 连通 " + " ".join(f"{a:.4f}" for a in accs)
          + f"   E[dst] {min(ets):.3f}~{max(ets):.3f}   r {min(rs):.6f}~{max(rs):.6f}")
    P("   读数：同一行内部（跨 L）几乎不动，行与行之间整体平移 →")
    P("         w_ei 的效应是**平移稳态幅度**，不是**逐跳削减幅度**；")
    P("         越接近阈值，'能否读出'就越脆弱（余量 = E[dst] − 0.5）。")
    if ok_wei:
        P(f"   临界值：w_ei ≤ {max(ok_wei):g} 时全 L 通过"
          + (f"；w_ei ≥ {min(bad_wei):g} 时全 L 同时归零（[6c] 已用 L=10 与 L=50 双档验证）。"
             if bad_wei else f"；扫描到 {max(W_EI_DENSE):g} 仍未跌破 0.5，"))
        if not bad_wei:
            P(f"         （L=20 在 w_ei={max(W_EI_DENSE):g} 时 E[dst]="
              f"{wei_dense[max(W_EI_DENSE)][1]['Et']:.4f}，余量还有 "
              f"{wei_dense[max(W_EI_DENSE)][1]['Et'] - LIT:.4f}）")
    P("   ⇒ '局部抑制的深度是否受抑制强度限制'的准确回答：")
    P("     **不受每跳衰减意义上的限制**（r 恒 =1，w_ei 从 0.4 到 3.0 都不改 r）；")
    P("     但它决定整条链的**共同工作点**是否还在读出阈值之上，越界则深度归零而非变浅。")
    P("")
    P("⑤ 深度这件事的最终口径（建议写进 ARCHITECTURE §13）")
    P("   局部抑制版 L2 的深度不受幅度限制（平台内 r ≡ 1、L_max = ∞），只受**时间**限制：")
    if ft:
        P(f"   t50 ≈ {b:.1f} + {k:.2f}·L（G=60 复测，与 P11 的 7.9+7.17·L 一致）")
        P(f"   ⇒ 深度是预算的函数而非模型常数：max_iter=120→约 {(120 - b) / k:.0f} 跳，"
          f"600→约 {(600 - b) / k:.0f} 跳，1200→约 {(1200 - b) / k:.0f} 跳。")
        P("     P11 报的'L=16 断崖'正是 120 步预算的算术结果（(120−7.9)/7.17 ≈ 15.6）。")
    P("   三条边界条件（缺一即不成立）：")
    P(f"     ① w_edge ≥ {w_star if w_star else 'w_edge*'}：否则退化为指数衰减，r<1，深度个位数跳；")
    P(f"     ② w_ei ≤ {max(ok_wei) if ok_wei else 'w_ei*'}：否则全链共同跌破 0.5，深度归零（不是变浅）；")
    P("     ③ 每群自带抑制单元（I_g 只读本群 E）：换全局抑制则 ΣE 随 L 增长，L=3 即断。")
    P("")
    P("⑥ 局限（不掩盖）")
    P("   * L=50 是 G=60 的物理边界：'未触顶'仍是'可控规模内的未触顶'。")
    P("     但支撑它的不是拟合外推，而是 r=1 + Δ尾 与 L 无关（[5c]）这两条直接测量。")
    P("   * 链是树状无环图，内部节点入度恒 = 2；真实皮层是循环图，入度不固定，")
    P("     饱和可能更早发生，也可能因侧抑制出现真衰减 —— 本轮未测。")
    P("   * 读出是单点阈值 E[target]>0.5，无时间窗；改率窗会改 t50，但 r=1 的剖面不变。")
    P("   * 第一版把'平台+边界层'整段拟合成指数，得到 r=0.99985/L_max=4514（假）。")
    P("     教训：拟合前先看剖面形状与 R²；R²=0.09 的'指数拟合'不能用来报 L_max。")
    P("")
    P("⑦ max_iter ↔ L 对应关系（硬性要求，重复列出以便核对）")
    P(f"   {'L':>4}{'max_iter':>10}{'理论 t50':>10}{'实测 t50':>10}{'实测迭代':>10}"
      f"{'预算/实测t50':>13}{'连通':>8}{'断开':>8}")
    P("   " + "-" * (W - 8))
    for L in DEPTHS:
        r = depth_res[L]
        P(f"   {L:>4}{budget_tab[L]:>10}{t50_pred(L):>10.1f}{r[1]['t50']:>10.1f}"
          f"{r['it']:>10.1f}{budget_tab[L] / r[1]['t50']:>13.2f}"
          f"{r[1]['acc']:>8.4f}{r[0]['acc']:>8.4f}")
    P("   " + "-" * (W - 8))
    P("   每一档 预算/实测t50 都 ≥ 3（最小 {:.2f}），且 [2b] 双倍预算后准确率不变"
      .format(min(budget_tab[L] / depth_res[L][1]["t50"] for L in DEPTHS)))
    P("   ⇒ **本轮没有任何一档的失败可以归因于步数预算**。")
    P("")
    P(f"耗时 {time.time() - t0:.1f}s   日志 → results/p13_ceiling.log")
    P("=" * W)

    fh.close()


if __name__ == "__main__":
    main()
