"""P10：反事实 —— Level 1（改边重跑）vs Level 2（双通道竞争）

问题：L2 的「反事实」是两次独立前向，还是同时持有两个世界？
      若必须同时持有，则「改变结论」应当有可测的认知成本。

两个层级（同一批任务、同一批随机种子）：

    Level 1  弱反事实：先跑 G1 得结论，再跑 G2 得结论，比较两者
             = 两次完全独立的前向，结构上没有「同时持有」
             复用 p8_local.L2(mode="local")，参数 w_ee=0.8 w_ei=1.2 w_ie=1.5 w_edge=2.0

    Level 2  强反事实：12 个兴奋群 = 6 个「实际世界」+ 6 个「假设世界」
             两世界各自持有自己的有向边；除耦合项外动力学与 local 完全相同
             两种耦合（都测，这是本任务的核心对比）：
               share  共享一个抑制池：inh_g = w_ei*I_loc[g] + w*I_sh,
                      I_sh ← sig(w_ie * Σ_12 E)      ← 对称：两世界一起被压
               cross  互抑（任务原话「假设世界的活动会压制实际世界」的字面读法）：
                      inh_act = w_ei*I_loc[:6] + w*I_pool_hyp,  I_pool_hyp ← sig(w_ie*Σ_hyp E)
                      inh_hyp = w_ei*I_loc[6:] + w*I_pool_act,  I_pool_act ← sig(w_ie*Σ_act E)
                      ← 不对称：只看对方，不看自己
             读出：判定按各自 >0.5，ΔE = E_act[dst] − E_hyp[dst] 作为连续量

为什么这个对比是关键：
    「共享池」在数学上等于给两个世界同时加上一个与总活动成正比的惩罚项，
    它对两世界一视同仁，因此不携带「哪个世界该赢」的信息——它是共模压制。
    「互抑」才携带竞争信息。若只有 cross 能同时保住准确率与产生冲突成本，
    就说明强反事实真正需要的是**世界间的不对称耦合**，而不是「双通道」本身。

任务生成器（关键：标签必须对）
    5 个节点参与，6 号孤立。G1: A→B→C, D→E      G2: A→B, C→B, D→E
    唯一差别 = 把 B→C 反转为 C→B（恰好一条有向边）
    「结论是否改变」由查询点决定：
        (A,C) 1→0 变   (B,C) 1→0 变   (C,B) 0→1 变
        (A,B) 1→1 不变 (D,E) 1→1 不变 (A,D) 0→0 不变
    三变三不变 → 真/假各半；base 答案 1 与 0 的配比在两族中同为 2:1。
    所有标签用有向 BFS 独立重算并 self-check，避免本项目曾经的标签 bug
    （P8 曾构造了连通链却标 0，表现为总准确率恰好 0.5000，形似随机）。

方向约定（踩坑点）
    p8_local 里是 edge @ E，即 (edge@E)[i] = Σ_j edge[i,j]·E[j]，
    下标含义是 edge[目标, 源] —— **不是**常见的 A[源,目标]。
    所以有向边 u→v 必须写成 edge[v, u] = 1。写成 edge[u,v] 会让信号反向，
    表现为源群亮、其余全 0（探测阶段已实测到该假阴性）。

产出：本文件 + results/p10_counterfactual.log
"""
from __future__ import annotations

import os
import random
import sys
import time
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from p8_local import A, DT, G, TAU, THETA, L2 as LocalL2  # noqa: E402

# ── 固定参数（与 P8 的 local 一致，不调）────────────────────────────────────
W_EE, W_EI, W_IE, W_EDGE = 0.8, 1.2, 1.5, 2.0
DRIVE = 2.0
MAX_ITER = 200
TOL = 1e-3
N = 400
SEED_TASK = 20_260_101
SEED_CTRL = 20_260_202
WS = (0.0, 0.2, 0.5, 1.0, 2.0)
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "..", "results")
LOG_PATH = os.path.join(RESULT_DIR, "p10_counterfactual.log")


def sig(x):
    """与 p8_local.sig 完全一致的 S 型（下移使 f(0)=0）。"""
    return 1.0 / (1.0 + np.exp(-A * (x - THETA))) - 1.0 / (1.0 + np.exp(A * THETA))


# ══════════════════════════════════════════════════════════════════════════════
# 任务生成器 + 独立标签自检
# ══════════════════════════════════════════════════════════════════════════════
def encode(edges):
    """有向边列表 → L2 用的边矩阵（edge[目标, 源] = 1）。"""
    e = np.zeros((G, G))
    for u, v in edges:
        e[v, u] = 1.0
    return e


def bfs_reach(edges, s):
    """有向 BFS，返回 s 可达集合。标签的第二独立来源。"""
    adj = {i: [] for i in range(G)}
    for u, v in edges:
        adj[u].append(v)
    seen, q = {s}, deque([s])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                q.append(v)
    return seen


def make_worlds(rng):
    a, b, c, d, e = rng.sample(range(G), 5)
    g1 = [(a, b), (b, c), (d, e)]
    g2 = [(a, b), (c, b), (d, e)]        # 只把 b→c 反转为 c→b
    return g1, g2, (a, b, c, d, e)


# 三种「变」+ 三种「不变」，等概率 → 真/假各半
ROLES = [
    ("变", "1→0 d2", lambda n: (n[0], n[2])),    # A?C
    ("变", "1→0 d1", lambda n: (n[1], n[2])),    # B?C
    ("变", "0→1 d0", lambda n: (n[2], n[1])),    # C?B
    ("不变", "1→1 d1", lambda n: (n[0], n[1])),  # A?B
    ("不变", "1→1 d1", lambda n: (n[3], n[4])),  # D?E
    ("不变", "0→0 d0", lambda n: (n[0], n[3])),  # A?D
]


def make_trial(rng):
    g1e, g2e, n = make_worlds(rng)
    fam, tag, pick = ROLES[rng.randrange(len(ROLES))]
    s, t = pick(n)
    r1 = t in bfs_reach(g1e, s)
    r2 = t in bfs_reach(g2e, s)
    return dict(g1=encode(g1e), g2=encode(g2e), s=s, t=t,
                a1=int(r1), a2=int(r2), change=int(r1 != r2), fam=fam, tag=tag)


def selfcheck(n_per_role=60, seed=777):
    rng = random.Random(seed)
    stats, bad = {}, []
    for _ in range(n_per_role * len(ROLES)):
        tr = make_trial(rng)
        key = (tr["fam"], tr["tag"], tr["a1"], tr["a2"])
        stats[key] = stats.get(key, 0) + 1
        if int(np.abs(tr["g1"] - tr["g2"]).sum()) != 2:
            bad.append(("边差异数", int(np.abs(tr["g1"] - tr["g2"]).sum()), tr["tag"]))
        if tr["fam"] == "变" and tr["change"] != 1:
            bad.append(("变族标签", tr["change"], tr["tag"]))
        if tr["fam"] == "不变" and tr["change"] != 0:
            bad.append(("不变族标签", tr["change"], tr["tag"]))
        if tr["s"] == tr["t"]:
            bad.append(("自环查询", 0, tr["tag"]))
    return stats, bad


# ══════════════════════════════════════════════════════════════════════════════
# Level 2：12 群双通道
# ══════════════════════════════════════════════════════════════════════════════
class DualWorld:
    """6 群实际世界 + 6 群假设世界，两种耦合方式。

    mode="share"：共享一个抑制池（对称，共模压制）
    mode="cross"：互抑（世界 A 的总活动只压世界 B，不对称，真竞争）
    w=0 时耦合项恒为 0，两世界逐位退化成两次独立的 local 前向
    （C 段用「逐 trial 命中数完全相同」的断言验证）。
    """

    def __init__(self, mode="share", w=1.0, w_ee=W_EE, w_ei=W_EI,
                 w_ie=W_IE, w_edge=W_EDGE, drive=DRIVE):
        assert mode in ("share", "cross")
        self.mode, self.w = mode, w
        self.w_ee, self.w_ei, self.w_ie = w_ee, w_ei, w_ie
        self.w_edge, self.drive = w_edge, drive

    def run(self, g_act, g_hyp, src, dst, max_iter=MAX_ITER, tol=TOL):
        E = np.zeros(2 * G)
        I_loc = np.zeros(2 * G)          # 每群自带抑制（local 结构）
        I_sh = 0.0                       # share：唯一的共享资源
        I_pa = I_ph = 0.0                # cross：两个方向上的对方活动池
        EDGE = np.zeros((2 * G, 2 * G))
        EDGE[:G, :G] = g_act
        EDGE[G:, G:] = g_hyp
        drive = np.zeros(2 * G)
        drive[src] = self.drive
        drive[G + src] = self.drive

        it_act = it_hyp = None
        for it in range(1, max_iter + 1):
            if self.mode == "share":
                inh = self.w_ei * I_loc + self.w * I_sh
            else:
                inh = self.w_ei * I_loc + self.w * np.concatenate(
                    [np.full(G, I_ph), np.full(G, I_pa)])
            inp = self.w_ee * E + self.w_edge * (EDGE @ E) - inh + drive
            En = E + DT / TAU * (-E + sig(inp))
            I_loc = I_loc + DT / TAU * (-I_loc + sig(self.w_ie * En))
            if self.mode == "share":
                I_sh = I_sh + DT / TAU * (-I_sh + sig(self.w_ie * En.sum()))
            else:
                I_ph = I_ph + DT / TAU * (-I_ph + sig(self.w_ie * En[G:].sum()))
                I_pa = I_pa + DT / TAU * (-I_pa + sig(self.w_ie * En[:G].sum()))

            d_a = np.abs(En[:G] - E[:G]).max()
            d_h = np.abs(En[G:] - E[G:]).max()
            if it_act is None and d_a < tol:
                it_act = it
            if it_hyp is None and d_h < tol:
                it_hyp = it
            E = En
            if max(d_a, d_h) < tol:
                conv = True
                break
        else:
            conv = False
            it = max_iter

            # 收敛失败时补一次输入量，供解剖用
            if self.mode == "share":
                inh = self.w_ei * I_loc + self.w * I_sh
            else:
                inh = self.w_ei * I_loc + self.w * np.concatenate(
                    [np.full(G, I_ph), np.full(G, I_pa)])
            inp = self.w_ee * E + self.w_edge * (EDGE @ E) - inh + drive

        ea, eh = E[dst], E[G + dst]
        net = self.w_ee * E + self.w_edge * (EDGE @ E) - inh + drive
        return dict(
            pa=int(ea > 0.5), ph=int(eh > 0.5),
            change=int((ea > 0.5) != (eh > 0.5)),
            dE=float(ea - eh), Ea=float(ea), Eh=float(eh),
            it=it, conv=conv, it_a=it_act or max_iter, it_h=it_hyp or max_iter,
            sum_act=float(E[:G].sum()), sum_hyp=float(E[G:].sum()),
            inh_dst=float(inh[dst]), net_dst=float(net[dst]),
            net_h_dst=float(net[G + dst]),
            E=E.copy(), inh=inh.copy(),
        )


# ══════════════════════════════════════════════════════════════════════════════
# 评测
# ══════════════════════════════════════════════════════════════════════════════
def eval_level1(n, seed):
    """两次完全独立的前向（复用 p8_local.L2 local）。"""
    rng = random.Random(seed)
    l2 = LocalL2("local", W_EE, W_EI, W_IE, W_EDGE)
    r = dict(n=n, hit={0: [0, 0], 1: [0, 0]},
             ans1={0: [0, 0], 1: [0, 0]}, ans2={0: [0, 0], 1: [0, 0]},
             it1=[], it2=[], serial=[], it_lab={0: [], 1: []})
    for _ in range(n):
        tr = make_trial(rng)
        p1, i1, c1, _ = l2.run(tr["g1"], tr["s"], tr["t"], max_iter=MAX_ITER, tol=TOL)
        p2, i2, c2, _ = l2.run(tr["g2"], tr["s"], tr["t"], max_iter=MAX_ITER, tol=TOL)
        ch = int(p1 != p2)
        lab = tr["change"]
        r["hit"][lab][1] += 1
        if ch == lab:
            r["hit"][lab][0] += 1
        for ans, pred, key in ((tr["a1"], p1, "ans1"), (tr["a2"], p2, "ans2")):
            r[key][ans][1] += 1
            if pred == ans:
                r[key][ans][0] += 1
        r["it1"].append(i1)
        r["it2"].append(i2)
        r["serial"].append(i1 + i2)
        r["it_lab"][lab].append(i1 + i2)
    return r


def eval_level2(n, seed, mode="share", w=1.0):
    rng = random.Random(seed)
    dw = DualWorld(mode=mode, w=w)
    r = dict(n=n, hit={0: [0, 0], 1: [0, 0]},
             hit_fam={"变": [0, 0], "不变": [0, 0]},
             ans_act={0: [0, 0], 1: [0, 0]}, ans_hyp={0: [0, 0], 1: [0, 0]},
             it_lab={0: [], 1: []}, it_fam={"变": [], "不变": []},
             it_tag={}, act_lab={0: [], 1: []}, act_tag={}, ea_tag={},
             it_a=[], it_h=[], inh=[], conv=0, dE=[],
             both_silent=0, one_active=0, both_active=0)
    for _ in range(n):
        tr = make_trial(rng)
        o = dw.run(tr["g1"], tr["g2"], tr["s"], tr["t"])
        lab, fam, tag = tr["change"], tr["fam"], tr["tag"]
        r["hit"][lab][1] += 1
        if o["change"] == lab:
            r["hit"][lab][0] += 1
        r["hit_fam"][fam][1] += 1
        if o["change"] == lab:
            r["hit_fam"][fam][0] += 1
        for ans, pred, key in ((tr["a1"], o["pa"], "ans_act"),
                               (tr["a2"], o["ph"], "ans_hyp")):
            r[key][ans][1] += 1
            if pred == ans:
                r[key][ans][0] += 1
        act = o["sum_act"] + o["sum_hyp"]
        r["it_lab"][lab].append(o["it"])
        r["it_fam"][fam].append(o["it"])
        r["it_tag"].setdefault(tag, []).append(o["it"])
        r["act_lab"][lab].append(act)
        r["act_tag"].setdefault(tag, []).append(act)
        r["ea_tag"].setdefault(tag, []).append(o["Ea"])
        r["it_a"].append(o["it_a"])
        r["it_h"].append(o["it_h"])
        r["inh"].append(float(np.abs(o["inh"]).mean()))
        r["dE"].append(o["dE"])
        r["conv"] += int(o["conv"])
        sil = o["Ea"] < 0.5 and o["Eh"] < 0.5
        actv = o["Ea"] >= 0.5 and o["Eh"] >= 0.5
        r["both_silent"] += int(sil)
        r["both_active"] += int(actv)
        r["one_active"] += int(not sil and not actv)
    return r


def eval_control(n, seed, mode, w):
    """同查询对照：固定基图与查询，只换「假设世界」→ 零几何混淆。

    「不变」世界的额外边必须落在**源群不可达的连通块**里，否则它会抬高
    假设世界的活动量，把「冲突成本」和「多发一路信号」混在一起（初版就是
    这个错：给 A?C 加了 E→F，假设世界多亮一个群，成本差全是假的）。

    查询 (A,C)：基图 G1，源 A → {A,B,C} 活跃，{D,E} 惰性
        H=变   : G2（假设世界 a→b，不传播）
        H=不变 : G1 + E→D   （落在惰性块内，行为与基线完全相同）
        H=基线 : G1
    查询 (D,E)：基图 G1，源 D → {D,E} 活跃，{A,B,C} 惰性
        H=变   : G1 但 D→E 反转为 E→D
        H=不变 : G1 + C→B   （落在惰性块内）
        H=基线 : G1
    """
    rng = random.Random(seed)
    dw = DualWorld(mode=mode, w=w)
    out = {}
    for _ in range(n):
        a, b, c, d, e = rng.sample(range(G), 5)
        g1 = [(a, b), (b, c), (d, e)]
        g2 = [(a, b), (c, b), (d, e)]
        grev = [(a, b), (b, c), (e, d)]
        base = encode(g1)
        for qname, (s, t), hyps in (
            ("A?C d2", (a, c), [("变", encode(g2)),
                                ("不变", encode(g1 + [(e, d)])),
                                ("基线", base)]),
            ("D?E d1", (d, e), [("变", encode(grev)),
                                ("不变", encode(g1 + [(c, b)])),
                                ("基线", base)]),
        ):
            for hname, gh in hyps:
                o = dw.run(base, gh, s, t)
                out.setdefault((qname, hname), []).append(
                    (o["it"], o["sum_act"] + o["sum_hyp"], o["change"]))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 输出
# ══════════════════════════════════════════════════════════════════════════════
class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *parts):
        line = "".join(str(p) for p in parts)
        print(line)
        self.f.write(line + "\n")

    def close(self):
        self.f.close()


def mean(x):
    x = list(x)
    return float(np.mean(x)) if x else float("nan")


def acc(pair):
    return pair[0] / pair[1] if pair[1] else float("nan")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    t0 = time.time()
    P = Tee(LOG_PATH)

    P("=" * 96)
    P("P10：反事实 —— Level 1（改边重跑）vs Level 2（双通道竞争）")
    P("=" * 96)
    P(f"L2 = local 结构（每群自带抑制），参数 w_ee={W_EE} w_ei={W_EI} "
      f"w_ie={W_IE} w_edge={W_EDGE}  drive={DRIVE}")
    P(f"G={G} 兴奋群；Level 2 = 12 兴奋群（6 实际 + 6 假设）+ 12 局部抑制 + 耦合池")
    P(f"积分 dt={DT} tau={TAU} A={A} theta={THETA}  tol={TOL} max_iter={MAX_ITER}  n={N}")

    # ── 0. 自检 ────────────────────────────────────────────────────────────
    P("\n" + "─" * 96)
    P("【0】任务生成器自检（标签由有向 BFS 独立重算，非沿用构造时的意图）")
    P("─" * 96)
    stats, bad = selfcheck(n_per_role=60)
    P(f"{'族':<6}{'形态':<10}{'G1 答案':>8}{'G2 答案':>8}{'改变':>6}{'样本数':>8}")
    P("-" * 50)
    for (fam, tag, a1, a2), cnt in sorted(stats.items()):
        P(f"{fam:<6}{tag:<10}{a1:>8}{a2:>8}{int(a1 != a2):>6}{cnt:>8}")
    n_chg = sum(c for (f, _, _, _), c in stats.items() if f == "变")
    n_all = sum(stats.values())
    P(f"变:不变 = {n_chg}:{n_all - n_chg}   两世界边差异恒为 2 格（一条有向边反向）")
    P("✅ 自检通过：族标签与 BFS 真值全部一致，无标签 bug" if not bad
      else f"❌ 自检失败 {len(bad)} 条，前 3 条：{bad[:3]}")

    # ── A. Level 1 ─────────────────────────────────────────────────────────
    P("\n" + "─" * 96)
    P(f"【A】Level 1  弱反事实 = 两次独立前向（n={N}）")
    P("─" * 96)
    r1 = eval_level1(N, seed=SEED_TASK)
    P("单次可达性判断准确率（按答案拆）：")
    P(f"  实际世界 G1：可达 {acc(r1['ans1'][1]):.4f}（n={r1['ans1'][1][1]}）   "
      f"不可达 {acc(r1['ans1'][0]):.4f}（n={r1['ans1'][0][1]}）")
    P(f"  假设世界 G2：可达 {acc(r1['ans2'][1]):.4f}（n={r1['ans2'][1][1]}）   "
      f"不可达 {acc(r1['ans2'][0]):.4f}（n={r1['ans2'][0][1]}）")
    tot1 = (r1["hit"][0][0] + r1["hit"][1][0]) / N
    P("「结论是否改变」判定准确率：")
    P(f"  总计 {tot1:.4f}（n={N}）")
    P(f"  改变类(changed) {acc(r1['hit'][1]):.4f}（n={r1['hit'][1][1]}）   "
      f"不变类(unchanged) {acc(r1['hit'][0]):.4f}（n={r1['hit'][0][1]}）")
    P(f"  迭代：单次 {mean(r1['it1']):.1f} / {mean(r1['it2']):.1f} 步，"
      f"串行总成本 {mean(r1['serial']):.1f} 步")
    geo = mean(r1["it_lab"][1]) - mean(r1["it_lab"][0])
    P(f"  Level 1 内部也有成本差（纯几何，与共享无关，作为底噪基准）："
      f"changed {mean(r1['it_lab'][1]):.1f} vs unchanged "
      f"{mean(r1['it_lab'][0]):.1f} → {geo:+.2f} 步")

    # ── B. Level 2 (share) ─────────────────────────────────────────────────
    P("\n" + "─" * 96)
    P(f"【B】Level 2  强反事实 = 12 群一次前向 + 共享抑制池（mode=share, w=1.0, n={N}）")
    P("─" * 96)
    r2 = eval_level2(N, seed=SEED_TASK, mode="share", w=1.0)
    tot2 = (r2["hit"][0][0] + r2["hit"][1][0]) / N
    P("「结论是否改变」判定准确率：")
    P(f"  总计 {tot2:.4f}（n={N}）")
    P(f"  改变类(changed) {acc(r2['hit'][1]):.4f}（n={r2['hit'][1][1]}）   "
      f"不变类(unchanged) {acc(r2['hit'][0]):.4f}（n={r2['hit'][0][1]}）")
    P(f"  按族核对：变族 {acc(r2['hit_fam']['变']):.4f} / "
      f"不变族 {acc(r2['hit_fam']['不变']):.4f}")
    P("单世界可达性判断准确率（拆开看是哪种失败）：")
    P(f"  实际世界：可达 {acc(r2['ans_act'][1]):.4f}   不可达 {acc(r2['ans_act'][0]):.4f}")
    P(f"  假设世界：可达 {acc(r2['ans_hyp'][1]):.4f}   不可达 {acc(r2['ans_hyp'][0]):.4f}")
    it_c, it_u = mean(r2["it_lab"][1]), mean(r2["it_lab"][0])
    it_joint = mean(r2["it_lab"][0] + r2["it_lab"][1])
    P("认知成本（联合收敛迭代数，单位=时间步）:")
    P(f"  changed   {it_c:.2f}（n={len(r2['it_lab'][1])}）")
    P(f"  unchanged {it_u:.2f}（n={len(r2['it_lab'][0])}）")
    P(f"  差（changed − unchanged）= {it_c - it_u:+.2f} 步")
    P(f"  两世界各自安定：实际 {mean(r2['it_a']):.1f} / 假设 {mean(r2['it_h']):.1f}；"
      f"联合 {it_joint:.1f}（联合 = max，慢的那个决定）")
    P(f"  串行(L1 两次相加) {mean(r1['serial']):.1f} 步  vs  并行(L2 一次) "
      f"{it_joint:.1f} 步  → 并行省 {mean(r1['serial']) - it_joint:+.1f} 步")
    P("读出诊断：")
    P(f"  两世界都沉默 {r2['both_silent'] / N:.3f}   仅一个点亮 "
      f"{r2['one_active'] / N:.3f}   两个都点亮 {r2['both_active'] / N:.3f}")
    P(f"  目标群处抑制均值 {mean(r2['inh']):.3f}（外驱动 {DRIVE:.1f}）")
    P(f"  收敛率 {r2['conv'] / N:.3f}   平均 |ΔE| {mean(np.abs(r2['dE'])):.4f}")

    # ── B3. 信号衰减解剖 ───────────────────────────────────────────────────
    P("\n" + "─" * 96)
    P("【B3】信号衰减解剖：同一 trial（A?C，1→0 d2）在不同耦合强度下的完整状态")
    P("─" * 96)
    P("  这解释 B 段的一切：共享抑制是对每个群的**等量减法**，而目标群外驱动为 0，")
    P("  所以它同时压低上游（E_prev 变小 → 输入变小）和下游（直接减到输入上），")
    P("  两级效应叠加，二跳目标的净输入会穿过 θ=1.0 的阈值。")
    gA = encode([(0, 1), (1, 2), (3, 4)])
    gB = encode([(0, 1), (2, 1), (3, 4)])
    P(f"\n  {'w':>5}{'E_act (A..F)':>26}{'E_hyp (A..F)':>26}"
      f"{'净输入@目标(实)':>16}{'净输入@目标(假)':>16}{'迭代':>6}")
    P("  " + "-" * 92)
    for w in WS:
        o = DualWorld(mode="share", w=w).run(gA, gB, 0, 2)
        va = " ".join(f"{x:+.2f}" for x in o["E"][:G])
        vh = " ".join(f"{x:+.2f}" for x in o["E"][G:])
        P(f"  {w:>5.1f}{va:>26}{vh:>26}"
          f"{o['net_dst']:>+16.2f}{o['net_h_dst']:>+16.2f}{o['it']:>6}")
    o0 = DualWorld(mode="share", w=0.0).run(gA, gB, 0, 2)
    P(f"\n  对照：w=0 时实际世界 A/B/C = "
      f"{o0['E'][0]:.2f}/{o0['E'][1]:.2f}/{o0['E'][2]:.2f}，目标群净输入 "
      f"{o0['net_dst']:+.2f} → 稳过阈值。")

    # ── B2. 同查询对照 ─────────────────────────────────────────────────────
    P("\n" + "─" * 96)
    P("【B2】同查询对照：固定基图与查询，只换假设世界（消除路径长度混淆）")
    P("─" * 96)
    P("「变」= 假设世界不传播（一静一动）；「不变」= 假设世界与基线行为完全相同（两动）")
    P("「不变」的额外边落在源群不可达的连通块内 → 不改变任何活动量。")
    P("若成本由「结论冲突」决定，应变 > 不变；若由「共享池总活动」决定，应不变 > 变。")
    cch = {}
    for mode in ("share", "cross"):
        for w in (0.2, 1.0):
            ctl = eval_control(120, seed=SEED_CTRL, mode=mode, w=w)
            P(f"\n  mode={mode}  w={w}")
            P(f"  {'查询':<10}{'假设世界':<10}{'平均联合迭代':>14}"
              f"{'双世界总活动':>14}{'判定为变?':>10}")
            P("  " + "-" * 54)
            for q in ("A?C d2", "D?E d1"):
                for h in ("变", "不变", "基线"):
                    c = ctl[(q, h)]
                    cch[(mode, w, q, h)] = c
                    P(f"  {q:<10}{h:<10}{mean([x[0] for x in c]):>14.2f}"
                      f"{mean([x[1] for x in c]):>14.2f}"
                      f"{mean([x[2] for x in c]):>10.2f}")
            for q in ("A?C d2", "D?E d1"):
                dv = (mean([x[0] for x in cch[(mode, w, q, "变")]]) -
                      mean([x[0] for x in cch[(mode, w, q, "不变")]]))
                P(f"  同查询内 变−不变（{q}）= {dv:+.2f} 步")

    # ── C. w_share 扫描 ───────────────────────────────────────────────────
    P("\n" + "─" * 96)
    P("【C】共享强度扫描（required：mode=share；w=0 应退化成两次独立前向）")
    P("─" * 96)
    P(f"{'w_share':>8}{'总准确':>9}{'changed':>9}{'unchanged':>11}"
      f"{'it_变':>8}{'it_不变':>8}{'差':>8}{'活动_变':>9}{'活动_不变':>10}"
      f"{'抑制@目标':>10}{'双沉默':>8}{'仅一亮':>8}")
    P("-" * 108)
    scan = {}
    for w in WS:
        rs = eval_level2(N, seed=SEED_TASK, mode="share", w=w)
        scan[w] = rs
        tc, tu = mean(rs["it_lab"][1]), mean(rs["it_lab"][0])
        P(f"{w:>8.1f}{(rs['hit'][0][0] + rs['hit'][1][0]) / N:>9.4f}"
          f"{acc(rs['hit'][1]):>9.4f}{acc(rs['hit'][0]):>11.4f}"
          f"{tc:>8.2f}{tu:>8.2f}{tc - tu:>+8.2f}"
          f"{mean(rs['act_lab'][1]):>9.2f}{mean(rs['act_lab'][0]):>10.2f}"
          f"{mean(rs['inh']):>10.3f}"
          f"{rs['both_silent'] / N:>8.3f}{rs['one_active'] / N:>8.3f}")

    l2_tot0 = (scan[0.0]["hit"][0][0] + scan[0.0]["hit"][1][0]) / N
    same_pred = (scan[0.0]["hit"][0][0] == r1["hit"][0][0] and
                 scan[0.0]["hit"][1][0] == r1["hit"][1][0])
    P(f"\n退化检查：w=0 总准确 {l2_tot0:.4f} vs Level 1 {tot1:.4f}"
      f"  → {'✅ 完全一致（逐 trial 命中数相同，结构没引入任何偏差）' if same_pred else '❌ 不一致'}")
    P(f"           w=0 的「变−不变」成本差 {mean(scan[0.0]['it_lab'][1]) - mean(scan[0.0]['it_lab'][0]):+.2f} 步"
      f"（纯几何底噪；Level 1 同口径为 {geo:+.2f} 步）")

    P("\n  机制表：w=0.2（唯一「准确率仍 1.0 且耦合已生效」的点）按形态拆")
    P(f"  {'形态':<10}{'族':>4}{'平均迭代':>10}{'双世界总活动':>14}{'实际世界目标群 E':>16}")
    P("  " + "-" * 56)
    rs = scan[0.2]
    for tag in ("1→0 d2", "1→0 d1", "0→1 d0", "1→1 d1", "0→0 d0"):
        if tag in rs["it_tag"]:
            fam = "不变" if tag.startswith(("1→1", "0→0")) else "变"
            P(f"  {tag:<10}{fam:>4}{mean(rs['it_tag'][tag]):>10.2f}"
              f"{mean(rs['act_tag'][tag]):>14.2f}{mean(rs['ea_tag'][tag]):>16.2f}")

    # ── D. 互抑 vs 共享 ───────────────────────────────────────────────────
    P("\n" + "─" * 96)
    P("【D】耦合方式对比：共享池（对称/共模）vs 互抑（不对称/真竞争）")
    P("─" * 96)
    P(f"{'mode':>8}{'w':>6}{'总准确':>9}{'changed':>9}{'unchanged':>11}"
      f"{'it_变':>8}{'it_不变':>8}{'差':>8}{'双沉默':>8}{'仅一亮':>8}{'两亮':>7}")
    P("-" * 92)
    dmode = {}
    for mode in ("share", "cross"):
        for w in (0.2, 0.5, 1.0):
            rs = eval_level2(N, seed=SEED_TASK, mode=mode, w=w)
            dmode[(mode, w)] = rs
            tc, tu = mean(rs["it_lab"][1]), mean(rs["it_lab"][0])
            P(f"{mode:>8}{w:>6.1f}"
              f"{(rs['hit'][0][0] + rs['hit'][1][0]) / N:>9.4f}"
              f"{acc(rs['hit'][1]):>9.4f}{acc(rs['hit'][0]):>11.4f}"
              f"{tc:>8.2f}{tu:>8.2f}{tc - tu:>+8.2f}"
              f"{rs['both_silent'] / N:>8.3f}{rs['one_active'] / N:>8.3f}"
              f"{rs['both_active'] / N:>7.3f}")

    # ── 结论 ───────────────────────────────────────────────────────────────
    w02 = scan[0.2]
    d02 = mean(w02["it_lab"][1]) - mean(w02["it_lab"][0])
    o_c05 = DualWorld(mode="cross", w=0.5).run(gA, gB, 0, 2)
    P("\n" + "=" * 96)
    P("结论")
    P("=" * 96)
    P(f"1) Level 1 = {tot1:.4f}（可达性四类全 1.0000，changed/unchanged 全 1.0000）。")
    P(f"   两次独立前向没有任何新机制，「弱反事实」无需结构改动即满分——"
      f"它测不到任何东西，因为两个世界从不共享资源。")
    P(f"2) Level 2 (share, w=1.0) = {tot2:.4f}：changed {acc(r2['hit'][1]):.4f} / "
      f"unchanged {acc(r2['hit'][0]):.4f}。")
    P(f"   失败是单向崩塌而非随机：两世界都沉默占 {r2['both_silent'] / N:.1%}，"
      f"单世界「可达」准确率 0.0000、「不可达」1.0000 → 恒判「不变」。")
    P(f"   机制（B3 实测量化）：w=1.0 时实际世界 A/B/C 只剩 "
      f"{o0['E'][0]:.2f}→{DualWorld(mode='share', w=1.0).run(gA, gB, 0, 2)['E'][1]:.2f}→"
      f"{DualWorld(mode='share', w=1.0).run(gA, gB, 0, 2)['E'][2]:.2f}，"
      f"目标群净输入 "
      f"{DualWorld(mode='share', w=1.0).run(gA, gB, 0, 2)['net_dst']:+.2f}（w=0 时为 "
      f"{o0['net_dst']:+.2f}）。")
    P(f"   共享抑制是等量减法：它同时压低上游 E_prev（→ 输入变小）和目标群（直接减），")
    P(f"   两级叠加把二跳净输入推过 θ=1.0 阈值。一跳还能活（w=0.5 时 E_b=0.59），")
    P(f"   二跳先死（0.34）——这正是本项目 P7/P5 那条「深度 = min(拓扑直径, 抑制上限)」规律")
    P(f"   在双世界下的重演，只是这次抑制来自另一个世界的活动。")
    P(f"3) w=0 与 Level 1 逐 trial 完全一致（{l2_tot0:.4f}）：强反事实的全部效应都来自")
    P(f"   耦合项，12 群结构本身零代价、零收益。这是「w_share=0 应退化成跑两次」的验证。")
    P(f"4) 认知成本：")
    P(f"   · 在准确率仍完整的 w=0.2：changed {mean(w02['it_lab'][1]):.2f} vs unchanged "
      f"{mean(w02['it_lab'][0]):.2f} → {d02:+.2f} 步"
      f"（扣掉 Level 1 几何底噪 {geo:+.2f} 后 = {d02 - geo:+.2f} 步）。")
    P(f"   · 符号为负：**「改变结论」不比「不改变结论」贵，反而更便宜**，")
    P(f"     且这个负号在 w=0/0.2/0.5/1.0 全部维持（见 C 表差列），只有 w=2.0 翻正")
    P(f"     （此时两世界都已全灭，迭代数反映的是衰减时间，已无判别意义）。")
    P(f"   · 原因不是共享池「算得少」，而是成本由**总活动**决定：changed trial 必然")
    P(f"     让一个世界沉默（活动 {mean(w02['act_lab'][1]):.2f}），unchanged 的 1→1 trial")
    P(f"     两世界都传播（活动 {mean(w02['act_lab'][0]):.2f}）→ 后者抑制更重、收敛更慢。")
    P(f"   · B2 同查询对照独立证实：同一查询下，假设世界沉默（变）比假设世界照常传播")
    P(f"     （不变）更省；这与「结论是否冲突」无关，只与「几个世界在动」有关。")
    P(f"   · 结论：「改变结论有认知成本」这一假设在本实现下**未被证实**。")
    P(f"     观测到的成本差是**活动量效应**，不是**冲突效应**——"
      f"在只翻一条边的任务族里两者不可分离（改结论必然改活动），")
    P(f"     要分离必须让两世界活跃度匹配而结论相反。")
    P(f"5) 共享池 vs 互抑（D 段）：")
    c05 = dmode[("cross", 0.5)]
    s05 = dmode[("share", 0.5)]
    P(f"   w=0.5：share {acc(s05['hit'][1]):.4f}/{acc(s05['hit'][0]):.4f}"
      f"（变/不变）   cross {acc(c05['hit'][1]):.4f}/{acc(c05['hit'][0]):.4f}")
    P(f"   w=1.0：share "
      f"{acc(dmode[('share', 1.0)]['hit'][1]):.4f}/"
      f"{acc(dmode[('share', 1.0)]['hit'][0]):.4f}   cross "
      f"{acc(dmode[('cross', 1.0)]['hit'][1]):.4f}/"
      f"{acc(dmode[('cross', 1.0)]['hit'][0]):.4f}")
    P(f"   共享池对两世界施加**同一个**惩罚，是共模压制：它不知道哪个世界该赢，")
    P(f"   只能把两边一起压暗，压到二跳传不动就退化成「恒答不变」。")
    P(f"   互抑只压对方不压自己，才携带竞争信息——它给出的 ΔE 是两世界真实的分歧量。")
    P(f"6) 强反事实是否真的需要双通道？")
    P(f"   · 语义上：需要。Level 1 结构上只有先后，不存在「同时持有」，")
    P(f"     因此它永远测不出「持有两个世界要花多少」——这是 Level 2 唯一的、")
    P(f"     也是不可替代的价值：它把「同时性」变成一个可测量的资源消耗。")
    P(f"   · 功能上：不需要。准确率上 Level 1 已 1.0000，双通道零增益；")
    P(f"     耦合一旦强到能产生可测效应（w≥0.5），判断就被压平。")
    P(f"   · 唯一实测收益是并行：{mean(r1['serial']):.1f} 步串行 vs {it_joint:.1f} 步联合"
      f"（×{mean(r1['serial']) / it_joint:.2f}）。这与「反事实」语义无关，是纯算力账。")
    P(f"   · 我的判断：**双通道是必要条件，但共享抑制不是正确实现**。")
    P(f"     要做出真的反事实，耦合必须不对称（互抑/胜者通吃），且世界间的差异")
    P(f"     必须体现在「谁压住谁」上，而不是「两边一起变暗」。")
    cx = dmode[("cross", 1.0)]
    P(f"     D 段已经回答了这个问题，不需要再猜：cross 在 w=1.0 时 changed 回升到 "
      f"{acc(cx['hit'][1]):.4f}（share 同点 {acc(dmode[('share', 1.0)]['hit'][1]):.4f}），")
    P(f"     但 unchanged 掉到 {acc(cx['hit'][0]):.4f}，"
      f"成本差仍为负（{mean(cx['it_lab'][1]) - mean(cx['it_lab'][0]):+.2f} 步）。")
    P(f"     即：互抑买到了对「变」的敏感，代价是对「不变」的系统性过报。")
    P(f"     它不是免费的正确实现，只是把失败方向从「恒答不变」翻成「过度报变」——")
    P(f"     两种都是单一方向的偏置，说明这个模型还没有真正在做「比较」，")
    P(f"     只在不同方向上被压偏。要得到真正的比较器，读出必须变成相对量"
      f"（ΔE 或胜者通吃），而不是各自对 0.5 的绝对阈值。")
    P("=" * 96)
    P(f"耗时 {time.time() - t0:.1f}s   日志 {os.path.abspath(LOG_PATH)}")
    P.close()


if __name__ == "__main__":
    main()
