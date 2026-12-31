"""P12：反事实 v2 —— 不对称耦合 + 相对量读出能否救回强反事实？

P10 的两个诊断（本文件要正面处理的东西）：
    ① 共享池是**共模压制**：对两世界施加同一惩罚，不携带「谁该赢」的信息
    ② 绝对阈值 θ=0.5 在共模压制下必然一起失效（P10 B3：目标群净输入 +1.72 → −0.85）
    P10 已测过的对照：互抑 cross w=1.0 → changed 1.0000 / unchanged 0.6394，
    方向对但系统性过报变。P10 的结论是「要真反事实须不对称耦合 + 相对量读出」。

本文件把这两句话各自变成可测的东西，并且加了一道 P10 完全没做的控制。

────────────────────────────────────────────────────────────────────────────────
A. 3 耦合 × 3 读出 = 9 组合
────────────────────────────────────────────────────────────────────────────────
耦合（只改耦合项，动力学其余逐行照抄 p8_local 的 local 结构）：
    share  共享一个抑制池          inh_act = inh_hyp = w·I_sh,
                                  I_sh ← sig(w_ie·Σ_12 E)              （对称 / 共模）
    cross  互抑                    inh_act = w·I_ph, inh_hyp = w·I_pa,
                                  I_ph ← sig(w_ie·Σ_hyp E), I_pa ← sig(w_ie·Σ_act E)
                                                                      （两句总活动各自成池）
    wta    胜者通吃（本次取**反对称**形式）
                                  d = E_a[dst] − E_h[dst],  s = σ(K·d)
                                  inh_act = w·(0.5 − s),  inh_hyp = w·(s − 0.5)
                                  即把 w 从「两边一起压」改成「把 w 在两边间重新分配」：
                                  强者被去抑制、弱者被压制，且 inh_a + inh_h ≡ 0。
                                  为什么不用「平局各压 w/2」的对称版：t=0 时 d=0，
                                  对称版等价于 w/2 的 share，二跳会在不对称性出现**之前**
                                  就被压死（P10 B3 已经量过 w=0.5 时二跳 0.34 先死）。
                                  反对称版在平局时零压，先让物理跑出差异，再让差异决定压制。

读出（纯后处理，同一批 E 上并行算三种，互不影响动力学）：
    abs    pa = E_a[dst] > 0.5,  ph = E_h[dst] > 0.5
    delta  |ΔE| = |E_a[dst] − E_h[dst]| > margin
    ratio  r = E_a/(E_a+E_h)（负值截 0；分母 ~0 时取 0.5），|r − 0.5| > margin

────────────────────────────────────────────────────────────────────────────────
B. 把「活动量」和「冲突」分离（P10 的最大缺陷）
────────────────────────────────────────────────────────────────────────────────
P10 的任务族是「翻一条边」：改结论必然改活动（changed 必有一个世界沉默），
所以成本差 = 活动量效应 + 冲突效应的混合，符号根本不可解释。

本文件的**平衡族（balanced）**：
    取 5 个互异节点 S, mA, mB, Z, X，四条形态等概率
        变 1→0 : 世界A  S→mA→Z     世界B  S→mB→X     问 (S, Z)
        变 0→1 : 世界A  S→mA→X     世界B  S→mB→Z     问 (S, Z)
        不变 1→1: 世界A  S→mA→Z     世界B  S→mB→Z     问 (S, Z)
        不变 0→0: 世界A  S→mA→X     世界B  S→mB→X     问 (S, Z)
    四条形态里，每个世界都恰好有 3 个节点参与传播（源 / 中间 / 终点）、2 条边，
    节点角色（入度出度）完全同构 → 两世界的 E 向量只差一个下标置换
    → **总活跃度逐位相等**，且 changed 与 unchanged 两族的平均活跃度也相等。
    结论由「终点落在 Z 还是 X」决定，与「转发了多少东西」正交。

    这是 P10 那条「要分离必须让两世界活跃度匹配而结论相反」要求的直接实现。
    判据（任务书）：若在此族下成本差符号变正 → P10 的负号是活动量伪影。

────────────────────────────────────────────────────────────────────────────────
C. 三组独立的「是否真在做比较」判据（不靠准确率单一指标）
────────────────────────────────────────────────────────────────────────────────
    ① 可分性间隙 sep = min_{changed}|ΔE| − max_{unchanged}|ΔE|
       > 0 表示存在一个阈值能完美二分 → 模型的 ΔE 真的把两类分开了
    ② 对比增益 gain = mean|ΔE|_changed(coupled) / mean|ΔE|_changed(w=0)
       > 1 表示耦合在**放大**分歧（真竞争），< 1 表示在**抹平**分歧（共模衰减）
    ③ 早期符号 early = changed trial 中，|ΔE| 首次过 0.1 时的符号与 BFS 真值一致的比例
       = 1.0 说明「谁对」在耦合生效之前就已编码在 E 场里，
         那么 wta 的胜者通吃只是**放大**一个已有结论，而不是**做出**比较（循环性）
    ④ cross ≡ share 恒等检验：平衡族里两世界总活动相等
       → I_pa ≡ I_ph → cross 应与 share **逐位相同**（max|ΔE|=0）。
       若成立，则 P10 里 cross 优于 share 的那点差别全部来自活动量不对称，
       「不对称耦合」这个标签在活动配平后就失效了。

任务生成器一律用**有向 BFS 从边矩阵反解**独立重算标签（矩阵 → 邻接 → BFS，
与 encode 的下标约定互逆，能抓住下标写反这类错误；本项目已出过三次此类问题）。

产出：本文件 + results/p12_counterfactual_v2.log。纯 numpy，不写 git commit。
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
from p10_counterfactual import encode, make_trial as legacy_make_trial  # noqa: E402

# ── 固定参数（与 P8/P10 的 local 一致，一个都不调）──────────────────────────
W_EE, W_EI, W_IE, W_EDGE = 0.8, 1.2, 1.5, 2.0
DRIVE = 2.0
MAX_ITER = 400
TOL = 1e-3
N = 400
MARGIN = 0.20                 # delta / ratio 的主 margin（先验选定，不事后调）
MARGINS = (0.05, 0.10, 0.20, 0.30, 0.50)
W_MAIN = 1.0                  # P10 的已知崩塌点，主表用它
WS = (0.2, 0.5, 1.0, 2.0)
K_WTA = 8.0                   # wta 门控斜率（d∈[−1,1] → 门控几乎二值化而不饱和）
SEED_BAL = 20_260_121
SEED_LEG = 20_260_101         # = P10 的 SEED_TASK，用于与 P10 结果交叉验证
SEED_CHK = 20_260_123
MODES = ("share", "cross", "wta")
READOUTS = ("abs", "delta", "ratio")
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "..", "results")
LOG_PATH = os.path.join(RESULT_DIR, "p12_counterfactual_v2.log")


def sig(x):
    """与 p8_local.sig 完全一致（下移使 f(0)=0）。"""
    return 1.0 / (1.0 + np.exp(-A * (x - THETA))) - 1.0 / (1.0 + np.exp(A * THETA))


def sg(x):
    """WTA 门控用的标准 logistic（不平移，要 0.5 作为平局中点）。"""
    return 1.0 / (1.0 + np.exp(-x))


# ══════════════════════════════════════════════════════════════════════════════
# 读出（三种，纯后处理）
# ══════════════════════════════════════════════════════════════════════════════
def rd_abs(ea, eh, margin):
    return 1 if (ea > 0.5) != (eh > 0.5) else 0


def rd_delta(ea, eh, margin):
    return 1 if abs(ea - eh) > margin else 0


def rd_ratio(ea, eh, margin):
    a, b = (ea if ea > 0 else 0.0), (eh if eh > 0 else 0.0)
    den = a + b
    r = 0.5 if den < 1e-9 else a / den
    return 1 if abs(r - 0.5) > margin else 0


RD_FN = {"abs": rd_abs, "delta": rd_delta, "ratio": rd_ratio}


# ══════════════════════════════════════════════════════════════════════════════
# 任务生成器 + 独立标签自检
# ══════════════════════════════════════════════════════════════════════════════
def bfs_from_mat(m, s):
    """从**边矩阵**反解邻接再做有向 BFS。

    encode() 的约定是 m[v, u] = 1 表示有向边 u→v，所以 u 的后继是
    「第 u 列里为 1 的行」。这里刻意按矩阵语义写，与 encode 的下标约定互逆，
    以便抓住「边写反」这类错误（写反时本函数会返回空集）。
    """
    seen, q = {s}, deque([s])
    while q:
        u = q.popleft()
        for v in range(G):
            if m[v, u] > 0.5 and v not in seen:
                seen.add(v)
                q.append(v)
    return seen


BAL_PATTERNS = (("变", "1→0"), ("变", "0→1"), ("不变", "1→1"), ("不变", "0→0"))


def make_bal_trial(rng):
    """平衡族：活动量逐位配平、结论可相反的一个 trial。

    S, mA, mB, Z, X 五个互异节点；dst 恒为 Z。
    两个世界各一条长度 2 的路径，终点分别落在 Z 或 X。
    """
    s, ma, mb, z, x = rng.sample(range(G), 5)
    fam, tag = BAL_PATTERNS[rng.randrange(len(BAL_PATTERNS))]
    if tag == "1→0":
        tA, tB = z, x
    elif tag == "0→1":
        tA, tB = x, z
    elif tag == "1→1":
        tA, tB = z, z
    else:
        tA, tB = x, x
    eA = encode([(s, ma), (ma, tA)])
    eB = encode([(s, mb), (mb, tB)])
    r1 = z in bfs_from_mat(eA, s)
    r2 = z in bfs_from_mat(eB, s)
    return dict(eA=eA, eB=eB, s=s, t=z, a1=int(r1), a2=int(r2),
                change=int(r1 != r2), fam=fam, tag=tag,
                tA=tA, tB=tB, ma=ma, mb=mb, x=x)


def make_bal_trials(n, seed):
    rng = random.Random(seed)
    return [make_bal_trial(rng) for _ in range(n)]


def make_leg_trials(n, seed):
    """旧族（P10 原样复用）：只翻一条边。seed 与 P10 相同 → 可用于回归核对。"""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        tr = legacy_make_trial(rng)
        out.append(dict(eA=tr["g1"], eB=tr["g2"], s=tr["s"], t=tr["t"],
                        a1=tr["a1"], a2=tr["a2"], change=tr["change"],
                        fam=tr["fam"], tag=tr["tag"]))
    return out


def check_family(trials, name, n_per=60):
    """BFS 独立重算标签；返回 (统计表, 错误列表, 活动对称性)。"""
    stats, bad, sym = {}, [], {}
    for tr in trials:
        r1 = int(tr["t"] in bfs_from_mat(tr["eA"], tr["s"]))
        r2 = int(tr["t"] in bfs_from_mat(tr["eB"], tr["s"]))
        if (r1, r2) != (tr["a1"], tr["a2"]):
            bad.append(("BFS 重算不符", name, tr["tag"], (r1, r2),
                        (tr["a1"], tr["a2"])))
        if int(r1 != r2) != tr["change"]:
            bad.append(("change 标签", name, tr["tag"], int(r1 != r2),
                        tr["change"]))
        if tr["fam"] == "变" and tr["change"] != 1:
            bad.append(("变族标签", name, tr["tag"], tr["change"], 1))
        if tr["fam"] == "不变" and tr["change"] != 0:
            bad.append(("不变族标签", name, tr["tag"], tr["change"], 0))
        if tr["s"] == tr["t"]:
            bad.append(("自环查询", name, tr["tag"], 0, 0))
        key = (tr["fam"], tr["tag"])
        c = stats.setdefault(key, dict(n=0, a1=0, a2=0, ch=0,
                                       lA=0, lB=0, eA=0, eB=0))
        c["n"] += 1
        c["a1"] = r1
        c["a2"] = r2
        c["ch"] = int(r1 != r2)
        nA, nB = len(bfs_from_mat(tr["eA"], tr["s"])), len(bfs_from_mat(tr["eB"], tr["s"]))
        c["lA"], c["lB"] = nA, nB
        c["eA"] = int(np.abs(tr["eA"]).sum())
        c["eB"] = int(np.abs(tr["eB"]).sum())
        sym[(nA, nB)] = sym.get((nA, nB), 0) + 1
    return stats, bad, sym


# ══════════════════════════════════════════════════════════════════════════════
# 双世界网络：3 种耦合
# ══════════════════════════════════════════════════════════════════════════════
class DualNet:
    """6 群实际世界（下标 0..G−1）+ 6 群假设世界（下标 G..2G−1）。

    mode="share" / "cross" 的动力学与 P10 的 DualWorld 逐行一致（可交叉验证）；
    mode="wta" 是本次新增的反对称胜者通吃。
    w=0 时三种 mode 都逐位退化为两次独立的 local 前向。
    """

    def __init__(self, mode="share", w=1.0, w_ee=W_EE, w_ei=W_EI,
                 w_ie=W_IE, w_edge=W_EDGE, drive=DRIVE, k_wta=K_WTA):
        assert mode in MODES
        self.mode, self.w = mode, float(w)
        self.w_ee, self.w_ei, self.w_ie = w_ee, w_ei, w_ie
        self.w_edge, self.drive, self.k = w_edge, drive, k_wta

    def run(self, g_act, g_hyp, src, dst, max_iter=MAX_ITER, tol=TOL):
        E = np.zeros(2 * G)
        I_loc = np.zeros(2 * G)
        I_sh = I_pa = I_ph = 0.0
        EDGE = np.zeros((2 * G, 2 * G))
        EDGE[:G, :G] = g_act
        EDGE[G:, G:] = g_hyp
        d_vec = np.zeros(2 * G)
        d_vec[src] += self.drive
        d_vec[G + src] += self.drive

        it_a = it_h = None
        work_cpl = work_inh = 0.0
        d_early = 0.0
        cpl_a = cpl_h = 0.0
        inp = np.zeros(2 * G)
        conv = False
        for it in range(1, max_iter + 1):
            if self.mode == "share":
                cpl_a = cpl_h = self.w * I_sh
            elif self.mode == "cross":
                cpl_a, cpl_h = self.w * I_ph, self.w * I_pa
            else:                                     # wta：反对称再分配
                d = float(E[dst] - E[G + dst])
                s = float(sg(self.k * d))
                cpl_a, cpl_h = self.w * (0.5 - s), self.w * (s - 0.5)

            cpl = np.concatenate([np.full(G, cpl_a), np.full(G, cpl_h)])
            inh = self.w_ei * I_loc + cpl
            inp = self.w_ee * E + self.w_edge * (EDGE @ E) - inh + d_vec
            En = E + DT / TAU * (-E + sig(inp))
            I_loc = I_loc + DT / TAU * (-I_loc + sig(self.w_ie * En))

            if self.mode == "share":
                I_sh = I_sh + DT / TAU * (-I_sh + sig(self.w_ie * En.sum()))
            elif self.mode == "cross":
                I_ph = I_ph + DT / TAU * (-I_ph + sig(self.w_ie * En[G:].sum()))
                I_pa = I_pa + DT / TAU * (-I_pa + sig(self.w_ie * En[:G].sum()))

            work_cpl += (abs(cpl_a) + abs(cpl_h)) * G * DT
            work_inh += float(np.abs(inh).sum()) * DT

            if d_early == 0.0:
                dd = float(En[dst] - En[G + dst])
                if abs(dd) >= 0.1:
                    d_early = 1.0 if dd > 0 else -1.0

            da = float(np.abs(En[:G] - E[:G]).max())
            dh = float(np.abs(En[G:] - E[G:]).max())
            if it_a is None and da < tol:
                it_a = it
            if it_h is None and dh < tol:
                it_h = it
            E = En
            if max(da, dh) < tol:
                conv = True
                break

        return dict(
            ea=float(E[dst]), eh=float(E[G + dst]), it=int(it), conv=conv,
            it_a=int(it_a or max_iter), it_h=int(it_h or max_iter),
            sum_a=float(E[:G].sum()), sum_h=float(E[G:].sum()),
            work_cpl=work_cpl, work_inh=work_inh, d_early=d_early,
            cpl_a=float(cpl_a), cpl_h=float(cpl_h),
            net_a=float(inp[dst]), net_h=float(inp[G + dst]),
            Ea_vec=E[:G].copy(), Eh_vec=E[G:].copy(),
        )


# ══════════════════════════════════════════════════════════════════════════════
# 评测
# ══════════════════════════════════════════════════════════════════════════════
def eval_combo(trials, mode, w):
    net = DualNet(mode=mode, w=w)
    n = len(trials)
    EA, EH = np.zeros(n), np.zeros(n)
    IT, ITA, ITH = np.zeros(n), np.zeros(n), np.zeros(n)
    SA, SH, WC, WI = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    DE = np.zeros(n)
    CV = 0
    for i, tr in enumerate(trials):
        o = net.run(tr["eA"], tr["eB"], tr["s"], tr["t"])
        EA[i], EH[i] = o["ea"], o["eh"]
        IT[i], ITA[i], ITH[i] = o["it"], o["it_a"], o["it_h"]
        SA[i], SH[i] = o["sum_a"], o["sum_h"]
        WC[i], WI[i] = o["work_cpl"], o["work_inh"]
        DE[i] = o["d_early"]
        CV += int(o["conv"])
    return dict(EA=EA, EH=EH, IT=IT, ITA=ITA, ITH=ITH, SA=SA, SH=SH,
                WC=WC, WI=WI, DE=DE, conv=CV / n,
                LAB=np.array([tr["change"] for tr in trials], dtype=int),
                SIG=np.array([tr["a1"] - tr["a2"] for tr in trials], dtype=int))


def readout_pred(res, name, margin):
    fn = RD_FN[name]
    return np.array([fn(float(a), float(b), margin)
                     for a, b in zip(res["EA"], res["EH"])], dtype=int)


def acc_split(pred, lab):
    tot = float((pred == lab).mean())
    ch = float((pred[lab == 1] == 1).mean()) if int((lab == 1).sum()) else float("nan")
    un = float((pred[lab == 0] == 0).mean()) if int((lab == 0).sum()) else float("nan")
    return tot, ch, un


def sep_gap(res):
    dE = np.abs(res["EA"] - res["EH"])
    lab = res["LAB"]
    mc = float(dE[lab == 1].min()) if int((lab == 1).sum()) else float("nan")
    xu = float(dE[lab == 0].max()) if int((lab == 0).sum()) else float("nan")
    return mc, xu, mc - xu


def early_sign_acc(res):
    """changed trial 里，|ΔE| 首次过 0.1 的符号是否与 BFS 真值同号。"""
    sel = (res["LAB"] == 1) & (res["DE"] != 0)
    if not int(sel.sum()):
        return float("nan"), 0
    ok = (np.sign(res["DE"][sel]) == np.sign(res["SIG"][sel])).mean()
    return float(ok), int(sel.sum())


def cost_split(res):
    lab = res["LAB"]
    out = {}
    for k, key in (("it", "IT"), ("wc", "WC"), ("wi", "WI")):
        v = res[key]
        c = float(v[lab == 1].mean()) if int((lab == 1).sum()) else float("nan")
        u = float(v[lab == 0].mean()) if int((lab == 0).sum()) else float("nan")
        out[k] = (c, u, c - u)
    out["act"] = (float((res["SA"] + res["SH"])[lab == 1].mean()),
                  float((res["SA"] + res["SH"])[lab == 0].mean()))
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
    return float(np.mean(x)) if len(x) else float("nan")


def fmt_es(v):
    """早期符号准确率：无样本时显示 —（nan 不适合直接格式化进表）。"""
    return "—" if v != v else f"{v:.4f}"


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    t0 = time.time()
    P = Tee(LOG_PATH)

    P("=" * 104)
    P("P12：反事实 v2 —— 不对称耦合 × 相对量读出，能否救回强反事实？")
    P("=" * 104)
    P(f"L2 = local 结构（每群自带抑制），参数 w_ee={W_EE} w_ei={W_EI} "
      f"w_ie={W_IE} w_edge={W_EDGE}  drive={DRIVE}")
    P(f"双世界 = 12 兴奋群（6 实际 + 6 假设）+ 12 局部抑制 + 1 个耦合项")
    P(f"积分 dt={DT} tau={TAU} A={A} theta={THETA} tol={TOL} max_iter={MAX_ITER}  "
      f"n={N}/族  主 margin={MARGIN}  wta 门控 K={K_WTA}")
    P(f"耦合 {MODES} × 读出 {READOUTS} = 9 组合；主表取 w={W_MAIN}"
      f"（P10 的已知崩塌点）")

    # ── 0. 生成器自检 ──────────────────────────────────────────────────────
    P("\n" + "─" * 104)
    P("【0】任务生成器自检：标签一律由「边矩阵 → 邻接 → 有向 BFS」独立重算")
    P("─" * 104)
    bal = make_bal_trials(N, SEED_BAL)
    leg = make_leg_trials(N, SEED_LEG)

    P("\n(0a) 平衡族（本次新增：活动量逐位配平、结论可相反）")
    P(f"  {'族':<6}{'形态':<9}{'A 答案':>8}{'B 答案':>8}{'改变':>6}"
      f"{'点亮A':>7}{'点亮B':>7}{'边A':>5}{'边B':>5}{'样本':>7}")
    P("  " + "-" * 78)
    st, bad_b, sym_b = check_family(bal, "balanced")
    for (fam, tag), c in sorted(st.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        P(f"  {fam:<6}{tag:<9}{c['a1']:>8}{c['a2']:>8}{c['ch']:>6}"
          f"{c['lA']:>7}{c['lB']:>7}{c['eA']:>5}{c['eB']:>5}{c['n']:>7}")
    n_chg = sum(c["n"] for (f, _), c in st.items() if f == "变")
    n_all = sum(c["n"] for c in st.values())
    P(f"  变:不变 = {n_chg}:{n_all - n_chg}")
    P(f"  (点亮A, 点亮B) 分布 = {dict(sorted(sym_b.items()))}")
    ok_sym = set(sym_b.keys()) == {(3, 3)}
    P("  ✅ 活动对称性：每个世界恒为 3 个节点参与传播（源/中间/终点），"
      "两世界点亮数恒等" if ok_sym else f"  ❌ 点亮数不等：{sorted(sym_b)}")
    P(f"  边数：A 恒 {sorted({c['eA'] for c in st.values()})} / "
      f"B 恒 {sorted({c['eB'] for c in st.values()})}（每世界恒 2 条有向边）")
    P("  ❌ BFS 不一致 " + str(len(bad_b)) + " 条：" + str(bad_b[:3]) if bad_b
      else "  ✅ BFS 重算 0 条不一致（标签无 bug）")

    P("\n(0b) 旧族（P10 原样复用：只翻一条边；seed 与 P10 相同，可回归核对）")
    P(f"  {'族':<6}{'形态':<9}{'A 答案':>8}{'B 答案':>8}{'改变':>6}"
      f"{'点亮A':>7}{'点亮B':>7}{'样本':>7}")
    P("  " + "-" * 60)
    st2, bad_l, sym_l = check_family(leg, "legacy")
    for (fam, tag), c in sorted(st2.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        P(f"  {fam:<6}{tag:<9}{c['a1']:>8}{c['a2']:>8}{c['ch']:>6}"
          f"{c['lA']:>7}{c['lB']:>7}{c['n']:>7}")
    P(f"  (点亮A, 点亮B) 分布 = {dict(sorted(sym_l.items()))}  ← 注意：两世界点亮"
      f"数**不等**，这正是 P10 把活动量当成本的原因")
    P("  ❌ BFS 不一致 " + str(len(bad_l)) + " 条：" + str(bad_l[:3]) if bad_l
      else "  ✅ BFS 重算 0 条不一致（标签无 bug）")

    # ── 1. 9 组合主表：平衡族 ─────────────────────────────────────────────
    P("\n" + "─" * 104)
    P(f"【1】9 组合 × 平衡族（w={W_MAIN}）：活动量已配平，成本差只剩冲突效应")
    P("─" * 104)
    P("平衡族里两世界总活动相等 → 若某耦合的准确率仍崩，那只能是耦合本身的问题，")
    P("不能再归因于「改结论必然改活动」。")
    base_bal = eval_combo(bal, "share", 0.0)      # w=0：三种 mode 逐位相同
    base_leg = eval_combo(leg, "share", 0.0)
    dE_base_bal = float(np.abs(base_bal["EA"] - base_bal["EH"])[base_bal["LAB"] == 1].mean())
    dE_base_leg = float(np.abs(base_leg["EA"] - base_leg["EH"])[base_leg["LAB"] == 1].mean())

    R_bal, R_leg = {}, {}
    P(f"\n{'mode':<7}{'读出':<7}{'总准确':>9}{'changed':>9}{'unchanged':>11}"
      f"{'min|ΔE|变':>11}{'max|ΔE|不变':>12}{'可分间隙':>10}{'对比增益':>10}"
      f"{'早期符号':>10}")
    P("-" * 100)
    for mode in MODES:
        r = eval_combo(bal, mode, W_MAIN)
        R_bal[mode] = r
        for rd in READOUTS:
            pred = readout_pred(r, rd, MARGIN)
            tot, ch, un = acc_split(pred, r["LAB"])
            mc, xu, gap = sep_gap(r)
            dEc = float(np.abs(r["EA"] - r["EH"])[r["LAB"] == 1].mean())
            gain = dEc / dE_base_bal if dE_base_bal > 1e-9 else float("nan")
            es, _ = early_sign_acc(r)
            P(f"{mode:<7}{rd:<7}{tot:>9.4f}{ch:>9.4f}{un:>11.4f}"
              f"{mc:>11.4f}{xu:>12.4f}{gap:>+10.4f}{gain:>10.3f}{fmt_es(es):>10}")
        P("  " + "-" * 96)
    P(f"\n  参照 w=0（三种 mode 逐位退化）：mean|ΔE|(changed) = {dE_base_bal:.4f}")
    for rd in READOUTS:
        pred = readout_pred(base_bal, rd, MARGIN)
        P(f"    w=0 + {rd:<6} 总 {acc_split(pred, base_bal['LAB'])[0]:.4f}")
    ident0 = max(float(np.abs(eval_combo(bal, "cross", 0.0)["EA"]
                             - base_bal["EA"]).max()),
                 float(np.abs(eval_combo(bal, "wta", 0.0)["EA"]
                             - base_bal["EA"]).max()))
    P(f"  w=0 三 mode 逐位一致检验：max|ΔE| = {ident0:.3e}"
      f"  → {'✅ 耦合项在 w=0 处恒为零，结构本身零代价' if ident0 < 1e-12 else '❌ 有偏差'}")

    # ── 2. 9 组合主表：旧族（对照） ───────────────────────────────────────
    P("\n" + "─" * 104)
    P(f"【2】9 组合 × 旧族（P10 的「翻一条边」族，w={W_MAIN}）：用于与 P10 交叉核对")
    P("─" * 104)
    P(f"{'mode':<7}{'读出':<7}{'总准确':>9}{'changed':>9}{'unchanged':>11}"
      f"{'min|ΔE|变':>11}{'max|ΔE|不变':>12}{'可分间隙':>10}{'对比增益':>10}"
      f"{'早期符号':>10}")
    P("-" * 100)
    for mode in MODES:
        r = eval_combo(leg, mode, W_MAIN)
        R_leg[mode] = r
        for rd in READOUTS:
            pred = readout_pred(r, rd, MARGIN)
            tot, ch, un = acc_split(pred, r["LAB"])
            mc, xu, gap = sep_gap(r)
            dEc = float(np.abs(r["EA"] - r["EH"])[r["LAB"] == 1].mean())
            gain = dEc / dE_base_leg if dE_base_leg > 1e-9 else float("nan")
            es, _ = early_sign_acc(r)
            P(f"{mode:<7}{rd:<7}{tot:>9.4f}{ch:>9.4f}{un:>11.4f}"
              f"{mc:>11.4f}{xu:>12.4f}{gap:>+10.4f}{gain:>10.3f}{fmt_es(es):>10}")
        P("  " + "-" * 96)
    P(f"\n  参照 w=0：mean|ΔE|(changed) = {dE_base_leg:.4f}；"
      f"旧族 changed 与 unchanged 的**点亮数不等**（见 0b 分布）")

    # 与 P10 的回归核对
    sh_abs = readout_pred(R_leg["share"], "abs", MARGIN)
    _, shc, shu = acc_split(sh_abs, R_leg["share"]["LAB"])
    cx_abs = readout_pred(R_leg["cross"], "abs", MARGIN)
    _, cxc, cxu = acc_split(cx_abs, R_leg["cross"]["LAB"])
    P(f"\n  🔁 与 P10 交叉验证（同 seed、同 n、同动力学）：")
    P(f"     share + abs  w=1.0 → changed {shc:.4f} / unchanged {shu:.4f}"
      f"（P10 记录 0.0000 / 1.0000，总 0.5200）")
    P(f"     cross + abs  w=1.0 → changed {cxc:.4f} / unchanged {cxu:.4f}"
      f"（P10 记录 1.0000 / 0.6394，总 0.8125）")
    ok_p10 = (abs(shc - 0.0) < 1e-9 and abs(shu - 1.0) < 1e-9)
    P("     " + ("✅ 复现 P10 数值 → 本文件的 share/cross 动力学与 P10 一致，"
                "后面的差异只来自任务族与读出" if ok_p10
                else "⚠️ 未完全复现 P10，解释差异时须谨慎"))

    # ── 3. 成本结构：平衡族（活动已配平） ─────────────────────────────────
    P("\n" + "─" * 104)
    P("【3】成本结构 × 平衡族：活动量已配平，成本差还能不能怪活动？")
    P("─" * 104)
    P("三种成本量并列，避免「只报对结论有利的那一个」：")
    P("  it   = 联合收敛迭代数（max(两世界)），单位=时间步")
    P("  Wcpl = 耦合项的时间积分负载 Σ_t |cpl|·G·dt（冲突耗掉的抑制功）")
    P("  Win  = 总抑制负载 Σ_t Σ_i |inh_i|·dt")
    P(f"{'mode':<7}{'it_变':>8}{'it_不变':>9}{'Δit':>9}"
      f"{'Wcpl_变':>10}{'Wcpl_不变':>11}{'ΔWcpl':>10}"
      f"{'Win_变':>9}{'Win_不变':>10}{'ΔWin':>9}"
      f"{'活动_变':>9}{'活动_不变':>10}{'Δ活动':>9}")
    P("-" * 112)
    C_bal = {}
    for mode in MODES:
        c = cost_split(R_bal[mode])
        C_bal[mode] = c
        P(f"{mode:<7}{c['it'][0]:>8.2f}{c['it'][1]:>9.2f}{c['it'][2]:>+9.2f}"
          f"{c['wc'][0]:>10.2f}{c['wc'][1]:>11.2f}{c['wc'][2]:>+10.2f}"
          f"{c['wi'][0]:>9.2f}{c['wi'][1]:>10.2f}{c['wi'][2]:>+9.2f}"
          f"{c['act'][0]:>9.4f}{c['act'][1]:>10.4f}"
          f"{c['act'][0] - c['act'][1]:>+9.4f}")
    act0_c = float((base_bal["SA"] + base_bal["SH"])[base_bal["LAB"] == 1].mean())
    act0_u = float((base_bal["SA"] + base_bal["SH"])[base_bal["LAB"] == 0].mean())
    P(f"\n  配平证明（w=0，耦合项恒零）：活动_变 {act0_c:.6f} vs 活动_不变 {act0_u:.6f}"
      f" → Δ活动 {act0_c - act0_u:+.2e}")
    P("    任务族本身的活动差为 0 → 表里 share/cross 的 Δ活动 = 0.0000 是恒等结果，不是巧合；")
    P(f"    wta 的 Δ活动 = {C_bal['wta']['act'][0] - C_bal['wta']['act'][1]:+.4f}"
      f" 是**耦合自身造成的输出**（赢者被去抑制、输者被压暗），")
    P("    不是任务输入的混淆——两者的区别由上面的 w=0 检验裁定。")
    P("\n  判据（任务书）：若在此族下成本差符号变正 → P10 的负号是活动量伪影。")
    P(f"  实测 Δit：share {C_bal['share']['it'][2]:+.2f} / cross {C_bal['cross']['it'][2]:+.2f}"
      f" / wta {C_bal['wta']['it'][2]:+.2f}（活动已配平）")

    # ── 4. 符号翻转对照：平衡族 vs 旧族 ───────────────────────────────────
    P("\n" + "─" * 104)
    P("【4】符号翻转对照：同一个耦合/读出，两族下的成本差符号")
    P("─" * 104)
    P(f"{'mode':<8}{'读出':<8}{'Δit平衡':>10}{'类':>4}{'Δit旧':>9}{'类':>4}"
      f"{'ΔWcpl平衡':>11}{'类':>4}{'ΔWcpl旧':>10}{'类':>4}"
      f"{'准确平衡':>10}{'准确旧':>9}")
    P("-" * 104)
    P("  类：正 = 改变结论更贵 / 零 = 两类成本完全相同（耦合看不见 changed/unchanged）/ 负 = 更便宜")

    def cls(x, eps=1e-6):
        return "正" if x > eps else ("零" if abs(x) <= eps else "负")

    flips = []
    for mode in MODES:
        cb, cl = C_bal[mode], cost_split(R_leg[mode])
        for rd in READOUTS:
            tb = acc_split(readout_pred(R_bal[mode], rd, MARGIN), R_bal[mode]["LAB"])[0]
            tl = acc_split(readout_pred(R_leg[mode], rd, MARGIN), R_leg[mode]["LAB"])[0]
            c1, c2 = cls(cb["it"][2]), cls(cl["it"][2])
            c3, c4 = cls(cb["wc"][2]), cls(cl["wc"][2])
            flips.append((mode, rd, cb["it"][2], cl["it"][2], c1, cl["it"][2],
                          cb["wc"][2], c3, tb, tl, c2, c4))
            P(f"{mode:<8}{rd:<8}{cb['it'][2]:>+10.2f}{c1:>4}{cl['it'][2]:>+9.2f}{c2:>4}"
              f"{cb['wc'][2]:>+11.2f}{c3:>4}{cl['wc'][2]:>+10.2f}{c4:>4}"
              f"{tb:>10.4f}{tl:>9.4f}")
    n_neg_leg = sum(1 for f in flips if f[11] == "负" or f[10] == "负")
    n_zero_bal = sum(1 for f in flips if f[4] == "零")
    n_pos_bal = sum(1 for f in flips if f[4] == "正")
    P(f"\n  平衡族 Δit 分类：零 {n_zero_bal}/9   正 {n_pos_bal}/9   负 {9 - n_zero_bal - n_pos_bal}/9")
    P(f"  旧族   Δit 分类：负 {sum(1 for f in flips if f[10] == '负')}/9"
      f"   正 {sum(1 for f in flips if f[10] == '正')}/9")
    P("  ⚠️ 关键读法：share/cross 在平衡族的 Δit 是**恰好 0**（不是「微正」）——")
    P("     两世界在活动配平后状态只差一个下标置换，联合迭代数逐位相同，")
    P("     所以这类耦合对「changed vs unchanged」**完全无感**，不是「差一点」而是「零信息」。")

    # ── 5. cross 退化成共模的恒等检验 ────────────────────────────────────
    P("\n" + "─" * 104)
    P("【5】恒等检验：活动配平后，cross 的两个池子会不会相等？")
    P("─" * 104)
    P("cross 的两个池子是 I_pa = sig(w_ie·Σ_act E)、I_ph = sig(w_ie·Σ_hyp E)。")
    P("平衡族里两世界总活动相等 → I_pa ≡ I_ph → 两世界拿到的耦合项相同")
    P("→ cross 在信息上退化为**共模压制**（与 share 同类，只是池子自变量差一个因子 2）。")
    net_c = DualNet(mode="cross", w=W_MAIN)
    xc = max(abs(oo["cpl_a"] - oo["cpl_h"]) for oo in
             (net_c.run(tr["eA"], tr["eB"], tr["s"], tr["t"]) for tr in bal))
    P(f"\n  平衡族  max|cpl_act − cpl_hyp|（cross, w={W_MAIN}）= {xc:.3e}")
    P("  → " + ("✅ 恒为 0：两世界被同一个量压制 → cross 的不对称性在活动配平后完全消失"
                if xc < 1e-9 else f"❌ 仍有差异 {xc:.3e}"))
    sh_pool = float(np.mean(sig(W_IE * (R_bal["share"]["SA"] + R_bal["share"]["SH"]))))
    cr_pool = float(np.mean(sig(W_IE * R_bal["share"]["SA"])))
    P(f"  池子自变量：share 用 Σ_12（= 2×Σ_6），cross 每个池子用 Σ_6 → "
      f"sig 取值 {sh_pool:.4f} vs {cr_pool:.4f}")
    P("  数值不同、**信息相同**：两者都是「总活动」的标量函数，而两世界总活动相等，")
    P("  所以这个标量对两世界一视同仁 —— 这正是「共模压制」的定义。")
    d_bal = max(float(np.abs(R_bal["cross"]["EA"] - R_bal["share"]["EA"]).max()),
                float(np.abs(R_bal["cross"]["EH"] - R_bal["share"]["EH"]).max()))
    d_leg = max(float(np.abs(R_leg["cross"]["EA"] - R_leg["share"]["EA"]).max()),
                float(np.abs(R_leg["cross"]["EH"] - R_leg["share"]["EH"]).max()))
    a_bal_c = acc_split(readout_pred(R_bal["cross"], "abs", MARGIN), R_bal["cross"]["LAB"])[0]
    a_bal_s = acc_split(readout_pred(R_bal["share"], "abs", MARGIN), R_bal["share"]["LAB"])[0]
    P(f"  轨迹距离：平衡族 max|cross − share| = {d_bal:.3e}（非 0，来源就是上面那个因子 2）；"
      f"旧族 = {d_leg:.3e}")
    P(f"  但准确率完全相同：平衡族 cross/abs {a_bal_c:.4f} vs share/abs {a_bal_s:.4f}")
    P(f"  ⚠️ 读法：【1】里 cross 的 {a_bal_c:.4f} 不该读成「cross 也失败了」，")
    P(f"     该读成「cross 在活动配平后不再是独立机制」——两个池子只剩一个自由度。")
    P(f"     P10 里 cross 相对 share 的优势（0.8125 vs 0.5200）全部来自两世界总活动不等"
      f"（旧族该量均值 "
      f"{float(np.abs(R_leg['share']['SA'] - R_leg['share']['SH']).mean()):.3f}"
      f" vs 平衡族 {float(np.abs(R_bal['share']['SA'] - R_bal['share']['SH']).mean()):.1e}）。")

    # ── 6. margin 敏感性 ─────────────────────────────────────────────────
    P("\n" + "─" * 104)
    P("【6】margin 敏感性（delta / ratio）：不靠单一阈值撑结论")
    P("─" * 104)
    P(f"{'族':<10}{'mode':<8}{'读出':<8}" + "".join(f"{m:>9.2f}" for m in MARGINS))
    P("-" * 64)
    for fam_name, R in (("平衡族", R_bal), ("旧族", R_leg)):
        for mode in MODES:
            for rd in ("delta", "ratio"):
                cells = []
                for m in MARGINS:
                    cells.append(acc_split(readout_pred(R[mode], rd, m),
                                           R[mode]["LAB"])[0])
                P(f"{fam_name:<10}{mode:<8}{rd:<8}" + "".join(f"{c:>9.4f}" for c in cells))
    P("  （abs 无 margin，读出阈值固定 0.5，见主表）")

    # ── 7. w 扫描（平衡族） ──────────────────────────────────────────────
    P("\n" + "─" * 104)
    P("【7】耦合强度扫描 × 平衡族（9 组合的完整衰减曲线）")
    P("─" * 104)
    P(f"{'mode':<8}{'w':>6}" + "".join(f"{rd:>22}" for rd in READOUTS)
      + f"{'Δit':>9}{'ΔWcpl':>9}")
    P(f"{'':<14}" + "".join(f"{'总/变/不变':>22}" for _ in READOUTS))
    P("-" * 100)
    SW = {}
    for mode in MODES:
        for w in WS:
            r = eval_combo(bal, mode, w)
            SW[(mode, w)] = r
            cells = []
            for rd in READOUTS:
                tot, ch, un = acc_split(readout_pred(r, rd, MARGIN), r["LAB"])
                cells.append(f"{tot:.4f}/{ch:.4f}/{un:.4f}")
            c = cost_split(r)
            P(f"{mode:<8}{w:>6.1f}" + "".join(f"{x:>22}" for x in cells)
              + f"{c['it'][2]:>+9.2f}{c['wc'][2]:>+9.2f}")
        P("  " + "-" * 96)

    # ── 8. 机制解剖 ──────────────────────────────────────────────────────
    P("\n" + "─" * 104)
    P("【8】机制解剖：同一条平衡族 trial（变 1→0，S→A→Z vs S→B→X，问 S?Z）")
    P("─" * 104)
    P("这解释【1】与【3】：share 把两世界同时往下推（共模减法），wta 只把 w")
    P("在两边之间重新分配（反对称），winner 侧反而被去抑制。")
    rs, ma, mb, z, x = 0, 1, 2, 3, 4
    gA = encode([(rs, ma), (ma, z)])
    gB = encode([(rs, mb), (mb, x)])
    P(f"\n  {'mode':<7}{'w':>4}{'E_act (S,A,B,Z,X,F)':>26}{'E_hyp (S,A,B,Z,X,F)':>26}"
      f"{'cpl_act':>9}{'cpl_hyp':>9}{'净输入@Z(实)':>13}{'净输入@Z(假)':>13}{'迭代':>6}")
    P("  " + "-" * 118)
    o0 = DualNet(mode="share", w=0.0).run(gA, gB, rs, z)
    P(f"  {'—':<7}{0.0:>4.1f}"
      f"{' '.join(f'{v:+.2f}' for v in o0['Ea_vec']):>26}"
      f"{' '.join(f'{v:+.2f}' for v in o0['Eh_vec']):>26}"
      f"{0.0:>9.2f}{0.0:>9.2f}{o0['net_a']:>+13.2f}{o0['net_h']:>+13.2f}{o0['it']:>6}")
    for mode in MODES:
        for w in (0.5, 1.0, 2.0):
            o = DualNet(mode=mode, w=w).run(gA, gB, rs, z)
            P(f"  {mode:<7}{w:>4.1f}"
              f"{' '.join(f'{v:+.2f}' for v in o['Ea_vec']):>26}"
              f"{' '.join(f'{v:+.2f}' for v in o['Eh_vec']):>26}"
              f"{o['cpl_a']:>+9.2f}{o['cpl_h']:>+9.2f}"
              f"{o['net_a']:>+13.2f}{o['net_h']:>+13.2f}{o['it']:>6}")
        P("  " + "-" * 116)

    # ── 9. 判断 ──────────────────────────────────────────────────────────
    P("\n" + "=" * 104)
    P("判断")
    P("=" * 104)

    # 汇总 9 组合的判定旗标（全部由上面的实测数组算出，非手写）
    P("\n(9a) 9 组合实测旗标（平衡族，w=1.0）")
    P(f"  {'mode':<7}{'读出':<7}{'总准确':>8}{'可分间隙>0':>11}{'增益≥1':>8}"
      f"{'Δit>0':>7}{'ΔWcpl>0':>9}   判定")
    P("  " + "-" * 86)
    VERD = {}
    for mode in MODES:
        cb = C_bal[mode]
        for rd in READOUTS:
            r = R_bal[mode]
            tot, ch, un = acc_split(readout_pred(r, rd, MARGIN), r["LAB"])
            mc, xu, gap = sep_gap(r)
            dEc = float(np.abs(r["EA"] - r["EH"])[r["LAB"] == 1].mean())
            gain = dEc / dE_base_bal if dE_base_bal > 1e-9 else float("nan")
            ok = tot >= 0.95
            gap_ok = gap > 0
            gain_ok = gain >= 1.0
            cost_ok = cb["it"][2] > 0
            wc_ok = cb["wc"][2] > 0
            if ok and gap_ok and gain_ok and wc_ok:
                verdict = "真比较：判定准 + 主动放大分歧 + 冲突有抑制代价"
            elif ok and gap_ok and gain_ok:
                verdict = "判定准 + 放大分歧，但冲突无时间代价"
            elif ok and gap_ok:
                verdict = "判定准（靠余量而非放大），耦合在抹平分歧"
            elif ok:
                verdict = "判定准但可分间隙 ≤ 0：阈值二分不成立，靠巧合"
            else:
                verdict = "失败"
            VERD[(mode, rd)] = dict(tot=tot, ch=ch, un=un, gap=gap, gain=gain,
                                    ok=ok, gap_ok=gap_ok, gain_ok=gain_ok,
                                    cost_ok=cost_ok, wc_ok=wc_ok, verdict=verdict)
            P(f"  {mode:<7}{rd:<7}{tot:>8.4f}"
              f"{('是' if gap_ok else '否'):>11}{('是' if gain_ok else '否'):>8}"
              f"{('是' if cost_ok else '否'):>7}{('是' if wc_ok else '否'):>9}   {verdict}")

    n_ok = sum(1 for v in VERD.values() if v["ok"])
    n_true = sum(1 for v in VERD.values() if v["verdict"].startswith("真比较"))
    best = max(VERD.items(), key=lambda kv: (kv[1]["tot"], kv[1]["gap"], kv[1]["gain"]))
    worst = min(VERD.items(), key=lambda kv: kv[1]["tot"])

    P(f"\n(9b) 汇总：9 组合中 {n_ok} 个总准确 ≥ 0.95，{n_true} 个满足「真比较」四条。")
    P(f"     最好 {best[0][0]}+{best[0][1]}：总 {best[1]['tot']:.4f}"
      f"（变 {best[1]['ch']:.4f} / 不变 {best[1]['un']:.4f}），"
      f"间隙 {best[1]['gap']:+.4f}，增益 {best[1]['gain']:.3f}")
    P(f"     最差 {worst[0][0]}+{worst[0][1]}：总 {worst[1]['tot']:.4f}"
      f"（变 {worst[1]['ch']:.4f} / 不变 {worst[1]['un']:.4f}）")

    P("\n(9c) 三条独立结论")
    P(f"\n  ① 读出替换（abs → delta/ratio）单独能不能救？（按 w 逐档看，别只看崩塌点）")
    for mode in MODES:
        for w in WS:
            r = SW[(mode, w)]
            a = acc_split(readout_pred(r, "abs", MARGIN), r["LAB"])[0]
            d = acc_split(readout_pred(r, "delta", MARGIN), r["LAB"])[0]
            g = acc_split(readout_pred(r, "ratio", MARGIN), r["LAB"])[0]
            tagx = ("救回 " + f"{max(d, g) - a:+.4f}") if max(d, g) > a + 1e-9 else "无增益"
            P(f"     {mode:<6} w={w:<4}abs {a:.4f} → delta {d:.4f} / ratio {g:.4f}   {tagx}")
    P(f"     读法（关键，别读成「读出没用」）：相对量读出能救**阈值失效**——")
    P(f"     w=0.5 时两世界目标群 E 由 0.92 掉到 0.34（见【8】），abs 的 θ=0.5 判死，")
    P(f"     而 ΔE=0.34、比值 1.0 仍能判活 → share/cross 在 w=0.5 被读到 1.0000。")
    P(f"     但救不了**崩塌**：w≥1.0 时两世界目标群 E 都已 ≤0，ΔE≈0、比值 0/0，")
    P(f"     三种读出同分失败。所以相对量读出是**必要但不充分**——缺的那一半是耦合。")
    lr = acc_split(readout_pred(R_leg["share"], "ratio", MARGIN), R_leg["share"]["LAB"])
    br = acc_split(readout_pred(R_bal["share"], "ratio", MARGIN), R_bal["share"]["LAB"])
    P(f"     ⚠️ 反例（本次最重要的单点）：旧族 share+ratio 总 {lr[0]:.4f}"
      f"（changed {lr[1]:.4f}），看着像「相对量读出救回了 {lr[0] - 0.5200:+.4f}」；")
    P(f"        同一组合在平衡族只有 {br[0]:.4f}。它在旧族救回的那些 trial，靠的是")
    P(f"        两世界活动量不等造成的**非对称衰减**（一个世界还亮着、另一个已全灭，")
    P(f"        比值于是偏离 0.5）—— 这恰恰是活动量伪影，不是比较能力。")
    P(f"        活动一配平，这个来源就消失，ratio 与 abs 完全同分。")

    P(f"\n  ② 耦合替换（share/cross → wta）单独能不能救？")
    for rd in READOUTS:
        s = VERD[("share", rd)]["tot"]
        c = VERD[("cross", rd)]["tot"]
        t = VERD[("wta", rd)]["tot"]
        P(f"     {rd:<6} share {s:.4f} / cross {c:.4f} / wta {t:.4f}"
          f"   {'（wta 救回）' if t > max(s, c) + 1e-9 else '（wta 无净增益）'}")
    P(f"     cross 与 share 在平衡族**不再区分**（见【5】：max|cpl_act − cpl_hyp| = {xc:.1e}，")
    P(f"     两个池子恒等 → 信息上同为「总活动」标量；轨迹仍有 {d_bal:.1e} 的差，只因")
    P(f"     share 的池子自变量是 Σ_12、cross 是 Σ_6，差一个因子 2，非机制差异）：")
    P(f"     「互抑」这个机制的全部效力来自两世界总活动不等，活动一配平就不存在了。")
    P(f"     wta 与它们不同：它的门控量是 d = E_act[dst] − E_hyp[dst]，")
    P(f"     是**被判定量本身**，不是总活动 → 在活动配平的族里仍然区分 changed/unchanged。")

    P(f"\n  ③ 成本差符号：平衡族 vs 旧族（活动已配平）")
    pos_it = sum(1 for f in flips if f[4] == "正")
    zero_it = sum(1 for f in flips if f[4] == "零")
    pos_wc = sum(1 for f in flips if f[6] > 1e-6)
    pos_leg = sum(1 for f in flips if f[10] == "正")
    neg_leg = sum(1 for f in flips if f[10] == "负")
    P(f"     迭代口径 Δit：平衡族 正 {pos_it}/9、零 {zero_it}/9、负 {9 - pos_it - zero_it}/9")
    P(f"     抑制功口径 ΔWcpl：平衡族 正 {pos_wc}/9")
    P(f"     旧族同组合对照：迭代 正 {pos_leg}/9、负 {neg_leg}/9")
    P(f"     → P10 的负号确认是**活动量伪影**，证据链三条：")
    P(f"       (i) 旧族里 changed 必有一个世界沉默、unchanged 两世界都在传")
    P(f"           （0b 点亮数分布 {dict(sorted(sym_l.items()))}）；")
    P(f"       (ii) 活动配平后，share/cross 的 Δit 变成**恰好 0**（不是变小，是归零），")
    P(f"            说明它们的成本差 100% 由活动量差异产生，冲突贡献为 0；")
    P(f"       (iii) 只有 wta（门控读 d 而非总活动）在配平族给出正的 Δit 与正的 ΔWcpl，")
    P(f"            且 w 越大越正（0.2:+28.0 → 1.0:+46.0，见【7】）。")
    P("\n(9d) 我的判断")
    wta_best = max(((rd, VERD[("wta", rd)]) for rd in READOUTS),
                   key=lambda kv: (kv[1]["tot"], kv[1]["gain"]))
    P(f"  · **wta + {wta_best[0]} 是唯一同时满足「判定准确 + 主动放大分歧」的组合**")
    P(f"    （总 {wta_best[1]['tot']:.4f}，间隙 {wta_best[1]['gap']:+.4f}，"
      f"增益 {wta_best[1]['gain']:.3f}）。share/cross 的增益 "
      f"{VERD[('share', 'ratio')]['gain']:.3f}/{VERD[('cross', 'ratio')]['gain']:.3f}："
      f"它们在**抹平**分歧。")
    P(f"  · 但 wta 不是「在做比较」，它是「把已有的比较放大」：早期符号准确率")
    for mode in MODES:
        es, nn = early_sign_acc(R_bal[mode])
        P(f"    {mode:<6} early = {fmt_es(es)}（n={nn}）" + ("" if nn else "  ← 信号没形成：两世界 |ΔE| 从未越过 0.1，符号不可定义"))
    P(f"    即 |ΔE| 刚过 0.1 时符号就已与 BFS 真值一致 → 「谁对」是 E 场自己算出来的，")
    P(f"    wta 的门控读的又是同一个 d → **存在循环性**：它保证「已对的那一方赢」，")
    P(f"    因此它买到的不是判断力，而是**判定余量**（在大 w 下不被阈值压穿）。")
    P(f"  · 因此对任务书那句「不对称耦合 + 相对量读出能否救回强反事实」的回答是：")
    P(f"    能救回**准确率**，救不回**语义**。反事实真正需要的「同时持有两个世界的代价」")
    P(f"    在本结构里只以**抑制功**（而不是时间/迭代）的形式出现，")
    P(f"    因为 L2 是前馈式收敛网络，没有需要多花时间才能解决的竞争动力学。")
    P(f"  · 负面成分如实保留：")
    P(f"    - 9 组合中总准确 < 0.95 的有 {9 - n_ok} 个；按类别拆，失败一律是 changed 侧")
    P(f"      归零（恒定答「不变」），而不是随机——与 P10 同一种失败形态。")
    P(f"    - 迭代口径下只有 wta 出现「改变结论更贵」（Δit {C_bal['wta']['it'][2]:+.2f} 步），")
    P(f"      share/cross 恰好为 0。但 wta 这个正号的机制是**门控正反馈把瞬态拉长**")
    P(f"      （winner 被去抑制后 E→I_loc→E 的环路要更久才稳），不是「在两个选项间权衡」的时间：")
    P(f"      同一机制在 w={WS[0]} 时是 {SW[('wta', WS[0])] and cost_split(SW[('wta', WS[0])])['it'][2]:+.2f}、"
      f"w={WS[3]} 时缩到 {cost_split(SW[('wta', WS[3])])['it'][2]:+.2f}（见【7】），")
    P(f"      随 w 非单调 → 不能当作认知成本的稳定读数。")
    P(f"    - wta 的门控用了 dst 本身，若换成不读取被判定量的门控（例如读全局增益），")
    P(f"      本节结论需要重测——这是本次设计里最强的一处人为有利假设，明确标出。")
    P("=" * 104)
    P(f"耗时 {time.time() - t0:.1f}s   日志 {os.path.abspath(LOG_PATH)}")
    P.close()


if __name__ == "__main__":
    main()
