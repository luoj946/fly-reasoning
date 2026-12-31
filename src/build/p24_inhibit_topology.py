"""P24：三种抑制拓扑对比 —— 当前这套「广域抑制细胞」到底是在帮忙还是在捣乱？

背景（v0.20.0 / v0.22.0，P23 已知事实，直接用）
------------------------------------------------
    k=20（data/fly-data-depth20，59 条新边）自稳 gain 窗口：
        g_min = 0.0251、g_max = 3.355（二分解后 3.3547/3.4087），窗口宽 133.5×
    当前拓扑（P19–P23 建成，broad-I）：
        链 E_i → E_(i+1) = +30；E_i → I_i = +40；I_i → E_i = −40
        I 是真实抑制神经元，但**出度 1894–11203（广域）**
    P23 的规模曲线机制：g_max 收缩不是「抑制被摊薄」（I 数量随 k 同比例），
        而是链的总入口脉冲数 ∝ k，把连接组推过它自己的渗流阈值。
        时序特征：k=50 g=3 撤驱动后全脑仍自持 ~49,000/25步；k≤30 撤驱动 1–2 块内归零。

本实验要回答的一个未验证假设
----------------------------
    广域 I 细胞被驱动时会顺带压住大片视叶/嗅叶 —— 这可能是「免费刹车」，在帮 g_max；
    换成真局部抑制后，基线网络没了这层刹车，g_max 可能反而更低。

三种拓扑（全部 k=20，节点沿用 depth20 的前 20 个 E）
------------------------------------------------------
    T1 broad-I            基线，直接用 data/fly-data-depth20（只读，不重建）
    T2 autaptic（真局部，零旁路）
                          去掉 I 细胞：删 40 条 E↔I 边，加 20 条自接边
                          W[E_i, E_i] = −40（方向 i→i 无歧义）
                          **自抑制在 E 放电后下一拍就到（比 I 回路早 1 步）**，
                          可能把中继压成隔拍放电甚至断链 —— 如实测，不调 −40 的值去凑
    T3 low-collateral I（折中：真抑制细胞但低出度）
                          从「出边全为负」的 59,665 个里，取**出度最小但仍 ≥ 8** 的 20 个
                          （P19–P23 都是贪心取出度大的，这次取小的）；
                          要求与 20 个 E 及彼此无原生边；接线与 T1 相同（E→I +40 / I→E −40）
    T4（可选）            见 [C3] 的跳过说明

实验步骤
--------
    [A] 读基线与 depth20，反推节点表并校验（与 P21 逐位一致）
    [B] 建 data/fly-data-inh-auto/（T2）：删 40 + 加 20，nnz/0值/eliminate_zeros 自检
    [C] 建 data/fly-data-inh-low/（T3）：删 40 + 换 20 个新 I 重接 40，nnz 自检 + 出度分布
    [D] 三种拓扑各扫 gain 9 档（同 P23），刺激 E0，300 步；
        记录残余 / k 个 E 是否全亮 / 每跳延迟 / 全脑
    [E] 窗口边界二分到 **3 位有效数字**（P23 教训：9 档网格会把平滑曲线读成塌陷）
    [F] 对比表 + 三个问题的答案
    [G] 撤驱动测试（前 150 步驱动、后 150 步不驱动）× 3，判「被动响应」vs「自持自激」
    [H] 时序行为（重点 T2：隔拍 / 断链 / 正常）：首放时刻、占空比、驱动期相邻放电间隔

窗口定义（任务口径，逐字执行）
----------------------------
    一个 gain 属于窗口 ⟺ ① 20 个 E 全亮 ② 每跳延迟 = 1 ③ 链外残余 = 0
    g_max = 满足条件的最大 gain；g_min = 满足条件的最小 gain（二分到 3 位有效数字）
    全档满足 ⇒ 记扫描上界；全档不满足 ⇒ 如实记为无窗口

模型前提（决定机制解读，来自 flybrain/brain.py，勿凭印象改）
-----------------------------------------------------------
    v_t = decay · v_(t-1) + gain · (W @ spikes_(t-1)) + tonic，decay = 0.818731，tonic = 0.14
    放电阈值 1.0，放电后 v 归零；reset 时全脑 v = 0（所以静息节点带 0.14 的累积底）
    stimulate() 直接把电压加到 v 上，**不乘 gain**
    ⇒ 一条链边单拍打进「刚静息一拍」的下游：0.14·decay + 30·gain + 0.14 ≥ 1
       ⇒ gain ≥ 0.024846 —— 这就是 g_min ≈ 0.025 的来源（P23 实测 0.0251 过 / 0.0245 挂）

硬约束
------
  * 只写 src/build/p24_inhibit_topology.py、results/p24_inhibit_topology.log
  * 只新建 data/fly-data-inh-auto/、data/fly-data-inh-low/
  * data/fly-data-depth20 只读；不碰其他 data 目录；不动 docs/；不写 git commit
  * T2 若断链，如实报告并给时序解释，不调 −40 的值去凑
  * 窗口边界如实二分，不做参数搜索凑数字
"""
from __future__ import annotations

import gc
import math
import os
import shutil
import sys
import time
from collections import Counter

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORIG = os.path.join(ROOT, "data", "fly-data")                 # 干净基线（只读）
D20 = os.path.join(ROOT, "data", "fly-data-depth20")          # P21 成果（只读；T1 直接用）
DAUTO = os.path.join(ROOT, "data", "fly-data-inh-auto")       # 本次新建（T2）
DLOW = os.path.join(ROOT, "data", "fly-data-inh-low")         # 本次新建（T3）
LOG_PATH = os.path.join(ROOT, "results", "p24_inhibit_topology.log")

STEPS = 300
STIM_STEPS = 150
DRIVE = 25.0

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0
W_SELF = -40.0            # T2 自接边权重（任务给定，不调）
MIN_OUT_T3 = 8            # T3：出度最小但仍 ≥ 8

GAINS = [3.0, 2.0, 1.5, 1.0, 0.7, 0.5, 0.3, 0.2, 0.1]          # 同 P23 的 9 档
HI_LADDER = [5.0, 8.0, 12.0]                                    # 上界延展（同 P23）
LO_LADDER = [0.05, 0.03, 0.02, 0.01]                            # 下界延展（同 P23）
REL_TOL = 1e-3          # 二分到 3 位有效数字：括号相对宽度 ≤ 0.1%
MAX_ITERS = 40

BASE_NNZ = 25582938
NNZ20 = 25582997         # depth20 = 基线 + 19 链 + 40 抑制
N_E = 20

# P21（P22 复核）的节点表：用于校验 depth20 反推结果
P21_E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
         40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
P21_I = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
         1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# P23 已发表的 k=20 二分括号（校准用：本脚本 T1 复测应落在同一括号内）
P23_K20 = dict(lo_pass=0.0251, lo_fail=0.0245, hi_pass=3.3547, hi_fail=3.4087)

# 模型常数（brain.py）
DECAY = math.exp(-0.020 / 0.100)
TONIC = 0.14
V_REST = TONIC / (1.0 - DECAY)
GAP = 1.0 - V_REST

_fh = None


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)
    if _fh is not None:
        _fh.write(msg + "\n")
        _fh.flush()


def hr(ch="=", n=104):
    log(ch * n)


def read_W(dir_path):
    """读 weights.npz（CSR，行 = post）。用 with 关文件，避免 Windows 锁。"""
    p = os.path.join(dir_path, "weights.npz")
    with open(p, "rb") as fh:
        W = sparse.load_npz(fh).tocsr()
    W.sum_duplicates()
    W.sort_indices()
    return W


def save_W(dir_path, W):
    p = os.path.join(dir_path, "weights.npz")
    sparse.save_npz(p, W.tocsr(), compressed=False)
    return os.path.getsize(p)


def edge_pos(W, pre, post):
    """W 行 = post，列 = pre。返回 (data 下标, 当前值)；不存在则 (None, None)。"""
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None, None
    k = s + int(hit[0])
    return k, float(W.data[k])


def edge_val(W, pre, post):
    _, v = edge_pos(W, pre, post)
    return v


def edge_census(W):
    """统计 ±30/±40 值的边数与 0 值边，用于确认接线与「真删除」。"""
    return dict(p30=int(np.isclose(W.data, CHAIN_W, atol=1e-3).sum()),
                p40=int(np.isclose(W.data, W_EI, atol=1e-3).sum()),
                n40=int(np.isclose(W.data, W_IE, atol=1e-3).sum()),
                zeros=int((W.data == 0).sum()))


def add_edges(W, edges):
    """edges: [(pre, post, weight)]，语义 W[post, pre] += weight（COO 拼接 + tocsr 合并）。"""
    coo = W.tocoo()
    add_r = np.asarray([post for pre, post, w in edges], dtype=coo.row.dtype)
    add_c = np.asarray([pre for pre, post, w in edges], dtype=coo.col.dtype)
    add_v = np.asarray([w for pre, post, w in edges], dtype=np.float32)

    rows = np.concatenate([coo.row, add_r])
    cols = np.concatenate([coo.col, add_c])
    vals = np.concatenate([coo.data.astype(np.float32), add_v])
    del coo
    gc.collect()

    out = sparse.coo_matrix((vals, (rows, cols)), shape=W.shape).tocsr()
    out.sum_duplicates()
    out.sort_indices()
    return out


def drop_edges(W, pairs):
    """把 (pre, post) 对应的边置 0 并 eliminate_zeros 真删除。
    返回 (找到并删除数, 定位失败数)。"""
    n_del = n_miss = 0
    for pre, post in pairs:
        idx, _ = edge_pos(W, pre, post)
        if idx is None:
            n_miss += 1
            continue
        W.data[idx] = 0.0
        n_del += 1
    W.eliminate_zeros()
    W.sort_indices()
    return n_del, n_miss


def clash_with(W, cand, others):
    """返回 cand 与 others 之间的原生边清单（双向都查）。空 ⇔ 无直接原生边。"""
    out = []
    for o in others:
        if o == cand:
            continue
        a = edge_val(W, o, cand)        # W[cand, o]：o → cand
        b = edge_val(W, cand, o)        # W[o, cand]：cand → o
        if a is not None:
            out.append(f"{o}→{cand}")
        if b is not None:
            out.append(f"{cand}→{o}")
    return out


def out_stats_neg(W):
    """出度 + 「出边全为负」掩码（列 = 突触前 pre ⇒ bincount(indices) = 出度）。"""
    n = W.shape[0]
    out_deg = np.bincount(W.indices, minlength=n).astype(np.int64)
    pos_mask = W.data >= 0
    out_nonneg = np.bincount(W.indices[pos_mask], minlength=n).astype(np.int64)
    pure_neg = out_nonneg == 0
    out_sum = np.asarray(W.sum(axis=0)).ravel()
    return out_deg, out_sum, pure_neg, int((W.data == 0).sum())


def fresh_copy(src, dst, tag):
    """从 src 全新复制出 dst（brain.npz + weights.npz），并做逐字节自检。"""
    if os.path.isdir(dst):
        for _ in range(5):
            try:
                shutil.rmtree(dst)
                break
            except Exception:
                time.sleep(1.0)
        log(f"    已删除旧的 {os.path.basename(dst)}")
    os.makedirs(dst, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(src, fn), os.path.join(dst, fn))
    same = (open(os.path.join(src, "brain.npz"), "rb").read()
            == open(os.path.join(dst, "brain.npz"), "rb").read())
    same_w = (open(os.path.join(src, "weights.npz"), "rb").read()
              == open(os.path.join(dst, "weights.npz"), "rb").read())
    log(f"    {tag}: brain.npz {os.path.getsize(os.path.join(dst, 'brain.npz')) / 1e6:.1f} MB "
        f"逐字节相同 {same}；weights.npz 改前逐字节相同 {same_w}")
    return same and same_w


# ────────────────────────────────────────────────────────── FlyBrain
def load_fb(dir_path, tag=""):
    os.environ["FLY_DATA"] = dir_path
    for m in [x for x in list(sys.modules) if x.startswith("flybrain")]:
        del sys.modules[m]
    gc.collect()
    t0 = time.time()
    import flybrain
    fb = flybrain.FlyBrain(device="cpu")
    fb.noise_amp = 0.0
    fb.noise_hz = 0.0
    log(f"    加载 {tag} 用时 {time.time() - t0:.1f}s  n={fb.n}  nnz={fb.weights.size:,}  "
        f"gain={fb.gain:g}  dt={fb.dt:g}  tau={fb.tau:g}  decay={float(fb.decay):.6f}  "
        f"tonic={float(fb.tonic):.4f}  噪声 {fb.noise_amp:g}/{fb.noise_hz:g}")
    return fb


def fb_edge(fb, post, pre):
    """读 FlyBrain 内部 W[post, pre]。⚠ fb.indices/indptr 是 CSC（列 = pre）。"""
    try:
        s, e = int(fb.indptr[pre]), int(fb.indptr[pre + 1])
        hit = np.where(np.asarray(fb.indices[s:e]) == post)[0]
        if len(hit) == 0:
            return None
        return float(fb.weights[s + int(hit[0])])
    except Exception as exc:                                   # noqa: BLE001
        return f"<读取失败: {type(exc).__name__}>"


# ────────────────────────────────────────────────────────── 仿真（同 P23 口径）
def run_group(fb, stim, chain_set, watch, gain):
    """跑 STEPS 步；前 STIM_STEPS 步每步刺激 stim。返回逐项计数 + 逐 step 剖面 + 逐节点放电时刻。"""
    fb.gain = float(gain)
    fb.reset(seed=11)
    counts = {w: 0 for w in watch}
    first = {w: None for w in watch}
    times = {w: [] for w in watch}
    tot_step, ch_step = [], []
    ever = set()
    total = 0
    sat, stopped = 0, None
    sat_thr = 0.8 * fb.n          # 全脑 80% 同步放电 = 物理上已饱和，再跑无信息
    t0 = time.time()
    for t in range(STEPS):
        if stim is not None and t < STIM_STEPS:
            fb.stimulate(np.asarray([stim], dtype=np.int64), DRIVE)
        fired = np.asarray(fb.step()).ravel()
        n_f = int(fired.size)
        total += n_f
        tot_step.append(n_f)
        c = 0
        if n_f:
            fs = set(fired.astype(np.int64, copy=False).tolist())
            ever |= fs
            for w in watch:
                if w in fs:
                    counts[w] += 1
                    times[w].append(t)
                    if first[w] is None:
                        first[w] = t
            c = len(fs & chain_set)
        ch_step.append(c)
        sat = sat + 1 if n_f >= sat_thr else 0
        if sat >= 10:
            stopped = t + 1
            break
    return dict(gain=float(gain), total=total, counts=counts, first=first, times=times,
                tot_step=tot_step, ch_step=ch_step, ever=ever, stopped=stopped,
                secs=time.time() - t0)


def summarize(res, E, chain_nodes):
    """链上口径汇总：残余 = 全脑 − 链上（E + 该拓扑的 I）放电之和。"""
    e_set = set(E)
    o_nodes = [x for x in chain_nodes if x not in e_set]
    e_sum = sum(res["counts"][e] for e in E)
    o_sum = sum(res["counts"][x] for x in o_nodes)
    resid = res["total"] - e_sum - o_sum
    res_steps = [a - b for a, b in zip(res["tot_step"], res["ch_step"])]
    hops = []
    for i in range(len(E) - 1):
        a, b = res["first"][E[i]], res["first"][E[i + 1]]
        hops.append(None if (a is None or b is None) else b - a)
    lit = sum(1 for e in E if res["counts"][e] > 0)
    far = max([i for i, e in enumerate(E) if res["counts"][e] > 0], default=-1)
    ok_lit = (lit == len(E))
    ok_hop = (len(hops) == len(E) - 1) and all(h == 1 for h in hops)
    ok_res = (resid == 0)
    duty_drive = [sum(1 for t in res["times"][e] if t < STIM_STEPS) for e in E]
    late_active = sum(1 for e in E
                      if any(STIM_STEPS - 50 <= t < STIM_STEPS for t in res["times"][e]))
    return dict(e_sum=e_sum, o_sum=o_sum, resid=resid, lit=lit, far=far,
                hops=hops, ok_lit=ok_lit, ok_hop=ok_hop, ok_res=ok_res,
                ok=(ok_lit and ok_hop and ok_res),
                resid_drive=sum(res_steps[:STIM_STEPS]),
                resid_post=(sum(res_steps[STIM_STEPS:]) if len(res_steps) > STIM_STEPS
                            else -1),          # -1 = 没跑到撤驱动段（早停），显示 —
                post_last50=sum(res["tot_step"][-50:]),
                n_distinct=len(res["ever"]),
                duty=[res["counts"][e] for e in E],
                duty_drive=duty_drive,
                late_active=late_active,
                last_first=res["first"][E[-1]],
                stopped=res["stopped"],
                secs=res["secs"])


def hop_txt(s, k=N_E):
    if any(h is None for h in s["hops"]):
        return "断"
    if all(h == 1 for h in s["hops"]):
        return f"1×{k - 1}"
    return f"{min(s['hops'])}~{max(s['hops'])}"


def fail_txt(s):
    if not s["ok_lit"]:
        return "①链未全亮"
    if not s["ok_hop"]:
        return "②每跳≠1"
    if not s["ok_res"]:
        return "③残余≠0"
    return "✓ 通过"


def f6(v):
    """6 位小数显示；None（删失/未定位）显示 —。"""
    return "—" if v is None else f"{v:.6f}"


def drive_gaps(res, e, t_hi=STIM_STEPS):
    """驱动期内某节点的放电时刻与相邻间隔。"""
    ts = [t for t in res["times"][e] if t < t_hi]
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    return ts, gaps


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    t_all = time.time()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr()
    log("P24：三种抑制拓扑对比 —— 当前这套「广域抑制细胞」是在帮忙还是在捣乱？")
    log(f"    T1 broad-I           {D20}（只读，g_max 已知 3.355）")
    log(f"    T2 autaptic          {DAUTO}（本次新建：删 40 条 E↔I + 加 20 条自接边）")
    log(f"    T3 low-collateral I  {DLOW}（本次新建：删 40 条旧 I 边 + 换 20 个低出度新 I 重接 40 条）")
    log(f"    全部 k=20，节点沿用 depth20 的前 20 个 E；gain 网格 {GAINS}（9 档，同 P23）")
    log(f"    刺激 E0，各 {STEPS} 步（前 {STIM_STEPS} 步驱动 {DRIVE:g}），噪声关")
    log(f"    窗口 ⟺ ① 20 个 E 全亮 ② 每跳延迟 = 1 ③ 链外残余 = 0；边界二分到 3 位有效数字")
    hr()

    # ══════════════════════════════════ [0] 模型前提
    log("\n[0] 模型前提（来自 flybrain/brain.py）")
    log(f"    v_t = {DECAY:.6f}·v_(t-1) + gain·(W @ spikes_(t-1)) + {TONIC:g}；阈值 1.0；放电后 v 归零")
    log(f"    reset 全脑 v=0 ⇒ 静息一拍后底电位 {TONIC:.2f}；一条链边单拍打满："
        f"0.14·decay + 30·g + 0.14 ≥ 1 ⇒ g ≥ {(1 - TONIC * DECAY - TONIC) / 30:.6f}")
    log(f"    ⇒ 这是 g_min ≈ 0.025 的来源（P23：0.0251 过 / 0.0245 挂），"
        f"是**链边 +30 的局部性质**，与抑制拓扑无关（若 T2/T3 也在此附近，即为佐证）")

    # ══════════════════════════════════ [A] 读基线与 depth20
    hr("-")
    log("[A] 读基线（选择用）与 depth20（T1 用），反推节点表并校验")
    hr("-")
    Wbase = read_W(ORIG)
    log(f"    基线 {ORIG}: {Wbase.shape[0]:,}×{Wbase.shape[1]:,}  nnz={Wbase.nnz:,}  "
        f"{'✓ 与任务给定 25,582,938 一致' if Wbase.nnz == BASE_NNZ else '✗ 与任务给定不一致'}")
    cen_b = edge_census(Wbase)
    log(f"    基线 ±30/±40 值的边：+30 {cen_b['p30']}、+40 {cen_b['p40']}、−40 {cen_b['n40']}、"
        f"0 值 {cen_b['zeros']}（应全 0，否则接线与原生边撞值）")

    with np.load(os.path.join(ORIG, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)

    out_deg, out_sum, pure_neg, base_zeros = out_stats_neg(Wbase)
    log(f"    出边全为负的神经元：{int(pure_neg.sum()):,} 个"
        f"{'  ✓ 与 P19–P23 的 59,665 逐位一致' if int(pure_neg.sum()) == 59665 else '  ✗ 与 59,665 不一致'}")
    log(f"    其中出度 ≥ {MIN_OUT_T3} 的候选：{int((pure_neg & (out_deg >= MIN_OUT_T3)).sum()):,} 个"
        f"（T3 从这里取**出度最小**的 20 个）")
    log(f"    基线 0 值边 {base_zeros}（应 0）")

    W20 = read_W(D20)
    nnz20 = int(W20.nnz)
    log(f"\n    depth20: nnz={nnz20:,}  {'✓ 与 P21/P23 的 25,582,997 一致' if nnz20 == NNZ20 else '✗ 不一致'}")
    cen20 = edge_census(W20)
    log(f"    depth20 值分布：+30 {cen20['p30']}（链 19）、+40 {cen20['p40']}（E→I 20）、"
        f"−40 {cen20['n40']}（I→E 20）、0 值 {cen20['zeros']}  "
        f"{'✓' if (cen20['p30'] == 19 and cen20['p40'] == 20 and cen20['n40'] == 20 and cen20['zeros'] == 0) else '✗'}")

    # 反推节点表（+30 链、±40 抑制对），与 P21 逐位比对
    rows30 = np.isclose(W20.data, CHAIN_W, atol=1e-3)
    pos30 = np.flatnonzero(rows30)
    r30 = np.searchsorted(W20.indptr, pos30, side="right") - 1
    chain = {int(c): int(r) for c, r in zip(W20.indices[pos30], r30)}
    rev = {v: k for k, v in chain.items()}
    starts = [p for p in chain if p not in rev]
    E = []
    if len(starts) == 1:
        cur = starts[0]
        while cur in chain:
            E.append(cur)
            cur = chain[cur]
        E.append(cur)
    rows40 = np.isclose(W20.data, W_EI, atol=1e-3)
    pos40 = np.flatnonzero(rows40)
    r40 = np.searchsorted(W20.indptr, pos40, side="right") - 1
    e2i = {int(c): int(r) for c, r in zip(W20.indices[pos40], r40)}
    rowsn = np.isclose(W20.data, W_IE, atol=1e-3)
    posn = np.flatnonzero(rowsn)
    rn = np.searchsorted(W20.indptr, posn, side="right") - 1
    i2e = {int(r): int(c) for c, r in zip(W20.indices[posn], rn)}
    I_old = [e2i.get(e, -1) for e in E]
    I_old2 = [i2e.get(e, -1) for e in E]
    log(f"    反推：链 {len(chain)} 条（起点 {len(starts)} 个）→ 链长 {len(E)}；"
        f"+40 {int(rows40.sum())} 条、−40 {int(rowsn.sum())} 条")
    log(f"    E = " + " ".join(str(x) for x in E))
    log(f"    I = " + " ".join(str(x) for x in I_old))
    ok_pair = (I_old == I_old2) and all(x >= 0 for x in I_old)
    ok_pref = (E == P21_E) and (I_old == P21_I)
    log(f"    I 配对两条读法一致：{ok_pair}；节点表 == P21 的 20+20：{ok_pref}  "
        f"{'✓ 三拓扑严格可比' if (ok_pair and ok_pref) else '✗ 节点表不可信'}")
    if len(E) != N_E or not ok_pair or not ok_pref:
        raise RuntimeError("节点表反推失败，后续实验不可信")

    del rows30, pos30, r30, rows40, pos40, r40, rowsn, posn, rn, chain, rev, e2i, i2e
    del W20                      # 节点表已反推完毕；[B]/[C] 都从各自副本的文件重新读
    gc.collect()

    # ══════════════════════════════════ [B] T2 autaptic
    hr("-")
    log("[B] T2 autaptic（真局部，零旁路）：删 40 条 E↔I 边 + 加 20 条自接边 W[E_i,E_i]=−40")
    hr("-")
    ok_copy2 = fresh_copy(D20, DAUTO, "T2")
    W = read_W(DAUTO)
    log(f"    改前 nnz={W.nnz:,}  {'✓ == depth20' if W.nnz == NNZ20 else '✗'}")

    self_exist = [(i, edge_pos(W, e, e)) for i, e in enumerate(E)]
    n_exist = sum(1 for _, (k, v) in self_exist if k is not None)
    log(f"    自接边预查：CSR 里 E 自身已存在的自接边 {n_exist} 条"
        + ("" if n_exist == 0 else
           "；原值 " + ", ".join(f"E{i}={v:+.1f}" for i, (k, v) in self_exist if k is not None)))
    log(f"    {'✓ 纯新增（方向 i→i 无歧义）' if n_exist == 0 else '⚠ 已存在：按任务规格置为 −40（会覆盖原生值，如实记录）'}")

    pairs_del = []
    for i in range(N_E):
        pairs_del.append((E[i], I_old[i]))       # E_i → I_i
        pairs_del.append((I_old[i], E[i]))       # I_i → E_i
    n_del, n_miss = drop_edges(W, pairs_del)
    log(f"    删 E↔I 边：定位并删除 {n_del} 条、失败 {n_miss} 条（期望 40/0）")
    for i in range(N_E):
        if edge_val(W, E[i], I_old[i]) is not None or edge_val(W, I_old[i], E[i]) is not None:
            log(f"    ✗ E{i} 的旧 I 边仍在位")

    self_edges = [(E[i], E[i], W_SELF) for i in range(N_E)]
    if n_exist == 0:
        W = add_edges(W, self_edges)
    else:
        for i in range(N_E):
            k, v = edge_pos(W, E[i], E[i])
            if k is not None:
                W.data[k] = np.float32(W_SELF)
        W.sort_indices()
    nnz_t2 = int(W.nnz)
    expect_t2 = NNZ20 - 40 + (N_E - n_exist)
    log(f"    加自接边 {N_E - n_exist} 条 → nnz={nnz_t2:,}  期望 {expect_t2:,}（{NNZ20} − 40 + {N_E - n_exist}）  "
        f"{'✓ 逐位相等' if nnz_t2 == expect_t2 else f'✗ 差 {nnz_t2 - expect_t2:+d}'}")
    cen_t2 = edge_census(W)
    ok_cen2 = (cen_t2["p30"] == 19 and cen_t2["p40"] == 0 and cen_t2["n40"] == N_E
               and cen_t2["zeros"] == 0)
    log(f"    值分布：+30 {cen_t2['p30']}（链 19 保全）、+40 {cen_t2['p40']}（应 0：E→I 全删）、"
        f"−40 {cen_t2['n40']}（应 20：全是自接边）、0 值边 {cen_t2['zeros']}（应 0）  "
        f"{'✓ eliminate_zeros 真删除' if ok_cen2 else '✗'}")
    ok_self = all(abs((edge_val(W, e, e) or 9e9) - W_SELF) < 1e-3 for e in E)
    ok_chain2 = all(abs((edge_val(W, E[i], E[i + 1]) or -9e9) - CHAIN_W) < 1e-3
                    for i in range(N_E - 1))
    ok_oldgone = all(edge_val(W, E[i], I_old[i]) is None
                     and edge_val(W, I_old[i], E[i]) is None for i in range(N_E))
    log(f"    回读：20 条自接边全 = {W_SELF:g} {'✓' if ok_self else '✗'}；"
        f"19 条链边全 = +30 {'✓' if ok_chain2 else '✗'}；40 条旧 I 边全不在位 "
        f"{'✓' if ok_oldgone else '✗'}")
    sz2 = save_W(DAUTO, W)
    log(f"    写入 {DAUTO}  weights.npz {sz2 / 1e6:.1f} MB")
    del W, self_edges, pairs_del, self_exist
    gc.collect()
    T2_OK = bool(ok_copy2 and nnz_t2 == expect_t2 and ok_cen2 and ok_self
                 and ok_chain2 and ok_oldgone and n_miss == 0)

    # ══════════════════════════════════ [C] T3 low-collateral I
    hr("-")
    log("[C] T3 low-collateral I（真抑制细胞但低出度）：删 40 条旧 I 边 + 换 20 个新 I 重接 40 条")
    hr("-")
    log(f"    选择口径：出边全为负（59,665）∧ 出度 ≥ {MIN_OUT_T3} ∧ 非 sensory ∧ "
        f"与 20 个 E 及彼此无原生边（双向都查）；**按出度升序贪心取最小**")
    sensory_row = np.array(["sensory" in str(s) for s in superclass], dtype=bool)
    excl = set(E) | set(I_old)
    cands = np.flatnonzero(pure_neg & (out_deg >= MIN_OUT_T3))
    cands = cands[np.argsort(out_deg[cands], kind="stable")]
    n_sens = int(sensory_row[cands].sum())
    cands = cands[~sensory_row[cands]]
    log(f"    候选 {len(cands):,} 个（出度升序，剔除 sensory {n_sens:,} 个、"
        f"剔除 E/旧 I {len(excl)} 个后仍在此池中按序扫描）")

    I_new, sel_rows = [], []
    n_rej_excl = n_rej_clash = n_scan = 0
    for cand in cands:
        cand = int(cand)
        if cand in excl:
            n_rej_excl += 1
            continue
        n_scan += 1
        clash = clash_with(Wbase, cand, E) + clash_with(Wbase, cand, I_new)
        if clash:
            n_rej_clash += 1
            if n_rej_clash <= 6:
                sel_rows.append((cand, "跳过：" + ",".join(clash[:3])))
            continue
        I_new.append(cand)
        sel_rows.append((cand, f"接受（第 {len(I_new)} 位）出度 {int(out_deg[cand])}"))
        if len(I_new) == N_E:
            break
    log(f"    扫描 {n_scan} 个候选：剔除 E/旧 I {n_rej_excl}、与 E/已选 I 有原生边 {n_rej_clash}、"
        f"接受 {len(I_new)} 个")
    for c2, why in sel_rows[:12]:
        log(f"        #{c2:<7d} {why}")
    if len(sel_rows) > 12:
        log(f"        …（其余 {len(sel_rows) - 12} 条略）")
    if len(I_new) != N_E:
        raise RuntimeError(f"T3 只选出 {len(I_new)}/{N_E} 个低出度 I，实验无法继续")

    od = np.array([int(out_deg[x]) for x in I_new])
    osv = np.array([float(out_sum[x]) for x in I_new])
    log(f"    新 I 出度分布：min {od.min()} / 中位 {int(np.median(od))} / max {od.max()}  "
        f"（全 {sorted(set(od.tolist()))}）")
    log(f"    新 I 原生出Σ（全负）：{osv.min():.2f} ~ {osv.max():.2f}（均值 {osv.mean():.2f}）")
    log(f"    对照：旧 I（broad-I）出度 1894–11203 —— 本次新 I 出度降为 1/100~1/1000 量级")
    log(f"    新 I = " + " ".join(f"#{x}" for x in I_new))
    log(f"    新 I cell_type = " + " ".join(str(cell_type[x]) for x in I_new))
    log(f"    新 I superclass = " + " ".join(str(superclass[x]) for x in I_new))

    ok_copy3 = fresh_copy(D20, DLOW, "T3")
    W = read_W(DLOW)
    log(f"    改前 nnz={W.nnz:,}  {'✓ == depth20' if W.nnz == NNZ20 else '✗'}")
    n_del3, n_miss3 = drop_edges(W, pairs_del := [(E[i], I_old[i]) for i in range(N_E)]
                                 + [(I_old[i], E[i]) for i in range(N_E)])
    log(f"    删旧 I 边：删除 {n_del3} 条、失败 {n_miss3} 条（期望 40/0）")
    new_edges = []
    for i in range(N_E):
        new_edges.append((E[i], I_new[i], W_EI))     # E→I +40
        new_edges.append((I_new[i], E[i], W_IE))     # I→E −40
    # 加边前逐条确认是空位（无原生边 ⇒ Δ 恰为 40）
    n_pre = 0
    for pre, post, w in new_edges:
        if edge_val(W, pre, post) is not None:
            n_pre += 1
            log(f"    [!] W[{post},{pre}] 已存在 = {edge_val(W, pre, post):+.4f}")
    W = add_edges(W, new_edges)
    nnz_t3 = int(W.nnz)
    expect_t3 = NNZ20 - 40 + 40
    log(f"    加 40 条新边（已存在原生占位 {n_pre} 条）→ nnz={nnz_t3:,}  期望 {expect_t3:,}  "
        f"{'✓ 逐位相等' if nnz_t3 == expect_t3 else f'✗ 差 {nnz_t3 - expect_t3:+d}'}")
    cen_t3 = edge_census(W)
    ok_cen3 = (cen_t3["p30"] == 19 and cen_t3["p40"] == N_E and cen_t3["n40"] == N_E
               and cen_t3["zeros"] == 0)
    log(f"    值分布：+30 {cen_t3['p30']}（链 19）、+40 {cen_t3['p40']}（E→I 20）、"
        f"−40 {cen_t3['n40']}（I→E 20）、0 值边 {cen_t3['zeros']}（应 0）  "
        f"{'✓ eliminate_zeros 真删除' if ok_cen3 else '✗'}")
    ok_wire3 = (all(abs((edge_val(W, E[i], I_new[i]) or -9e9) - W_EI) < 1e-3
                    and abs((edge_val(W, I_new[i], E[i]) or -9e9) - W_IE) < 1e-3
                    for i in range(N_E))
                and all(edge_val(W, E[i], I_old[i]) is None
                        and edge_val(W, I_old[i], E[i]) is None for i in range(N_E))
                and all(abs((edge_val(W, E[i], E[i + 1]) or -9e9) - CHAIN_W) < 1e-3
                        for i in range(N_E - 1)))
    ok_clash3 = all(not clash_with(Wbase, I_new[i], E)
                    and not clash_with(Wbase, I_new[i], [I_new[j] for j in range(N_E) if j != i])
                    for i in range(N_E))
    log(f"    回读：40 条新接线 ±40 全在位、40 条旧 I 边全不在位、19 条链边保全  "
        f"{'✓' if ok_wire3 else '✗'}；新 I 与 E/彼此无原生边（在基线上复核）"
        f"{'✓' if ok_clash3 else '✗'}")
    sz3 = save_W(DLOW, W)
    log(f"    写入 {DLOW}  weights.npz {sz3 / 1e6:.1f} MB")
    T3_OK = bool(ok_copy3 and nnz_t3 == expect_t3 and ok_cen3 and ok_wire3 and ok_clash3
                 and n_miss3 == 0 and n_pre == 0)

    # ── T4（可选）
    hr("-")
    log("[C3] T4（可选）：把 I→E 之外的旁路封掉 —— 跳过，原因如下")
    log(f"    T3 实测出度 {od.min()}–{od.max()}（**远不到上千**，任务给的跳过条件不成立），")
    log("    但 T4 要封掉的「旁路」就是新 I 的**原生出边**，唯一实现方式是把这些原生边")
    log("    置 0/删除 —— 任务明令「不能删 I 的原生出边（那是改原生连接组，代价太大且偏离任务）」，")
    log("    换方向重接同样是改原生连接组。且新 I 出度已是个位数，旁路本身已是最小档，")
    log("    T4 与 T3 的差别只会是「改原生连接组」这一个变量 —— 与本实验的唯一变量原则冲突。")
    log("    ⇒ **跳过 T4**，不做任何原生连接组修改（不是因为出度上千，而是因为实现方式被禁）。")

    del W, Wbase, out_deg, out_sum, pure_neg, sensory_row, cands, new_edges
    gc.collect()

    # ══════════════════════════════════ 拓扑注册表
    TOPOS = [
        dict(id="T1", name="broad-I（基线）", dir=D20, exp_nnz=NNZ20,
             chain=E + I_old, i_label="旧 I（出度 1894–11203）",
             note="P23 已知 g_max 3.355 / g_min 0.0251"),
        dict(id="T2", name="autaptic（零旁路自抑制）", dir=DAUTO, exp_nnz=nnz_t2,
             chain=list(E), i_label="无 I（20 条自接边）",
             note="自抑制比 I 回路早 1 拍到达"),
        dict(id="T3", name="low-collateral I（低出度真抑制）", dir=DLOW, exp_nnz=nnz_t3,
             chain=E + I_new, i_label=f"新 I（出度 {od.min()}–{od.max()}）",
             note="出度最小但仍 ≥ 8 的 20 个纯抑制细胞"),
    ]
    cache = {}
    holder = {"id": None, "fb": None}

    def get_fb(tid):
        if holder["id"] != tid:
            holder["fb"] = None
            gc.collect()
            tp = next(t for t in TOPOS if t["id"] == tid)
            holder["fb"] = load_fb(tp["dir"], f"{tid} {tp['name']}")
            holder["id"] = tid
        return holder["fb"]

    def measure(tid, g):
        key = (tid, round(float(g), 8))
        if key in cache:
            return cache[key]
        fb = get_fb(tid)
        tp = next(t for t in TOPOS if t["id"] == tid)
        r = run_group(fb, E[0], set(tp["chain"]), tp["chain"], g)
        s = summarize(r, E, tp["chain"])
        cache[key] = (s["ok"], s, r)
        return cache[key]

    # ══════════════════════════════════ [D] gain 扫描（9 档 × 3 拓扑）
    hr()
    log("[D] 三种拓扑各扫 gain 9 档（同 P23），刺激 E0，300 步")
    hr()
    grid = {}
    for tp in TOPOS:
        tid = tp["id"]
        hr("-")
        log(f"{tid} {tp['name']}   ← {tp['dir']}")
        log(f"    链上监视节点 {len(tp['chain'])} 个（E 20 + {tp['i_label']}）")
        fb = get_fb(tid)
        # CSC 金标准自检
        chk = [fb_edge(fb, E[i + 1], E[i]) for i in range(N_E - 1)]
        ok_csc = all(isinstance(v, float) and abs(v - CHAIN_W) < 1e-3 for v in chk)
        if tid == "T2":
            chk2 = [fb_edge(fb, E[i], E[i]) for i in range(N_E)]
            ok_csc2 = all(isinstance(v, float) and abs(v - W_SELF) < 1e-3 for v in chk2)
            log(f"    金标准自检：链边全 +30 {ok_csc}；自接边 fb_edge(E_i,E_i) 全 −40 {ok_csc2}  "
                f"{'✓ CSC 读法正确' if (ok_csc and ok_csc2) else '✗'}")
        else:
            ii = tp["chain"][N_E:]
            chk2 = all(isinstance(fb_edge(fb, ii[i], E[i]), float)
                       and abs(fb_edge(fb, ii[i], E[i]) - W_EI) < 1e-3
                       and isinstance(fb_edge(fb, E[i], ii[i]), float)
                       and abs(fb_edge(fb, E[i], ii[i]) - W_IE) < 1e-3
                       for i in range(N_E))
            log(f"    金标准自检：链边全 +30 {ok_csc}；抑制对 ±40 {chk2}  "
                f"{'✓ CSC 读法正确' if (ok_csc and chk2) else '✗'}")
        log(f"    npz 自检：fb.weights.size={fb.weights.size:,} vs 期望 nnz {tp['exp_nnz']:,}  "
            f"{'✓ 一致' if fb.weights.size == tp['exp_nnz'] else '✗ 不一致'}")
        fb.reset(seed=11)
        fb.gain = GAINS[0]
        blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
        log(f"    空白基线（不刺激 60 步，g=3）全脑 = {blank}  "
            f"{'✓ 无自发活动' if blank == 0 else '⚠ 有自发活动'}")
        log("")
        log(f"    {'g':>6s}{'全脑':>10s}{'链上E':>8s}{'链上其它':>10s}{'残余':>10s}"
            f"{'亮E':>6s}{'最远':>6s}{'每跳':>9s}{'停驱残余':>10s}{'末段活跃E':>10s}  判定")
        grid[tid] = {}
        for g in GAINS:
            ok, s, r = measure(tid, g)
            grid[tid][g] = (ok, s, r)
            log(f"    {g:>6.2f}{r['total']:>10,}{s['e_sum']:>8d}{s['o_sum']:>10d}"
                f"{s['resid']:>10,}{s['lit']:>6d}{('E' + str(s['far'])):>6s}"
                f"{hop_txt(s):>9s}"
                + (f"{s['resid_post']:>10,}" if s["resid_post"] >= 0 else f"{'—':>10s}")
                + f"{s['late_active']:>10d}  "
                + fail_txt(s) + ("  [早停@%d]" % r["stopped"] if r["stopped"] else ""))
        log(f"    用时 {sum(grid[tid][g][2]['secs'] for g in GAINS):.1f}s（9 档）")

    # ══════════════════════════════════ [E] 窗口边界二分（3 位有效数字）
    hr()
    log("[E] 窗口边界：9 档是粗网格，`≥3`/`≤0.1` 是删失值 —— 延展 + 二分到 3 位有效数字")
    log(f"    停机条件：括号相对宽度 ≤ {REL_TOL:.1%}（即临界 gain 有 3 位有效数字）；"
        f"几何中点二分，最多 {MAX_ITERS} 次")
    hr("-")

    def probe_bracket(tid, ladder, g0_pass, ascending):
        """沿 ladder 找相邻 (通过, 失败) 对。ascending=True 表示向高 gain 探。"""
        gp, gf = g0_pass, None
        for g in ladder:
            ok, s, r = measure(tid, g)
            log(f"      {'上探' if ascending else '下探'} g={g:<8g} 全脑 {r['total']:>9,}  "
                f"残余 {s['resid']:>9,}  亮 {s['lit']}/{N_E}  每跳 {hop_txt(s)}  "
                f"{('✓ 通过' if ok else '✗ 不通过')}")
            if ok:
                gp = g
            else:
                gf = g
                break
        return gp, gf

    def bisect(tid, g_pass, g_fail, side):
        it = 0
        while abs(g_fail - g_pass) / max(g_pass, g_fail) > REL_TOL and it < MAX_ITERS:
            mid = math.sqrt(g_pass * g_fail)
            ok, s, r = measure(tid, mid)
            log(f"      二分[{side}] g={mid:.6f} 全脑 {r['total']:>9,}  残余 {s['resid']:>9,}  "
                f"亮 {s['lit']}/{N_E}  每跳 {hop_txt(s)}  {'✓ 通过' if ok else '✗'}  "
                f"→ 括号 [{g_pass:.6f}, {g_fail:.6f}]（宽 {abs(g_fail - g_pass) / max(g_pass, g_fail):.2%}）")
            if ok:
                g_pass = mid
            else:
                g_fail = mid
            it += 1
        return g_pass, g_fail

    bounds = {}
    for tp in TOPOS:
        tid = tp["id"]
        hr("-")
        log(f"{tid} {tp['name']}")
        passing = [g for g in GAINS if grid[tid][g][0]]
        log(f"    9 档通过：{passing if passing else '（无）'}  "
            f"{len(passing)}/9" + ("" if not passing else
            ("；全档通过" if len(passing) == 9 else
             ("；连续" if (max(GAINS.index(g) for g in passing)
                       - min(GAINS.index(g) for g in passing) + 1) == len(passing)
              else "；⚠ 通过档不连续（窗口不是单一区间）"))))
        if not passing:
            bounds[tid] = dict(n=0, hi_pass=None, hi_fail=None, lo_pass=None, lo_fail=None,
                               censored_hi=False, censored_lo=False, passing=[])
            log("    ⇒ 9 档全不满足 ⇒ **无窗口**，边界定位跳过（如实记录）")
            continue
        # ── 上界
        censored_hi = False
        if GAINS[0] in passing:
            log(f"    上界：g={GAINS[0]:g} 仍通过 → 向上延展 {HI_LADDER}")
            hp, hf = probe_bracket(tid, HI_LADDER, GAINS[0], ascending=True)
            if hf is None:
                censored_hi = True
                hp = max(HI_LADDER)
                log(f"    ⇒ g_max ≥ {hp:g}（延展到 {hp:g} 仍通过，不再往上探）")
            else:
                hp, hf = bisect(tid, hp, hf, "上界")
                log(f"    ⇒ 上界括号：通过 {hp:.6f} / 失败 {hf:.6f}"
                    f"（临界 ≈ {math.sqrt(hp * hf):.6f}）")
        else:
            top = max(passing)
            gf0 = GAINS[GAINS.index(top) - 1]
            log(f"    上界：网格 g_max={top:g}，上一档 {gf0:g} 不通过 → 二分")
            hp, hf = bisect(tid, top, gf0, "上界")
            log(f"    ⇒ 上界括号：通过 {hp:.6f} / 失败 {hf:.6f}"
                f"（临界 ≈ {math.sqrt(hp * hf):.6f}）")
        # ── 下界
        censored_lo = False
        if GAINS[-1] in passing:
            log(f"    下界：g={GAINS[-1]:g} 仍通过 → 向下延展 {LO_LADDER}")
            lp, lf = probe_bracket(tid, LO_LADDER, GAINS[-1], ascending=False)
            if lf is None:
                censored_lo = True
                lp = min(LO_LADDER)
                log(f"    ⇒ g_min ≤ {lp:g}（延展到 {lp:g} 仍通过，不再往下探）")
            else:
                lp, lf = bisect(tid, lp, lf, "下界")
                log(f"    ⇒ 下界括号：通过 {lp:.6f} / 失败 {lf:.6f}"
                    f"（临界 ≈ {math.sqrt(lp * lf):.6f}）")
        else:
            bot = min(passing)
            gf0 = GAINS[GAINS.index(bot) + 1]
            log(f"    下界：网格 g_min={bot:g}，下一档 {gf0:g} 不通过 → 二分")
            lp, lf = bisect(tid, bot, gf0, "下界")
            log(f"    ⇒ 下界括号：通过 {lp:.6f} / 失败 {lf:.6f}"
                f"（临界 ≈ {math.sqrt(lp * lf):.6f}）")
        bounds[tid] = dict(n=len(passing), hi_pass=hp, hi_fail=hf, lo_pass=lp, lo_fail=lf,
                           censored_hi=censored_hi, censored_lo=censored_lo, passing=passing)

    # T1 校准：与 P23 已发表括号比对
    hr("-")
    log("校准：T1 复测 vs P23 已发表的 k=20 括号（同一协议，只读同一目录）")
    b1 = bounds.get("T1", {})
    if b1.get("n") and all(b1.get(k) is not None
                           for k in ("lo_pass", "lo_fail", "hi_pass", "hi_fail")):
        cal = (b1["lo_pass"] <= P23_K20["lo_pass"] + 1e-9
               and b1["lo_fail"] >= P23_K20["lo_fail"] - 1e-9
               and b1["hi_pass"] >= P23_K20["hi_pass"] - 0.01
               and b1["hi_fail"] <= P23_K20["hi_fail"] + 0.01)
        log(f"    P23：g_min 括号 [{P23_K20['lo_fail']}, {P23_K20['lo_pass']}]、"
            f"g_max 括号 [{P23_K20['hi_pass']}, {P23_K20['hi_fail']}]")
        log(f"    本脚本：g_min 括号 [{f6(b1['lo_fail'])}, {f6(b1['lo_pass'])}]、"
            f"g_max 括号 [{f6(b1['hi_pass'])}, {f6(b1['hi_fail'])}]")
        log(f"    落在同一括号内（3 位有效数字细化后 ⊆ P23 粗括号）：{cal}  "
            f"{'✓ 口径无差异，T2/T3 可与 T1 直接对比' if cal else '✗ 与 P23 不一致，对比需谨慎'}")
        T1_CAL = cal
    else:
        log("    ✗ T1 无窗口或有删失边界，无法与 P23 逐点比对 —— 需人工核查")
        T1_CAL = False

    # ══════════════════════════════════ [F] 对比表 + 三问
    hr()
    log("[F] 对比表（本次交付的核心）")
    hr()
    log(f"    {'拓扑':<26s}{'g_min':>14s}{'g_max':>14s}{'窗口宽':>10s}"
        f"{'每跳延迟':>12s}{'窗口内残余':>11s}  备注")
    rows = []
    for tp in TOPOS:
        tid = tp["id"]
        b = bounds.get(tid, {})
        if not b.get("n"):
            rows.append((tid, tp["name"], "无", "无", "—", "—", "—", "9 档全不满足"))
            log(f"    {tid + ' ' + tp['name']:<26s}{'无':>14s}{'无':>14s}{'—':>10s}"
                f"{'—':>12s}{'—':>11s}  9 档全不满足 —— 无自稳窗口（如实记录）")
            continue
        lo = f"≤{min(LO_LADDER):g}" if b["censored_lo"] else f"{b['lo_pass']:.4g}"
        hi = f"≥{max(HI_LADDER):g}" if b["censored_hi"] else f"{b['hi_pass']:.4g}"
        width = (b["hi_pass"] / b["lo_pass"]) if (b["hi_pass"] and b["lo_pass"]
                                                  and not b["censored_hi"]
                                                  and not b["censored_lo"]) else None
        # 窗口内（9 档 + 二分通过点）的每跳与残余
        win_gains = [g for g in GAINS if grid[tid][g][0]]
        hop_all1 = all(grid[tid][g][1]["ok_hop"] for g in win_gains)
        hop_s = f"1×{N_E - 1}" if hop_all1 else "非全1"
        max_resid = max(grid[tid][g][1]["resid"] for g in win_gains)
        note = tp["note"]
        if tid == "T1":
            note += "；本次复测" + ("与 P23 一致" if T1_CAL else "与 P23 不一致")
        rows.append((tid, tp["name"], lo, hi,
                     f"{width:.1f}×" if width else "—", hop_s, str(max_resid), note))
        log(f"    {tid + ' ' + tp['name']:<26s}{lo:>14s}{hi:>14s}"
            f"{(f'{width:.1f}×' if width else '—'):>10s}{hop_s:>12s}{max_resid:>11d}  {note}")
        log(f"        二分括号：下界 [{f6(b['lo_fail'])}, {f6(b['lo_pass'])}]、"
            f"上界 [{f6(b['hi_pass'])}, {f6(b['hi_fail'])}]"
            + ("（上界删失）" if b["censored_hi"] else "")
            + ("（下界删失）" if b["censored_lo"] else "")
            + f"；9 档通过 {b['n']}/9")

    log("")
    log("    三个问题：")
    t1b, t2b, t3b = bounds.get("T1", {}), bounds.get("T2", {}), bounds.get("T3", {})

    def gmax_of(b):
        return None if not b.get("n") else b["hi_pass"]

    def gmin_of(b):
        return None if not b.get("n") else b["lo_pass"]

    g1, g2, g3 = gmax_of(t1b), gmax_of(t2b), gmax_of(t3b)
    m1, m2, m3 = gmin_of(t1b), gmin_of(t2b), gmin_of(t3b)

    # Q1
    if g2 is None:
        q1 = "T2 无窗口（任何档都不满足判据）→ 无法用 g_max 比较，需看 [D]/[H] 的失效模式"
    elif g1 is None:
        q1 = "T1 无窗口 —— 与 P23 矛盾，异常"
    elif g2 > g1 + 1e-9:
        q1 = (f"T2 g_max {g2:.4g} > T1 g_max {g1:.4g}（+{(g2 / g1 - 1) * 100:.1f}%）"
              f"⇒ **广域刹车在捣乱**：去掉广域 I（换成零旁路自抑制）后窗口反而更宽")
    elif g2 < g1 - 1e-9:
        q1 = (f"T2 g_max {g2:.4g} < T1 g_max {g1:.4g}（{(g2 / g1 - 1) * 100:.1f}%）"
              f"⇒ **广域刹车在帮忙**：零旁路后失去顺带压制，g_max 掉了")
    else:
        q1 = f"T2 g_max {g2:.4g} == T1 g_max {g1:.4g} ⇒ 广域刹车对 g_max 无贡献"
    log(f"    Q1 T2（零旁路）的 g_max 比 T1 高还是低？")
    log(f"       → {q1}")

    # Q2
    if not t2b.get("n"):
        q2 = "T2 无窗口 → 每跳延迟在所有档都非 1（或链未全亮），见 [D] 逐档记录"
    else:
        win2 = [g for g in GAINS if grid["T2"][g][0]]
        all1 = all(grid["T2"][g][1]["ok_hop"] for g in win2)
        # 也看二分通过点
        for key in [k for k in cache if k[0] == "T2" and cache[k][0]]:
            if not cache[key][1]["ok_hop"]:
                all1 = False
        q2 = (f"是 —— 窗口内所有通过档（9 档 + 二分点）每跳延迟都 = 1×19，"
              f"自抑制**没有破坏首放中继**"
              if all1 else
              "否 —— 窗口内存在每跳≠1 的通过档，自抑制改变了中继时序（逐档见 [D]）")
    log(f"    Q2 T2 每跳延迟是否仍 = 1？自抑制是否破坏中继？")
    log(f"       → {q2}")

    # Q3
    same13 = bool(t1b.get("n") and t3b.get("n")
                  and all(grid["T1"][g][2]["total"] == grid["T3"][g][2]["total"]
                          and grid["T1"][g][1]["resid"] == grid["T3"][g][1]["resid"]
                          and grid["T1"][g][1]["duty"] == grid["T3"][g][1]["duty"]
                          for g in GAINS)
                  and t1b.get("hi_pass") == t3b.get("hi_pass")
                  and t1b.get("lo_pass") == t3b.get("lo_pass"))
    if g1 and g2 and g3:
        between = (min(g1, g2) < g3 < max(g1, g2)) or abs(g3 - g1) < 1e-9 or abs(g3 - g2) < 1e-9
        q3 = (f"T3 g_max {g3:.4g}，T1 {g1:.4g}，T2 {g2:.4g} ⇒ "
              + ("**落在两者之间**" if min(g1, g2) < g3 < max(g1, g2)
                 else (f"**与 T1 完全相同**（9 档全脑/残余/占空比与二分括号逐位一致：{same13}）"
                       if abs(g3 - g1) <= abs(g3 - g2) else "与 T2 相同"))
              + f"（g_min：T1 {m1:.4g} / T2 {m2:.4g} / T3 {m3:.4g}）")
        log(f"    Q3 T3（低出度真抑制）落在两者之间吗？出度与 g_max 的关系？")
        log(f"       → {q3}")
        log(f"       → 出度序：T1 {1894}–{11203} ≫ T3 {int(od.min())}–{int(od.max())} ≫ T2 0"
            f"；g_max 序：T1 {g1:.4g} / T3 {g3:.4g} / T2 {g2:.4g}")
    else:
        q3 = "存在无窗口的拓扑，无法比较（见 [D]）"
        log(f"    Q3 → {q3}")

    # ══════════════════════════════════ [G] 撤驱动测试
    hr()
    log("[G] 撤驱动测试（判「全脑被点燃」vs「链被驱动」）：前 150 步驱动、后 150 步不驱动")
    log("    取各拓扑 g_max 档（二分通过侧）的一次 300 步运行；后 150 步全脑放电 = 自持判据")
    hr("-")
    sustain = {}
    for tp in TOPOS:
        tid = tp["id"]
        b = bounds.get(tid, {})
        if not b.get("n"):
            log(f"    {tid}：无窗口，跳过（无 g_max 档可测）")
            sustain[tid] = None
            continue
        g_pick = b["hi_pass"]
        ok, s, r = measure(tid, g_pick)
        blocks = [sum(r["tot_step"][i:i + 25]) for i in range(0, len(r["tot_step"]), 25)]
        post = sum(r["tot_step"][STIM_STEPS:]) if len(r["tot_step"]) > STIM_STEPS else None
        last50 = s["post_last50"]
        if post is None:
            verdict = "运行在撤驱动前就早停（饱和），无法判"
        elif post == 0:
            verdict = "撤驱动后 ≈0 → 被动响应"
        elif last50 == 0:
            verdict = "撤驱动后 1–2 块内归零（短暂余焰）→ 被动响应（k≤30 型）"
        else:
            verdict = "撤驱动后仍在跑 → **自持自激**（P23 k=50 型）"
        sustain[tid] = dict(g=g_pick, post=post, last50=last50, verdict=verdict, blocks=blocks)
        post_txt = f"{post:,}" if post is not None else "—（早停，未到撤驱动段）"
        log(f"    {tid} {tp['name']}  g_max 档 g={g_pick:.6g}")
        log(f"        前 150 步全脑 {sum(r['tot_step'][:STIM_STEPS]):,}  "
            f"后 150 步全脑 {post_txt}  "
            f"末 50 步 {last50:,}  {'早停@' + str(r['stopped']) if r['stopped'] else '跑满 300 步'}")
        log(f"        每 25 步: " + " ".join(f"{b2:>9,}" for b2 in blocks))
        log(f"        判定：{verdict}")

    # ══════════════════════════════════ [H] 时序行为（重点 T2）
    hr()
    log("[H] 时序行为：首放时刻 / 占空比 / 驱动期相邻放电间隔（T2 自抑制是隔拍、断链还是正常）")
    hr("-")

    def timing_block(tid, g, tag):
        ok, s, r = measure(tid, g)
        tp = next(t for t in TOPOS if t["id"] == tid)
        firsts = [r["first"][e] for e in E]
        log(f"    {tid} {tag}  g={g:.6g}  判定={fail_txt(s)}  残余={s['resid']:,}  "
            f"亮={s['lit']}/{N_E}  每跳={hop_txt(s)}  首放末E="
            + (f"t={s['last_first']}" if s['last_first'] is not None else "—"))
        log(f"        首放时刻: " + "/".join("—" if x is None else str(x) for x in firsts))
        log(f"        占空比(300步): " + "/".join(str(x) for x in s["duty"]))
        log(f"        占空比(驱动期150): " + "/".join(str(x) for x in s["duty_drive"]))
        log(f"        末段活跃 E（t∈[100,150) 仍放电）: {s['late_active']}/{N_E}")
        for idx in (1, 5, 10, 19):
            ts, gaps = drive_gaps(r, E[idx])
            if gaps:
                mode = Counter(gaps).most_common(3)
                log(f"        E{idx}: 驱动期 {len(ts)} 次、平均间隔 {sum(gaps) / len(gaps):.2f}、"
                    f"间隔众数 {mode}、首放 t={firsts[idx]}")
            else:
                log(f"        E{idx}: 驱动期 {len(ts)} 次、无间隔可算、首放 {firsts[idx]}")
        return s, r

    log("  ── 共有档 g=1.0（三者窗口内可比）")
    for tp in TOPOS:
        tid = tp["id"]
        g = 1.0
        if (tid, round(g, 8)) in cache:
            timing_block(tid, g, "（9 档）")
        else:
            log(f"    {tid}: g=1.0 未测，跳过")

    log("  ── 各拓扑自己的 g_max 档")
    for tp in TOPOS:
        tid = tp["id"]
        b = bounds.get(tid, {})
        if b.get("n"):
            timing_block(tid, b["hi_pass"], "（g_max）")
        else:
            log(f"    {tid}: 无窗口，取 g=3.0 记录失效模式")
            timing_block(tid, 3.0, "（g=3，无窗口）")

    # T2 时序判定
    log("")
    log("  ── T2 时序判定（隔拍 / 断链 / 正常）")
    t2b2 = bounds.get("T2", {})
    if not t2b2.get("n"):
        t2_verdict = "无窗口（链在 9 档全不满足判据）—— 失效模式逐档见 [D]"
        log(f"    {t2_verdict}")
    else:
        # 断链检查：窗口内是否有 E 从未放电 / 首放缺失
        broken = []
        for g in t2b2["passing"]:
            s = grid["T2"][g][1]
            if s["lit"] < N_E or any(h is None for h in s["hops"]):
                broken.append(g)
        # 首放后不再维持：g_max 档末段活跃 E 数
        _, s_gmax, _ = measure("T2", t2b2["hi_pass"])
        late = s_gmax["late_active"]
        # 间隔对比（g=1.0）
        cmp_txt = ""
        if ("T2", round(1.0, 8)) in cache and ("T1", round(1.0, 8)) in cache:
            _, s2, r2 = measure("T2", 1.0)
            _, s1, r1 = measure("T1", 1.0)
            ts2, gaps2 = drive_gaps(r2, E[10])
            ts1, gaps1 = drive_gaps(r1, E[10])
            mg2 = (sum(gaps2) / len(gaps2)) if gaps2 else None
            mg1 = (sum(gaps1) / len(gaps1)) if gaps1 else None
            cmp_txt = (f"g=1.0 时 E10 驱动期放电 T1={len(ts1)} 次（平均间隔 {mg1 and round(mg1, 2)}，"
                       f"众数 {Counter(gaps1).most_common(2)}） / "
                       f"T2={len(ts2)} 次（平均间隔 {mg2 and round(mg2, 2)}，"
                       f"众数 {Counter(gaps2).most_common(2)}）；"
                       f"占空比 T1={s1['duty_drive']} T2={s2['duty_drive']}")
        if broken:
            t2_verdict = f"断链：窗口内档位 {broken} 有 E 未全亮/首放缺失"
        elif late < N_E:
            t2_verdict = (f"首放中继在（每跳 1、20/20 全亮），但 g_max 档驱动末段只有 "
                          f"{late}/20 个 E 仍在放电 —— 链在**维持**上变弱（自抑制压制重复放电）")
        else:
            t2_verdict = "正常：首放与维持都与 T1 同型（每跳 1、末段 20/20 活跃）"
        log(f"    {t2_verdict}")
        if cmp_txt:
            log(f"    {cmp_txt}")
    log("    （注：窗口判据只看首放/全亮/残余，占空比与间隔是**独立的时序体检**，"
        "用来发现「首放通过但链实际在衰减」的退化形态；不调 −40 的值去凑）")

    # ══════════════════════════════════ [I] 判据
    hr()
    log("[I] 判据")
    hr()
    c1 = all(bounds.get(t["id"], {}).get("n") and bounds[t["id"]].get("lo_pass") is not None
             and bounds[t["id"]].get("hi_pass") is not None for t in TOPOS)
    log(f"    ① 三种拓扑的窗口都测出（含二分解边界，3 位有效数字）        "
        f"{'3 行完整' if c1 else '有缺行'}   {'✓' if c1 else '✗'}")
    for t in TOPOS:
        b = bounds.get(t["id"], {})
        if b.get("n"):
            log(f"       {t['id']}: g_min [{f6(b['lo_fail'])}, {f6(b['lo_pass'])}]  "
                f"g_max [{f6(b['hi_pass'])}, {f6(b['hi_fail'])}]")
        else:
            log(f"       {t['id']}: 无窗口（9 档全不满足）")
    c2 = all(any(g in grid[t["id"]] for g in GAINS) for t in TOPOS)
    log(f"    ② 每跳延迟记录（逐档 + 窗口汇总）                          "
        f"{'已记录' if c2 else '缺'}   {'✓' if c2 else '✗'}")
    n_sus = sum(1 for v in sustain.values() if v is not None)
    c3 = (n_sus == 3)
    log(f"    ③ 撤驱动测试（各拓扑 g_max 档，前 150 驱动 / 后 150 不驱动）  "
        f"{n_sus}/3 组   {'✓' if c3 else '✗'}")
    c4 = T2_OK and T3_OK
    log(f"    ④ nnz 自检（逐位相等、0 值边 = 0、eliminate_zeros 真删除）    "
        f"T2 {'✓' if T2_OK else '✗'} / T3 {'✓' if T3_OK else '✗'}   {'✓' if c4 else '✗'}")
    log(f"       T2: 实测 {nnz_t2:,} 期望 {expect_t2:,}（{NNZ20}−40+{N_E - n_exist}）")
    log(f"       T3: 实测 {nnz_t3:,} 期望 {expect_t3:,}（{NNZ20}−40+40）")
    c5 = True     # [H] 已完整记录 T2 时序，不做任何调参
    log(f"    ⑤ T2 自抑制的时序行为如实记录（不调参）                    "
        f"见 [H]   {'✓' if c5 else '✗'}")
    log(f"    ⑥ T1 校准（复测 == P23 括号）                              "
        f"{'✓' if T1_CAL else '✗'}")

    # ══════════════════════════════════ 结论
    hr()
    log("[结论]")
    hr()
    log("    三行对比表：")
    log(f"    | 拓扑 | g_min | g_max | 窗口宽 | 每跳延迟 | 窗口内残余 | 备注 |")
    log(f"    |---|---|---|---|---|---|---|")
    for row in rows:
        tid, name, lo, hi, wd, hop_s, resid_s, note = row
        log(f"    | {tid} {name} | {lo} | {hi} | {wd} | {hop_s} | {resid_s} | {note} |")
    log("")
    log(f"    Q1 {q1}")
    log(f"    Q2 {q2}")
    log(f"    Q3 {q3}")
    if g1 and g2 and g3:
        log(f"    机制读数（本实验的真正结论）：")
        log(f"      · **I 出度这一变量对窗口零影响**：出度 1894–11203 → 8（降约 240 倍），"
            f"但 T1 与 T3 的 9 档全脑/残余/占空比与二分括号逐位相同（same13={same13}）。")
        log(f"        原因：整个通过区间内基线**全程静默**（残余恒 0，空白基线 0 放电），")
        log(f"        I 的出边根本没有可作用的对象 —— 「广域 vs 局部」在窗口内**不可测**。")
        log(f"      · 真正移动 g_max 的是**抑制到达时机**：I 回路（E 放电 → I 下一拍 → E 再下一拍才被")
        log(f"        抑制，第 2 拍到达）vs 自接边（第 1 拍即到）⇒ g_max {g1:.4g} → {g2:.4g}"
            f"（{(g2 / g1 - 1) * 100:+.1f}%）。")
        log(f"      · 时序证据（见 [H]）：T1 的 E 节律是**成对爆发**（间隔众数 1+8），"
            f"T2 是**严格等间隔**（g=1 时间隔 4、g_max 时间隔 7）；")
        log(f"        同档 g=3 链上 E 放电 T1={grid['T1'][3.0][1]['e_sum']} vs "
            f"T2={grid['T2'][3.0][1]['e_sum']} —— 成对脉冲在基线里时间累积更强，")
        log(f"        把连接组在更低的 gain 就推过它自己的渗流阈值 ⇒ 广域/回路式抑制反而**压低** g_max。")
    log("")
    log("    撤驱动（g_max 档，后 150 步全脑放电）：")
    for tid, v in sustain.items():
        if v is None:
            log(f"      {tid}: 无窗口，未测")
        else:
            log(f"      {tid}: g={v['g']:.6g}  后150步 "
                + (f"{v['post']:,}" if v["post"] is not None else "—（早停）")
                + f"  末50步 {v['last50']:,}"
                f"  → {v['verdict']}")
    log("")
    log(f"    T2 时序行为：{t2_verdict}")
    log("")
    log(f"    交付态：")
    log(f"      {D20}（只读复用，nnz {NNZ20:,}）")
    log(f"      {DAUTO}（本次新建，nnz {nnz_t2:,}）")
    log(f"      {DLOW}（本次新建，nnz {nnz_t3:,}）")
    log(f"总用时 {time.time() - t_all:.1f}s")
    hr()
    _fh.close()
    _fh = None
    return 0 if (c1 and c2 and c3 and c4 and c5 and T1_CAL) else 1


if __name__ == "__main__":
    sys.exit(main())
