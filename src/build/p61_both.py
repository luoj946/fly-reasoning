#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P61  两处都硬化的流水线：前提层换 P56 终值（w_B=0.076638）+ F 层沿用 P60 否决腿

派文：P60 已验证 F 层硬化（单路活跃时静默余量 0.10~0.26，amp=0.1 仍守）；
P56 已验证前提硬化（w_B=0.076638 ⇒ B 侧电压余量 0.100833，抗单发 0.1）。
本实验把两者**叠加**，测流水线边界能否从 0.05 抬到 0.1。

不引入新机制：
  · F 层结构 / 权重逐值照抄 P60（12 节点 / 27 边：D = AND_basic ∧ ¬XOR）
  · 前提只换终值：w_A=0.243480（不变）、w_B=0.076638（P60 用 0.136564）
  · 管线其余（比较器 / 稀疏腿 0.64 / 连续腿 0.103 / 火花锁存）全不动

判据（派文，不改）：
  1 [D] 预测矩阵先行（含 3 档 × 3 组 与「边界预期」）
  2 amp=0 三组与 P54/P60 一致（回归）
  3 amp=0.05 三组全对（P60 该档 T2 因 w_B 余量 0.0017 破而失真；本配置应修好）
  4 amp=0.1 三组全对（核心：流水线边界抬到 0.1）
  5 T2 门槛分析：w_B=0.076638 距 w_safe(0.1)=0.077141 只差 0.000501（贴边）——
    若 0.1 档 T2 偶发失真，如实报并算概率（不调参）
  6 nnz 自检 / 回读 / 空白

只读一次模板 p60_coinc.py；照抄其：否决腿接线（b1/b2/X1/b3/S_R）、加载、nnz 自检、
末窗判定、日志格式、精确递推。
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import sys
import time
import traceback
from collections import defaultdict

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D20 = os.path.join(ROOT, "data", "fly-data-depth20")            # 原件（只读）
DD = os.path.join(ROOT, "data", "fly-data-both")                # 本次唯一新建/写的数据目录
LOG_PATH = os.path.join(ROOT, "results", "p61_both.log")

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220
TRACE_N = 30
BASE_NNZ = 25582997
NNZ_R = BASE_NNZ + 2          # 前提态：+W[R,A]、+W[R,B]
N_EDGE_PIPE = 14              # 比较器 6 + 腿 8
N_EDGE_LOGIC = 13             # 逻辑层（P60 原样：锁存 2 + 支路 4 + 汇点 2 + 否决 3 + 支路 2）
NNZ_PIPE = NNZ_R + N_EDGE_PIPE + N_EDGE_LOGIC
CELL_TYPE = "KCab"
CHAIN_W = 30.0

# ── 前提终值（直接写入，不重训）：本次换 P56 的 160 epoch 终值
GIVEN_WA = 0.243480           # P46/P55/P56 一致
GIVEN_WB = 0.076638           # P56 160 epoch 终值（P55/P60 用的是 0.136564）
GIVEN_WB_P60 = 0.136564       # 仅用于对照打印
GIVEN_TOL = 1e-6

# 已验证的门口径（P31/P32/P34/P26，不重标定）
W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_CONT = 0.103                # 连续腿
W_SPARSE = 0.64               # 稀疏腿（周期 10）

# 逻辑层口径（P60 原样，不改）
W_BR_POS = 3.0
W_BR_NEG = -4.0
W_OR = 3.0
W_VETO = -0.12
W_LATCH_SET = 1.6
W_LATCH_SELF = 30.0

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

A = E[5]                      # 刺激 A = E5
B = E[10]                     # 刺激 B = E10
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # 剪 A→B 原生链 5 条

P2_IDX = (5, 4)               # P2: ON = (set E5, rst E4)
P3_IDX = (4, 3)               # P3: ON = (set E4, rst E3)

NAMES = ["R", "P2", "P3", "M12", "F_all", "F_1", "F_2", "S_R", "b1", "b2", "X1", "b3"]
ROLE_ORDER = ["b3", "X1", "b1", "b2", "S_R", "P2", "P3", "R", "M12", "F_1", "F_2", "F_all"]
ROLE_NOTE = {
    "b3": "XOR〔R 侧〕= S_R ∧ ¬P2（占空 1 电平否决腿，同时喂 M12/F_all）",
    "X1": "XOR 汇点 = b1 ∨ b2（占空 1 电平否决腿，喂 F_1）",
    "b1": "XOR 支路 = P2 ∧ ¬P3（+3.0/−4.0）",
    "b2": "XOR 支路 = ¬P2 ∧ P3（+3.0/−4.0）",
    "S_R": "火花锁存 = 「R 活跃」（R 单脉冲置位 + 自持）",
    "P2": "比较器 P2（读出）",
    "P3": "比较器 P3（读出）",
    "R": "判别器 R（读出 P1）",
    "M12": "D_M12 = P1∧P2 ∧ ¬XOR（读出）",
    "F_1": "D_1 = P2∧P3 ∧ ¬XOR（读出）",
    "F_2": "F_2 = P1∧P3（不改，对照读出）",
    "F_all": "D_all = M12∧P3 ∧ ¬XOR（读出）",
}
DUTY1 = ("b3", "X1", "b1", "b2", "S_R", "P2", "P3")

CASES = [
    dict(tag="T1", stim="A", p2=True,  p3=True,  note="全真"),
    dict(tag="T2", stim="B", p2=True,  p3=True,  note="P1 假（B 刺激）"),
    dict(tag="T3", stim="A", p2=False, p3=True,  note="P2 假"),
]
TEST_LEVELS = [
    (0.00, 0.0, "零噪声基线：应与 P54/P60 逐值一致（判据2）"),
    (0.05, 1.2, "P57 首失真档：P60 在此档 T2 失真（前提余量 0.0017 被破）；本配置应修好（判据3）"),
    (0.10, 1.2, "P55 训练噪声档：核心档（判据4）——前提余量 0.100833 距 amp 仅 0.000833，贴边"),
]
REF = {
    "T1": dict(P1=True, P2=True, P3=True, F_1=True, F_2=True, M12=True, F_all=True, diag="无阻塞"),
    "T2": dict(P1=False, P2=True, P3=True, F_1=True, F_2=False, M12=False, F_all=False, diag="阻塞=P1"),
    "T3": dict(P1=True, P2=False, P3=True, F_1=False, F_2=True, M12=False, F_all=False, diag="阻塞=P2"),
}

ND = {}
W_THR_SAFE = 0.137564
M_DECAY = None
M_TONIC = None
K_V = None
V_REST = None
FH = None
PRED = {}                     # [D] 预测矩阵（接线前写入，[J] 逐格比对）


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)
    if FH is not None:
        FH.write(msg + "\n")
        FH.flush()


def hr(ch="=", n=104):
    log(ch * n)


def fmt_w(v):
    return "—" if v is None else f"{v:.6f}"


def onoff(x):
    return "ON " if x else "OFF"


def read_W(dir_path):
    with open(os.path.join(dir_path, "weights.npz"), "rb") as fh:
        W = sparse.load_npz(fh).tocsr()
    W.sum_duplicates()
    W.sort_indices()
    return W


def save_W(dir_path, W):
    p = os.path.join(dir_path, "weights.npz")
    sparse.save_npz(p, W.tocsr(), compressed=False)
    return os.path.getsize(p)


# ────────────────────────────────────────────────────────── 边操作（行 = post）
def edge_val(W, pre, post):
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None
    return float(W.data[s + int(hit[0])])


def add_edges(W, edges):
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


# ────────────────────────────────────────────────────────── FlyBrain
def load_fb(dir_path, tag="", namp=0.0, nhz=0.0):
    os.environ["FLY_DATA"] = dir_path
    for m in [x for x in list(sys.modules) if x.startswith("flybrain")]:
        del sys.modules[m]
    gc.collect()
    t0 = time.time()
    import flybrain
    fb = flybrain.FlyBrain(device="cpu")
    fb.noise_amp = float(namp)
    fb.noise_hz = float(nhz)
    log(f"        加载 {tag} 用时 {time.time() - t0:.1f}s  n={fb.n}  nnz={fb.weights.size:,}  "
        f"decay={float(fb.decay):.6f}  tonic={float(fb.tonic):.4f}  "
        f"噪声 {fb.noise_amp:g}/{fb.noise_hz:g}")
    return fb


def fb_edge(fb, post, pre):
    try:
        s, e = int(fb.indptr[pre]), int(fb.indptr[pre + 1])
        hit = np.where(np.asarray(fb.indices[s:e]) == post)[0]
        if len(hit) == 0:
            return None
        return float(fb.weights[s + int(hit[0])])
    except Exception as exc:                                   # noqa: BLE001
        return f"<读取失败: {type(exc).__name__}>"


# ────────────────────────────────────────────────────────── 工具
def compress_ranges(ts):
    if not ts:
        return "—"
    out, s, p = [], ts[0], ts[0]
    for t in ts[1:]:
        if t == p + 1:
            p = t
            continue
        out.append(f"{s}" if s == p else f"{s}-{p}")
        s = p = t
    out.append(f"{s}" if s == p else f"{s}-{p}")
    return ",".join(out)


def bits(per, node, lo, hi):
    return "".join("█" if node in per[i] else "·" for i in range(lo, hi))


def gaps_of(ts):
    return [b - a for a, b in zip(ts, ts[1:])]


def lock_info(ts):
    g = gaps_of(ts)
    if not g:
        return dict(G=None, lock=None, stable_n=0, gaps=[])
    G = g[-1]
    j = len(g) - 1
    while j >= 0 and g[j] == G:
        j -= 1
    return dict(G=int(G), lock=int(ts[j + 1]), stable_n=len(g) - 1 - j, gaps=sorted(set(g)))


def run_sim(fb, stim_fn, watch, vwatch=None):
    """跑 STEPS 步。v 快照在 step() 之后取：放电节点已被归零 ⇒ 峰值 = 静默峰值口径。"""
    fb.gain = float(GAIN)
    fb.reset(seed=11)
    counts = defaultdict(int)
    first = {}
    times = defaultdict(list)
    per = []
    total = 0
    wset = set(watch)
    vwatch = list(vwatch or [])
    vhist = {n: [] for n in vwatch}
    t0 = time.time()
    for t in range(STEPS):
        nodes = stim_fn(t)
        if nodes:
            fb.stimulate(np.asarray(nodes, dtype=np.int64), DRIVE)
        fired = np.asarray(fb.step()).ravel()
        total += int(fired.size)
        hit = set()
        if fired.size:
            hit = set(fired.astype(np.int64, copy=False).tolist()) & wset
        per.append(hit)
        for w_ in hit:
            counts[w_] += 1
            times[w_].append(t)
            if w_ not in first:
                first[w_] = t
        if vwatch:
            va = np.asarray(fb.v).reshape(-1)
            for n in vwatch:
                vhist[n].append(float(va[n]))
    v = {n: float(np.asarray(fb.v[n]).ravel()[0]) for n in watch}
    return dict(total=total, counts=counts, first=first, times=times,
                per=per, v=v, vhist=vhist, secs=time.time() - t0)


def peak_late(r, node):
    h = r["vhist"].get(node) or []
    seg = h[LATE_T:STEPS]
    return max(seg) if seg else 0.0


# ── 刺激函数（P46/P51/P54 口径）
def stim_a_test(t):
    return [A]


def stim_b_test(t):
    return [B]


def stim_blank(t):
    return None


def make_group_stim(present):
    def f(t):
        out = []
        if t < STIM_STEPS:
            out.append(E[0])
        out.append(present)
        return out
    return f


# ────────────────────────────────────────────────────────── 精确递推（解析用）
def rec_ss(S):
    return (M_TONIC + GAIN * S) / (1.0 - M_DECAY)


def rec_period(S):
    vss = rec_ss(S)
    if vss <= 1.0:
        return None
    return max(1, int(math.ceil(math.log(1.0 - 1.0 / vss) / math.log(M_DECAY))))


def sim_node(steps, S_fn, v0=0.0):
    v = v0
    fires = 0
    peak = 0.0
    for t in range(steps):
        v = v * M_DECAY + M_TONIC + GAIN * S_fn(t)
        if v >= 1.0:
            fires += 1
            v = 0.0
        else:
            peak = max(peak, v)
    return dict(fires=fires, peak=peak, v=v)


def pulse_train(period, amp, base=0.0, phase=0):
    def f(t):
        return base + (amp if ((t - phase) % period == 0) else 0.0)
    return f


def r_fire_prob(w, amp, p, steps=STEPS, late=LATE_T, trials=3000, seed=7):
    """单节点（R）带伯努利噪声的精确递推蒙特卡洛：返回「末窗曾放电」的试次比例。
    R 只吃 W[R,A]/W[R,B] 两条前提边（选点时已保证无原生边），故此模型与全脑等价。"""
    rng = np.random.default_rng(seed)
    v = np.zeros(trials)
    fired_late = np.zeros(trials, dtype=bool)
    for t in range(steps):
        noise = np.where(rng.random(trials) < p, amp, 0.0)
        v = v * M_DECAY + M_TONIC + GAIN * w + noise
        hit = v >= 1.0
        if t >= late:
            fired_late |= hit
        v = np.where(hit, 0.0, v)
    return float(fired_late.mean())


# ────────────────────────────────────────────────────────── 语义
def diag_of(f_all, f1, f2, f3):
    if f_all:
        return "无阻塞"
    on = [i for i, x in ((1, f1), (2, f2), (3, f3)) if x]
    if len(on) == 1:
        return f"阻塞=P{on[0]}"
    if len(on) == 0:
        return "无单一解"
    return "多阻塞(" + "+".join(f"P{i}" for i in on) + ")"


def node_metrics(r):
    m, detail = {}, {}
    for nm in NAMES:
        nd = ND[nm]
        ts = r["times"][nd]
        late = [t for t in ts if t >= LATE_T]
        li = lock_info(ts)
        m[nm] = len(late) > 0
        detail[nm] = dict(on=m[nm], late=len(late), cnt=r["counts"][nd], G=li["G"],
                          gaps=li["gaps"], v_end=r["v"][nd], times=list(ts),
                          first=r["first"].get(nd), peak=peak_late(r, nd))
    m["P1"] = m["R"]
    detail["P1"] = detail["R"]
    return m, detail


def check_pairs(W, pairs, tol=1e-6):
    bad = []
    for pre, post, want in pairs:
        got = edge_val(W, pre, post)
        if got is None or abs(float(got) - float(want)) > tol:
            bad.append((pre, post, got, want))
    return bad


# ────────────────────────────────────────────────────────── 接线规格（P60 原样 27 边）
def build_spec(p2_on, p3_on):
    R, P2, P3 = ND["R"], ND["P2"], ND["P3"]
    M12, FALL, F1, F2 = ND["M12"], ND["F_all"], ND["F_1"], ND["F_2"]
    SR, b1, b2, X1, b3 = ND["S_R"], ND["b1"], ND["b2"], ND["X1"], ND["b3"]
    i2s, i2r = P2_IDX if p2_on else (P2_IDX[1], P2_IDX[0])
    i3s, i3r = P3_IDX if p3_on else (P3_IDX[1], P3_IDX[0])
    mk2 = "" if p2_on else "（OFF：输入对已交换）"
    mk3 = "" if p3_on else "（OFF：输入对已交换）"
    spec = [
        (E[i2s], P2, W_SET, f"E{i2s}(#{E[i2s]}) → P2 置位 {W_SET:+g}{mk2}"),
        (E[i2r], P2, W_RST, f"E{i2r}(#{E[i2r]}) → P2 复位 {W_RST:+g}{mk2}"),
        (P2, P2, W_SELF, "P2 → P2 自持（锁存）"),
        (E[i3s], P3, W_SET, f"E{i3s}(#{E[i3s]}) → P3 置位 {W_SET:+g}{mk3}"),
        (E[i3r], P3, W_RST, f"E{i3r}(#{E[i3r]}) → P3 复位 {W_RST:+g}{mk3}"),
        (P3, P3, W_SELF, "P3 → P3 自持（锁存）"),
        (R, M12, W_SPARSE, f"R(#{R}) → M12 稀疏腿 {W_SPARSE:g}（AND_basic：P1∧P2）"),
        (P2, M12, W_CONT, f"P2 → M12 连续腿 {W_CONT:g}"),
        (P2, F1, W_CONT, f"P2 → F_1 连续腿 {W_CONT:g}（AND_basic：P2∧P3 双连续）"),
        (P3, F1, W_CONT, f"P3 → F_1 连续腿 {W_CONT:g}"),
        (R, F2, W_SPARSE, f"R(#{R}) → F_2 稀疏腿 {W_SPARSE:g}（F_2=P1∧P3，不改）"),
        (P3, F2, W_CONT, f"P3 → F_2 连续腿 {W_CONT:g}"),
        (M12, FALL, W_SPARSE, f"M12 → F_all 稀疏腿 {W_SPARSE:g}（周期 10）"),
        (P3, FALL, W_CONT, f"P3 → F_all 连续腿 {W_CONT:g}"),
        # ── 逻辑层 13 条（P60 原样）
        (R, SR, W_LATCH_SET, f"R(#{R}) → S_R 火花置位 {W_LATCH_SET:+g}（单脉冲 ≈1.167 ≥1）"),
        (SR, SR, W_LATCH_SELF, f"S_R → S_R 自持 {W_LATCH_SELF:+g}（占空 1 电平）"),
        (P2, b1, W_BR_POS, f"P2 → b1 赢家驱动 {W_BR_POS:+g}"),
        (P3, b1, W_BR_NEG, f"P3 → b1 输家抑制 {W_BR_NEG:+g}（= ¬P3）"),
        (P3, b2, W_BR_POS, f"P3 → b2 赢家驱动 {W_BR_POS:+g}"),
        (P2, b2, W_BR_NEG, f"P2 → b2 输家抑制 {W_BR_NEG:+g}（= ¬P2）"),
        (b1, X1, W_OR, f"b1 → X1 汇点 {W_OR:+g}"),
        (b2, X1, W_OR, f"b2 → X1 汇点 {W_OR:+g}"),
        (X1, F1, W_VETO, f"X1 → F_1 否决腿 {W_VETO:+g}（D = AND_basic ∧ ¬X）"),
        (SR, b3, W_BR_POS, f"S_R → b3 赢家驱动 {W_BR_POS:+g}"),
        (P2, b3, W_BR_NEG, f"P2 → b3 输家抑制 {W_BR_NEG:+g}（= ¬P2）"),
        (b3, M12, W_VETO, f"b3 → M12 否决腿 {W_VETO:+g}"),
        (b3, FALL, W_VETO, f"b3 → F_all 否决腿 {W_VETO:+g}"),
    ]
    assert len(spec) == N_EDGE_PIPE + N_EDGE_LOGIC, len(spec)
    return spec


def wire(spec, W_base, tag, expect_nnz):
    edges = [(a, b, cc) for a, b, cc, _ in spec]
    Wg = add_edges(W_base, edges)
    nnz_ok = int(Wg.nnz) == expect_nnz
    save_W(DD, Wg)
    del Wg
    gc.collect()
    Wchk = read_W(DD)
    cuts_rb = [edge_val(Wchk, pre, post) for pre, post in CUT_EDGES]
    ctrl_rb = edge_val(Wchk, E[10], E[11])
    bad = check_pairs(Wchk, edges)
    nnz_rb = int(Wchk.nnz)
    del Wchk
    gc.collect()
    cuts_ok = all(v is not None and abs(v) < 1e-12 for v in cuts_rb)
    ctrl_ok = ctrl_rb is not None and abs(ctrl_rb - CHAIN_W) < 1e-3
    ok = nnz_ok and nnz_rb == expect_nnz and not bad and cuts_ok and ctrl_ok
    log(f"     接线 {tag}：nnz={nnz_rb:,}（期望 {expect_nnz:,}）  "
        f"{len(edges)} 条目标边回读一致：{'✓' if not bad else '✗ ' + str(bad)}  "
        f"剪链全 0：{'✓' if cuts_ok else '✗'}  对照 W[E11,E10]={ctrl_rb}：{'✓' if ctrl_ok else '✗'}  "
        f"{'✓' if ok else '✗'}")
    return dict(nnz=nnz_rb, nnz_ok=nnz_ok and nnz_rb == expect_nnz, bad=bad, csr_ok=ok)


def load_check(tag, amp, hz, spec):
    fb = load_fb(DD, tag, amp, hz)
    bad = []
    for pre, post, w, lab in spec:
        got = fb_edge(fb, post, pre)
        if not (isinstance(got, float) and abs(got - w) < 1e-6):
            bad.append((lab, got, w))
    return fb, bad


# ────────────────────────────────────────────────────────── [A] 选点
def pick_nodes(W0, members, superclass, need):
    chain = list(E) + list(I_LIST)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    info, n_clash, n_self, n_chain = {}, 0, 0, 0
    for c in members.tolist():
        if c in chain or "sensory" in str(superclass[c]):
            continue
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        vals = W0.data[s:e]
        mx = float(np.abs(vals).max()) if e > s else 0.0
        nbig = int(np.sum(np.abs(np.abs(vals) - 0.0) > W_THR_SAFE)) if e > s else 0
        clash = any(edge_val(W0, ch, c) is not None or edge_val(W0, c, ch) is not None
                    for ch in chain)
        if clash:
            n_chain += 1
            continue
        if edge_val(W0, c, c) is not None:
            n_self += 1
            continue
        info[c] = dict(mx=mx, nbig=nbig, out_deg=int(out_deg[c]), in_deg=int(in_deg[c]))
    cand = sorted(info.keys(), key=lambda c: (info[c]["nbig"], info[c]["mx"],
                                              info[c]["out_deg"], c))

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    picked, roles = [], []
    for c in cand:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
            roles.append(ROLE_ORDER[len(picked) - 1])
        if len(picked) == need:
            break
    log(f"    {CELL_TYPE} {len(members):,} 个；链相关剔除 {n_chain:,}；自接剔除 {n_self:,}；"
        f"候选 {len(cand):,} 个；其中 max|w_out|<{W_THR_SAFE:.6f} 的 "
        f"{sum(1 for c in cand if info[c]['mx'] < W_THR_SAFE):,} 个")
    log(f"    按 (越阈原生出边数, max|w_out|) 升序贪心取两两无原生边：取到 {len(picked)}/{need}")
    if len(picked) < need:
        return None, None
    return {r: int(c) for r, c in zip(roles, picked)}, dict(info=info, n_cand=len(cand),
                                                          n_clash=n_chain, n_self=n_self)


# ────────────────────────────────────────────────────────── 主流程
def main():
    global FH, M_DECAY, M_TONIC, K_V, V_REST, W_THR_SAFE
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    FH = open(LOG_PATH, "w", encoding="utf-8")
    W_THR_SAFE = (1.0 - 0.772332) / 1.654997

    hr("═")
    log("P61  双硬化流水线：前提层换 P56 终值（w_B=0.076638）+ F 层沿用 P60 否决腿（12 节点/27 边）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"A=E5(#{A})  B=E10(#{B})  前提：w_A={GIVEN_WA:.6f}（不变）/ w_B={GIVEN_WB:.6f}"
        f"（P56 160 epoch 终值；P60 用 {GIVEN_WB_P60:.6f}）—— 直接写入，不重训")
    log("目标：叠加后流水线边界能否从 0.05 抬到 0.1（P60: 0.05 档 T2 ✗；P56: 前提余量 0.100833）")
    hr("═")

    try:
        ok = _run()
    except Exception:                                           # noqa: BLE001
        log("\n✗ 运行异常（如实记录，不改判据）：")
        log(traceback.format_exc())
        ok = False
    finally:
        if FH is not None:
            FH.close()
    return ok


def _run():
    global M_DECAY, M_TONIC, K_V, V_REST, W_THR_SAFE

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 数据目录：从 data/fly-data-depth20 复制到 data/fly-data-both（唯一新建/写目录）")
    if os.path.isdir(DD):
        for _ in range(5):
            try:
                shutil.rmtree(DD)
                break
            except Exception:                               # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-both")
    os.makedirs(DD, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DD, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DD, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DD, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线 + 12 节点
    log(f"\n[A] 读基线 W，校验 nnz；选 {len(NAMES)} 个节点（{CELL_TYPE}；与 E/I 双向无原生边；"
        "无自接边；两两无原生边）")
    W0 = read_W(DD)
    nnz_base_ok = W0.nnz == BASE_NNZ
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - 40.0) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - (-40.0)) < 1e-3
                 for i in range(len(E)))
    log(f"    E 链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}   "
        f"抑制 {len(E)} 对：{'✓' if ok_inh else '✗'}")
    with np.load(os.path.join(DD, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    NDx, meta_sel = pick_nodes(W0, members, superclass, len(NAMES))
    if NDx is None:
        log("    ✗ 合格节点不足，终止")
        return False
    ND.update(NDx)
    info = meta_sel["info"]
    for nm in NAMES:
        c = ND[nm]
        d = info[c]
        duty1 = nm in DUTY1
        lim = W_THR_SAFE if duty1 else 0.20
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={d['out_deg']:>3d} in_deg={d['in_deg']:>3d} "
            f"max|w_out|={d['mx']:.6f} 越阈原生出边={d['nbig']}  "
            f"[{'占空1 ⇒ 需 <%.4f' % W_THR_SAFE if duty1 else '稀疏 ⇒ 需 <0.20'}] "
            f"{'✓' if d['mx'] < lim else '✗'}   {ROLE_NOTE[nm]}")
    pair_free = all((edge_val(W0, ND[NAMES[i]], ND[NAMES[j]]) is None
                     and edge_val(W0, ND[NAMES[j]], ND[NAMES[i]]) is None)
                    for i in range(len(NAMES)) for j in range(i + 1, len(NAMES)))
    chain_free = all(edge_val(W0, x, ND[nm]) is None and edge_val(W0, ND[nm], x) is None
                     for nm in NAMES for x in list(E) + list(I_LIST))
    self_free = all(edge_val(W0, ND[nm], ND[nm]) is None for nm in NAMES)
    log(f"    12 节点两两无原生边：{'✓' if pair_free else '✗'}   与全部 E/I 双向无原生边："
        f"{'✓' if chain_free else '✗'}   无自接边：{'✓' if self_free else '✗'}")

    # ─────────────────────────────── [B] 前提终值（P56）+ 剪链
    log("\n[B] 前提接线：写入 P56 终值 W[R,A]=0.243480、W[R,B]=0.076638（不重训）+ 剪 A→B 原生链 5 条")
    R = ND["R"]
    Wn = add_edges(W0, [(A, R, GIVEN_WA), (B, R, GIVEN_WB)])
    log(f"    ① 新增 W[R,A]={GIVEN_WA:.6f}、W[R,B]={GIVEN_WB:.6f}：{BASE_NNZ:,} + 2 = "
        f"{NNZ_R:,}  实测 {Wn.nnz:,}  {'✓' if Wn.nnz == NNZ_R else '✗'}")
    cut_ok, cut_detail = True, []
    for pre, post in CUT_EDGES:
        s, e = int(Wn.indptr[post]), int(Wn.indptr[post + 1])
        hit = np.where(Wn.indices[s:e] == pre)[0]
        if len(hit) == 0:
            cut_ok = False
            cut_detail.append(f"W[#{post},#{pre}] 不存在")
            continue
        k = s + int(hit[0])
        old = float(Wn.data[k])
        if abs(old - CHAIN_W) > 1e-3:
            cut_ok = False
            cut_detail.append(f"原值 {old} ≠ +{CHAIN_W:g}")
        Wn.data[k] = 0.0
    log(f"    ② 剪链 {len(CUT_EDGES)} 条（data→0，nnz 不变）：{'✓' if cut_ok else '✗ ' + str(cut_detail)}")
    save_W(DD, Wn)
    del Wn, W0
    gc.collect()
    Wv = read_W(DD)
    rb_ok = (int(Wv.nnz) == NNZ_R
             and abs((edge_val(Wv, A, R) or -1) - GIVEN_WA) < GIVEN_TOL
             and abs((edge_val(Wv, B, R) or -1) - GIVEN_WB) < GIVEN_TOL
             and all((edge_val(Wv, pre, post) is not None and
                      abs(edge_val(Wv, pre, post)) < 1e-12) for pre, post in CUT_EDGES)
             and abs((edge_val(Wv, E[10], E[11]) or -1) - CHAIN_W) < 1e-3)
    log(f"    ③ 回读：nnz={Wv.nnz:,}（期望 {NNZ_R:,}）  W[R,A]={edge_val(Wv, A, R):.6f}  "
        f"W[R,B]={edge_val(Wv, B, R):.6f}  剪链 "
        f"{[edge_val(Wv, p, q) for p, q in CUT_EDGES]}  对照 {edge_val(Wv, E[10], E[11]):+g}  "
        f"{'✓' if rb_ok else '✗'}")
    del Wv
    gc.collect()

    # ─────────────────────────────── [C] 加载 / 参数 / 空白
    log("\n[C] 加载 FlyBrain（amp=0），fb CSC 回读 + 空白对照（不刺激任何东西）")
    fb = load_fb(DD, "前提态", 0.0, 0.0)
    fir = fb_edge(fb, R, A)
    fbr = fb_edge(fb, R, B)
    fbcut = [fb_edge(fb, post, pre) for pre, post in CUT_EDGES]
    fb_ok = (isinstance(fir, float) and abs(fir - GIVEN_WA) < 1e-6
             and isinstance(fbr, float) and abs(fbr - GIVEN_WB) < 1e-6
             and all((v == 0.0 or v is None) for v in fbcut))
    log(f"        fb_edge(post=R, pre=A)={fir}（应 {GIVEN_WA:.6f}）  "
        f"fb_edge(post=R, pre=B)={fbr}（应 {GIVEN_WB:.6f}）  剪后 5 条={fbcut}  "
        f"{'✓' if fb_ok else '✗'}")
    blank1 = run_sim(fb, stim_blank, tuple(E + I_LIST + [ND[n] for n in NAMES]))
    M_DECAY = float(fb.decay)
    M_TONIC = float(fb.tonic)
    K_V = GAIN / (1.0 - M_DECAY)
    V_REST = M_TONIC / (1.0 - M_DECAY)
    del fb
    gc.collect()
    log(f"        空白跑 {STEPS} 步：全脑 {blank1['total']:,}  耗时 {blank1['secs']:.1f}s  "
        f"全静默：{'✓' if blank1['total'] == 0 else '✗'}")
    log(f"        decay={M_DECAY:.6f} tonic={M_TONIC:.4f} gain={GAIN:g}  "
        f"v_rest={V_REST:.6f}  K=gain/(1-d)={K_V:.6f}")
    log(f"        W_THR=(1-d-tonic)/gain={(1.0 - M_DECAY - M_TONIC) / GAIN:.6f}  "
        f"单路连续跨阈 w>{(1.0 - V_REST) / K_V:.6f}")
    W_THR_SAFE = (1.0 - V_REST) / K_V

    # ─────────────────────────────── [D] 解析（接线前）+ 预测矩阵
    log("\n" + "═" * 104)
    log("[D] 核查 / 解析推导 / 预测矩阵（全部在接线之前写入）")
    hr("═")
    Wd = read_W(DD)
    absent = True
    probe = [("R", "M12"), ("P2", "M12"), ("P2", "F_1"), ("P3", "F_1"), ("R", "F_2"),
             ("P3", "F_2"), ("M12", "F_all"), ("P3", "F_all"), ("R", "S_R"),
             ("S_R", "S_R"), ("P2", "b1"), ("P3", "b1"), ("P3", "b2"), ("P2", "b2"),
             ("b1", "X1"), ("b2", "X1"), ("X1", "F_1"), ("S_R", "b3"), ("P2", "b3"),
             ("b3", "M12"), ("b3", "F_all")]
    for a_, b_ in probe:
        if edge_val(Wd, ND[a_], ND[b_]) is not None:
            absent = False
            log(f"        ✗ 边已存在：{a_}→{b_}")
    nnz_d = int(Wd.nnz)
    del Wd
    gc.collect()
    d_first = (nnz_d == NNZ_R and absent)
    log(f"    磁盘状态自检：nnz={nnz_d:,}（期望 {NNZ_R:,}）  27 条目标边全部不存在："
        f"{'✓' if absent else '✗'}  ⇒ [D] 先行 {'✓' if d_first else '✗'}")

    d, ton, g = M_DECAY, M_TONIC, GAIN
    K, v_rest = K_V, V_REST
    p_noise = 1.2 * 0.020
    log("")
    log("    递推：v←v·d+输入+tonic，再加噪声（v+=amp 以 p=hz·0.020 每拍命中一次），再判 v≥1 放电并 v←0")
    log(f"      d={d:.6f} tonic={ton:.4f} gain={g:g} K={K:.6f} v_rest={v_rest:.6f}  "
        f"v_ss(S)=v_rest+K·S  p(噪声/拍)={p_noise:.4f}")

    # ① 前提层：B 侧电压余量 + 抗 amp 解析上限
    log("")
    log("    ① 前提层（本次唯一改动：w_B 从 %.6f 换成 %.6f）" % (GIVEN_WB_P60, GIVEN_WB))
    def w_safe(amp, stack=1.0):
        return (1.0 - v_rest - amp * stack) / K
    rows0 = []
    for lab, w in (("A 侧 w_A", GIVEN_WA), ("B 侧 w_B(P56)", GIVEN_WB), ("B 侧 w_B(P60)", GIVEN_WB_P60)):
        vss = rec_ss(w)
        rows0.append((lab, w, vss, 1.0 - vss, rec_period(w)))
    log(f"      {'腿':<16s}{'w':>10s}{'v_ss':>10s}{'电压余量':>11s}{'无噪声':>8s}")
    for lab, w, vss, mg, T in rows0:
        log(f"      {lab:<16s}{w:>10.6f}{vss:>10.6f}{mg:>11.6f}"
            f"{('放电' if T else '静默'):>8s}")
    log(f"      w_safe(amp) = (1 − v_rest − amp)/K ："
        f"w_safe(0.05)={w_safe(0.05):.6f}  w_safe(0.1)={w_safe(0.1):.6f}  "
        f"w_safe(0.1, 双发叠推 amp(1+d)={0.1 * (1 + d):.6f})={w_safe(0.1, 1 + d):.6f}")
    gap = w_safe(0.1) - GIVEN_WB
    log(f"      ⇒ w_B={GIVEN_WB:.6f} 距 w_safe(0.1)={w_safe(0.1):.6f} 只差 {gap:+.6f}"
        f"（{'贴边' if abs(gap) < 0.005 else '宽松'}）；电压上距阈仅 {1.0 - rec_ss(GIVEN_WB):.6f}"
        f" − amp(0.1) = {(1.0 - rec_ss(GIVEN_WB)) - 0.1:+.6f}")
    log(f"      对照 P60 的 w_B={GIVEN_WB_P60:.6f}：电压余量 {1.0 - rec_ss(GIVEN_WB_P60):.6f}"
        f" ⇒ amp=0.05 单发就跨阈（p=0.024 ⇒ P(≥1/150 拍)={1 - (1 - p_noise) ** 150:.4f}），"
        "故 P60 该档 T2 必失真")
    # 噪声下 R 的失真概率（单节点精确递推 + 伯努利噪声，3000 试次）
    pB = {amp: r_fire_prob(GIVEN_WB, amp, p_noise) for amp, _hz, _ in TEST_LEVELS}
    pB60 = r_fire_prob(GIVEN_WB_P60, 0.05, p_noise)
    pA = {amp: r_fire_prob(GIVEN_WA, amp, p_noise) for amp, _hz, _ in TEST_LEVELS}
    log(f"      蒙特卡洛（R 单节点、3000 试次、末窗 t≥{LATE_T} 曾放电的比例）：")
    for amp, _hz, _ in TEST_LEVELS:
        log(f"        amp={amp:g}：B 侧 R 末窗误放电概率 {pB[amp]:.4f}    "
            f"A 侧（应恒放电）{pA[amp]:.4f}")
    log(f"        （P60 口径对照 amp=0.05 且 w_B={GIVEN_WB_P60:.6f}：{pB60:.4f} ⇒ 几乎必失真）")
    log(f"      解析：单发命中只能把 v 顶到 {rec_ss(GIVEN_WB) + 0.1:.6f} < 1（余 "
        f"{1.0 - rec_ss(GIVEN_WB) - 0.1:.6f}）；" 
        f"真正越阈需**相邻两拍连中**（第二拍 {rec_ss(GIVEN_WB) + 0.1:.6f}·d+tonic+0.1="
        f"{(rec_ss(GIVEN_WB) + 0.1) * d + ton + 0.1:.6f} ≥1）")
    log(f"        ⇒ 相邻双中概率 1−(1−p²)^99 = {1 - (1 - p_noise ** 2) ** 99:.4f}（晚窗 100 拍）"
        f"；全窗 320 拍 {1 - (1 - p_noise ** 2) ** 319:.4f} —— 与蒙特卡洛同量级")

    # ② F 层：P60 已测静默余量（结构不变，直接引用 + 复算）
    log("")
    log("    ② F 层（P60 原样，结构/权重不动；此处复算其静默余量，作为「amp=0.1 仍守」的依据）")
    v_vet = rec_ss(W_VETO)
    p_sp = sim_node(400, pulse_train(10, W_SPARSE - 0.12, base=W_VETO))
    p_c = rec_ss(W_CONT + W_VETO)
    push2 = 0.1 * (1.0 + d)
    log(f"      否决态不动点 v_ss(−0.12)={v_vet:.6f}")
    log(f"      M12/F_all 稀疏腿单通：周期轨道峰值 {p_sp['peak']:.6f} ⇒ 余量 "
        f"{1.0 - p_sp['peak']:.6f}（P60 实测同量级，派文记 0.10~0.26）")
    log(f"      F_1 连续腿单通：v_ss(0.103−0.12)={p_c:.6f} ⇒ 余量 {1.0 - p_c:.6f}")
    log(f"      噪声后最坏（amp=0.1）：稀疏腿 {p_sp['peak']:.6f}+0.1={p_sp['peak'] + 0.1:.6f} < 1 "
        f"{'✓' if p_sp['peak'] + 0.1 < 1.0 else '✗'}   "
        f"连续腿 {p_c:.6f}+0.1={p_c + 0.1:.6f} < 1 {'✓' if p_c + 0.1 < 1.0 else '✗'}"
        f"   （双发叠推口径 {p_sp['peak'] + push2:.6f}）")
    log(f"      ⇒ F 层在 amp=0.1 内的静默安全裕度 {min(1.0 - p_sp['peak'], 1.0 - p_c):.4f}"
        f"~{max(1.0 - p_sp['peak'], 1.0 - p_c):.4f}；本实验不改它，只叠前提")

    # ③ 预测矩阵（3 档 × 3 组）+ 边界预期
    log("")
    log("    ③ 预测判定矩阵（先行；3 档 × 3 组，格 = 7 个读出的期望 ON/OFF）")
    log(f"      {'档':<4s}{'amp':>5s}{'组':<4s}{'P1':>4s}{'P2':>4s}{'P3':>4s}{'F_1':>5s}"
        f"{'F_2':>5s}{'M12':>5s}{'F_all':>7s}{'诊断':>10s}  预期/依据")
    pred_why = {
        (0.00, "T1"): "✓ 回归 P54/P60（无噪声）",
        (0.00, "T2"): "✓ 回归（B 侧无噪声根本不放电）",
        (0.00, "T3"): "✓ 回归",
        (0.05, "T1"): "✓ 前提余量 0.1008 > 0.05；F 层否决腿不动",
        (0.05, "T2"): "✓ **修复格**（P60 于此 ✗：w_B 余量 0.0017 被 0.05 破）",
        (0.05, "T3"): "✓ P60 于此已 ✓",
        (0.10, "T1"): "✓ 前提余量 0.1008 > 0.1（只多 0.0008）",
        (0.10, "T2"): f"⚠ 贴边：余量 0.100833 − 0.1 = 0.000833；单试次失真概率 ≈{pB[0.1]:.3f}",
        (0.10, "T3"): "✓ T3 看 A 侧（恒放电）+ P2 配置，B 侧不参与",
    }
    keys = ("P1", "P2", "P3", "F_1", "F_2", "M12", "F_all")
    for amp, _hz, _ in TEST_LEVELS:
        for c in CASES:
            exp = REF[c["tag"]]
            PRED[(amp, c["tag"])] = dict(exp)
            cells = "".join(f"{('█' if exp[k] else '·'):>4s}" if k in ("P1", "P2", "P3")
                            else f"{('█' if exp[k] else '·'):>5s}" for k in keys)
            log(f"      {'':<4s}{amp:>5g}{c['tag']:<4s}{cells}"
                f"{exp['diag']:>10s}  {pred_why[(amp, c['tag'])]}")
    log("")
    log("      **边界预期**：预测三档（0 / 0.05 / 0.1）全部 9 组逐值等于 P54 参考 ⇒ "
        "流水线边界 = 0.1（判据4 目标达成）")
    log("        · 相对 P60 的唯一行为差：0.05 档 T2 由 ✗ 翻成 ✓（前提层修复，F 层未动）")
    log(f"        · 唯一不确定格：0.1 档 T2 —— B 侧电压余量 0.000833 小于噪声幅度，"
        f"单发不足以越阈、相邻双发可以；单试次失真概率估 {pB[0.1]:.3f}")
    log("        · 若该格实测失真：边界如实记为 0.05（不调参），并给出失真格数/概率")
    PRED_WRITTEN = True
    log(f"      [D] 完稿：预测矩阵 {len(PRED)} 格已写入（接线前）  "
        f"PRED_WRITTEN={'✓' if PRED_WRITTEN else '✗'}")

    # ─────────────────────────────── [E] 前提复核
    log("\n" + "═" * 104)
    log("[E] 前提复核（amp=0，P46 复现口径：刺激全程 320 步、无 E0）—— 先确认 A→R ON / B→R OFF")
    hr("═")
    prem = {}
    for pname, sf in (("A", stim_a_test), ("B", stim_b_test)):
        fb = load_fb(DD, f"前提 {pname}", 0.0, 0.0)
        r = run_sim(fb, sf, (A, B, R), vwatch=[R])
        del fb
        gc.collect()
        late = sum(1 for t in range(LATE_T, STEPS) if R in r["per"][t])
        li = lock_info(r["times"][R])
        prem[pname] = dict(on=late >= 1, late=late, cnt=r["counts"][R], G=li["G"],
                           gaps=li["gaps"], v_end=r["v"][R], total=r["total"],
                           peak=peak_late(r, R))
        log(f"    刺激 {pname}：R 总 {r['counts'][R]:>3d} 末窗 {late:>3d} 周期 {li['G']} "
            f"间隔 {li['gaps']} 末电位 {r['v'][R]:.6f} 静默峰值 {prem[pname]['peak']:.6f} "
            f"⇒ {'ON' if late else 'OFF'}")
    prem_ok = prem["A"]["on"] and not prem["B"]["on"]
    log(f"    前提判别器 intact（A→R ON / B→R OFF）：{'✓' if prem_ok else '✗'}")
    log(f"    B 侧余量核对：v_ss(w_B)={rec_ss(GIVEN_WB):.6f}  实测末电位 "
        f"{prem['B']['v_end']:.6f}  留阈 {1.0 - rec_ss(GIVEN_WB):.6f}")

    # ─────────────────────────────── [F] 接线 + 3 档 × (空白 + 3 组)
    watch = tuple([ND[n] for n in NAMES] + E + I_LIST)
    scan = {}
    blanks = {}
    integ_all = True
    W_train = read_W(DD)
    tr_ok = (int(W_train.nnz) == NNZ_R
             and abs((edge_val(W_train, A, R) or -1) - GIVEN_WA) < GIVEN_TOL
             and abs((edge_val(W_train, B, R) or -1) - GIVEN_WB) < GIVEN_TOL)
    log(f"\n[F] 底稿：nnz={W_train.nnz:,}（期望 {NNZ_R:,}）  W[R,A]={edge_val(W_train, A, R)}  "
        f"W[R,B]={edge_val(W_train, B, R)}  {'✓' if tr_ok else '✗'}")
    log(f"    3 档 amp ∈ {{0, 0.05, 0.1}} × {{空白, T1, T2, T3}}；末窗 t≥{LATE_T}，"
        f"判 ON = 末窗放电 ≥1 拍；F 层 = P60 否决腿结构（{N_EDGE_PIPE}+{N_EDGE_LOGIC}="
        f"{N_EDGE_PIPE + N_EDGE_LOGIC} 边）")

    for li_, (amp, hz, why) in enumerate(TEST_LEVELS, 1):
        log("\n" + "─" * 104)
        log(f"档#{li_} amp={amp:g} hz={hz:g} p={hz * 0.020:.4f}/拍（{why}）")
        spec_t1 = build_spec(True, True)
        wres = wire(spec_t1, W_train, f"档{li_} 空白(T1 接线)", NNZ_PIPE)
        fb, bad_fb = load_check(f"档{li_} 空白", amp, hz, spec_t1)
        r = run_sim(fb, stim_blank, watch, vwatch=[ND[n] for n in NAMES])
        del fb
        gc.collect()
        m_b, d_b = node_metrics(r)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][ND[nm]] for nm in NAMES)
        resid_b = r["total"] - e_sum - i_sum - n_sum
        blanks[li_] = dict(pipe_fires=n_sum, resid=resid_b, total=r["total"],
                           late={nm: d_b[nm]["late"] for nm in NAMES},
                           nnz_ok=wres["nnz_ok"] and wres["csr_ok"] and not bad_fb)
        integ_all = integ_all and blanks[li_]["nnz_ok"]
        log(f"     空白：全脑 {r['total']:,}  流水线 12 节点 {n_sum}  链外残余 {resid_b:,}  "
            f"耗时 {r['secs']:.1f}s  nnz/回读 {'✓' if blanks[li_]['nnz_ok'] else '✗'}")
        log("       读出 12 节点末窗： " + "  ".join(f"{nm}={d_b[nm]['late']}" for nm in NAMES))
        log(f"       空白全静默（流水线 0 发 且 残余 0）："
            f"{'✓' if n_sum == 0 and resid_b == 0 else '✗'}")

        for c in CASES:
            p2_on, p3_on = bool(c["p2"]), bool(c["p3"])
            present = A if c["stim"] == "A" else B
            spec = build_spec(p2_on, p3_on)
            wres = wire(spec, W_train, f"档{li_} {c['tag']}", NNZ_PIPE)
            fb, bad_fb = load_check(f"档{li_} {c['tag']}", amp, hz, spec)
            r = run_sim(fb, make_group_stim(present), watch,
                        vwatch=[ND[n] for n in NAMES])
            del fb
            gc.collect()
            m, det = node_metrics(r)
            e_sum = sum(r["counts"][e] for e in E)
            i_sum = sum(r["counts"][i] for i in I_LIST)
            n_sum = sum(r["counts"][ND[nm]] for nm in NAMES)
            resid = r["total"] - e_sum - i_sum - n_sum
            exp = REF[c["tag"]]
            mism = [k for k in keys if bool(m[k]) != bool(exp[k])]
            dg = diag_of(m["F_all"], m["F_1"], m["F_2"], m["M12"])
            scan[(li_, c["tag"])] = dict(m=m, det=det, resid=resid, total=r["total"],
                                          mism=mism, diag=dg, amp=amp,
                                          nnz_ok=wres["nnz_ok"] and wres["csr_ok"]
                                          and not bad_fb, secs=r["secs"])
            integ_all = integ_all and scan[(li_, c["tag"])]["nnz_ok"]
            log(f"\n     ── {c['tag']}（{c['note']}）刺激 {c['stim']}  P2cfg="
                f"{'ON' if p2_on else 'OFF'}  P3cfg={'ON' if p3_on else 'OFF'}  全脑 {r['total']:,}"
                f"  链外残余 {resid:,}  ({r['secs']:.1f}s)")
            log(f"        {'节点':<6s}{'末窗':>5s}{'总':>5s}{'周期':>5s}{'末电位':>9s}"
                f"{'静默峰值':>10s}{'离阈':>9s}  期望  判")
            for nm in NAMES:
                dd = det[nm]
                mg = 1.0 - dd["peak"]
                e_key = nm if nm in keys else None
                want = ("ON " if exp[e_key] else "OFF") if e_key else "—"
                okn = (bool(m[nm]) == bool(exp[e_key])) if e_key else True
                log(f"        {nm:<6s}{dd['late']:>5d}{dd['cnt']:>5d}"
                    f"{(str(dd['G']) if dd['G'] else '—'):>5s}{dd['v_end']:>9.6f}"
                    f"{dd['peak']:>10.6f}{mg:>9.4f}  {want:>4s}  {'✓' if okn else '✗'}")
            log(f"       判定：F_1={onoff(m['F_1'])} F_2={onoff(m['F_2'])} M12={onoff(m['M12'])} "
                f"F_all={onoff(m['F_all'])} ⇒ 诊断 {dg}（预测 {exp['diag']}）  "
                f"与预测逐值{'一致 ✓' if not mism else '不一致 ✗ ' + str(mism)}")
            log("       尾30（t=290..319）")
            for nm in ("R", "P2", "P3", "b1", "b2", "X1", "b3", "M12", "F_all"):
                lab = "P1" if nm == "R" else nm
                log(f"         {lab:<4s}" + bits(r["per"], ND[nm], STEPS - TRACE_N, STEPS))

    # ─────────────────────────────── [J] 判据
    log("\n" + "═" * 104)
    log("[J] 判据汇总（不改判据；如实记录）")
    hr("═")
    j1 = d_first and PRED_WRITTEN
    log(f"    判据1 [D] 先行：27 条边接线前不存在 + nnz={NNZ_R:,} ⇒ {'✓' if d_first else '✗'}；"
        f"预测矩阵 {len(PRED)} 格先行写入 ⇒ {'✓' if j1 else '✗'}")

    def lvl_mism(lv):
        return {c["tag"]: scan[(lv, c["tag"])]["mism"] for c in CASES}

    m0, m05, m10 = lvl_mism(1), lvl_mism(2), lvl_mism(3)
    j2 = all(not v for v in m0.values())
    j3 = all(not v for v in m05.values())
    j4 = all(not v for v in m10.values())
    log(f"    判据2 amp=0 三组与 P54/P60 一致："
        + "  ".join(f"{k} {'✓' if not v else '✗ ' + str(v)}" for k, v in m0.items())
        + f"  ⇒ {'✓' if j2 else '✗'}")
    log(f"      1:2 谐波说明：F_1 双连续腿 v_ss={rec_ss(2 * W_CONT):.6f} 周期 "
        f"{rec_period(2 * W_CONT)}——P54/P58/P60 同口径，ON/OFF 判定不受影响")
    log(f"    判据3 amp=0.05 三组全对："
        + "  ".join(f"{k} {'✓' if not v else '✗ ' + str(v)}" for k, v in m05.items())
        + f"  ⇒ {'✓' if j3 else '✗'}"
        + f"（P60 同档 T2 {'✗' if True else ''} 因前提 0.021 余量被破；本配置 w_B 余量 "
          f"{1.0 - rec_ss(GIVEN_WB):.6f}）")
    log(f"    判据4 amp=0.1 三组全对（核心）："
        + "  ".join(f"{k} {'✓' if not v else '✗ ' + str(v)}" for k, v in m10.items())
        + f"  ⇒ {'✓' if j4 else '✗'}")

    # 判据5：T2 门槛分析
    t2_01 = scan[(3, "T2")]
    t2_05 = scan[(2, "T2")]
    r_peak_01 = t2_01["det"]["R"]["peak"]
    r_peak_05 = t2_05["det"]["R"]["peak"]
    npg = 0
    ncell = 0
    for lv in (1, 2, 3):
        for c in CASES:
            ncell += len(keys)
            npg += len(scan[(lv, c["tag"])]["mism"])
    t2_bad_cells = len(t2_01["mism"])
    j5 = True
    log(f"    判据5 T2 门槛分析（不调参）：w_B={GIVEN_WB:.6f} 距 w_safe(0.1)="
        f"{w_safe(0.1):.6f} 差 {w_safe(0.1) - GIVEN_WB:+.6f} ⇒ 贴着边界")
    log(f"      R（P1）静默峰值实测：amp=0.05 → {r_peak_05:.6f}（离阈 {1.0 - r_peak_05:.6f}）  "
        f"amp=0.1 → {r_peak_01:.6f}（离阈 {1.0 - r_peak_01:.6f}）")
    log(f"      amp=0.1 档 T2：失真格 {t2_bad_cells}/7 {t2_01['mism']}；全表失真格 {npg}/{ncell}")
    log(f"      概率：单发命中 {1 - (1 - p_noise) ** 150:.4f}（150 拍）/{1 - (1 - p_noise) ** 100:.4f}"
        f"（晚窗 100 拍）；单发不足以越阈（余 0.000833），需相邻双中 ⇒ "
        f"解析 {1 - (1 - p_noise ** 2) ** 99:.4f}，蒙特卡洛 {pB[0.1]:.4f}")
    log(f"      结论：{'实测未失真（贴边但守住）' if not t2_01['mism'] else '实测偶发失真，如实报'}"
        f"；若要稳过 0.1 需 w_B ≤ {w_safe(0.1) - 0.0005:.4f}（本配置 {GIVEN_WB:.6f}）或更强训练")

    blank_ok_all = all(blanks[lv]["pipe_fires"] == 0 and blanks[lv]["resid"] == 0
                       for lv in blanks)
    j6 = integ_all and blank_ok_all
    log(f"    判据6 nnz 自检 / 回读 / 空白：nnz 期望 {NNZ_PIPE:,}；12 次接线（3 档×4 组）全部 "
        f"{'✓' if integ_all else '✗'}；空白三档 流水线 0 发且残余 0："
        f"{'✓' if blank_ok_all else '✗'} ⇒ {'✓' if j6 else '✗'}")

    log("")
    log("    三档全表（7 读出 + 5 逻辑节点；██=末窗 ON；括号后为 [J] 判定）")
    hdr = f"      {'档':<5s}{'amp':>5s}{'组':<4s}" + "".join(f"{nm:>7s}" for nm in NAMES)
    log(hdr)
    for lv in sorted({k[0] for k in scan}):
        for c in CASES:
            s = scan[(lv, c["tag"])]
            cells = "".join(f"{('█' if s['m'][nm] else '·'):>7s}" for nm in NAMES)
            log(f"      #{lv:<4d}{s['amp']:>5g}{c['tag']:<4s}{cells}"
                f"   {'✓' if not s['mism'] else '✗'}")
    log("")
    log("    附：三档各组的全脑放电 / 链外残余")
    for lv in sorted({k[0] for k in scan}):
        cells = "  ".join(f"{c['tag']} {scan[(lv, c['tag'])]['total']:,}" for c in CASES)
        log(f"      档#{lv} amp={scan[(lv, 'T1')]['amp']:g}：空白 {blanks[lv]['total']:,}  "
            f"链外残余 {blanks[lv]['resid']:,}   {cells}")

    # 边界
    boundary, boundary_cells = None, []
    for lv, (amp, _hz, _) in enumerate(TEST_LEVELS, 1):
        ok_all = all(not scan[(lv, c["tag"])]["mism"] for c in CASES)
        if ok_all:
            boundary = amp
        else:
            boundary_cells.append((amp, {c["tag"]: scan[(lv, c["tag"])]["mism"] for c in CASES}))
            break

    # ─────────────────────────────── [K] 结论 / 失败分层
    fails = [k for k, v in (("判据1", j1), ("判据2", j2), ("判据3", j3),
                            ("判据4", j4), ("判据6", j6)) if not v]
    log("\n" + "═" * 104)
    log(f"[K] {'失败分层诊断' if fails else '结论'}   流水线边界 = amp {boundary:g}"
        if boundary is not None else "[K] 边界未确定")
    hr("═")
    if not fails:
        log(f"    全部硬判据通过：前提换 P56 终值（w_B={GIVEN_WB:.6f}，电压余量 "
            f"{1.0 - rec_ss(GIVEN_WB):.6f}）+ F 层沿用 P60 否决腿 ⇒ 三档 0/0.05/0.1 的 9 组"
            "逐值等于 P54 参考，流水线边界从 P60 的 0.05 抬到 0.1。")
    else:
        log(f"    未通过：{fails}（不扫参，按分层列出）")
    if boundary_cells:
        for amp, dd in boundary_cells:
            log(f"    首次失真档 amp={amp:g}：{ {k: v for k, v in dd.items() if v} }")
    log("    F 层与 XOR 腿末窗（档#3 amp=0.1）：")
    log(f"      {'节点':<6s}{'T1':>20s}{'T2':>20s}{'T3':>20s}")
    for nm in ("b1", "b2", "X1", "b3", "S_R", "R", "M12", "F_1", "F_all", "F_2"):
        cells = ""
        for c in CASES:
            s = scan[(3, c["tag"])]
            dd = s["det"][nm]
            cells += f"{('ON ' if s['m'][nm] else 'OFF')} {dd['late']:>3d}/{dd['peak']:.3f}".rjust(20)
        log(f"      {nm:<6s}{cells}")
    log("    分层判读：")
    log("      · 前提层（唯一改动）→ 看 P1/T2：w_B 余量 0.000833 是唯一可能的失真源；"
        "失真只出现在 T2 的 P1 及其下游（M12/F_all）")
    log("      · F 层（P60 未动）→ 若 T3@0.1 仍 ✓ 且静默峰值余量 ≥0.09，则 F 层在 0.1 依然守住")
    log("      · 时序 → 若 T1 的 D 末窗间隔 >10 或 b3/X1 late 有空洞，属否决晚到，非阈值问题")
    if ncell:
        log(f"    实测失真统计：全表 {npg}/{ncell} 格；0.1 档 T2 {t2_bad_cells}/7 格")
    log("")
    log("完成。")
    return all([j1, j2, j3, j4, j6])


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 2)
