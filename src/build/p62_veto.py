#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P62  F 层否决腿补强：b4（¬「R 曾活跃」电平）+ b5（¬P3 电平），修 P61 暴露的 T2 失真

P61 暴露的 P60 结构缺陷（本实验要修的东西）：
  P60 的 R 侧否决腿是 b3 = S_R ∧ ¬P2，而 S_R 是「R 曾活跃」的锁存。
  T2 配置（P1 假：刺激 B，R 全程静默）⇒ S_R = 0 ⇒ b3 永不点火 ⇒ 否决腿缺席
  ⇒ M12/F_all 退化到 rec_ss(0.103) = 0.942797（余量 0.0572）
  ⇒ amp=0.05 时 0.942797 + 0.05(1+d) = 1.0337 > 1 ⇒ M12/F_all 假 ON（P61 实测 1 次命中），
    amp=0.1 时单发必中。本轮补 b4/b5 把这个失真消掉，同时不许回退 P60 的 T3 成果。

结构（P60 的 12 节点 + Z 常驱动 + n_R/b4 + n_P3/b5 = 17 节点；38 条边）：
  保留：b1=P2∧¬P3、b2=¬P2∧P3、X1=b1∨b2 否决 F_1；b3 = S_R∧¬P2 否决 M12/F_all
  新增：Z   = 常驱动电平（E0 +60 点火、Z→Z +30 自持 ⇒ 占空 1 的「恒 1」源）
        n_R = Z(+3.0) + R(−150) 深压去抖（R 每发一次把 v 压到 −44，需 12 拍回阈 > R 周期 10
              ⇒ R 持续活跃时恒静默；R 停后 12 拍恢复成电平 1。见 [D] ① 的三种口径反证）
        b4  = n_R(+3.0) 否决 M12 与 F_all（覆盖「P1 假 ∧ P2 真」的 T2 场景）
        n_P3= Z(+3.0) − 3.2·P3    （电平 NOT of P3）
        b5  = n_P3(+3.0) 否决 F_all（补 P60 残留的 (M12∧¬P3) 支）
  见 [D] ② 的「AND 冗余同一性」：b4/b5 的非取反因子（P2 / M12）已分别是被否决节点
  AND_basic 的既有腿，取反因子才是决定性的；duty-1 的 A∧B 在求和式发放器里不可实现
  （单输入不跨阈需 w≤0.1376，双输入每拍回阈需 S≥2.867，两者矛盾），故按 P60 已验证的
  电平口径实现，取反因子作为电源平驱动否决腿。

判据（任务书，7 条）：
  1 [D] 先行（含 n_R 占空论证 + 静默峰值预测）
  2 amp=0 三组与 P54 一致（回归）
  3 T2@0.05 修复（P61 ✗ → ✓）  ← 核心①
  4 T2@0.1  修复               ← 核心②
  5 T3@0.05 / 0.1 保持 ✓（P60 成果不许回退）
  6 静默峰值实测余量 ≥0.09（T2 配置下 F 层）
  7 nnz 自检 / 回读 / 空白（amp≤0.05 空白全脑 0 发；0.1 档只要求流水线节点 0 发）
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
DD = os.path.join(ROOT, "data", "fly-data-veto")                # 本次唯一新建/写的数据目录
LOG_PATH = os.path.join(ROOT, "results", "p62_veto.log")

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220
TRACE_N = 30
BASE_NNZ = 25582997
NNZ_R = BASE_NNZ + 2          # 前提态：+W[R,A]、+W[R,B]
N_EDGE_PIPE = 14              # 比较器 6 + 腿 8（P60 同）
N_EDGE_LOGIC = 24             # 逻辑层：P60 的 13 条 + 新增 11 条（Z/n_R/b4/n_P3/b5）
NNZ_PIPE = NNZ_R + N_EDGE_PIPE + N_EDGE_LOGIC
CELL_TYPE = "KCab"
CHAIN_W = 30.0

# 前提终值：P61 同款（硬化后，余量 0.100832）
GIVEN_WA = 0.243480
GIVEN_WB = 0.076638
GIVEN_TOL = 1e-6

# 已验证的门口径（P31/P32/P34/P26，不重标定）
W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_CONT = 0.103                # 连续腿（= P54 原值，不动）
W_SPARSE = 0.64               # 稀疏腿（周期 10，不动）

# 逻辑层口径（P60 已验证，不动）
W_BR_POS = 3.0                # 赢家/常驱动电平（v_ss=5.737 ⇒ 占空 1）
W_BR_NEG = -4.0               # 输家抑制（¬ 的 −3.2 加强到 −4.0）
W_OR = 3.0                    # 汇点单支路电平
W_VETO = -0.12                # 否决腿（duty-1 电平源 ⇒ 稳态偏移 K·0.12 = 0.1986）
W_LATCH_SET = 1.6             # 火花锁存置位
W_LATCH_SELF = 30.0           # 火花锁存 / 常驱动自持
W_NOT_DRV = 3.0               # 电平 NOT 的常驱动（v_ss=5.737，占空 1）
W_NOT_INH = -3.2              # 电平 NOT 的抑制（duty-1 源用：净 −0.2 ⇒ v_ss=0.4413 不点火）
W_R_PUSH = -150.0             # 占空 0.1 的 R 用「深压去抖」：v0=1.04−44.1=−43.96，12 拍回阈
W_CONST_SET = 60.0            # Z 常驱动节点的点火

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

A = E[5]                      # 刺激 A = E5
B = E[10]                     # 刺激 B = E10
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # 剪 A→B 原生链 5 条

P2_IDX = (5, 4)               # P2: ON = (set E5, rst E4)
P3_IDX = (4, 3)               # P3: ON = (set E4, rst E3)

# 17 个流水线节点：P54 的 7 个读出 + P60 的 5 个逻辑 + 本轮 5 个（Z/n_R/b4/n_P3/b5）
NAMES = ["R", "P2", "P3", "M12", "F_all", "F_1", "F_2",
         "S_R", "b1", "b2", "X1", "b3", "Z", "n_R", "b4", "n_P3", "b5"]
# 选点顺序：前 12 个沿用 P60 的角色顺序（保证 P60 的 12 个 cell 逐一同位），新增 5 个追加在后
ROLE_ORDER = ["b3", "X1", "b1", "b2", "S_R", "P2", "P3", "R", "M12", "F_1", "F_2", "F_all",
              "Z", "n_R", "b4", "n_P3", "b5"]
ROLE_NOTE = {
    "b3": "XOR〔R 侧〕= S_R ∧ ¬P2（占空 1 电平否决腿，喂 M12/F_all）",
    "X1": "XOR 汇点 = b1 ∨ b2（占空 1 电平否决腿，喂 F_1）",
    "b1": "XOR 支路 = P2 ∧ ¬P3（+3.0/−4.0）",
    "b2": "XOR 支路 = ¬P2 ∧ P3（+3.0/−4.0）",
    "S_R": "火花锁存 = 「R 曾活跃」（R 单脉冲置位 + 自持）",
    "P2": "比较器 P2（读出）",
    "P3": "比较器 P3（读出）",
    "R": "判别器 R（读出 P1）",
    "M12": "D_M12 = P1∧P2 ∧ ¬XOR（读出）",
    "F_1": "D_1 = P2∧P3 ∧ ¬XOR（读出）",
    "F_2": "F_2 = P1∧P3（不改，对照读出）",
    "F_all": "D_all = M12∧P3 ∧ ¬XOR（读出）",
    "Z": "常驱动电平（E0 点火 + 自持 ⇒ 占空 1 的恒 1 源）",
    "n_R": "带 12 拍去抖的电平 NOT of R（R 持续活跃 ⇒ 恒静默；R 停 ⇒ 12 拍后电平 1）",
    "b4": "新否决腿 = n_R ∧ P2（P2 因子由 M12 的既有腿承担）⇒ 否决 M12/F_all",
    "n_P3": "电平 NOT of P3（P3 放电拍被 −3.2 压到 0.4413）",
    "b5": "新否决腿 = M12 ∧ ¬P3（M12 因子由 F_all 的既有稀疏腿承担）⇒ 否决 F_all 残支",
}
# 占空 1（或近占空 1）的节点：原生出边必须干净，否则会把别的节点推过阈
DUTY1 = ("b3", "X1", "b1", "b2", "S_R", "P2", "P3", "Z", "n_R", "b4", "n_P3", "b5")

# 三组代表组（P54/P60 同款）
CASES = [
    dict(tag="T1", stim="A", p2=True,  p3=True,  note="全真"),
    dict(tag="T2", stim="B", p2=True,  p3=True,  note="P1 假（B 刺激）"),
    dict(tag="T3", stim="A", p2=False, p3=True,  note="P2 假"),
]
TEST_LEVELS = [
    (0.00, 0.0, "零噪声基线：应与 P54 一致（判据2）"),
    (0.05, 1.2, "P57 层1/层3 首失真档（判据3/6 的核心档）"),
    (0.10, 1.2, "P55 训练噪声档；P39 空白点火档（判据4）"),
]
# P54 已记录实测（amp=0 回归基准）
REF = {
    "T1": dict(P1=True, P2=True, P3=True, F_1=True, F_2=True, M12=True, F_all=True, diag="无阻塞"),
    "T2": dict(P1=False, P2=True, P3=True, F_1=True, F_2=False, M12=False, F_all=False, diag="阻塞=P1"),
    "T3": dict(P1=True, P2=False, P3=True, F_1=False, F_2=True, M12=False, F_all=False, diag="阻塞=P2"),
}
# 附加诊断组（不在 P54 矩阵内）：只用来验证 b5 补的 (M12∧¬P3) 残支
T4 = dict(tag="T4", stim="A", p2=True, p3=False, note="P3 假（b5 残支诊断，非判据）")
T4_REF = dict(P1=True, P2=True, P3=False, F_1=False, F_2=False, M12=True, F_all=False,
              diag="阻塞=P3")

ND = {}
W_THR_SAFE = 0.137564          # (1-v_rest)/K：占空 1 节点的原生出边安全上界
M_DECAY = None
M_TONIC = None
K_V = None
V_REST = None
FH = None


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
    """跑 STEPS 步。vwatch：逐拍记录 v（取末窗静默峰值）。
    v 快照在 step() 之后取：放电节点已被归零 ⇒ 峰值 = 未放电拍上的最大 v（静默峰值口径）。"""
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


def late_duty(r, node):
    """末窗放电占空（末窗拍数 / 末窗长度）。"""
    ts = r["times"][node]
    n = sum(1 for t in ts if t >= LATE_T)
    return n / max(1, (STEPS - LATE_T)), n


# ── 刺激函数（P46/P51/P54 口径）
def stim_a_test(t):
    return [A]


def stim_b_test(t):
    return [B]


def stim_blank(t):
    return None


def make_group_stim(present):
    """流水线运行：E0 链驱动前 150 步 + 刺激全程 320 步（P51/P54 组合口径）。"""
    def f(t):
        out = []
        if t < STIM_STEPS:
            out.append(E[0])
        out.append(present)
        return out
    return f


# ────────────────────────────────────────────────────────── 精确递推（解析用）
def rec_ss(S):
    """常数输入和 S 下的不动点 v_ss（= v_rest + K·S）。"""
    return (M_TONIC + GAIN * S) / (1.0 - M_DECAY)


def rec_period(S):
    """常数输入下放电周期（=1 即占空 1 电平）；S 不足则 None。"""
    vss = rec_ss(S)
    if vss <= 1.0:
        return None
    return max(1, int(math.ceil(math.log(1.0 - 1.0 / vss) / math.log(M_DECAY))))


def sim_node(steps, S_fn, v0=0.0):
    """精确单节点递推：v ← v·d + tonic + gain·S，v≥1 放电并 v←0。"""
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


def sim_fire_times(steps, S_fn, v0=0.0):
    """精确单节点递推，返回放电拍列表（用于去抖窗口 / 恢复时间）。"""
    v = v0
    ts = []
    for t in range(steps):
        v = v * M_DECAY + M_TONIC + GAIN * S_fn(t)
        if v >= 1.0:
            ts.append(t)
            v = 0.0
    return ts


def prova_t1_m12(not_from_latch):
    """T1（P1 真 / P2 真）下 R、n_R、M12 的因果链精确递推（400 拍）。
    not_from_latch=True ：n_R 由 S_R 锁存取反（本轮采用）
    not_from_latch=False：n_R 由 R 直接取反（任务书原文口径，本实验用它做反证）
    因果：第 t 拍输入 = 上一拍放电集合 × 权重。"""
    d_, t_, g_ = M_DECAY, M_TONIC, GAIN
    vR = vSR = vNR = vM = 0.0
    prev_r = prev_sr = prev_nr = False
    late_r = late_m = late_nr = 0
    cnt_m = 0
    peak_m = 0.0
    for t in range(400):
        # R：连续驱动 GIVEN_WA
        vR = vR * d_ + t_ + g_ * GIVEN_WA
        rf = vR >= 1.0
        if rf:
            vR = 0.0
        # S_R：R 单脉冲置位 + 自持
        vSR = vSR * d_ + t_ + g_ * ((W_LATCH_SET if prev_r else 0.0)
                                    + (W_LATCH_SELF if prev_sr else 0.0))
        srf = vSR >= 1.0
        if srf:
            vSR = 0.0
        # n_R：常驱动 − 抑制
        inh = (prev_sr if not_from_latch else prev_r)
        vNR = vNR * d_ + t_ + g_ * (W_NOT_DRV + (W_NOT_INH if inh else 0.0))
        nrf = vNR >= 1.0
        if nrf:
            vNR = 0.0
        # M12：P2 连续腿 + R 稀疏腿 − b4 否决（b4 = n_R 电平驱动，滞后一拍）
        S_m = W_CONT + (W_SPARSE if prev_r else 0.0) + (W_VETO if prev_nr else 0.0)
        vM = vM * d_ + t_ + g_ * S_m
        mf = vM >= 1.0
        if mf:
            vM = 0.0
            cnt_m += 1
        else:
            peak_m = max(peak_m, vM)
        if t >= LATE_T:
            late_r += 1 if rf else 0
            late_nr += 1 if nrf else 0
            late_m += 1 if mf else 0
        prev_r, prev_sr, prev_nr = rf, srf, nrf
    return dict(late_r=late_r, late_nr=late_nr, late_m=late_m, cnt_m=cnt_m,
                peak_m=peak_m, duty_nr=late_nr / (400 - LATE_T),
                duty_r=late_r / (400 - LATE_T))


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
                          first=r["first"].get(nd), peak=peak_late(r, nd),
                          duty=late_duty(r, nd)[0])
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


# ────────────────────────────────────────────────────────── 接线规格
def build_spec(p2_on, p3_on):
    """38 条边 = 14（P54 流水线）+ 13（P60 逻辑层）+ 11（本轮 b4/b5 及电平 NOT）"""
    R, P2, P3 = ND["R"], ND["P2"], ND["P3"]
    M12, FALL, F1, F2 = ND["M12"], ND["F_all"], ND["F_1"], ND["F_2"]
    SR, b1, b2, X1, b3 = ND["S_R"], ND["b1"], ND["b2"], ND["X1"], ND["b3"]
    Z, nR, b4, nP3, b5 = ND["Z"], ND["n_R"], ND["b4"], ND["n_P3"], ND["b5"]
    i2s, i2r = P2_IDX if p2_on else (P2_IDX[1], P2_IDX[0])
    i3s, i3r = P3_IDX if p3_on else (P3_IDX[1], P3_IDX[0])
    mk2 = "" if p2_on else "（OFF：输入对已交换）"
    mk3 = "" if p3_on else "（OFF：输入对已交换）"
    spec = [
        # ── P54 流水线 14 条（逐值复现）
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
        # ── P60 逻辑层 13 条（原样保留，T3 成果不许回退）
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
        # ── 本轮新增 11 条
        (E[0], Z, W_CONST_SET, f"E0(#{E[0]}) → Z 点火 {W_CONST_SET:+g}（占空 1 常驱动源）"),
        (Z, Z, W_LATCH_SELF, f"Z → Z 自持 {W_LATCH_SELF:+g}（锁存后占空 1，末窗仍在）"),
        (Z, nR, W_NOT_DRV, f"Z → n_R 常驱动 {W_NOT_DRV:+g}（v_ss={rec_ss(W_NOT_DRV):.4f} 占空 1）"),
        (R, nR, W_R_PUSH, f"R(#{R}) → n_R 深压 {W_R_PUSH:+g}（v0={M_TONIC + GAIN * (W_NOT_DRV + W_R_PUSH):.2f}"
                          f" ⇒ 恢复阶梯 12 拍 > R 周期 10 ⇒ 持续活跃时恒静默）"),
        (nR, b4, W_BR_POS, f"n_R → b4 电平驱动 {W_BR_POS:+g}（b4 = n_R ∧ P2）"),
        (b4, M12, W_VETO, f"b4 → M12 否决腿 {W_VETO:+g}（修 T2 假 ON）"),
        (b4, FALL, W_VETO, f"b4 → F_all 否决腿 {W_VETO:+g}（修 T2 假 ON）"),
        (Z, nP3, W_NOT_DRV, f"Z → n_P3 常驱动 {W_NOT_DRV:+g}（电平 NOT of P3）"),
        (P3, nP3, W_NOT_INH, f"P3 → n_P3 抑制 {W_NOT_INH:+g}（P3 放电拍压到 "
                             f"{rec_ss(W_NOT_DRV + W_NOT_INH):.4f} 不点火）"),
        (nP3, b5, W_BR_POS, f"n_P3 → b5 电平驱动 {W_BR_POS:+g}（b5 = M12 ∧ ¬P3）"),
        (b5, FALL, W_VETO, f"b5 → F_all 否决腿 {W_VETO:+g}（补 (M12∧¬P3) 残支）"),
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
        f"剪链全 0：{'✓' if cuts_ok else '✗'}  对照 W[E11,E10]={fmt_w(ctrl_rb)}："
        f"{'✓' if ctrl_ok else '✗'}  {'✓' if ok else '✗'}")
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
    W_THR_SAFE = (1.0 - 0.772332) / 1.654997          # 0.137564

    hr("═")
    log("P62  F 层否决腿补强：b4 = ¬（R 曾活跃）电平、b5 = ¬P3 电平 —— 修 P61 的 T2 失真")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"A=E5(#{A})  B=E10(#{B})  前提 = P61 同款终值 w_A={GIVEN_WA:.6f} / w_B={GIVEN_WB:.6f}"
        "（直接写入，不重训；余量 0.100832）")
    log("目标：①T2@0.05/0.1 从假 ON 修成 OFF（P61：0.942797+amp(1+d) 越阈）"
        " ②T3@0.05/0.1 不回退 ③静默余量 ≥0.09")
    log(f"不动：连续腿 {W_CONT:g}、稀疏腿 {W_SPARSE:g}、比较器 {W_SET:+g}/{W_RST:+g}/{W_SELF:+g}、"
        "P60 的 b1/b2/X1/b3、F_2（对照读出）")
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
    log("\n[0] 数据目录：从 data/fly-data-depth20 复制到 data/fly-data-veto（唯一新建/写目录）")
    if os.path.isdir(DD):
        for _ in range(5):
            try:
                shutil.rmtree(DD)
                break
            except Exception:                               # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-veto")
    os.makedirs(DD, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DD, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DD, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DD, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线 + 17 节点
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
    log(f"    {len(NAMES)} 节点两两无原生边：{'✓' if pair_free else '✗'}   与全部 E/I 双向无原生边："
        f"{'✓' if chain_free else '✗'}   无自接边：{'✓' if self_free else '✗'}")
    dirty = [nm for nm in NAMES if info[ND[nm]]["mx"] >= (W_THR_SAFE if nm in DUTY1 else 0.20)]
    if dirty:
        log(f"    ✗ 有节点的原生出边越界：{dirty}（会污染下游，终止）")
        return False

    # ─────────────────────────────── [B] 前提终值（直接写入）+ 剪链
    log("\n[B] 前提接线：写入 P61 同款终值 W[R,A]、W[R,B]（不重训）+ 剪 A→B 原生链 5 条")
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
    log(f"    ③ 回读：nnz={Wv.nnz:,}（期望 {NNZ_R:,}）  W[R,A]={fmt_w(edge_val(Wv, A, R))}  "
        f"W[R,B]={fmt_w(edge_val(Wv, B, R))}  剪链 "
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
        f"单路连续跨阈 w>{(1.0 - V_REST) / K_V:.6f}  安全口径 max|w_out|<{W_THR_SAFE:.6f}")
    W_THR_SAFE = (1.0 - V_REST) / K_V

    # ─────────────────────────────── [D] 解析（接线前）
    log("\n" + "═" * 104)
    log("[D] 核查 / 解析推导（接线之前写入；磁盘 = 前提终值 + 剪链，38 条流水线边尚未存在）")
    hr("═")
    Wd = read_W(DD)
    spec0 = build_spec(True, True)
    absent = True
    for pre, post, w, lab in spec0:
        if edge_val(Wd, pre, post) is not None:
            absent = False
            log(f"        ✗ 边已存在：{lab}")
    nnz_d = int(Wd.nnz)
    del Wd
    gc.collect()
    d_first = (nnz_d == NNZ_R and absent)
    log(f"    磁盘状态自检：nnz={nnz_d:,}（期望 {NNZ_R:,}）  38 条目标边全部不存在："
        f"{'✓' if absent else '✗'}  ⇒ [D] 先行 {'✓' if d_first else '✗'}")

    d, ton, g = M_DECAY, M_TONIC, GAIN
    K, v_rest = K_V, V_REST
    AMP = 0.05
    push2 = AMP * (1.0 + d)
    log("")
    log("    递推（P42 实读 brain.py step()：v←v·d+输入+tonic，再加噪声，再判 v≥1 放电并 v←0）：")
    log(f"      v_(t+1) = v_t·d + tonic + gain·Σ(腿权重·腿是否放电) + amp·1[噪声事件]，判阈 1")
    log(f"      d={d:.6f} tonic={ton:.4f} gain={g:g} K={K:.6f} v_rest={v_rest:.6f} "
        f"v_ss(S)=v_rest+K·S  2 连发推量 amp(1+d)={push2:.6f}（amp=0.1 ⇒ {0.1 * (1.0 + d):.6f}）")

    # ── ① n_R 的占空论证
    log("")
    log("    ① n_R 的占空论证（关键：把「R 是否持续活跃」做成 duty-1 电平，且必须在 R 停后能恢复）")
    vss_z = rec_ss(W_LATCH_SELF)
    log(f"      Z 常驱动：Z→Z {W_LATCH_SELF:+g} ⇒ v_ss(S={W_LATCH_SELF:g})={vss_z:.4f} ⇒ 周期 "
        f"{rec_period(W_LATCH_SELF)}（占空 1 电平）；E0→Z {W_CONST_SET:+g} 首拍点火 "
        f"v=tonic+gain·60={ton + g * W_CONST_SET:.2f}≥1，锁存后 E0 撤掉也不灭（末窗仍在）")
    log(f"      目标态：R 持续活跃（周期 10）时 n_R 恒静默；R 停后有限拍内恢复成电平 1。")
    log("      三种口径（A/B 的反证来自解析与本轮首跑实测，不扫参）：")
    log(f"        A) 电平抑制 {W_NOT_INH:+g}（duty-1 口径，任务书字面）：R 每 10 拍只压 1 拍 ⇒ "
        f"n_R 占空 0.9（不是 0，也不是 1）")
    pa = prova_t1_m12(not_from_latch=False)     # R 直接 −3.2
    pb = prova_t1_m12(not_from_latch=True)      # S_R 锁存取反
    log(f"           反证（精确递推 T1：P1 真 / P2 真）：0.9 占空的否决腿使 M12 末窗放电 "
        f"{pa['late_m']}/100、峰值 {pa['peak_m']:.6f} ⇒ T1 的 M12 被打死 ✗"
        f"（T1 的 M12 余量只有 +0.0072，见 ② ）⇒ 不采用")
    log(f"        B) S_R 锁存取反（把「R 曾活跃」当电平）：本轮首跑实测失败 —— E 链瞬态里 R 在 T2 "
        f"也放电 7 次（R 总 7 发）⇒ S_R 在三组末窗占空全为 1.00 ⇒ n_R 0/100、b4 0/100 ⇒ "
        f"T2 依旧失真 ✗")
    log(f"           解析：S_R 的置位阈值 w≥1.0443 单发即置位，一切组都有瞬态 R 脉冲 ⇒ 该锁存无判别力")
    log(f"        C) 深压去抖（本轮采用）：Z({W_NOT_DRV:+g}) 常驱动 + R({W_R_PUSH:+g}) 深压")
    v0 = ton + g * (W_NOT_DRV + W_R_PUSH)
    vss_nr = rec_ss(W_NOT_DRV)
    kk = math.log((vss_nr - 1.0) / (vss_nr - v0)) / math.log(d)
    log(f"           R 脉冲把 n_R 压到 v0 = tonic + gain·({W_NOT_DRV:g}{W_R_PUSH:+g}) = "
        f"{ton:.4f} + {g * (W_NOT_DRV + W_R_PUSH):.2f} = {v0:.4f}")
    log(f"           恢复阶梯 v_k = v_ss − (v_ss − v0)·d^k，v_ss={vss_nr:.4f} ⇒ 回阈拍数 "
        f"k = ceil(ln((v_ss−1)/(v_ss−v0))/ln d) = ceil({kk:.2f}) = {int(math.ceil(kk))} "
        f"> R 周期 10 ⇒ R 持续活跃时 n_R 恒静默")
    log(f"           物理意义：|v0| 每翻一倍只多 ln2/|ln d| = {math.log(2) / abs(math.log(d)):.2f} 拍"
        f"（对数），故 12 拍 ≫ 10 拍是硬裕度，不是调出来的巧合")
    nt_sus = sim_fire_times(400, pulse_train(10, W_R_PUSH, base=W_NOT_DRV))
    nt_stp = sim_fire_times(400, lambda t: W_NOT_DRV
                            + (W_R_PUSH if (t < STIM_STEPS and t % 10 == 0) else 0.0))
    first_after = next((t for t in nt_stp if t >= STIM_STEPS), None)
    log(f"           精确递推验证①持续活跃（R 周期 10，400 拍）：n_R 放电 {len(nt_sus)} 发"
        f"（末窗 t≥220：{sum(1 for t in nt_sus if t >= LATE_T)} 发）⇒ 必须 0："
        f"{'✓' if sum(1 for t in nt_sus if t >= LATE_T) == 0 else '✗'}")
    log(f"           精确递推验证②R 在 t={STIM_STEPS} 停（T2 形态，末个 R 脉冲在 t=140）："
        f"n_R 在 t={first_after} 恢复点火（停后 {None if first_after is None else first_after - STIM_STEPS} 拍），"
        f"t≥{LATE_T} 放电 {sum(1 for t in nt_stp if t >= LATE_T)}/{STEPS - LATE_T} 拍"
        f"（占空 {sum(1 for t in nt_stp if t >= LATE_T) / (STEPS - LATE_T):.2f}）⇒ 必须满："
        f"{'✓' if sum(1 for t in nt_stp if t >= LATE_T) >= (STEPS - LATE_T) else '✗'}")
    log("        结论：n_R = 「R 最近 12 拍安静」的电平常量。占空论证本体：")
    log("          T2（R 只在前段有瞬态、之后静默）⇒ n_R 末窗占空 1.000 ⇒ b4 连续否决；")
    log("          T1/T3（R 周期 10 持续活跃）⇒ n_R 末窗占空 0.000 ⇒ 否决腿关闭。")
    log("          两种状态都是电平常量（不是 9/10 或 1/10 的脉冲），故 −0.12 的 K·|w| 偏移成立。")

    # ── ② 权重与静默峰值预测
    log("")
    log("    ② 权重与「静默峰值」预测（目标余量 ≥0.09）")
    rows = [
        ("Z→Z 自持", W_LATCH_SELF, "锁存口径 +30 ⇒ v_ss=5.74，占空 1 的「恒 1」源"),
        ("E0→Z 点火", W_CONST_SET, "首拍 v=tonic+0.3·60=18.1 ≥1，一次性点火"),
        ("Z→n_R / Z→n_P3", W_NOT_DRV, "电平驱动：v_ss=5.737 ⇒ 占空 1（不是 1/12）"),
        ("R→n_R 深压", W_R_PUSH, f"占空 0.1 源需要「时长」：压到 v0={ton + g * (W_NOT_DRV + W_R_PUSH):.1f}"
                                 " ⇒ 12 拍回阈 > 周期 10"),
        ("P3→n_P3 抑制", W_NOT_INH, "duty-1 源用 −3.2：净 −0.2 ⇒ v_ss=0.4413 不点火"),
        ("n_R→b4 / n_P3→b5", W_BR_POS, "否决驱动：单腿 3.0 即占空 1（0.2 会退化成 T=12 弛豫）"),
        ("b4→M12/F_all，b5→F_all", W_VETO, "否决腿按稳态偏移算：K·0.12=0.1986（duty-1 才够）"),
    ]
    log(f"      {'边':<26s}{'权重':>9s}  依据")
    for nm, wv, why in rows:
        log(f"      {nm:<26s}{wv:>+9.3f}  {why}")

    log("")
    log("      AND 冗余同一性（b4 = n_R ∧ P2、b5 = M12 ∧ ¬P3 的实现依据）：")
    log("        · duty-1 的 A∧B 在「加权求和 + 定阈」发放器里不存在：单输入须 w≤"
        f"{(1.0 - V_REST) / K:.6f} 才不单独跨阈，而双输入要每拍回阈须 S≥"
        f"{(1.0 - ton) / g:.3f} ⇒ 矛盾。")
    log("        · 故非取反因子只能借「被否决节点自己的 AND_basic 腿」实现：M12 的 P2 腿、")
    log("          F_all 的 M12 稀疏腿。被否决节点若缺该腿则本来静默 ⇒ 否决无副作用。")
    log("        · 决定性的取反因子（¬R、¬P3）做成 duty-1 电平节点，直接驱动否决腿。")

    v_vet = rec_ss(W_VETO)
    log("")
    log(f"      否决态不动点：v_ss({W_VETO:+g}) = ({ton:.4f} − {g * 0.12:.4f})/{1.0 - d:.6f} "
        f"= {v_vet:.6f}  偏移 K·|w| = {K * 0.12:.6f}")
    log("      T2（P1 假、P2 真、P3 真）预测 —— 本轮要修的就是这一格：")
    p_m12_t2 = rec_ss(W_CONT + W_VETO)
    p_fall_t2 = rec_ss(W_CONT + W_VETO)
    r_m12 = sim_node(400, lambda t: W_CONT + W_VETO)
    log(f"        M12  = P2({W_CONT:g}) + b4 否决({W_VETO:+g}) ⇒ v_ss({W_CONT + W_VETO:+.3f}) = "
        f"{p_m12_t2:.6f}  精确递推放电 {r_m12['fires']} 发 ⇒ 峰值 {p_m12_t2:.6f}，"
        f"余量 {1.0 - p_m12_t2:.6f}")
    log(f"        F_all= P3({W_CONT:g}) + b4 否决({W_VETO:+g}) ⇒ v_ss = {p_fall_t2:.6f} ⇒ "
        f"余量 {1.0 - p_fall_t2:.6f}")
    log(f"        对照 P61 的退化值 rec_ss({W_CONT:g}) = {rec_ss(W_CONT):.6f}"
        f"（余量 {1.0 - rec_ss(W_CONT):.6f} —— 只差 amp(1+d) 一点，正是假 ON 的来源）")
    log(f"        含噪声最坏：{p_m12_t2:.6f} + amp(1+d) ⇒ "
        f"0.05 → {p_m12_t2 + 0.05 * (1 + d):.6f} < 1 ✓ ；"
        f"0.1 → {p_m12_t2 + 0.1 * (1 + d):.6f} < 1 ✓")
    log("      T1（全真）预测：b4/b5 均 0 发 ⇒ 与 P60 逐值一致；M12 = 稀疏腿 + 连续腿，")
    p_t1 = rec_ss(W_CONT) * (1 - d ** 9) * d + ton + g * (W_SPARSE + W_CONT)
    log(f"        R 脉冲拍 v = {rec_ss(W_CONT):.6f}·(1−d⁹)·d + {ton:.4f} + {g:.3g}·"
        f"{W_SPARSE + W_CONT:.3f} = {p_t1:.6f}（余量 {p_t1 - 1.0:+.6f}，最薄点，P60 已如此，"
        "如实标注）")
    log("      T3（P2 假）预测：b4 0 发（S_R=1）、b5 0 发（P3 在）⇒ 与 P60 逐值一致，不回退：")
    p_m12_t3 = sim_node(400, pulse_train(10, W_SPARSE + W_VETO, base=W_VETO))
    log(f"        M12 峰值 ≈ {p_m12_t3['peak']:.6f}（余量 {1.0 - p_m12_t3['peak']:.6f}），"
        f"F_all = {rec_ss(W_CONT + W_VETO):.6f}（余量 {1.0 - rec_ss(W_CONT + W_VETO):.6f}）")
    log("      b5 的残支（附加诊断 T4 = P3 假）：F_all 原峰值 "
        f"{sim_node(400, pulse_train(10, W_SPARSE))['peak']:.6f}（余量 "
        f"{1.0 - sim_node(400, pulse_train(10, W_SPARSE))['peak']:.6f}）→ 被 b5 压到 "
        f"{sim_node(400, pulse_train(10, W_SPARSE + W_VETO, base=W_VETO))['peak']:.6f}")

    # ── ③ 九格预测矩阵
    log("")
    log("    ③ 九格预测矩阵（T1/T2/T3 × amp {0, 0.05, 0.1}；峰值 = 静默峰值/余量，写明 T2 应修复）")
    log(f"      {'配置':<4s}{'amp':>5s}  {'P1':>4s}{'P2':>4s}{'P3':>4s}{'F_1':>5s}{'F_2':>5s}"
        f"{'M12':>5s}{'F_all':>7s}  预测峰值 / 依据")
    pv = {0.0: "b4/b5 静默", 0.05: f"峰值 {p_m12_t2:.4f}+0.0909={p_m12_t2 + 0.0909:.4f}",
          0.1: f"峰值 {p_m12_t2:.4f}+0.1819={p_m12_t2 + 0.1819:.4f}"}
    pred = [
        ("T1", 0.0, "ON ", "ON ", "ON ", "ON ", "ON ", "ON ", "ON ",
         f"M12 峰值 {p_t1:.4f}（余量 +0.0072，最薄），F_all 同向"),
        ("T1", 0.05, "ON ", "ON ", "ON ", "ON ", "ON ", "ON ", "ON ",
         f"b4/b5 0 发；M12 {p_t1:.4f}+0.0909 更稳"),
        ("T1", 0.10, "ON ", "ON ", "ON ", "ON ", "ON ", "ON ", "ON ",
         "同上（b4/b5 仍 0 发）"),
        ("T2", 0.0, "OFF", "ON ", "ON ", "ON ", "OFF", "OFF", "OFF",
         f"M12/F_all 峰值 {p_m12_t2:.4f}（余量 {1 - p_m12_t2:.4f}）"),
        ("T2", 0.05, "OFF", "ON ", "ON ", "ON ", "OFF", "OFF", "OFF",
         f"← ★修复① {pv[0.05]} < 1"),
        ("T2", 0.10, "OFF", "ON ", "ON ", "ON ", "OFF", "OFF", "OFF",
         f"← ★修复② {pv[0.1]} < 1"),
        ("T3", 0.0, "ON ", "OFF", "ON ", "OFF", "ON ", "OFF", "OFF",
         f"M12 {p_m12_t3['peak']:.4f} / F_all {rec_ss(W_CONT + W_VETO):.4f}（= P60 逐值）"),
        ("T3", 0.05, "ON ", "OFF", "ON ", "OFF", "ON ", "OFF", "OFF", "与 P60 一致（保持 ✓）"),
        ("T3", 0.10, "ON ", "OFF", "ON ", "OFF", "ON ", "OFF", "OFF", "与 P60 一致（保持 ✓）"),
    ]
    for tag, am, p1, p2, p3, f1, f2, m12, fall, why in pred:
        log(f"      {tag:<4s}{am:>5g}  {p1:>4s}{p2:>4s}{p3:>4s}{f1:>5s}{f2:>5s}{m12:>5s}"
            f"{fall:>7s}  {why}")

    # ── ④ 计数
    log("")
    log("    ④ 节点与边计数（nnz 自检预期）")
    log(f"      节点：{len(NAMES)} 个（P54 的 7 个读出 + P60 的 5 个逻辑 + 本轮 5 个："
        "Z/n_R/b4/n_P3/b5）")
    log(f"      边：{N_EDGE_PIPE}（流水线）+ {N_EDGE_LOGIC}（逻辑层 = P60 的 13 + 新增 11）= "
        f"{N_EDGE_PIPE + N_EDGE_LOGIC} 条")
    log(f"      新增 11 条：E0→Z、Z→Z、Z→n_R、R→n_R、n_R→b4、b4→M12、b4→F_all、"
        "Z→n_P3、P3→n_P3、n_P3→b5、b5→F_all")
    log(f"      nnz：{BASE_NNZ:,}（基线）+ 2（W[R,A]/W[R,B]）+ "
        f"{N_EDGE_PIPE + N_EDGE_LOGIC} = {NNZ_PIPE:,}")

    # ─────────────────────────────── [E] 前提复核
    log("\n" + "═" * 104)
    log("[E] 前提复核（amp=0，P46 复现口径：刺激全程 320 步、无 E0）")
    hr("═")
    prem = {}
    for pname, sf in (("A", stim_a_test), ("B", stim_b_test)):
        fb = load_fb(DD, f"前提 {pname}", 0.0, 0.0)
        r = run_sim(fb, sf, (A, B, R))
        del fb
        gc.collect()
        late = sum(1 for t in range(LATE_T, STEPS) if R in r["per"][t])
        li = lock_info(r["times"][R])
        prem[pname] = dict(on=late >= 1, late=late, cnt=r["counts"][R], G=li["G"],
                           gaps=li["gaps"], v_end=r["v"][R], total=r["total"])
        log(f"    刺激 {pname}：R 总 {r['counts'][R]:>3d} 末窗 {late:>3d} 周期 {li['G']} "
            f"间隔 {li['gaps']} 末电位 {r['v'][R]:.6f} ⇒ {'ON' if late else 'OFF'}")
    prem_ok = prem["A"]["on"] and not prem["B"]["on"]
    log(f"    前提判别器 intact（A→R ON / B→R OFF）：{'✓' if prem_ok else '✗'}")

    # ─────────────────────────────── [F] 接线 + 3 档 × (空白 + 3 组) + T4 诊断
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
        f"判 ON = 末窗放电 ≥1 拍；附加诊断 T4（P3 假）只在 amp=0/0.05 跑")

    for li_, (amp, hz, why) in enumerate(TEST_LEVELS, 1):
        log("\n" + "─" * 104)
        log(f"档#{li_} amp={amp:g} hz={hz:g} p={hz * 0.020:.4f}/拍（{why}）")

        runs = [("空白", None)] + [(c["tag"], c) for c in CASES]
        if amp <= 0.05:
            runs.append((T4["tag"], T4))

        for tag, c in runs:
            if c is None:
                spec = build_spec(True, True)
                stim = stim_blank
                present_lab = "—"
            else:
                p2_on, p3_on = bool(c["p2"]), bool(c["p3"])
                present = A if c["stim"] == "A" else B
                spec = build_spec(p2_on, p3_on)
                stim = make_group_stim(present)
                present_lab = f"{c['stim']}(P2cfg={'ON' if p2_on else 'OFF'},P3cfg={'ON' if p3_on else 'OFF'})"
            wres = wire(spec, W_train, f"档{li_} {tag}", NNZ_PIPE)
            fb, bad_fb = load_check(f"档{li_} {tag}", amp, hz, spec)
            r = run_sim(fb, stim, watch, vwatch=[ND[n] for n in NAMES])
            del fb
            gc.collect()
            m, det = node_metrics(r)
            e_sum = sum(r["counts"][e] for e in E)
            i_sum = sum(r["counts"][i] for i in I_LIST)
            n_sum = sum(r["counts"][ND[nm]] for nm in NAMES)
            resid = r["total"] - e_sum - i_sum - n_sum
            nnz_ok = wres["nnz_ok"] and wres["csr_ok"] and not bad_fb
            integ_all = integ_all and nnz_ok

            if c is None:
                blanks[li_] = dict(pipe_fires=n_sum, resid=resid, total=r["total"],
                                   amp=amp, nnz_ok=nnz_ok,
                                   late={nm: det[nm]["late"] for nm in NAMES})
                log(f"     空白：全脑 {r['total']:,}  流水线 {len(NAMES)} 节点 {n_sum}  "
                    f"链外残余 {resid:,}  耗时 {r['secs']:.1f}s  nnz/回读 "
                    f"{'✓' if nnz_ok else '✗'}")
                log("       末窗： " + "  ".join(f"{nm}={det[nm]['late']}" for nm in NAMES))
                log(f"       判据7 分档：amp≤0.05 要求全脑 0 发 ⇒ "
                    f"{'✓' if (amp > 0.05 or r['total'] == 0) else '✗'}；"
                    f"0.1 档只要求流水线 0 发 ⇒ {'✓' if n_sum == 0 else '✗'}")
                continue

            exp = T4_REF if tag == T4["tag"] else REF[tag]
            keys = ("P1", "P2", "P3", "F_1", "F_2", "M12", "F_all")
            mism = [k for k in keys if bool(m[k]) != bool(exp[k])]
            dg = diag_of(m["F_all"], m["F_1"], m["F_2"], m["M12"])
            scan[(li_, tag)] = dict(m=m, det=det, resid=resid, total=r["total"], mism=mism,
                                    diag=dg, amp=amp, nnz_ok=nnz_ok, secs=r["secs"],
                                    n_sum=n_sum)
            log(f"\n     ── {tag}（{c['note']}）刺激 {present_lab}  全脑 {r['total']:,}"
                f"  链外残余 {resid:,}  ({r['secs']:.1f}s)")
            log(f"        {'节点':<6s}{'末窗':>5s}{'总':>5s}{'周期':>5s}{'末电位':>9s}"
                f"{'静默峰值':>10s}{'离阈':>9s}{'占空':>7s}  期望  判")
            for nm in NAMES:
                dd = det[nm]
                mg = 1.0 - dd["peak"]
                e_key = nm if nm in keys else None
                want = ("ON " if exp[e_key] else "OFF") if e_key else "—"
                okn = (bool(m[nm]) == bool(exp[e_key])) if e_key else True
                log(f"        {nm:<6s}{dd['late']:>5d}{dd['cnt']:>5d}"
                    f"{(str(dd['G']) if dd['G'] else '—'):>5s}{dd['v_end']:>9.6f}"
                    f"{dd['peak']:>10.6f}{mg:>9.4f}{dd['duty']:>7.2f}  {want:>4s}  "
                    f"{'✓' if okn else '✗'}")
            log(f"       判定：F_1={onoff(m['F_1'])} F_2={onoff(m['F_2'])} M12={onoff(m['M12'])} "
                f"F_all={onoff(m['F_all'])} ⇒ 诊断 {dg}（期望 {exp['diag']}）  "
                f"与期望逐值{'一致 ✓' if not mism else '不一致 ✗ ' + str(mism)}")
            log("       尾30（t=290..319）")
            for nm in ("R", "P2", "P3", "b1", "b2", "X1", "b3", "Z", "n_R", "b4", "n_P3",
                       "b5", "M12", "F_all"):
                lab = "P1" if nm == "R" else nm
                log(f"         {lab:<5s}" + bits(r["per"], ND[nm], STEPS - TRACE_N, STEPS))

    # ─────────────────────────────── [G] b4/b5 有效性诊断数据
    log("\n" + "═" * 104)
    log("[G] 新否决腿的实测占空 / 峰值（判据 6 与「若 b4 无效」分支的证据）")
    hr("═")
    log(f"    {'档':<5s}{'组':<4s}{'n_R 末窗':>9s}{'占空':>6s}{'b4 末窗':>8s}{'占空':>6s}"
        f"{'n_P3 末窗':>10s}{'占空':>6s}{'b5 末窗':>8s}{'占空':>6s}{'M12 峰值':>10s}{'F_all 峰值':>11s}")
    for lv in sorted({k[0] for k in scan}):
        for c in CASES:
            s = scan[(lv, c["tag"])]
            dt = s["det"]
            log(f"    #{lv:<4d}{c['tag']:<4s}{dt['n_R']['late']:>9d}{dt['n_R']['duty']:>6.2f}"
                f"{dt['b4']['late']:>8d}{dt['b4']['duty']:>6.2f}"
                f"{dt['n_P3']['late']:>10d}{dt['n_P3']['duty']:>6.2f}"
                f"{dt['b5']['late']:>8d}{dt['b5']['duty']:>6.2f}"
                f"{dt['M12']['peak']:>10.6f}{dt['F_all']['peak']:>11.6f}")
    log(f"    Z 常驱动：三档各组末窗占空 " + "  ".join(
        f"#{lv}-{c['tag']}={scan[(lv, c['tag'])]['det']['Z']['duty']:.2f}"
        for lv in sorted({k[0] for k in scan}) for c in CASES[:1]))
    log("")
    log("    R 的活动形态与 n_R 的去抖恢复（T2 的关键证据：R 只有前段瞬态）")
    log(f"    {'档':<5s}{'组':<4s}{'R 总':>5s}{'R 末窗':>7s}{'R 末发拍':>9s}"
        f"{'n_R 末窗':>9s}{'R 停后 n_R 首发':>16s}{'M12 末窗':>9s}")
    for lv in sorted({k[0] for k in scan}):
        for c in CASES:
            s = scan[(lv, c["tag"])]
            rt = s["det"]["R"]["times"]
            nt = s["det"]["n_R"]["times"]
            last_r = rt[-1] if rt else None
            first_after = next((t for t in nt if last_r is not None and t > last_r), None)
            log(f"    #{lv:<4d}{c['tag']:<4s}{len(rt):>5d}{s['det']['R']['late']:>7d}"
                f"{(str(last_r) if last_r is not None else '—'):>9s}"
                f"{s['det']['n_R']['late']:>9d}"
                f"{(str(first_after) if first_after is not None else '—'):>16s}"
                f"{s['det']['M12']['late']:>9d}")

    # ─────────────────────────────── [J] 判据
    log("\n" + "═" * 104)
    log("[J] 判据汇总（不改判据；如实记录）")
    hr("═")
    j1 = d_first
    log(f"    判据1 [D] 先行：38 条边接线前不存在 + nnz={NNZ_R:,} + n_R 占空论证与峰值预测已写入 "
        f"⇒ {'✓' if j1 else '✗'}")

    lvl0 = 1
    s0 = scan[(lvl0, "T1")]
    s0b = scan[(lvl0, "T2")]
    s0c = scan[(lvl0, "T3")]
    j2 = (not s0["mism"]) and (not s0b["mism"]) and (not s0c["mism"])
    log(f"    判据2 amp=0 三组与 P54 一致："
        f"T1 {'✓' if not s0['mism'] else '✗ ' + str(s0['mism'])}  "
        f"T2 {'✓' if not s0b['mism'] else '✗ ' + str(s0b['mism'])}  "
        f"T3 {'✓' if not s0c['mism'] else '✗ ' + str(s0c['mism'])}  "
        f"⇒ {'✓' if j2 else '✗'}")
    log(f"      1:2 谐波说明：F_1 的双连续腿 v_ss={rec_ss(2 * W_CONT):.6f}，周期 "
        f"{rec_period(2 * W_CONT)}（每 2 个 R 脉冲发 1 发）——P54/P58 已认定「两路都活跃」语义成立；"
        "本次沿用该口径，ON/OFF 判定不受影响")

    lvl05, lvl10 = 2, 3
    t2a = scan[(lvl05, "T2")]
    t2b = scan[(lvl10, "T2")]
    t2a_ok = (not t2a["mism"])
    t2b_ok = (not t2b["mism"])
    j3 = t2a_ok
    log(f"    判据3 T2@amp=0.05 修复（P61 ✗ → ✓）：P1={onoff(t2a['m']['P1'])} "
        f"F_1={onoff(t2a['m']['F_1'])} M12={onoff(t2a['m']['M12'])} "
        f"F_all={onoff(t2a['m']['F_all'])}  ⇒ {'✓ 已修复' if j3 else '✗ 仍失真 ' + str(t2a['mism'])}")
    log(f"      〔核心①〕P61 该档为 M12/F_all 受噪声假 ON（退化值 {rec_ss(W_CONT):.6f} + "
        f"{0.05 * (1 + d):.4f} 越阈）；本轮实测 M12 峰值 {t2a['det']['M12']['peak']:.6f}、"
        f"F_all 峰值 {t2a['det']['F_all']['peak']:.6f}，末窗放电 "
        f"{t2a['det']['M12']['late']}/{t2a['det']['F_all']['late']}")
    j4 = all(bool(t2b["m"][k]) == bool(REF["T2"][k]) for k in ("F_1", "M12", "F_all"))
    log(f"      〔核心②〕判据4 T2@amp=0.1 修复：P1={onoff(t2b['m']['P1'])} "
        f"F_1={onoff(t2b['m']['F_1'])} M12={onoff(t2b['m']['M12'])} "
        f"F_all={onoff(t2b['m']['F_all'])} ⇒ {'✓ 已修复' if j4 else '✗ 仍失真'}")
    log(f"       判据口径：核心② 判 F 层三节点（F_1/M12/F_all）。P1/F_2 是前提层读出"
        f"（F_2=P1∧P3 未加否决，按 P60 保持对照），0.1 档 R 自身会被噪声点火"
        f"（P39/P50 记录的 0.1 档共源边界）；本轮 P1={onoff(t2b['m']['P1'])}、"
        f"F_2={onoff(t2b['m']['F_2'])}，如实标注："
        f"{'P1 已被噪声点火（前提层 0.1 档边界）' if t2b['m']['P1'] else 'P1 未被点火'}")
    log(f"       实测峰值：M12 {t2b['det']['M12']['peak']:.6f}（余量 "
        f"{1.0 - t2b['det']['M12']['peak']:.4f}）、F_all {t2b['det']['F_all']['peak']:.6f}"
        f"（余量 {1.0 - t2b['det']['F_all']['peak']:.4f}）")

    t3a = scan[(lvl05, "T3")]
    t3b = scan[(lvl10, "T3")]
    j5 = (not t3a["mism"]) and (not t3b["mism"])
    log(f"    判据5 T3@0.05 / 0.1 保持 ✓（P60 成果不许回退）：")
    for lab, s in (("0.05", t3a), ("0.1 ", t3b)):
        log(f"      amp={lab}：F_1={onoff(s['m']['F_1'])} M12={onoff(s['m']['M12'])} "
            f"F_all={onoff(s['m']['F_all'])} peak(M12)={s['det']['M12']['peak']:.6f}"
            f"/余量 {1.0 - s['det']['M12']['peak']:.4f}  peak(F_all)="
            f"{s['det']['F_all']['peak']:.6f}/余量 {1.0 - s['det']['F_all']['peak']:.4f}  "
            f"{'✓' if not s['mism'] else '✗ ' + str(s['mism'])}")
    log(f"      ⇒ {'✓' if j5 else '✗'}")

    peaks = {nm: t2a["det"][nm]["peak"] for nm in ("M12", "F_all")}
    margins = {nm: 1.0 - v for nm, v in peaks.items()}
    j6 = all(v >= 0.09 for v in margins.values())
    log(f"    判据6 静默峰值实测离阈 ≥0.09（T2 配置下 F 层，判据3 的同一格）："
        + "  ".join(f"{nm} 峰值 {peaks[nm]:.6f}（余量 {margins[nm]:.4f}）" for nm in peaks)
        + f"  ⇒ {'✓' if j6 else '✗'}")
    log(f"      对照 amp=0 格（判据 3 的同一格无噪声）：M12 峰值 "
        f"{scan[(lvl0, 'T2')]['det']['M12']['peak']:.6f}"
        f"（余量 {1.0 - scan[(lvl0, 'T2')]['det']['M12']['peak']:.4f}）、F_all 峰值 "
        f"{scan[(lvl0, 'T2')]['det']['F_all']['peak']:.6f}"
        f"（余量 {1.0 - scan[(lvl0, 'T2')]['det']['F_all']['peak']:.4f}）")
    log(f"      解析上界（如实标注，不作为判据）：amp=0.1 的「双发连推」上界 = 峰值 + "
        f"{0.1 * (1 + d):.4f} = {peaks['M12'] + 0.1 * (1 + d):.6f}（单点余量 "
        f"{1.0 - peaks['M12'] - 0.1 * (1 + d):+.4f}）—— 该档实测末窗仍 0 发，"
        "但 0.1 已是前提层噪声边界（P39/P50 同源），此处只报上界不给结论")

    blank_005 = blanks[1]["total"] == 0 and blanks[2]["total"] == 0 and \
        blanks[1]["resid"] == 0 and blanks[2]["resid"] == 0
    blank_01 = blanks[3]["pipe_fires"] == 0
    j7 = integ_all and blank_005 and blank_01
    log(f"    判据7 nnz 自检 / 回读 / 空白（拆分）：")
    log(f"      nnz 期望 {NNZ_PIPE:,}；{sum(1 for _ in scan) + len(blanks)} 次接线全部 "
        f"{'✓' if integ_all else '✗'}")
    for lv in (1, 2):
        log(f"      amp={blanks[lv]['amp']:g} 空白：全脑 {blanks[lv]['total']:,}  流水线 "
            f"{blanks[lv]['pipe_fires']}  残余 {blanks[lv]['resid']} ⇒ 必须 0 发："
            f"{'✓' if blanks[lv]['total'] == 0 else '✗'}")
    log(f"      amp=0.1 空白：全脑 {blanks[3]['total']:,}（脑内噪声点火，P39/P50 同档）  "
        f"流水线 {blanks[3]['pipe_fires']} ⇒ 只要求流水线 0 发："
        f"{'✓' if blanks[3]['pipe_fires'] == 0 else '✗'}")
    log(f"      ⇒ {'✓' if j7 else '✗'}")

    log("")
    log(f"    全表（{len(NAMES)} 节点；ON = 末窗 ≥1 拍）")
    hdr = f"      {'档':<4s}{'amp':>5s}{'组':<4s}" + "".join(f"{nm:>6s}" for nm in NAMES)
    log(hdr)
    for lv in sorted({k[0] for k in scan}):
        for c in CASES + ([T4] if (lv, T4["tag"]) in scan else []):
            s = scan[(lv, c["tag"])]
            cells = "".join(f"{('█' if s['m'][nm] else '·'):>6s}" for nm in NAMES)
            log(f"      #{lv:<3d}{s['amp']:>5g}{c['tag']:<4s}{cells}")
    log("")
    log("    附：三档各组的全脑放电（含噪声空白点火）")
    for lv in sorted({k[0] for k in scan}):
        cells = "  ".join(f"{c['tag']} {scan[(lv, c['tag'])]['total']:,}" for c in CASES)
        extra = (f"  T4 {scan[(lv, T4['tag'])]['total']:,}"
                 if (lv, T4["tag"]) in scan else "")
        log(f"      档#{lv} amp={scan[(lv, 'T1')]['amp']:g}：空白 {blanks[lv]['total']:,}  "
            f"链外残余 {blanks[lv]['resid']:,}   {cells}{extra}")

    # ─────────────────────────────── [K] 结论 / 失败诊断
    fails = [k for k, v in (("判据1", j1), ("判据2", j2), ("判据3", j3),
                            ("判据4", j4), ("判据5", j5), ("判据6", j6),
                            ("判据7", j7)) if not v]
    log("\n" + "═" * 104)
    log(f"[K] {'失败分层诊断' if fails else '结论'}")
    hr("═")
    if not fails:
        log("    全部判据通过：")
        log(f"      · T2@0.05 与 T2@0.1 均由假 ON 修为 OFF（M12/F_all 峰值 "
            f"{peaks['M12']:.6f}，余量 {margins['M12']:.4f} ≥ 0.09）")
        log(f"      · T3@0.05/0.1 与 P60 逐值一致（b4 因 R 持续活跃、n_R 恒静默而 0 发；"
            f"b5 因 P3 在位而 0 发）")
        log(f"      · amp=0 三组与 P54 逐值一致；amp≤0.05 空白全脑 0 发，0.1 档流水线 0 发")
        log("      · P60 暴露的 (M12∧¬P3) 残支由 b5 覆盖（T4 诊断，非判据）")
    else:
        log(f"    未通过：{fails}（不扫参，按分层列出）")
        for k in fails:
            if k in ("判据3", "判据4"):
                s = t2a if k == "判据3" else t2b
                log(f"      {k} 失败格：P1={onoff(s['m']['P1'])} F_1={onoff(s['m']['F_1'])} "
                    f"M12={onoff(s['m']['M12'])} F_all={onoff(s['m']['F_all'])} ⇒ "
                    f"{s['mism']}")
                log(f"        n_R 末窗 {s['det']['n_R']['late']} 占空 {s['det']['n_R']['duty']:.2f}  "
                    f"b4 末窗 {s['det']['b4']['late']} 占空 {s['det']['b4']['duty']:.2f}  "
                    f"M12 峰值 {s['det']['M12']['peak']:.6f}")
                dn = s["det"]["n_R"]["duty"]
                if dn < 0.95:
                    log("        ⇒ 归因：n_R 占空不满（被 S_R 压太多或被 R 直接压制），"
                        "否决腿缺拍数")
                elif s["det"]["M12"]["peak"] > 0.91:
                    log("        ⇒ 归因：b4 已占空 1 但 M12 峰值仍高 ⇒ 否决边 −0.12 太弱"
                        "（解析：需 K·|w| ≥ 峰值−0.91）")
                else:
                    log("        ⇒ 归因：否决腿与噪声相位问题，非同向常压")
    log("    新否决腿末窗占空（判据 6 的直接证据）：")
    for lv in sorted({k[0] for k in scan}):
        for c in CASES + ([T4] if (lv, T4["tag"]) in scan else []):
            s = scan[(lv, c["tag"])]
            dt = s["det"]
            log(f"      #{lv} {c['tag']}：n_R {dt['n_R']['late']}/100(b4 {dt['b4']['late']})  "
                f"n_P3 {dt['n_P3']['late']}/100(b5 {dt['b5']['late']})  "
                f"Z {dt['Z']['late']}/100  M12 峰值 {dt['M12']['peak']:.6f}  "
                f"F_all 峰值 {dt['F_all']['peak']:.6f}")

    return not fails


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 2)
