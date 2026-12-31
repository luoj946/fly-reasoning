#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P60  F 层「符合检测 + 否决腿」：D = AND_basic ∧ ¬XOR(A,B)

目标（派文）：把 F 层三个 AND（F_1 / M12 / F_all）换成「符合检测 + 否决腿」，
让单路活跃的静默峰值离阈 ≥ 0.09（P58 的贴阈：稀疏腿单脉冲峰值 0.994384，余量 0.0056）。

机制（照派文实现，不另选）：
  对每个 AND（输入 A、B）：
    AND_basic = 现有的直接 AND 节点（保持原权重：稀疏腿 0.64 / 连续腿 0.103）
    XOR 否决腿：X = (A ∧ ¬B) ∨ (¬A ∧ B)
    D = AND_basic ∧ ¬X       ← 实现为「AND_basic 的同一节点上挂 X 的抑制腿 −0.12」
  期望：单路活跃 ⇒ X 点火 ⇒ D 被否决 ⇒ 静默；两路活跃 ⇒ X 静默 ⇒ AND_basic 点火 ⇒ D 点火。

实现口径（把 ¬ 折算进支路，省节点，见 [D] 段第 ① 条论证）：
  支路 = 胜者-通吃电平门：b = +3.0·赢家 − 4.0·输家
    +3.0 就是派文给 NOT 的常驱动电平口径（v_ss(3.0)=5.737 ⇒ 占空 1 的电平源）；
    ¬ 的 −3.2 抑制项加强到 −4.0，使「输家」在稳态彻底压死（v_ss(−1.0)=−0.883 < 0）。
  于是 b1 = P2∧¬P3 用 P2(+3.0)/P3(−4.0) 一条支路完成，省掉两个 NOT 节点。
  稀疏源（R / M12 是周期 10 脉冲串）的 ¬ 无法做成电平 NOT（占空 0.1，抑制项压不住），
  改用「占空 1 的火花锁存」S_R（R 单脉冲 +1.6 置位、自持 +30）表示「R 正在活跃」，
  再由 b3 = S_R(+3.0)/P2(−4.0) 得到「R 活跃 ∧ ¬P2」电平否决腿。

只读一次模板 p58_fnoise.py，照抄其：FlyBrain 加载 / 边写读 / nnz 自检 / 末窗判定 /
日志格式 / 精确递推公式。前提沿用 P46 干净终值（直接写入，不重训：w_A=0.243480、w_B=0.136564）。

判据：
  1 [D] 先行（含静默峰值预测算式）
  2 amp=0 三组与 P54 一致（回归；1:2 谐波如实标注）
  3 T3 在 amp=0.05 不再假 ON（核心）
  4 静默峰值实测离阈 ≥0.09
  5 T2@0.05 仍 ✗（前提层未动）
  6 nnz 自检 / 回读 / 空白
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
DD = os.path.join(ROOT, "data", "fly-data-coinc")               # 本次唯一新建/写的数据目录
LOG_PATH = os.path.join(ROOT, "results", "p60_coinc.log")

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220
TRACE_N = 30
BASE_NNZ = 25582997
NNZ_R = BASE_NNZ + 2          # 前提态：+W[R,A]、+W[R,B]
N_EDGE_PIPE = 14              # 比较器 6 + 腿 8
N_EDGE_LOGIC = 13             # 本实验的逻辑层（锁存 2 + 支路 4 + 汇点 2 + 否决 3 + 支路 2）
NNZ_PIPE = NNZ_R + N_EDGE_PIPE + N_EDGE_LOGIC
CELL_TYPE = "KCab"
CHAIN_W = 30.0

# P46 干净训练终值（本实验的前提，直接写入，不重训）
GIVEN_WA = 0.243480
GIVEN_WB = 0.136564
GIVEN_TOL = 1e-6

# 已验证的门口径（P31/P32/P34/P26，不重标定）
W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_CONT = 0.103                # 连续腿（= P54 原值，不动）
W_SPARSE = 0.64               # 稀疏腿（周期 10，不动）

# 本实验新增：逻辑层口径
W_BR_POS = 3.0                # 支路「赢家」驱动（= 派文 NOT 常驱动电平口径）
W_BR_NEG = -4.0               # 支路「输家」抑制（¬ 的 −3.2 加强到 −4.0）
W_OR = 3.0                    # XOR 汇点：单支路 3.0 ⇒ v_ss=5.737 ⇒ 占空 1
W_VETO = -0.12                # 否决腿（电平源，占空 1 ⇒ 稳态偏移 K·0.12=0.1986）
W_LATCH_SET = 1.6             # 火花锁存置位（单脉冲 0.6867+0.48=1.167 ≥1）
W_LATCH_SELF = 30.0           # 火花锁存自持

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

A = E[5]                      # 刺激 A = E5
B = E[10]                     # 刺激 B = E10
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # 剪 A→B 原生链 5 条

P2_IDX = (5, 4)               # P2: ON = (set E5, rst E4)
P3_IDX = (4, 3)               # P3: ON = (set E4, rst E3)

# 12 个流水线节点（前 7 个是 P54 的读出节点，后 5 个是本实验新增的逻辑节点）
NAMES = ["R", "P2", "P3", "M12", "F_all", "F_1", "F_2", "S_R", "b1", "b2", "X1", "b3"]
# 选点顺序：占空 1 的节点优先拿最干净的 KCab（原生出边 max|w| < 0.1376 才不把别的节点推过阈）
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
DUTY1 = ("b3", "X1", "b1", "b2", "S_R", "P2", "P3")        # 占空 1 的节点（安全检查对象）

# 三组代表组（任务书；stim/p2/p3 均为有效配置）
CASES = [
    dict(tag="T1", stim="A", p2=True,  p3=True,  note="全真"),
    dict(tag="T2", stim="B", p2=True,  p3=True,  note="P1 假（B 刺激）"),
    dict(tag="T3", stim="A", p2=False, p3=True,  note="P2 假"),
]
TEST_LEVELS = [
    (0.00, 0.0, "零噪声基线：应与 P54 一致（判据2）"),
    (0.05, 1.2, "P57 层1/层3 首失真档（判据3/4 的核心档）"),
    (0.10, 1.2, "P55 训练噪声档；P39 空白点火档"),
]
# P54/P57 已记录实测（amp=0 回归基准）
REF = {
    "T1": dict(P1=True, P2=True, P3=True, F_1=True, F_2=True, M12=True, F_all=True, diag="无阻塞"),
    "T2": dict(P1=False, P2=True, P3=True, F_1=True, F_2=False, M12=False, F_all=False, diag="阻塞=P1"),
    "T3": dict(P1=True, P2=False, P3=True, F_1=False, F_2=True, M12=False, F_all=False, diag="阻塞=P2"),
}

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


def fmt_times(ts):
    if not ts:
        return "—"
    if len(ts) <= 40:
        return compress_ranges(ts)
    return f"{len(ts)} 发（首 {ts[0]} 末 {ts[-1]}，间隔集合 {lock_info(ts)['gaps']}）"


def run_sim(fb, stim_fn, watch, vwatch=None):
    """跑 STEPS 步。vwatch：需要逐拍记录 v 的节点（取末窗静默峰值）。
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
    """精确单节点递推：v ← v·d + tonic + gain·S，v≥1 放电并 v←0。返回放电数/静默峰值/末 v。"""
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
    """周期 period 的脉冲串（脉冲拍加 amp，其余拍 base）。"""
    def f(t):
        return base + (amp if ((t - phase) % period == 0) else 0.0)
    return f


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


# ────────────────────────────────────────────────────────── 接线规格
def build_spec(p2_on, p3_on):
    """27 条边 = 14（P54 流水线，逐值复现）+ 13（本实验逻辑层，与 p2/p3 配置无关）。"""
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
        # ── 逻辑层 13 条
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
    W_THR_SAFE = (1.0 - 0.772332) / 1.654997          # 0.137564（含 5% 余量用 0.130）

    hr("═")
    log("P60  F 层「符合检测 + 否决腿」：三个 AND → D = AND_basic ∧ ¬XOR(A,B)")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"A=E5(#{A})  B=E10(#{B})  前提 = P46 干净终值 w_A={GIVEN_WA:.6f} / w_B={GIVEN_WB:.6f}"
        "（直接写入，不重训）")
    log("目标：单路活跃时静默峰值离阈 ≥0.09（P58 的贴阈：稀疏腿单脉冲峰值 0.994384，余量 0.0056）")
    log(f"不动：连续腿 {W_CONT:g}、稀疏腿 {W_SPARSE:g}、比较器 {W_SET:+g}/{W_RST:+g}/{W_SELF:+g}、"
        "F_2（对照读出）")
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
    log("\n[0] 数据目录：从 data/fly-data-depth20 复制到 data/fly-data-coinc（唯一新建/写目录）")
    if os.path.isdir(DD):
        for _ in range(5):
            try:
                shutil.rmtree(DD)
                break
            except Exception:                               # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-coinc")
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

    # ─────────────────────────────── [B] 前提终值（直接写入）+ 剪链
    log("\n[B] 前提接线：写入 P46 干净终值 W[R,A]、W[R,B]（不重训）+ 剪 A→B 原生链 5 条")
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
        f"单路连续跨阈 w>{(1.0 - V_REST) / K_V:.6f}  安全口径 max|w_out|<{W_THR_SAFE:.6f}")
    W_THR_SAFE = (1.0 - V_REST) / K_V

    # ─────────────────────────────── [D] 解析（接线前）
    log("\n" + "═" * 104)
    log("[D] 核查 / 解析推导（接线之前写入；磁盘 = 前提终值 + 剪链，27 条流水线边尚未存在）")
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
    AMP = 0.05
    push2 = AMP * (1.0 + d)
    log("")
    log("    递推（P42 实读 brain.py step()：v←v·d+输入+tonic，再加噪声，再判 v≥1 放电并 v←0）：")
    log(f"      v_(t+1) = v_t·d + tonic + gain·Σ(腿权重·腿是否放电) + amp·1[噪声事件]，判阈 1")
    log(f"      d={d:.6f} tonic={ton:.4f} gain={g:g} K={K:.6f} v_rest={v_rest:.6f} "
        f"v_ss(S)=v_rest+K·S  2 连发推量 amp(1+d)={push2:.6f}")

    log("")
    log("    ① 权重与依据（按输入源类型选口径；连续 0.103 / 稀疏 0.64 / 逻辑电平 +3.0、−4.0、0.12）")
    rows = [
        ("S_R→S_R 自持", W_LATCH_SELF, "锁存口径（P31/P32 同款 +30 ⇒ v_ss=5.74 占空 1）"),
        ("R→S_R 置位", W_LATCH_SET, "稀疏源单脉冲：v=0.6678·d+tonic+0.3w=0.6867+0.3w≥1 ⇒ w≥1.0443，取 1.6"),
        ("P2/P3→支路 赢家", W_BR_POS, "逻辑电平：v_ss(3.0)=5.737 ⇒ 周期 1（占空 1）；单腿 3.0 就够"),
        ("P2/P3→支路 输家", W_BR_NEG, "¬ 的电平抑制（派文 −3.2 加强到 −4.0）：win−lose=−1.0 ⇒ v_ss=−0.883<0"),
        ("b1/b2→X1 汇点", W_OR, "OR 电平口径：单腿 3.0 ⇒ v_ss=5.737 ⇒ 占空 1（0.2 会退化成 T=12 弛豫）"),
        ("X1→F_1 否决", W_VETO, "否决腿按「稳态偏移」算：K·0.12=0.1986（占空 1 才够；占空 1/12 只剩 0.017）"),
        ("b3→M12/F_all 否决", W_VETO, "同上；b3 是占空 1 电平源"),
    ]
    log(f"      {'边':<22s}{'权重':>9s}  依据")
    for nm, wv, why in rows:
        log(f"      {nm:<22s}{wv:>+9.3f}  {why}")

    log("")
    log("    ② 各逻辑节点电平判定（精确递推，周期 = 占空 1 的判据）")
    log(f"      {'节点':<8s}{'驱动 S':>9s}{'v_ss':>11s}{'周期':>7s}{'静默峰值':>11s}  结论")
    items = [
        ("b1 单通（P2 在位）", 3.0),
        ("b1 双通（P2∧P3）", -1.0),
        ("b2 单通（P3 在位）", 3.0),
        ("b2 双通", -1.0),
        ("b3 单通（S_R 在位）", 3.0),
        ("b3 双通（S_R∧P2）", -1.0),
        ("X1 单支路", 3.0),
        ("X1 全静默", 0.0),
    ]
    for nm, S in items:
        vss = rec_ss(S)
        T = rec_period(S)
        r_ = sim_node(200, lambda t, S=S: S)
        log(f"      {nm:<8s}{S:>+9.1f}{vss:>11.4f}{(str(T) if T else '—'):>7s}"
            f"{(r_['peak'] if not T else 0.0):>11.6f}  "
            f"{'占空 1 电平（放电 ' + str(r_['fires']) + ' 发）' if T == 1 else ('静默（0 发）' if T is None else 'T=' + str(T) + ' 弛豫振荡 ✗')}")
    log(f"      支路从「赢」切到「输」的延迟：v_ss 由 5.737 掉到 −0.883，"
        f"k = ln(1.8827/6.6197)/ln(d) = {math.log(1.8827 / 6.6197) / math.log(d):.2f} ⇒ "
        f"{int(math.ceil(math.log(1.8827 / 6.6197) / math.log(d)))} 拍后彻底静默（末窗无关）")

    log("")
    log("    ③ 单路活跃时 D 的静默峰值（核心判据 4 的算式）")
    v_vet = rec_ss(W_VETO)
    log(f"      否决态不动点：v_ss(−0.12) = (tonic + gain·(−0.12))/(1−d) = "
        f"({ton:.4f} − {g * 0.12:.4f})/{1.0 - d:.6f} = {v_vet:.6f}")
    p_sp = sim_node(400, pulse_train(10, W_SPARSE - 0.12, base=W_VETO))
    log(f"      M12 / F_all（稀疏腿单通，周期 10，否决腿同在）：")
    log(f"        v = v_ss(−0.12)·d + tonic + gain·(0.64 − 0.12) "
        f"= {v_vet:.6f}·{d:.6f} + {ton:.4f} + {g * (W_SPARSE - 0.12):.4f} "
        f"= {v_vet * d + ton + g * (W_SPARSE - 0.12):.6f}（首拍近似）")
    log(f"        精确递推至周期轨道：峰值 {p_sp['peak']:.6f}  放电 {p_sp['fires']} 发  "
        f"⇒ 离阈余量 {1.0 - p_sp['peak']:.6f}（目标 ≥0.09 {'✓' if 1.0 - p_sp['peak'] >= 0.09 else '✗'}）")
    p_c1 = sim_node(400, lambda t: W_CONT + W_VETO)
    log(f"      F_1（连续腿单通）：v_ss(0.103 − 0.12) = {rec_ss(W_CONT + W_VETO):.6f}  "
        f"放电 {p_c1['fires']} 发 ⇒ 余量 {1.0 - rec_ss(W_CONT + W_VETO):.6f} "
        f"{'✓' if 1.0 - rec_ss(W_CONT + W_VETO) >= 0.09 else '✗'}")
    p_c2 = sim_node(400, lambda t: W_CONT + W_VETO)
    log(f"      F_all（连续腿单通，同一算式）：v_ss = {rec_ss(W_CONT + W_VETO):.6f} ⇒ 余量 "
        f"{1.0 - rec_ss(W_CONT + W_VETO):.6f}  （另有 b3 否决腿同向，只会更低）")
    log(f"      噪声后最坏：峰值 + amp(1+d) = {p_sp['peak']:.6f} + {push2:.6f} = "
        f"{p_sp['peak'] + push2:.6f} < 1 {'✓' if p_sp['peak'] + push2 < 1.0 else '✗'}")

    log("")
    log("    ④ 两路活跃时 D 是否可靠点火（否决腿静默）")
    p_dual = sim_node(400, pulse_train(10, W_SPARSE, base=W_CONT))
    log(f"      M12 / F_all：v = v_ss(0.103)·(1−d^9)·d + tonic + gain·(0.64+0.103) "
        f"= {rec_ss(W_CONT) * (1 - d ** 9) * d + ton + g * (W_SPARSE + W_CONT):.6f} ≥ 1   "
        f"精确递推放电 {p_dual['fires']} 发 / 400 拍，间隔 10 ⇒ 每个 R 脉冲一发 "
        f"（余量 {rec_ss(W_CONT) * (1 - d ** 9) * d + ton + g * (W_SPARSE + W_CONT) - 1.0:+.6f}）")
    v_d1 = rec_ss(2 * W_CONT)
    T_d1 = rec_period(2 * W_CONT)
    log(f"      F_1：v_ss(2×0.103)=v_rest+2K·0.103={v_d1:.6f} > 1，周期 {T_d1}（1:2 谐波口径，P54 同）"
        f" ⇒ 可靠点火")
    log(f"      对照：P58 的贴阈点 单路稀疏腿峰值 = "
        f"{sim_node(400, pulse_train(10, W_SPARSE))['peak']:.6f}（余量 "
        f"{1.0 - sim_node(400, pulse_train(10, W_SPARSE))['peak']:.6f}）—— 否决腿把它抬到 "
        f"{1.0 - p_sp['peak']:.6f} 余量")

    log("")
    log("    ⑤ 节点与边计数（nnz 自检预期）")
    log(f"      节点：{len(NAMES)} 个（P54 的 7 个读出 + 逻辑层 5 个：S_R/b1/b2/X1/b3）")
    log(f"      边：{N_EDGE_PIPE}（流水线）+ {N_EDGE_LOGIC}（逻辑层）= "
        f"{N_EDGE_PIPE + N_EDGE_LOGIC} 条")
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

    # ─────────────────────────────── [F] 接线 + 3 档 × 4 组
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
        f"判 ON = 末窗放电 ≥1 拍")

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
            keys = ("P1", "P2", "P3", "F_1", "F_2", "M12", "F_all")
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
                f"F_all={onoff(m['F_all'])} ⇒ 诊断 {dg}（P54 期望 {exp['diag']}）  "
                f"与 P54 逐值{'一致 ✓' if not mism else '不一致 ✗ ' + str(mism)}")
            log("       尾30（t=290..319）")
            for nm in ("R", "P2", "P3", "b1", "b2", "X1", "b3", "M12", "F_all"):
                lab = "P1" if nm == "R" else nm
                log(f"         {lab:<4s}" + bits(r["per"], ND[nm], STEPS - TRACE_N, STEPS))

    # ─────────────────────────────── [J] 判据
    log("\n" + "═" * 104)
    log("[J] 判据汇总（不改判据；如实记录）")
    hr("═")
    j1 = d_first
    log(f"    判据1 [D] 先行：27 条边接线前不存在 + nnz={NNZ_R:,} ⇒ {'✓' if j1 else '✗'}")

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

    lvl05 = 2
    t3 = scan[(lvl05, "T3")]
    j3 = (not t3["m"]["F_all"]) and (not t3["m"]["F_1"]) and (not t3["m"]["M12"])
    log(f"    判据3 T3@amp=0.05 不再假 ON：F_1={onoff(t3['m']['F_1'])} "
        f"F_all={onoff(t3['m']['F_all'])} M12={onoff(t3['m']['M12'])} ⇒ "
        f"{'✓' if j3 else '✗'}（P58 该档 F_all 假 ON）")

    peaks = {nm: t3["det"][nm]["peak"] for nm in ("F_1", "M12", "F_all")}
    margins = {nm: 1.0 - v for nm, v in peaks.items()}
    j4 = all(v >= 0.09 for v in margins.values())
    log(f"    判据4 静默峰值实测离阈 ≥0.09："
        + "  ".join(f"{nm} 峰值 {peaks[nm]:.6f}（余量 {margins[nm]:.4f}）" for nm in peaks)
        + f"  ⇒ {'✓' if j4 else '✗'}")
    for lv in (1, 3):
        t3x = scan[(lv, "T3")]
        log(f"      对照 档#{lv} amp={t3x['amp']:g}："
            + "  ".join(f"{nm} {t3x['det'][nm]['peak']:.6f}/余量 "
                        f"{1.0 - t3x['det'][nm]['peak']:.4f}" for nm in peaks))

    t2 = scan[(lvl05, "T2")]
    t2_false = (t2["m"]["M12"] or t2["m"]["F_all"] or t2["m"]["F_1"] != REF["T2"]["F_1"])
    j5 = t2_false
    log(f"    判据5 T2@amp=0.05 仍 ✗（前提层未动）：P1={onoff(t2['m']['P1'])} "
        f"F_1={onoff(t2['m']['F_1'])} M12={onoff(t2['m']['M12'])} F_all={onoff(t2['m']['F_all'])} "
        f"⇒ {'✓ 如预期仍失真' if j5 else '✗ 意外全对（前提层被间接修好，需复核）'}")

    blank_ok_all = all(blanks[lv]["pipe_fires"] == 0 and blanks[lv]["resid"] == 0
                       for lv in blanks)
    j6 = integ_all and blank_ok_all
    log(f"    判据6 nnz 自检 / 回读 / 空白："
        f"nnz 期望 {NNZ_PIPE:,}；9 次接线（3 档×(空白+T1+T2+T3)）全部 "
        f"{'✓' if integ_all else '✗'}；空白三档 流水线 0 发且残余 0："
        f"{'✓' if blank_ok_all else '✗'} ⇒ {'✓' if j6 else '✗'}")

    log("")
    log("    三档全表（7 读出 + 5 逻辑节点；ON = 末窗 ≥1 拍；括号 = 静默峰值离阈）")
    hdr = f"      {'档':<5s}{'amp':>5s}{'组':<4s}" + "".join(f"{nm:>7s}" for nm in NAMES)
    log(hdr)
    for lv in sorted({k[0] for k in scan}):
        for c in CASES:
            s = scan[(lv, c["tag"])]
            cells = "".join(f"{('█' if s['m'][nm] else '·'):>7s}" for nm in NAMES)
            log(f"      #{lv:<4d}{s['amp']:>5g}{c['tag']:<4s}{cells}")
    log("    峰值离阈（T3，档#2）")
    log("      " + "  ".join(f"{nm}: {t3['det'][nm]['peak']:.6f}→余量 "
                             f"{1.0 - t3['det'][nm]['peak']:.4f}" for nm in NAMES))

    log("")
    log("    附：三档各组的全脑放电（含噪声空白点火）")
    for lv in sorted({k[0] for k in scan}):
        cells = "  ".join(f"{c['tag']} {scan[(lv, c['tag'])]['total']:,}" for c in CASES)
        log(f"      档#{lv} amp={scan[(lv, 'T1')]['amp']:g}：空白 {blanks[lv]['total']:,}  "
            f"链外残余 {blanks[lv]['resid']:,}   {cells}")

    # ─────────────────────────────── [K] 失败诊断
    fails = [k for k, v in (("判据1", j1), ("判据2", j2), ("判据3", j3),
                            ("判据4", j4), ("判据6", j6)) if not v]
    log("\n" + "═" * 104)
    log(f"[K] {'失败分层诊断' if fails else '结论'}")
    hr("═")
    if not fails:
        log("    全部硬判据通过：否决腿把单路活跃的静默峰值从 0.994384 压到 "
            f"{min(peaks.values()):.6f}（最小余量 {min(margins.values()):.4f}），"
            "T3@0.05 假 ON 消除，amp=0 三组与 P54 逐值一致。")
    else:
        log(f"    未通过：{fails}（不扫参，按分层列出）")
    log("    F 层与 XOR 腿末窗（档#2 amp=0.05）：")
    log(f"      {'节点':<6s}{'T1':>18s}{'T2':>18s}{'T3':>18s}")
    for nm in ("b1", "b2", "X1", "b3", "S_R", "M12", "F_1", "F_all", "F_2"):
        cells = ""
        for c in CASES:
            s = scan[(lvl05, c["tag"])]
            dd = s["det"][nm]
            cells += f"{('ON ' if s['m'][nm] else 'OFF')} {dd['late']:>3d}/{dd['peak']:.3f}".rjust(18)
        log(f"      {nm:<6s}{cells}")
    log("    分层判读：")
    log("      · XOR 腿贴阈 → b1/b2/b3/X1 在单路时未成占空 1（末窗 late < 窗口长度即非占空 1）")
    log("      · 否决过强 → 两路活跃（T1）时 D 反而不点火（M12/F_1/F_all 在 T1 的 late 变少）")
    log("      · 时序（否决晚到）→ T1 的 D 末窗间隔 > 10，且 X1/b3 的 late 出现空洞")
    log("")
    log("完成。")
    return all([j1, j2, j3, j4, j6])


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 2)
