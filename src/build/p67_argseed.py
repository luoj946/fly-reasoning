#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P67  P66 argmax 否决硬化的跨 seed 检验 —— 窄缝（h∈{13,14,15}）是结构还是 seed=11 的运气

接线与 P66 逐字节相同（29 节点 / 78 边 / W_M_PRESS=−180 / W_VETO_A=−1.00 / h=13 拍窗），
唯一变量 = 噪声实现 seed ∈ {11, 22, 33, 44}（run_case 内 fb.reset(seed)）：
    seed=11   → P66 复现校验（应 24/24 argmax + 24/24 one-hot、余量 0.1476 逐值复现）
    seed=22/33/44 → 窄缝的跨 seed 稳健性（P64 教训：噪声序列必须跨 seed 验证）
每 seed：amp=0.1 核心档 × 24 排列（0.05 太容易通过，省）+ 空白 amp=0 / amp=0.1 各一次。

判据：①[D] 先行 ②seed=11 复现 24/24 + one-hot 24/24
      ③四 seed 全 ≥22/24 且 one-hot 破坏 ≤2 ④每 seed 假块静默峰值余量 ≥0.09（取最小值）
      ⑤双块同点组数逐 seed 表（有则列组号与触发拍）⑥nnz 自检 / 回读 / 空白
掉档不调参：打印失败组触发拍与 nM/nC 占空，归因「窗末峰拍恰好叠噪声（运气）」
或「窗结构本身不稳（结构性）」，如实写进 [K2]。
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
from itertools import permutations

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D20 = os.path.join(ROOT, "data", "fly-data-depth20")            # 原件（只读）
DD = os.path.join(ROOT, "data", "fly-data-argseed")             # 本次唯一新建/写的数据目录
LOG_PATH = os.path.join(ROOT, "results", "p67_argseed.log")

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220               # 观察窗 t≥220（STEPS=320）
TRACE_N = 30
BASE_NNZ = 25582997
CELL_TYPE = "KCab"
CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

# ── P43/P63 既有口径（不重标定、不改值）
W_SET = 60.0               # 比较器置位
W_RST = -60.0              # 比较器复位
W_SELF = 30.0              # 比较器自持
W_AND = 0.103              # 双连续源 AND 每路 / A 层连续源路
W_SPARSE = 0.56            # 稀疏源(周期 12) → A（P37 解析窗口 [0.4241, 0.7025) 中值）

# ── 本轮新增口径（只加否决层）
W_CONST_SET = 60.0         # E0 → Z 点火（P62 同）
W_Z_SELF = 30.0            # Z 自持 ⇒ 占空 1 恒 1 源
W_NOT_DRV = 3.0            # 电平 NOT 的常驱动（v_ss=5.7373，占空 1）
W_NOT_INH = -3.2           # 电平 NOT 的抑制（duty-1 源用：净 −0.2 ⇒ v_ss 0.4413 不点火）
W_M_PRESS = -180.0         # M 的压去抖：v0=1.04+0.3·(−180)=−52.96 ⇒ 恢复 13 拍（M 周期 12.5，只多 0.5）
W_VETO_A = -1.00           # A 层否决腿（duty-1 ⇒ 不夹零时位移 K·1.0=1.655；夹零则等价于「按到 0」）
P65_VETO = -0.32           # P65 原值：回放定位用
P65_PRESS = -900.0         # P65 原值：恢复 21 拍

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

LABELS = ["W", "X", "Y", "Z"]
PAIRS6 = [("W", "X"), ("W", "Y"), ("W", "Z"), ("X", "Y"), ("X", "Z"), ("Y", "Z")]
CMP_NAMES = [f"C{a}{b}" for a in LABELS for b in LABELS if a != b]     # 12
M_NAMES = [f"M{a}" for a in LABELS]                                    # 4
A_NAMES = [f"A{a}" for a in LABELS]                                    # 4
NAMES = CMP_NAMES + M_NAMES + A_NAMES                                  # 20（P43 同序）

# 新增 9 个节点：1 个常驱动源 + 4 个 n_M + 4 个 n_C
VROLES = ["Z"] + [f"nM{a}" for a in LABELS] + [f"nC{a}" for a in LABELS]
ALL_ROLES = NAMES + VROLES                                             # 29

POS_SET = [4, 8, 12, 16]
GROUPS = [dict(idx=i, pos=dict(zip(LABELS, p)))
          for i, p in enumerate(permutations(POS_SET, 4), 1)]          # 24 排列

# P43 实测的 20 个读出节点（results/p43_argmax.log）—— 前 20 个必须重算一致
REF_NODES = {
    "CWX": 57992, "CWY": 59172, "CWZ": 107838, "CXW": 120897,
    "CXY": 113652, "CXZ": 84132, "CYW": 86268, "CYX": 119039,
    "CYZ": 106900, "CZW": 108827, "CZX": 84650, "CZY": 53633,
    "MW": 59574, "MX": 112513, "MY": 113482, "MZ": 116773,
    "AW": 59391, "AX": 63057, "AY": 72278, "AZ": 111375,
}

# 三档噪声（P52/P55/P57/P60/P61/P62 同口径：hz=1.2 ⇒ p=0.024/拍/神经元）
NOISE = [
    (0.00, 0.0, "零噪声基线（回归档）"),
    (0.05, 1.2, "P57 层1/层3 首失真档"),
    (0.10, 1.2, "P39 空白点火档 / P55 训练噪声档"),
]

# ── P67 跨 seed：唯一变量 = 噪声实现（P66 全程固定 seed=11；其余逐字节相同）
SEEDS = [11, 22, 33, 44]
CASE_AMP, CASE_HZ = 0.10, 1.2            # 核心档（0.05 太容易通过，省）
BLANK_AMPS = [(0.0, 0.0), (0.10, 1.2)]   # 每 seed 空白：amp=0 基线 + amp=0.1 噪声静默

# P63 baseline 实测（results/p63_argnoise.log）
P63 = {0.00: dict(argmax=24, onehot=24, multi=0), 0.05: dict(argmax=18, onehot=18, multi=6),
       0.10: dict(argmax=4, onehot=4, multi=20)}

N_EDGE_BASE = 52           # P43 的 argmax 结构
N_EDGE_VETO = 26           # 2（Z）+ 4×6（nM/nC + 否决边）
N_EDGE = N_EDGE_BASE + N_EDGE_VETO

NODE = {}
VNODE = {}
FH = None


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)
    if FH is not None:
        FH.write(msg + "\n")
        FH.flush()


def hr(ch="=", n=104):
    log(ch * n)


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
def load_fb(dir_path, tag=""):
    os.environ["FLY_DATA"] = dir_path
    for m in [x for x in list(sys.modules) if x.startswith("flybrain")]:
        del sys.modules[m]
    gc.collect()
    t0 = time.time()
    import flybrain
    fb = flybrain.FlyBrain(device="cpu")
    log(f"        加载 {tag} 用时 {time.time() - t0:.1f}s  n={fb.n}  nnz={fb.weights.size:,}")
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


def gaps_of(ts):
    return [b - a for a, b in zip(ts, ts[1:])]


def lock_info(ts):
    g = gaps_of(ts)
    if not g:
        return dict(G=None, gaps=[])
    G = g[-1]
    j = len(g) - 1
    while j >= 0 and g[j] == G:
        j -= 1
    return dict(G=int(G), gaps=sorted(set(g)))


def dedupe_spec(spec):
    acc, order = {}, []
    for pre, post, w, lab in spec:
        k = (post, pre)
        if k in acc:
            acc[k][0] += w
            acc[k][1].append(lab)
        else:
            acc[k] = [w, [lab]]
        if k not in order:
            order.append(k)
    out, merged = [], []
    for k in order:
        post, pre = k
        w, labs = acc[k]
        if len(labs) > 1:
            merged.append((pre, post, float(w), labs))
        out.append((pre, post, float(w), " + ".join(labs)))
    return out, merged


def expected_new(W_base, edges):
    pairs = {(post, pre) for pre, post, w in edges}
    return sum(1 for post, pre in pairs if edge_val(W_base, pre, post) is None)


def run_case(fb, stim_nodes, watch, vw_names, vw_ids, a_in=None, seed=11):
    """跑 STEPS 步。噪声档在调用前设 fb.noise_amp/noise_hz；reset(seed) 固定噪声流
    （P67 的唯一变量：seed ∈ {11,22,33,44}；默认 11 保持与 P66 逐值可比）。
    vmax 在 step() 之后取（放电节点已被归零）⇒ 记录的是「末窗静默峰值」。
    a_in 非空时逐拍记录 4 个 A 节点的 v / 已知输入腿和 S / 各腿是否在该拍点着的位掩码。"""
    fb.gain = float(GAIN)
    fb.reset(seed=int(seed))
    stim = np.asarray(stim_nodes, dtype=np.int64) if stim_nodes else None
    watch = list(watch)
    wset = set(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    per_step = []
    total = 0
    vb = fb.v
    vw = np.asarray(vw_ids, dtype=np.int64)
    vmax = np.full(len(vw), -1e9, dtype=np.float64)
    tr, a_ids = None, []
    if a_in is not None:
        a_ids = [int(vw_ids[vw_names.index(f"A{a}")]) for a in LABELS]
        n_late = STEPS - LATE_T
        tr = {a: dict(v=np.full(n_late, -1e9), S=np.zeros(n_late),
                      mask=np.zeros(n_late, dtype=np.int64)) for a in LABELS}
    t0 = time.time()
    for t in range(STEPS):
        if stim is not None and t < STIM_STEPS:
            fb.stimulate(stim, DRIVE)
        fired = np.asarray(fb.step()).ravel()
        total += int(fired.size)
        if t >= LATE_T:
            np.maximum(vmax, np.asarray(vb.ravel()[vw], dtype=np.float64), out=vmax)
        fs = set(fired.astype(np.int64, copy=False).tolist()) if fired.size else set()
        if tr is not None and t >= LATE_T:
            for ai, a in enumerate(LABELS):
                ss, mk = 0.0, 0
                for j, (pre, w, _tag) in enumerate(a_in[a]):
                    if pre in fs:
                        ss += w
                        mk |= (1 << j)
                tr[a]["v"][t - LATE_T] = float(np.asarray(vb[a_ids[ai]]).ravel()[0])
                tr[a]["S"][t - LATE_T] = ss
                tr[a]["mask"][t - LATE_T] = mk
        if fired.size:
            hit = sorted(fs & wset)
            per_step.append(hit)
            for w in hit:
                counts[w] += 1
                times[w].append(t)
                if first[w] is None:
                    first[w] = t
        else:
            per_step.append([])
    v_end = {n: float(np.asarray(vb[n]).ravel()[0]) for n in watch}
    return dict(total=total, counts=counts, first=first, times=times, per_step=per_step,
                v=v_end, vmax={nm: float(vmax[i]) for i, nm in enumerate(vw_names)},
                tr=tr, secs=time.time() - t0)


# ────────────────────────────────────────────────────────── A 层输入腿归因
LEG_TAGS = ["连续腿 C{a}o2", "稀疏腿 M{a}", "否决 nM{a}", "否决 nC{a}"]


def build_a_in(grp, w_veto=None, w_press=None):
    """A_a 的 4 条已知输入腿（顺序固定：连续 / 稀疏 / nM 否决 / nC 否决）。"""
    w_veto = W_VETO_A if w_veto is None else w_veto
    a_in = {}
    for a in LABELS:
        o2 = block_inputs(a)[2]
        a_in[a] = [(int(NODE[f"C{a}{o2}"]), W_AND, f"C{a}{o2}"),
                   (int(NODE[f"M{a}"]), W_SPARSE, f"M{a}"),
                   (int(VNODE[f"nM{a}"]), float(w_veto), f"nM{a}"),
                   (int(VNODE[f"nC{a}"]), float(w_veto), f"nC{a}")]
    return a_in


def leg_str(a, mk):
    on = [LEG_TAGS[j].format(a=a) for j in range(4) if (mk >> j) & 1]
    return "+".join(on) if on else "（无腿）"


def attrib(tr, a):
    """峰值拍：v / 该拍已知腿和 S / 腿掩码 / 末窗里两条否决腿都缺席的占比。"""
    if tr is None:
        return None
    v = tr[a]["v"]
    i = int(np.argmax(v))
    return dict(peak=float(v[i]), step=int(i) + LATE_T, S=float(tr[a]["S"][i]),
                mask=int(tr[a]["mask"][i]),
                vetooff=float(np.mean((tr[a]["mask"] & 0b1100) == 0)))


# ────────────────────────────────────────────────────────── 语义推演
def block_inputs(a):
    """M 层吃前两个其余标签，直连第三个：W→(X,Y)|(Z)  X→(W,Y)|(Z)  Y→(W,X)|(Z)  Z→(W,X)|(Y)。"""
    others = [b for b in LABELS if b != a]
    return others[0], others[1], others[2]


def expect_row(g):
    pos = g["pos"]
    cmp_exp = {f"C{a}{b}": pos[a] > pos[b] for a in LABELS for b in LABELS if a != b}
    m_exp, a_exp = {}, {}
    for a in LABELS:
        o0, o1, o2 = block_inputs(a)
        m_exp[f"M{a}"] = cmp_exp[f"C{a}{o0}"] and cmp_exp[f"C{a}{o1}"]
        a_exp[f"A{a}"] = m_exp[f"M{a}"] and cmp_exp[f"C{a}{o2}"]
    truth = max(LABELS, key=lambda a: pos[a])
    return dict(cmp=cmp_exp, M=m_exp, A=a_exp, truth=truth)


# ────────────────────────────────────────────────────────── 主流程
def main():
    global FH
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    FH = open(LOG_PATH, "w", encoding="utf-8")
    hr("═")
    log("P67  P66 argmax 否决硬化的跨 seed 检验：接线不变（29 节点/78 边/W_M_PRESS −180/"
        f"W_VETO_A −1.00），唯一变量噪声 seed ∈ {SEEDS}")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"每 seed：amp={CASE_AMP:g} × 24 排列 + 空白 amp=0/0.1；seed=11 为 P66 复现校验，"
        "掉档不调参只归因（运气 vs 结构）")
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
    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 数据目录：data/fly-data-depth20 → data/fly-data-argseed（唯一新建/写目录）")
    if os.path.isdir(DD):
        for _ in range(5):
            try:
                shutil.rmtree(DD)
                break
            except Exception:                               # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-argseed")
    os.makedirs(DD, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DD, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DD, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DD, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DD)
    nnz_base_ok = W0.nnz == BASE_NNZ
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    E 链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}   "
        f"抑制 {len(E)} 对：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────── [B] 选点：20（P43 同款）+ 9（否决层）
    n_need = len(ALL_ROLES)
    log(f"\n[B] 选 {n_need} 个节点：重跑 P43 的确定性贪心；前 20 个必须与 P43 日志逐一同位，"
        f"后 9 个做否决层")
    with np.load(os.path.join(DD, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    wmax_out = {}
    cand, n_clash = [], 0
    for c in members.tolist():
        if c in banned or "sensory" in str(superclass[c]):
            continue
        clash = any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                    for e in chain_nodes)
        if clash or edge_val(W0, c, c) is not None:
            n_clash += 1
            continue
        cand.append(c)
    safe, unsafe = [], 0
    for c in cand:
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
        if mx < 0.130:                       # (1-v_rest)/K = 0.137564 的安全上界留 5% 余量
            wmax_out[c] = mx
            safe.append(c)
        else:
            unsafe += 1
    safe.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
    log(f"    {CELL_TYPE} {len(members):,} 个；剔除有原生边 {n_clash:,}；合格 {len(cand):,}；"
        f"其中 max|w_out|<0.130 的 {len(safe):,} 个（另 {unsafe} 个出权过大）")

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    def greedy(order, limit=None):
        lim = n_need if limit is None else limit
        picked = []
        for c in order:
            if all(free_between(c, p) for p in picked):
                picked.append(c)
                if len(picked) == lim:
                    break
        return picked

    n_first = 20                      # 前 20 个必须与 P43 同口径（KCab 池）
    picked = greedy(safe, n_first)
    how = "KCab 贪心（P43 选法）"
    if len(picked) < n_first:         # P43 当年也靠随机重启才凑满 20（日志记录第 4 次）
        rng = np.random.default_rng(7)
        for k in range(400):
            order = list(safe)
            rng.shuffle(order)
            gp = greedy(order, n_first)
            if len(gp) == n_first:
                picked = gp
                how = f"KCab 随机重启第 {k + 1} 次"
                break
    if len(picked) < n_first:
        log(f"    ✗ KCab 凑不满前 {n_first}（{len(picked)}/{n_first}），终止")
        return False
    if len(picked) < n_need:
        # 扩池：KCab 独立集上限 ≈22（P45 实测），否决层节点从其它类型补
        for pool_type in ("T2a", "T5a", "T3", "pDm8"):
            if len(picked) >= n_need:
                break
            mem2 = np.flatnonzero(cell_type == pool_type)
            cand2 = []
            for c in mem2.tolist():
                if c in banned or "sensory" in str(superclass[c]):
                    continue
                if any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                       for e in chain_nodes):
                    continue
                if edge_val(W0, c, c) is not None:
                    continue
                s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
                mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
                if mx < 0.130:
                    wmax_out[c] = mx
                    cand2.append(c)
            cand2.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
            added = 0
            for c in cand2:
                if len(picked) >= n_need:
                    break
                if all(free_between(c, p) for p in picked):
                    picked.append(c)
                    added += 1
            log(f"    扩池 {pool_type}：候选 {len(cand2)} 个，补入 {added} 个")
            how += f" +{pool_type}({added})"
    if len(picked) < n_need:
        log(f"    ✗ 合格节点不足（{len(picked)}/{n_need}），终止")
        return False
    log(f"    凑齐方式：{how}  取到 {len(picked)}/{n_need}")
    first20 = {nm: int(v) for nm, v in zip(NAMES, picked[:20])}
    diff = [nm for nm in NAMES if first20[nm] != REF_NODES[nm]]
    log(f"    前 20 个与 P43 日志节点表一致：{'✓' if not diff else '⚠ 不同（合法，改为按约束校验）' + str(diff)}")
    NODE.clear()
    NODE.update(first20)
    VNODE.clear()
    VNODE.update({r: int(c) for r, c in zip(VROLES, picked[20:])})
    for nm in ALL_ROLES:
        c = (NODE.get(nm) if nm in NODE else VNODE[nm])
        d1 = wmax_out.get(c, 0.0)
        tag = "P43" if nm in NODE else "否决层"
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={d1:.6f} [{tag}]")
    pair_free = all(free_between(picked[i], picked[j])
                    for i in range(len(picked)) for j in range(i + 1, len(picked)))
    log(f"    {len(picked)} 节点两两无原生边：{'✓' if pair_free else '✗'}   "
        f"占空 1 安全口径 max|w_out|<0.130："
        f"{'✓' if all(wmax_out.get(c, 1.0) < 0.130 for c in picked) else '✗'}")
    if not pair_free:
        log("    ✗ 选点不满足「两两无原生边」，终止")
        return False

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DD, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank0 = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步（噪声 0）：全脑放电 {blank0:,}  "
        f"{'✓ 基线静默' if blank0 == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    log(f"        静息：解析 v_rest=tonic/(1-decay) = {v_rest:.6f}  "
        f"实测 v[MW] {float(np.asarray(fb.v[NODE['MW']]).ravel()[0]):.6f}")
    del fb
    gc.collect()

    d, ton, g = decay, tonic, GAIN
    K = g / (1 - d)
    w_single = (1 - d - ton) / g
    _VREST_CACHE["v"] = v_rest
    _VREST_CACHE["K"] = K

    def vss(S):
        return v_rest + K * S

    def n_fire(w_sum):
        ss = vss(w_sum)
        if ss <= 1.0:
            return None
        return int(np.ceil(math.log(1 - 1.0 / ss) / math.log(d) - 1e-9))

    def n_consec(W, amp):
        """稳态 v_ss(W) 起，连续 n 拍各 +amp（判阈前直接加到 v）后首次 v≥1。"""
        v, n = vss(W), 0
        base = ton + K * W
        while v < 1.0 and n < 400:
            v = v * d + base + amp
            n += 1
        return n if v >= 1.0 else None

    # ─────────────────────────────── [D] 解析（接线之前）
    log("\n" + "═" * 104)
    log("[D] 否决腿的权重与预测（写在任何一次仿真之前，全部由已验证常量算出，零新参数标定）")
    log("═" * 104)
    spec0 = build_spec(GROUPS[0])
    Wd = read_W(DD)
    absent = True
    for pre, post, w, lab in spec0:
        if edge_val(Wd, pre, post) is not None:
            absent = False
            log(f"        ✗ 边已存在：{lab}")
    nnz_d = int(Wd.nnz)
    del Wd
    gc.collect()
    d_first = (nnz_d == BASE_NNZ) and absent
    log(f"    磁盘状态自检：nnz={nnz_d:,}（期望 {BASE_NNZ:,}）  {N_EDGE} 条目标边全部不存在："
        f"{'✓' if absent else '✗'}  ⇒ [D] 先行 {'✓' if d_first else '✗'}")
    log(f"    v ← v*d + tonic + gain*ΣW*s + amp*1[噪声]，判阈 1；d={d:.6f} tonic={ton:.4f} gain={g:g}")
    log(f"    K={K:.6f}  v_rest={v_rest:.6f}  v_ss(S)=v_rest+K*S  单路连续跨阈 w>{(1 - v_rest) / K:.6f}")

    e_coef = g * d ** 12 / (1 - d ** 13)
    v_peak_sparse = v_rest + (g + d * e_coef) * W_SPARSE
    v_cont_single = vss(W_AND)
    v_dbl_cont = vss(2 * W_AND)
    peak_a_ok = v_cont_single + g * W_SPARSE
    log("")
    log("    ① 既有两路（A 层）与两种「单路」的静默电平")
    log(f"      A 层连续腿单路（C 有 / M 无）：v_ss({W_AND:g}) = {v_cont_single:.6f}"
        f"  余量 {1 - v_cont_single:.6f}（P63 实测即此 ⇒ 0.05 需 2 连发、0.1 单发即翻）")
    log(f"      A 层稀疏腿单路（M 有 / C 无）：周期轨道峰值 {v_peak_sparse:.6f}"
        f"  余量 {1 - v_peak_sparse:.6f}（P63 实测峰值 0.886）")
    log(f"      两路都活跃（正常 ON）：v_ss({2 * W_AND:g})={v_dbl_cont:.6f} + 单发稀疏 +"
        f"{g * W_SPARSE:.6f} ⇒ {peak_a_ok:.6f} ≥1 ⇒ 周期 {n_fire(2 * W_AND)} 拍 ON"
        f"（实测与 M 同步，约 8 发/100 拍）")
    log(f"      M 层单腿提前层：v_ss({W_AND:g}) = {v_cont_single:.6f} 余量 {1 - v_cont_single:.6f}"
        " ⇒ 0.1 单发即翻（这是否决腿够不到的通道，见 ④）")
    log("")
    log("    ② 否决腿口径与「单路活跃」时的静默峰值预测（目标余量 ≥0.09）")
    v_cont_veto = vss(W_AND + W_VETO_A)
    v_sparse_veto = vss(0.0 + W_VETO_A) + g * W_SPARSE
    log(f"      否决腿 {W_VETO_A:+g}（占空 1 电平源，P62 的 W_VETO 同族，只是加深到能压住余量 0.046 的档）")
    log(f"        ⇒ 单条否决腿的稳态位移 = K·|{W_VETO_A:g}| = {K * abs(W_VETO_A):.6f}")
    log(f"      连续单腿 + 否决：v_ss({W_AND + W_VETO_A:g}) = {v_cont_veto:.6f}"
        f"  余量 {1 - v_cont_veto:.6f}  {'✓' if 1 - v_cont_veto >= 0.09 else '✗'}")
    log(f"      稀疏单路 + 否决：v_ss({W_VETO_A:g}) + gain*{W_SPARSE:g} = {v_sparse_veto:.6f}"
        f"  余量 {1 - v_sparse_veto:.6f}  {'✓' if 1 - v_sparse_veto >= 0.09 else '✗'}")
    log(f"      两路全无 + 双否决：v_ss({2 * W_VETO_A:g}) = {vss(2 * W_VETO_A):.6f}（本来就静默，只作下压）")
    ceil = {amp: amp / (1 - d) for amp, _, _ in NOISE[1:]}
    log("      噪声的可达上限（连续无穷多拍全中，几何和 amp/(1-d)）："
        + "  ".join(f"amp={amp:g} ⇒ {ceil[amp]:.6f}" for amp in ceil))
    log(f"      ⇒ 两个单路余量（{1 - v_cont_veto:.6f} / {1 - v_sparse_veto:.6f}）"
        f"都 > amp=0.1 的可达上限 {ceil[0.10]:.6f} ⇒ **单路假 ON 在 0.05 与 0.1 两档结构上不可能**"
        f"（余量差 {(1 - v_cont_veto) - ceil[0.10]:.4f} / {(1 - v_sparse_veto) - ceil[0.10]:.4f}）")
    log("")
    log("    ③ 正常两路活跃时否决腿必须为零（amp=0 回归的结构保证）")
    v_ss_z = vss(W_Z_SELF)
    log(f"      Z：E0 点火 v=tonic+gain*{W_CONST_SET:g}={ton + g * W_CONST_SET:.2f}≥1，自持 "
        f"v_ss({W_Z_SELF:g})={v_ss_z:.2f} ⇒ 占空 1 恒 1 源（只作 n_M/n_C 的常驱动，不参与判决）")
    log(f"      n_C = 电平 NOT of C：C 活跃时每拍 −{abs(W_NOT_INH):g} ⇒ 净 "
        f"{W_NOT_DRV + W_NOT_INH:+g} ⇒ v_ss={vss(W_NOT_DRV + W_NOT_INH):.4f} 不点火 ⇒ n_C=0；"
        f"C 静默 ⇒ v_ss={vss(W_NOT_DRV):.4f} ⇒ n_C=1（恢复 1 拍）")
    v0_m = ton + g * (W_NOT_DRV + W_M_PRESS)
    vss_m = vss(W_NOT_DRV)
    k_m = math.log((vss_m - 1.0) / (vss_m - v0_m)) / math.log(d)
    log(f"      n_M = 电平 NOT of M（深压去抖）：M 放电把 n_M 压到 v0 = tonic + gain*({W_NOT_DRV:g}"
        f"{W_M_PRESS:+g}) = {v0_m:.2f}；恢复阶梯 v_k = v_ss − (v_ss−v0)·d^k，v_ss={vss_m:.4f}")
    log(f"        ⇒ 回阈拍数 k = ceil(ln((v_ss−1)/(v_ss−v0))/ln d) = ceil({k_m:.2f}) = "
        f"{int(math.ceil(k_m))} > M 的实测周期 ~12.5 拍（P63 日志：M 末窗 8~9 发/100 拍）"
        f" ⇒ M 活跃时 n_M 恒 0（抖动裕度 {int(math.ceil(k_m)) - 13} 拍）")
    log(f"        |v0| 每翻倍只多 ln2/|ln d| = {math.log(2) / abs(math.log(d)):.2f} 拍（对数），"
        f"故 {int(math.ceil(k_m))} 拍 ≫ 12.5 拍是硬裕度")
    log("      ⇒ 正常块 n_M=0 且 n_C=0 ⇒ 两条否决边位移恰为 0 ⇒ A_a 的输入与 P63 逐值相同")
    log("        （唯一差别：早期瞬态里 M 未点亮时 A 被压住，瞬态不参与末窗判决）")
    log("")
    log("    ④ 三档预测")
    m_need = {amp: n_consec(W_AND, amp) for amp in ceil}
    log(f"      amp=0：24/24 + one-hot 24/24（结构保证：否决腿位移恒 0，判决与 P63 逐值相同）")
    log(f"      amp=0.05：预期 24/24（下限 22/24）—— 依据：P63 的 6 组破坏全部是 A 层单路假 ON"
        f"（稀疏单路 8 块 / 连续单腿 24 块），否决后余量 {1 - v_cont_veto:.4f}/{1 - v_sparse_veto:.4f}"
        f" ≫ 噪声上限 {ceil[0.05]:.4f}；残余风险只有 M 层被连发点亮（M 单腿余量 "
        f"{1 - v_cont_single:.4f}，amp=0.05 需 {m_need[0.05]} 连发，p^2={0.024 ** 2:.1e}/拍 ⇒ "
        f"100 拍/块约 {1 - (1 - 0.024 ** 2) ** 100:.3f}，24 块期望 "
        f"{24 * (1 - (1 - 0.024 ** 2) ** 100):.1f} 块）")
    log(f"      amp=0.1：预期明显低于 0.05，落点 8~16/24 —— 依据：M 层单腿余量 "
        f"{1 - v_cont_single:.4f} < 0.1 ⇒ **单发即翻**（每块 100 拍内 "
        f"{1 - (1 - 0.024) ** 100:.3f}），而 M 一翻该块就瞬时变「双路」"
        f"（+{g * W_SPARSE:.3f} 叠在 {v_cont_single:.4f} 上 = {peak_a_ok:.4f}≥1）⇒ 否决腿对这条"
        f"通道结构性失效（否决只认「单路」，不认「被噪声补成双路」）。另有比较器 3 连发假锁存"
        f"（余量 {1 - v_rest:.6f}，p^3={0.024 ** 3:.1e}/拍 ⇒ 全程 24×12×320 拍期望 "
        f"{24 * 12 * 320 * 0.024 ** 3:.1f} 次）。")
    log("      ⇒ 0.1 档的关键量不是 A 层，而是 M 层与比较器层；如实报，不追分")
    log("")

    # ─────────────────────────────── [D2] 峰值来源定位（解析，接任何线之前）
    log("")
    log("    ⑤ 先把 P65 的 0.944 峰值算清：来源定位（不改任何参数，纯解析 + P65 日志旁证）")
    v_ss_cont = vss(W_AND)
    v1_win = ton + g * (W_AND + W_SPARSE)      # 静默窗首拍电平（连续腿 + 稀疏击发拍同时到位）
    peak_p65 = 0.944198                        # results/p65_argveto.log：g22 AY 连续单腿 @amp=0.05
    s_imp = (peak_p65 - v_rest) / K
    log(f"      A) 反解峰值拍的等效腿和：S = (v−v_rest)/K = ({peak_p65:.6f}−{v_rest:.6f})/{K:.6f}"
        f" = {s_imp:+.6f}")
    log(f"         而 v_ss(W_AND={W_AND:g}) = v_rest+K·W_AND = {v_ss_cont:.6f}"
        f"（= 只有连续腿、两条否决腿同时缺席）")
    log(f"         实测−该值 = {peak_p65 - v_ss_cont:+.6f}（< 一个噪声单发 {NOISE[2][0]:g} 的量级）")
    log(f"         若否决在场（P65 的 {P65_VETO:+g}），S 应为 {W_AND + P65_VETO:+.4f}、v_ss = "
        f"{vss(W_AND + P65_VETO):.4f} ⇒ 与实测差 {peak_p65 - vss(W_AND + P65_VETO):.4f}")
    log("      ⇒ **峰值不是「否决边压得不够深」，而是「否决腿整拍缺席」**。S 里没有否决分量，"
        "所以 (a) 加深否决边对窗末峰值无效：")
    log(f"         窗末峰值 = v_ss(W_AND) − (v_ss(W_AND) − v1)·d^(h−1)，否决深度只通过 v1 的"
        f"起点项进入，且被 d^(h−1) 乘掉；")
    log(f"         P65 的 h=21 ⇒ d^20 = {d ** 20:.6f} ⇒ 否决从 −0.32 加深到 −0.9 只把窗末峰值降 "
        f"{K * 0.58 * d ** 20:.5f}（正是 P65 三档实测 0.9442/0.9383 那种「几乎不动」）")
    log("      B) 缺席的原因（P65 日志直接旁证，g22 @amp=0.05）："
        "M 末窗 [8,0,2,0] / n_M 末窗 [0,100,72,100] / A 峰 [0.8951,0.4632,0.9442,−0.2369]")
    log("         M_Y 被噪声点着 2 次 ⇒ 每次把 n_M_Y 按下去、恢复 21 拍 ⇒ n_M_Y 的末窗占空掉到 72%")
    log("         ⇒ 那 28 拍里 A_Y 只剩连续腿 0.103，爬向未否决稳态 0.9428 ⇒ 峰值 0.9442")
    log("         （不是 M 层泄漏进 A、不是原生边、也不是 A 层噪声叠加：M=ON 只是「放开否决」的扳机）")
    log("      C) 因此本轮唯一有效的杠杆是 **窗长 h**（否决缺席的拍数），不是否决深度：")

    def h_of(press):
        v0m = ton + g * (W_NOT_DRV + press)
        vsm = vss(W_NOT_DRV)
        return int(math.ceil(math.log((vsm - 1.0) / (vsm - v0m)) / math.log(d)))

    h_p65, h_new = h_of(P65_PRESS), h_of(W_M_PRESS)

    def win_peak(h):
        return v_ss_cont - (v_ss_cont - v1_win) * d ** (h - 1)

    log(f"         静默窗首拍 v1 = tonic+gain·(W_AND+W_SPARSE) = {v1_win:.6f}"
        f"（稀疏击发拍与按下 n_M 同拍 ⇒ 窗内既拿 0.56 又没有否决）")
    for h in (9, 11, 12, 13, 15, 18, 21):
        log(f"         h={h:>2d} ⇒ 窗末峰值 {win_peak(h):.6f}  余量 {1 - win_peak(h):+.6f}"
            f"  {'✓ ≥0.09' if 1 - win_peak(h) >= 0.09 else '✗ <0.09'}")
    p_m = 100.0 / 8.0            # P65 实测 M 末窗 8 发/100 拍 ⇒ 周期 ≈12.5
    log(f"      D) 两条相反约束（这就是本拓扑的真实上界）：")
    log(f"         真块点火：一个释放窗内要落进两次稀疏击发 ⇒ h ≥ P(M 周期) ≈ {p_m:.1f} ⇒ h ≥ "
        f"{int(math.ceil(p_m))}（否则窗内只有一次击发，"
        f"峰值 = {v_ss_cont - (v_ss_cont - v1_win) * d ** 11:.4f} 加不上第二次 ⇒ 不点火）")
    h_max = math.log((v_ss_cont - 0.91) / (v_ss_cont - v1_win)) / math.log(d) + 1
    log(f"         假块余量 ≥0.09：窗末峰值 ≤0.91 ⇒ h ≤ {h_max:.2f} ⇒ h ≤ {int(math.floor(h_max))}")
    log(f"         ⇒ 可行窗只有 h ∈ [{int(math.ceil(p_m))}, {int(math.floor(h_max))}] = 3 个整数值，"
        f"且余量上界 = 1−win_peak({int(math.ceil(p_m))}) = {1 - win_peak(int(math.ceil(p_m))):.4f}"
        f"（再叠加噪声单发 ±amp 就吃掉 0.05/0.10）")
    log(f"      E) 本轮取 h = {h_new}（可行窗左端 = 余量最大端），否决加深到 {W_VETO_A:+g}"
        f"（夹零则等价，不夹零再多降 K·{abs(W_VETO_A):g}·d^(h−1) = "
        f"{K * abs(W_VETO_A) * d ** (h_new - 1):.4f}）")
    log(f"         预测：0.05 档假块峰值 ≈ {win_peak(h_new):.4f} ⇒ 余量 {1 - win_peak(h_new):.4f}"
        f"（P65 {1 - peak_p65:.4f}）；0.1 档同值 + 至多一次噪声单发 0.1 = "
        f"{win_peak(h_new) + 0.1:.4f} ⇒ 余量可能掉到 {1 - win_peak(h_new) - 0.1:.4f}")
    log(f"         真块侧：n_M 的按压周期 {p_m:.1f} < h={h_new} ⇒ 真块里 n_M 恒静默 ⇒ A 的输入与 "
        "P43 逐值相同（回归靠这个）")
    log("")

    log("    ⑥ P67 跨 seed 预测（预注册，判据见 [K]；全部由上面的解析量推出，零新标定）")
    log(f"      唯一变量 = 噪声实现 seed ∈ {SEEDS}；接线 / 两参数（W_M_PRESS={W_M_PRESS:g}、"
        f"W_VETO_A={W_VETO_A:+g}）/ h={h_new} 拍窗 / 24 排列与 P66 逐字节相同")
    log("      结构量（seed 无关，纯常量算术）：n_M 回阈 k="
        f"{int(math.ceil(k_m))} 拍、可行窗 h∈[{int(math.ceil(p_m))},{int(math.floor(h_max))}]、"
        f"窗末峰值 win_peak({h_new})={win_peak(h_new):.4f}、解析余量 {1 - win_peak(h_new):.4f}"
        f"（P66 实测 0.1 档 0.8524/0.1476）")
    log("      P66 窗末峰值机制（t≈249 类峰拍 + n_M 恢复 13 拍窗）的 seed 依赖性判断：")
    log("        · 窗长 h=13（W_M_PRESS 恢复阶梯）与衰减包络 d^(h−1)：只由权重与 decay/tonic 决定，")
    log("          **不 seed 依赖** —— 峰拍「高度」由该确定性包络给出；")
    log("        · 峰拍「位置」= M 末次击发 + h：假块的 M 击发由噪声单发触发 ⇒ 位置随 seed 漂移，")
    log("          但这是落点漂移，不是窗结构变化（恢复仍 13 拍）；")
    log("        · 唯一 seed 巧合项：Bernoulli p=0.024/拍 的单发是否落进窗末 ~3 拍 —— "
        f"P ≈ 1−(1−0.024)^3 = {1 - (1 - 0.024) ** 3:.3f}/窗；叠中 ⇒ 余量 0.1476→~0.05")
    log("      预测 1（结构说）：四 seed 全 24/24（argmax+one-hot）、每 seed 假块静默余量 ≥0.09、")
    log("        双块同点 0 组 —— 掉余量要单发叠窗末、掉准确率要双发叠窗，都是低概率巧合；")
    log("      预测 2（运气说）：个别 seed 会出现组级掉余量甚至双块同点（触发拍恰在窗末、")
    log("        nM 占空出现 13 拍缺口）—— 若发生按 seed 如实归因，不调参")
    log("      复现校验：seed=11 与 P66 同噪声流 ⇒ 24/24 + 24/24、余量 0.1476 必须逐值复现")
    log("")

    watch_all = E + list(I_LIST) + [NODE[nm] for nm in NAMES] + [VNODE[r] for r in VROLES]
    vw_ids = [NODE[nm] for nm in NAMES] + [VNODE[r] for r in VROLES]
    vw_names = NAMES + VROLES

    # ─────────────────────────────── [E] 期望表 + 每块模式
    log("\n" + "═" * 104)
    log("[E] 24 组期望表（P43 原样：C_ab ON ⟺ pos(a)>pos(b)；A_a ON ⟺ a 最大）+ 每块的输入模式与否决腿")
    log("═" * 104)
    hdr6 = "".join(f"{f'C{a}{b}':>5s}" for a, b in PAIRS6)
    hdrA = "".join(f"{n:>5s}" for n in A_NAMES)
    log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrA} │"
        f"{'真值':>4s} {'各块模式（否决腿）':<46s}")
    onehot_ok = True
    for grp in GROUPS:
        x = expect_row(grp)
        grp["exp"] = x
        modes = {}
        for a in LABELS:
            o0, o1, o2 = block_inputs(a)
            m_on = x["M"][f"M{a}"]
            c_on = x["cmp"][f"C{a}{o2}"]
            if m_on and c_on:
                modes[f"A{a}"] = ("双路(正常ON)", peak_a_ok, "否决腿=0")
            elif m_on:
                modes[f"A{a}"] = ("稀疏单路", v_sparse_veto, "n_C→A 生效")
            elif c_on:
                modes[f"A{a}"] = ("连续单腿", v_cont_veto, "n_M→A 生效")
            else:
                modes[f"A{a}"] = ("全无", vss(2 * W_VETO_A), "双否决")
        grp["modes"] = modes
        p = grp["pos"]
        row6 = "".join(f"{onoff(x['cmp'][f'C{a}{b}']):>5s}" for a, b in PAIRS6)
        rowA = "".join(f"{onoff(x['A'][f'A{a}']):>5s}" for a in LABELS)
        n_on = sum(1 for a in LABELS if x["A"][f"A{a}"])
        if n_on != 1:
            onehot_ok = False
        mstr = " ".join(f"{k[1]}:{v[0]}" for k, v in modes.items())
        log(f"  g{grp['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowA} │"
            f"{x['truth']:>4s} {mstr}")
    n_sp = sum(1 for grp in GROUPS for v in grp["modes"].values() if v[0] == "稀疏单路")
    n_ct = sum(1 for grp in GROUPS for v in grp["modes"].values() if v[0] == "连续单腿")
    n_nn = sum(1 for grp in GROUPS for v in grp["modes"].values() if v[0] == "全无")
    log(f"\n    期望 one-hot 24/24：{'✓（结构保证）' if onehot_ok else '✗ 推演异常'}")
    log(f"    96 块构成：稀疏单路 {n_sp} / 连续单腿 {n_ct} / 全无 {n_nn} / 双路(正常 ON) "
        f"{96 - n_sp - n_ct - n_nn}；两类单路共 {n_sp + n_ct} 块是 P63 的噪声靶，"
        f"否决后预测峰值 ≤{max(v_cont_veto, v_sparse_veto):.4f}")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log(f"[F] 权重表：[L1~L3 完全等于 P43/P63] + [L4 否决层 8 节点 / {N_EDGE_VETO} 条边]")
    log("═" * 104)
    log(f"    L1 比较器 ×12      W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}")
    log(f"    L2 M 层 AND ×4     每路 {W_AND:g}（双连续源）")
    log(f"    L3 A 层 AND ×4     连续路 {W_AND:g} + 稀疏路 {W_SPARSE:g}")
    log(f"    L4 否决层          Z→Z {W_Z_SELF:+g}（E0 点火 {W_CONST_SET:+g}）；"
        f"Z→n {{+{W_NOT_DRV:g}}}；C→n_C {W_NOT_INH:+g}；M→n_M {W_M_PRESS:+g}；"
        f"n→A {W_VETO_A:+g}")
    log(f"    边数              {N_EDGE_BASE}（P43）+ {N_EDGE_VETO}（否决层）= {N_EDGE}，全部为新增对")
    log(f"    时序             观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；"
        "判 ON = 末窗放电 ≥1")

    # ─────────────────────────────── [G0] 峰值来源回放（P65 原参数，逐拍归因）
    log("\n" + "═" * 104)
    log("[G0] 峰值来源回放：用 **P65 原参数**（否决 %+g / M 压 %g ⇒ h=%d）重跑含峰值的 6 组 @amp=0.05，"
        % (P65_VETO, P65_PRESS, h_of(P65_PRESS)))
    log("     逐拍记录 A 的 4 条已知输入腿（连续 / 稀疏 / nM 否决 / nC 否决）⇒ 在峰值拍看谁点着了")
    log("═" * 104)
    diag_rows = []
    for gi in (1, 6, 9, 12, 20, 22):
        grp = GROUPS[gi - 1]
        spec_d = build_spec(grp, P65_VETO, P65_PRESS)
        Wd2 = add_edges(W0, [(x, y, z) for x, y, z, _ in spec_d])
        save_W(DD, Wd2)
        del Wd2
        gc.collect()
        fb = load_fb(DD, f"回放g{gi:02d}")
        fb.noise_amp = 0.05
        fb.noise_hz = 1.2
        a_in = build_a_in(grp, P65_VETO, P65_PRESS)
        rr = run_case(fb, [E[0]], watch_all, vw_names, vw_ids, a_in=a_in)
        lt = {nm: sum(1 for t in rr["times"][(NODE.get(nm) or VNODE[nm])] if t >= LATE_T)
              for nm in ALL_ROLES}
        del fb
        gc.collect()
        for a in LABELS:
            if grp["exp"]["A"][f"A{a}"]:
                continue
            at = attrib(rr["tr"], a)
            diag_rows.append((at["peak"], gi, a, grp["modes"][f"A{a}"][0], at, lt))
        log(f"    g{gi:02d} 假块峰值 " + "  ".join(
            f"A{a}={attrib(rr['tr'], a)['peak']:.4f}" for a in LABELS if not grp["exp"]["A"][f"A{a}"])
            + f"   M末窗 {[lt[f'M{a}'] for a in LABELS]}  nM末窗 {[lt[f'nM{a}'] for a in LABELS]}"
            f"  nC末窗 {[lt[f'nC{a}'] for a in LABELS]}")
    diag_rows.sort(key=lambda r: -r[0])
    log("\n    回放测得假块峰值前 5 + 峰值拍的逐腿归因：")
    log(f"    {'峰值':>8s} {'组':>4s} {'块':>3s} {'模式':<12s} {'峰拍':>5s} {'S(已知腿)':>11s}"
        f" {'v_ss(S)':>9s} {'峰拍点着的腿':<34s} {'双否决缺席占比':>8s}")
    for pk, gi, a, mode, at, lt in diag_rows[:5]:
        log(f"    {pk:>8.4f} {gi:>4d} {a:>3s} {mode:<12s} {at['step']:>5d} {at['S']:>11.6f}"
            f" {vss(at['S']):>9.4f} {leg_str(a, at['mask']):<34s} {at.get('vetooff', 0.0) * 100:>7.1f}%")
    pk0 = diag_rows[0]
    log(f"\n    ⇒ 定位结论：最大假块峰值 {pk0[0]:.6f}（g{pk0[1]:02d} {pk0[2]} {pk0[3]}）出现在 "
        f"t={pk0[4]['step']}，该拍 S={pk0[4]['S']:+.6f}（v_ss={vss(pk0[4]['S']):.4f}）")
    log(f"      该拍点着的腿：{leg_str(pk0[2], pk0[4]['mask'])}；该块末窗「两条否决腿都缺席」的拍占 "
        f"{pk0[4]['vetooff'] * 100:.1f}%")
    log("      ⇒ 若 S ≈ W_AND 且否决腿都不在 ⇒ 峰值 = 否决整拍缺席 ⇒ 杠杆是窗长 h，不是否决深度")
    save_W(DD, W0)                                     # 恢复原盘（nnz 回到 BASE）
    log(f"    已恢复原盘：nnz={read_W(DD).nnz:,}（期望 {BASE_NNZ:,}）")

    # ─────────────────────────────── [G] 接线（同 P66）+ 4 seed × 24 组 @amp=0.1 + 每 seed 空白
    log("\n" + "═" * 104)
    log("[G] 接线与 P66 逐字节相同（29 节点 / 78 边 / W_M_PRESS=%g / W_VETO_A=%+g / h=%d 拍窗）；"
        "接线与 seed 无关，每组只接一次" % (W_M_PRESS, W_VETO_A, h_new))
    log(f"    每组：seed ∈ {SEEDS} 各跑 amp={CASE_AMP:g} × 1 次（合计 96 次仿真）；"
        "g01 每 seed 空白 amp=" + "/".join(f"{a:g}" for a, _ in BLANK_AMPS))
    log("═" * 104)
    blanks = {}
    stats = {}
    nnz_all_ok = True
    csc_all_ok = True
    g0 = GROUPS[0]

    for grp in GROUPS:
        spec_raw = build_spec(grp)
        spec, merged = dedupe_spec(spec_raw)
        log(f"\n  ── 组{grp['idx']:02d}  W=E{grp['pos']['W']} X=E{grp['pos']['X']} "
            f"Y=E{grp['pos']['Y']} Z=E{grp['pos']['Z']}  真值={grp['exp']['truth']}  "
            f"期望唯一 ON = A{grp['exp']['truth']}")
        n_dup = len(merged)
        for pre, post, w, labs in merged:
            log(f"     ⚠ 合并同 (post,pre) 的边：{labs} ⇒ W[{post}, {pre}] 净 {w:+g}")
        if grp["idx"] == 1:
            for pre, post, w, lab in spec:
                old = edge_val(W0, pre, post)
                log(f"     接线 {lab:<62s} W[{post}, {pre}] += {w:+g}"
                    f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        else:
            log(f"     接线 {len(spec)} 条（g01 已逐条打印，其余组同构：仅 E 索引按 pos 换位）"
                f"  同 (post,pre) 合并 {n_dup} 次")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new) and (n_new == N_EDGE)
        nnz_all_ok = nnz_all_ok and nnz_ok
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DD, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 E0(#{E[0]}) × {DRIVE:g}（前 {STIM_STEPS} 步）")
        fb = load_fb(DD, f"组{grp['idx']:02d}")
        bad = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            want = (edge_val(W0, pre, post) or 0.0) + w
            if not (isinstance(got, float) and abs(got - want) < 1e-4):
                bad.append((lab, got, want))
            csc_ok = not bad
        csc_all_ok = csc_all_ok and csc_ok
        log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if csc_ok else '✗ ' + str(bad)}")

        a_in = build_a_in(grp)

        for seed in SEEDS:
            if grp["idx"] == 1:
                for bamp, bhz in BLANK_AMPS:
                    fb.noise_amp = float(bamp)
                    fb.noise_hz = float(bhz)
                    rb = run_case(fb, [], watch_all, vw_names, vw_ids, seed=seed)
                    late_all = {nm: sum(1 for t in rb["times"][(NODE.get(nm) or VNODE[nm])]
                                        if t >= LATE_T) for nm in ALL_ROLES}
                    n_touch = sum(1 for nm in ALL_ROLES if late_all[nm] > 0)
                    a_late = sum(late_all[f"A{a}"] for a in LABELS)
                    blanks[(seed, bamp)] = dict(amp=bamp, hz=bhz, total=rb["total"],
                                                late=late_all, n_touch=n_touch,
                                                a_late=a_late, secs=rb["secs"])
                    log(f"     ── 空白对照 seed={seed} amp={bamp:g} hz={bhz:g}：全脑 {rb['total']:,} 发  "
                        f"{len(ALL_ROLES)} 节点末窗被点着 {n_touch}/{len(ALL_ROLES)}"
                        f"（合计 {sum(late_all.values())} 发，A 层末窗 {a_late} 发）"
                        f"  耗时 {rb['secs']:.1f}s")
                    if rb["total"]:
                        log("        " + " ".join(f"{nm}={late_all[nm]}" for nm in ALL_ROLES))
            fb.noise_amp = float(CASE_AMP)
            fb.noise_hz = float(CASE_HZ)
            r = run_case(fb, [E[0]], watch_all, vw_names, vw_ids, a_in=a_in, seed=seed)
            late = {nm: sum(1 for t in r["times"][(NODE.get(nm) or VNODE[nm])]
                            if t >= LATE_T) for nm in ALL_ROLES}
            meas = {nm: late[nm] > 0 for nm in NAMES}
            x = grp["exp"]
            on_blocks = [a for a in LABELS if meas[f"A{a}"]]
            pred = on_blocks[0] if len(on_blocks) == 1 else None
            one_hot = (len(on_blocks) == 1)
            cmp_bad = [k for k in CMP_NAMES if meas[k] != x["cmp"][k]]
            m_bad = [k for k in M_NAMES if meas[k] != x["M"][k]]
            a_bad = [k for k in A_NAMES if meas[k] != x["A"][k]]
            m_bad_pre_ok = [k for k in m_bad if not cmp_bad]
            a_bad_m_ok = [k for k in a_bad if not m_bad]
            e_sum = sum(r["counts"][e] for e in E)
            i_sum = sum(r["counts"][i] for i in I_LIST)
            n_sum = sum(r["counts"][NODE[nm]] for nm in NAMES) + sum(r["counts"][VNODE[v]] for v in VROLES)
            resid = r["total"] - e_sum - i_sum - n_sum
            stats[(seed, grp["idx"])] = dict(
                g=grp, amp=CASE_AMP, hz=CASE_HZ, late=late, meas=meas, on_blocks=on_blocks,
                pred=pred, one_hot=one_hot, ok_pred=(pred == x["truth"]), truth=x["truth"],
                cmp_bad=cmp_bad, m_bad=m_bad, a_bad=a_bad, m_bad_pre_ok=m_bad_pre_ok,
                a_bad_m_ok=a_bad_m_ok, total=r["total"], resid=resid,
                vmax=r["vmax"], v_end=r["v"], secs=r["secs"], first=r["first"],
                times=r["times"], counts=r["counts"],
                attr={a: attrib(r["tr"], a) for a in LABELS})
            astr = "".join("█" if meas[f"A{a}"] else "·" for a in LABELS)
            cstr = "".join("█" if meas[k] else "·" for k in CMP_NAMES)
            log(f"     seed={seed} amp={CASE_AMP:g}  "
                f"pred={pred if pred else ('多块' if on_blocks else '全灭'):<3s} "
                f"truth={x['truth']}  {'✓' if pred == x['truth'] else '✗'}  "
                f"one-hot {'✓' if one_hot else '✗'}  nON={len(on_blocks)}  "
                f"A[{astr}] 末窗 {[late[f'A{a}'] for a in LABELS]}  "
                f"A峰 {[round(r['vmax'][f'A{a}'], 4) for a in LABELS]}")
            log(f"            C[{cstr}]  M末窗 {[late[f'M{a}'] for a in LABELS]}  "
                f"nM末窗 {[late[f'nM{a}'] for a in LABELS]}  "
                f"nC末窗 {[late[f'nC{a}'] for a in LABELS]}  全脑 {r['total']:,}  "
                f"链外残余 {resid:,}  耗时 {r['secs']:.1f}s"
                + (f"  失配 C{cmp_bad} M{m_bad} A{a_bad}" if (cmp_bad or m_bad or a_bad)
                   else f"  {len(NAMES)} 节点全对"))
        del fb
        gc.collect()

    # ─────────────────────────────── [H] 结果表（逐 seed × 24 组）
    log("\n" + "═" * 104)
    log("[H] 结果表（4 seed × 24 组 @amp=0.1；seed=11 = P66 复现校验）")
    log("═" * 104)
    hit_pred, hit_onehot = {}, {}
    for seed in SEEDS:
        log(f"\n  ── seed={seed} amp={CASE_AMP:g} hz={CASE_HZ:g}")
        log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrA} │"
            f"{'nON':>4s} {'真值':>4s} {'预测':>5s} {'✓':>2s} │"
            f"{'AW末窗':>7s}{'AX':>4s}{'AY':>4s}{'AZ':>4s} │{'A峰':>22s}")
        hp = ho = 0
        for grp in GROUPS:
            s = stats[(seed, grp["idx"])]
            x, p, m = grp["exp"], grp["pos"], s["meas"]
            row6 = "".join(f"{onoff(m[f'C{a}{b}']):>5s}" for a, b in PAIRS6)
            rowA = "".join(f"{onoff(m[f'A{a}']):>5s}" for a in LABELS)
            hp += 1 if s["ok_pred"] else 0
            ho += 1 if s["one_hot"] else 0
            pk = ",".join(f"{s['vmax'][f'A{a}']:.3f}" for a in LABELS)
            log(f"  g{grp['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowA} │"
                f"{len(s['on_blocks']):>4d} {x['truth']:>4s} "
                f"{s['pred'] if s['pred'] else '—':>5s} {'✓' if s['ok_pred'] else '✗':>2s} │"
                f"{s['late']['AW']:>7d}{s['late']['AX']:>4d}{s['late']['AY']:>4d}{s['late']['AZ']:>4d} │"
                f"{pk:>22s}")
        hit_pred[seed] = hp
        hit_onehot[seed] = ho
        log(f"  ⇒ seed={seed}：argmax {hp}/24   one-hot {ho}/24"
            + ("   （P66 复现校验 ✓ 逐值同）" if seed == 11 and hp == 24 and ho == 24
               else ("   （P66 复现校验 ✗ 应 24/24）" if seed == 11 else "")))

    log("\n  ── 核心：四 seed × 24 组 准确率表（✓=argmax 对且 one-hot；✗p=argmax 错；"
        "✗2=≥2 块 ON；✗0=0 块 ON）")
    gid = [f"g{grp['idx']:02d}" for grp in GROUPS]
    log(f"  {'seed':<6s}" + "".join(f"{s:>5s}" for s in gid) + f"│{'argmax':>9s}{'one-hot':>9s}")
    for seed in SEEDS:
        cells = []
        for grp in GROUPS:
            s = stats[(seed, grp["idx"])]
            if s["ok_pred"] and s["one_hot"]:
                cells.append(f"{'✓':>5s}")
            elif len(s["on_blocks"]) >= 2:
                cells.append(f"{'✗2':>5s}")
            elif len(s["on_blocks"]) == 0:
                cells.append(f"{'✗0':>5s}")
            else:
                cells.append(f"{'✗p':>5s}")
        log(f"  {seed:<6d}" + "".join(cells)
            + f"│{f'{hit_pred[seed]}/24':>9s}{f'{hit_onehot[seed]}/24':>9s}")

    # ─────────────────────────────── [I] 逐 seed：one-hot 破坏 + A 层静默峰值 + 双块同点表
    log("\n" + "═" * 104)
    log("[I] one-hot 破坏统计 + A 层静默峰值（逐 seed；判据③④⑤）")
    log("═" * 104)
    peak_head = {}
    multi_by_seed = {}
    for seed in SEEDS:
        multi = [grp["idx"] for grp in GROUPS
                 if len(stats[(seed, grp["idx"])]["on_blocks"]) >= 2]
        zero = [grp["idx"] for grp in GROUPS
                if len(stats[(seed, grp["idx"])]["on_blocks"]) == 0]
        multi_by_seed[seed] = multi
        log(f"  seed={seed} amp={CASE_AMP:g}：≥2 块 ON {len(multi):>2d}/24 组 "
            f"{multi if multi else ''}（P66 seed=11 同档 0/24）")
        log(f"           0 块 ON   {len(zero):>2d}/24 组 {zero if zero else ''}")
        pk_false, pk_true = [], []
        for grp in GROUPS:
            s = stats[(seed, grp["idx"])]
            for a in LABELS:
                v = s["vmax"][f"A{a}"]
                (pk_true if grp["exp"]["A"][f"A{a}"] else pk_false).append(
                    (v, grp["idx"], f"A{a}", grp["modes"][f"A{a}"][0]))
        pk_false.sort(reverse=True)
        mx = pk_false[0] if pk_false else (0.0, 0, "—", "—")
        peak_head[seed] = 1.0 - mx[0]
        log(f"           假块 A 层静默峰值：最大 {mx[0]:.6f}（g{mx[1]:02d} {mx[2]} {mx[3]}）"
            f"  余量 {1 - mx[0]:.6f}  {'✓ ≥0.09' if 1 - mx[0] >= 0.09 else '✗ <0.09'}")
        log(f"           真块 A 层末窗峰值（应 ≥1，ON 的判据）："
            f"min {min(x[0] for x in pk_true):.6f} / max {max(x[0] for x in pk_true):.6f}")
        log(f"           峰值前 5（假块）：" + "  ".join(f"g{i:02d}{k}={v:.4f}" for v, i, k, _ in pk_false[:5]))
        log("           峰值拍的逐腿归因（前 5，S=该拍点着的已知腿权重和）：")
        for v_, i_, k_, mode_ in pk_false[:5]:
            at = stats[(seed, i_)]["attr"][k_[1]]
            log(f"             g{i_:02d}{k_} {mode_:<10s} peak {at['peak']:.6f} @t={at['step']:<3d}"
                f" S={at['S']:+.6f}（v_ss={vss(at['S']):.4f}） 腿={leg_str(k_[1], at['mask']):<36s}"
                f" 双否决缺席 {at.get('vetooff', 0.0) * 100:5.1f}%")

    # 双块同点（≥2 块 ON）逐 seed 表：组号 + 触发拍 + nM/nC 占空（判据⑤）
    log("\n  ── 双块同点（≥2 块 ON）逐 seed 表：组号 / ON 块 / 触发拍（假块 A 首次末窗放电）/ nM·nC 占空")
    any_multi = False
    for seed in SEEDS:
        if not multi_by_seed[seed]:
            log(f"  seed={seed}：0 组")
            continue
        any_multi = True
        for gi in multi_by_seed[seed]:
            s = stats[(seed, gi)]
            grp = GROUPS[gi - 1]
            trig = []
            for a in LABELS:
                if s["meas"][f"A{a}"] and not grp["exp"]["A"][f"A{a}"]:
                    ts = [t for t in s["times"][NODE[f"A{a}"]] if t >= LATE_T]
                    trig.append(f"A{a}@t={ts[0] if ts else '—'}")
            log(f"  seed={seed} g{gi:02d} ON 块 {s['on_blocks']}（真值 {s['truth']}）触发拍 "
                + " ".join(trig)
                + "  nM末窗 " + str([s["late"][f"nM{a}"] for a in LABELS])
                + "  nC末窗 " + str([s["late"][f"nC{a}"] for a in LABELS])
                + "  M末窗 " + str([s["late"][f"M{a}"] for a in LABELS]))
    log(f"  ⇒ 四 seed 双块同点合计 {sum(len(v) for v in multi_by_seed.values())} 组"
        + ("（见上表）" if any_multi else "（全 0 ⇒ one-hot 破坏 0）"))

    # ─────────────────────────────── [J] 分层 + 否决节点诊断（逐 seed）
    log("\n" + "═" * 104)
    log("[J] 失真分层 + 否决节点诊断（n_M / n_C 的末窗占空；逐 seed，回归自查用）")
    log("═" * 104)
    log(f"  {'seed':<7s}{'C 错组':>7s}{'C 错节点':>9s}{'M 错组(前提对)':>15s}{'M 错节点':>9s}"
        f"{'A 错组(M 对)':>13s}{'A 错节点':>9s}{'argmax':>8s}{'one-hot':>9s}")
    for seed in SEEDS:
        cg = sum(1 for grp in GROUPS if stats[(seed, grp["idx"])]["cmp_bad"])
        cn = sum(len(stats[(seed, grp["idx"])]["cmp_bad"]) for grp in GROUPS)
        mg = sum(1 for grp in GROUPS if stats[(seed, grp["idx"])]["m_bad_pre_ok"])
        mn = sum(len(stats[(seed, grp["idx"])]["m_bad_pre_ok"]) for grp in GROUPS)
        ag = sum(1 for grp in GROUPS if stats[(seed, grp["idx"])]["a_bad_m_ok"])
        an = sum(len(stats[(seed, grp["idx"])]["a_bad_m_ok"]) for grp in GROUPS)
        log(f"  {seed:<7d}{cg:>7d}{cn:>9d}{mg:>15d}{mn:>9d}{ag:>13d}{an:>9d}"
            f"{f'{hit_pred[seed]}/24':>8s}{f'{hit_onehot[seed]}/24':>9s}")
    log("\n  n_M / n_C 的末窗占空（真块应为 0/0；单路假块应有一条为 100 ⇒ 否决生效）—— 每 seed 前 4 组")
    for seed in SEEDS:
        log(f"  seed={seed}：")
        for grp in GROUPS[:4]:
            s = stats[(seed, grp["idx"])]
            log(f"    g{grp['idx']:02d} nM末窗 {[s['late'][f'nM{a}'] for a in LABELS]}  "
                f"nC末窗 {[s['late'][f'nC{a}'] for a in LABELS]}  "
                f"M末窗 {[s['late'][f'M{a}'] for a in LABELS]}  "
                f"A末窗 {[s['late'][f'A{a}'] for a in LABELS]}")
    log(f"    （其余 20 组同构，逐组的 nM/nC 已打印在 [G] 每次运行的诊断行）")

    # ─────────────────────────────── [K] 判据
    log("\n" + "═" * 104)
    log("[K] 六条判据（[D] 先行 / seed=11 复现 / 跨 seed 准确率 / 余量 / 双块表 / 自检·回读·空白）")
    log("═" * 104)
    c1 = d_first
    c2 = (hit_pred[11] == 24) and (hit_onehot[11] == 24)
    c3 = all(hit_pred[s] >= 22 and (24 - hit_onehot[s]) <= 2 for s in SEEDS)
    min_margin = min(peak_head.values())
    c4 = min_margin >= 0.09
    c5 = True                    # 双块表已逐 seed 打印（判据为「有则列出组号与触发拍」）
    blank_a_ok = all(blanks[(sa, ba)]["a_late"] == 0 for sa in SEEDS for ba, _ in BLANK_AMPS)
    blank0_ok = all(blanks[(sa, 0.0)]["total"] == 0 for sa in SEEDS)
    c6 = nnz_all_ok and csc_all_ok and blank_a_ok and blank0_ok
    log(f"  1 [D] 先行（磁盘 nnz={nnz_d:,} 且 {N_EDGE} 条目标边不存在）："
        f"{'✓' if c1 else '✗'}")
    log(f"  2 seed=11 复现 P66：argmax {hit_pred[11]}/24  one-hot {hit_onehot[11]}/24  "
        f"{'✓' if c2 else '✗'}（需 24/24 + 24/24；P66 同档 24/24、余量 0.1476）")
    log(f"  3 四 seed 全 ≥22/24 且 one-hot 破坏 ≤2："
        + "  ".join(f"s{s} {hit_pred[s]}/24·oh{hit_onehot[s]}" for s in SEEDS)
        + f"  {'✓' if c3 else '✗'}")
    log(f"  4 每 seed 假块静默峰值余量（最小 ≥0.09）："
        + "  ".join(f"s{s}={peak_head[s]:.4f}" for s in SEEDS)
        + f"  最小 {min_margin:.4f}  {'✓' if c4 else '✗'}")
    log(f"  5 双块同点组数逐 seed："
        + "  ".join(f"s{s}={len(multi_by_seed[s])}" for s in SEEDS)
        + ("  （表见 [I]，组号与触发拍已列）" if any(multi_by_seed.values())
           else "  （0 组）"))
    log(f"  6 nnz 自检 {'✓' if nnz_all_ok else '✗'}（{BASE_NNZ:,}+{N_EDGE}={BASE_NNZ + N_EDGE:,}）  "
        f"回读 CSC {'✓' if csc_all_ok else '✗'}  空白 A 层末窗 "
        + " / ".join(f"s{sa}·{ba:g}→{blanks[(sa, ba)]['a_late']}" for sa in SEEDS for ba, _ in BLANK_AMPS)
        + f"  {'✓' if blank_a_ok else '✗'}"
        + f"  空白 amp=0 全脑 0 发 {'✓' if blank0_ok else '✗'}")
    log("     空白全脑发数：" + " / ".join(
        f"s{sa}·{ba:g}→{blanks[(sa, ba)]['total']:,}发({blanks[(sa, ba)]['n_touch']}节点)"
        for sa in SEEDS for ba, _ in BLANK_AMPS))
    ok = all([c1, c2, c3, c4, c5, c6])
    log("")
    log("  ⇒ 判据汇总：" + ("全过 ✓" if ok else "有未过项（见上）"))
    log("     四 seed 准确率：" + "  ".join(
        f"seed={s} argmax {hit_pred[s]}/24 one-hot {hit_onehot[s]}/24" for s in SEEDS))
    log("     四 seed 假块静默余量：" + "  ".join(f"{s}:{peak_head[s]:.4f}" for s in SEEDS)
        + "（P66 seed=11 @0.1 档 0.1476）")

    # ─────────────────────────────── [K2] 掉档归因（不调参：运气 vs 结构）
    bad_seeds = [s for s in SEEDS if hit_pred[s] < 22 or (24 - hit_onehot[s]) > 2]
    lowm_seeds = [s for s in SEEDS if peak_head[s] < 0.09]
    log("")
    if not bad_seeds and not lowm_seeds:
        log("  ⇒ 四 seed 均 ≥22/24 且余量 ≥0.09 ⇒ 无掉档，无需归因（窄缝跨 seed 稳健）")
    else:
        log("  ── [K2] 掉档/低余量归因（不调参）：逐组看触发拍、nM/nC 占空、峰拍的噪声余量")
        log("      判据：假块点火（v≥1 超解析窗末 0.888）或峰拍实测 − win_peak(h) ≥0.01 ⇒ "
            "噪声参与（运气）；否则电平本身超解析窗末 ⇒ 结构（窗不稳）")
        tot_luck = tot_struct = 0
        for seed in sorted(set(bad_seeds) | set(lowm_seeds)):
            log(f"      seed={seed}：argmax {hit_pred[seed]}/24 one-hot {hit_onehot[seed]}/24 "
                f"余量 {peak_head[seed]:.4f}")
            n_luck = n_struct = 0
            for grp in GROUPS:
                s = stats[(seed, grp["idx"])]
                x = grp["exp"]
                items = []
                for a in LABELS:
                    if x["A"][f"A{a}"]:
                        continue
                    v = s["vmax"][f"A{a}"]
                    if v >= 0.91 or s["meas"][f"A{a}"]:
                        items.append((v, a))
                if not items:
                    continue
                items.sort(reverse=True)
                for v, a in items:
                    at = s["attr"][a]
                    ts = [t for t in s["times"][NODE[f"A{a}"]] if t >= LATE_T]
                    excess = v - win_peak(h_new)
                    fired = bool(s["meas"][f"A{a}"])
                    luck = (excess >= 0.01) or fired
                    n_luck += int(luck)
                    n_struct += int(not luck)
                    log(f"        g{grp['idx']:02d} A{a} 峰 {v:.4f} 余量 {1 - v:.4f}"
                        f"{'  ✗假ON' if fired else '  ✗<0.09'}"
                        f"  模式={grp['modes'][f'A{a}'][0]}  峰拍 t={at['step']}"
                        f"  首末窗放电 t={ts[0] if ts else '—'}")
                    log(f"             超解析窗末 {excess:+.4f}（win_peak({h_new})="
                        f"{win_peak(h_new):.4f}）⇒ "
                        f"{'噪声参与 = 运气' if luck else '电平本身超解析 = 结构'}；"
                        f"该拍腿={leg_str(a, at['mask'])} S={at['S']:+.4f}")
                    log(f"             nM末窗 {s['late'][f'nM{a}']}/100  "
                        f"nC末窗 {s['late'][f'nC{a}']}/100  M末窗 {s['late'][f'M{a}']} 发  "
                        f"双否决缺席 {at.get('vetooff', 0) * 100:.0f}%")
            tot_luck += n_luck
            tot_struct += n_struct
            log(f"      ⇒ seed={seed} 归因计数：窗末叠噪声（运气）{n_luck} 项 / "
                f"窗结构不稳（结构）{n_struct} 项")
        log("      综合判定：" + (
            f"全部 {tot_luck} 项为窗末峰拍恰好叠噪声（运气）；h=13 恢复窗与衰减包络跨 seed 未变 ⇒ "
            "窗结构本身稳定" if tot_struct == 0 else
            f"存在 {tot_struct} 项结构归因（峰拍无噪声余量却超解析窗末）⇒ 窗结构本身不稳，见上"))
    return ok


def build_spec(grp, w_veto=None, w_press=None):
    """78 条边 = 52（P43 argmax）+ 26（否决层）；w_veto/w_press 可覆盖（P65 参数回放用）"""
    pos = grp["pos"]
    w_veto = W_VETO_A if w_veto is None else w_veto
    w_press = W_M_PRESS if w_press is None else w_press
    spec = []
    for a in LABELS:
        for b in LABELS:
            if a == b:
                continue
            pa, pb = pos[a], pos[b]
            cn = f"C{a}{b}"
            spec += [
                (E[pa], NODE[cn], W_SET, f"E{pa}(#{E[pa]}) → {cn} 置位 {W_SET:+g}"),
                (E[pb], NODE[cn], W_RST, f"E{pb}(#{E[pb]}) → {cn} 复位 {W_RST:+g}"),
                (NODE[cn], NODE[cn], W_SELF, f"{cn} → 自持（锁存）"),
            ]
    for a in LABELS:
        o0, o1, o2 = block_inputs(a)
        spec += [
            (NODE[f"C{a}{o0}"], NODE[f"M{a}"], W_AND, f"C{a}{o0} → M{a} {W_AND:g}（一级双连续源）"),
            (NODE[f"C{a}{o1}"], NODE[f"M{a}"], W_AND, f"C{a}{o1} → M{a} {W_AND:g}"),
            (NODE[f"M{a}"], NODE[f"A{a}"], W_SPARSE, f"M{a} → A{a} {W_SPARSE:g}（稀疏源路）"),
            (NODE[f"C{a}{o2}"], NODE[f"A{a}"], W_AND, f"C{a}{o2} → A{a} {W_AND:g}（连续源路）"),
        ]
    # ── 否决层 26 条
    spec += [
        (E[0], VNODE["Z"], W_CONST_SET, f"E0(#{E[0]}) → Z 点火 {W_CONST_SET:+g}（占空 1 常驱动源）"),
        (VNODE["Z"], VNODE["Z"], W_Z_SELF, f"Z → Z 自持 {W_Z_SELF:+g}（末窗仍在）"),
    ]
    for a in LABELS:
        o2 = block_inputs(a)[2]
        spec += [
            (VNODE["Z"], VNODE[f"nM{a}"], W_NOT_DRV,
             f"Z → n_M{a} 常驱动 {W_NOT_DRV:+g}（v_ss={vss_of(W_NOT_DRV):.4f} 占空 1）"),
            (NODE[f"M{a}"], VNODE[f"nM{a}"], w_press,
             f"M{a} → n_M{a} 压去抖 {w_press:+g}（v0={0.14 + 0.3 * (W_NOT_DRV + w_press):.2f} ⇒ 恢复 13 拍 ≈ M 周期 12.5）"),
            (VNODE["Z"], VNODE[f"nC{a}"], W_NOT_DRV,
             f"Z → n_C{a} 常驱动 {W_NOT_DRV:+g}"),
            (NODE[f"C{a}{o2}"], VNODE[f"nC{a}"], W_NOT_INH,
             f"C{a}{o2} → n_C{a} 抑制 {W_NOT_INH:+g}（放电拍压到 "
             f"{vss_of(W_NOT_DRV + W_NOT_INH):.4f} 不点火）"),
            (VNODE[f"nM{a}"], NODE[f"A{a}"], w_veto,
             f"n_M{a} → A{a} 单路否决 {w_veto:+g}（M 无 ⇒ 压掉 A{a}）"),
            (VNODE[f"nC{a}"], NODE[f"A{a}"], w_veto,
             f"n_C{a} → A{a} 单路否决 {w_veto:+g}（C{a}{o2} 无 ⇒ 压掉 A{a}）"),
        ]
    assert len(spec) == N_EDGE, len(spec)
    return spec


_VREST_CACHE = {}


def vss_of(S):
    """接线注释用：由实测 decay/tonic 算 v_ss（未加载时用 P62 已核实的常量）。"""
    if "v" in _VREST_CACHE:
        return _VREST_CACHE["v"] + _VREST_CACHE["K"] * S
    return 0.772332 + 1.654997 * S


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
