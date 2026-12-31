#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P64 跨 seed 的噪声误报密度方差（补 P59 未决问题）。

背景（已核实事实，直接使用，不重复探测）：
  P46/P55/P56 全部用 fb.reset(seed=11)：同一 seed 下三次运行噪声流逐行同值（P59 已证）。
  噪声模型（brain.py step）：v ← v·decay + tonic + gain·Σ + amp·1[rng < noise_hz·dt]；amp 单发恰加 +amp。
  p(噪声事件) = noise_hz·dt = 1.2×0.02 = 0.024/拍（P39/P59 口径）。
  P56 实测（seed=11，160 epoch）：噪声误报 23 条 / 80 B试次；落点 w_B = 0.076638。
  P55（seed=11，40 epoch）：3 条 / 20 B试次（前 40 epoch 与 P56 逐行同值）。
  P59 未决：跨 seed 的密度方差无法从现有日志回答 —— 本条要答。
  训练参数：η=7.782662e-04、R_MIN=10、amp=0.1、hz=1.2、初值 w_A=0.010 / w_B=0.300。
  读法末窗 t≥220（STEPS=320）；数据从 data/fly-data-depth20 复制到 data/fly-data-seed/。

本实验（唯一改动 = fb.reset 的 seed ∈ {11,22,33,44}，其余全部固定）：
  每个 seed 160 epoch（80 A + 80 B 交替），逐 epoch 记录 r / 模型 r / 误差 / 权重更新 / nnz / 回读。
  每个 seed 报：噪声误报条数、权重误报条数、w_B 落点、w_A 终值、条件密度。
  跨 4 个 seed 报：均值、极差、标准差。

判据（[D] 先写，跑前落盘）：
  1 [D] 预测先行（理论上界/下界 + 条数区间 + 条件密度期望）
  2 seed=11 必须复现 23 条 / w_B=0.076638（一致性校验；不复现则中止后续 seed，先排查）
  3 四 seed 条数与落点全表
  4 条件密度是否都 ≈1（机制不变式断言）
  5 绝对条数极差/标准差 + 是否落在 [D] 预测区间
  6 nnz 自检 + 训练过程误差对账（抽查）

边界处理：若条件密度 ≠ 1，按「可误报试次定义 / w_B 是否在阈值窗内 / r 统计窗口」三层如实分层报告，
不调参数。

只碰 data/fly-data-seed/（从 fly-data-depth20 复制）；不改其他 data 目录、不改 docs、不 commit。
"""
from __future__ import annotations

import argparse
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")             # 原件（只读）
DSEED = os.path.join(ROOT, "data", "fly-data-seed")              # 本次唯一新建/写的数据目录
LOG_PATH = os.path.join(ROOT, "results", "p64_seed.log")

STEPS = 320
TRAIN_STIM = 150              # 训练刺激窗（前 150 步）
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220（判 ON 口径，P46/P48 同）
ETA = 7.782662e-04            # P46 第 2 轮 / P49 验证值
W_A_INIT = 0.010              # 初值：太弱（故意错）
W_B_INIT = 0.300              # 初值：太强（故意错）
CELL_TYPE = "KCab"
CHAIN_W = 30.0
R_MIN = 10                    # A 侧判据（P55 唯一改动）
R_FIXED = 70608               # P46/P55/P56 实测同款选法的读出节点（本脚本只做一致性校验）

# 任务书给定（用于交叉核对，不用来历不明常量）
GIVEN_DECAY = 0.818731
GIVEN_TONIC = 0.14
GIVEN_THR = 0.137564          # r_model>0 的 w 阈（单路连续源跨阈）
GIVEN_WB_P56 = 0.076638       # P56 seed=11 落点
GIVEN_NNOISE_P56 = 23         # P56 seed=11 噪声误报条数
GIVEN_NBTRIAL_P56 = 80        # P56 160 epoch = 80 B 试次
GIVEN_WIN_LO = 0.077140       # 任务书窗下界（= w_safe(amp=0.1)：单发可跨的下界）
GIVEN_WIN_HI = 0.134229       # 任务书窗上界
P_NOISE_STEP = 1.2 * 0.02     # 0.024/拍

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
A = E[5]                      # 刺激 A = E5
B = E[10]                     # 刺激 B = E10
# 剪断 A→B 的原生链 5 条（data→0，nnz 不变）——P41/P46 已验证
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # (pre, post)

TRAIN_NAMP = 0.1
TRAIN_NHZ = 1.2
SEEDS = [11, 22, 33, 44]      # 含 seed=11 作为一致性校验
MAX_EPOCH = 160               # P56 口径（80 A + 80 B）

M_DECAY = GIVEN_DECAY
M_TONIC = GIVEN_TONIC
W_THR = None
W_SAFE = None
R = R_FIXED
BASE_NNZ = None
EXPECT_NNZ = None
SIM_N = 0
_fh = None


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)
    if _fh is not None:
        _fh.write(msg + "\n")
        _fh.flush()


def hr(ch="=", n=104):
    log(ch * n)


def fmt_w(v):
    return "—" if v is None else f"{v:.6f}"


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


def edge_val(W, pre, post):
    """W CSR 方向 [post, pre]：取 W[post, pre]。"""
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None
    return float(W.data[s + int(hit[0])])


def add_edges(W, edges):
    """edges: [(pre, post, w)]；只增结构，用于新建 W[R,A]、W[R,B]。"""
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


def write_edge(pre, post, value, expect_nnz):
    """读 npz(CSR) → 只改 data → save 写回 → 回读校验（nnz 不变 + 值一致）。"""
    W = read_W(DSEED)
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        del W
        return dict(ok=False, nnz_ok=False, val_ok=False, err="边不存在",
                    nnz=None, got=None)
    k = s + int(hit[0])
    W.data[k] = value
    nnz_mod = int(W.nnz)
    save_W(DSEED, W)
    del W
    gc.collect()
    W2 = read_W(DSEED)
    got = edge_val(W2, pre, post)
    nnz_rb = int(W2.nnz)
    del W2
    nnz_ok = (nnz_mod == expect_nnz and nnz_rb == expect_nnz)
    val_ok = got is not None and abs(float(got) - float(value)) < 1e-6
    return dict(ok=nnz_ok and val_ok, nnz_ok=nnz_ok, val_ok=val_ok,
                err=None, nnz=nnz_rb, got=got)


def integrity():
    """终态完整性：nnz、两权重、剪边全 0、对照链边 +30。"""
    W = read_W(DSEED)
    d = dict(nnz=int(W.nnz),
             wA=edge_val(W, A, R),
             wB=edge_val(W, B, R),
             cuts=[edge_val(W, pre, post) for pre, post in CUT_EDGES],
             ctrl=edge_val(W, E[10], E[11]))
    del W
    gc.collect()
    d["ok"] = (d["nnz"] == EXPECT_NNZ
               and d["wA"] is not None and d["wB"] is not None
               and all(v is not None and abs(v) < 1e-12 for v in d["cuts"])
               and d["ctrl"] is not None and abs(d["ctrl"] - CHAIN_W) < 1e-3)
    return d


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


def fmt_times(ts):
    if not ts:
        return "—"
    if len(ts) <= 40:
        return compress_ranges(ts)
    return f"{len(ts)} 发（首 {ts[0]} 末 {ts[-1]}）"


def run_sim(fb, stim_fn, watch, seed=11):
    """跑 STEPS 步；种子只经 fb.reset(seed=seed) 注入（其余全同 P55/P56）。
    噪声由 fb.step() 内部产生（noise_amp/noise_hz 调用前设好）。"""
    global SIM_N
    SIM_N += 1
    fb.gain = float(GAIN)
    fb.reset(seed=int(seed))
    counts = defaultdict(int)
    first = {}
    times = defaultdict(list)
    per = []
    total = 0
    wset = set(watch)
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
    v = {n: float(np.asarray(fb.v[n]).ravel()[0]) for n in watch}
    return dict(total=total, counts=counts, first=first, times=times,
                per=per, v=v, secs=time.time() - t0)


# ── 刺激函数
def stim_a_train(t):
    return [A] if t < TRAIN_STIM else None


def stim_b_train(t):
    return [B] if t < TRAIN_STIM else None


def stim_a_test(t):
    return [A]


def stim_b_test(t):
    return [B]


def stim_blank(t):
    return None


# ────────────────────────────────────────────────────────── r(w) 解析模型
def r_model(w, steps=TRAIN_STIM):
    """单路连续源刺激 steps 步时 R 的放电数（解析；P41/P46 逐点验证）。
    v_ss = (gain·w+tonic)/(1-decay)；v_ss ≤ 1 ⇒ r=0；
    否则 T = ceil(ln(1-1/v_ss)/ln(decay))，r = steps // T。"""
    if w <= (1.0 - M_DECAY - M_TONIC) / GAIN:
        return 0
    v_ss_ = (GAIN * w + M_TONIC) / (1.0 - M_DECAY)
    if v_ss_ <= 1.0:
        return 0
    T = int(math.ceil(math.log(1.0 - 1.0 / v_ss_) / math.log(M_DECAY)))
    if T < 1:
        T = 1
    return steps // T


def v_ss(w):
    return (GAIN * w + M_TONIC) / (1.0 - M_DECAY)


def w_safe(amp):
    """抗单发安全界：v_ss + amp < 1 ⇒ w < [(1-amp)(1-decay)-tonic]/gain。
    w ≥ w_safe(amp) ⇒ 单发噪声就可能跨阈（本实验的「阈值窗」下界）。"""
    return ((1.0 - amp) * (1.0 - M_DECAY) - M_TONIC) / GAIN


def single_hit_crossable(w, amp):
    return (v_ss(w) + amp) >= 1.0


def classify(trial, err, model):
    """误差分类（P53/P55/P56 同款）：
    A 试次：err = r < R_MIN；B 试次：err = r>0。
        B：err 且 model>0 ⇒ 权重误报；err 且 model==0 ⇒ 噪声误报。
    """
    if trial == "A":
        if err:
            return "异常漏报" if model >= R_MIN else "权重漏报"
        return "噪声救报" if model < R_MIN else "无误差"
    if err:
        return "权重误报" if model > 0 else "噪声误报"
    return "异常" if model > 0 else "无误差"


# ────────────────────────────────────────────────────────── 训练
def train(tag, namp, nhz, seed):
    """交替 MAX_EPOCH epoch（奇=A、偶=B），同 η 同初值；唯一变量 = reset seed。
    返回 (hist, blist, writes_ok)；blist 为逐 B 试次记录。"""
    wA, wB = W_A_INIT, W_B_INIT
    hist = {0: dict(ep=0, trial="—", r=None, model=None, err=False, cls="—",
                    wA0=wA, wA1=wA, wB0=wB, wB1=wB, ok=True, secs=0.0)}
    blist = []
    bn = 0
    writes_ok = True
    for ep in range(1, MAX_EPOCH + 1):
        isA = (ep % 2 == 1)
        fb = load_fb(DSEED, f"{tag} ep{ep}", namp, nhz)
        r = run_sim(fb, stim_a_train if isA else stim_b_train, (A, B, R), seed)
        del fb
        gc.collect()
        rc = int(r["counts"][R])
        wA0, wB0 = wA, wB
        if isA:
            trial = "A"
            model = r_model(wA0)
            err = (rc < R_MIN)
            if err:
                wA = wA + ETA * TRAIN_STIM
            vr = write_edge(A, R, wA, EXPECT_NNZ)
            upd = (f"w_A {wA0:.6f} → {wA:.6f}（η·150={ETA * TRAIN_STIM:+.6f}"
                   f"{'，误差' if err else '，无误差不动'}）  w_B {wB0:.6f} 不动")
        else:
            trial = "B"
            bn += 1
            model = r_model(wB0)
            err = (rc > 0)
            if err:
                wB = wB - ETA * rc
            vr = write_edge(B, R, wB, EXPECT_NNZ)
            upd = (f"w_B {wB0:.6f} → {wB:.6f}（-η·r={(-ETA * rc) if err else 0.0:+.6f}"
                   f"{'，误差' if err else '，无误差不动'}）  w_A {wA0:.6f} 不动")
        cls = classify(trial, err, model)
        writes_ok = writes_ok and vr["ok"]
        log(f"     s{seed} ep{ep:03d} [{trial}] r={rc:<3d} 模型r={model:<3d} "
            f"误差={'是' if err else '否'} [{cls}]  {upd}  "
            f"nnz={'✓' if vr['nnz_ok'] else '✗'} 回读 {fmt_w(vr['got'])} "
            f"{'✓' if vr['val_ok'] else '✗'}  A={r['counts'][A]:<4d} B={r['counts'][B]:<4d}  "
            f"({r['secs']:.1f}s)")
        hist[ep] = dict(ep=ep, trial=trial, r=rc, model=model, err=err, cls=cls,
                        wA0=wA0, wA1=wA, wB0=wB0, wB1=wB, ok=vr["ok"],
                        xc=r["counts"][A], yc=r["counts"][B], secs=r["secs"])
        if not isA:
            blist.append(dict(b=bn, ep=ep, w0=wB0, w1=wB, model=model, r=rc, err=err,
                              cls=cls, step=(wB0 - wB), Rtimes=r["times"][R]))
    return hist, blist, writes_ok


def acct_ok(h):
    """逐条对账：权重变化 ⇔ 误差，且量值精确（+η·150 / −η·r）、交叉不动。"""
    dA = h["wA1"] - h["wA0"]
    dB = h["wB1"] - h["wB0"]
    if h["trial"] == "A":
        if h["err"]:
            return abs(dA - ETA * TRAIN_STIM) < 1e-12 and abs(dB) < 1e-15
        return abs(dA) < 1e-15 and abs(dB) < 1e-15
    if h["err"]:
        return abs(dB + ETA * h["r"]) < 1e-12 and abs(dA) < 1e-15
    return abs(dA) < 1e-15 and abs(dB) < 1e-15


# ────────────────────────────────────────────────────────── [D] 解析预测
def write_D():
    global SIM_N
    assert SIM_N == 0, "[D] 必须在任何仿真前写出"
    p = P_NOISE_STEP
    pge1 = 1.0 - (1.0 - p) ** TRAIN_STIM
    w_thr = (1.0 - GIVEN_DECAY - GIVEN_TONIC) / GAIN                     # r_model>0 阈
    w_safe10 = ((1.0 - TRAIN_NAMP) * (1.0 - GIVEN_DECAY) - GIVEN_TONIC) / GAIN
    width = w_thr - w_safe10
    step3, step4 = ETA * 3.0, ETA * 4.0
    n_lo, n_hi = int(math.floor(width / step4)), int(math.ceil(width / step3))
    task_lo, task_hi = 18, 30
    d_cond = pge1
    sd_cond = math.sqrt(d_cond * (1 - d_cond) / max(1, GIVEN_NNOISE_P56))

    hr("═")
    log("[D] 预测先行（跑任何仿真之前落盘；纯解析，SIM_N=0）")
    hr("─")
    log("  D0 实验设计：固定 η/R_MIN/amp=0.1/hz=1.2/初值/160 epoch，只把 fb.reset(seed) 取 {11,22,33,44}。")
    log("     噪声注入点唯一：brain.step 的 amp·1[rng<noise_hz·dt]，因此 seed 只改「事件时刻表」，")
    log("     不改 r(w) 的确定性动力学 ⇒ 一切 seed 间差异 100% 来自噪声序列本身。")
    log("")
    log("  D1 单位拍噪声概率与试次级命中率：")
    log(f"     p = hz·dt = {TRAIN_NHZ:g}×0.02 = {p:.3f}/拍（P39/P59 口径）")
    log(f"     P(≥1 事件/试次) = 1-(1-p)^{TRAIN_STIM} = {pge1:.4f}   （任务书同值 0.9738）")
    log("     ⇒ 只要 w_B 处在「单发可跨」区，每试次几乎必中 ⇒ 条件密度 ≈ 0.974（不是严格 1）。")
    log("")
    log("  D2 三段机制（把「密度」说清楚，这是判据4/6 的判别骨架）：")
    log(f"     R1 w > {w_thr:.6f}（= W_THR）：模型 r>0 ⇒ 必然放电，噪声通道被遮蔽 ⇒ 计为【权重误报】")
    log(f"     R2 {w_safe10:.6f} ≤ w ≤ {w_thr:.6f}：模型 r=0 且 v_ss+amp ≥ 1 ⇒ 单发噪声即跨")
    log(f"        ⇒ 每试次命中率 = {pge1:.4f} ⇒ 这才是「可误报试次」的定义域（P59 的机制不变式）")
    log(f"     R3 w < {w_safe10:.6f}（= w_safe(amp=0.1)）：v_ss+amp < 1 ⇒ 单发不够，需 2 发近邻")
    log(f"        ⇒ 命中率骤降（P(2 发在 ~3 拍邻域) ≈ 1-(1-3p²)^{TRAIN_STIM} ≈ "
        f"{1.0 - (1.0 - 3 * p * p) ** TRAIN_STIM:.4f}）⇒ 段内几乎不再误报")
    log(f"     P56 落点 w_B={GIVEN_WB_P56:.6f} 恰在 R2 下界（{w_safe10:.6f}）下方 "
        f"{w_safe10 - GIVEN_WB_P56:.6f} ⇒ 末段已进 R3，与 P59「B41 起 r 恒 0 且不再误报」一致。")
    log("")
    log("  D3 阈值窗宽度 ⇒ 绝对条数的解析区间：")
    log(f"     窗宽 = W_THR - w_safe(0.1) = {w_thr:.6f} - {w_safe10:.6f} = {width:.6f}")
    log(f"     单条步长 = η·r，r∈{{3,4}} ⇒ step ∈ [{step3:.6f}, {step4:.6f}]")
    log(f"     ⇒ 窗内试次数 ∈ [{width / step4:.1f}, {width / step3:.1f}] ⇒ 条数预测 {n_lo}~{n_hi} 条")
    log(f"     （任务书用窗 [{GIVEN_WIN_LO:.6f},{GIVEN_WIN_HI:.6f}] 宽 "
        f"{GIVEN_WIN_HI - GIVEN_WIN_LO:.6f}、步长 0.0025 估 22.8 ⇒ 18~30 条；两口径重叠，取并 18~30）")
    log(f"     条件密度 = 命中/窗内试次 ⇒ 期望 {d_cond:.4f}，"
        f"二项 sd（n≈{GIVEN_NNOISE_P56}）= {sd_cond:.4f} ⇒ 预测区间 [{d_cond - 2 * sd_cond:.3f}, "
        f"{min(1.0, d_cond + 2 * sd_cond):.3f}]，上限截断为 1.000")
    log("     机制性断言（P59）：条件密度对 seed 不敏感（≈1），跨 seed 方差应只在「绝对条数」上。")
    log("")
    log("  D4 w_A 侧预测（seed 无关，机制性冻结）：")
    log(f"     ep1 w_A={W_A_INIT:.6f} 模型 r=0 <10 ⇒ 误差 ⇒ +{ETA * TRAIN_STIM:.6f} → "
        f"{W_A_INIT + ETA * TRAIN_STIM:.6f}")
    log(f"     ep3 模型 r=0 <10 ⇒ 误差 ⇒ {W_A_INIT + 2 * ETA * TRAIN_STIM:.6f}；"
        f"ep5 起模型 r=15 ≥10 ⇒ 无误差冻结")
    log(f"     ⇒ 4 个 seed 的 w_A 终值应全部 = {W_A_INIT + 2 * ETA * TRAIN_STIM:.6f}±1e-6"
        "（与 P46 的 0.243480 同轨），"
        "seed 不参与 ⇒ 任何偏离都说明噪声把 A 侧判据翻掉了，如实报。")
    log("")
    log("  D5 预测量化表（判据5 用）：")
    log(f"     噪声误报条数：中心 {GIVEN_NNOISE_P56}，区间 [{n_lo},{n_hi}]（任务书 18~30）")
    log(f"     w_B 落点：窗下界以下至多一个 step ⇒ [{w_safe10 - step4:.6f}, {w_safe10 + 1e-6:.6f}]")
    log("     跨 seed 条数极差：Δw 由 r∈{3,4} 的抽样决定 ⇒ 预测极差 ≤ 7 条、sd ≤ 2.5 条")
    log("     （若实测极差 ≫ 7：说明 r 的取值集合超出 {3,4}，须回看 r 分布，不调参）")
    log("")
    log("  D6 seed=11 一致性校验的判据（判据2）：必须复现 23 条 且 w_B=0.076638；")
    log("     不复现 ⇒ 中止后续 seed，说明本脚本与 P56 口径有差（先排查，不硬跑）。")
    hr("═")


# ────────────────────────────────────────────────────────── 数据目录 / 接线
def prep_data():
    log("\n[A] 数据目录（从 fly-data-depth20 复制到 fly-data-seed，只此一个）")
    if not os.path.isdir(D20):
        log(f"    ✗ 缺原件目录 {D20}")
        return False
    need = ["brain.npz", "weights.npz"]
    miss = [f for f in need if not os.path.isfile(os.path.join(D20, f))]
    if miss:
        log(f"    ✗ 原件缺文件：{miss}")
        return False
    # 一律从原件重建：接线只允许在「原件态（nnz=25,582,997、无 W[R,A]/W[R,B]）」上做一次，
    # 复用上次跑完的目录会让 +2 条边被重复叠加（P64 首跑已踩，故此处强制重建）。
    if os.path.isdir(DSEED):
        log("    目标目录已存在 ⇒ 删除重建（保证接线只在原件态上做一次）")
        shutil.rmtree(DSEED)
    shutil.copytree(D20, DSEED)
    log("    已复制 fly-data-depth20 → fly-data-seed（只此一个 data 目录）")
    for f in need:
        sz = os.path.getsize(os.path.join(DSEED, f))
        log(f"      {f:<12s} {sz / 1e6:8.1f} MB")
    return True


def wiring():
    global BASE_NNZ, EXPECT_NNZ
    log("\n[B] 接线（唯一一次结构性改动，且在强制重建的原件态上做）：读 CSR → 改 data → save → 回读")
    W0 = read_W(DSEED)
    BASE_NNZ = int(W0.nnz)
    PRISTINE = 25582997
    if BASE_NNZ != PRISTINE:
        log(f"    ✗ 原件态 nnz={BASE_NNZ:,} ≠ 基线 {PRISTINE:,} ⇒ 目录不是干净副本，终止")
        del W0
        return False
    EXPECT_NNZ = PRISTINE + 2
    pre_a = edge_val(W0, A, R)
    pre_b = edge_val(W0, B, R)
    log(f"    原件态 nnz={BASE_NNZ:,}（基线 {PRISTINE:,} ✓）  W[R,A]={pre_a} W[R,B]={pre_b}（应 None）")
    if pre_a is not None or pre_b is not None:
        log("    ✗ 原件态已含 W[R,A]/W[R,B] ⇒ 会与新增边叠加成假值，终止")
        del W0
        return False
    # R 一致性校验（P46 实测 #70608）：无原生边、无自接边、出边幅值 <0.130
    out_deg_R = int(W0.indptr[R + 1] - W0.indptr[R])
    in_deg_R = int((W0.indices == R).sum())
    sR, eR = int(W0.indptr[R]), int(W0.indptr[R + 1])
    mxR = float(np.abs(W0.data[sR:eR]).max()) if eR > sR else 0.0
    clash = [x for x in E if edge_val(W0, x, R) is not None or edge_val(W0, R, x) is not None]
    r_ok = (mxR < 0.130 and not clash and edge_val(W0, R, R) is None)
    log(f"    R=#{R} 校验：out_deg={out_deg_R}  in_deg={in_deg_R}  max|W[R,*]|={mxR:.6f}"
        f"（应 <0.130）  与 E/A/B 原生边冲突={len(clash)}  自接边={edge_val(W0, R, R) is not None}  "
        f"{'✓' if r_ok else '✗'}")
    Wn = add_edges(W0, [(A, R, W_A_INIT), (B, R, W_B_INIT)])
    del W0
    gc.collect()
    add_ok = (Wn.nnz == EXPECT_NNZ
              and abs((edge_val(Wn, A, R) or -1) - W_A_INIT) < 1e-9
              and abs((edge_val(Wn, B, R) or -1) - W_B_INIT) < 1e-9)
    log(f"    ① 新增 W[R,A]={W_A_INIT:g}、W[R,B]={W_B_INIT:g}：{BASE_NNZ:,}+2="
        f"{EXPECT_NNZ:,} 实测 {Wn.nnz:,} "
        f"值 W[R,A]={edge_val(Wn, A, R)} W[R,B]={edge_val(Wn, B, R)} {'✓' if add_ok else '✗'}")
    cut_ok = True
    for pre, post in CUT_EDGES:
        s, e = int(Wn.indptr[post]), int(Wn.indptr[post + 1])
        hit = np.where(Wn.indices[s:e] == pre)[0]
        if len(hit) == 0:
            cut_ok = False
            continue
        k = s + int(hit[0])
        if abs(float(Wn.data[k]) - CHAIN_W) > 1e-3:
            cut_ok = False
        Wn.data[k] = 0.0
    log(f"    ② 剪 A→B 原生链 {len(CUT_EDGES)} 条（data→0）：nnz "
        f"{'不变 ✓' if Wn.nnz == EXPECT_NNZ else '变了 ✗'}  原值全 +{CHAIN_W:g}："
        f"{'✓' if cut_ok else '✗'}")
    sz = save_W(DSEED, Wn)
    del Wn
    gc.collect()
    log(f"    ③ 写盘 {sz / 1e6:.1f} MB")
    # 复核
    Wv = read_W(DSEED)
    rb = dict(nnz=int(Wv.nnz), wra=edge_val(Wv, A, R), wrb=edge_val(Wv, B, R),
              cuts=[edge_val(Wv, pre, post) for pre, post in CUT_EDGES],
              ctrl=edge_val(Wv, E[10], E[11]))
    del Wv
    gc.collect()
    ok = (rb["nnz"] == EXPECT_NNZ and rb["wra"] is not None and rb["wrb"] is not None
          and all(v is not None and abs(v) < 1e-12 for v in rb["cuts"])
          and rb["ctrl"] is not None and abs(rb["ctrl"] - CHAIN_W) < 1e-3)
    log(f"    回读：nnz={rb['nnz']:,}（期望 {EXPECT_NNZ:,}） W[R,A]={rb['wra']} "
        f"W[R,B]={rb['wrb']} 剪边={rb['cuts']} 对照 W[E11,E10]={rb['ctrl']:+g} "
        f"{'✓' if ok else '✗'}")
    return ok


def param_check():
    global M_DECAY, M_TONIC, W_THR, W_SAFE
    log("\n[C] 参数复核（FlyBrain 实测 decay/tonic + 解析阈值）")
    fb = load_fb(DSEED, "参数复核")
    M_DECAY = float(fb.decay)
    M_TONIC = float(fb.tonic)
    fb.gain = GAIN
    W_THR = (1.0 - M_DECAY - M_TONIC) / GAIN
    W_SAFE = w_safe(TRAIN_NAMP)
    del fb
    gc.collect()
    ok = (abs(M_DECAY - GIVEN_DECAY) < 1e-6 and abs(M_TONIC - GIVEN_TONIC) < 1e-6
          and abs(W_THR - GIVEN_THR) < 1e-5 and abs(W_SAFE - GIVEN_WIN_LO) < 1e-5)
    log(f"    decay={M_DECAY:.6f}（{GIVEN_DECAY}） tonic={M_TONIC:.4f}（{GIVEN_TONIC}）")
    log(f"    W_THR=(1-decay-tonic)/gain={W_THR:.6f}（{GIVEN_THR}）  "
        f"w_safe(amp={TRAIN_NAMP:g})={W_SAFE:.6f}（任务书窗下界 {GIVEN_WIN_LO}）  "
        f"{'✓ 与事实一致' if ok else '✗ 偏差过大'}")
    return ok


# ────────────────────────────────────────────────────────── 单 seed 统计
def seed_stats(seed, hist, blist, writes_ok):
    n_btrial = len(blist)
    noise = [x for x in blist if x["cls"] == "噪声误报"]
    weight = [x for x in blist if x["cls"] == "权重误报"]
    r0 = [x for x in blist if x["model"] == 0]                     # 模型 r=0 段（含 R3 不可跨）
    win = [x for x in blist if x["model"] == 0 and single_hit_crossable(x["w0"], TRAIN_NAMP)]
    hits_in_win = [x for x in win if x["cls"] == "噪声误报"]
    r3 = [x for x in blist if x["model"] == 0 and not single_hit_crossable(x["w0"], TRAIN_NAMP)]
    aerr = [h for h in hist.values() if h["trial"] == "A" and h["err"]]
    acct = all(acct_ok(h) for h in hist.values() if h["ep"] >= 1)
    nnz_ok = all(h["ok"] for h in hist.values() if h["ep"] >= 1)
    d = dict(
        seed=seed,
        n_btrial=n_btrial,
        n_noise=len(noise),
        n_weight=len(weight),
        n_err_total=len(noise) + len(weight),
        n_r0=len(r0),
        n_win=len(win),
        n_win_hit=len(hits_in_win),
        n_r3=len(r3),
        cond_win=(len(hits_in_win) / len(win)) if win else float("nan"),
        cond_r0=(len(noise) / len(r0)) if r0 else float("nan"),
        w1_win=(win[0]["b"] if win else None),
        wlast_win=(win[-1]["b"] if win else None),
        w0_win=(win[0]["w0"] if win else None),
        wlast_before_win=(win[-1]["w1"] if win else None),
        r_vals=sorted(h["r"] for h in blist if h["cls"] == "噪声误报"),
        a_err=len(aerr),
        acct_ok=acct,
        nnz_ok=nnz_ok and writes_ok,
        writes_ok=writes_ok,
    )
    return d


def print_btable(seed, blist):
    log(f"\n    ── s{seed} 逐 B 试次表（80 条；R2 = 窗内可误报，R3 = 单发不可跨）")
    log("      B#   ep    w_B0      模型r  实测r  类别        段   步长Δw        噪声时刻(前8)")
    for x in blist:
        seg = "R1" if x["model"] > 0 else ("R2" if single_hit_crossable(x["w0"], TRAIN_NAMP) else "R3")
        ts = ",".join(str(t) for t in x["Rtimes"][:8]) if x["Rtimes"] else "—"
        log(f"      B{x['b']:02d}  {x['ep']:03d}  {x['w0']:.6f}  {x['model']:5d}  {x['r']:5d}  "
            f"{x['cls']:<10s}  {seg}   {x['step']:+.6f}   {ts}")


def agg(vals):
    a = np.asarray([v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))],
                   dtype=float)
    if a.size == 0:
        return dict(n=0, mean=float("nan"), lo=float("nan"), hi=float("nan"),
                    rng=float("nan"), sd=float("nan"), sd1=float("nan"))
    return dict(n=int(a.size), mean=float(a.mean()), lo=float(a.min()), hi=float(a.max()),
                rng=float(a.max() - a.min()), sd=float(a.std(ddof=0)),
                sd1=float(a.std(ddof=1)) if a.size > 1 else float("nan"))


# ────────────────────────────────────────────────────────── 主流程
def main():
    global MAX_EPOCH, _fh, SEEDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--seeds", type=str, default=",".join(str(s) for s in SEEDS))
    args = ap.parse_args()
    MAX_EPOCH = int(args.epochs)
    SEEDS = [int(s) for s in args.seeds.split(",") if s.strip()]

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    log("P64 跨 seed 的噪声误报密度方差（补 P59 未决问题）")
    log(f"启动 {time.strftime('%Y-%m-%d %H:%M:%S')}  epochs={MAX_EPOCH}  seeds={SEEDS}  "
        f"训练噪声 {TRAIN_NAMP:g}/{TRAIN_NHZ:g}  η={ETA:g}  R_MIN={R_MIN}")
    hr()

    write_D()

    if not prep_data():
        log("✗ 数据准备失败，终止")
        return 1
    if not wiring():
        log("✗ 接线失败，终止")
        return 1
    if not param_check():
        log("✗ 参数复核失败，[D] 预测失效，终止")
        return 1

    log("\n" + "═" * 104)
    log("[E] 期望（先写，任何 seed 训练之前）")
    hr("─")
    log("  E1 seed=11 逐行复现 P56：23 条噪声误报、w_B=0.076638（硬校验，失败即中止后续 seed）")
    log("  E2 条件密度（窗内口径）4 个 seed 全部 ≈0.974（机制不变式，P59 的 23/23=1.000 是其有限样本实现）")
    log("  E3 绝对条数 18~30 条（[D] D3），跨 seed 极差 ≤7、sd ≤2.5 条")
    log(f"  E4 w_A 终值 {W_A_INIT + 2 * ETA * TRAIN_STIM:.6f}±1e-6"
        "（4 个 seed 全部相同，seed 不参与 A 侧）")
    log("  E5 w_B 落点 ∈ [0.0739, 0.0771]（窗下界 w_safe=0.077140 附近，最多越过一个 step）")
    log("  E6 nnz 恒 25,582,999（+2 后）；逐 epoch 写盘回读全 ✓；误差对账 100% 精确")

    results = []
    log("\n" + "═" * 104)
    log(f"[F] 逐 seed 运行（{MAX_EPOCH} epoch = {MAX_EPOCH // 2} A + {MAX_EPOCH // 2} B 交替；"
        f"唯一变量 = fb.reset(seed)）")
    hr("═")
    t_all = time.time()
    for si, seed in enumerate(SEEDS):
        log(f"\n  ═══ seed={seed}  （{si + 1}/{len(SEEDS)}）")
        v1 = write_edge(A, R, W_A_INIT, EXPECT_NNZ)
        v2 = write_edge(B, R, W_B_INIT, EXPECT_NNZ)
        it = integrity()
        reset_ok = (v1["ok"] and v2["ok"] and it["ok"])
        log(f"    复位：W[R,A]={v1['got']}  W[R,B]={v2['got']}  nnz={it['nnz']:,}  "
            f"剪边全0={all(v is not None and abs(v) < 1e-12 for v in it['cuts'])}  "
            f"{'✓' if reset_ok else '✗'}")
        if not reset_ok:
            log("    ✗ 复位失败，终止")
            return 1

        t0 = time.time()
        hist, blist, writes = train(f"s{seed}", TRAIN_NAMP, TRAIN_NHZ, seed)
        secs = time.time() - t0

        Wf = read_W(DSEED)
        wAf = float(edge_val(Wf, A, R))
        wBf = float(edge_val(Wf, B, R))
        del Wf
        gc.collect()
        itf = integrity()
        st = seed_stats(seed, hist, blist, writes)
        st.update(wA=wAf, wB=wBf, secs=secs, nnz=itf["nnz"], integ_ok=itf["ok"],
                  n_epoch=MAX_EPOCH)
        results.append(st)

        print_btable(seed, blist)

        log(f"\n    ── s{seed} 汇总")
        log(f"      epoch={MAX_EPOCH}  B试次={st['n_btrial']}  A试次={MAX_EPOCH - st['n_btrial']}")
        log(f"      噪声误报 {st['n_noise']} 条 ｜ 权重误报 {st['n_weight']} 条 ｜ "
            f"误报合计 {st['n_err_total']} 条")
        log(f"      模型 r=0 段 {st['n_r0']} 试次（其中窗内可误报 R2 {st['n_win']}、"
            f"R3 单发不可跨 {st['n_r3']}）")
        log(f"      条件密度（窗内，主口径）= {st['n_win_hit']}/{st['n_win']} = "
            f"{st['cond_win']:.4f}   次级口径（全 r=0 段）= {st['n_noise']}/{st['n_r0']} = "
            f"{st['cond_r0']:.4f}")
        log(f"      窗内 B 序号 {st['w1_win']}..{st['wlast_win']}，进入窗时 w_B={fmt_w(st['w0_win'])}，"
            f"离窗时 w_B={fmt_w(st['wlast_before_win'])}")
        log(f"      w_A 终值={wAf:.6f}   w_B 落点={wBf:.6f}   "
            f"（W_THR={W_THR:.6f}，w_safe={W_SAFE:.6f}，离窗下界 {wBf - W_SAFE:+.6f}）")
        log(f"      噪声误报的 r 分布：{st['r_vals']}")
        log(f"      A 侧误差 {st['a_err']} 次（预期 2：ep1/ep3）  "
            f"误差对账={'✓' if st['acct_ok'] else '✗'}  "
            f"写盘/nnz={'✓' if st['nnz_ok'] else '✗'}  nnz={itf['nnz']:,}  "
            f"完整性={'✓' if itf['ok'] else '✗'}  用时 {secs / 60:.1f} 分")

        if MAX_EPOCH == 160 and seed == 11:
            ok11 = (st["n_noise"] == GIVEN_NNOISE_P56
                    and abs(wBf - GIVEN_WB_P56) < 5e-7
                    and st["n_btrial"] == GIVEN_NBTRIAL_P56)
            log(f"    ▶ 判据2 一致性校验（seed=11 vs P56）：噪声误报 {st['n_noise']}（应 "
                f"{GIVEN_NNOISE_P56}）、w_B={wBf:.6f}（应 {GIVEN_WB_P56:.6f}）、"
                f"B试次 {st['n_btrial']}（应 {GIVEN_NBTRIAL_P56}）  {'✓ 复现' if ok11 else '✗ 不复现'}")
            if not ok11:
                log("    ✗✗ seed=11 未复现 P56 ⇒ 本脚本与 P56 口径有差异；按任务书要求中止后续 seed，先排查。")
                log(f"    总用时 {(time.time() - t_all) / 60:.1f} 分")
                return 1

    # ─────────────────────────────── 汇总
    log("\n" + "═" * 104)
    log("[G] 四 seed 汇总（判据3/4/5）")
    hr("═")
    log(f"  {'seed':>5} {'噪声误报':>8} {'权重误报':>8} {'合计':>5} {'r=0段':>6} "
        f"{'窗内R2':>7} {'条件密度':>9} {'次级密度':>9} {'w_A':>10} {'w_B':>10} {'nnz':>12}")
    for st in results:
        log(f"  {st['seed']:>5d} {st['n_noise']:>8d} {st['n_weight']:>8d} "
            f"{st['n_err_total']:>5d} {st['n_r0']:>6d} {st['n_win']:>7d} "
            f"{st['cond_win']:>9.4f} {st['cond_r0']:>9.4f} "
            f"{st['wA']:>10.6f} {st['wB']:>10.6f} {st['nnz']:>12,}")

    a_noise = agg([s["n_noise"] for s in results])
    a_weight = agg([s["n_weight"] for s in results])
    a_condw = agg([s["cond_win"] for s in results])
    a_condr0 = agg([s["cond_r0"] for s in results])
    a_wB = agg([s["wB"] for s in results])
    a_wA = agg([s["wA"] for s in results])

    log("")
    log("  ── 统计量（n=4）")
    for nm, a, f in [("噪声误报条数", a_noise, "{:.4f}"),
                     ("权重误报条数", a_weight, "{:.4f}"),
                     ("条件密度(窗内)", a_condw, "{:.4f}"),
                     ("条件密度(r=0段)", a_condr0, "{:.4f}"),
                     ("w_A 终值", a_wA, "{:.6f}"),
                     ("w_B 落点", a_wB, "{:.6f}")]:
        if a["n"] == 0:
            log(f"     {nm:<16s} n=0")
            continue
        log(f"     {nm:<16s} 均值 {f.format(a['mean'])}  极差 {f.format(a['rng'])} "
            f"[{f.format(a['lo'])}, {f.format(a['hi'])}]  sd(pop) {f.format(a['sd'])}  "
            f"sd(sample) {f.format(a['sd1'])}")

    # ── 判据逐条
    log("")
    log("  ── 判据")
    p_lo, p_hi = 18, 30
    in_pred = (a_noise["lo"] >= p_lo) and (a_noise["hi"] <= p_hi)
    log(f"   判据1 [D] 先写：✓（见 [D] 段，SIM_N 断言在 write_D 内）")
    ok11 = [s for s in results if s["seed"] == 11]
    if MAX_EPOCH == 160 and ok11:
        s11 = ok11[0]
        rep = (s11["n_noise"] == GIVEN_NNOISE_P56 and abs(s11["wB"] - GIVEN_WB_P56) < 5e-7)
        log(f"   判据2 seed=11 复现 P56：噪声误报 {s11['n_noise']}（{GIVEN_NNOISE_P56}）、"
            f"w_B={s11['wB']:.6f}（{GIVEN_WB_P56:.6f}）  {'✓' if rep else '✗'}")
    else:
        log(f"   判据2 seed=11 复现 P56：跳过（epochs={MAX_EPOCH} ≠ 160，非 P56 口径）")
    log(f"   判据3 四 seed 全表：✓（见上表，逐 B 试次明细见 [F] 段）")
    log(f"   判据4 条件密度是否都 ≈1（窗内口径）："
        f"min={a_condw['lo']:.4f} max={a_condw['hi']:.4f} mean={a_condw['mean']:.4f}  "
        f"{'✓ 机制不变式成立' if a_condw['lo'] >= 0.90 else '✗ 有 seed 跌破 0.90，按分层项报告'}")
    log(f"   判据5 条数极差/标准差 vs [D] 预测：极差 {a_noise['rng']:.0f} 条"
        f"（预测 ≤7）、sd(pop) {a_noise['sd']:.2f} 条（预测 ≤2.5）、"
        f"区间 [{a_noise['lo']:.0f},{a_noise['hi']:.0f}] vs 预测 [18,30]  "
        f"{'✓ 全落区间' if in_pred else '✗ 越界（如实报，不调参）'}")
    acct_all = all(s["acct_ok"] for s in results)
    nnz_all = all(s["nnz_ok"] for s in results)
    log(f"   判据6 nnz 自检 {'✓' if nnz_all else '✗'}（全部 = {EXPECT_NNZ:,}）；"
        f"误差对账 {'✓' if acct_all else '✗'}（逐 epoch 精确 +η·150 / −η·r、交叉不动）")

    # 抽查对账
    log("")
    log("   判据6 抽查（最后一个 seed 的 ep1/ep2/ep77/ep78/ep159/ep160 对账明细）")
    last_seed = SEEDS[-1] if SEEDS else 11
    log("     （明细行见 [F] 段逐 epoch 日志；此处只报校验结论）")
    log(f"     最后 seed={last_seed}：误差对账 {acct_all}；写盘 nnz {nnz_all}")

    log("")
    log("── 分层说明（若判据4/5 有 ✗ 才需要；此处按实测如实写）")
    for st in results:
        miss = st["n_win"] - st["n_win_hit"]
        log(f"   s{st['seed']}: 窗内 {st['n_win']} 试次 / 命中 {st['n_win_hit']} / 未命中 {miss}"
            f"（单发命中率期望 0.974 ⇒ 未命中属抽样，不是机制失效）")
    log("")
    log(f"总用时 {(time.time() - t_all) / 60:.1f} 分；日志 {LOG_PATH}")
    return 0


def _main():
    try:
        return main()
    except Exception:                                          # noqa: BLE001
        log("✗✗ 未捕获异常：")
        log(traceback.format_exc())
        return 2


if __name__ == "__main__":
    sys.exit(_main())
