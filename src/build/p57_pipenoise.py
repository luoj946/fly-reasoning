#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P57 完整流水线的噪声边界：P55 噪声训练前提 + P54 诊断修复栈，3 档 × 3 组端到端扫描。

已验证事实（照用，不重推）：
  P54 干净流水线：5 诊断 + 2 修复 + 4 阴性 = 11 组全过（amp=0 基线口径）。
  P55 噪声训练（amp=0.1/hz=1.2、R_MIN=10、40 epoch）：终值 w_A=0.243480 / w_B=0.124890，
        amp=0 测试 A=ON、B=OFF；B 测试首失真档 0.05（前提件边界）。
  P39/P50 噪声基线：amp ≤0.05 手工判断通常存活；0.1 起空白点火（全脑 1903）（栈件边界 0.05）。
  读法末窗 t≥220（STEPS=320）；η=7.782662e-04；判 ON = 末窗 ≥1 拍。

结构（任务书）：
  [F] 训练阶段：amp=0.1 噪声下训练判别器（R_MIN=10 规则、40 epoch，同 P55）⇒ 前提自带抗噪性。
  [T] 终态两档测试（amp=0）：A=ON / B=OFF 复现 + 实测 R 周期（稀疏腿窗口用）。
  [D] 诊断栈推导（与 P54 同构）：稀疏腿解析窗口（口径 0.64）+ 3 组期望表 —— 任何比较器/AND
        接线之前写入；磁盘自检 14 条流水线边全部不存在。
  [G] 测试扫描：三组代表组 × 3 档 amp ∈ {0, 0.05, 0.1}：
        T1（全真 A,ON,ON）→ 期望 F_all ON、无阻塞；
        T2（P1 假：B 刺激,ON,ON）→ 期望 F_all OFF、阻塞=P1；
        T3（P2 假：A,OFF,ON）→ 期望 F_all OFF、阻塞=P2。
        每档跑前先跑该档空白对照（该档噪声的自发活动量 + 是否污染判定层）。
  [H] 判定表 + 流水线噪声边界（三组判定全部正确的最高档）+ 与两单件边界对比。
  [L] 失真分层（不调参）：前提层 R 翻（训练没抗住）/ 比较器层翻（锁存被推）/
        F 层翻（AND 贴阈）—— 打印该组各节点末窗 + 末电位定位。

判据（5 条）
  1 训练复现 P55 终值（0.243480 / 0.124890，±0.005）+ 终态 amp=0 A=ON/B=OFF + 写盘 nnz 自检回读
  2 amp=0 三组与 P54 一致（T1 ON/无阻塞、T2 OFF/阻塞=P1、T3 OFF/阻塞=P2）
  3 流水线噪声边界给出（信息产出）+ 与前提件（P55：0）、栈件（P39/P50：0.05）对比
  4 每档空白对照记录（噪声自发活动量 + 是否污染判定层）
  5 nnz 自检（训练态 NNZ_R、扫描态 NNZ_PIPE 恒等）+ CSR/fb 回读 + amp=0 残余 0 + 刺激在场

失败分层（不调参、不扫参、一次跑到底）：层1 前提层 / 层2 比较器层 / 层3 F 层。

硬约束：只写 src/build/p57_pipenoise.py、results/p57_pipenoise.log、新建 data/fly-data-pipenoise/；
        不碰其他 data 目录（fly-data-budget 可能被并行任务使用）；不改 docs；不 commit；
        一次运行到底不反复 edit；如实报，不调参。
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
DD = os.path.join(ROOT, "data", "fly-data-pipenoise")           # 本次唯一新建/写的数据目录
LOG_PATH = os.path.join(ROOT, "results", "p57_pipenoise.log")

STEPS = 320
TRAIN_STIM = 150              # 训练刺激窗（前 150 步）
STIM_STEPS = 150              # 流水线运行的 E0 链驱动窗
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220（STEPS=320）
TRACE_N = 30
ETA = 7.782662e-04            # P46 第 2 轮验证 η（P49/P51/P55 同值）
W_A_INIT = 0.010              # 初值：太弱（故意错）
W_B_INIT = 0.300              # 初值：太强（故意错）
BASE_NNZ = 25582997
NNZ_R = BASE_NNZ + 2          # 训练态：+W[R,A]、+W[R,B]（剪链只改 data，nnz 不变）
NNZ_PIPE = BASE_NNZ + 16      # 流水线态：训练态 +14（比较器 4 + 自持 2 + AND 8）
CELL_TYPE = "KCab"
CHAIN_W = 30.0
MAX_EPOCH = 40                # 20 A 试次 + 20 B 试次交替
R_MIN = 10                    # P55 唯一改动：A 试次反应强度门限（区间 (4,15]，[D] 已解析）
TRAIN_AMP, TRAIN_HZ = 0.1, 1.2   # P55 噪声组训练环境

# P55 已验证终值（判据1）
GIVEN_WA = 0.243480
GIVEN_WB = 0.124890
GIVEN_TOL = 0.005

# 手工比较器 / AND（P31/P32/P34/P26/P32 已验证值，不重标定）
W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_AND = 0.103                 # 连续源腿（P26/P32 双连续口径）
W_SPARSE = None               # P1 稀疏腿：[D] 段按实测周期解析定值（预期 0.64）

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

A = E[5]                      # 刺激 A = E5
B = E[10]                     # 刺激 B = E10
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # 剪 A→B 原生链 5 条（data→0）

# 比较器位置对（index ≥3 稳态波节点；ON 态 = (置位, 复位)）
P2_IDX = (5, 4)               # ON: set E5 / rst E4；OFF = 交换
P3_IDX = (4, 3)               # ON: set E4 / rst E3；OFF = 交换

NAMES = ["R", "P2", "P3", "M12", "F_all", "F_1", "F_2"]
ND = {}                       # 节点名 → int（[A] 段填充）

# 三组代表组（任务书；stim/p2/p3 均为有效配置）
CASES = [
    dict(tag="T1", stim="A", p2=True,  p3=True,  note="全真"),
    dict(tag="T2", stim="B", p2=True,  p3=True,  note="P1 假（B 刺激）"),
    dict(tag="T3", stim="A", p2=False, p3=True,  note="P2 假"),
]

# 3 档测试噪声（P50 扫描结构）：(amp, hz, 理由)
TEST_LEVELS = [
    (0.00, 0.0, "零噪声基线：三组应与 P54 一致（判据2）"),
    (0.05, 1.2, "P39/P50 栈件存活档；P55 前提件 B 首失真档"),
    (0.10, 1.2, "P55 训练噪声档；P39 空白点火档（全脑 1903）"),
]

# 单件边界（任务书已验证事实，跑前写入）
PREMISE_BOUNDARY = 0.0        # P55 判别器测试：B 首失真 0.05 ⇒ A/B 双全对最高档 = 0
STACK_BOUNDARY = 0.05         # P39/P50 手工 AND：amp ≤0.05 存活；0.1 空白点火

M_DECAY = None
M_TONIC = None
W_THR = None

SIM_N = 0                     # run_sim 调用计数（[D] 写入时打印时点）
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
    """edges: [(pre, post, w)]；新增结构（流水线接线用）。"""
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
    W = read_W(DD)
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        del W
        return dict(ok=False, nnz_ok=False, val_ok=False, err="边不存在",
                    nnz=None, got=None)
    k = s + int(hit[0])
    W.data[k] = value
    nnz_mod = int(W.nnz)
    save_W(DD, W)
    del W
    gc.collect()
    W2 = read_W(DD)
    got = edge_val(W2, pre, post)
    nnz_rb = int(W2.nnz)
    del W2
    nnz_ok = (nnz_mod == expect_nnz and nnz_rb == expect_nnz)
    val_ok = got is not None and abs(float(got) - float(value)) < 1e-6
    return dict(ok=nnz_ok and val_ok, nnz_ok=nnz_ok, val_ok=val_ok,
                err=None, nnz=nnz_rb, got=got)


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
    return dict(G=int(G), lock=G, stable_n=len(g) - 1 - j, gaps=sorted(set(g)))


def fmt_times(ts):
    if not ts:
        return "—"
    if len(ts) <= 40:
        return compress_ranges(ts)
    return f"{len(ts)} 发（首 {ts[0]} 末 {ts[-1]}，间隔集合 {lock_info(ts)['gaps']}）"


def run_sim(fb, stim_fn, watch):
    """跑 STEPS 步；stim_fn(t) 返回该拍要刺激的节点列表或 None。
    噪声由 fb.step() 内部产生（noise_amp/noise_hz 调用前设好）；reset(seed=11) ⇒ 噪声流固定。"""
    global SIM_N
    SIM_N += 1
    fb.gain = float(GAIN)
    fb.reset(seed=11)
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
    return [A]                                # 测试：A 全程在场（末窗读法）


def stim_b_test(t):
    return [B]                                # 测试：B 全程在场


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


# ────────────────────────────────────────────────────────── r(w) 解析模型（仅日志用）
def r_model(w, steps=TRAIN_STIM):
    """P46 已验证的单路连续源放电数模型（v←v·d+输入，≥1 当拍放电并归零）。"""
    if W_THR is None or w <= W_THR:
        return 0
    v_ss = (GAIN * w + M_TONIC) / (1.0 - M_DECAY)
    if v_ss <= 1.0:
        return 0
    T = int(math.ceil(math.log(1.0 - 1.0 / v_ss) / math.log(M_DECAY)))
    if T < 1:
        T = 1
    return steps // T


def v_ss(w):
    return (GAIN * w + M_TONIC) / (1.0 - M_DECAY)


def w_safe(amp):
    """抗单发安全界：v_ss + amp < 1 ⇒ w < [(1-amp)(1-decay)-tonic]/gain。"""
    return ((1.0 - amp) * (1.0 - M_DECAY) - M_TONIC) / GAIN


# ────────────────────────────────────────────────────────── 终态测试（amp=0，P46 口径）
def run_test(label, stim_fn, wA, wB, namp=0.0, nhz=0.0):
    pname = "A" if stim_fn is stim_a_test else "B"
    present = A if pname == "A" else B
    other = B if pname == "A" else A
    oname = "B" if pname == "A" else "A"
    fb = load_fb(DD, f"测试 {label}", namp, nhz)
    r = run_sim(fb, stim_fn, (A, B, ND["R"]))
    del fb
    gc.collect()
    R = ND["R"]
    late_R = sum(1 for t in range(LATE_T, STEPS) if R in r["per"][t])
    late_P = sum(1 for t in range(LATE_T, STEPS) if present in r["per"][t])
    on = late_R >= 1
    li = lock_info(r["times"][R])
    log(f"\n  ── 测试 {label}  w_A={wA:.6f}  w_B={wB:.6f}   刺激 {pname} 全程 {STEPS} 步"
        f"（drive {DRIVE:g}，无 E0——P46 复现口径），{oname} 不出现")
    log(f"     R #{R}  首放 {(str(r['first'][R]) if R in r['first'] else '—'):>4s}  "
        f"总 {r['counts'][R]:>3d}  末窗 {late_R:>3d}/{STEPS - LATE_T}  "
        f"末电位 {r['v'][R]:.6f}  周期 {li['G']}  间隔 {li['gaps']}  "
        f"→ {'ON' if on else 'OFF'}（在场判据：末窗 ≥1 拍）")
    log(f"     {pname} 总 {r['counts'][present]:>3d}/{STEPS} 末窗 {late_P:>3d}/{STEPS - LATE_T}"
        f"（输入在场 {'✓' if late_P == STEPS - LATE_T else '✗'}）   "
        f"{oname} 总 {r['counts'][other]:>3d}   "
        f"全脑 {r['total']:,}   耗时 {r['secs']:.1f}s")
    log(f"     R 时刻 {fmt_times(r['times'][R])}")
    log("     尾30 t=%d..%d" % (STEPS - TRACE_N, STEPS - 1))
    log("       A " + bits(r["per"], A, STEPS - TRACE_N, STEPS))
    log("       B " + bits(r["per"], B, STEPS - TRACE_N, STEPS))
    log("       R " + bits(r["per"], R, STEPS - TRACE_N, STEPS))
    return dict(label=label, wA=wA, wB=wB, on=on,
                r_first=r["first"].get(R), r_cnt=r["counts"][R], r_late=late_R,
                v_end=r["v"][R], p_cnt=r["counts"][present], p_late=late_P,
                o_cnt=r["counts"][other], total=r["total"], G=li["G"],
                gaps=li["gaps"], r_times=list(r["times"][R]))


# ────────────────────────────────────────────────────────── 误差分类（P55 同款）
def classify(trial, err, model):
    """A 试次（期望 ON）：err = r < R_MIN（反应不够强 = 漏报）。
    B 试次（期望 OFF）：err = r>0（P53 已验证的老师）。"""
    if trial == "A":
        if err:
            return "异常漏报" if model >= R_MIN else "权重漏报"
        return "噪声救报" if model < R_MIN else "无误差"
    if err:
        return "权重误报" if model > 0 else "噪声误报"
    return "异常" if model > 0 else "无误差"


# ────────────────────────────────────────────────────────── 训练（P55 模板 + 噪声）
def train(tag, namp, nhz):
    """交替 40 epoch（奇=A、偶=B），R_MIN=10 判据，噪声 namp/nhz 每次 load 后设置。
    返回 (hist, writes_ok)。"""
    wA, wB = W_A_INIT, W_B_INIT
    hist = {0: dict(ep=0, trial="—", r=None, model=None, err=False, cls="—",
                    wA0=wA, wA1=wA, wB0=wB, wB1=wB, ok=True, secs=0.0)}
    writes_ok = True
    for ep in range(1, MAX_EPOCH + 1):
        isA = (ep % 2 == 1)
        fb = load_fb(DD, f"{tag} ep{ep}", namp, nhz)
        r = run_sim(fb, stim_a_train if isA else stim_b_train, (A, B, ND["R"]))
        del fb
        gc.collect()
        rc = int(r["counts"][ND["R"]])
        wA0, wB0 = wA, wB
        if isA:
            trial = "A"
            model = r_model(wA0)
            err = (rc < R_MIN)                  # P55 唯一改动：反应不够强 = 漏报
            if err:
                wA = wA + ETA * TRAIN_STIM       # 误差驱动：长
            vr = write_edge(A, ND["R"], wA, NNZ_R)
            upd = (f"w_A {wA0:.6f} → {wA:.6f}（η·150={ETA * TRAIN_STIM:+.6f}"
                   f"{'，误差' if err else '，无误差不动'}）  w_B {wB0:.6f} 不动")
        else:
            trial = "B"
            model = r_model(wB0)
            err = (rc > 0)                       # 期望 OFF 却放了 = 误报误差
            if err:
                wB = wB - ETA * rc               # 误差驱动：缩
            vr = write_edge(B, ND["R"], wB, NNZ_R)
            upd = (f"w_B {wB0:.6f} → {wB:.6f}（-η·r={(-ETA * rc) if err else 0.0:+.6f}"
                   f"{'，误差' if err else '，无误差不动'}）  w_A {wA0:.6f} 不动")
        cls = classify(trial, err, model)
        writes_ok = writes_ok and vr["ok"]
        log(f"     ep{ep:02d} [{trial}试次] r={rc:<3d} 模型r={model:<3d} "
            f"误差={'是' if err else '否'} [{cls}]  {upd}  "
            f"nnz={vr['nnz']:,} {'✓' if vr['nnz_ok'] else '✗'}  "
            f"回读 {fmt_w(vr['got'])} {'✓' if vr['val_ok'] else '✗'}  "
            f"A={r['counts'][A]:<4d} B={r['counts'][B]:<4d}  "
            f"噪声 {namp:g}/{nhz:g}  ({r['secs']:.1f}s)")
        hist[ep] = dict(ep=ep, trial=trial, r=rc, model=model, err=err, cls=cls,
                        wA0=wA0, wA1=wA, wB0=wB0, wB1=wB, ok=vr["ok"],
                        xc=r["counts"][A], yc=r["counts"][B], secs=r["secs"])
    return hist, writes_ok


def acct_counts(hist):
    """误差对账计数（A 漏报 / B 误报 / 噪声误报 / 噪声救报）。"""
    c = dict(n_aerr=0, n_berr=0, n_noise=0, n_rescue=0)
    for e in range(1, MAX_EPOCH + 1):
        h = hist[e]
        if h["trial"] == "A":
            if h["err"]:
                c["n_aerr"] += 1
            elif h["cls"] == "噪声救报":
                c["n_rescue"] += 1
        else:
            if h["err"]:
                c["n_berr"] += 1
                if h["cls"] == "噪声误报":
                    c["n_noise"] += 1
    return c


def conv_report(hist):
    """收敛判据：主 = 末 4 epoch 两类误差消失；备援 = 末 10 epoch 误差次数 ≤1。"""
    eps = [hist[e] for e in range(1, MAX_EPOCH + 1)]
    prim = not any(h["err"] for h in eps[-4:])
    nerr10 = sum(1 for h in eps[-10:] if h["err"])
    alt = nerr10 <= 1
    last_err = max((h["ep"] for h in eps if h["err"]), default=0)
    return prim, alt, last_err, nerr10


def print_curve(hist, title):
    log("\n" + "═" * 104)
    log(title)
    hr("═")
    log(f"  {'ep':>4s} {'试次':>4s} {'r':>4s} {'模型r':>5s} {'误差':>4s} {'类别':>14s} │"
        f"{'w_A':>10s} {'Δw_A':>10s} │{'w_B':>10s} {'Δw_B':>10s}")
    for ep in range(0, MAX_EPOCH + 1):
        h = hist[ep]
        dA = h["wA1"] - h["wA0"]
        dB = h["wB1"] - h["wB0"]
        log(f"  {ep:>4d} {h['trial']:>4s} "
            f"{('—' if h['r'] is None else h['r']):>4} "
            f"{('—' if h['model'] is None else h['model']):>5} "
            f"{('—' if ep == 0 else ('是' if h['err'] else '否')):>4s} {h['cls']:>14s} │"
            f"{h['wA1']:>10.6f} {(0.0 if ep == 0 else dA):>10.6f} │"
            f"{h['wB1']:>10.6f} {(0.0 if ep == 0 else dB):>10.6f}")


def blank_ok(blank):
    return blank["total"] == 0


# ────────────────────────────────────────────────────────── AND 权重解析窗口
def and_window(T, w_cont):
    """稀疏路（周期 T）→ AND 的解析窗口（精确递推，P46 r_model 同款语义）。"""
    d, ton = M_DECAY, M_TONIC
    v_rest = ton / (1.0 - d)
    vss_c = v_rest + GAIN * w_cont / (1.0 - d)       # 连续腿单路稳态（0.942797 档）
    v_pre = vss_c * (1.0 - d ** (T - 1))             # 放电后 T−1 拍连续输入到达值
    lower = (1.0 - v_pre * d - ton - GAIN * w_cont) / GAIN
    plain = ton * (1.0 - d ** (T - 1)) / (1.0 - d)   # T−1 拍纯 tonic 累积（从 0 起）
    upper = ((1.0 - d ** T) - plain * d - ton) / GAIN
    diag = dict(v_rest=v_rest, vss_c=vss_c, v_pre=v_pre, plain=plain, d=d, ton=ton)
    return lower, upper, diag


def pick_weight(lower, upper):
    """窗口中值取整到 0.01 网格（算术取值，非搜索）；窗口空则取 ≥lower 的最小格。"""
    mid = 0.5 * (lower + upper)
    w = round(mid, 2)
    if lower <= w < upper:
        return w, f"窗口中值 {mid:.6f} → {w:g}"
    w2 = math.ceil(lower * 100.0) / 100.0
    if w2 < upper:
        return w2, f"中值 {mid:.6f} 不在窗口，取 ≥ 下界的最小 0.01 格 {w2:g}"
    return lower, f"⚠ 窗口为空（下界 {lower:.6f} ≥ 上界 {upper:.6f}），只能保下界"


# ────────────────────────────────────────────────────────── 语义推演
def diag_of(f_all, f1, f2, f3):
    """诊断规则（期望与实测共用同一函数，P37/P40 同款）。"""
    if f_all:
        return "无阻塞"
    on = [i for i, x in ((1, f1), (2, f2), (3, f3)) if x]
    if len(on) == 1:
        return f"阻塞=P{on[0]}"
    if len(on) == 0:
        return "无单一解"
    return "多阻塞(" + "+".join(f"P{i}" for i in on) + ")"


def expect_case(c):
    """由语义逐组算出期望；不读任何实测。stim/p2/p3 = 有效配置。"""
    p1 = (c["stim"] == "A")          # P1（学的 R）真/假 = 换刺激 A/B
    p2 = bool(c["p2"])
    p3 = bool(c["p3"])
    f1 = p2 and p3                   # F_1 = P2∧P3（缺 P1 的信息）
    f2 = p1 and p3                   # F_2 = P1∧P3（缺 P2 的信息）
    m12 = p1 and p2                  # F_3 = M12 = P1∧P2（缺 P3 的信息）
    fall = m12 and p3                # F_all = (P1∧P2)∧P3
    return dict(P1=p1, P2=p2, P3=p3, F_1=f1, F_2=f2, M12=m12, F_all=fall,
                diag=diag_of(fall, f1, f2, m12))


def check_pairs(W, pairs, tol=1e-6):
    """pairs: [(pre, post, want)]；返回不一致清单。"""
    bad = []
    for pre, post, want in pairs:
        got = edge_val(W, pre, post)
        if got is None or abs(float(got) - float(want)) > tol:
            bad.append((pre, post, got, want))
    return bad


# ────────────────────────────────────────────────────────── 接线 / 加载（扫描用）
def wire(spec, W_base, tag):
    """写入流水线 14 条边（训练态底稿 + spec）→ save → CSR 回读校验。"""
    edges = [(a, b, cc) for a, b, cc, _ in spec]
    Wg = add_edges(W_base, edges)
    nnz_ok = int(Wg.nnz) == NNZ_PIPE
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
    csr_ok = (nnz_ok and nnz_rb == NNZ_PIPE and not bad and cuts_ok and ctrl_ok)
    log(f"     接线 {tag}：nnz={nnz_rb:,}（期望 {NNZ_PIPE:,}）  "
        f"14 条目标边一致：{'✓' if not bad else '✗ ' + str(bad)}  "
        f"剪链全0：{'✓' if cuts_ok else '✗'}  对照 {ctrl_rb}：{'✓' if ctrl_ok else '✗'}  "
        f"{'✓' if csr_ok else '✗'}")
    return dict(nnz=nnz_rb, nnz_ok=nnz_ok and nnz_rb == NNZ_PIPE, bad=bad,
                csr_ok=csr_ok)


def load_check(tag, amp, hz, spec):
    """加载 fb（带该档噪声）+ fb CSC 回读 14 条边。"""
    fb = load_fb(DD, tag, amp, hz)
    bad = []
    for pre, post, w, lab in spec:
        got = fb_edge(fb, post, pre)
        if not (isinstance(got, float) and abs(got - w) < 1e-6):
            bad.append((lab, got, w))
    return fb, bad


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh, M_DECAY, M_TONIC, W_THR, W_SPARSE
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P57  完整流水线的噪声边界：P55 噪声训练前提 + P54 诊断修复栈（3 档 × 3 组）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"A=E5(#{A})  B=E10(#{B})  η={ETA:g}  R_MIN={R_MIN}  "
        f"训练噪声 amp={TRAIN_AMP:g}/hz={TRAIN_HZ:g}（P55 同款）")
    log("前提 P1 = 学的 R（P55 噪声训练判别器；真/假两态 = 换刺激 A/B）")
    log("前提 P2/P3 = 造的比较器（P54 位置对 P2=(E5,E4)、P3=(E4,E3)；置位 +60/复位 −60/自持 +30）")
    log("诊断 F_1=P2∧P3、F_2=P1∧P3、F_3=M12=P1∧P2、F_all=M12∧P3（P37 结构，权重 0.103/0.64 口径）")
    log(f"扫描：3 档 amp ∈ {{0, 0.05, 0.1}} × 3 组（T1 全真 / T2 P1 假 / T3 P2 假）+ 每档空白对照")
    log(f"跑前写入的单件边界：前提件（P55 判别器测试）={PREMISE_BOUNDARY:g}"
        f"（B 首失真 0.05）  栈件（P39/P50 手工 AND）={STACK_BOUNDARY:g}"
        f"（≤0.05 存活、0.1 空白点火 1903）")
    hr("═")

    try:
        ok = _run()
    except Exception:                                           # noqa: BLE001
        log("!! 未捕获异常：")
        log(traceback.format_exc())
        ok = False
    finally:
        if _fh is not None:
            _fh.close()
            _fh = None
    return ok


def _run():
    global M_DECAY, M_TONIC, W_THR, W_SPARSE

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-pipenoise（从 fly-data-depth20 复制；本次唯一写的数据目录）")
    if os.path.isdir(DD):
        for _ in range(5):
            try:
                shutil.rmtree(DD)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-pipenoise")
    os.makedirs(DD, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DD, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DD, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DD, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验 + 选 7 个读出节点
    log(f"\n[A] 读基线 W，校验 nnz；选 {len(NAMES)} 个读出节点（{CELL_TYPE}；与 E/I 无原生边；"
        f"无自接边；两两无原生边；max|w_out|<0.130）")
    W0 = read_W(DD)
    nnz_base_ok = W0.nnz == BASE_NNZ
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    E 链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - 40.0) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - (-40.0)) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 {len(E)} 对（E→I +40 / I→E −40）：{'✓' if ok_inh else '✗'}")

    with np.load(os.path.join(DD, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    wmax_out = {}
    cand, n_clash = [], 0
    for c in members.tolist():
        if c in chain_nodes or "sensory" in str(superclass[c]):
            continue
        clash = any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                    for e in chain_nodes)
        if clash or edge_val(W0, c, c) is not None:
            n_clash += 1
            continue
        cand.append(c)
    # 安全性：本节点放电不得把任何其他节点推过阈（否则链外残余 ≠ 0）
    #   v_ss(w) = 0.772332 + 1.655*w < 1  ⇒  max|w_out| < 0.1376；取 0.130 留 5% 余量
    safe = []
    for c in cand:
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
        if mx < 0.130:
            wmax_out[c] = mx
            safe.append(c)
    safe.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
    log(f"    {CELL_TYPE} {len(members):,} 个；有原生边剔除 {n_clash:,} 个；合格 {len(cand):,} 个；"
        f"max|w|<0.130 的 {len(safe):,} 个")
    if len(safe) < len(NAMES):
        log("    ✗ 合格读出节点不足，终止")
        return False

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    picked = []
    for c in safe:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == len(NAMES):
            break
    if len(picked) < len(NAMES):
        log(f"    ✗ 两两无原生边只凑到 {len(picked)} 个（需 {len(NAMES)}），终止")
        return False
    ND.update({nm: int(v) for nm, v in zip(NAMES, picked)})
    for nm in NAMES:
        c = ND[nm]
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}（单步注入 {GAIN * wmax_out.get(c, 0.0):.6f}）")
    pair_free = all(free_between(ND[NAMES[i]], ND[NAMES[j]])
                    for i in range(len(NAMES)) for j in range(i + 1, len(NAMES)))
    chain_free = all(edge_val(W0, x, ND[nm]) is None and edge_val(W0, ND[nm], x) is None
                     for nm in NAMES for x in chain_nodes)
    self_free = all(edge_val(W0, ND[nm], ND[nm]) is None for nm in NAMES)
    log(f"    7 节点两两无原生边：{'✓' if pair_free else '✗'}   "
        f"与全部 E/I 双向无原生边：{'✓' if chain_free else '✗'}   无自接边：{'✓' if self_free else '✗'}")

    R = ND["R"]

    # ─────────────────────────────── [B] 前提1 接线（P46 结构逐值复现）
    log("\n[B] 前提1 接线：新增 W[R,A]、W[R,B]（初值双向都故意错）+ 剪 A→B 原生链 5 条")
    Wn = add_edges(W0, [(A, R, W_A_INIT), (B, R, W_B_INIT)])
    nnz_add_ok = Wn.nnz == NNZ_R
    log(f"    ① 新增 W[R,A]={W_A_INIT:g}、W[R,B]={W_B_INIT:g}：{BASE_NNZ:,} + 2 = "
        f"{NNZ_R:,}  实测 {Wn.nnz:,}  {'✓' if nnz_add_ok else '✗'}")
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
    nnz_cut_ok = Wn.nnz == NNZ_R
    log(f"    ② 剪 A→B 原生链 {len(CUT_EDGES)} 条（W[E6,E5]…W[E10,E9] data→0，"
        f"原值 +{CHAIN_W:g}）：nnz {'不变 ✓' if nnz_cut_ok else '变了 ✗'}   "
        f"原值全 +{CHAIN_W:g}：{'✓' if cut_ok else '✗ ' + '; '.join(cut_detail)}")
    log("      理由（P46/P41/P51 已验证）：不剪则单独刺激 A 时 B 被链式点着，经 W[R,B] 污染 r；")
    log("      剪链保留 ⇒ 流水线运行中 R 的输入与 P46/P55 复现测试逐拍等价（[D] 段论证）。")
    sz = save_W(DD, Wn)
    del Wn
    gc.collect()
    Wv = read_W(DD)
    rb = dict(nnz=int(Wv.nnz),
              wra=edge_val(Wv, A, R),
              wrb=edge_val(Wv, B, R),
              cuts=[edge_val(Wv, pre, post) for pre, post in CUT_EDGES],
              ctrl=edge_val(Wv, E[10], E[11]))
    del Wv
    rb_ok = (rb["nnz"] == NNZ_R and rb["wra"] is not None
             and abs(rb["wra"] - W_A_INIT) < 1e-6
             and rb["wrb"] is not None and abs(rb["wrb"] - W_B_INIT) < 1e-6
             and all(v is not None and abs(v) < 1e-12 for v in rb["cuts"])
             and rb["ctrl"] is not None and abs(rb["ctrl"] - CHAIN_W) < 1e-3)
    log(f"    ③ 回读校验：nnz={rb['nnz']:,}（期望 {NNZ_R:,}）  "
        f"W[R,A]={rb['wra']}  W[R,B]={rb['wrb']}  "
        f"剪后 5 条={rb['cuts']}  对照 W[E11,E10]={rb['ctrl']:+g}  {'✓' if rb_ok else '✗'}")
    log(f"    写盘 {sz / 1e6:.1f} MB；此后每个 epoch 只改一侧权重的 data 值，nnz 恒 {NNZ_R:,}")
    del W0
    gc.collect()

    # ─────────────────────────────── [C] 加载 / 模型参数 / 空白对照
    log("\n[C] 加载 FlyBrain（amp=0），fb CSC 回读自检 + 空白对照（不刺激任何东西）")
    fb = load_fb(DD, "接线后", 0.0, 0.0)
    fbra = fb_edge(fb, R, A)
    fbrb = fb_edge(fb, R, B)
    fbcut = [fb_edge(fb, post, pre) for pre, post in CUT_EDGES]
    fbctrl = fb_edge(fb, E[11], E[10])
    fb_ok = (isinstance(fbra, float) and abs(fbra - W_A_INIT) < 1e-6
             and isinstance(fbrb, float) and abs(fbrb - W_B_INIT) < 1e-6
             and all((v == 0.0 or v is None) for v in fbcut)
             and isinstance(fbctrl, float) and abs(fbctrl - CHAIN_W) < 1e-3)
    log(f"        fb_edge(post=R, pre=A)={fbra}（应 {W_A_INIT:g}）  "
        f"fb_edge(post=R, pre=B)={fbrb}（应 {W_B_INIT:g}）  "
        f"剪后 5 条={fbcut}  未剪链边 {fbctrl}（应 +{CHAIN_W:g}）  {'✓' if fb_ok else '✗'}")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank1 = run_sim(fb, stim_blank, tuple(E + I_LIST + [ND[n] for n in NAMES]))
    M_DECAY = float(fb.decay)
    M_TONIC = float(fb.tonic)
    W_THR = (1.0 - M_DECAY - M_TONIC) / GAIN
    del fb
    gc.collect()
    log(f"        空白跑 {STEPS} 步：全脑 {blank1['total']:,}  "
        f"耗时 {blank1['secs']:.1f}s   空白对照全静默：{'✓' if blank_ok(blank1) else '✗'}")
    log(f"        模型参数 decay={M_DECAY:.6f} tonic={M_TONIC:.4f} gain={GAIN:g}  "
        f"单路连续源点火阈 W_THR=(1-decay-tonic)/gain={W_THR:.6f}")
    v_rest = M_TONIC / (1.0 - M_DECAY)
    log(f"        v_rest={v_rest:.6f}  v_ss(w)=v_rest+{GAIN / (1.0 - M_DECAY):.4f}·w")

    # ─────────────────────────────── [F] 训练（P55 口径：amp=0.1、R_MIN=10、40 epoch）
    log("\n" + "═" * 104)
    log(f"[F] 训练（η={ETA:g}，噪声 amp={TRAIN_AMP:g}/hz={TRAIN_HZ:g}，R_MIN={R_MIN}，"
        "P55 同款）：逐 epoch 误差驱动更新（每次改权重：nnz 自检 + 回读校验）")
    hr("═")
    hist, writes_ok = train("训练", TRAIN_AMP, TRAIN_HZ)
    print_curve(hist, "[W] w 曲线（η 固定不调；噪声当老师：A 侧 R_MIN 门限、B 侧 −η·r）")

    wA_fin = hist[MAX_EPOCH]["wA1"]
    wB_fin = hist[MAX_EPOCH]["wB1"]
    n_errA = sum(1 for e in range(1, MAX_EPOCH + 1) if hist[e]["trial"] == "A" and hist[e]["err"])
    n_errB = sum(1 for e in range(1, MAX_EPOCH + 1) if hist[e]["trial"] == "B" and hist[e]["err"])
    acct = acct_counts(hist)
    prim, alt, last_err, nerr10 = conv_report(hist)
    conv_used = ("主判据（末4 epoch 两类误差消失）" if prim else
                 ("备援判据（末10 epoch 误差 ≤1）" if alt else
                  "两条判据均不满足（如实写明：未收敛/噪声持续制造误差）"))
    log(f"\n    训练终态：w_A={wA_fin:.6f}（A 侧误差 {n_errA} 次）  "
        f"w_B={wB_fin:.6f}（B 侧误差 {n_errB} 次）  "
        f"末 4 个 B 试次误差：{[hist[e]['err'] for e in range(33, 41) if hist[e]['trial'] == 'B']}")
    log(f"    收敛：末次误差 ep{last_err}；主判据末4 无误差：{'✓' if prim else '✗'}；"
        f"备援末10 误差 {nerr10} 次（≤1）：{'✓' if alt else '✗'} ⇒ 采用：{conv_used}")
    log(f"    误差对账：A 漏报 {acct['n_aerr']}  B 误报 {acct['n_berr']}（其中噪声误报 "
        f"{acct['n_noise']}）  噪声救报 {acct['n_rescue']}")

    # ─────────────────────────────── [T] 终态两档测试（amp=0）
    log("\n" + "═" * 104)
    log("[T] 训练后终态两档测试（amp=0，P46 复现口径：刺激全程 320 步、无 E0）")
    hr("═")
    tests = {}
    tests["finalA"] = run_test("终态A", stim_a_test, wA_fin, wB_fin, 0.0, 0.0)
    tests["finalB"] = run_test("终态B", stim_b_test, wA_fin, wB_fin, 0.0, 0.0)

    # 判据1：训练阶段复现 P55 终值
    log("\n" + "─" * 104)
    log("[J1] 判据1【训练复现 P55 噪声训练终值】")
    devA = abs(wA_fin - GIVEN_WA)
    devB = abs(wB_fin - GIVEN_WB)
    c_w = (devA < GIVEN_TOL and devB < GIVEN_TOL)
    c_t = tests["finalA"]["on"] and (not tests["finalB"]["on"])
    c1 = c_w and c_t and writes_ok
    log(f"    w_A={wA_fin:.6f}（P55 {GIVEN_WA:.6f}±{GIVEN_TOL:g}，|Δ|={devA:.2e}）"
        f"{'✓' if devA < GIVEN_TOL else '✗'}   "
        f"w_B={wB_fin:.6f}（P55 {GIVEN_WB:.6f}±{GIVEN_TOL:g}，|Δ|={devB:.2e}）"
        f"{'✓' if devB < GIVEN_TOL else '✗'}")
    log(f"    A 测试 {'ON' if tests['finalA']['on'] else 'OFF'}"
        f"（R总 {tests['finalA']['r_cnt']} 末窗 {tests['finalA']['r_late']} 周期 {tests['finalA']['G']} "
        f"间隔 {tests['finalA']['gaps']}）  "
        f"B 测试 {'ON' if tests['finalB']['on'] else 'OFF'}"
        f"（R总 {tests['finalB']['r_cnt']} 末窗 {tests['finalB']['r_late']} "
        f"末电位 {tests['finalB']['v_end']:.6f}）"
        f"  ⇒ {'✓' if c_t else '✗'}")
    log(f"    训练期每次改权重 nnz 恒 {NNZ_R:,} 且回读一致：{'✓' if writes_ok else '✗'}  "
        f"⇒ {'✓' if c1 else '✗'}")

    # ─────────────────────────────── [D] 稀疏腿推导 + 期望表（流水线接线之前）
    log("\n" + "═" * 104)
    log("[D] 第一步（必须）：R 占空比实测 + P1 稀疏腿解析推导 + 3 组期望表 —— 写入时点：")
    log("    weights.npz = 训练终态（仅 W[R,A]/W[R,B] 两条终值 + 5 条剪链 data=0），")
    log(f"    P2/P3/M12/F_1/F_2/F_all 尚未接任何边（nnz={NNZ_R:,}，仿真计数 SIM={SIM_N}）；")
    log("    本段之后才进入 [G] 扫描接线（任何比较器/AND 接线 = 本段之后）。")
    hr("═")

    # 自检：14 条流水线边此刻全部不存在（磁盘状态证明 [D] 先行）
    Wd = read_W(DD)
    nnz_d = int(Wd.nnz)
    _probe_pairs = [
        (E[P2_IDX[0]], ND["P2"]), (E[P2_IDX[1]], ND["P2"]), (ND["P2"], ND["P2"]),
        (E[P3_IDX[0]], ND["P3"]), (E[P3_IDX[1]], ND["P3"]), (ND["P3"], ND["P3"]),
        (ND["R"], ND["M12"]), (ND["P2"], ND["M12"]),
        (ND["P2"], ND["F_1"]), (ND["P3"], ND["F_1"]),
        (ND["R"], ND["F_2"]), (ND["P3"], ND["F_2"]),
        (ND["M12"], ND["F_all"]), (ND["P3"], ND["F_all"]),
    ]
    absent = all(edge_val(Wd, a, b) is None for a, b in _probe_pairs)
    del Wd
    gc.collect()
    d先行 = (nnz_d == NNZ_R and absent)
    log(f"    磁盘状态自检：nnz={nnz_d:,}（期望 {NNZ_R:,}）  "
        f"14 条流水线边全部不存在：{'✓' if absent else '✗'}  ⇒ [D] 先行 {'✓' if d先行 else '✗'}")

    finA = tests["finalA"]
    r_times = finA["r_times"]
    gaps = gaps_of(r_times)
    gap_set = sorted(set(gaps)) if gaps else []
    late_duty = finA["r_late"] / float(STEPS - LATE_T)
    full_duty = finA["r_cnt"] / float(STEPS)
    log(f"\n    实测（刺激 A 全程 320 步，amp=0）：R 首放 {finA['r_first']}  "
        f"总放电 {finA['r_cnt']}  末窗 {finA['r_late']}/{STEPS - LATE_T}  "
        f"末窗占空 {late_duty:.3f}  全程占空 {full_duty:.3f}")
    log(f"    间隔集合 {gap_set}  稳定周期 {finA['G']}  时刻 {fmt_times(r_times)}")
    is_cont = finA["r_late"] >= (STEPS - LATE_T)
    if is_cont:
        cls = "duty-100 连续源"
    elif gap_set:
        cls = f"稀疏源（周期 {finA['G']}，占空 ~{late_duty:.2f}）"
    else:
        cls = "静默（训练失败档，无法实测占空比）"
    log(f"    ⇒ 占空比类别：{cls}")
    log("")
    log("    流水线运行与本测试的等价性（为什么本实测可直接当 AND 输入口径）：")
    log("      流水线刺激 = E0(前150步) + 刺激全程320步；剪链保留 ⇒ E 波止于 E5，")
    log("      E6–E9 不放电、B 不被链点着；A 直激下 A 每步都放 ⇒ R 输入逐拍相同、")
    log("      周期同为 10；R 的原生入边邻居在流水线中不放电（选点保证）且 R 的出边")
    log("      只有 →M12/→F_2（无回授）⇒ amp=0 时 R 占空比在流水线运行中不变。")
    log("      B 组（T2）：A 走波尾，R 末窗 0（P51/P54 已验证；本实验逐组前提层复验）。")
    log("")
    log("    AND 结构（诊断栈 4 个 AND，P37/P54 同构）：")
    log(f"      F_1 = P2∧P3   双比较器连续源：每路 {W_AND:g}（P26/P32 双连续口径）")
    log("      F_2 = P1∧P3   P1 稀疏腿 + P3 连续腿")
    log("      M12 = P1∧P2   P1 稀疏腿 + P2 连续腿（F_3 复用）")
    log("      F_all = M12∧P3  M12 稀疏腿（M12 每 R 脉冲发一发 ⇒ 同为周期 10）+ P3 连续腿")
    log("")
    T_eff = min(gap_set) if gap_set else 10
    if not gap_set:
        log("    ⚠ 无实测间隔（R 未放电）—— 退化用 P46 已验证周期 10 定窗（如实标注）")
    lower, upper, dg = and_window(T_eff, W_AND)
    W_SPARSE, w_note = pick_weight(lower, upper)
    log(f"    P1 稀疏腿解析窗口（周期 T={T_eff}，精确递推 = P46 r_model 同款语义）：")
    log(f"      参数 decay={dg['d']:.6f} tonic={dg['ton']:.4f} v_rest={dg['v_rest']:.6f}  "
        f"连续腿单路稳态 v_ss({W_AND:g})={dg['vss_c']:.6f}（<1 静默 ✓）")
    log(f"      下界【双输入必点火】：v_pre = v_ss·(1-d^({T_eff}-1)) = {dg['v_pre']:.6f}；"
        f"脉冲拍 v' = {dg['v_pre'] * dg['d'] + dg['ton'] + GAIN * W_AND:.6f} + {GAIN:g}·W ≥ 1"
        f"  ⇒ W ≥ {lower:.6f}")
    log(f"      上界【仅稀疏脉冲必静默】：V∞ < 1 ⇒ W < {upper:.6f}")
    log(f"      窗口 W ∈ [{lower:.6f}, {upper:.6f})  ⇒ 取值：{w_note}")
    log(f"      （P51/P54 同口径窗口 [0.615990, 0.656189) 取 0.64 —— "
        f"{'逐值一致 ✓' if abs(lower - 0.615990) < 1e-5 and abs(upper - 0.656189) < 1e-5 else f'本实测 [{lower:.6f},{upper:.6f})'}）")
    in_win = lower <= W_SPARSE < upper
    log(f"      落窗自检：{'✓' if in_win else '✗'}   与口径 0.64 一致："
        f"{'✓' if abs(W_SPARSE - 0.64) < 1e-9 else '✗（如实报，不调参）'}")
    log("")
    log("    比较器位置对（P54 已验证，不重标定）：P2=(E5,E4)、P3=(E4,E3)，index ≥3 稳态波节点；")
    log("      末写序 E3=152、E4=153、E5=154(A 波尾)/319(A 直激) ⇒ 真值只由接线方向决定，")
    log("      与刺激选择解耦（T2 换刺激 B→A 只动 P1，不翻转 P2/P3）。")
    log("      比较器权重：W_SET=+60  W_RST=−60  W_SELF=+30。")
    log("")
    log("    诊断规则（同 P37/P40）：F_all ON ⇒ 无阻塞；否则看 ON 的 F_i 集合 ——")
    log("        恰 1 个 ON ⇒ 阻塞=该前提；0 个 ON ⇒ 无单一解；≥2 个 ON ⇒ 逻辑不可达")
    log("")
    log("    3 组完整期望表（跑之前写入；判 ON = 末窗 t≥220 ≥1 发）：")
    log(f"  {'组':<5s}{'说明':<14s}{'刺激':>4s}{'P2cfg':>7s}{'P3cfg':>7s} │"
        f"{'P1':>5s}{'P2':>5s}{'P3':>5s} │{'F_1':>5s}{'F_2':>5s}{'M12':>5s}{'F_all':>7s} │ 诊断")
    EXPECT = {}
    for c in CASES:
        x = expect_case(c)
        EXPECT[c["tag"]] = x
        log(f"  {c['tag']:<5s}{c['note']:<14s}{c['stim']:>4s}"
            f"{'ON' if c['p2'] else 'OFF':>7s}{'ON' if c['p3'] else 'OFF':>7s} │"
            f"{onoff(x['P1']):>5s}{onoff(x['P2']):>5s}{onoff(x['P3']):>5s} │"
            f"{onoff(x['F_1']):>5s}{onoff(x['F_2']):>5s}{onoff(x['M12']):>5s}"
            f"{onoff(x['F_all']):>7s} │ {x['diag']}")
    log("")
    log("    期望推演对账（任务书 3 行）：")
    log("      T1 (A,ON,ON) → F_all ON 诊断「无阻塞」")
    log("      T2 (B,ON,ON) → OFF「阻塞=P1」（P1 假由换刺激实现）")
    log("      T3 (A,OFF,ON) → OFF「阻塞=P2」")
    log("")
    log(f"    权重表：比较器 置位 {W_SET:+g} / 复位 {W_RST:+g} / 自持 {W_SELF:+g}；"
        f"AND 连续腿 {W_AND:g}；P1 稀疏腿 {W_SPARSE:g}（R→M12、R→F_2、M12→F_all 同腿）")
    log(f"    边数预算：训练态 {NNZ_R:,}（+2）；每组流水线态 = 训练态 +14 = {NNZ_PIPE:,}"
        f"（= {BASE_NNZ:,}+16）；3 组 × 3 档边集合完全相同（ON/OFF 只调方向）⇒ nnz 恒等")

    # ─────────────────────────────── [G] 测试扫描：3 档 × {空白, T1, T2, T3}
    log("\n" + "═" * 104)
    log("[G] 测试扫描：3 档 amp ∈ {0, 0.05, 0.1} × {空白, T1, T2, T3}"
        "（每档先跑该档空白对照 —— 该档噪声的自发活动）")
    hr("═")
    W_train = read_W(DD)
    tr_cuts = [edge_val(W_train, pre, post) for pre, post in CUT_EDGES]
    tr_ok = (int(W_train.nnz) == NNZ_R
             and abs((edge_val(W_train, A, R) or -1) - wA_fin) < 1e-6
             and abs((edge_val(W_train, B, R) or -1) - wB_fin) < 1e-6
             and all(v is not None and abs(v) < 1e-12 for v in tr_cuts))
    log(f"    训练终态底稿：nnz={W_train.nnz:,}（期望 {NNZ_R:,}）  "
        f"W[R,A]={edge_val(W_train, A, R)}  W[R,B]={edge_val(W_train, B, R)}  "
        f"剪链 5 条={tr_cuts}  {'✓' if tr_ok else '✗'}")

    watch = tuple(E + I_LIST + [ND[n] for n in NAMES])
    scan = {}        # (li, tag) -> row
    blanks = []      # 每档空白记录
    integ_all = True
    stim_all = True

    def node_metrics(r):
        """7 读出节点的末窗/末电位/周期指标 + ON 判定。"""
        m, detail = {}, {}
        for nm in NAMES:
            nd = ND[nm]
            late = [t for t in r["times"][nd] if t >= LATE_T]
            li = lock_info(r["times"][nd])
            duty = len(late) / float(STEPS - LATE_T)
            on = len(late) > 0
            m[nm] = on
            detail[nm] = dict(on=on, late=len(late), cnt=r["counts"][nd], duty=duty,
                              v_end=r["v"][nd], gaps=li["gaps"], G=li["G"],
                              times=list(r["times"][nd]), first=r["first"].get(nd))
        m["P1"] = m["R"]
        detail["P1"] = detail["R"]
        return m, detail

    for li, (amp, hz, why) in enumerate(TEST_LEVELS, 1):
        log("\n" + "─" * 104)
        log(f"档#{li} amp={amp:g} hz={hz:g} p={hz * 0.020:.4f}/拍（{why}）")

        # ── 空白对照（T1 全接线配置；该档噪声的自发活动）
        spec_t1 = build_spec(True, True, ND)
        wres = wire(spec_t1, W_train, f"档{li} 空白")
        fb, bad_fb = load_check(f"档{li} 空白", amp, hz, spec_t1)
        r = run_sim(fb, stim_blank, watch)
        del fb
        gc.collect()
        m_b, d_b = node_metrics(r)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][ND[nm]] for nm in NAMES)
        resid_b = r["total"] - e_sum - i_sum - n_sum
        polluted = any(d_b[nm]["late"] > 0 for nm in NAMES)
        blanks.append(dict(amp=amp, hz=hz, total=r["total"], resid=resid_b,
                           late={nm: d_b[nm]["late"] for nm in NAMES},
                           cnt={nm: d_b[nm]["cnt"] for nm in NAMES},
                           lit=(r["total"] > 0), polluted=polluted,
                           nnz_ok=wres["nnz_ok"] and wres["csr_ok"] and not bad_fb,
                           secs=r["secs"]))
        integ_all = integ_all and wres["nnz_ok"] and wres["csr_ok"] and not bad_fb
        log(f"     空白（T1 接线、不刺激）：全脑 {r['total']:,}  链外残余 {resid_b:,}  "
            f"耗时 {r['secs']:.1f}s")
        log(f"       读出 7 节点 末窗： " + "  ".join(
            f"{nm}={d_b[nm]['late']}" for nm in NAMES))
        log(f"       读出 7 节点 总放： " + "  ".join(
            f"{nm}={d_b[nm]['cnt']}" for nm in NAMES))
        log(f"       ⇒ 判定层污染：{'是（读出节点末窗 ≥1 发）' if polluted else '否（判定层静默）'}"
            f"   nnz/回读 {'✓' if blanks[-1]['nnz_ok'] else '✗'}")
        if amp == 0.0:
            log(f"       amp=0 空白全静默自检：{'✓' if blank_ok(r) else '✗'}")

        # ── 三组
        for c in CASES:
            tag = c["tag"]
            present = A if c["stim"] == "A" else B
            x = EXPECT[tag]
            spec = build_spec(c["p2"], c["p3"], ND)
            log(f"\n     ── 档#{li} 组 {tag}（{c['note']}）  刺激 {c['stim']} 全程 {STEPS} 步 "
                f"+ E0 前 {STIM_STEPS} 步   P2={'ON' if c['p2'] else 'OFF'} "
                f"P3={'ON' if c['p3'] else 'OFF'}   amp={amp:g}")
            log(f"        期望 P1={onoff(x['P1'])} P2={onoff(x['P2'])} P3={onoff(x['P3'])} │ "
                f"F_1={onoff(x['F_1'])} F_2={onoff(x['F_2'])} M12={onoff(x['M12'])} "
                f"F_all={onoff(x['F_all'])} │ 诊断期望「{x['diag']}」")
            wres = wire(spec, W_train, f"档{li} {tag}")
            fb, bad_fb = load_check(f"档{li} {tag}", amp, hz, spec)
            r = run_sim(fb, make_group_stim(present), watch)
            del fb
            gc.collect()

            e_sum = sum(r["counts"][e] for e in E)
            i_sum = sum(r["counts"][i] for i in I_LIST)
            n_sum = sum(r["counts"][ND[nm]] for nm in NAMES)
            resid = r["total"] - e_sum - i_sum - n_sum
            late_present = sum(1 for t in range(LATE_T, STEPS) if present in r["per"][t])
            stim_ok = (late_present == STEPS - LATE_T)
            log(f"        全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  读出 {n_sum} "
                f"⇒ 链外残余 {resid:,}（amp=0 应为 0；噪声档含噪声点火属预期，如实记录）  "
                f"刺激末窗 {late_present}/{STEPS - LATE_T} "
                f"{'✓' if stim_ok else '✗'}   耗时 {r['secs']:.1f}s")

            m, detail = node_metrics(r)
            for nm in NAMES:
                d = detail[nm]
                log(f"        {nm:<5s}#{ND[nm]:<7d} 首放 {str(d['first']):>4s}  "
                    f"总 {d['cnt']:>4d}  末窗 {d['late']:>3d}  占空 {d['duty']:>5.2f}  "
                    f"末电位 {d['v_end']:.6f}  间隔 {d['gaps']}  周期 {d['G']}  "
                    f"→ {onoff(d['on'])}")

            ok_p = {k: (m[k] == x[k]) for k in ("P1", "P2", "P3")}
            ok_f = {k: (m[k] == x[k]) for k in ("F_1", "F_2", "M12", "F_all")}
            f_all_by_meas = m["P1"] and m["P2"] and m["P3"]
            ok_fall_meas = (m["F_all"] == f_all_by_meas)
            diag_m = diag_of(m["F_all"], m["F_1"], m["F_2"], m["M12"])
            ok_diag = (diag_m == x["diag"])
            cell_ok = all(ok_p.values()) and all(ok_f.values()) and ok_diag
            log(f"        ⇒ 末窗判定 P1 {onoff(m['P1'])} / P2 {onoff(m['P2'])} / "
                f"P3 {onoff(m['P3'])} │ F_1 {onoff(m['F_1'])} F_2 {onoff(m['F_2'])} "
                f"M12 {onoff(m['M12'])} │ F_all {onoff(m['F_all'])}")
            log(f"        ⇒ 前提层 {sum(ok_p.values())}/3  F 层 {sum(ok_f.values())}/4  "
                f"F_all=实测前提AND {'✓' if ok_fall_meas else '✗'}   "
                f"诊断：实测「{diag_m}」 期望「{x['diag']}」  {'✓' if ok_diag else '✗'}   "
                f"⇒ 本格 {'✓' if cell_ok else '✗'}")
            log("        尾30 t=%d..%d" % (STEPS - TRACE_N, STEPS - 1))
            log("          刺激 " + bits(r["per"], present, STEPS - TRACE_N, STEPS))
            for nm in NAMES:
                log(f"          {nm:<5s}" + bits(r["per"], ND[nm], STEPS - TRACE_N, STEPS))

            nnz_ok = wres["nnz_ok"] and wres["csr_ok"] and not bad_fb
            integ_all = integ_all and nnz_ok
            stim_all = stim_all and stim_ok
            scan[(li, tag)] = dict(
                amp=amp, hz=hz, tag=tag, case=c, exp=x, meas=m, detail=detail,
                diag_meas=diag_m, ok_p=ok_p, ok_f=ok_f, ok_diag=ok_diag,
                cell_ok=cell_ok, resid=resid, total=r["total"],
                late_present=late_present, stim_ok=stim_ok,
                nnz=wres["nnz"], nnz_ok=nnz_ok, bad_fb=bad_fb,
                per=r["per"], present=present, secs=r["secs"])

    del W_train
    gc.collect()

    # ─────────────────────────────── [H] 判定表 + 空白表 + 边界
    log("\n" + "═" * 104)
    log("[H1] 9 格判定表（3 档 × 3 组；判 ON = 末窗 t≥220 ≥1 拍）")
    hr("═")
    log(f"  {'档':>3s}{'amp':>6s} │ {'组':<4s}{'说明':<14s} │"
        f"{'P1':>5s}{'P2':>5s}{'P3':>5s} │{'F_1':>5s}{'F_2':>5s}{'M12':>5s}{'F_all':>7s} │"
        f"{'诊断实测':<10s}{'诊断期望':<10s}│{'✓':>3s}")
    for li, (amp, hz, why) in enumerate(TEST_LEVELS, 1):
        for c in CASES:
            row = scan[(li, c["tag"])]
            m, x = row["meas"], row["exp"]
            log(f"  {li:>3d}{amp:>6.2f} │ {c['tag']:<4s}{c['note']:<14s} │"
                f"{onoff(m['P1']):>5s}{onoff(m['P2']):>5s}{onoff(m['P3']):>5s} │"
                f"{onoff(m['F_1']):>5s}{onoff(m['F_2']):>5s}{onoff(m['M12']):>5s}"
                f"{onoff(m['F_all']):>7s} │{row['diag_meas']:<10s}{x['diag']:<10s}"
                f"{'✓' if row['cell_ok'] else '✗':>3s}")

    log("\n" + "═" * 104)
    log("[H2] 每档空白对照（该档噪声的自发活动量 + 是否污染判定层）")
    hr("═")
    log(f"  {'档':>3s}{'amp':>6s} │ {'全脑':>7s}{'残余':>7s} │ 读出 7 节点末窗"
        "（R/P2/P3/M12/F_all/F_1/F_2） │ 判定层污染")
    for li, b in enumerate(blanks, 1):
        log(f"  {li:>3d}{b['amp']:>6.2f} │ {b['total']:>7,}{b['resid']:>7,} │ "
            + " ".join(f"{b['late'][nm]:>4d}" for nm in NAMES)
            + f" │ {'是（读出末窗 ≥1 发）' if b['polluted'] else '否'}"
              f"{'（全脑静默）' if b['total'] == 0 else ''}")
    log("  判读：污染 = 该档空白下任一读出节点末窗 t≥220 ≥1 发（判定层读的就是末窗）。")

    # ── 流水线噪声边界（核心产出）
    log("\n" + "═" * 104)
    log("[H3] 流水线噪声边界（三组判定全部正确的最高噪声档）")
    hr("═")
    level_ok = []
    for li, (amp, hz, why) in enumerate(TEST_LEVELS, 1):
        cells = [scan[(li, c["tag"])] for c in CASES]
        n_ok = sum(1 for r in cells if r["cell_ok"])
        ok_l = (n_ok == len(CASES))
        level_ok.append(ok_l)
        bad = [r["tag"] for r in cells if not r["cell_ok"]]
        log(f"  档#{li} amp={amp:g}：3 组全对 {n_ok}/3  ⇒ {'✓ 通过' if ok_l else '✗ 失真组 ' + str(bad)}")
    passed = [TEST_LEVELS[i][0] for i, ok in enumerate(level_ok) if ok]
    boundary = max(passed) if passed else None
    if boundary is None:
        log("  ⇒ 流水线噪声边界：amp=0 即失真（三组无一档全对）—— 如实报")
    elif boundary >= max(t[0] for t in TEST_LEVELS):
        log(f"  ⇒ 流水线噪声边界：amp={boundary:g}（扫描上限；3 档内全对，"
            f"更高档未测、不外推）")
    else:
        log(f"  ⇒ 流水线噪声边界：amp={boundary:g}（三组判定全部正确的最高档；"
            f"下一档 amp={[t[0] for t in TEST_LEVELS if t[0] > boundary][0]:g} 起失真）")
    log("")
    log("  与两单件边界对比（跑前已写入的已验证事实）：")
    log(f"    前提件（P55 判别器测试）：amp={PREMISE_BOUNDARY:g}"
        f"（A 5 档恒 ON；B 首失真 0.05 ⇒ A/B 双全对最高档 0）")
    log(f"    栈件（P39/P50 手工 AND）：amp={STACK_BOUNDARY:g}"
        f"（amp ≤0.05 判断通常存活；0.1 起空白点火，全脑 1903）")
    if boundary is not None:
        log(f"    流水线（本实验）：amp={boundary:g}")
        lim = []
        if boundary < PREMISE_BOUNDARY:
            lim.append("低于两单件")
        if boundary == PREMISE_BOUNDARY:
            lim.append("与前提件同档（流水线被前提件限制）")
        if boundary == STACK_BOUNDARY:
            lim.append("与栈件同档（流水线被栈件限制）")
        if boundary > min(PREMISE_BOUNDARY, STACK_BOUNDARY):
            lim.append("高于较弱单件（组合后未取 min，如实报）")
        log(f"    ⇒ 关系：{'；'.join(lim) if lim else '与两单件均不同档（如实报）'}")

    # ─────────────────────────────── [L] 失真分层（不调参）
    log("\n" + "═" * 104)
    log("[L] 失真分层（不调参、不扫参）：前提层 R 翻 / 比较器层锁存被推 / F 层 AND 贴阈")
    hr("═")
    n_wrong = 0
    for li, (amp, hz, why) in enumerate(TEST_LEVELS, 1):
        for c in CASES:
            row = scan[(li, c["tag"])]
            if row["cell_ok"]:
                continue
            n_wrong += 1
            m, x = row["meas"], row["exp"]
            if m["P1"] != x["P1"]:
                layer = "层1 前提层（R 翻：学件判别在该档被噪声推翻——训练没抗住/测试期推量过余量）"
            elif m["P2"] != x["P2"] or m["P3"] != x["P3"]:
                layer = "层2 比较器层（锁存被推：置位/复位末写序被噪声改写）"
            else:
                layer = "层3 F 层（AND 贴阈：前提层全对，F 层腿被噪声推过阈）"
            log(f"\n  ⚠ 档#{li} amp={amp:g} 组 {tag if False else c['tag']} 失配 → {layer}")
            log(f"    实测 P1 {onoff(m['P1'])}/期望 {onoff(x['P1'])}  "
                f"P2 {onoff(m['P2'])}/{onoff(x['P2'])}  "
                f"P3 {onoff(m['P3'])}/{onoff(x['P3'])}  "
                f"F_1 {onoff(m['F_1'])}/{onoff(x['F_1'])}  "
                f"F_2 {onoff(m['F_2'])}/{onoff(x['F_2'])}  "
                f"M12 {onoff(m['M12'])}/{onoff(x['M12'])}  "
                f"F_all {onoff(m['F_all'])}/{onoff(x['F_all'])}  "
                f"诊断「{row['diag_meas']}」/期望「{x['diag']}」")
            for nm in NAMES:
                d = row["detail"][nm]
                log(f"    {nm:<5s}#{ND[nm]:<7d} 末窗 {d['late']:>3d} 占空 {d['duty']:.2f} "
                    f"末电位 {d['v_end']:.6f} 总 {d['cnt']:>4d} 间隔 {d['gaps']} "
                    f"→ {onoff(d['on'])}（期望 {onoff(x[nm if nm != 'R' else 'P1'])}）")
                log("      尾30 " + bits(row["per"], ND[nm], STEPS - TRACE_N, STEPS))
            log(f"    该格刺激尾30 " + bits(row["per"], row["present"], STEPS - TRACE_N, STEPS))
    if n_wrong == 0:
        log("  无失配：3 档 × 3 组全部与推演一致。")

    # ─────────────────────────────── [J] 判据
    log("\n" + "═" * 104)
    log("[J] 判据")
    hr("═")

    # 判据1 已在 [J1] 计算（c1）
    log(f"  判据1【训练复现 P55 终值】w_A={wA_fin:.6f}（|Δ|={devA:.2e}）/"
        f"w_B={wB_fin:.6f}（|Δ|={devB:.2e}，容差 ±{GIVEN_TOL:g}）  "
        f"amp=0 A={'ON' if tests['finalA']['on'] else 'OFF'} B="
        f"{'ON' if tests['finalB']['on'] else 'OFF'}  写盘回读 {'✓' if writes_ok else '✗'}"
        f"  ⇒ {'✓' if c1 else '✗'}")

    # 判据2：amp=0 三组与 P54 一致
    base_rows = [scan[(1, c["tag"])] for c in CASES]
    c2 = all(r["cell_ok"] for r in base_rows)
    log(f"  判据2【amp=0 三组与 P54 一致（基线）】")
    for r in base_rows:
        log(f"    {r['tag']:<4s} F_all {onoff(r['meas']['F_all'])}  诊断"
            f"「{r['diag_meas']}」/期望「{r['exp']['diag']}」  前提 "
            f"{sum(r['ok_p'].values())}/3  F 层 {sum(r['ok_f'].values())}/4  "
            f"{'✓' if r['cell_ok'] else '✗'}")
    log(f"    ⇒ {'✓' if c2 else '✗'}")

    # 判据3：边界产出 + 对比
    c3 = (boundary is not None)
    log(f"  判据3【流水线噪声边界给出 + 两单件对比】边界 amp="
        f"{('None（amp=0 即失真）' if boundary is None else format(boundary, 'g'))}"
        f"；前提件 {PREMISE_BOUNDARY:g} / 栈件 {STACK_BOUNDARY:g}（对比行见 [H3]）"
        f"  ⇒ {'✓' if c3 else '✗'}")

    # 判据4：每档空白记录
    c4 = (len(blanks) == len(TEST_LEVELS))
    log(f"  判据4【每档空白对照记录】{len(blanks)}/{len(TEST_LEVELS)} 档；污染情况： "
        + "  ".join(f"amp={b['amp']:g}:全脑 {b['total']:,}/"
                    f"{'污染' if b['polluted'] else '静默'}" for b in blanks)
        + f"  ⇒ {'✓' if c4 else '✗'}")

    # 判据5：nnz 自检 + 回读 + amp=0 残余/空白 + 刺激在场
    nnzs = set()
    for li in range(1, len(TEST_LEVELS) + 1):
        for c in CASES:
            nnzs.add(scan[(li, c["tag"])]["nnz"])
    c5_nnz = (integ_all and nnzs == {NNZ_PIPE})
    c5_read = integ_all                     # wire CSR + load fb 回读已并入 integ_all
    resid0 = [scan[(1, c["tag"])]["resid"] for c in CASES]
    c5_resid = all(v == 0 for v in resid0)
    c5_blank0 = blank_ok(blank1) and (blanks[0]["total"] == 0)
    c5_stim = stim_all
    c5 = c5_nnz and c5_read and c5_resid and c5_blank0 and c5_stim
    log(f"  判据5【nnz 自检·回读·amp=0 残余/空白·刺激在场】")
    log(f"    nnz 扫描 9 格：{sorted(nnzs)}（期望均 {NNZ_PIPE:,}）接线 CSR+fb 回读全过："
        f"{'✓' if c5_nnz and c5_read else '✗'}")
    log(f"    amp=0 三组链外残余：{resid0}（期望全 0）：{'✓' if c5_resid else '✗'}   "
        f"amp=0 空白（[C] {blank1['total']:,} / 档1 {blanks[0]['total']:,}）全静默："
        f"{'✓' if c5_blank0 else '✗'}")
    log(f"    刺激在场（9 格末窗 100/100）：{'✓' if c5_stim else '✗'}  ⇒ {'✓' if c5 else '✗'}")

    ok = c1 and c2 and c3 and c4 and c5

    # ─────────────────────────────── [K] 判定
    log("\n" + "═" * 104)
    log("[K] 判定")
    hr("═")
    log(f"    判据1 训练复现 P55（{wA_fin:.6f}/{wB_fin:.6f}，容差 ±{GIVEN_TOL:g}）："
        f"{'✓' if c1 else '✗'}")
    log(f"    判据2 amp=0 三组与 P54 一致：{'✓' if c2 else '✗'}")
    log(f"    判据3 流水线噪声边界给出：{'✓' if c3 else '✗'}   "
        f"边界 amp={('None' if boundary is None else format(boundary, 'g'))}"
        f"（前提件 {PREMISE_BOUNDARY:g} / 栈件 {STACK_BOUNDARY:g}）")
    log(f"    判据4 每档空白记录：{'✓' if c4 else '✗'}   "
        f"污染档 = {[b['amp'] for b in blanks if b['polluted']]}")
    log(f"    判据5 nnz/回读/残余/空白/刺激：{'✓' if c5 else '✗'}")
    log("")
    log(f"    ⇒ P57 {'判据 1-5 全过' if ok else '有未通过项（如实报，不调参、不反复 edit）'}")
    log(f"    ⇒ 流水线噪声边界 amp="
        f"{('None（amp=0 即失真）' if boundary is None else format(boundary, 'g'))}"
        f"；失配格 {n_wrong}/9（分层见 [L]）")
    log("")
    log(f"输出：{LOG_PATH}")
    log("数据：data/fly-data-pipenoise/（本次唯一新建目录；其他 data 目录未碰）")
    hr("═")
    return ok


def build_spec(p2_on, p3_on, ND_):
    """流水线 14 条边（ON/OFF 只调 +60/−60 方向，边集合恒等）。"""
    R = ND_["R"]
    P2 = ND_["P2"]
    P3 = ND_["P3"]
    M12 = ND_["M12"]
    FALL = ND_["F_all"]
    F1 = ND_["F_1"]
    F2 = ND_["F_2"]
    i2s, i2r = P2_IDX if p2_on else (P2_IDX[1], P2_IDX[0])
    i3s, i3r = P3_IDX if p3_on else (P3_IDX[1], P3_IDX[0])
    mk2 = "" if p2_on else "（OFF 态：输入对已交换）"
    mk3 = "" if p3_on else "（OFF 态：输入对已交换）"
    spec = [
        (E[i2s], P2, W_SET, f"E{i2s}(#{E[i2s]}) → P2 置位 {W_SET:+g}{mk2}"),
        (E[i2r], P2, W_RST, f"E{i2r}(#{E[i2r]}) → P2 复位 {W_RST:+g}{mk2}"),
        (P2, P2, W_SELF, "P2 → P2 自持（锁存）"),
        (E[i3s], P3, W_SET, f"E{i3s}(#{E[i3s]}) → P3 置位 {W_SET:+g}{mk3}"),
        (E[i3r], P3, W_RST, f"E{i3r}(#{E[i3r]}) → P3 复位 {W_RST:+g}{mk3}"),
        (P3, P3, W_SELF, "P3 → P3 自持（锁存）"),
        (R, M12, W_SPARSE, f"R(#{R}) → M12 稀疏腿 {W_SPARSE:g}（F_3=P1∧P2）"),
        (P2, M12, W_AND, f"P2 → M12 连续腿 {W_AND:g}"),
        (P2, F1, W_AND, f"P2 → F_1 {W_AND:g}（F_1=P2∧P3 双连续）"),
        (P3, F1, W_AND, f"P3 → F_1 {W_AND:g}"),
        (R, F2, W_SPARSE, f"R(#{R}) → F_2 稀疏腿 {W_SPARSE:g}（F_2=P1∧P3）"),
        (P3, F2, W_AND, f"P3 → F_2 连续腿 {W_AND:g}"),
        (M12, FALL, W_SPARSE, f"M12 → F_all 稀疏腿 {W_SPARSE:g}"),
        (P3, FALL, W_AND, f"P3 → F_all 连续腿 {W_AND:g}"),
    ]
    assert len(spec) == 14, len(spec)
    return spec


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    try:
        ok = main()
    except Exception:                                           # noqa: BLE001
        log(traceback.format_exc())
        raise
    sys.exit(0 if ok else 1)
