#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P58 F 层抗噪单变量实验：只改 F 层 AND 连续腿权重，层3 失真能否消除？

唯一变量：F_1 / M12 / F_all 的连续腿权重 0.103 → 解析算出的抗噪值。
不动：前提 R（干净训练 P46 终值 w_A=0.243480 / w_B=0.136564）、稀疏腿 W_sparse=0.64、
      比较器 60/−60/30。

[D] 段（接线之前写，精确递推，不用瞬时近似）推导出**窗口为空**这一结论：
  上界【抗 2 连发】：单路连续腿稳态 v_ss(w) + amp(1+d) < 1  ⇒ w < W_HI ≈ 0.0826
  下界【稀疏腿周期点火】：W_sparse=0.64 固定，脉冲拍精确递推
      v_ss(w)·(1-d^(T-1))·d + tonic + gain·(w + W_sparse) ≥ 1 ⇒ w ≥ W_LO ≈ 0.0980
  ⇒ [W_LO, W_HI) 是**空窗**：单变量不可能同时做到「单路挡 2 连发」与「稀疏腿仍点火」。
  故取两个解析锚点各跑一遍（算术取值，不扫参）：
    A = 0.10   保 amp=0 语义可行域的最小 0.01 格（W_LO 之上）——单变量实验值
    B = 0.075  派文中值（朴素窗口中值），低于 W_LO —— 空窗诊断对照

判据（跑前写死，跑完如实对照）：
  1 [D] 窗口推导先行（磁盘自检：14 条流水线边全不存在）+ 精确递推（非瞬时）
  2 训练复现 P46 干净终值 0.243480 / 0.136564（|Δ|<1e-6）+ 终态 A ON / B OFF
  3 配置 A 的 amp=0 三组与 P54 逐值一致（核心回归）
  4 配置 A 的 T3@amp=0.05 是否不再假 ON（核心：层3 能否靠 F 权重消除）
  5 配置 A 的 T2@amp=0.05 仍 ✗（前提层未动 —— 「只抬一处」边界对照）
  6 三档 × 3 组全表 + 每档空白；nnz 自检（NNZ_R / NNZ_PIPE）+ CSR/fb 回读
  7 配置 B 的 amp=0 回归破坏测量（空窗的实测证据：稀疏腿 AND 灭）

硬约束：只写 src/build/p58_fnoise.py、results/p58_fnoise.log、新建 data/fly-data-fnoise/；
        不碰其他 data 目录；不改 docs；不 commit；一次运行到底不反复 edit；不扫参；如实报。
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
DD = os.path.join(ROOT, "data", "fly-data-fnoise")              # 本次唯一新建/写的数据目录
LOG_PATH = os.path.join(ROOT, "results", "p58_fnoise.log")

STEPS = 320
TRAIN_STIM = 150              # 训练刺激窗（前 150 步）
STIM_STEPS = 150              # 流水线运行的 E0 链驱动窗
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220（STEPS=320）
TRACE_N = 30
ETA = 7.782662e-04            # P46 第 2 轮验证 η（P49/P51/P54/P55 同值）
W_A_INIT = 0.010              # 初值：太弱（故意错）
W_B_INIT = 0.300              # 初值：太强（故意错）
BASE_NNZ = 25582997
NNZ_R = BASE_NNZ + 2          # 训练态：+W[R,A]、+W[R,B]（剪链只改 data，nnz 不变）
NNZ_PIPE = BASE_NNZ + 16      # 流水线态：训练态 +14（比较器 4 + 自持 2 + AND 8）
CELL_TYPE = "KCab"
CHAIN_W = 30.0
MAX_EPOCH = 40                # 20 A 试次 + 20 B 试次交替（P46/P54 口径，干净训练）

# P46/P54 干净训练终值（本实验的前提，不重训噪声版）
GIVEN_WA = 0.243480
GIVEN_WB = 0.136564
GIVEN_TOL = 1e-6

# 手工比较器 / AND（P31/P32/P34/P26/P32 已验证值，不重标定）
W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_CONT_OLD = 0.103            # P54/P57 的连续腿权重（本实验的唯一变量）
W_SPARSE = 0.64               # P1 稀疏腿（P51/P54 [D] 同口径窗口 [0.615990, 0.656189)）—— 不动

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

# 3 档测试噪声（P57 同结构）：(amp, hz, 理由)
TEST_LEVELS = [
    (0.00, 0.0, "零噪声基线：应与 P54 一致（判据3）"),
    (0.05, 1.2, "P57 层1/层3 首失真档"),
    (0.10, 1.2, "P55 训练噪声档；P39 空白点火档"),
]

# 单件边界（P55/P57 已验证事实，跑前写入）
PREMISE_BOUNDARY = 0.0              # P55 判别器测试：B 首失真 0.05 ⇒ A/B 双全对最高档 = 0
STACK_BOUNDARY = 0.05               # P39/P50 手工 AND：amp ≤0.05 存活；0.1 起空白点火

W_CONT = None                 # 当前配置的连续腿权重（[G] 每配置前赋值）
M_DECAY = None
M_TONIC = None
W_THR = None
K_V = None                    # gain/(1-decay)
V_REST = None                 # tonic/(1-decay)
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
    return dict(G=int(G), lock=int(ts[j + 1]), stable_n=len(g) - 1 - j, gaps=sorted(set(g)))


def fmt_times(ts):
    if not ts:
        return "—"
    if len(ts) <= 40:
        return compress_ranges(ts)
    return f"{len(ts)} 发（首 {ts[0]} 末 {ts[-1]}，间隔集合 {lock_info(ts)['gaps']}）"


def run_sim(fb, stim_fn, watch):
    """跑 STEPS 步；stim_fn(t) 返回该拍要刺激的节点列表或 None。
    噪声由 fb.step() 内部产生（noise_amp/noise_hz 调用前设好）；reset(seed=11) ⇒ 噪声流固定。"""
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


# ── 刺激函数（训练/测试 = P46 口径，无 E0）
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
    v_ss_ = (GAIN * w + M_TONIC) / (1.0 - M_DECAY)
    if v_ss_ <= 1.0:
        return 0
    T = int(math.ceil(math.log(1.0 - 1.0 / v_ss_) / math.log(M_DECAY)))
    if T < 1:
        T = 1
    return steps // T


# ────────────────────────────────────────────────────────── 测试（P46 口径）
def run_test(label, stim_fn, wA, wB):
    pname = "A" if stim_fn is stim_a_test else "B"
    present = A if pname == "A" else B
    other = B if pname == "A" else A
    oname = "B" if pname == "A" else "A"
    fb = load_fb(DD, f"测试 {label}", 0.0, 0.0)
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
        f"{oname} 总 {r['counts'][other]:>3d}   全脑 {r['total']:,}   耗时 {r['secs']:.1f}s")
    log("     尾30 t=%d..%d" % (STEPS - TRACE_N, STEPS - 1))
    log("       A " + bits(r["per"], A, STEPS - TRACE_N, STEPS))
    log("       B " + bits(r["per"], B, STEPS - TRACE_N, STEPS))
    log("       R " + bits(r["per"], R, STEPS - TRACE_N, STEPS))
    return dict(label=label, wA=wA, wB=wB, on=on,
                r_first=r["first"].get(R), r_cnt=r["counts"][R], r_late=late_R,
                v_end=r["v"][R], p_cnt=r["counts"][present], p_late=late_P,
                o_cnt=r["counts"][other], total=r["total"], G=li["G"],
                gaps=li["gaps"], r_times=list(r["times"][R]))


# ────────────────────────────────────────────────────────── 训练（P46/P54 干净模板）
def train(eta, tag, wA=W_A_INIT, wB=W_B_INIT):
    """交替 epoch 训练 40 次（奇=A、偶=B），amp=0 干净训练。返回 (hist, writes_ok)。"""
    R = ND["R"]
    hist = {0: dict(ep=0, trial="—", r=None, err=False,
                    wA0=wA, wA1=wA, wB0=wB, wB1=wB, ok=True, secs=0.0)}
    writes_ok = True
    for ep in range(1, MAX_EPOCH + 1):
        isA = (ep % 2 == 1)
        fb = load_fb(DD, f"{tag} ep{ep}", 0.0, 0.0)
        r = run_sim(fb, stim_a_train if isA else stim_b_train, (A, B, R))
        del fb
        gc.collect()
        rc = int(r["counts"][R])
        wA0, wB0 = wA, wB
        if isA:
            trial = "A"
            err = (rc == 0)                      # 期望 ON 却没放 = 漏报误差
            if err:
                wA = wA + eta * TRAIN_STIM       # 误差驱动：长
            vr = write_edge(A, R, wA, NNZ_R)
            pred = r_model(wA0)
            upd = (f"w_A {wA0:.6f} → {wA:.6f}（η·150={eta * TRAIN_STIM:+.6f}"
                   f"{'，误差' if err else '，无误差不动'}）  w_B {wB0:.6f} 不动")
        else:
            trial = "B"
            err = (rc > 0)                       # 期望 OFF 却放了 = 误报误差
            if err:
                wB = wB - eta * rc               # 误差驱动：缩
            vr = write_edge(B, R, wB, NNZ_R)
            pred = r_model(wB0)
            upd = (f"w_B {wB0:.6f} → {wB:.6f}（-η·r={(-eta * rc) if err else 0.0:+.6f}"
                   f"{'，误差' if err else '，无误差不动'}）  w_A {wA0:.6f} 不动")
        writes_ok = writes_ok and vr["ok"]
        log(f"     ep{ep:02d} [{trial}试次] r={rc:<3d} 模型r={pred:<3d} "
            f"误差={'是' if err else '否'}  {upd}  "
            f"nnz={vr['nnz']:,} {'✓' if vr['nnz_ok'] else '✗'}  "
            f"回读 {fmt_w(vr['got'])} {'✓' if vr['val_ok'] else '✗'}  "
            f"A={r['counts'][A]:<4d} B={r['counts'][B]:<4d}  ({r['secs']:.1f}s)")
        hist[ep] = dict(ep=ep, trial=trial, r=rc, err=err,
                        wA0=wA0, wA1=wA, wB0=wB0, wB1=wB, ok=vr["ok"],
                        secs=r["secs"])
    return hist, writes_ok


def print_curve(hist, title):
    log("\n" + "═" * 104)
    log(title)
    hr("═")
    log(f"  {'ep':>4s} {'试次':>4s} {'r':>4s} {'误差':>4s} │{'w_A':>10s} {'Δw_A':>10s} │"
        f"{'w_B':>10s} {'Δw_B':>10s}")
    for ep in range(0, MAX_EPOCH + 1):
        h = hist[ep]
        dA = h["wA1"] - h["wA0"]
        dB = h["wB1"] - h["wB0"]
        log(f"  {ep:>4d} {h['trial']:>4s} "
            f"{('—' if h['r'] is None else h['r']):>4} "
            f"{('—' if ep == 0 else ('是' if h['err'] else '否')):>4} │"
            f"{h['wA1']:>10.6f} {(0.0 if ep == 0 else dA):>10.6f} │"
            f"{h['wB1']:>10.6f} {(0.0 if ep == 0 else dB):>10.6f}")


def blank_ok(blank):
    return blank["total"] == 0


# ────────────────────────────────────────────────────────── AND 权重解析窗口
def and_lower_upper(T, w_cont):
    """稀疏路（周期 T）→ AND 的解析窗口（精确递推，P37/P46 r_model 同款语义）。

    下界（双输入必须点火）：F 每逢稀疏脉冲放电 ⇒ 上次放电后 T−1 拍只有连续腿，
      脉冲拍 v = v_pre·d + tonic + gain·(w_cont + W) ≥ 1。
    上界（仅稀疏脉冲必须静默）：无连续腿时的周期轨道峰值 V∞ < 1。
    """
    d, ton = M_DECAY, M_TONIC
    v_rest = ton / (1.0 - d)
    vss_c = v_rest + GAIN * w_cont / (1.0 - d)
    v_pre = vss_c * (1.0 - d ** (T - 1))
    lower = (1.0 - v_pre * d - ton - GAIN * w_cont) / GAIN
    plain = ton * (1.0 - d ** (T - 1)) / (1.0 - d)
    upper = ((1.0 - d ** T) - plain * d - ton) / GAIN
    diag = dict(v_rest=v_rest, vss_c=vss_c, v_pre=v_pre, plain=plain, d=d, ton=ton)
    return lower, upper, diag


def grid_ge(x, step=0.01):
    """≥x 的最小 step 格（算术取值，非搜索）。"""
    return math.ceil(x / step - 1e-12) * step


# ────────────────────────────────────────────────────────── 语义推演
def diag_of(f_all, f1, f2, f3):
    """诊断规则（期望与实测共用同一函数，P37/P40/P54 同款）。"""
    if f_all:
        return "无阻塞"
    on = [i for i, x in ((1, f1), (2, f2), (3, f3)) if x]
    if len(on) == 1:
        return f"阻塞=P{on[0]}"
    if len(on) == 0:
        return "无单一解"
    return "多阻塞(" + "+".join(f"P{i}" for i in on) + ")"


def expect_case(c):
    """由语义逐组算出期望；不读任何实测。"""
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
def build_spec(p2_on, p3_on, ND_, w_cont):
    """流水线 14 条边（ON/OFF 只调 +60/−60 方向，边集合恒等）。连续腿 = w_cont（唯一变量）。"""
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
        (P2, M12, w_cont, f"P2 → M12 连续腿 {w_cont:g}"),
        (P2, F1, w_cont, f"P2 → F_1 {w_cont:g}（F_1=P2∧P3 双连续）"),
        (P3, F1, w_cont, f"P3 → F_1 {w_cont:g}"),
        (R, F2, W_SPARSE, f"R(#{R}) → F_2 稀疏腿 {W_SPARSE:g}（F_2=P1∧P3）"),
        (P3, F2, w_cont, f"P3 → F_2 连续腿 {w_cont:g}"),
        (M12, FALL, W_SPARSE, f"M12 → F_all 稀疏腿 {W_SPARSE:g}（周期 10）"),
        (P3, FALL, w_cont, f"P3 → F_all 连续腿 {w_cont:g}"),
    ]
    assert len(spec) == 14, len(spec)
    return spec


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


# ────────────────────────────────────────────────────────── 主流程
def main():
    global FH, M_DECAY, M_TONIC, W_THR, K_V, V_REST, W_CONT
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    FH = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P58  F 层抗噪单变量实验：只改 F 层 AND 连续腿权重（0.103 → 解析值）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"A=E5(#{A})  B=E10(#{B})  η={ETA:g}（P46 干净训练口径，40 epoch）")
    log("变量：F_1/M12/F_all 的连续腿 0.103 → [D] 解析值；不动：前提 R（0.243480/0.136564）、"
        "稀疏腿 0.64、比较器 60/−60/30")
    log("目标：P57 的层3 失真（F 层 ASND 贴阈）能否只靠抬这一处消除")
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
    global M_DECAY, M_TONIC, W_THR, K_V, V_REST, W_CONT

    # ─────────────────────────────── [0] 数据目录（唯一新建）
    log("\n[0] 数据目录：从 data/fly-data-depth20 复制到 data/fly-data-fnoise（本次唯一新建/写目录）")
    if os.path.isdir(DD):
        for _ in range(5):
            try:
                shutil.rmtree(DD)
                break
            except Exception:                               # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-fnoise")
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

    # ─────────────────────────────── [B] 前提1 接线（P46/P54 结构逐值复现）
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
    log("      理由（P46/P51/P54 已验证）：不剪则单独刺激 A 时 B 被链式点着，经 W[R,B] 污染 r。")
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
    K_V = GAIN / (1.0 - M_DECAY)
    V_REST = M_TONIC / (1.0 - M_DECAY)
    del fb
    gc.collect()
    log(f"        空白跑 {STEPS} 步：全脑 {blank1['total']:,}  "
        f"耗时 {blank1['secs']:.1f}s   空白对照全静默：{'✓' if blank_ok(blank1) else '✗'}")
    log(f"        模型参数 decay={M_DECAY:.6f} tonic={M_TONIC:.4f} gain={GAIN:g}  "
        f"单路点火阈 W_THR=(1-decay-tonic)/gain={W_THR:.6f}")
    log(f"        v_rest={V_REST:.6f}  v_ss(w)=v_rest+{K_V:.4f}·w")

    # ─────────────────────────────── [F] 干净训练（P46/P54 口径，amp=0）
    log("\n" + "═" * 104)
    log(f"[F] 干净训练（η={ETA:g}，amp=0 无噪声，40 epoch）：前提必须是 P46 干净终值，"
        "不重训噪声版")
    hr("═")
    hist, writes_ok = train(ETA, "训练")
    print_curve(hist, "[W] w 曲线（η 固定不调）")

    wA_fin = hist[MAX_EPOCH]["wA1"]
    wB_fin = hist[MAX_EPOCH]["wB1"]
    n_errA = sum(1 for e in range(1, MAX_EPOCH + 1) if hist[e]["trial"] == "A" and hist[e]["err"])
    n_errB = sum(1 for e in range(1, MAX_EPOCH + 1) if hist[e]["trial"] == "B" and hist[e]["err"])
    log(f"\n    训练终态：w_A={wA_fin:.6f}（A 侧误差 {n_errA} 次）  "
        f"w_B={wB_fin:.6f}（B 侧误差 {n_errB} 次）")

    # ─────────────────────────────── [T] 终态两档测试（amp=0）
    log("\n" + "═" * 104)
    log("[T] 训练后终态两档测试（amp=0，P46 复现口径：刺激全程 320 步、无 E0）")
    hr("═")
    tests = {}
    tests["finalA"] = run_test("终态A", stim_a_test, wA_fin, wB_fin)
    tests["finalB"] = run_test("终态B", stim_b_test, wA_fin, wB_fin)

    log("\n" + "─" * 104)
    log("[J2] 判据2【训练复现 P46 干净终值 + 两态判定】")
    devA = abs(wA_fin - GIVEN_WA)
    devB = abs(wB_fin - GIVEN_WB)
    c_w = (devA < GIVEN_TOL and devB < GIVEN_TOL)
    c_t = tests["finalA"]["on"] and (not tests["finalB"]["on"])
    c2 = c_w and c_t and writes_ok
    log(f"    w_A={wA_fin:.6f}（P46 {GIVEN_WA:.6f}±{GIVEN_TOL:g}，|Δ|={devA:.2e}）"
        f"{'✓' if devA < GIVEN_TOL else '✗'}   "
        f"w_B={wB_fin:.6f}（P46 {GIVEN_WB:.6f}±{GIVEN_TOL:g}，|Δ|={devB:.2e}）"
        f"{'✓' if devB < GIVEN_TOL else '✗'}")
    log(f"    A 测试 {'ON' if tests['finalA']['on'] else 'OFF'}"
        f"（R总 {tests['finalA']['r_cnt']} 末窗 {tests['finalA']['r_late']} 周期 "
        f"{tests['finalA']['G']} 间隔 {tests['finalA']['gaps']}）  "
        f"B 测试 {'ON' if tests['finalB']['on'] else 'OFF'}"
        f"（R总 {tests['finalB']['r_cnt']} 末窗 {tests['finalB']['r_late']} "
        f"末电位 {tests['finalB']['v_end']:.6f}）  ⇒ {'✓' if c_t else '✗'}")
    log(f"    训练期每次改权重 nnz 恒 {NNZ_R:,} 且回读一致：{'✓' if writes_ok else '✗'}  "
        f"⇒ 判据2 {'✓' if c2 else '✗'}")

    # ─────────────────────────────── [D] F 层权重解析推导（接线之前）
    log("\n" + "═" * 104)
    log("[D] F 层连续腿权重解析推导（精确递推；写入时点：weights.npz = 训练终态，仅")
    log(f"    W[R,A]={wA_fin:.6f} / W[R,B]={wB_fin:.6f} 两条终值 + 5 条剪链 data=0；")
    log(f"    P2/P3/M12/F_1/F_2/F_all 尚未接任何边，nnz={NNZ_R:,}）")
    hr("═")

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
    d_first = (nnz_d == NNZ_R and absent)
    log(f"    磁盘状态自检：nnz={nnz_d:,}（期望 {NNZ_R:,}）  14 条流水线边全部不存在："
        f"{'✓' if absent else '✗'}  ⇒ [D] 先行 {'✓' if d_first else '✗'}")

    d, ton, g = M_DECAY, M_TONIC, GAIN
    K, v_rest = K_V, V_REST
    AMP = 0.05                                     # 目标噪声档（P57 首失真档）
    push2 = AMP * (1.0 + d)                        # 2 连发推量（精确：amp(1+d)）
    T_R = tests["finalA"]["G"] or 10               # 稀疏腿周期（实测；退化取 10）
    log("")
    log("    模型递推（P42 实读 brain.py step()：先 v←v·d+输入+tonic，再加噪声，再判 v≥1 放电并 v←0）：")
    log(f"      v_(t+1) = v_t·d + tonic + gain·Σ(腿权重·腿是否在放电) + amp·1[噪声事件]，判阈 1")
    log(f"      d={d:.6f}  tonic={ton:.4f}  gain={g:g}  K=gain/(1-d)={K:.6f}  "
        f"v_rest=tonic/(1-d)={v_rest:.6f}  v_ss(w)=v_rest+K·w")
    log(f"      P57 实测锚点复算：v_ss(0.103)={v_rest + K * W_CONT_OLD:.6f} ⇒ 单路余量 "
        f"{1.0 - (v_rest + K * W_CONT_OLD):.6f}（P57 记 0.057）  ；")
    log(f"      2 连发推量 amp(1+d)={push2:.6f}（P57 记 0.0909） —— 两值都与 P57 对账一致，"
        "递推口径可信")

    log("")
    log("    ① 上界【单路连续腿必须挡得住 2 连发】：")
    log("       v 在无噪声时的上包络就是 v_ss（静默轨道渐近值）；两发连击在最坏相位给出")
    log("       v_max = v_ss·(d² + (1-d)(1+d)) + amp(1+d) = v_ss + amp(1+d)（精确、可达）")
    log(f"       ⇒ v_ss(w) + {push2:.6f} < 1 ⇒ w < W_HI = (1 - amp(1+d) - v_rest)/K")
    w_hi = (1.0 - push2 - v_rest) / K
    log(f"       W_HI = ({1.0 - push2:.6f} - {v_rest:.6f})/{K:.6f} = {w_hi:.6f}")

    log("")
    log("    ② 下界【稀疏腿周期点火必须保住】（F_2 / M12 / F_all = 稀疏脉冲 ∧ 连续腿，")
    log(f"       稀疏腿权重固定 {W_SPARSE:g} 不动，周期 T={T_R} = R 实测周期）：")
    log("       精确递推：放电后 T−1 拍只有连续腿 ⇒ v_pre = v_ss(w)·(1-d^(T-1))；脉冲拍")
    log("       v' = v_pre·d + tonic + gain·(w + W_sparse) ≥ 1 ⇒ W_sparse ≥ lower(w)")
    log("       其中 lower(w) 与 P37/P46 同款 and_window：lower(w) = (1 - v_ss(w)(1-d^(T-1))d")
    log("       - tonic - gain·w)/gain → 对 w 仿射，解等式得闭式")
    a_ = d * (1.0 - d ** (T_R - 1))
    c0 = (1.0 - a_ * v_rest - ton) / g
    c1 = (a_ * K + g) / g
    w_lo = (c0 - W_SPARSE) / c1
    lo_chk, up_chk, dg = and_lower_upper(T_R, w_lo)
    log(f"       a = d(1-d^(T-1)) = {a_:.6f}   lower(w) = {c0:.6f} - {c1:.6f}·w")
    log(f"       lower(w) = {W_SPARSE:g} ⇒ w = W_LO = ({c0:.6f} - {W_SPARSE:g})/{c1:.6f} = {w_lo:.6f}")
    log(f"       代入 and_window 自检：lower(W_LO)={lo_chk:.6f}（应 = {W_SPARSE:g}）  "
        f"{'✓' if abs(lo_chk - W_SPARSE) < 1e-9 else '✗'}")
    log(f"       对照 P54 原点：lower({W_CONT_OLD}) = "
        f"{and_lower_upper(T_R, W_CONT_OLD)[0]:.6f}（P54 记 0.615990），"
        f"余量 {W_SPARSE - and_lower_upper(T_R, W_CONT_OLD)[0]:.6f}")

    log("")
    log("    ③ 附：F_1 = P2∧P3 双连续腿必须点火（精确：连续驱动下 v 单调趋近 v_ss，放电 iff v_ss>1）：")
    w_dual_lo = (1.0 - v_rest) / (2.0 * K)
    log(f"       v_rest + 2K·w > 1 ⇒ w > (1-v_rest)/(2K) = {w_dual_lo:.6f}")
    log("    ④ 附：P2/P3 假 ⇒ 只剩单路连续腿必须静默（amp=0 语义）：")
    w_silent_hi = (1.0 - v_rest) / K
    log(f"       v_rest + K·w < 1 ⇒ w < (1-v_rest)/K = {w_silent_hi:.6f}")

    log("")
    log("    ⇒ 抗噪窗口 = [W_LO, W_HI) ：")
    log(f"       W_LO（稀疏腿周期点火下界）= {w_lo:.6f}")
    log(f"       W_HI（单路挡 2 连发上界）  = {w_hi:.6f}")
    empty = (w_lo >= w_hi)
    log(f"       窗口{'为空 ✗ ⇒ 单变量不可能同时满足两个要求' if empty else '非空 ✓'}"
        f"（缺口 {w_lo - w_hi:+.6f} = {c1 * (w_lo - w_hi):.6f} 在 W 尺度）")
    log("       物理解读：AND 的「稀疏脉冲单独必须静默」把脉冲轨道的峰值钉在 1 之下很少处，")
    log("       而「连续腿单独必须静默」要求 v_ss 低于 1；两者都靠 0.103 这一处同一权重提供余量 ⇒")
    log("       压低 w 让单路抗噪，同时把稀疏脉冲拍的总输入一起压低 ⇒ 脉冲再也点不着。")
    ws_need = c0 - c1 * w_hi
    log("")
    log("    ⑤ 空窗的补救方向（本实验不做，写清依据供下一实验）：")
    log(f"       若把连续腿压到 W_HI={w_hi:.6f}，则稀疏腿必须同时抬到 ≥ {ws_need:.6f}"
        f"（grid {grid_ge(ws_need):g}）才保住周期点火；但稀疏腿的上界（仅脉冲必静默）")
    up_ = and_lower_upper(T_R, W_CONT_OLD)[1]
    log(f"       仍为 {up_:.6f}（与 w_cont 无关）⇒ 抬 W_sparse 会把脉冲轨道顶到阈上 ⇒ 又一个空窗。")

    # 两个解析锚点（算术取值，不扫参）
    w_A = grid_ge(w_lo)                    # 0.01 格；保 amp=0 语义的可行最小格
    w_B = 0.075                            # 派文中值 = 朴素窗口 [w_dual_lo, w_hi) 中值
    mid_naive = 0.5 * (w_dual_lo + w_hi)
    log("")
    log("    ⑥ 本次跑的两个解析锚点（不扫参）：")
    log(f"       A = {w_A:g}   = ≥W_LO 的最小 0.01 格（保 amp=0 语义的可行最小连续腿）"
        f" —— 单变量实验值")
    log(f"           （W_LO={w_lo:.6f} → grid {w_A:g}；该点稀疏脉冲余量仅 "
        f"{W_SPARSE - (c0 - c1 * w_A):.6f}，如实标注为贴阈）")
    log(f"       B = {w_B:g}   = 朴素窗口中值 {mid_naive:.6f} → 派文取 0.075"
        f"（低于 W_LO {w_lo:.6f}）—— 空窗诊断对照")
    log(f"           预测：单路 2 连发挡得住（v_ss={v_rest + K * w_B:.6f}，余量 "
        f"{1.0 - v_rest - K * w_B:.6f} > {push2:.6f}）；但稀疏脉冲拍的总输入不足 ⇒ "
        f"M12/F_2/F_all 在 amp=0 即不点火（见下方量化）")
    log("")

    return _run2(wA_fin, wB_fin, tests, w_A, w_B, w_lo, w_hi, push2, T_R, c2, d_first,
                 w_dual_lo, w_silent_hi)


def _run2(wA_fin, wB_fin, tests, w_A, w_B, w_lo, w_hi, push2, T_R, c2, d_first,
          w_dual_lo, w_silent_hi):
    global W_CONT
    d, ton, g = M_DECAY, M_TONIC, GAIN
    K, v_rest = K_V, V_REST
    R = ND["R"]

    # 解析预测量（给配置 B 的稀疏脉冲拍算个明确数字）
    def pulse_v(w):
        return (v_rest + K * w) * (1.0 - d ** (T_R - 1)) * d + ton + g * (w + W_SPARSE)

    log(f"           量化：配置 B 的稀疏脉冲拍 v'={pulse_v(w_B):.6f} < 1 ⇒ 稀疏腿 AND 在 amp=0 "
        f"即不点火；配置 A 的 v'={pulse_v(w_A):.6f} ≥ 1 ⇒ 点火（余量 "
        f"{pulse_v(w_A) - 1.0:+.6f}）")
    log(f"           量化：单路 2 连发后 v = v_ss + {push2:.6f}：A {v_rest + K * w_A + push2:.6f}"
        f"（>1 仍可被推）  B {v_rest + K * w_B + push2:.6f}（<1 挡得住）")

    EXPECT = {}
    log("")
    log("    3 组期望表（跑之前写入；判 ON = 末窗 t≥220 ≥1 发）：")
    log(f"  {'组':<5s}{'说明':<14s}{'刺激':>4s}{'P2cfg':>7s}{'P3cfg':>7s} │"
        f"{'P1':>5s}{'P2':>5s}{'P3':>5s} │{'F_1':>5s}{'F_2':>5s}{'M12':>5s}{'F_all':>7s} │ 诊断")
    for c in CASES:
        x = expect_case(c)
        EXPECT[c["tag"]] = x
        log(f"  {c['tag']:<5s}{c['note']:<14s}{c['stim']:>4s}"
            f"{'ON' if c['p2'] else 'OFF':>7s}{'ON' if c['p3'] else 'OFF':>7s} │"
            f"{onoff(x['P1']):>5s}{onoff(x['P2']):>5s}{onoff(x['P3']):>5s} │"
            f"{onoff(x['F_1']):>5s}{onoff(x['F_2']):>5s}{onoff(x['M12']):>5s}"
            f"{onoff(x['F_all']):>7s} │ {x['diag']}")
    log("")
    log("    P54 amp=0 参考读数（判据3 的回归基准，来自 P54/P57 已记录实测）：")
    REF = {
        "T1": dict(P1=True, P2=True, P3=True, F_1=True, F_2=True, M12=True, F_all=True,
                   diag="无阻塞"),
        "T2": dict(P1=False, P2=True, P3=True, F_1=True, F_2=False, M12=False, F_all=False,
                   diag="阻塞=P1"),
        "T3": dict(P1=True, P2=False, P3=True, F_1=False, F_2=True, M12=False, F_all=False,
                   diag="阻塞=P2"),
    }
    log(f"  {'组':<5s}{'P1':>5s}{'P2':>5s}{'P3':>5s} │{'F_1':>5s}{'F_2':>5s}{'M12':>5s}{'F_all':>7s} │ 诊断")
    for tg in ("T1", "T2", "T3"):
        x = REF[tg]
        log(f"  {tg:<5s}{onoff(x['P1']):>5s}{onoff(x['P2']):>5s}{onoff(x['P3']):>5s} │"
            f"{onoff(x['F_1']):>5s}{onoff(x['F_2']):>5s}{onoff(x['M12']):>5s}"
            f"{onoff(x['F_all']):>7s} │ {x['diag']}")
    ref_eq_exp = all(all(REF[tg][k] == EXPECT[tg][k] for k in
                         ("P1", "P2", "P3", "F_1", "F_2", "M12", "F_all"))
                     and REF[tg]["diag"] == EXPECT[tg]["diag"] for tg in REF)
    log(f"  参考读数与语义期望逐值一致：{'✓' if ref_eq_exp else '✗'}")

    # ─────────────────────────────── [G] 扫描：2 配置 × 3 档 × {空白, T1, T2, T3}
    log("\n" + "═" * 104)
    log("[G] 扫描：2 个解析锚点 × 3 档 amp ∈ {0, 0.05, 0.1} × {空白, T1, T2, T3}")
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
    CONFIGS = [
        dict(tag="A", w=w_A, note=f"严格下界档 w={w_A:g}（≥W_LO 最小格）"),
        dict(tag="B", w=w_B, note=f"空窗诊断档 w={w_B:g}（低于 W_LO）"),
    ]
    scan = {}
    blanks = {}
    integ_all = True
    stim_all = True
    for cfg in CONFIGS:
        W_CONT = cfg["w"]
        log("\n" + "─" * 104)
        log(f"配置 {cfg['tag']}：连续腿权重 {W_CONT_OLD:g} → {cfg['w']:g}"
            f"（{cfg['note']}）；稀疏腿 {W_SPARSE:g} 不动，前提 {wA_fin:.6f}/{wB_fin:.6f} 不动")
        for li, (amp, hz, why) in enumerate(TEST_LEVELS, 1):
            log(f"\n  档#{li} amp={amp:g} hz={hz:g} p={hz * 0.020:.4f}/拍（{why}）")

            spec_t1 = build_spec(True, True, ND, W_CONT)
            wres = wire(spec_t1, W_train, f"{cfg['tag']}档{li} 空白")
            fb, bad_fb = load_check(f"{cfg['tag']}档{li} 空白", amp, hz, spec_t1)
            r = run_sim(fb, stim_blank, watch)
            del fb
            gc.collect()
            m_b, d_b = node_metrics(r)
            e_sum = sum(r["counts"][e] for e in E)
            i_sum = sum(r["counts"][i] for i in I_LIST)
            n_sum = sum(r["counts"][ND[nm]] for nm in NAMES)
            resid_b = r["total"] - e_sum - i_sum - n_sum
            polluted = any(d_b[nm]["late"] > 0 for nm in NAMES)
            blanks[(cfg["tag"], li)] = dict(
                amp=amp, hz=hz, total=r["total"], resid=resid_b,
                late={nm: d_b[nm]["late"] for nm in NAMES},
                cnt={nm: d_b[nm]["cnt"] for nm in NAMES},
                polluted=polluted,
                nnz_ok=wres["nnz_ok"] and wres["csr_ok"] and not bad_fb, secs=r["secs"])
            integ_all = integ_all and wres["nnz_ok"] and wres["csr_ok"] and not bad_fb
            log(f"     空白（T1 接线、不刺激）：全脑 {r['total']:,}  链外残余 {resid_b:,}  "
                f"耗时 {r['secs']:.1f}s")
            log("       读出 7 节点 末窗： " + "  ".join(
                f"{nm}={d_b[nm]['late']}" for nm in NAMES))
            log(f"       ⇒ 判定层污染：{'是（读出节点末窗 ≥1 发）' if polluted else '否（判定层静默）'}"
                f"   nnz/回读 {'✓' if blanks[(cfg['tag'], li)]['nnz_ok'] else '✗'}")
            if amp == 0.0:
                log(f"       amp=0 空白全静默自检：{'✓' if blank_ok(r) else '✗'}")

            for c in CASES:
                tag = c["tag"]
                present = A if c["stim"] == "A" else B
                x = EXPECT[tag]
                spec = build_spec(c["p2"], c["p3"], ND, W_CONT)
                log(f"\n    ── {cfg['tag']}档#{li} 组 {tag}（{c['note']}）  刺激 {c['stim']} "
                    f"全程 {STEPS} 步 + E0 前 {STIM_STEPS} 步   P2="
                    f"{'ON' if c['p2'] else 'OFF'} P3={'ON' if c['p3'] else 'OFF'}   amp={amp:g}")
                log(f"        期望 P1={onoff(x['P1'])} P2={onoff(x['P2'])} P3={onoff(x['P3'])} │ "
                    f"F_1={onoff(x['F_1'])} F_2={onoff(x['F_2'])} M12={onoff(x['M12'])} "
                    f"F_all={onoff(x['F_all'])} │ 诊断期望「{x['diag']}」")
                wres = wire(spec, W_train, f"{cfg['tag']}档{li} {tag}")
                fb, bad_fb = load_check(f"{cfg['tag']}档{li} {tag}", amp, hz, spec)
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
                    f"刺激末窗 {late_present}/{STEPS - LATE_T} {'✓' if stim_ok else '✗'}   "
                    f"耗时 {r['secs']:.1f}s")

                m, detail = node_metrics(r)
                for nm in NAMES:
                    dd = detail[nm]
                    log(f"        {nm:<5s}#{ND[nm]:<7d} 首放 {str(dd['first']):>4s}  "
                        f"总 {dd['cnt']:>4d}  末窗 {dd['late']:>3d}  占空 {dd['duty']:>5.2f}  "
                        f"末电位 {dd['v_end']:.6f}  间隔 {dd['gaps']}  周期 {dd['G']}  "
                        f"→ {onoff(dd['on'])}")

                ok_p = {k: (m[k] == x[k]) for k in ("P1", "P2", "P3")}
                ok_f = {k: (m[k] == x[k]) for k in ("F_1", "F_2", "M12", "F_all")}
                f_all_by_meas = m["P1"] and m["P2"] and m["P3"]
                ok_fall_meas = (m["F_all"] == f_all_by_meas)
                diag_m = diag_of(m["F_all"], m["F_1"], m["F_2"], m["M12"])
                ok_diag = (diag_m == x["diag"])
                cell_ok = all(ok_p.values()) and all(ok_f.values()) and ok_diag
                ref = REF[tag]
                ok_ref = all(m[k] == ref[k] for k in
                             ("P1", "P2", "P3", "F_1", "F_2", "M12", "F_all")) \
                    and diag_m == ref["diag"]
                log(f"        ⇒ 末窗判定 P1 {onoff(m['P1'])} / P2 {onoff(m['P2'])} / "
                    f"P3 {onoff(m['P3'])} │ F_1 {onoff(m['F_1'])} F_2 {onoff(m['F_2'])} "
                    f"M12 {onoff(m['M12'])} │ F_all {onoff(m['F_all'])}")
                log(f"        ⇒ 前提层 {sum(ok_p.values())}/3  F 层 {sum(ok_f.values())}/4  "
                    f"F_all=实测前提AND {'✓' if ok_fall_meas else '✗'}   "
                    f"诊断：实测「{diag_m}」 期望「{x['diag']}」  {'✓' if ok_diag else '✗'}   "
                    f"⇒ 本格 {'✓' if cell_ok else '✗'}")
                log(f"        ⇒ 与 P54 amp=0 参考读数一致（仅 amp=0 有意义）："
                    f"{'✓' if ok_ref else '✗'}")
                log("        尾30 t=%d..%d" % (STEPS - TRACE_N, STEPS - 1))
                log("          刺激 " + bits(r["per"], present, STEPS - TRACE_N, STEPS))
                for nm in NAMES:
                    log(f"          {nm:<5s}" + bits(r["per"], ND[nm], STEPS - TRACE_N, STEPS))

                nnz_ok = wres["nnz_ok"] and wres["csr_ok"] and not bad_fb
                integ_all = integ_all and nnz_ok
                stim_all = stim_all and stim_ok
                scan[(cfg["tag"], li, tag)] = dict(
                    cfg=cfg["tag"], w=W_CONT, amp=amp, hz=hz, tag=tag, case=c, exp=x,
                    meas=m, detail=detail, diag_meas=diag_m, ok_p=ok_p, ok_f=ok_f,
                    ok_diag=ok_diag, cell_ok=cell_ok, ok_ref=ok_ref, resid=resid,
                    total=r["total"], late_present=late_present, stim_ok=stim_ok,
                    nnz=wres["nnz"], nnz_ok=nnz_ok, bad_fb=bad_fb,
                    per=r["per"], present=present, secs=r["secs"])
    del W_train
    gc.collect()

    # ─────────────────────────────── [H1] 全表
    log("\n" + "═" * 104)
    log("[H1] 全表：2 配置 × 3 档 × 3 组（判 ON = 末窗 t≥220 ≥1 拍）")
    hr("═")
    log(f"  {'配':>2s}{'w':>7s}{'amp':>6s} │ {'组':<4s}{'说明':<14s} │"
        f"{'P1':>5s}{'P2':>5s}{'P3':>5s} │{'F_1':>5s}{'F_2':>5s}{'M12':>5s}{'F_all':>7s} │"
        f"{'诊断实测':<10s}{'诊断期望':<10s}│{'✓':>3s}")
    for cfg in CONFIGS:
        for li, (amp, hz, why) in enumerate(TEST_LEVELS, 1):
            for c in CASES:
                row = scan[(cfg["tag"], li, c["tag"])]
                m, x = row["meas"], row["exp"]
                log(f"  {cfg['tag']:>2s}{row['w']:>7.3f}{amp:>6.2f} │ {c['tag']:<4s}"
                    f"{c['note']:<14s} │"
                    f"{onoff(m['P1']):>5s}{onoff(m['P2']):>5s}{onoff(m['P3']):>5s} │"
                    f"{onoff(m['F_1']):>5s}{onoff(m['F_2']):>5s}{onoff(m['M12']):>5s}"
                    f"{onoff(m['F_all']):>7s} │{row['diag_meas']:<10s}{x['diag']:<10s}"
                    f"{'✓' if row['cell_ok'] else '✗':>3s}")

    log("\n" + "═" * 104)
    log("[H2] 每档空白对照（该档噪声的自发活动量 + 是否污染判定层）")
    hr("═")
    log(f"  {'配':>2s}{'amp':>6s} │ {'全脑':>7s}{'残余':>7s} │ 读出 7 节点末窗"
        "（R/P2/P3/M12/F_all/F_1/F_2） │ 判定层污染")
    for cfg in CONFIGS:
        for li, b in enumerate([blanks[(cfg["tag"], i)] for i in (1, 2, 3)], 1):
            log(f"  {cfg['tag']:>2s}{b['amp']:>6.2f} │ {b['total']:>7,}{b['resid']:>7,} │ "
                + " ".join(f"{b['late'][nm]:>4d}" for nm in NAMES)
                + f" │ {'是（读出末窗 ≥1 发）' if b['polluted'] else '否'}"
                  f"{'（全脑静默）' if b['total'] == 0 else ''}")
    log("  判读：污染 = 该档空白下任一读出节点末窗 t≥220 ≥1 发（判定层读的就是末窗）。")

    # ─────────────────────────────── [L] 失真分层（不调参）
    log("\n" + "═" * 104)
    log("[L] 失真分层 + F 层子源归属（不调参、不扫参）")
    hr("═")
    for cfg in CONFIGS:
        n_wrong = 0
        for li, (amp, hz, why) in enumerate(TEST_LEVELS, 1):
            for c in CASES:
                row = scan[(cfg["tag"], li, c["tag"])]
                if row["cell_ok"]:
                    continue
                n_wrong += 1
                m, x = row["meas"], row["exp"]
                if m["P1"] != x["P1"]:
                    layer = "层1 前提层（R 翻：训练未抗住 / 测试期推量过余量）"
                elif m["P2"] != x["P2"] or m["P3"] != x["P3"]:
                    layer = "层2 比较器层（锁存被推：置位/复位末写序被噪声改写）"
                else:
                    subs = []
                    if m["F_1"] != x["F_1"]:
                        subs.append("F_1（双连续腿→P2 假时只剩单路连续腿）")
                    for nm in ("F_2", "M12", "F_all"):
                        if m[nm] != x[nm]:
                            subs.append(f"{nm}（稀疏腿分支：仅 R/M12 脉冲在场）")
                    layer = ("层3 F 层（前提层全对，F 层腿被噪声推过阈）：子源 = "
                             + "、".join(subs))
                log(f"\n  ⚠ 配置 {cfg['tag']} 档#{li} amp={amp:g} 组 {c['tag']} 失配 → {layer}")
                log(f"    实测 P1 {onoff(m['P1'])}/期望 {onoff(x['P1'])}  "
                    f"P2 {onoff(m['P2'])}/{onoff(x['P2'])}  "
                    f"P3 {onoff(m['P3'])}/{onoff(x['P3'])}  "
                    f"F_1 {onoff(m['F_1'])}/{onoff(x['F_1'])}  "
                    f"F_2 {onoff(m['F_2'])}/{onoff(x['F_2'])}  "
                    f"M12 {onoff(m['M12'])}/{onoff(x['M12'])}  "
                    f"F_all {onoff(m['F_all'])}/{onoff(x['F_all'])}  "
                    f"诊断「{row['diag_meas']}」/期望「{x['diag']}」")
                for nm in NAMES:
                    dd = row["detail"][nm]
                    log(f"    {nm:<5s}#{ND[nm]:<7d} 末窗 {dd['late']:>3d} 占空 {dd['duty']:.2f} "
                        f"末电位 {dd['v_end']:.6f} 总 {dd['cnt']:>4d} 间隔 {dd['gaps']} "
                        f"→ {onoff(dd['on'])}（期望 "
                        f"{onoff(x[nm if nm != 'R' else 'P1'])}）")
                    log("      尾30 " + bits(row["per"], ND[nm], STEPS - TRACE_N, STEPS))
                log(f"    该格刺激尾30 " + bits(row["per"], row["present"], STEPS - TRACE_N, STEPS))
        if n_wrong == 0:
            log(f"\n  配置 {cfg['tag']}：无失配（3 档 × 3 组全部与推演一致）。")

    # ── F 层贴阈余量实测（把解析余量与实测末电位并排）
    log("\n" + "═" * 104)
    log("[L2] F 层贴阈余量核对（解析余量 vs 噪声档实测末电位/末窗）")
    hr("═")
    log(f"  解析余量（amp=0 口径，v 尺度）：")
    for cfg in CONFIGS:
        w = cfg["w"]
        log(f"    配置 {cfg['tag']} w={w:g}：单路连续腿 v_ss={v_rest + K * w:.6f}"
            f"（余量 {1.0 - v_rest - K * w:.6f}）；2 连发推量 {push2:.6f}"
            f" ⇒ {'挡得住' if (1.0 - v_rest - K * w) > push2 else '挡不住'}")
        log(f"      稀疏腿单脉冲轨道峰值 V∞="
            f"{(ton * (1 - d ** (T_R - 1)) / (1 - d) * d + ton + g * W_SPARSE) / (1 - d ** T_R):.6f}"
            f"（余量 {1.0 - (ton * (1 - d ** (T_R - 1)) / (1 - d) * d + ton + g * W_SPARSE) / (1 - d ** T_R):.6f}"
            f" —— 与 w 无关，由 W_sparse 决定）")
    log("  实测末电位（选 T3，P2 假：F_1 只剩单路连续腿、M12/F_all 只剩稀疏腿分支）：")
    for cfg in CONFIGS:
        for li in (1, 2):
            row = scan[(cfg["tag"], li, "T3")]
            log(f"    配置 {cfg['tag']} 档#{li} amp={TEST_LEVELS[li - 1][0]:g}："
                + "  ".join(f"{nm}={row['detail'][nm]['v_end']:.6f}/末窗{row['detail'][nm]['late']}"
                            for nm in ("F_1", "F_2", "M12", "F_all")))

    # ─────────────────────────────── [J] 判据
    log("\n" + "═" * 104)
    log("[J] 判据汇总")
    hr("═")
    c1 = d_first
    log(f"  判据1 [D] 先行（14 条边不存在 + 精确递推推导先行）：{'✓' if c1 else '✗'}")
    log(f"  判据2 训练复现 P46 干净终值 {GIVEN_WA:.6f}/{GIVEN_WB:.6f} + A ON/B OFF："
        f"{'✓' if c2 else '✗'}")

    # 判据3：配置 A 的 amp=0 三组与 P54 一致
    a0 = [scan[("A", 1, t)] for t in ("T1", "T2", "T3")]
    c3 = all(r["ok_ref"] and r["cell_ok"] for r in a0)
    log(f"  判据3【核心回归】配置 A 的 amp=0 三组与 P54 逐值一致：{'✓' if c3 else '✗'}")
    for r in a0:
        log(f"      {r['tag']} 与 P54 参考一致 {'✓' if r['ok_ref'] else '✗'}"
            f"（F_1 {onoff(r['meas']['F_1'])} F_2 {onoff(r['meas']['F_2'])} "
            f"M12 {onoff(r['meas']['M12'])} F_all {onoff(r['meas']['F_all'])}）")

    # 判据4：配置 A 的 T3@0.05
    t3a = scan[("A", 2, "T3")]
    t3a_fixed = (t3a["meas"]["F_all"] == t3a["exp"]["F_all"] == False) and t3a["cell_ok"]
    log(f"  判据4【核心】配置 A 的 T3@amp=0.05 不再假 ON：{'✓ 修复' if t3a_fixed else '✗ 仍失真'}")
    log(f"      实测 F_all {onoff(t3a['meas']['F_all'])}（期望 OFF）  F_1 "
        f"{onoff(t3a['meas']['F_1'])}（期望 OFF）  M12 {onoff(t3a['meas']['M12'])}（期望 OFF）  "
        f"诊断「{t3a['diag_meas']}」/期望「{t3a['exp']['diag']}」")
    t3a_sub = []
    if t3a["meas"]["F_1"] != t3a["exp"]["F_1"]:
        t3a_sub.append("F_1 单路连续腿仍被推")
    for nm in ("F_2", "M12", "F_all"):
        if t3a["meas"][nm] != t3a["exp"][nm]:
            t3a_sub.append(f"{nm} 稀疏腿分支被推")
    log(f"      ⇒ 残留子源：{(', '.join(t3a_sub) if t3a_sub else '无')}")

    # 判据5：配置 A 的 T2@0.05
    t2a = scan[("A", 2, "T2")]
    c5 = (not t2a["cell_ok"]) and (t2a["meas"]["P1"] != t2a["exp"]["P1"])
    log(f"  判据5 配置 A 的 T2@amp=0.05 仍 ✗（前提层未动，边界对照）：{'✓ 如预期' if c5 else '✗ 与预期不同'}")
    log(f"      实测 P1 {onoff(t2a['meas']['P1'])}（期望 OFF）  R 末窗 "
        f"{t2a['detail']['R']['late']}  末电位 {t2a['detail']['R']['v_end']:.6f}  "
        f"F_all {onoff(t2a['meas']['F_all'])}  诊断「{t2a['diag_meas']}」")

    # 判据6：整性
    nnz_ok_all = all(r["nnz"] == NNZ_PIPE and r["nnz_ok"] for r in scan.values())
    c6 = integ_all and nnz_ok_all and stim_all
    log(f"  判据6 基础项（nnz 恒 {NNZ_PIPE:,} + CSR/fb 回读 + 刺激在场）：{'✓' if c6 else '✗'}")

    # 判据7：配置 B 的空窗证据
    b0 = [scan[("B", 1, t)] for t in ("T1", "T2", "T3")]
    b0_broken = [r["tag"] for r in b0 if not r["ok_ref"]]
    log(f"  判据7【空窗实测证据】配置 B（w={w_B:g} < W_LO）的 amp=0 回归破坏："
        f"{'✓ 如预测破坏 ' + str(b0_broken) if b0_broken else '✗ 未破坏（与解析不符，如实报）'}")
    for r in b0:
        log(f"      {r['tag']}：F_1 {onoff(r['meas']['F_1'])} F_2 {onoff(r['meas']['F_2'])} "
            f"M12 {onoff(r['meas']['M12'])} F_all {onoff(r['meas']['F_all'])}"
            f"  ⇒ 与 P54 {'一致' if r['ok_ref'] else '不一致'}")

    # ─────────────────────────────── [K] 结论
    log("\n" + "═" * 104)
    log("[K] 结论")
    hr("═")
    log(f"  [D] 解析：抗噪窗口 [W_LO={w_lo:.6f}, W_HI={w_hi:.6f}) —— "
        f"{'空窗' if w_lo >= w_hi else '非空'}（缺口 {w_lo - w_hi:+.6f}）")
    log(f"  因此单变量（只改 F 层连续腿）不可能同时满足「单路挡 2 连发」与「稀疏腿周期点火」：")
    log(f"    - 上界侧要求 w < {w_hi:.6f}（挡 amp·(1+d)={push2:.6f}）")
    log(f"    - 下界侧要求 w ≥ {w_lo:.6f}（保 W_sparse={W_SPARSE:g} 的周期点火）")
    log(f"  实测对照：")
    log(f"    配置 A（w={w_A:g}，保语义的可行最小格）：amp=0 回归 {'✓' if c3 else '✗'}；"
        f"T3@0.05 {'已修复 ✓' if t3a_fixed else '仍失真 ✗'}；T2@0.05 "
        f"{'仍 ✗（如预期）' if c5 else '与预期不同'}")
    log(f"    配置 B（w={w_B:g}，低于 W_LO）：amp=0 回归 "
        f"{'破坏（' + str(b0_broken) + '）' if b0_broken else '未破坏'}"
        f" ⇒ 空窗的实测证据")
    log("  层3 的两个独立子源（实测归属，修正 P57 的单源说法）：")
    log("    子源1 单路连续腿：P2 假时 F_1 只剩 P3 一路，余量 1-v_ss(w)；压低 w 可修。")
    log("    子源2 稀疏腿分支：M12/F_all 在连续腿缺席时只剩 R/M12 脉冲，")
    log(f"      周期轨道峰值由 W_sparse 定（{W_SPARSE:g} → 余量 "
        f"{1.0 - (ton * (1 - d ** (T_R - 1)) / (1 - d) * d + ton + g * W_SPARSE) / (1 - d ** T_R):.6f}），"
        "改连续腿 w 完全不动它。")
    log("      ⇒ 要真正消除层3，必须在同一台流水线里同时动两处（连续腿 + 稀疏腿口径/结构），")
    log("        而稀疏腿的上界 0.656189 与「仅脉冲必静默」互斥 ⇒ 单靠权重配平无解，")
    log("        需要换 AND 机制（短时程符合检测/抑制性否决腿），这是下一实验的题目。")
    hr("═")
    log(f"输出：{LOG_PATH}")
    log("数据：data/fly-data-fnoise/（本次唯一新建目录；其他 data 目录未碰）")
    log("═" * 104)
    return bool(c1 and c2 and c6)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
