#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P51 学习与构造的组合性：把学出来的判别器 R 装进手工造的电路 C → F = R ∧ C。

前提1（学的，P46 模板逐值复现）：
  R = 新读出 KCab（P46 选法）；W[R,A]/W[R,B] 误差驱动交替 epoch 训练 40 次，
  η = 7.782662e-04（P46 第 2 轮验证值，P49 同 η 复现过）；
  终态 w_A=0.243480（A 测试 ON）、w_B=0.136564（B 测试 OFF）—— 与 P46 log [T] 终态逐值一致。
  剪 A→B 原生链 5 条（P46 结构，训练与全部测试全程保留 ⇒ R 的输入与 P46 测试逐拍相同）。

前提2（造的，P31/P32/P34 比较器结构照用不改）：
  C = 比较器(置位 A=E5 +60, 复位 E4 −60, 自持 +30)。
  探针实测（depth20 只读副本逐拍，输出摘录进 [D]）：
    - 纯波（E0×150 步）：E[i] 最后写入 t=i+149，随位置单调 ⇒「后写者胜」成立；
    - E4 在 A/B 两种刺激条件下都是纯波节点：最后写入 t=153、末窗 0 发；
    - A=E5 直激组每步都写（最后 319）；B 组 A 走波尾，最后写入 t=154；
      ⇒ 置位最后写入（319 或 154）恒晚于复位（153）⇒ C 恒 ON。
  OFF 组 = 置位端不接（任务书允许的最省做法）：四组唯一差异是置位边这一条。
  为什么不用示例的 (E12置位, E8复位)：剪链保留时 E12/E8 全都不可达（E9→E10 已剪）；
  恢复剪链后探针实测 A 组 E8/E12 相位锁定同发（t=16,20,…），而 t=12 有一次孤立复位
  会把锁存永久打死（此后净输入恒 0，C 永不复燃）⇒ 放弃该位置对，写清理由。

结论 F = R ∧ C（2 输入 AND）：按「先测占空比再选权重」（P30/P32/P34/P44 三次教训）：
  训练后 A 测试实测 R 占空比（[D] 段，任何 C/F 接线之前写入）：
    周期 10 稀疏 ⇒ 稀疏路 R→F 取解析窗口中值（精确递推，P46 r_model 同款语义）；
    连续路 C→F = 0.103（P26/P32/P37 双连续口径的连续腿值，C ON 时 duty-100）。

矩阵（4 组，判 ON = 末窗 t≥220 ≥1 拍，刺激全程 320 步）：
  K1 刺激A + 置位接 ⇒ R ON、C ON、F ON（核心）
  K2 刺激A + 置位不接 ⇒ R ON、C OFF、F OFF
  K3 刺激B + 置位接 ⇒ R OFF、C ON、F OFF
  K4 刺激B + 置位不接 ⇒ R OFF、C OFF、F OFF

权重修改流程（P41/P46 已验证）：读 weights.npz(CSR) → 只改 data → save_npz → 回读校验。
只碰 data/fly-data-compose/（从 fly-data-depth20 复制）；不碰其他 data 目录。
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")        # 原件（只读）
DD = os.path.join(ROOT, "data", "fly-data-compose")         # 本次新建（唯一写的数据目录）
LOG_PATH = os.path.join(ROOT, "results", "p51_compose.log")

STEPS = 320
TRAIN_STIM = 150              # 训练刺激窗（前 150 步）
STIM_STEPS = 150              # 组合运行的 E0 链驱动窗
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220（STEPS=320）
TRACE_N = 30
ETA = 7.782662e-04            # P46 第 2 轮验证 η（P49 同值复现过）
W_A_INIT = 0.010              # 初值：太弱（故意错）
W_B_INIT = 0.300              # 初值：太强（故意错）
BASE_NNZ = 25582997
NNZ_R = BASE_NNZ + 2          # 训练态：+W[R,A]、+W[R,B]（剪链只改 data）
NNZ_OFF = NNZ_R + 4           # OFF 组：复位+自持+R→F+C→F = 4 条新增
NNZ_ON = NNZ_R + 5            # ON 组：再加置位边 = 5 条新增
CELL_TYPE = "KCab"
CHAIN_W = 30.0
MAX_EPOCH = 40                # 20 A 试次 + 20 B 试次（P46 同）
TRACE_N2 = TRACE_N

# 手工比较器 / AND（P31/P32/P34/P26/P32 已验证值，不重标定）
W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_CONT = 0.103                # 连续源腿（C ON 时 duty-100）

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

A = E[5]                      # 刺激 A = E5 = 比较器置位端
B = E[10]                     # 刺激 B = E10
SET_SRC = A                   # 比较器置位端 = A = E5（直激每步/波尾，最后写入恒晚于 E4）
RST_SRC = E[4]                # 比较器复位端 = E4（纯波节点）
# 剪断 A→B 的原生链 5 条（data→0，nnz 不变）—— P46 已验证剪后 A/B 通路独立
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # (pre, post)

NAMES = ["R", "C", "F"]

GROUPS = [
    dict(tag="K1", present="A", c_on=True),
    dict(tag="K2", present="A", c_on=False),
    dict(tag="K3", present="B", c_on=True),
    dict(tag="K4", present="B", c_on=False),
]
EXPECT_R = {"K1": True, "K2": True, "K3": False, "K4": False}
EXPECT_C = {"K1": True, "K2": False, "K3": True, "K4": False}
EXPECT_F = {"K1": True, "K2": False, "K3": False, "K4": False}

M_DECAY = None
M_TONIC = None
W_THR = None
R = C = F = None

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


def edge_val(W, pre, post):
    """W CSR 方向 [post, pre]：取 W[post, pre]。"""
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None
    return float(W.data[s + int(hit[0])])


def add_edges(W, edges):
    """edges: [(pre, post, w)]；新增结构（C/F 接线用）。"""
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
    log(f"        加载 {tag} 用时 {time.time() - t0:.1f}s  n={fb.n}  nnz={fb.weights.size:,}  "
        f"decay={float(fb.decay):.6f}  tonic={float(fb.tonic):.4f}")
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
    start = j + 1
    return dict(G=int(G), lock=int(ts[start]), stable_n=len(g) - start,
                gaps=sorted(set(g)))


def fmt_times(ts):
    if not ts:
        return "—"
    if len(ts) <= 40:
        return compress_ranges(ts)
    return f"{len(ts)} 发（首 {ts[0]} 末 {ts[-1]}，间隔集合 {lock_info(ts)['gaps']}）"


def run_sim(fb, stim_fn, watch):
    """跑 STEPS 步；stim_fn(t) 返回该拍要刺激的节点列表或 None。"""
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


# ── 刺激函数（复现测试 = P46 口径，无 E0）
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
    """组合运行：E0 链驱动前 150 步 + 刺激全程 320 步。"""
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


# ────────────────────────────────────────────────────────── 测试（P46 口径）
def run_test(label, stim_fn, wA, wB, steps_for_model=STEPS):
    pname = "A" if stim_fn is stim_a_test else "B"
    present = A if pname == "A" else B
    other = B if pname == "A" else A
    oname = "B" if pname == "A" else "A"
    fb = load_fb(DD, f"测试 {label}")
    r = run_sim(fb, stim_fn, (A, B, R))
    del fb
    gc.collect()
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


# ────────────────────────────────────────────────────────── 训练（P46 模板）
def train(eta, tag, wA=W_A_INIT, wB=W_B_INIT):
    """交替 epoch 训练 40 次（奇=A、偶=B）。返回 (hist, writes_ok)。"""
    hist = {0: dict(ep=0, trial="—", r=None, err=False,
                    wA0=wA, wA1=wA, wB0=wB, wB1=wB, ok=True, secs=0.0)}
    writes_ok = True
    for ep in range(1, MAX_EPOCH + 1):
        isA = (ep % 2 == 1)
        fb = load_fb(DD, f"{tag} ep{ep}")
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
    return blank["total"] == 0 and blank["counts"][R] == 0 \
        and blank["counts"][C] == 0 and blank["counts"][F] == 0


# ────────────────────────────────────────────────────────── AND 权重解析窗口
def and_window(T, w_cont):
    """稀疏路（周期 T）→ AND 的解析窗口（精确递推，P46 r_model 同款语义）。

    下界（双输入必须点火）：F 每逢 R 脉冲放电 ⇒ 上次放电后 T−1 拍只有连续腿，
      脉冲拍 v = v_pre·d + tonic + gain·(w_cont + W) ≥ 1。
    上界（仅 R 脉冲必须静默）：无连续腿时的周期轨道峰值 V∞ < 1。
    返回 (lower, upper, 诊断用中间量 dict)。
    """
    d, ton = M_DECAY, M_TONIC
    v_rest = ton / (1.0 - d)
    vss_c = v_rest + GAIN * w_cont / (1.0 - d)       # 连续腿单路稳态（0.942796 档）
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


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh, M_DECAY, M_TONIC, W_THR, R, C, F
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P51  学习与构造的组合性：学出的判别器 R × 手工比较器 C → F = R ∧ C")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"A=E5(#{A})  B=E10(#{B})  置位端=A  复位端=E4(#{RST_SRC})   "
        f"η={ETA:g}（P46 第 2 轮验证值）")
    log("结构：前提1 = P46 式学习判别器 R（40 epoch 复现终态）；前提2 = P31/P32/P34 比较器 C")
    log("      （置位端接/不接实现 ON/OFF，四组唯一差异是置位边）；结论 F = R ∧ C（2 输入 AND）")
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
    global M_DECAY, M_TONIC, W_THR, R, C, F

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-compose（从 fly-data-depth20 复制；本次唯一写的数据目录）")
    if os.path.isdir(DD):
        for _ in range(5):
            try:
                shutil.rmtree(DD)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-compose")
    os.makedirs(DD, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DD, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DD, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DD, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验 + 选读出节点 R/C/F
    log("\n[A] 读基线 W，校验 nnz；选 3 个读出节点 R/C/F（KCab，P46/P37 选法）")
    W0 = read_W(DD)
    nnz_base_ok = W0.nnz == BASE_NNZ
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    E 链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}")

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
        log("    ✗ 合格读出节点不足 3 个，终止")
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
    NODE = {nm: int(v) for nm, v in zip(NAMES, picked)}
    R, C, F = NODE["R"], NODE["C"], NODE["F"]
    for nm in NAMES:
        c = NODE[nm]
        log(f"    ⇒ {nm:<2s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}（单步注入 {GAIN * wmax_out.get(c, 0.0):.6f}）")
    pair_free = all(free_between(NODE[NAMES[i]], NODE[NAMES[j]])
                    for i in range(len(NODE)) for j in range(i + 1, len(NODE)))
    log(f"    3 节点两两无原生边：{'✓' if pair_free else '✗'}   "
        f"与全部 E/I 双向无原生边、无自接边："
        f"{'✓' if all(edge_val(W0, x, NODE[nm]) is None and edge_val(W0, NODE[nm], x) is None
                   for nm in NAMES for x in chain_nodes)
          and all(edge_val(W0, NODE[nm], NODE[nm]) is None for nm in NAMES) else '✗'}")

    # ─────────────────────────────── [B] R 接线（P46 结构逐值复现）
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
    log("      理由（P46/P41 已验证）：不剪则单独刺激 A 时 B 被链式点着，经 W[R,B] 污染 r。")
    log("      组合运行同样保留剪链 ⇒ R 的输入与 P46 复现测试逐拍相同（[D] 段论证）。")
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

    # ─────────────────────────────── [C] 加载 / 模型参数 / 空白对照
    log("\n[C] 加载 FlyBrain，fb CSC 回读自检 + 空白对照（不刺激任何东西）")
    fb = load_fb(DD, "接线后")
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
    blank1 = run_sim(fb, stim_blank, (A, B, R, C, F))
    M_DECAY = float(fb.decay)
    M_TONIC = float(fb.tonic)
    W_THR = (1.0 - M_DECAY - M_TONIC) / GAIN
    del fb
    gc.collect()
    log(f"        空白跑 {STEPS} 步：全脑 {blank1['total']:,}  R {blank1['counts'][R]}  "
        f"C {blank1['counts'][C]}  F {blank1['counts'][F]}  "
        f"末电位 R={blank1['v'][R]:.6f}  耗时 {blank1['secs']:.1f}s")
    log(f"        空白对照全静默：{'✓' if blank_ok(blank1) else '✗'}")
    log(f"        模型参数 decay={M_DECAY:.6f} tonic={M_TONIC:.4f} gain={GAIN:g}  "
        f"单路连续源点火阈 W_THR=(1-decay-tonic)/gain={W_THR:.6f}")

    # ─────────────────────────────── [E0] epoch 0 两档测试（起点双向都错）
    log("\n" + "═" * 104)
    log("[E0] epoch 0 两档测试（起点：A OFF、B ON —— 两个初值都故意错，P46 起点口径）")
    hr("═")
    tests = {}
    tests["startA"] = run_test("起点A", stim_a_test, W_A_INIT, W_B_INIT)
    tests["startB"] = run_test("起点B", stim_b_test, W_A_INIT, W_B_INIT)

    # ─────────────────────────────── [F] 训练（η = P46 验证值，单轮跑满 40 epoch）
    log("\n" + "═" * 104)
    log(f"[F] 训练（η={ETA:g}，P46 第 2 轮验证值）：逐 epoch 误差驱动更新"
        "（每次改权重：nnz 自检 + 回读校验）")
    hr("═")
    hist, writes_ok = train(ETA, "训练")
    print_curve(hist, "[W] w 曲线（η 固定不调；两组：w_A 长、w_B 缩）")

    wA_fin = hist[MAX_EPOCH]["wA1"]
    wB_fin = hist[MAX_EPOCH]["wB1"]
    n_errA = sum(1 for e in range(1, MAX_EPOCH + 1) if hist[e]["trial"] == "A" and hist[e]["err"])
    n_errB = sum(1 for e in range(1, MAX_EPOCH + 1) if hist[e]["trial"] == "B" and hist[e]["err"])
    log(f"\n    训练终态：w_A={wA_fin:.6f}（A 侧误差 {n_errA} 次）  "
        f"w_B={wB_fin:.6f}（B 侧误差 {n_errB} 次）  "
        f"末 4 个 B 试次误差：{[hist[e]['err'] for e in range(33, 41) if hist[e]['trial'] == 'B']}")

    # ─────────────────────────────── [T] 终态两档测试（P46 复现）
    log("\n" + "═" * 104)
    log("[T] 训练后终态两档测试（P46 复现口径：刺激全程 320 步、无 E0）")
    hr("═")
    tests["finalA"] = run_test("终态A", stim_a_test, wA_fin, wB_fin)
    tests["finalB"] = run_test("终态B", stim_b_test, wA_fin, wB_fin)

    # 判据1：训练阶段复现 P46 终态
    log("\n" + "─" * 104)
    log("[J1] 判据1【训练复现 P46 终态】")
    c_w = (abs(wA_fin - 0.243480) < 1e-6 and abs(wB_fin - 0.136564) < 1e-6)
    c_t = tests["finalA"]["on"] and (not tests["finalB"]["on"])
    c1 = c_w and c_t and writes_ok
    log(f"    w_A={wA_fin:.6f}（P46 终态 0.243480）{'✓' if abs(wA_fin - 0.243480) < 1e-6 else '✗'}   "
        f"w_B={wB_fin:.6f}（P46 终态 0.136564）{'✓' if abs(wB_fin - 0.136564) < 1e-6 else '✗'}")
    log(f"    A 测试 {'ON' if tests['finalA']['on'] else 'OFF'}"
        f"（R总 {tests['finalA']['r_cnt']} 末窗 {tests['finalA']['r_late']} 周期 {tests['finalA']['G']} "
        f"间隔 {tests['finalA']['gaps']}）  "
        f"B 测试 {'ON' if tests['finalB']['on'] else 'OFF'}"
        f"（R总 {tests['finalB']['r_cnt']} 末窗 {tests['finalB']['r_late']} 末电位 {tests['finalB']['v_end']:.6f}）"
        f"  ⇒ {'✓' if c_t else '✗'}")
    log(f"    训练期每次改权重 nnz 恒 {NNZ_R:,} 且回读一致：{'✓' if writes_ok else '✗'}  ⇒ {'✓' if c1 else '✗'}")

    # ─────────────────────────────── [D] 占空比实测 + AND 权重解析推导（C/F 接线之前）
    log("\n" + "═" * 104)
    log("[D] 第一步（必须）：R 占空比实测 + AND 权重解析推导 —— 本段写入时点：")
    log("    weights.npz = 训练终态（仅 W[R,A]/W[R,B] 两条 + 5 条剪链 data=0），")
    log("    C/F 尚未接任何边；本段之后才进入 [G] 组合接线（「任何接线」= C/F/AND 接线）。")
    hr("═")
    finA = tests["finalA"]
    r_times = finA["r_times"]
    gaps = gaps_of(r_times)
    gap_set = sorted(set(gaps)) if gaps else []
    late_duty = finA["r_late"] / float(STEPS - LATE_T)
    full_duty = finA["r_cnt"] / float(STEPS)
    log(f"    实测（刺激 A 全程 320 步，P46 复现口径）：R 首放 {finA['r_first']}  "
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
    log("    组合运行与本测试的等价性（为什么本实测可直接当 AND 输入口径）：")
    log("      组合运行刺激 = E0(前150步) + 刺激全程320步；剪链保留 ⇒ E 波止于 E5，")
    log("      E6–E19 不放电、B 不被链点着（探针实测 A 组 B 计数 0）；")
    log("      A 直激下 A 每步都放（探针实测 320/320，与本测试一致）⇒ R 输入逐拍相同、")
    log("      周期同为 10；C/F/自持均无边回授 R ⇒ R 占空比在组合运行中不变。")
    log("")
    log("    AND 结构（F = R ∧ C，2 输入）：")
    log(f"      连续腿 C→F = {W_CONT:g}（C ON 时自持 duty-100 连续源；P26/P32/P37 已验证口径）")
    log("      稀疏腿 R→F = ?（按实测周期解析定窗，先写公式再代数）")
    log("")
    T_eff = min(gap_set) if gap_set else 10     # 上下界都取最短间隔（最保守）
    if not gap_set:
        log("    ⚠ 无实测间隔（R 未放电）—— 退化用 P46 已验证周期 10 定窗（如实标注）")
    lower, upper, dg = and_window(T_eff, W_CONT)
    W_RF, w_note = pick_weight(lower, upper)
    log(f"    解析窗口（周期 T={T_eff}，精确递推 = P46 r_model 同款语义："
        f"v←v·d+输入，≥1 当拍放电并归零）：")
    log(f"      参数 decay={dg['d']:.6f} tonic={dg['ton']:.4f} v_rest={dg['v_rest']:.6f}  "
        f"连续腿单路稳态 v_ss({W_CONT:g})={dg['vss_c']:.6f}（<1 静默 ✓）")
    log(f"      下界【K1 双输入必点火】：F 放电后 T−1={T_eff - 1} 拍连续输入到达 "
        f"v_pre = v_ss·(1-d^({T_eff}-1)) = {dg['v_pre']:.6f}；脉冲拍")
    log(f"        v' = v_pre·d + tonic + gain·({W_CONT:g}+W) = "
        f"{dg['v_pre'] * dg['d'] + dg['ton'] + GAIN * W_CONT:.6f} + {GAIN:g}·W ≥ 1  "
        f"⇒ W ≥ {lower:.6f}")
    log(f"      上界【K2 仅 R 脉冲必静默】：周期轨道 V∞ = (plain·d + tonic + gain·W)/(1-d^T)，"
        f"plain={dg['plain']:.6f}")
    log(f"        V∞ < 1 ⇒ W < {upper:.6f}")
    log(f"      窗口 W ∈ [{lower:.6f}, {upper:.6f})  ⇒ 取值：{w_note}")
    log(f"      取值余量：下界侧 v'={dg['v_pre'] * dg['d'] + dg['ton'] + GAIN * (W_CONT + W_RF):.6f}"
        f"（≥1 需点火）；上界侧峰值 "
        f"{(dg['plain'] * dg['d'] + dg['ton'] + GAIN * W_RF) / (1 - dg['d'] ** T_eff):.6f}"
        f"（<1 需静默）")
    in_win = lower <= W_RF < upper
    log(f"      落窗自检：{'✓' if in_win else '✗'}")
    log("")
    log("    比较器 C 的位置对选择（写清为什么不是示例的 E12/E8）：")
    log("      探针实测（depth20 只读副本逐拍，3 个刺激条件）摘录：")
    log("        纯波 E0×150：E4 n=38 首4 末153；E8 n=38 首8 末157；E12 n=38 首12 末161")
    log("          （最后写入 t=i+149 随位置单调 ⇒ 后写者胜成立）")
    log("        A=E5 直激全程：E8/E12 末窗各 25 发且相位锁定同发（288,292,…,316），")
    log("          但 t=12 有孤立复位（E12 当拍不发）⇒ 一次 −60 后净输入恒 0、锁存永久打死；")
    log("        B=E10 直激全程：E8 波尾末157 末窗0 发；E12 末窗 25 发（末319）。")
    log("      ⇒ 剪链保留时 E12/E8 都不可达（E9→E10 已剪）；恢复剪链则 A 组锁存被打死。")
    log("      ⇒ 选 (置位 A=E5, 复位 E4)：E4 纯波、两刺激条件下最后写入 t=153、末窗 0 发；")
    log("        A 最后写入 = 319（A 组直激）/ 154（B 组波尾）> 153 ⇒ 置位恒晚于复位 ⇒ 恒 ON；")
    log("        OFF 组置位端不接 ⇒ 恒不置位 ⇒ 恒 OFF（复位端/自持四组同构，唯一差异=置位边）。")
    log("      比较器权重：W_SET=+60  W_RST=−60  W_SELF=+30（P31/P32/P34 已验证，不重标定）。")
    log("")
    log("    期望表（跑之前写入；判 ON = 末窗 t≥220 ≥1 拍，刺激全程 320 步）：")
    log(f"      {'组':<4s}{'刺激':>4s}{'置位端':>8s} │{'期望R':>6s}{'期望C':>6s}{'期望F':>6s}")
    for g in GROUPS:
        tag = g["tag"]
        log(f"      {tag:<4s}{g['present']:>4s}{'接' if g['c_on'] else '不接':>8s} │"
            f"{onoff(EXPECT_R[tag]):>6s}{onoff(EXPECT_C[tag]):>6s}{onoff(EXPECT_F[tag]):>6s}")
    log(f"    权重表：C 置位 {W_SET:+g}（仅 ON 组）/ 复位 {W_RST:+g} / 自持 {W_SELF:+g}；"
        f"AND 连续腿 {W_CONT:g} + 稀疏腿 {W_RF:g}")
    log(f"    nnz 预算：训练态 {NNZ_R:,}；OFF 组 +4 = {NNZ_OFF:,}；ON 组 +5 = {NNZ_ON:,}")

    # ─────────────────────────────── [G] 组合运行（4 组）
    log("\n" + "═" * 104)
    log("[G] 组合接线 + 4 组运行（前提1 学的 R × 前提2 造的 C → F = R ∧ C）")
    hr("═")
    W_tr = read_W(DD)
    tr_cuts = [edge_val(W_tr, pre, post) for pre, post in CUT_EDGES]
    tr_ok = (int(W_tr.nnz) == NNZ_R
             and abs((edge_val(W_tr, A, R) or -1) - wA_fin) < 1e-6
             and abs((edge_val(W_tr, B, R) or -1) - wB_fin) < 1e-6
             and all(v is not None and abs(v) < 1e-12 for v in tr_cuts))
    log(f"    训练终态底稿：nnz={W_tr.nnz:,}（期望 {NNZ_R:,}）  "
        f"W[R,A]={edge_val(W_tr, A, R)}  W[R,B]={edge_val(W_tr, B, R)}  "
        f"剪链 5 条={tr_cuts}  {'✓' if tr_ok else '✗'}")

    watch = tuple(E + I_LIST + [R, C, F])
    res = {}
    writes_groups_ok = True
    for g in GROUPS:
        tag = g["tag"]
        present = A if g["present"] == "A" else B
        spec = [(RST_SRC, C, W_RST, f"复位 E4(#{RST_SRC}) → C {W_RST:+g}"),
                (C, C, W_SELF, "C → C 自持（锁存）"),
                (R, F, W_RF, f"R(#{R}) → F 稀疏腿 {W_RF:g}"),
                (C, F, W_CONT, f"C(#{C}) → F 连续腿 {W_CONT:g}")]
        if g["c_on"]:
            spec.append((SET_SRC, C, W_SET, f"置位 A(#{SET_SRC}) → C {W_SET:+g}"))
        exp_nnz = NNZ_ON if g["c_on"] else NNZ_OFF
        log(f"\n  ── 组 {tag}  刺激 {g['present']} 全程 {STEPS} 步 + E0 前 {STIM_STEPS} 步   "
            f"C 置位端{'接' if g['c_on'] else '不接'}   "
            f"期望 R={onoff(EXPECT_R[tag])} C={onoff(EXPECT_C[tag])} F={onoff(EXPECT_F[tag])}")
        for pre, post, w, lab in spec:
            log(f"     接线 {lab:<44s} W[{post}, {pre}] = {w:+g}")
        Wg = add_edges(W_tr, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = int(Wg.nnz) == exp_nnz
        log(f"     nnz 自检：{NNZ_R:,} + {len(spec)} = {exp_nnz:,}  实测 {Wg.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        save_W(DD, Wg)
        del Wg
        gc.collect()
        # 回读（CSR + fb CSC）
        Wchk = read_W(DD)
        cuts_rb = [edge_val(Wchk, pre, post) for pre, post in CUT_EDGES]
        ctrl_rb = edge_val(Wchk, E[10], E[11])
        nnz_rb = int(Wchk.nnz)
        spec_rb = [(edge_val(Wchk, pre, post), w) for pre, post, w, _ in spec]
        del Wchk
        gc.collect()
        csr_ok = (nnz_rb == exp_nnz
                  and all(v is not None and abs(v - w) < 1e-6 for v, w in spec_rb)
                  and all(v is not None and abs(v) < 1e-12 for v in cuts_rb)
                  and ctrl_rb is not None and abs(ctrl_rb - CHAIN_W) < 1e-3)
        fb = load_fb(DD, f"组 {tag}")
        bad = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            if not (isinstance(got, float) and abs(got - w) < 1e-6):
                bad.append((lab, got, w))
        log(f"     回读：CSR nnz={nnz_rb:,} 剪链={cuts_rb} 对照={ctrl_rb:+g} "
            f"{'✓' if csr_ok else '✗'}   fb CSC 全 {len(spec)} 条一致："
            f"{'✓' if not bad else '✗ ' + str(bad)}")
        writes_groups_ok = writes_groups_ok and nnz_ok and csr_ok and not bad

        r = run_sim(fb, make_group_stim(present), watch)
        del fb
        gc.collect()
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        rc_sum = r["counts"][R] + r["counts"][C] + r["counts"][F]
        resid = r["total"] - e_sum - i_sum - rc_sum
        late_present = sum(1 for t in range(LATE_T, STEPS) if present in r["per"][t])
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  R/C/F {rc_sum} "
            f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        gE = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
              if r["first"].get(E[i]) is not None and r["first"].get(E[i + 1]) is not None]
        log(f"     E 首放 {[r['first'].get(e) for e in E][:10]}...  每跳延迟 "
            f"{sorted(set(gE)) if gE else '—'}   "
            f"刺激末窗 {late_present}/{STEPS - LATE_T} "
            f"{'✓' if late_present == STEPS - LATE_T else '✗'}")
        row = dict(tag=tag, resid=resid, nnz_ok=nnz_ok, csr_ok=csr_ok, fb_ok=not bad,
                   total=r["total"], late_present=late_present, spec_ok=True)
        for nm, nd in (("R", R), ("C", C), ("F", F)):
            late = [t for t in r["times"][nd] if t >= LATE_T]
            li = lock_info(r["times"][nd])
            duty = len(late) / float(STEPS - LATE_T)
            on = len(late) > 0
            log(f"     {nm:<2s}#{nd:<7d} 首放 {str(r['first'].get(nd)):>4s}  "
                f"总 {r['counts'][nd]:>4d}  末窗 {len(late):>3d}  占空 {duty:>5.2f}  "
                f"末电位 {r['v'][nd]:.6f}  间隔 {li['gaps']}  周期 {li['G']}  "
                f"→ {onoff(on)}")
            log(f"          时刻 {fmt_times(r['times'][nd])}")
            row[nm] = dict(on=on, late=len(late), cnt=r["counts"][nd], duty=duty,
                           v_end=r["v"][nd], gaps=li["gaps"], G=li["G"],
                           times=list(r["times"][nd]), first=r["first"].get(nd))
        log("     尾30 t=%d..%d" % (STEPS - TRACE_N, STEPS - 1))
        log("       刺激 " + bits(r["per"], present, STEPS - TRACE_N, STEPS))
        log("       R    " + bits(r["per"], R, STEPS - TRACE_N, STEPS))
        log("       C    " + bits(r["per"], C, STEPS - TRACE_N, STEPS))
        log("       F    " + bits(r["per"], F, STEPS - TRACE_N, STEPS))
        row["ok_r"] = (row["R"]["on"] == EXPECT_R[tag])
        row["ok_c"] = (row["C"]["on"] == EXPECT_C[tag])
        row["ok_f"] = (row["F"]["on"] == EXPECT_F[tag])
        log(f"     ⇒ 判定 R {onoff(row['R']['on'])}/期望{onoff(EXPECT_R[tag])} "
            f"{'✓' if row['ok_r'] else '✗'}   "
            f"C {onoff(row['C']['on'])}/期望{onoff(EXPECT_C[tag])} "
            f"{'✓' if row['ok_c'] else '✗'}   "
            f"F {onoff(row['F']['on'])}/期望{onoff(EXPECT_F[tag])} "
            f"{'✓' if row['ok_f'] else '✗'}")
        res[tag] = row
    del W_tr
    gc.collect()

    # ─────────────────────────────── [H] 结果表
    log("\n" + "═" * 104)
    log("[H] 4 组结果表")
    hr("═")
    log(f"  {'组':<4s}{'刺激':>4s}{'置位':>5s} │{'R':>5s}{'R期望':>6s}{'✓':>3s} │"
        f"{'C':>5s}{'C期望':>6s}{'✓':>3s} │{'F':>5s}{'F期望':>6s}{'✓':>3s} │"
        f"{'F末窗':>6s}{'F占空':>7s}{'残余':>5s}")
    for g in GROUPS:
        tag = g["tag"]
        r = res[tag]
        log(f"  {tag:<4s}{g['present']:>4s}{'接' if g['c_on'] else '不接':>5s} │"
            f"{onoff(r['R']['on']):>5s}{onoff(EXPECT_R[tag]):>6s}"
            f"{'✓' if r['ok_r'] else '✗':>3s} │"
            f"{onoff(r['C']['on']):>5s}{onoff(EXPECT_C[tag]):>6s}"
            f"{'✓' if r['ok_c'] else '✗':>3s} │"
            f"{onoff(r['F']['on']):>5s}{onoff(EXPECT_F[tag]):>6s}"
            f"{'✓' if r['ok_f'] else '✗':>3s} │"
            f"{r['F']['late']:>6d}{r['F']['duty']:>7.2f}{r['resid']:>5d}")

    # ─────────────────────────────── [Z] 最终空白对照（最大接线 = ON 组配置）
    log("\n" + "═" * 104)
    log("[Z] 最终空白对照（ON 组全接线配置下不刺激任何东西）")
    hr("═")
    # 当前盘 = 末组 K4(OFF) 配置；补上置位边即为 ON 组全接线配置（空白对照用最大接线）
    Wcur = read_W(DD)
    nnz_cur = int(Wcur.nnz)
    if nnz_cur == NNZ_OFF:
        Won = add_edges(Wcur, [(SET_SRC, C, W_SET)])
        log(f"    当前盘 = K4(OFF) 配置 nnz={nnz_cur:,}；补置位边 ⇒ ON 配置 nnz={Won.nnz:,}"
            f"（期望 {NNZ_ON:,}） {'✓' if Won.nnz == NNZ_ON else '✗'}")
        save_W(DD, Won)
        del Won
    else:
        log(f"    当前盘 nnz={nnz_cur:,}（期望 OFF {NNZ_OFF:,}）—— 配置异常，如实记录")
    del Wcur
    gc.collect()
    fb = load_fb(DD, "最终空白")
    blank2 = run_sim(fb, stim_blank, watch)
    del fb
    gc.collect()
    log(f"    空白跑 {STEPS} 步：全脑 {blank2['total']:,}  R {blank2['counts'][R]}  "
        f"C {blank2['counts'][C]}  F {blank2['counts'][F]}  "
        f"末电位 R={blank2['v'][R]:.6f} C={blank2['v'][C]:.6f} F={blank2['v'][F]:.6f}  "
        f"耗时 {blank2['secs']:.1f}s")
    log(f"    空白对照全静默：{'✓' if blank_ok(blank2) else '✗'}")

    # ─────────────────────────────── [J] 判据汇总
    log("\n" + "═" * 104)
    log("[J] 判据汇总")
    hr("═")
    f_hits = sum(1 for g in GROUPS if res[g["tag"]]["ok_f"])
    r_hits = sum(1 for g in GROUPS if res[g["tag"]]["ok_r"])
    c_hits = sum(1 for g in GROUPS if res[g["tag"]]["ok_c"])
    resid_ok = all(res[g["tag"]]["resid"] == 0 for g in GROUPS)
    nnz_ok_all = all(res[g["tag"]]["nnz_ok"] for g in GROUPS)
    read_ok_all = all(res[g["tag"]]["csr_ok"] and res[g["tag"]]["fb_ok"] for g in GROUPS)
    c2 = True      # [D] 段在 [G] 之前写入（文件时序由代码顺序保证）
    c3 = (f_hits == len(GROUPS))
    c4 = (r_hits == len(GROUPS)) and (c_hits == len(GROUPS))
    c5 = resid_ok and nnz_ok_all and read_ok_all and writes_ok \
        and blank_ok(blank1) and blank_ok(blank2) and tr_ok
    log(f"  判据1【训练复现 P46 终态】w_A={wA_fin:.6f}/0.243480  w_B={wB_fin:.6f}/0.136564  "
        f"A=ON/B=OFF  {'✓' if c1 else '✗'}")
    log(f"  判据2【占空比实测 + AND 解析推导先行】[D] 段在任何 C/F 接线之前写入（代码时序）  "
        f"实测周期 {finA['G']} 间隔 {gap_set} → 窗口 [{lower:.6f}, {upper:.6f}) 取 {W_RF:g}  "
        f"{'✓' if c2 else '✗'}")
    log(f"  判据3【核心：4 组 F 判定全对】{f_hits}/{len(GROUPS)}  {'✓' if c3 else '✗'}")
    for g in GROUPS:
        tag = g["tag"]
        r = res[tag]
        log(f"    {tag:<4s} F 实测 {onoff(r['F']['on'])} 期望 {onoff(EXPECT_F[tag])}  "
            f"末窗 {r['F']['late']}/{STEPS - LATE_T} 占空 {r['F']['duty']:.2f}  "
            f"{'✓' if r['ok_f'] else '✗'}")
    log(f"  判据4【前提层不失真】R {r_hits}/{len(GROUPS)}  C {c_hits}/{len(GROUPS)}  "
        f"{'✓' if c4 else '✗'}")
    for g in GROUPS:
        tag = g["tag"]
        r = res[tag]
        log(f"    {tag:<4s} R {onoff(r['R']['on'])}/{onoff(EXPECT_R[tag])} "
            f"{'✓' if r['ok_r'] else '✗'}   "
            f"C {onoff(r['C']['on'])}/{onoff(EXPECT_C[tag])} "
            f"{'✓' if r['ok_c'] else '✗'}   "
            f"C 占空 {r['C']['duty']:.2f}（ON 组应 ~1.00 连续源）")
    log(f"  判据5【链外残余·nnz·回读·空白】残余全 0：{'✓' if resid_ok else '✗'}   "
        f"nnz 自检全过：{'✓' if nnz_ok_all else '✗'}   "
        f"回读一致（CSR+fb CSC+训练期）：{'✓' if read_ok_all and writes_ok else '✗'}   "
        f"空白对照（接线后 + 全接线）全 0："
        f"{'✓' if blank_ok(blank1) and blank_ok(blank2) else '✗'}  ⇒ {'✓' if c5 else '✗'}")

    # ─────────────────────────────── 失败分层（不调参、不搜索）
    ok = c1 and c2 and c3 and c4 and c5
    if not ok:
        log("\n  ⚠ 有未通过项 —— 分层诊断（不调参、不扫参）：")
        if not c1:
            log("     层1 前提1 R 没训练成 / 终态未复现 P46 —— 查 [F] w 曲线与 [T] 终态测试。")
        if not c4:
            bad_r = [g["tag"] for g in GROUPS if not res[g["tag"]]["ok_r"]]
            bad_c = [g["tag"] for g in GROUPS if not res[g["tag"]]["ok_c"]]
            if bad_r:
                log(f"     层2a R 判定失配组 {bad_r} —— 前提1 在组合条件下失真"
                    f"（查组合刺激下 R 末窗读数与 [D] 等价性论证）。")
            if bad_c:
                log(f"     层2b C 判定失配组 {bad_c} —— 前提2 比较器时序失配"
                    f"（查置位/复位最后写入顺序，[D] 段探针依据）。")
        if not c3:
            bad_f = [g["tag"] for g in GROUPS if not res[g["tag"]]["ok_f"]]
            log(f"     层3 F 失配组 {bad_f} —— 若 R/C 层全对则为 AND 权重问题："
                f"回看 [D] 占空比实测与窗口推导（当前 T={T_eff} 窗口 "
                f"[{lower:.6f}, {upper:.6f}) 取 {W_RF:g}）；"
                f"允许按占空比重推一次（本脚本不自动重跑）。")
        if not c5:
            log("     层4 基础项：残余/nnz/回读/空白有失败 —— 查 [B][G][Z] 对应行。")
    else:
        log("\n  全部判据通过。")

    # ─────────────────────────────── [K] 判定
    hr("═")
    log(f"[K] 判定：学习与构造的组合性 {'成立' if ok else '不成立 / 有未通过项'}")
    log(f"    判据1 训练复现 P46 {'✓' if c1 else '✗'}   "
        f"判据2 占空比+推导先行 {'✓' if c2 else '✗'}   "
        f"判据3 4 组 F【核心】{f_hits}/{len(GROUPS)} {'✓' if c3 else '✗'}   "
        f"判据4 R/C 前提层 {r_hits}/{len(GROUPS)}+{c_hits}/{len(GROUPS)} {'✓' if c4 else '✗'}   "
        f"判据5 基础项 {'✓' if c5 else '✗'}")
    log(f"    学的零件：R 终态 w_A={wA_fin:.6f} w_B={wB_fin:.6f}（A=ON/B=OFF），"
        f"实测占空比 周期 {finA['G']} 末窗占空 {late_duty:.2f}")
    log(f"    造的零件：C=比较器(置位 A +60 / 复位 E4 −60 / 自持 +30)，"
        f"ON 组 C 末窗占空 {res['K1']['C']['duty']:.2f}、{res['K3']['C']['duty']:.2f}（连续源）")
    log(f"    组合件：F=R∧C，连续腿 {W_CONT:g} + 稀疏腿 {W_RF:g}（窗口 [{lower:.6f}, {upper:.6f})）")
    log(f"    链外残余 {'全 0' if resid_ok else '有非 0'}   nnz {'全过' if nnz_ok_all else '有失败'}   "
        f"回读 {'全过' if read_ok_all and writes_ok else '有失败'}   "
        f"空白 {'全 0' if blank_ok(blank1) and blank_ok(blank2) else '非 0'}")
    hr("═")
    log(f"输出：{LOG_PATH}")
    log("数据：data/fly-data-compose/（本次唯一新建目录；其他 data 目录未碰）")
    log("═" * 104)
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
