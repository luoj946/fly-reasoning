#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P55 把 A 侧判据从「有没有反应」改成「反应够不够强」修复噪声学习（R_MIN=10；P53 的唯一改动）。

已验证事实（照用）：
  P53 失败机制：A 试次误差信号 = r==0（没反应才上调）⇒ amp=0.1 下噪声使 R 偶发 r=4>0
        ⇒ 假成功 ⇒ w_A 冻结 0.126740 < 阈 0.137564 ⇒ amp=0 A 测试 OFF。
  P53 B 侧成功：噪声误报逐条 −η·r，w_B 0.136564→0.124890（余量 0.012674、12.7×）。
  真信号强度：A 测试正常时 r≈32/320 步；训练口径 r_model(0.243480)=15/150 步（P46/P53 实测）。
  噪声伪造成 r≈4（P53 噪声组 A 试次 19 连实测，seed=11 确定性）。
  η = 7.782662e-04；判 ON = 末窗 t≥220 ≥1 拍；测试刺激 320 步全程在场；训练刺激 150 步跑 320 步。

本实验（唯一改动 = A 试次判据 r==0 → r < R_MIN=10；其余全同 P53）：
  A 试次（期望 ON）：r < R_MIN 才上调（R_MIN 区间 (4,15] 解析见 [D]：> 噪声单试次典型 r、
        ≤ 正常信号最小 r）；B 试次（期望 OFF）：r>0 仍 −η·r（P53 已验证的老师，不变）。
  干净组 amp=0/hz=0    —— 复现 P46 终值（干净环境新判据应无差异：r∈{0,15} 判定与 r==0 同）
  噪声组 amp=0.1/hz=1.2 —— 预期 w_A 不再冻结、被推过阈 ⇒ amp=0 A 测试 ON（P53 的 ✗ 变 ✓）
测试：2 组终态 × {A 刺激, B 刺激} × 5 档 amp {0, 0.05, 0.1, 0.15, 0.2}（0 档 hz=0，其余 1.2）
      + 每档空白对照 ⇒ 20 判定格 + 10 空白。
判据：噪声组 amp=0 A=ON 且 B=OFF（核心修复）；w_B 余量 ≥ 0.012674（B 侧不回退）；
      两组 B 测试首失真档对比；误差对账、nnz 恒定、空白对照。
若 A 侧仍失败：打印 A 试次 r 分布，报告 R_MIN 可分性是否失败（边界）。

只碰 data/fly-data-robust3/（从 fly-data-depth20 复制）；不改其他 data 目录、不改 docs、不 commit。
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
DROB3 = os.path.join(ROOT, "data", "fly-data-robust3")          # 本次唯一新建/写的数据目录
LOG_PATH = os.path.join(ROOT, "results", "p55_robust3.log")

STEPS = 320
TRAIN_STIM = 150              # 训练刺激窗（前 150 步）
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220（判 ON 口径，P46/P48 同）
ETA = 7.782662e-04            # P46 第 2 轮 / P49 验证值
W_A_INIT = 0.010              # 初值：太弱（故意错）
W_B_INIT = 0.300              # 初值：太强（故意错）
BASE_NNZ = 25582997
EXPECT_NNZ = BASE_NNZ + 2     # 新增 W[R,A]、W[R,B] 两条
CELL_TYPE = "KCab"
CHAIN_W = 30.0
MAX_EPOCH = 40                # 20 A 试次 + 20 B 试次交替
TRACE_N = 30
R_MIN = 10                    # 本次唯一改动：A 试次反应强度门限，r < R_MIN 才判漏报（区间见 [D]）

# 任务书已验证事实（[D] 用；[C] 段用 FlyBrain 实测复核）
GIVEN_DECAY = 0.818731
GIVEN_TONIC = 0.14
GIVEN_THR = 0.137564          # 单路连续源跨阈
GIVEN_WA = 0.243480           # P46 干净训练终值（A→ON）
GIVEN_WB = 0.136564           # P46 干净训练终值（B→OFF，离阈 0.001000）
GIVEN_VEND_B = 0.998345       # P46 终态 B 测试 amp=0 末电位 ⇒ 电压余量 0.001655

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

A = E[5]                      # 刺激 A = E5
B = E[10]                     # 刺激 B = E10
# 剪断 A→B 的原生链 5 条（data→0，nnz 不变）——P41/P46 已验证：不剪则 A 试次被链式点着的 B 污染
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # (pre, post)

# 5 档测试噪声（P50 扫描结构）：(amp, hz, 理由)
TEST_LEVELS = [
    (0.00, 0.0, "零噪声基线：A 应 ON、B 应 OFF（判别仍成立的证据）"),
    (0.05, 1.2, "P39 口径 p=0.024/拍；单发推量 0.05 > 干净组电压余量 0.001655 ⇒ 即跨"),
    (0.10, 1.2, "P39 口径；噪声组训练噪声档；单发推量 0.1"),
    (0.15, 1.2, "P39 口径；空白需 2 连 ⇒ 预期开始出现自发点火"),
    (0.20, 1.2, "P39 已验证 0.2 空白点火档"),
]

# 两组（唯一差别 = 训练时 fb.noise_amp / fb.noise_hz）
GROUPS = [("干净组", 0.0, 0.0, "复现 P46：无噪声，预期 0.243480/0.136564"),
          ("噪声组", 0.1, 1.2, "唯一差别：fb.noise_amp=0.1, noise_hz=1.2（噪声当老师）")]

M_DECAY = GIVEN_DECAY
M_TONIC = GIVEN_TONIC
W_THR = None                  # 实测单路阈 (1-decay-tonic)/gain

SIM_N = 0                     # run_sim 调用计数（[D] 写入时必须为 0）
SIM_AT_D = -1
_fh = None
R = None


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
    W = read_W(DROB3)
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        del W
        return dict(ok=False, nnz_ok=False, val_ok=False, err="边不存在",
                    nnz=None, got=None)
    k = s + int(hit[0])
    W.data[k] = value
    nnz_mod = int(W.nnz)
    save_W(DROB3, W)
    del W
    gc.collect()
    W2 = read_W(DROB3)
    got = edge_val(W2, pre, post)
    nnz_rb = int(W2.nnz)
    del W2
    nnz_ok = (nnz_mod == expect_nnz and nnz_rb == expect_nnz)
    val_ok = got is not None and abs(float(got) - float(value)) < 1e-6
    return dict(ok=nnz_ok and val_ok, nnz_ok=nnz_ok, val_ok=val_ok,
                err=None, nnz=nnz_rb, got=got)


def integrity():
    """终态完整性：nnz、两权重、剪边全 0、对照链边 +30。"""
    W = read_W(DROB3)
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


def bits(per, node, lo, hi):
    return "".join("█" if node in per[i] else "·" for i in range(lo, hi))


def lock_info(ts):
    g = [b - a for a, b in zip(ts, ts[1:])]
    if not g:
        return dict(G=None, gaps=[])
    return dict(G=int(g[-1]), gaps=sorted(set(g)))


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


# ────────────────────────────────────────────────────────── r(w) 解析模型
def r_model(w, steps=TRAIN_STIM):
    """单路连续源刺激 steps 步时 R 的放电数（解析；P41 六点、P46 逐点验证）。
    v_ss = (gain·w+tonic)/(1-decay)；v_ss ≤ 1 ⇒ r=0；
    否则 T = ceil(ln(1-1/v_ss)/ln(decay))，r = steps // T。"""
    if w <= (1.0 - M_DECAY - M_TONIC) / GAIN:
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


def predict_A(n=20):
    """A 侧解析轨迹（纯算术）：r < R_MIN ⇒ +η·150，否则不动。"""
    w = W_A_INIT
    rows = []
    for k in range(1, n + 1):
        w0 = w
        r = r_model(w)
        err = r < R_MIN
        if err:
            w = w + ETA * TRAIN_STIM
        rows.append(dict(k=k, w0=w0, r=r, err=err, w1=w))
    return rows


def predict_B(n=20):
    """B 侧解析轨迹（纯算术）：r>0 ⇒ −η·r，否则不动。"""
    w = W_B_INIT
    rows = []
    for k in range(1, n + 1):
        w0 = w
        r = r_model(w)
        err = r > 0
        if err:
            w = w - ETA * r
        rows.append(dict(k=k, w0=w0, r=r, err=err, w1=w))
    return rows


def classify(trial, err, model):
    """误差分类（判别器版，A 侧判据 = r < R_MIN）：
    A 试次（期望 ON）：err = r < R_MIN（反应不够强 = 漏报）。
        err 且 model < R_MIN ⇒ 权重漏报（信号本身不够强，起点正常）。
        err 且 model ≥ R_MIN ⇒ 异常漏报（模型够强实测却弱，如实报）。
        无误差且 model < R_MIN ⇒ 噪声救报（权重不够却被噪声推过 R_MIN ⇒ 不上调 —— 冻结风险类别，
            R_MIN=10 的设计目标就是让噪声典型 r≈4 推不过来）。
        无误差且 model ≥ R_MIN ⇒ 无误差（权重本身达标）。
    B 试次（期望 OFF）：err = r>0（不变，P53 已验证的老师）。
        err 且 model>0 ⇒ 权重误报；err 且 model==0 ⇒ 噪声误报（噪声当老师）。
        无误差且 model==0 ⇒ 无误差；无误差且 model>0 ⇒ 异常（噪声只加不减，如实报）。
    """
    if trial == "A":
        if err:
            return "异常漏报" if model >= R_MIN else "权重漏报"
        return "噪声救报" if model < R_MIN else "无误差"
    if err:
        return "权重误报" if model > 0 else "噪声误报"
    return "异常" if model > 0 else "无误差"


# ────────────────────────────────────────────────────────── 训练
def train(tag, namp, nhz):
    """交替 40 epoch（奇=A、偶=B），同 η 同初值；噪声 namp/nhz 每次 load 后设置。
    返回 (hist, writes_ok)。"""
    wA, wB = W_A_INIT, W_B_INIT
    hist = {0: dict(ep=0, trial="—", r=None, model=None, err=False, cls="—",
                    wA0=wA, wA1=wA, wB0=wB, wB1=wB, ok=True, secs=0.0)}
    writes_ok = True
    for ep in range(1, MAX_EPOCH + 1):
        isA = (ep % 2 == 1)
        fb = load_fb(DROB3, f"{tag} ep{ep}", namp, nhz)
        r = run_sim(fb, stim_a_train if isA else stim_b_train, (A, B, R))
        del fb
        gc.collect()
        rc = int(r["counts"][R])
        wA0, wB0 = wA, wB
        if isA:
            trial = "A"
            model = r_model(wA0)
            err = (rc < R_MIN)                  # 期望 ON 却反应不够强 = 漏报误差（本次唯一改动）
            if err:
                wA = wA + ETA * TRAIN_STIM       # 误差驱动：长
            vr = write_edge(A, R, wA, EXPECT_NNZ)
            upd = (f"w_A {wA0:.6f} → {wA:.6f}（η·150={ETA * TRAIN_STIM:+.6f}"
                   f"{'，误差' if err else '，无误差不动'}）  w_B {wB0:.6f} 不动")
        else:
            trial = "B"
            model = r_model(wB0)
            err = (rc > 0)                       # 期望 OFF 却放了 = 误报误差
            if err:
                wB = wB - ETA * rc               # 误差驱动：缩
            vr = write_edge(B, R, wB, EXPECT_NNZ)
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


def conv_report(hist):
    """收敛判据：主 = 末 4 epoch 两类误差消失；备援 = 末 10 epoch 误差次数 ≤1。"""
    eps = [hist[e] for e in range(1, MAX_EPOCH + 1)]
    tail4 = eps[-4:]
    prim = not any(h["err"] for h in tail4)
    tail10 = eps[-10:]
    nerr10 = sum(1 for h in tail10 if h["err"])
    alt = nerr10 <= 1
    last_err = max((h["ep"] for h in eps if h["err"]), default=0)
    return prim, alt, last_err, nerr10


def tail10_range(hist):
    ws = [hist[e]["wA1"] for e in range(MAX_EPOCH - 9, MAX_EPOCH + 1)] + \
         [hist[e]["wB1"] for e in range(MAX_EPOCH - 9, MAX_EPOCH + 1)]
    return min(ws), max(ws)


# ────────────────────────────────────────────────────────── 测试（组 × 档 × {A,B} + 空白）
def run_group_test(gname, wA, wB):
    """一组终值 × 5 档噪声 × (A 刺激, B 刺激 + 空白)。fb 只加载一次，档间只改 noise 参数。"""
    fb = load_fb(DROB3, gname)
    fba = fb_edge(fb, R, A)
    fbb = fb_edge(fb, R, B)
    fb_ok = (isinstance(fba, float) and abs(fba - wA) < 1e-6
             and isinstance(fbb, float) and abs(fbb - wB) < 1e-6)
    log(f"        fb 回读 W[R,A]={fba} W[R,B]={fbb}（应 {wA:.6f}/{wB:.6f}）  "
        f"{'✓' if fb_ok else '✗'}")
    recs = []
    for li, (amp, hz, why) in enumerate(TEST_LEVELS, 1):
        fb.noise_amp = float(amp)
        fb.noise_hz = float(hz)
        log(f"\n  ── {gname} 档#{li} amp={amp:g} hz={hz:g} p={hz * 0.020:.4f}/拍（{why}）")
        rec = dict(amp=amp, hz=hz, blank=None)
        for stim_name, stim_fn, present, exp in (
                ("A", stim_a_test, A, True), ("B", stim_b_test, B, False)):
            r = run_sim(fb, stim_fn, (A, B, R))
            late_R = sum(1 for t in range(LATE_T, STEPS) if R in r["per"][t])
            on = late_R >= 1
            late_P = sum(1 for t in range(LATE_T, STEPS) if present in r["per"][t])
            other = B if stim_name == "A" else A
            nnz = int(fb.weights.size)
            nnz_ok = (nnz == EXPECT_NNZ)
            log(f"     刺激{stim_name}  期望 {'ON' if exp else 'OFF'}  "
                f"→ {'ON' if on else 'OFF'} {'✓' if on == exp else '✗'}   "
                f"R 总 {r['counts'][R]:>3d}  末窗 {late_R:>3d}/100  "
                f"末电位 {r['v'][R]:.6f}  首放 {str(r['first'].get(R, '—')):>4s}")
            log(f"        刺激在场末窗 {late_P:>3d}/100（{'✓' if late_P == STEPS - LATE_T else '✗'}）  "
                f"另一刺激总 {r['counts'][other]:<4d}  全脑 {r['total']:,}  "
                f"nnz {nnz:,} {'✓' if nnz_ok else '✗'}   耗时 {r['secs']:.1f}s")
            log(f"        R 时刻 {fmt_times(r['times'][R])}")
            log(f"        尾30 t={STEPS - TRACE_N}..{STEPS - 1}")
            log("          A " + bits(r["per"], A, STEPS - TRACE_N, STEPS))
            log("          B " + bits(r["per"], B, STEPS - TRACE_N, STEPS))
            log("          R " + bits(r["per"], R, STEPS - TRACE_N, STEPS))
            rec[stim_name] = dict(on=on, exp=exp, r_cnt=r["counts"][R], r_late=late_R,
                                  v=r["v"][R], p_late=late_P, first=r["first"].get(R),
                                  total=r["total"], nnz_ok=nnz_ok,
                                  times=list(r["times"][R]))
        # 空白对照（不计入 20 格）
        r = run_sim(fb, stim_blank, (A, B, R))
        late_R = sum(1 for t in range(LATE_T, STEPS) if R in r["per"][t])
        nnz = int(fb.weights.size)
        nnz_ok = (nnz == EXPECT_NNZ)
        lit = (r["total"] > 0)
        rec["blank"] = dict(on=(late_R >= 1), r_cnt=r["counts"][R], r_late=late_R,
                            v=r["v"][R], total=r["total"], lit=lit, nnz_ok=nnz_ok,
                            times=list(r["times"][R]))
        log(f"     空白     全脑 {r['total']:,}  R 总 {r['counts'][R]}  末窗 {late_R}/100  "
            f"末电位 {r['v'][R]:.6f}  → {'点着' if lit else '静默'}  "
            f"nnz {nnz:,} {'✓' if nnz_ok else '✗'}   耗时 {r['secs']:.1f}s")
        log(f"        R 时刻 {compress_ranges(r['times'][R])}")
        recs.append(rec)
    del fb
    gc.collect()
    return recs, fb_ok


def b_first_distortion(recs):
    """B 测试首失真档：B 应恒 OFF，首个 B=ON 的 amp（相对期望；amp=0 基线应 OFF）。"""
    for rec in recs:
        if rec["B"]["on"]:
            return rec["amp"]
    return None


def a_first_distortion(recs):
    """A 测试相对本组 amp=0 判定的首个变化档（A 期望恒 ON）。"""
    base = recs[0]["A"]["on"]
    for rec in recs[1:]:
        if rec["A"]["on"] != base:
            return rec["amp"]
    return None


# ────────────────────────────────────────────────────────── 打印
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


def print_error_audit(tag, hist):
    """误差对账（噪声当老师 / 噪声救报的证据）：逐条列出关键类别。"""
    eps = [hist[e] for e in range(1, MAX_EPOCH + 1)]
    a_eps = [h for h in eps if h["trial"] == "A"]
    b_eps = [h for h in eps if h["trial"] == "B"]
    a_err = [h for h in a_eps if h["err"]]
    b_err = [h for h in b_eps if h["err"]]
    n_noise = [h for h in b_err if h["cls"] == "噪声误报"]
    n_weight = [h for h in b_err if h["cls"] == "权重误报"]
    n_rescue = [h for h in a_eps if h["cls"] == "噪声救报"]
    anom = [h for h in eps if h["cls"] in ("异常", "异常漏报")]
    log(f"  {tag} A 试次漏报 {len(a_err)} 次；B 试次误报 {len(b_err)} 次（权重太强 "
        f"{len(n_weight)} + 噪声引起 {len(n_noise)}）；噪声救报 {len(n_rescue)} 次；"
        f"异常 {len(anom)} 次")
    if n_noise:
        log("    ── 噪声引起的误报逐条（模型 r=0 但噪声推得 r>0 ⇒ 噪声当老师，−η·r 下调）：")
        for h in n_noise:
            log(f"      ep{h['ep']:02d} [B试次] w_B0={h['wB0']:.6f}  模型r=0 实测r={h['r']}"
                f" ⇒ Δw_B={h['wB1'] - h['wB0']:+.6f}（−η·r={-ETA * h['r']:+.6f}）")
    else:
        log("    ── 无「模型 r=0 而实测 r>0」的噪声误报（噪声未额外制造 B 误报）")
    if n_rescue:
        log("    ── 噪声救报逐条（A 试次模型 r<R_MIN 却被噪声推到 r≥R_MIN ⇒ 不触发上调 —— "
            "A 侧被冻结的风险证据；R_MIN=10 设计目标 = 让噪声典型 r≈4 推不过来）：")
        for h in n_rescue:
            log(f"      ep{h['ep']:02d} [A试次] w_A0={h['wA0']:.6f}  模型r={h['model']} 实测r={h['r']}"
                f" ⇒ 未上调（w_A 停在 {h['wA1']:.6f}）")
    else:
        log("    ── 无噪声救报（A 试次全部按权重自身判定）")
    a_rs = [h["r"] for h in a_eps]
    log(f"    A 试次 r 分布（可分性核查）：全部 {len(a_rs)} 个 = {a_rs}；"
        f"其中 <R_MIN={R_MIN}（判误差）的 {sum(1 for x in a_rs if x < R_MIN)} 个、"
        f"≥R_MIN（判无误差）的 {sum(1 for x in a_rs if x >= R_MIN)} 个；"
        f"max(r | 模型r<R_MIN 的噪声抬升) = "
        f"{max((h['r'] for h in a_eps if h['model'] < R_MIN), default=0)}（须 < {R_MIN}）")
    if anom:
        log("    ── 异常逐条（如实报）：")
        for h in anom:
            log(f"      ep{h['ep']:02d} [{h['trial']}试次] r={h['r']} 模型r={h['model']} {h['cls']}")
    n_decB = sum(1 for h in b_eps if h["wB1"] < h["wB0"] - 1e-15)
    n_incA = sum(1 for h in a_eps if h["wA1"] > h["wA0"] + 1e-15)
    per_ok = all(acct_ok(h) for h in eps)
    cross_ok = all(abs(h["wB1"] - h["wB0"]) < 1e-15 for h in a_eps) and \
               all(abs(h["wA1"] - h["wA0"]) < 1e-15 for h in b_eps)
    c = per_ok and (len(b_err) == n_decB) and (len(a_err) == n_incA) and cross_ok
    log(f"    对账：B 误报 {len(b_err)} ⇔ w_B 下调 {n_decB}："
        f"{'✓' if len(b_err) == n_decB else '✗'}   "
        f"A 漏报 {len(a_err)} ⇔ w_A 上调 {n_incA}："
        f"{'✓' if len(a_err) == n_incA else '✗'}   "
        f"逐条 Δ=−η·r / +η·150 精确、无误差不动：{'✓' if per_ok else '✗'}   "
        f"交叉不动（A 试次 w_B 恒定、B 试次 w_A 恒定）：{'✓' if cross_ok else '✗'}  ⇒ "
        f"{'✓' if c else '✗'}")
    return c, dict(n_aerr=len(a_err), n_berr=len(b_err), n_decB=n_decB, n_incA=n_incA,
                   n_noise=len(n_noise), n_weight=len(n_weight),
                   n_rescue=len(n_rescue), n_anom=len(anom))


# ────────────────────────────────────────────────────────── [D] 解析预测
def write_D():
    global SIM_AT_D
    SIM_AT_D = SIM_N
    log("\n" + "═" * 104)
    log("[D] 解析预测（任何网络运行之前写入；假设 + w_B 余量解析 + 轨迹预测 + 测试预期）")
    hr("═")
    log(f"    本段写入时仿真计数 SIM = {SIM_AT_D}（必须 = 0 ⇒ 解析预测先行，判据1）")
    log("")
    log("    动力学与噪声口径（任务书已验证事实；[C] 段用 FlyBrain 实测复核）：")
    log("        v ← v·decay + gain·ΣW·s + tonic    decay=0.818731  tonic=0.1400  gain=0.3")
    log("        噪声：每拍每神经元以 p = noise_hz·dt（dt=0.020）在 update 之后、判 v≥1 之前")
    log("              叠加 +noise_amp（brain.py step() 实读，P42 已确认单发恰加 +amp）")
    log("        静息 v_rest = tonic/(1-decay) = 0.772334    v_ss(w) = 0.772334 + 1.655036·w")
    log("        单路连续源跨阈 w > (1-decay-tonic)/gain = 0.137564")
    log("        reset(seed=11) 每试次重播种 ⇒ 给定权重下噪声流固定、轨迹确定可复现")
    log("")
    log("    ── w_B 余量解析（判据1 的核心算术，先于任何仿真）")
    log(f"        P46 干净终态 w_B = {GIVEN_WB:.6f}（ep36 穿阈、ep38/ep40 r=0 冻结，已验证）")
    log(f"        权重余量 = W_THR − w_B = {GIVEN_THR:.6f} − {GIVEN_WB:.6f} = "
        f"{GIVEN_THR - GIVEN_WB:.6f}（任务书口径 ≈0.0011）")
    vend = (GAIN * GIVEN_WB + GIVEN_TONIC) / (1.0 - GIVEN_DECAY)
    log(f"        电压余量 = 1 − v_ss(w_B) = 1 − {vend:.6f} = {1 - vend:.6f}"
        f"（P46 终态 B 测试实测末电位 {GIVEN_VEND_B:.6f} ⇒ 余量 {1 - GIVEN_VEND_B:.6f}，吻合）")
    log("        噪声单发推量 = amp（测试 0.05 起、训练 0.1）⇒ 需要的推量差 ≥0.05~0.1，")
    log(f"        现有电压余量 {1 - vend:.6f} ⇒ 缺口 {0.1 - (1 - vend):.6f}（≈60× 不足）"
        " ⇒ 干净组 w_B 单发即跨、极脆（比 AND 0.134 的余量 0.005897 还小 3.6×）")
    log("        抗单发安全界 w_safe(amp) = [(1−amp)(1−decay) − tonic]/gain：")
    for amp, _, _ in TEST_LEVELS:
        if amp > 0:
            log(f"            amp={amp:.2f} ⇒ w < {w_safe(amp):.6f}"
                f"（从 {GIVEN_WB:.6f} 需再降 {GIVEN_WB - w_safe(amp):.6f}）")
    log("")
    log("    ── R_MIN 取值区间解析（本次唯一改动的判据参数；纯算术，先于任何仿真）")
    log("        A 试次新判据：r < R_MIN ⇒ 判漏报、上调 +η·150；r ≥ R_MIN ⇒ 无误差不动。")
    log("        区间约束：R_MIN 必须 > 噪声单试次典型 r（否则噪声假成功继续冻结 A 侧），")
    log("                  且 ≤ 正常信号最小 r（否则真信号被判漏报、w_A 无界上涨）。")
    log("        下界（噪声侧）：amp=0.1/hz=1.2、p=0.024/拍。")
    log("            w_A=0.126740 时 v_ss=0.982087 < 1、离 1 仅 0.017913 < amp ⇒ 单发即跨；")
    log("            放电后重建至 0.9 需 t90≈5 拍、其后等单发期望 1/p≈42 拍 ⇒")
    log("            刺激窗内噪声单试次 r ≈ 150/(5+42) ≈ 3；窗外静息三连期望 318·p³ ≈ 0.004 ⇒ 可忽略。")
    log("            P53 实测（同 seed=11 确定流）：w=0.126740 的 A 试次噪声 r = 4，19 连全同；")
    log("            w=0.010（v_ss=0.788888，需三连）实测 r=0。⇒ 噪声单试次典型 r = 4，极值 ≪ 10。")
    log("        上界（信号侧）：A 侧权重步长固定 η·150=0.116740 ⇒ 轨迹只取 {0.010, 0.126740, 0.243480}。")
    log("            r_model(0.010)=0、r_model(0.126740)=0（均 <10 ⇒ 继续上调，正确）；")
    log("            r_model(0.243480)=15（训练 150 步口径，P46/P53 干净实测同值）；")
    log("            测试 320 步口径正常信号 r≈32（P46/P53 实测）。⇒ 正常信号最小 r = 15。")
    log("        ⇒ 可分行 = (4, 15]，取 R_MIN = 10（居中；两侧余量：噪声 +6、信号 −5）。")
    log("            验证口径：若实测 A 试次出现噪声 r ≥ 10 ⇒ 区间不存在（可分性失败），如实报告（边界）。")
    log("")
    log("    ── 假设（任务书，训练前写入）")
    log("        H1 B 侧（判据不变）：B 试次（期望 OFF）在 amp=0.1 噪声中被推得误报（r>0）⇒ 照样 −η·r ⇒")
    log("            w_B 被压到「噪声推不过去」的位置 ⇒ 预期与 P53 同轨：w_B = 0.124890（余量 0.012674）。")
    log("        H2 A 侧（新判据 r<R_MIN）：噪声典型 r=4 < 10 ⇒ 假成功被识破 ⇒ 继续上调 ⇒")
    log("            预期 w_A 穿阈到 0.243480、amp=0 A 测试 ON（P53 的 ✗ 变 ✓）。")
    log("")
    log("    ── 跑前独立风险分析（如实写，以实测为准）")
    log("        R1 A 侧可分性风险：第 1 个 A 试次后 w_A = 0.010 + η·150 = 0.126740（干净组实测同值）。")
    log("            噪声组 ep3 在此权重下 P53 实测 r=4（seed 固定 ⇒ 可复现）< R_MIN=10 ⇒ 仍判误差 ⇒")
    log("            上调至 0.243480；ep5 起 r=15+噪声 ≥10 ⇒ 停止。⇒ 预测终值 0.243480。")
    log("            残余风险：噪声单试次 r ≥10（P53 19 连未见，概率极低）⇒ A 侧仍冻结 ⇒")
    log("            如实打印 A 试次 r 分布并报告 R_MIN 区间不存在（可分性失败边界）。")
    log("        R2 交叉影响：规则保证 A 试次只写 w_A、B 试次只写 w_B ⇒ 两轨迹互不相干；")
    log("            且 A 试次刺激 A 时 B 不发放、B 试次刺激 B 时 A 不发放 ⇒ w_A/w_B 互不进入对方 r ⇒")
    log("            B 侧轨迹应与 P53 逐位相同（0.124890）；若实测不同即如实报（A 侧判据改动理论上不触 B）。")
    log("")
    log("    ── 干净组轨迹预测（r_model 精确递推，纯算术未跑网络；η=7.782662e-04）")
    rowsA = predict_A()
    for h in rowsA[:4]:
        log(f"        A试次{h['k']:02d}  w_A {h['w0']:.6f} {'+η·150' if h['err'] else '不动'}"
            f"（r={h['r']}） → {h['w1']:.6f}")
    lastA = next((h for h in rowsA if not h["err"]), None)
    log(f"        ⇒ A 侧第 {lastA['k']} 个 A 试次 r={lastA['r']}≥R_MIN={R_MIN} 停止增长 ⇒ "
        f"终值 {rowsA[-1]['w1']:.6f}（= P46 实测 {GIVEN_WA:.6f}；新判据在干净环境无差异："
        "r∈{0,15}，与 r==0 判定逐条相同）")
    rowsB = predict_B()
    for h in rowsB:
        mark = ""
        if h["err"] and h["w1"] < (1 - GIVEN_DECAY - GIVEN_TONIC) / GAIN <= h["w0"]:
            mark = "  ← 穿阈"
        log(f"        B试次{h['k']:02d}  w_B {h['w0']:.6f} "
            f"{'−η·r' if h['err'] else '不动'}（r={h['r']}） → {h['w1']:.6f}{mark}")
    log(f"        ⇒ B 侧第 {max(h['k'] for h in rowsB if h['err'])} 个 B 试次末次误差，"
        f"终值 {rowsB[-1]['w1']:.6f}（= P46 实测 {GIVEN_WB:.6f}）；"
        "末 2 个 B 试次（ep38/ep40）干净 r=0 冻结。")
    log("")
    log("    ── 噪声组轨迹预测（假设成立时）")
    log("        A 侧（新判据）：ep1 r≈0（w=0.010 三连才跨）<10 ⇒ +η·150 → 0.126740；")
    log("            ep3 r=4（P53 同权重同 seed 实测值）<10 ⇒ 仍判误差 ⇒ +η·150 → 0.243480；")
    log("            ep5 起 r=15+噪声 ≥10 ⇒ 停止 ⇒ 预期终值 0.243480（= 干净组，P53 的 ✗ 变 ✓）。")
    log("        B 侧（判据不变，且 A 侧改动不进入 B 试次的 r）：与 P53 同轨 ⇒ 预期终值 0.124890")
    log("            （下压段同 + 噪声段 −η·r 累积；余量 0.012674 = P53 实测值，判据4 下限）。")
    r_noise = 4
    log(f"        噪声段（w < 阈，干净 r=0、噪声推报）：单试次 r ≈ 150/(t90≈5+1/p≈42) ≈ 3~4"
        f"（P53 实测 4）⇒ 每次 −η·r ≈ {-ETA * r_noise:+.6f}；")
    log("            但扛 0.05 单发需 w_B < "
        f"{w_safe(0.05):.6f}（从 0.124890 再降 {0.124890 - w_safe(0.05):.6f}），预算不够 ⇒")
    log("            跑前预测：两组 B 测试首失真档大概率同为 0.05（如实预测、不打包票；"
        "以 20 格表实测为准，不调参）。")
    log("")
    log("    ── 残余失真机制（跑前算清；p = 1.2×0.020 = 0.024/拍）")
    log("        a) 单发跨阈：v_ss + amp ≥ 1 即跨 ⇒ 测试期 B 侧首失真由电压余量决定。")
    log("        b) 双发叠加：k=1 两发 = amp·(1+decay) = 0.181873（amp=0.1）⇒ v_ss ≥ 0.818127")
    log("           （w ≥ 0.027670）即可被两发推过；320 步期望 318·p² ≈ 0.18 次/跑")
    log("           ⇒ 即使压到安全界以下，测试仍可能被双发推失真（同 seed ⇒ 实测确定）。")
    log("        c) 三连从静息：0.1×(1+d+d²) = 0.248905 ≥ 1−v_rest = 0.227667 ⇒ 空白/未刺激")
    log("           需三连，期望 318·p³ ≈ 0.0044/跑 ⇒ amp=0.1 空白基本仍静默。")
    log("        d) 方向：噪声只加放电 ⇒ OFF→ON 失真；ON 不可能被打灭（A 测试只会更 ON）。")
    log("")
    log("    ── 收敛判据口径")
    log("        主 = 连续 4 epoch（末 4）两类误差消失；备援 = 连续 10 epoch 误差 ≤1。")
    log("        噪声组 B 试次会被噪声持续推报 ⇒ 主/备援可能均不满足 ⇒ 如实写明采用哪条")
    log("        或两条均不满足（不提前停训，固定 40 epoch 同规则）。")
    log("")
    log("    ── 测试预期（5 档 × 2 组 = 20 判定格 + 10 空白）")
    log(f"        干净组（0.243480/0.136564，B 电压余量 {1 - vend:.6f}）：")
    log("            amp=0 → A ON / B OFF（判别成立）；amp≥0.05 → B 单发即跨 ⇒ B 恒 ON")
    log("            ⇒ 预期 B 首失真档 0.05（= P50 学习版同款脆法）；A 恒 ON。")
    log("        噪声组（预期 A=0.243480、B=0.124890）：")
    log("            amp=0 → A ON（核心修复：P53 的 ✗ 变 ✓）且 B OFF（判别成立）；")
    log("            amp≥0.05 → B 电压余量 0.020975 < 0.05 ⇒ 预期 B 同样 0.05 首失真；")
    log("            核心对比：B 首失真档 噪声组 vs 干净组（跑前预测：同 0.05，下压预算不足）。")
    log("")


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")
    try:
        _main()
    finally:
        if _fh is not None:
            _fh.close()
            _fh = None


def _main():
    global M_DECAY, M_TONIC, W_THR, R

    hr("═")
    log("P55  A 侧判据 r==0 → r<R_MIN=10 修复噪声学习（P53 唯一改动；2 组 × {A,B} × 5 档噪声 = 20 格 + 10 空白）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("问题：P53 A 试次误差 = r==0（没反应才上调）⇒ 噪声伪造成 r=4>0 ⇒ 假成功 ⇒")
    log("      w_A 冻结 0.126740 < 阈 ⇒ amp=0 A 测试 OFF（学习学坏一半）。")
    log("      修复：A 试次改判 r < R_MIN=10 才上调（真信号 r≈15/32、噪声 r≈4 ⇒ 可分）；")
    log("      B 试次不变（r>0 仍 −η·r，P53 已验证的老师）。两组唯一差别 = 训练噪声 amp/hz。")
    hr("═")

    # ─────────────────────────────── [D] 解析预测（最先写，任何运行之前）
    write_D()

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-robust3（从 fly-data-depth20 复制；本次唯一写的数据目录）")
    if os.path.isdir(DROB3):
        for _ in range(5):
            try:
                shutil.rmtree(DROB3)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-robust3")
    os.makedirs(DROB3, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DROB3, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DROB3, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DROB3, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验 + 选读出节点 R
    log("\n[A] 读基线 W，校验 nnz；选读出节点 R（KCab 选法，P46 同款 ⇒ 应复现 #70608）")
    W0 = read_W(DROB3)
    nnz_base_ok = W0.nnz == BASE_NNZ
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if nnz_base_ok else '✗'}")
    if not nnz_base_ok:
        log("    ✗ 基线 nnz 不符，终止")
        return False
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    E 链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}")

    with np.load(os.path.join(DROB3, "brain.npz")) as meta:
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
    if not safe:
        log("    ✗ 无合格读出节点，终止")
        return False
    R = int(safe[0])
    log(f"    ⇒ R = #{R}  out_deg={int(out_deg[R])}  in_deg={int(in_deg[R])}  "
        f"max|w|={wmax_out[R]:.6f}（P46 实测同款选法 ⇒ #70608，{'✓' if R == 70608 else '✗'}）")
    log(f"    R 与 A/B 及全部 E/I 双向无原生边、无自接边："
        f"{'✓' if all(edge_val(W0, x, R) is None and edge_val(W0, R, x) is None for x in chain_nodes) and edge_val(W0, R, R) is None else '✗'}")

    # ─────────────────────────────── [B] 接线（唯一一次结构性改动）
    log("\n[B] 接线与权重修改流程（读 CSR → 改 data → save → 回读校验）")
    Wn = add_edges(W0, [(A, R, W_A_INIT), (B, R, W_B_INIT)])
    nnz_add_ok = Wn.nnz == EXPECT_NNZ
    log(f"    ① 新增 W[R,A]={W_A_INIT:g}、W[R,B]={W_B_INIT:g}：{BASE_NNZ:,} + 2 = "
        f"{EXPECT_NNZ:,}  实测 {Wn.nnz:,}  {'✓' if nnz_add_ok else '✗'}"
        "（两初值都故意错：A 太弱不点火、B 太强误报）")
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
    nnz_cut_ok = Wn.nnz == EXPECT_NNZ
    log(f"    ② 剪 A→B 原生链 {len(CUT_EDGES)} 条（data→0，原值 +{CHAIN_W:g}）："
        f"nnz {'不变 ✓' if nnz_cut_ok else '变了 ✗'}   "
        f"原值全 +{CHAIN_W:g}：{'✓' if cut_ok else '✗ ' + '; '.join(cut_detail)}")
    log("      理由（P41/P46 已验证）：不剪则单独刺激 A 时 B 被链式点着 ⇒ 经 W[R,B] 污染 r。")
    sz = save_W(DROB3, Wn)
    del Wn
    gc.collect()
    Wv = read_W(DROB3)
    rb = dict(nnz=int(Wv.nnz),
              wra=edge_val(Wv, A, R),
              wrb=edge_val(Wv, B, R),
              cuts=[edge_val(Wv, pre, post) for pre, post in CUT_EDGES],
              ctrl=edge_val(Wv, E[10], E[11]))
    del Wv
    rb_ok = (rb["nnz"] == EXPECT_NNZ and rb["wra"] is not None
             and abs(rb["wra"] - W_A_INIT) < 1e-6
             and rb["wrb"] is not None and abs(rb["wrb"] - W_B_INIT) < 1e-6
             and all(v is not None and abs(v) < 1e-12 for v in rb["cuts"])
             and rb["ctrl"] is not None and abs(rb["ctrl"] - CHAIN_W) < 1e-3)
    log(f"    ③ 回读校验：nnz={rb['nnz']:,}（期望 {EXPECT_NNZ:,}）  "
        f"W[R,A]={rb['wra']}  W[R,B]={rb['wrb']}  "
        f"剪后 5 条={rb['cuts']}  对照 W[E11,E10]={rb['ctrl']:+g}  {'✓' if rb_ok else '✗'}")
    log(f"    写盘 {sz / 1e6:.1f} MB；此后每 epoch 只改一侧权重 data 值，nnz 恒 {EXPECT_NNZ:,}")

    # ─────────────────────────────── [C] 加载 / 参数复核 / 空白基线
    log("\n[C] 加载 FlyBrain，fb 回读 + 参数复核 + 空白基线（amp=0）")
    fb = load_fb(DROB3, "接线后")
    fbra = fb_edge(fb, R, A)
    fbrb = fb_edge(fb, R, B)
    fbcut = [fb_edge(fb, post, pre) for pre, post in CUT_EDGES]
    fbctrl = fb_edge(fb, E[11], E[10])
    fb_ok0 = (isinstance(fbra, float) and abs(fbra - W_A_INIT) < 1e-6
              and isinstance(fbrb, float) and abs(fbrb - W_B_INIT) < 1e-6
              and all((v == 0.0 or v is None) for v in fbcut)
              and isinstance(fbctrl, float) and abs(fbctrl - CHAIN_W) < 1e-3)
    log(f"        fb_edge(post=R, pre=A)={fbra}（应 {W_A_INIT:g}）  "
        f"pre=B]={fbrb}（应 {W_B_INIT:g}）  剪后 5 条={fbcut}  "
        f"未剪链边 {fbctrl}（应 +{CHAIN_W:g}）  {'✓' if fb_ok0 else '✗'}")
    fb.gain = GAIN
    blank0 = run_sim(fb, stim_blank, (A, B, R))
    M_DECAY = float(fb.decay)
    M_TONIC = float(fb.tonic)
    W_THR = (1.0 - M_DECAY - M_TONIC) / GAIN
    del fb
    gc.collect()
    log(f"        空白跑 {STEPS} 步：全脑放电 {blank0['total']:,}  A {blank0['counts'][A]}  "
        f"B {blank0['counts'][B]}  R {blank0['counts'][R]}  末电位 {blank0['v'][R]:.6f}  "
        f"耗时 {blank0['secs']:.1f}s")
    log(f"        空白对照 R=0 且全脑静默："
        f"{'✓' if blank0['total'] == 0 and blank0['counts'][R] == 0 else '✗'}")
    param_ok = (abs(M_DECAY - GIVEN_DECAY) < 1e-6
                and abs(M_TONIC - GIVEN_TONIC) < 1e-6
                and abs(W_THR - GIVEN_THR) < 1e-5)
    log(f"        实测 decay={M_DECAY:.6f}（{GIVEN_DECAY}）  tonic={M_TONIC:.4f}"
        f"（{GIVEN_TONIC}）  单路阈 W_THR={W_THR:.6f}（{GIVEN_THR}）  "
        f"与任务书已验证事实一致：{'✓' if param_ok else '✗'}")
    if not param_ok:
        log("    ✗ 参数偏差过大，[D] 预测失效，终止")
        return False

    # ─────────────────────────────── [E] 期望（先写）
    log("\n" + "═" * 104)
    log("[E] 期望（先写，任何组任何档之前）")
    hr("═")
    log("  干净组：w_A→0.243480、w_B→0.136564（复现 P46；新判据 r<R_MIN=10 在干净环境无差异，"
        "记录与 P46 的 w 差值）；amp=0 → A ON / B OFF；")
    log("          amp≥0.05 → B 单发即跨 ⇒ B 首失真档预期 0.05（电压余量 0.001655 ≪ 0.05）")
    log("  噪声组（核心修复）：A 侧新判据 r<10 才上调 ⇒ 噪声 r=4 识破为弱反应 ⇒ 预期 w_A=0.243480")
    log("          穿阈 ⇒ amp=0 A=ON（P53 的 ✗ 变 ✓，判据3 核心）；")
    log("          w_B 判据不变 ⇒ 预期与 P53 同轨 0.124890（余量 0.012674 = 判据4 下限，不回退）；")
    log("          B 首失真档跑前预测：两组同 0.05（下压预算不足到 w_safe(0.05)=0.107352）")
    log("  判 ON = 末窗 t≥220 ≥1 拍；测试刺激全程 320 步（在场判据）；方向：噪声只加 ⇒ OFF→ON")
    log("  20 格 = 2 组 × 5 档 × {A 刺激, B 刺激}；空白 2 组 × 5 档另计（不入 20 格）")

    results = {}        # results[gname] = dict(...)

    # ─────────────────────────────── [G] 两组：复位 → 训练 → 5 档测试
    log("\n" + "═" * 104)
    log("[G] 逐组运行（每组：复位 w_A=0.010/w_B=0.300 → 40 epoch 训练 → 5 档 × {A,B}+空白）")
    hr("═")
    integ_all = True
    for gname, namp, nhz, why in GROUPS:
        log(f"\n  ═══ 组 {gname}  训练噪声 amp={namp:g} hz={nhz:g}  （{why}）")
        # 复位两权重到初值（组1 接线后已是初值，仍写一次保证同一起点且回读）
        v1 = write_edge(A, R, W_A_INIT, EXPECT_NNZ)
        v2 = write_edge(B, R, W_B_INIT, EXPECT_NNZ)
        integ_r = integrity()
        reset_ok = (v1["ok"] and v2["ok"] and integ_r["ok"]
                    and integ_r["wA"] is not None and abs(integ_r["wA"] - W_A_INIT) < 1e-6
                    and integ_r["wB"] is not None and abs(integ_r["wB"] - W_B_INIT) < 1e-6)
        log(f"    复位回读 W[R,A]={v1['got']}  W[R,B]={v2['got']}  nnz={integ_r['nnz']:,}  "
            f"剪边全0={all(v is not None and abs(v) < 1e-12 for v in integ_r['cuts'])}  "
            f"{'✓' if reset_ok else '✗'}")
        integ_all = integ_all and reset_ok

        # 训练
        log(f"\n    [{gname} 训练] 40 epoch 交替（奇=A +η·150 且 r<R_MIN={R_MIN} 才判误差、"
            f"偶=B −η·r 且 r>0 判误差），η={ETA:g}，"
            f"初值 {W_A_INIT:g}/{W_B_INIT:g}，噪声 {namp:g}/{nhz:g}，"
            "逐条对账 + 每次写盘 nnz/回读")
        hist, writes = train(f"{gname}训练", namp, nhz)
        print_curve(hist, f"[W-{gname}] w 曲线（同 η 同初值，训练噪声 {namp:g}/{nhz:g}）")

        # 终值（磁盘回读）
        Wf = read_W(DROB3)
        wAf = float(edge_val(Wf, A, R))
        wBf = float(edge_val(Wf, B, R))
        del Wf
        gc.collect()
        integ = integrity()
        prim, alt, last_err, nerr10 = conv_report(hist)
        t10min, t10max = tail10_range(hist)
        margin_w = W_THR - wBf
        margin_v = 1.0 - v_ss(wBf)
        conv_used = ("主判据（末4 epoch 两类误差消失）" if prim else
                     ("备援判据（末10 epoch 误差 ≤1）" if alt else
                      "两条判据均不满足（如实写明：未收敛/噪声持续制造误差）"))
        log(f"    [{gname} 收敛] 末次误差 ep{last_err}；主判据末4 无误差："
            f"{'✓' if prim else '✗'}；备援末10 误差 {nerr10} 次（≤1）："
            f"{'✓' if alt else '✗'} ⇒ 采用：{conv_used}")
        log(f"    [{gname} 终值] w_A={wAf:.6f}  w_B={wBf:.6f}  "
            f"末10 epoch w 范围 [{t10min:.6f}, {t10max:.6f}]  "
            f"w_B 权重余量 {margin_w:.6f}  电压余量 {margin_v:.6f}"
            f"（干净组 0.001000/0.001655；抗 0.05 单发需 < {w_safe(0.05):.6f}、"
            f"抗 0.1 需 < {w_safe(0.10):.6f}）")
        log(f"    [{gname} 完整性] nnz={integ['nnz']:,}（期望 {EXPECT_NNZ:,}）  "
            f"剪边全0={all(v is not None and abs(v) < 1e-12 for v in integ['cuts'])}  "
            f"对照边={integ['ctrl']}  {'✓' if integ['ok'] else '✗'}")
        integ_all = integ_all and writes and integ["ok"]

        # 误差对账（噪声当老师 / 噪声救报的证据）
        log(f"\n    [{gname} 误差对账]")
        c5g, acct = print_error_audit(gname, hist)

        # 测试：5 档 × {A, B} + 空白
        log("\n" + "─" * 104)
        log(f"    [{gname} 测试] 终值 {wAf:.6f}/{wBf:.6f} × 5 档 amp ∈ {{0, 0.05, 0.1, 0.15, 0.2}}"
            " × {A 刺激, B 刺激} + 每档空白")
        recs, fb_ok = run_group_test(gname, wAf, wBf)
        integ_all = integ_all and fb_ok
        integ_all = integ_all and all(
            rec[s]["nnz_ok"] for rec in recs for s in ("A", "B")) and all(
            rec["blank"]["nnz_ok"] for rec in recs)

        results[gname] = dict(wA=wAf, wB=wBf, hist=hist, recs=recs,
                              writes=writes, fb_ok=fb_ok, integ=integ,
                              c5=c5g, acct=acct, conv_prim=prim, conv_alt=alt,
                              conv_used=conv_used, last_err=last_err,
                              nerr10=nerr10, tail10=(t10min, t10max),
                              margin_w=margin_w, margin_v=margin_v,
                              reset_ok=reset_ok)

    # ══════════════════════════ [H] 汇总表
    log("\n" + "═" * 104)
    log("[H1] 20 格判定表（2 组 × 5 档 × {A 刺激, B 刺激}；空白单列不计格）")
    hr("═")
    log(f"  {'组':<6s}{'档':>3s}{'amp':>6s}   {'A 判/D总/末电位':>22s}"
        f"{'B 判/D总/末电位':>22s}{'空白 全脑/R/判':>18s}")
    n_cells = 0
    for gname, _, _, _ in GROUPS:
        for li, rec in enumerate(results[gname]["recs"], 1):
            ca = rec["A"]
            cb = rec["B"]
            b = rec["blank"]
            n_cells += 2
            log(f"  {gname:<6s}{li:>3d}{rec['amp']:>6.2f}   "
                f"{('ON' if ca['on'] else 'OFF'):>4s}/{ca['r_cnt']:>3d}/{ca['v']:>13.6f}  "
                f"{('ON' if cb['on'] else 'OFF'):>4s}/{cb['r_cnt']:>3d}/{cb['v']:>13.6f}  "
                f"{b['total']:>8d}/{b['r_cnt']:>3d}/{'点' if b['lit'] else '静'}")
    log("")
    log("  判读口径：判 = 末窗 t≥220 ≥1 拍 ⇒ ON；D总 = R 全程放电数；末电位 = t=319 的 v[R]。")
    log("            期望：A 恒 ON、B 恒 OFF（amp=0 判别成立；amp>0 失真 = OFF→ON）。")

    log("\n" + "═" * 104)
    log("[H2] 逐组逐档明细（期望 vs 实测；✗ = 与期望不符）")
    hr("═")
    for gname, _, _, _ in GROUPS:
        wr = results[gname]
        log(f"  {gname}  w_A={wr['wA']:.6f} w_B={wr['wB']:.6f}  "
            f"权重余量 {wr['margin_w']:.6f} 电压余量 {wr['margin_v']:.6f}  "
            f"收敛：{wr['conv_used']}")
        for li, rec in enumerate(wr["recs"], 1):
            a = rec["A"]
            b = rec["B"]
            log(f"    amp={rec['amp']:<5g} A={'ON' if a['on'] else 'OFF'}"
                f"{'✓' if a['on'] else '✗'}（期望 ON，R总 {a['r_cnt']:>3d} 末窗 {a['r_late']:>3d}）  "
                f"B={'ON' if b['on'] else 'OFF'}"
                f"{'✓' if not b['on'] else '✗'}（期望 OFF，R总 {b['r_cnt']:>3d} 末窗 {b['r_late']:>3d}）"
                f"   空白 {'点着' if rec['blank']['lit'] else '静默'}"
                f"（全脑 {rec['blank']['total']}, R {rec['blank']['r_cnt']}）")

    # 首失真档（核心）
    log("\n" + "═" * 104)
    log("[H3] B 测试首失真档对比（核心产出）")
    hr("═")
    fd_all = {}
    for gname, _, _, _ in GROUPS:
        recs = results[gname]["recs"]
        fd = b_first_distortion(recs)
        fd_all[gname] = fd
        if fd is None:
            log(f"  {gname}：5 档内 B 测试恒 OFF ⇒ B 首失真档 > 0.2（未测出）")
        else:
            log(f"  {gname}：B 测试首失真档 amp={fd:g}"
                f"（首个 B=ON 的档；amp=0 基线 B={'ON' if recs[0]['B']['on'] else 'OFF'}）")
        fa = a_first_distortion(recs)
        a0 = recs[0]["A"]["on"]
        log(f"    附：A 测试 amp=0 = {'ON' if a0 else 'OFF'}（期望 ON）；"
            f"相对本组 amp=0 的 A 变化档 = "
            f"{('amp=' + format(fa, 'g')) if fa is not None else '5 档内无变化'}")
    fd_c, fd_n = fd_all["干净组"], fd_all["噪声组"]
    if fd_c is not None and fd_n is not None:
        rel = ("噪声组更稳" if fd_n > fd_c else
               ("同档" if fd_n == fd_c else "噪声组未更稳（反常，如实报）"))
        log(f"  对比：干净组 {fd_c:g} vs 噪声组 {fd_n:g} ⇒ {rel}")
    elif fd_n is None and fd_c is not None:
        log(f"  对比：干净组 {fd_c:g} vs 噪声组 5 档内不失真 ⇒ 噪声组更稳")
    elif fd_c is None and fd_n is not None:
        log(f"  对比：干净组 5 档内不失真 vs 噪声组 {fd_n:g} ⇒ 干净组更稳（反常，如实报）")
    else:
        log("  对比：两组 5 档内 B 均不失真 ⇒ 同稳（未测出上限）")

    # ══════════════════════════ [J] 判据
    log("\n" + "═" * 104)
    log("[J] 判据")
    hr("═")

    # 判据1：[D] 解析先行（SIM=0）+ R_MIN 区间解析
    c1 = (SIM_AT_D == 0)
    log(f"  判据1【[D] R_MIN 区间解析先行】[D] 写入时仿真计数 SIM = {SIM_AT_D}"
        f"（=0 ⇒ 位于日志首部、任何 load_fb/仿真之前）：{'✓' if c1 else '✗'}")
    log("           R_MIN 区间（[D] 已写）：(4, 15] —— 下界 = 噪声单试次典型 r 4"
        "（P53 同 seed 19 连实测；解析 150/(5+42)≈3）；上界 = 正常信号最小 r 15"
        "（r_model(0.243480)，测试口径 32）；取 R_MIN=10（噪声 +6、信号 −5 双侧余量）")
    log("           w_B 余量解析：0.136564 离阈 0.001000（电压 0.001655）vs 单发推量 0.1"
        "（缺口 ≈0.0983、60× 不足）；w_safe(0.05)=0.107352、w_safe(0.1)=0.077140（[D] 已写）")

    # 判据2：干净组复现 P46（新判据在干净环境应无差异，记录与 P46 的 w 差值）
    wc = results["干净组"]
    devA = abs(wc["wA"] - GIVEN_WA)
    devB = abs(wc["wB"] - GIVEN_WB)
    a0c = wc["recs"][0]["A"]["on"]
    b0c = wc["recs"][0]["B"]["on"]
    c2 = (devA < 1e-4 and devB < 1e-4 and a0c and (not b0c))
    log(f"  判据2【干净组复现 P46】w_A={wc['wA']:.6f}（期望 {GIVEN_WA:.6f}，|Δ|={devA:.2e}"
        f"——与 P46 差异记录）  "
        f"w_B={wc['wB']:.6f}（期望 {GIVEN_WB:.6f}，|Δ|={devB:.2e}，容差 1e-4）  "
        f"amp=0 A={'ON' if a0c else 'OFF'} B={'ON' if b0c else 'OFF'}"
        f"：{'✓' if c2 else '✗'}  ⇒ 接线/规则/η 无错 + 新判据干净环境无差异的证据")

    # 判据3：噪声组 amp=0 判别（核心修复：P53 的 ✗ 变 ✓）
    wn = results["噪声组"]
    lower_b = wn["wB"] < GIVEN_WB - 1e-9
    a0n = wn["recs"][0]["A"]["on"]
    b0n = wn["recs"][0]["B"]["on"]
    a_fixed = a0n and (wn["wA"] >= GIVEN_THR)
    c3 = a_fixed and (not b0n)
    log("  判据3【核心修复：噪声组 amp=0 A=ON 且 B=OFF】（P53 此处 A=OFF ✗）")
    log(f"           w_A={wn['wA']:.6f}（预期 {GIVEN_WA:.6f}，跨阈 {W_THR:.6f}："
        f"{'✓' if wn['wA'] >= W_THR else '✗'}"
        f"{'，P53 冻结 0.126740 已解除' if wn['wA'] > 0.126740 + 1e-6 else ''}）  "
        f"amp=0 A={'ON' if a0n else 'OFF'}（应 ON）{'✓' if a0n else '✗'}  "
        f"B={'ON' if b0n else 'OFF'}（应 OFF）{'✓' if not b0n else '✗'}  ⇒ {'✓' if c3 else '✗'}")
    if not a0n:
        a_rs = [wn["hist"][e]["r"] for e in range(1, MAX_EPOCH + 1)
                if wn["hist"][e]["trial"] == "A"]
        log(f"           A 侧仍失败 ⇒ A 试次 r 分布（可分性核查）：{a_rs}")
        n_ge = sum(1 for x in a_rs if x >= R_MIN)
        if n_ge:
            log(f"           分层：噪声把 r 推到 ≥R_MIN={R_MIN} 的试次 {n_ge} 个"
                "（若模型 r<R_MIN 而实测 ≥R_MIN ⇒ R_MIN 区间不存在、可分性失败——如实报告的边界）")
        else:
            log("           分层：噪声 r 均 <R_MIN，A 侧失败另有机制（逐条见 [误差对账]/w 曲线，如实报）")

    # 判据4：w_B 余量 ≥ P53 的 0.012674（B 侧不回退）
    c4b = wn["margin_w"] >= 0.012674 - 1e-6
    log(f"  判据4【B 侧不回退：w_B 余量 ≥ P53 的 0.012674】")
    log(f"           噪声组 w_B={wn['wB']:.6f}  权重余量 {wn['margin_w']:.6f}（≥0.012674："
        f"{'✓' if c4b else '✗'}）  电压余量 {wn['margin_v']:.6f}"
        f"（P53 实测 0.020975；vs 干净组 {wc['margin_w']:.6f}/{wc['margin_v']:.6f}）  "
        f"w_B < {GIVEN_WB:.6f}（P46）：{'✓' if lower_b else '✗'}")

    # 判据5：20 格 + 10 空白完整 + 首失真档对比
    c4_cells = (n_cells == 2 * 5 * 2)
    n_blank = sum(1 for g, _, _, _ in GROUPS for rec in results[g]["recs"]
                  if rec["blank"] is not None)
    log(f"  判据5【测试表完整 + B 首失真档对比】2 组 × 5 档 × 2 刺激 = 20 格，实测 {n_cells} 格；"
        f"空白 {n_blank}/10：{'✓' if c4_cells and n_blank == 10 else '✗'}")
    log(f"           B 测试首失真档：干净组 "
        f"{('amp=' + format(fd_c, 'g')) if fd_c is not None else '无（>0.2）'}   "
        f"噪声组 {('amp=' + format(fd_n, 'g')) if fd_n is not None else '无（>0.2）'}")
    if fd_c is not None and fd_n is not None:
        if fd_n > fd_c:
            core_ok = True
            log(f"           对比【噪声组 B 首失真 ≥ 干净组】：✓（{fd_n:g} > {fd_c:g}，噪声组更稳"
                "——下压预算翻档成功）")
        elif fd_n == fd_c:
            core_ok = False
            log(f"           对比【噪声组 B 首失真 ≥ 干净组】：✗（同为 {fd_c:g}——"
                "w_B 虽更低但下压预算不足，未翻档；[D] 跑前预测命中）")
        else:
            core_ok = False
            log(f"           对比【噪声组 B 首失真 ≥ 干净组】：✗（噪声组 {fd_n:g} < 干净组 {fd_c:g}，反常如实报）")
    elif fd_n is None:
        core_ok = True
        log("           对比【噪声组 B 首失真 ≥ 干净组】：✓（噪声组 5 档内不失真）")
    else:
        core_ok = False
        log("           对比【噪声组 B 首失真 ≥ 干净组】：✗（干净组反而不失真，反常如实报）")
    c5_cells = c4_cells and n_blank == 10

    # 判据6：误差对账 + nnz 恒定 + 空白
    log("  判据6【误差对账·nnz 恒定·空白对照】（逐条见各组 [误差对账] 段）")
    c6_all = True
    for gname, _, _, _ in GROUPS:
        a = results[gname]["acct"]
        ok = results[gname]["c5"]
        c6_all = c6_all and ok
        log(f"           {gname}：A 漏报 {a['n_aerr']} ⇔ 上调 {a['n_incA']}  "
            f"B 误报 {a['n_berr']} ⇔ 下调 {a['n_decB']}  "
            f"其中噪声引起误报 {a['n_noise']} 条、权重误报 {a['n_weight']} 条、"
            f"噪声救报 {a['n_rescue']} 条、异常 {a['n_anom']} 条  ⇒ {'✓' if ok else '✗'}")
    blank0_ok = (blank0["total"] == 0 and blank0["counts"][R] == 0)
    b_amp0 = {g: (results[g]["recs"][0]["blank"]["total"] == 0
                  and results[g]["recs"][0]["blank"]["r_cnt"] == 0)
              for g, _, _, _ in GROUPS}
    c6 = c6_all and integ_all and blank0_ok and all(b_amp0.values())
    log(f"           nnz 恒 {EXPECT_NNZ:,}/回读/剪边全过：{'✓' if integ_all else '✗'}   "
        f"空白 amp=0（[C] 基线）全脑 {blank0['total']:,} R {blank0['counts'][R]}："
        f"{'✓' if blank0_ok else '✗'}   "
        + "  ".join(f"{g} 测试空白 amp=0 全脑 {results[g]['recs'][0]['blank']['total']}"
                    f"/R {results[g]['recs'][0]['blank']['r_cnt']}"
                    f"：{'✓' if b_amp0[g] else '✗'}" for g, _, _, _ in GROUPS)
        + f"  ⇒ {'✓' if c6 else '✗'}")

    c4 = c5_cells

    # ══════════════════════════ [K] 判定
    log("\n" + "═" * 104)
    log("[K] 判定")
    hr("═")
    log(f"    判据1 [D] R_MIN 区间解析先行（SIM=0，区间 (4,15] 取 10）：{'✓' if c1 else '✗'}")
    log(f"    判据2 干净组复现 P46（{wc['wA']:.6f}/{wc['wB']:.6f}，|Δ|={devA:.1e}/{devB:.1e}，"
        f"A ON/B OFF）：{'✓' if c2 else '✗'}")
    log(f"    判据3 核心修复：噪声组 amp=0 A=ON 且 B=OFF"
        f"（{wn['wA']:.6f}/{wn['wB']:.6f}，A {'ON' if a0n else 'OFF'}/B "
        f"{'ON' if b0n else 'OFF'}，P53 此处 A=OFF）：{'✓' if c3 else '✗'}")
    log(f"    判据4 B 侧不回退：噪声组 w_B 余量 {wn['margin_w']:.6f} ≥ 0.012674："
        f"{'✓' if c4b else '✗'}")
    log(f"    判据5 20 格+10 空白完整：{'✓' if c4 else '✗'}   "
        f"对比（B 首失真 噪声组 ≥ 干净组）：{'✓' if core_ok else '✗'}（信息项，如实报）")
    log(f"    判据6 误差对账/nnz/空白：{'✓' if c6 else '✗'}")
    log("")
    # w_B 余量对比（直接回答）
    log("    ── w_B 余量对比（任务书核心问）")
    log(f"      干净组 w_B={wc['wB']:.6f}：权重余量 {wc['margin_w']:.6f}、"
        f"电压余量 {wc['margin_v']:.6f}（单发 0.05 即跨）")
    log(f"      噪声组 w_B={wn['wB']:.6f}：权重余量 {wn['margin_w']:.6f}、"
        f"电压余量 {wn['margin_v']:.6f}（放大 {wn['margin_v'] / wc['margin_v']:.1f}×；"
        f"抗 0.05 单发需 {w_safe(0.05):.6f}，差 {wn['wB'] - w_safe(0.05):.6f}）")
    log(f"      ⇒ w_B 显著更低：{'是' if lower_b else '否'}"
        f"（{wn['wB']:.6f} {'<' if lower_b else '≥'} {GIVEN_WB:.6f}）")
    # A 侧修复成没成
    log("")
    b_side = lower_b and (not b0n) and c4b
    a_side = a_fixed
    if b_side and a_side and core_ok:
        verdict = "成——A 侧修复（r<R_MIN 识破噪声假成功、w_A 穿阈、amp=0 A=ON）+ B 侧不回退 + B 首失真翻档"
    elif b_side and a_side:
        verdict = ("A 侧修复成、B 侧不回退（判据3/4 过），但 B 首失真未翻档（同 0.05，"
                   "下压预算不足——[D] 跑前预测命中，信息项如实报）")
    elif a_side and not b_side:
        verdict = "A 侧修复成（amp=0 A=ON），但 B 侧回退（w_B 余量 <0.012674 或 B 非 OFF）——如实报"
    elif (not a_side) and b_side:
        verdict = ("A 侧仍失败——B 侧不回退成立；A 试次 r 分布见判据3 分层段"
                   "（若噪声 r≥10 ⇒ R_MIN 区间不存在、可分性失败为边界；否则如实报其他机制）")
    else:
        verdict = "A 侧与 B 侧均未达成——如实报"
    log(f"    ⇒ A 侧判据修复成没成：{verdict}")
    log(f"    ⇒ B 测试首失真档：干净组 {fd_c if fd_c is not None else '无'} / "
        f"噪声组 {fd_n if fd_n is not None else '无'}"
        f"（信息项：噪声组 ≥ 干净组 ⇒ {'达成' if core_ok else '未达成'}）")
    all_ok = c1 and c2 and c3 and c4b and c4 and c6
    log(f"    ⇒ P55 {'判据 1-6 全过' if all_ok else '有未通过项（如实报，不调参、不反复 edit）'}")
    if not all_ok:
        log("    未通过项分层见上方 [J] 逐条与 w 曲线 [W-噪声组]、误差对账段")
    log("")
    log(f"输出：{LOG_PATH}")
    log("数据：data/fly-data-robust3/（本次唯一新建目录；其他 data 目录未碰）")
    hr("═")
    return all_ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    try:
        main()
    except Exception:                                           # noqa: BLE001
        log(traceback.format_exc())
        raise
    sys.exit(0)
