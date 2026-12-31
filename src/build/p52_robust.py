#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P52 噪声中训练学出抗噪权重（对照组：干净训练复现 P48）。

核心问题：P48 误差驱动学出的 w=0.134 贴窗口上沿（单路 v_ss=0.994103、余量 0.005897），
P50 实测该解 amp=0.05 首失真（比手工 0.103 早一档）⇒「刚好满足约束」的解最脆。

假设（训练前写进 [D]）：把同一误差驱动训练放进 amp=0.1 噪声里跑——单输入试次若被噪声
推得误报（r>0），照样按 −η·r 下调 ⇒ 均衡点从「贴上沿」下移到「单输入能扛住 0.1 噪声」
的位置（余量 ≥ 噪声单发推量 0.1）⇒ 学出来的权重天然抗噪。

结构（完全沿用 P48/P50，已验证）：
  D = #70608（P48 KCab 选点终值）  X = E5  Y = E10  剪 E5→E6…E9→E10 五条 data→0
  w0 = 0.300（对称）  η = 0.002  交替 40 试次（奇=单 X/Y、偶=双；刺激 150 步跑 320 步）
  判 ON = 末窗 t≥220 ≥1 拍；测试刺激全程 320 步（输入在场判据）。

组（唯一差别 = fb.noise_amp / fb.noise_hz）：
  干净组 0/0（预期逐位复现 P48 终值 0.134000）      噪声组 0.1/1.2（本实验核心）

测试：2 组 × 3 档 amp ∈ {0, 0.05, 0.1}（hz：amp=0 → 0，否则 1.2）× 4 组真值 = 24 格
      + 每档空白对照（不计入 24 格）。
收敛判据：主「连续 4 试次两类误差消失」；备援「连续 10 试次误差 ≤1」（噪声下如实写明用哪条）。

噪声（P39/P42 口径，读 brain.py step() 确认）：每拍每神经元以 p = hz*dt（dt=0.020）得
+amp（在 v ← v*decay + 输入 + tonic 之后、判 v ≥ 1 之前叠加）⇒ 单发恰加 +amp；
reset(seed=11) ⇒ 每试次噪声流相同 ⇒ 训练轨迹给定权重下是确定的。

只碰 data/fly-data-robust/（从 fly-data-depth20 复制）；不改其他 data 目录、不改 docs。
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")          # 原件（只读）
DROB = os.path.join(ROOT, "data", "fly-data-robust")          # 本次唯一新建/写的数据目录
LOG_PATH = os.path.join(ROOT, "results", "p52_robust.log")

STEPS = 320
TRAIN_STIM = 150              # 训练刺激窗（前 150 步）
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220（在场判据，P48/P50 同口径）
ETA = 2e-3                    # 学习率（P48 用值，不调）
W0 = 0.300                    # 两组同一初值（P48 起点1）
BASE_NNZ = 25582997
EXPECT_NNZ = BASE_NNZ + 2     # 新增 W[D,X]、W[D,Y]
CELL_TYPE = "KCab"
CHAIN_W = 30.0
MAX_TRIAL = 40                # 20 单 + 20 双交替（P48 同）
TRACE_N = 30

# 任务书已验证事实（[D] 用；[C] 段用 FlyBrain 实测复核）
GIVEN_DECAY = 0.818731
GIVEN_TONIC = 0.14
GIVEN_THR_S = 0.137564        # 单路连续跨阈
GIVEN_THR_D = 0.068782        # 双路对称每路阈（= 单路阈 / 2）
GIVEN_W_LEARN = 0.134         # P48 干净训练终值（P50 用值）

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

X = E[5]                      # 输入 X = E5
Y = E[10]                     # 输入 Y = E10
D = 70608                     # AND 读出节点（P48 选点终值）
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # (pre, post)，data→0

# 真值表：(标签, 在场输入, 期望 D)
TRUTH = [("ON,ON", ("X", "Y"), True),
         ("ON,OFF", ("X",), False),
         ("OFF,ON", ("Y",), False),
         ("OFF,OFF", (), False)]

# 测试噪声 3 档（任务书指定）：(amp, hz)
TEST_LEVELS = [(0.00, 0.0), (0.05, 1.2), (0.10, 1.2)]

# 两组（唯一差别 = 训练时 fb.noise_amp/noise_hz）
GROUPS = [("干净组", 0.0, 0.0, "复现 P48：无噪声，预期 w→0.134000"),
          ("噪声组", 0.1, 1.2, "唯一差别：fb.noise_amp=0.1, noise_hz=1.2（噪声当老师）")]

M_DECAY = GIVEN_DECAY
M_TONIC = GIVEN_TONIC
W_THR = None                  # 实测单路阈 (1-decay-tonic)/gain
W_THR_D = None                # 实测双路对称每路阈 = W_THR/2

SIM_N = 0                     # run_sim 调用计数（[D] 写入时必须为 0）
SIM_AT_D = -1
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
    """edges: [(pre, post, w)]；只增结构，用于新建 W[D,X]、W[D,Y]。"""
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
    W = read_W(DROB)
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        del W
        return dict(ok=False, nnz_ok=False, val_ok=False, err="边不存在",
                    nnz=None, got=None)
    k = s + int(hit[0])
    W.data[k] = value
    nnz_mod = int(W.nnz)
    save_W(DROB, W)
    del W
    gc.collect()
    W2 = read_W(DROB)
    got = edge_val(W2, pre, post)
    nnz_rb = int(W2.nnz)
    del W2
    nnz_ok = (nnz_mod == expect_nnz and nnz_rb == expect_nnz)
    val_ok = got is not None and abs(float(got) - float(value)) < 1e-6
    return dict(ok=nnz_ok and val_ok, nnz_ok=nnz_ok, val_ok=val_ok,
                err=None, nnz=nnz_rb, got=got)


def integrity():
    """终态完整性：nnz、两权重、剪边全 0、对照链边 +30。"""
    W = read_W(DROB)
    d = dict(nnz=int(W.nnz),
             wX=edge_val(W, X, D),
             wY=edge_val(W, Y, D),
             cuts=[edge_val(W, pre, post) for pre, post in CUT_EDGES],
             ctrl=edge_val(W, E[10], E[11]))
    del W
    gc.collect()
    d["ok"] = (d["nnz"] == EXPECT_NNZ
               and d["wX"] is not None and d["wY"] is not None
               and all(v is not None and abs(v) < 1e-12 for v in d["cuts"])
               and d["ctrl"] is not None and abs(d["ctrl"] - CHAIN_W) < 1e-3)
    return d


def add_is_missing(W, pre, post):
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    return len(np.where(W.indices[s:e] == pre)[0]) == 0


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
    噪声由 fb.step() 内部产生（noise_amp/noise_hz 在调用前设好）；reset(seed=11) ⇒ 噪声流固定。"""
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


# ── 刺激函数（训练用，前 TRAIN_STIM 步）
def stim_single(side):
    nodes = [X] if side == "X" else [Y]

    def f(t):
        return nodes if t < TRAIN_STIM else None
    return f


def stim_dual(t):
    if t < TRAIN_STIM:
        return [X, Y]
    return None


def stim_fn_for(nodes):
    """测试用：刺激全程 STEPS 步（输入在场判据）。"""
    def f(t, _n=nodes):
        return _n if _n else None
    return f


# ────────────────────────────────────────────────────────── r(w) 解析模型
def r_model(w, steps=TRAIN_STIM):
    """连续源权重和为 w 时 D 的放电数（解析，P48 同款）：
    v_ss = (gain·w+tonic)/(1-decay)；v_ss ≤ 1 ⇒ r=0；否则 T=ceil(ln(1-1/v_ss)/ln(decay))，r=steps//T。"""
    v_ss = (GAIN * w + M_TONIC) / (1.0 - M_DECAY)
    if v_ss <= 1.0:
        return 0
    T = int(math.ceil(math.log(1.0 - 1.0 / v_ss) / math.log(M_DECAY)))
    if T < 1:
        T = 1
    return steps // T


def v_ss(w):
    return (GAIN * w + M_TONIC) / (1.0 - M_DECAY)


def pred_table(wX, wY):
    return [("ON,ON", r_model(wX + wY, STEPS) > 0),
            ("ON,OFF", r_model(wX, STEPS) > 0),
            ("OFF,ON", r_model(wY, STEPS) > 0),
            ("OFF,OFF", False)]


def predict_run(w0, eta=ETA):
    """误差驱动规则的解析递推（纯算术，不跑网络）：40 试次轨迹（干净组预测）。"""
    wX = wY = float(w0)
    rows = []
    for k in range(1, MAX_TRIAL + 1):
        wX0, wY0 = wX, wY
        if k % 2 == 1:
            side = "X" if ((k - 1) // 2) % 2 == 0 else "Y"
            kind = "单" + side
            w = wX0 if side == "X" else wY0
            r = r_model(w)
            err = r > 0
            if err:
                if side == "X":
                    wX -= eta * r
                else:
                    wY -= eta * r
        else:
            kind = "双"
            r = r_model(wX0 + wY0)
            err = r == 0
            if err:
                wX += eta * TRAIN_STIM
                wY += eta * TRAIN_STIM
        rows.append(dict(k=k, kind=kind, r=r, err=err,
                         wX0=wX0, wX1=wX, wY0=wY0, wY1=wY))
    return rows


def classify(kind, err, model):
    """误差分类：噪声当老师 / 权重自身 / 噪声救报 / 异常。"""
    if kind[0] == "单":
        if not err:
            return "异常(模型报好实测无)" if model > 0 else "无误差"
        return "噪声误报" if model == 0 else "权重误报"
    # 双输入
    if not err:
        return "噪声救报" if model == 0 else "无误差"
    return "权重漏报" if model == 0 else "异常漏报(模型报好)"


# ────────────────────────────────────────────────────────── 训练
def train(tag, wX, wY, namp, nhz):
    """交替 40 试次（奇=单 X/Y、偶=双），噪声 namp/nhz 在每次 load 后设置。
    返回 (hist, writes_ok)。"""
    hist = []
    writes_ok = True
    for k in range(1, MAX_TRIAL + 1):
        wX0, wY0 = wX, wY
        if k % 2 == 1:
            side = "X" if ((k - 1) // 2) % 2 == 0 else "Y"
            kind = "单" + side
            fb = load_fb(DROB, f"{tag} tr{k:02d}")
            fb.noise_amp = float(namp)
            fb.noise_hz = float(nhz)
            r = run_sim(fb, stim_single(side), (X, Y, D))
            del fb
            gc.collect()
            rc = int(r["counts"][D])
            err = rc > 0                       # 期望 OFF 却放了 = 误报误差
            if err:                            # 误差驱动：被刺激侧缩
                if side == "X":
                    wX = wX - ETA * rc
                else:
                    wY = wY - ETA * rc
            model = r_model(wX0 if side == "X" else wY0)
            changed = [side] if err else []
        else:
            kind = "双"
            fb = load_fb(DROB, f"{tag} tr{k:02d}")
            fb.noise_amp = float(namp)
            fb.noise_hz = float(nhz)
            r = run_sim(fb, stim_dual, (X, Y, D))
            del fb
            gc.collect()
            rc = int(r["counts"][D])
            err = rc == 0                      # 期望 ON 却没放 = 漏报误差
            if err:                            # 误差驱动：两路同幅长
                wX = wX + ETA * TRAIN_STIM
                wY = wY + ETA * TRAIN_STIM
            model = r_model(wX0 + wY0)
            changed = ["X", "Y"] if err else []
        cls = classify(kind, err, model)
        # 写盘（只改 data；每次写盘 nnz 自检 + 回读校验）
        vres = []
        if "X" in changed:
            vres.append(write_edge(X, D, wX, EXPECT_NNZ))
        if "Y" in changed:
            vres.append(write_edge(Y, D, wY, EXPECT_NNZ))
        ok_trial = all(v["ok"] for v in vres) if vres else True
        writes_ok = writes_ok and ok_trial
        nnz_now = vres[-1]["nnz"] if vres else None
        rb_now = vres[-1]["got"] if vres else None
        nnz_ok = vres[-1]["nnz_ok"] if vres else True
        val_ok = vres[-1]["val_ok"] if vres else True
        if kind[0] == "单":
            if err and side == "X":
                upd = (f"w_X {wX0:.6f} → {wX:.6f}（-η·r={-ETA * rc:+.6f}，误差）  "
                       f"w_Y {wY0:.6f} 不动")
            elif err:
                upd = (f"w_Y {wY0:.6f} → {wY:.6f}（-η·r={-ETA * rc:+.6f}，误差）  "
                       f"w_X {wX0:.6f} 不动")
            else:
                upd = f"w_X {wX0:.6f}、w_Y {wY0:.6f} 无误差不动"
        else:
            if err:
                upd = (f"w_X {wX0:.6f} → {wX:.6f}、w_Y {wY0:.6f} → {wY:.6f}"
                       f"（各 +η·150={ETA * TRAIN_STIM:+.6f}，误差）")
            else:
                upd = f"w_X {wX0:.6f}、w_Y {wY0:.6f} 无误差不动"
        wr = (f"  写盘{len(vres)}次 nnz={nnz_now:,} {'✓' if nnz_ok else '✗'}  "
              f"回读 {fmt_w(rb_now)} {'✓' if val_ok else '✗'}") if vres else "  未写盘（无误差）"
        log(f"     tr{k:02d} [{kind}试次] r={rc:<3d} 模型r={model:<3d} "
            f"误差={'是' if err else '否'} [{cls}]  {upd}{wr}  "
            f"X={r['counts'][X]:<4d} Y={r['counts'][Y]:<4d}  "
            f"噪声 {namp:g}/{nhz:g}  ({r['secs']:.1f}s)")
        hist.append(dict(k=k, kind=kind, r=rc, model=model, err=err, cls=cls,
                         wX0=wX0, wX1=wX, wY0=wY0, wY1=wY,
                         nwrite=len(vres), ok=ok_trial,
                         xc=r["counts"][X], yc=r["counts"][Y], secs=r["secs"]))
    return hist, writes_ok


def acct_ok(h):
    """逐条对账：权重变化 ⇔ 误差，且量值精确（−η·r / +η·150）、交叉不动。"""
    dX = h["wX1"] - h["wX0"]
    dY = h["wY1"] - h["wY0"]
    if h["kind"][0] == "单":
        side = h["kind"][1]
        if h["err"]:
            want = ETA * h["r"]
            if side == "X":
                return abs(dX + want) < 1e-12 and abs(dY) < 1e-15
            return abs(dY + want) < 1e-12 and abs(dX) < 1e-15
        return abs(dX) < 1e-15 and abs(dY) < 1e-15
    if h["err"]:
        want = ETA * TRAIN_STIM
        return abs(dX - want) < 1e-12 and abs(dY - want) < 1e-12
    return abs(dX) < 1e-15 and abs(dY) < 1e-15


def conv_report(hist):
    """收敛判据：主 = 末4 试次两类误差消失；备援 = 末10 试次误差次数 ≤1。"""
    tail4 = hist[-4:]
    prim = not any(h["err"] for h in tail4)
    tail10 = hist[-10:]
    nerr10 = sum(1 for h in tail10 if h["err"])
    alt = nerr10 <= 1
    last_err = max((h["k"] for h in hist if h["err"]), default=0)
    return prim, alt, last_err, nerr10


def tail10_range(hist):
    ws = [h["wX1"] for h in hist[-10:]] + [h["wY1"] for h in hist[-10:]]
    return min(ws), max(ws)


# ────────────────────────────────────────────────────────── 真值表测试（组 × 档）
def run_group_test(gname, wX, wY):
    """一组终值 × 3 档噪声 × (4 真值 + 空白)。fb 只加载一次，档间只改 noise 参数。"""
    fb = load_fb(DROB, gname)
    fbx = fb_edge(fb, D, X)
    fby = fb_edge(fb, D, Y)
    fb_ok = (isinstance(fbx, float) and abs(fbx - wX) < 1e-6
             and isinstance(fby, float) and abs(fby - wY) < 1e-6)
    log(f"        fb 回读 W[D,X]={fbx} W[D,Y]={fby}（应 {wX:.6f}/{wY:.6f}）  "
        f"{'✓' if fb_ok else '✗'}")
    recs = []
    for li, (amp, hz) in enumerate(TEST_LEVELS, 1):
        fb.noise_amp = float(amp)
        fb.noise_hz = float(hz)
        log(f"\n  ── {gname} 档#{li} amp={amp:g} hz={hz:g} p={hz * 0.020:.4f}/拍")
        rec = dict(amp=amp, hz=hz, truth=[], blank=None)
        for name, present, exp in TRUTH:
            nodes = []
            if "X" in present:
                nodes.append(X)
            if "Y" in present:
                nodes.append(Y)
            r = run_sim(fb, stim_fn_for(nodes), (X, Y, D))
            late_D = sum(1 for t in range(LATE_T, STEPS) if D in r["per"][t])
            on = late_D >= 1
            late_X = sum(1 for t in range(LATE_T, STEPS) if X in r["per"][t])
            late_Y = sum(1 for t in range(LATE_T, STEPS) if Y in r["per"][t])
            nnz = int(fb.weights.size)
            nnz_ok = (nnz == EXPECT_NNZ)
            log(f"     {name:<8s} 期望 {'ON' if exp else 'OFF'}  "
                f"→ {'ON' if on else 'OFF'} {'✓' if on == exp else '✗'}   "
                f"D 总 {r['counts'][D]:>3d}  末窗 {late_D:>3d}/100  "
                f"末电位 {r['v'][D]:.6f}  首放 {str(r['first'].get(D, '—')):>4s}")
            log(f"        X 末窗 {late_X:>3d}/100  Y 末窗 {late_Y:>3d}/100   "
                f"全脑 {r['total']:,}   nnz {nnz:,} {'✓' if nnz_ok else '✗'}   "
                f"耗时 {r['secs']:.1f}s")
            log(f"        D 时刻 {compress_ranges(r['times'][D])}")
            log(f"        尾30 t={STEPS - 30}..{STEPS - 1}")
            log("          X " + bits(r["per"], X, STEPS - 30, STEPS))
            log("          D " + bits(r["per"], D, STEPS - 30, STEPS))
            rec["truth"].append(dict(name=name, exp=exp, on=on, ok=(on == exp),
                                     d_cnt=r["counts"][D], d_late=late_D,
                                     v=r["v"][D], total=r["total"],
                                     x_late=late_X, y_late=late_Y,
                                     nnz_ok=nnz_ok, times=list(r["times"][D])))
        # 空白对照（不计入 24 格）
        r = run_sim(fb, stim_fn_for([]), (X, Y, D))
        late_D = sum(1 for t in range(LATE_T, STEPS) if D in r["per"][t])
        nnz = int(fb.weights.size)
        nnz_ok = (nnz == EXPECT_NNZ)
        lit = (r["total"] > 0)
        rec["blank"] = dict(on=(late_D >= 1), d_cnt=r["counts"][D], d_late=late_D,
                            v=r["v"][D], total=r["total"], lit=lit, nnz_ok=nnz_ok,
                            times=list(r["times"][D]))
        log(f"     空白     全脑 {r['total']:,}  D 总 {r['counts'][D]}  末窗 {late_D}/100  "
            f"末电位 {r['v'][D]:.6f}  → {'点着' if lit else '静默'}  "
            f"nnz {nnz:,} {'✓' if nnz_ok else '✗'}   耗时 {r['secs']:.1f}s")
        log(f"        D 时刻 {compress_ranges(r['times'][D])}")
        recs.append(rec)
    del fb
    gc.collect()
    return recs, fb_ok


def first_distortion(recs):
    """本组首失真档：(a) 与本组 amp=0 判定向量不一致的最小档；(b) 与期望不符的最小档。"""
    base = [r["on"] for r in recs[0]["truth"]]
    fd, detail = None, None
    for rec in recs[1:]:
        vec = [r["on"] for r in rec["truth"]]
        if vec != base:
            fd = rec["amp"]
            diffs = [f"{r['name']}: {'ON' if b else 'OFF'}→{'ON' if n else 'OFF'}"
                     for r, b, n in zip(rec["truth"], base, vec) if b != n]
            detail = "; ".join(diffs)
            break
    fe = None
    for rec in recs:
        if any(r["on"] != r["exp"] for r in rec["truth"]):
            fe = rec["amp"]
            break
    return fd, detail, fe


# ────────────────────────────────────────────────────────── 打印
def print_curve(hist, title, w0):
    log("\n" + "═" * 104)
    log(title)
    hr("═")
    log(f"  {'tr':>4s} {'试次':>5s} {'r':>4s} {'模型r':>5s} {'误差':>4s} {'类别':>14s} │"
        f"{'w_X':>10s} {'Δw_X':>10s} │{'w_Y':>10s} {'Δw_Y':>10s}")
    log(f"  {'0':>4s} {'起点':>5s} {'—':>4s} {'—':>5s} {'—':>4s} {'—':>14s} │"
        f"{w0:>10.6f} {'—':>10s} │{w0:>10.6f} {'—':>10s}")
    for h in hist:
        dX = h["wX1"] - h["wX0"]
        dY = h["wY1"] - h["wY0"]
        log(f"  {h['k']:>4d} {h['kind']:>5s} {h['r']:>4d} {h['model']:>5d} "
            f"{('是' if h['err'] else '否'):>4s} {h['cls']:>14s} │"
            f"{h['wX1']:>10.6f} {dX:>10.6f} │{h['wY1']:>10.6f} {dY:>10.6f}")


def print_error_audit(tag, hist):
    """误差对账（噪声当老师的证据）：逐条列出噪声引起的误报。"""
    serr = [h for h in hist if h["kind"][0] == "单" and h["err"]]
    n_noise = [h for h in serr if h["cls"] == "噪声误报"]
    n_weight = [h for h in serr if h["cls"] == "权重误报"]
    derr = [h for h in hist if h["kind"] == "双" and h["err"]]
    rescued = [h for h in hist if h["cls"] == "噪声救报"]
    anom = [h for h in hist if h["cls"].startswith("异常")]
    log(f"  {tag} 单输入误报 {len(serr)} 次（权重太强 {len(n_weight)} + "
        f"噪声引起 {len(n_noise)}）；双输入漏报 {len(derr)} 次；"
        f"噪声救报 {len(rescued)} 次；异常 {len(anom)} 次")
    if n_noise:
        log("    ── 噪声引起的误报逐条（模型 r=0 但噪声推得 r>0 ⇒ 噪声当老师，−η·r 下调）：")
        for h in n_noise:
            side = h["kind"][1]
            d = -(h["wX1"] - h["wX0"]) if side == "X" else -(h["wY1"] - h["wY0"])
            log(f"      tr{h['k']:02d} [{h['kind']}] w0={h['wX0'] if side == 'X' else h['wY0']:.6f}"
                f"  模型r=0 实测r={h['r']} ⇒ Δw={-d:+.6f}（−η·r={-ETA * h['r']:+.6f}）")
    else:
        log("    ── 无「模型 r=0 而实测 r>0」的噪声误报（噪声未额外制造误报）")
    if rescued:
        log("    ── 噪声救报逐条（双输入模型 r=0 却被噪声点着 ⇒ 不触发上行修正）：")
        for h in rescued:
            log(f"      tr{h['k']:02d} 双 模型r=0 实测r={h['r']} ⇒ 未上调（记录：终值可能因此偏低）")
    if anom:
        log("    ── 异常逐条（如实报）：")
        for h in anom:
            log(f"      tr{h['k']:02d} [{h['kind']}] r={h['r']} 模型r={h['model']} {h['cls']}")
    n_dec = sum(1 for h in hist
                if h["wX1"] < h["wX0"] - 1e-15 or h["wY1"] < h["wY0"] - 1e-15)
    n_inc = sum(1 for h in hist
                if h["wX1"] > h["wX0"] + 1e-15 or h["wY1"] > h["wY0"] + 1e-15)
    per_ok = all(acct_ok(h) for h in hist)
    c5 = per_ok and (len(serr) == n_dec) and (len(derr) == n_inc)
    log(f"    对账：单输入误报 {len(serr)} ⇔ 下调 {n_dec}："
        f"{'✓' if len(serr) == n_dec else '✗'}   "
        f"双输入漏报 {len(derr)} ⇔ 上调 {n_inc}："
        f"{'✓' if len(derr) == n_inc else '✗'}   "
        f"逐条 Δ=−η·r / +η·150 精确、无误差不动、交叉不动：{'✓' if per_ok else '✗'}  ⇒ "
        f"{'✓' if c5 else '✗'}")
    return c5, dict(n_serr=len(serr), n_dec=n_dec, n_derr=len(derr), n_inc=n_inc,
                    n_noise=len(n_noise), n_weight=len(n_weight),
                    n_rescued=len(rescued), n_anom=len(anom))


# ────────────────────────────────────────────────────────── [D] 解析预测
def write_D():
    global SIM_AT_D
    SIM_AT_D = SIM_N
    log("\n" + "═" * 104)
    log("[D] 解析预测（任何网络运行之前写入；假设 + 单发安全界公式 + 终值区间 + 残余机制 + 测试预期）")
    hr("═")
    log(f"    本段写入时仿真计数 SIM = {SIM_AT_D}（必须 = 0 ⇒ 解析预测先行，判据1）")
    log("")
    log("    动力学（任务书已验证事实；[C] 段用 FlyBrain 实测复核）：")
    log("        v ← v·decay + gain·ΣW·s + tonic    decay=0.818731  tonic=0.1400  gain=0.3")
    log("        噪声：每拍每神经元以 p = noise_hz·dt（dt=0.020）在 update 之后、判 v≥1 之前")
    log("              叠加 +noise_amp（brain.py step() 实读，P42 已确认单发恰加 +amp）")
    log("        静息 v_rest = tonic/(1-decay) = 0.772333    v_ss(w) = 0.772333 + 1.655036·w")
    log("        单路连续源跨阈 w > (1-decay-tonic)/gain = 0.137564")
    log("        双路（X、Y 同相每步都到）阈值在和上：w_X+w_Y > 0.137564 ⇒ 对称每路 > 0.068782")
    log("        ⇒ AND 窗口（对称口径）(0.068782, 0.137564)")
    log("        reset(seed=11) 每试次重播种 ⇒ 给定权重下噪声流固定、轨迹确定可复现")
    log("")
    log("    ── 假设（训练前写入）")
    log("        把 P48 的误差驱动训练放到 amp=0.1 噪声里跑：单输入试次若被噪声推得误报")
    log("        （r>0），照样按 −η·r 下调（噪声引起的误报也是误报——噪声当老师）。")
    log("        ⇒ 均衡点从「贴窗口上沿」下移到「单输入能扛住 0.1 噪声」的位置：")
    log("          余量 1 − v_ss ≥ 噪声单发推量 amp = 0.1 ⇒ 学出来的权重天然抗噪。")
    log("")
    log("    ── 单发安全界公式（假设的解析形式，先于任何仿真推清）")
    log("        单输入试次 D 坐在 v_ss(w)，噪声单发叠加 amp 后判 v ≥ 1")
    log("        ⇒ 误报 ⇔ v_ss(w) + amp ≥ 1；不误报需 v_ss(w) < 1 − amp：")
    log("            (gain·w + tonic)/(1 − decay) < 1 − amp")
    log("            ⇔  gain·w < (1 − amp)(1 − decay) − tonic")
    log("            ⇔  w < w_safe(amp) = [(1 − amp)(1 − decay) − tonic] / gain")
    log("        amp = 0.1：w_safe = [(0.9)(0.181269) − 0.14]/0.3 = (0.1631421 − 0.14)/0.3")
    log(f"                    = {((1 - 0.1) * (1 - GIVEN_DECAY) - GIVEN_TONIC) / GAIN:.6f}")
    log("        （任务书草稿式 (1−0.1−0.14)/0.3×0.181269 把 (1−decay) 乘错了位置；")
    log("          正确式即上行 [(1−amp)(1−decay) − tonic]/gain）")
    log("        双输入下界不变（噪声只加不减 ⇒ 双输入只会更稳）：w > 0.068782")
    log("        ⇒ 预期噪声组终值区间（假设成立时）：(0.068782, 0.077140]，且必然 < 0.134")
    log("          （余量 1−v_ss ≥ 0.1 ＞ 干净组 0.005897）")
    log(f"        对照预期：干净组 = P48 起点1 逐位复现 {GIVEN_W_LEARN:.6f}"
        "（r_model 精确递推，见下方轨迹）")
    log("")
    log("    ── 40 试次下压预算（能否在预算内到达 0.077140）")
    log("        干净段（w > 0.137564，模型 r>0 主导，与噪声无关）：r_model 递推 14 个单试次")
    log("            把 0.300 压到 0.134000，末次误差 tr27（下表）⇒ 噪声组同样预计 tr27 前后")
    log("            进入窗口。")
    log("        噪声段（0.068782 < w < 0.137564，干净 r=0、噪声推报）：剩 tr29..tr39 共 6 个")
    log("            单试次；单发跨阈后 D 归零重爬，v_ss≈1 时约 12 步回到 ≥0.9、平均再等")
    log("            1/p ≈ 42 步再跨 ⇒ 单试次 r ≈ 2~4 ⇒ 每单 −η·r ≈ −0.004~−0.008")
    log("            ⇒ 预计再降 0.024~0.048 ⇒ 终值 ≈ 0.086~0.110。")
    log("        ⇒ 如实预期：终值 < 0.134（判据3 核心、余量更大）几乎必然；能否压到")
    log("            ≤ 0.077140（单发安全）取决于噪声段实际 r 与进入窗口的时机，不打包票。")
    log("            若终值 > 0.077140 ⇒ 单发仍可跨 ⇒ 测试 amp=0.1 单输入行可能失真，")
    log("            以 24 格表实测为准，不调参。")
    log("        风险（如实报）：双输入若被噪声「救报」（模型 r=0 但噪声点着）则不触发上行")
    log("            修正 ⇒ 终值存在跌破 0.068782 的可能（届时 amp=0 的 ON,ON 漏报）。")
    log("")
    log("    ── 残余失真机制（跑前算清，[N1] 口径；p = 1.2×0.020 = 0.024/拍）")
    log("        a) 双发跨阈：k 步内两发叠加 amp·(1+decay^k)，k=1 最强 = 0.181873")
    log("           ⇒ v_ss ≥ 0.818127 ⇔ w ≥ 0.027670 即可被两发推过阈")
    log("           期望对数：150 步刺激窗 149·p² = 0.086（≈8%/单输入训练试次）；")
    log("                    320 步测试行 318·p² = 0.183（≈17%/行）")
    log("           ⇒ 即使压到 0.077140 以下，测试 amp=0.1 单输入行仍可能被双发推失真")
    log("             （同 seed ⇒ 实测确定：或全过、或同档同错）")
    log("        b) 三连从静息：0.1×(1+d+d²) = 0.248905 ≥ 1−v_rest = 0.227667 ⇒ n=3；")
    log("           期望 318·p³ = 0.0044/跑 ⇒ 空白与 OFF,OFF 在 amp=0.1 基本仍 OFF")
    log("           （P50 同 seed 实测：空白 D 5 档恒 OFF）")
    log("        c) 未刺激 X/Y 被噪声点着后注入 gain·w（P50 附带通路）：X/Y 从静息跨阈")
    log("           需三连（0.4%）⇒ 次级小通路")
    log("        d) 方向：噪声只加放电 ⇒ 只有 OFF→ON 失真；ON,ON 不可能被打灭")
    log("")
    log("    ── 测试预期（3 档 × 2 组，24 格）")
    log(f"        干净组（w=0.134000，v_ss={v_ss(0.134):.6f}，余量 {1 - v_ss(0.134):.6f}）：")
    log("            amp=0 → 4/4；amp=0.05 → 单发即跨（+0.05 后 1.0441>1，320 步期望")
    log("            7.68 次）⇒ 单输入两行必失真（复现 P50 首失真 0.05）；amp=0.1 → 更失真")
    log("        噪声组（终值 wN）：")
    log("            amp=0 → 4/4（若 wN > 0.068782；跌破则 ON,ON 漏报——如实报）")
    log(f"            amp=0.05 → 单发跨阈需 w ≥ {((1 - 0.05) * (1 - GIVEN_DECAY) - GIVEN_TONIC) / GAIN:.6f}；"
        f"双发 k=1 需 w ≥ {((1 - 0.05 * (1 + GIVEN_DECAY)) * (1 - GIVEN_DECAY) - GIVEN_TONIC) / GAIN:.6f}")
    log("               ⇒ 若 wN < 0.082616 预期 4/4（三连通路 0.4%）")
    log("            amp=0.1 → 单发跨阈需 w ≥ 0.077140；双发 k=1 需 w ≥ 0.027670")
    log("               ⇒ 双发通路无法根除，实测定夺")
    log("            核心预期：噪声组首失真档 ≥ 0.1（干净组 0.05）——噪声学进权重后抗噪翻倍")
    log("")
    log("    ── 误差分类与收敛判据口径")
    log("        单输入 r>0：模型 r(w)=0 ⇒「噪声误报」（噪声当老师）；模型 r>0 ⇒「权重误报」")
    log("        双输入 r=0：模型 r=0 ⇒「权重漏报」；模型 r>0 ⇒「异常漏报」（如实报）")
    log("        双输入 r>0 且模型 r=0 ⇒「噪声救报」（漏报被噪声盖住 ⇒ 不触发上行修正，记录）")
    log("        收敛：主判据 = 连续 4 试次（末4）两类误差消失；")
    log("              备援 = 连续 10 试次误差次数 ≤1（噪声下主判据可能永不满足 ⇒ 如实写明）")
    log("")
    log(f"    干净组预测轨迹（r_model 精确递推，纯算术未跑网络；η={ETA:g}，w0={W0:g}）：")
    rows = predict_run(W0)
    for h in rows:
        if not h["err"]:
            continue
        dX = h["wX1"] - h["wX0"]
        dY = h["wY1"] - h["wY0"]
        log(f"        tr{h['k']:02d} [{h['kind']}] r={h['r']:<3d} 误差 → "
            f"w_X {h['wX0']:.6f} → {h['wX1']:.6f}（{dX:+.6f}）  "
            f"w_Y {h['wY0']:.6f} → {h['wY1']:.6f}（{dY:+.6f}）")
    last_err = max((h["k"] for h in rows if h["err"]), default=0)
    fx, fy = rows[-1]["wX1"], rows[-1]["wY1"]
    log(f"        ⇒ 末次误差 tr{last_err}；干净尾 tr{last_err + 1}..{MAX_TRIAL}；"
        f"终值 w_X={fx:.6f} w_Y={fy:.6f} ⇒ 预测干净组收敛 {fx:.6f}（= P48 已验证 0.134）")
    log(f"        预测终值区间汇总：干净组 = {fx:.6f}；噪声组 ∈ (0.068782, 0.077140]（假设）"
        "，预算内可能停在 0.086~0.110（如实），两者都应 < 0.134")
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
    global M_DECAY, M_TONIC, W_THR, W_THR_D

    hr("═")
    log("P52  噪声中训练学出抗噪权重（对照：干净训练复现 P48；2 组 × 3 档 × 4 组真值 = 24 格）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("问题：P48 学出的 0.134 贴上沿（余量 0.0059）⇒ P50 实测 amp=0.05 首失真（脆）。")
    log("      把同一训练放进 amp=0.1 噪声里跑，误报照样 −η·r 下调 ⇒ 均衡点下移到")
    log("      「单输入扛得住 0.1 噪声」（余量 ≥0.1）⇒ 学出来的权重天然抗噪？")
    log("      两组唯一差别 = fb.noise_amp/noise_hz；w0=0.300、η=0.002、40 试次、接线全同。")
    hr("═")

    # ─────────────────────────────── [D] 解析预测（最先写，任何运行之前）
    write_D()

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-robust（从 fly-data-depth20 复制；本次唯一写的数据目录）")
    if os.path.isdir(DROB):
        for _ in range(5):
            try:
                shutil.rmtree(DROB)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-robust")
    os.makedirs(DROB, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DROB, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DROB, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DROB, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 nnz / D 无原生边 / 剪边原值 / cell_type")
    W0w = read_W(DROB)
    nnz_base_ok = W0w.nnz == BASE_NNZ
    log(f"    W {W0w.shape[0]:,}×{W0w.shape[1]:,}  nnz={W0w.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if nnz_base_ok else '✗'}")
    if not nnz_base_ok:
        log("    ✗ 基线 nnz 不符，终止")
        return False
    d_free = (add_is_missing(W0w, X, D) and add_is_missing(W0w, Y, D)
              and edge_val(W0w, D, D) is None)
    log(f"    D #{D} 与 X/Y 及自身均无原生边（可新建两条输入边）：{'✓' if d_free else '✗'}")
    cuts0 = [edge_val(W0w, pre, post) for pre, post in CUT_EDGES]
    log(f"    剪边 5 条原值 +{CHAIN_W:g}："
        f"{'✓' if all(v is not None and abs(v - CHAIN_W) < 1e-3 for v in cuts0) else '✗'}")
    with np.load(os.path.join(DROB, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
    log(f"    D 的 cell_type = {cell_type[D]}（应 {CELL_TYPE}）："
        f"{'✓' if cell_type[D] == CELL_TYPE else '✗'}")
    del W0w
    gc.collect()

    # ─────────────────────────────── [B] 接线（唯一一次结构性改动）
    log("\n[B] 接线：新增 W[D,X]=W[D,Y]=0.300（两组同一初值），剪 5 条链，回读校验")
    Wn = read_W(DROB)
    Wn = add_edges(Wn, [(X, D, W0), (Y, D, W0)])
    nnz_add_ok = Wn.nnz == EXPECT_NNZ
    log(f"    ① 新增两条：{BASE_NNZ:,} + 2 = {EXPECT_NNZ:,}  实测 {Wn.nnz:,}  "
        f"{'✓' if nnz_add_ok else '✗'}")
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
    log(f"    ② 剪 X→Y 原生链 5 条 data→0：nnz {'不变 ✓' if nnz_cut_ok else '变了 ✗'}   "
        f"原值全 +{CHAIN_W:g}：{'✓' if cut_ok else '✗ ' + '; '.join(cut_detail)}")
    log("      理由（P41/P46 教训）：不剪则单刺激 X 时 Y 被链式点着 ⇒ 单输入试次实际是双输入。")
    sz = save_W(DROB, Wn)
    del Wn
    gc.collect()
    Wv = read_W(DROB)
    rb = dict(nnz=int(Wv.nnz),
              wdx=edge_val(Wv, X, D),
              wdy=edge_val(Wv, Y, D),
              cuts=[edge_val(Wv, pre, post) for pre, post in CUT_EDGES],
              ctrl=edge_val(Wv, E[10], E[11]))
    del Wv
    rb_ok = (rb["nnz"] == EXPECT_NNZ
             and rb["wdx"] is not None and abs(rb["wdx"] - W0) < 1e-6
             and rb["wdy"] is not None and abs(rb["wdy"] - W0) < 1e-6
             and all(v is not None and abs(v) < 1e-12 for v in rb["cuts"])
             and rb["ctrl"] is not None and abs(rb["ctrl"] - CHAIN_W) < 1e-3)
    log(f"    ③ 回读：nnz={rb['nnz']:,}（期望 {EXPECT_NNZ:,}）  W[D,X]={rb['wdx']}  "
        f"W[D,Y]={rb['wdy']}  剪后={rb['cuts']}  对照={rb['ctrl']:+g}  {'✓' if rb_ok else '✗'}")
    log(f"    写盘 {sz / 1e6:.1f} MB；此后每次改权重只改 data 值，nnz 恒 {EXPECT_NNZ:,}")

    # ─────────────────────────────── [C] 加载 / 参数复核 / 空白基线
    log("\n[C] 加载 FlyBrain，fb 回读 + 参数复核 + 空白基线（amp=0）")
    fb = load_fb(DROB, "接线后")
    fbx = fb_edge(fb, D, X)
    fby = fb_edge(fb, D, Y)
    fb_ok0 = (isinstance(fbx, float) and abs(fbx - W0) < 1e-6
              and isinstance(fby, float) and abs(fby - W0) < 1e-6)
    log(f"        fb_edge(post=D, pre=X)={fbx}  pre=Y]={fby}（应 {W0:g}）  "
        f"{'✓' if fb_ok0 else '✗'}")
    fb.gain = GAIN
    blank0 = run_sim(fb, stim_fn_for([]), (X, Y, D))
    M_DECAY = float(fb.decay)
    M_TONIC = float(fb.tonic)
    W_THR = (1.0 - M_DECAY - M_TONIC) / GAIN
    W_THR_D = 0.5 * W_THR
    del fb
    gc.collect()
    log(f"        空白跑 {STEPS} 步：全脑 {blank0['total']:,}  D {blank0['counts'][D]}  "
        f"末电位 {blank0['v'][D]:.6f}  耗时 {blank0['secs']:.1f}s")
    log(f"        空白对照 D=0 且全脑静默："
        f"{'✓' if blank0['total'] == 0 and blank0['counts'][D] == 0 else '✗'}")
    log(f"        实测 decay={M_DECAY:.6f}（{GIVEN_DECAY}）  tonic={M_TONIC:.4f}（{GIVEN_TONIC}）  "
        f"gain={GAIN:g}")
    log(f"        实测单路阈 W_THR={W_THR:.6f}（{GIVEN_THR_S}）  双路每路阈 {W_THR_D:.6f}"
        f"（{GIVEN_THR_D}）  窗口 ({W_THR_D:.6f}, {W_THR:.6f})")
    param_ok = (abs(M_DECAY - GIVEN_DECAY) < 1e-6
                and abs(M_TONIC - GIVEN_TONIC) < 1e-6
                and abs(W_THR - GIVEN_THR_S) < 1e-5)
    log(f"        实测与任务书已验证事实一致：{'✓' if param_ok else '✗'}")
    if not param_ok:
        log("    ✗ 参数偏差过大，[D] 预测失效，终止")
        return False

    # ─────────────────────────────── [E] 期望（先写）
    log("\n" + "═" * 104)
    log("[E] 期望（先写，任何组任何档之前）")
    hr("═")
    log("  干净组：w→0.134000（复现 P48）；测试 amp=0 → 4/4、0.05 首失真（复现 P50）、0.1 失真")
    log("  噪声组：w < 0.134 且在窗口 (0.068782, 0.137564)（[D] 假设区间 (0.068782, 0.077140]）；")
    log("          amp=0 → 4/4（学习没学坏）；amp=0.05 → 预期 4/4；amp=0.1 → 全对或接近全对")
    log("          核心：噪声组首失真档 ≥ 0.1（干净组 0.05）")
    log("  判 ON = 末窗 t≥220 ≥1 拍；方向：噪声只加 ⇒ 只有 OFF→ON 失真")
    log("  24 格 = 2 组 × 3 档 × 4 组真值（空白另计，不入 24 格）")

    watch = (X, Y, D)
    results = {}        # results[gname] = dict(w=..., hist=..., recs=..., ...)

    # ─────────────────────────────── [G] 两组：接线复位 → 训练 → 3 档测试
    log("\n" + "═" * 104)
    log("[G] 逐组运行（每组：复位 w0=0.300 → 40 试次训练 → 3 档 × (4 真值 + 空白)）")
    hr("═")
    integ_all = True
    for gi, (gname, namp, nhz, why) in enumerate(GROUPS):
        log(f"\n  ═══ 组 {gname}  训练噪声 amp={namp:g} hz={nhz:g}  （{why}）")
        # 复位两权重到 w0（组1 接线后已是 0.300，仍写一次保证同一起点且回读）
        v1 = write_edge(X, D, W0, EXPECT_NNZ)
        v2 = write_edge(Y, D, W0, EXPECT_NNZ)
        integ_r = integrity()
        reset_ok = (v1["ok"] and v2["ok"] and integ_r["ok"]
                    and integ_r["wX"] is not None and abs(integ_r["wX"] - W0) < 1e-6
                    and integ_r["wY"] is not None and abs(integ_r["wY"] - W0) < 1e-6)
        log(f"    复位回读 W[D,X]={v1['got']}  W[D,Y]={v2['got']}  nnz={integ_r['nnz']:,}  "
            f"剪边全0={all(v is not None and abs(v) < 1e-12 for v in integ_r['cuts'])}  "
            f"{'✓' if reset_ok else '✗'}")
        integ_all = integ_all and reset_ok

        # 训练
        log(f"\n    [{gname} 训练] 40 试次交替（奇=单 X/Y、偶=双），η={ETA:g}，"
            f"噪声 {namp:g}/{nhz:g}，逐条对账 + 每次写盘 nnz/回读")
        hist, writes = train(f"{gname}训练", W0, W0, namp, nhz)
        print_curve(hist, f"[W-{gname}] w 曲线（w0={W0:g}，训练噪声 {namp:g}/{nhz:g}）", W0)

        # 终值（磁盘回读）
        Wf = read_W(DROB)
        wXf = float(edge_val(Wf, X, D))
        wYf = float(edge_val(Wf, Y, D))
        del Wf
        gc.collect()
        integ = integrity()
        prim, alt, last_err, nerr10 = conv_report(hist)
        t10min, t10max = tail10_range(hist)
        margin = 1.0 - v_ss(max(wXf, wYf))
        conv_used = ("主判据（末4 试次两类误差消失）" if prim else
                     ("备援判据（末10 试次误差 ≤1）" if alt else "两条判据均不满足（未收敛）"))
        log(f"    [{gname} 收敛] 末次误差 tr{last_err}；主判据末4 无误差："
            f"{'✓' if prim else '✗'}；备援末10 误差 {nerr10} 次（≤1）：{'✓' if alt else '✗'}"
            f" ⇒ 采用：{conv_used}")
        log(f"    [{gname} 终值] w_X={wXf:.6f}  w_Y={wYf:.6f}  "
            f"末10 试次 w 范围 [{t10min:.6f}, {t10max:.6f}]  "
            f"单路 v_ss={v_ss(max(wXf, wYf)):.6f}  余量 {margin:.6f}  "
            f"（对照：干净组 0.134 余量 0.005897；单发安全界 w_safe(0.1)=0.077140）")
        log(f"    [{gname} 完整性] nnz={integ['nnz']:,}（期望 {EXPECT_NNZ:,}）  "
            f"剪边全0={all(v is not None and abs(v) < 1e-12 for v in integ['cuts'])}  "
            f"对照边={integ['ctrl']}  {'✓' if integ['ok'] else '✗'}")
        integ_all = integ_all and writes and integ["ok"]

        # 误差对账（噪声当老师的证据）
        log(f"\n    [{gname} 误差对账]")
        c5g, acct = print_error_audit(gname, hist)

        # 测试：3 档 × (4 真值 + 空白)
        log("\n" + "─" * 104)
        log(f"    [{gname} 测试] 终值 {wXf:.6f}/{wYf:.6f} × 3 档 amp ∈ {{0, 0.05, 0.1}}")
        recs, fb_ok = run_group_test(gname, wXf, wYf)
        integ_all = integ_all and fb_ok
        integ_all = integ_all and all(
            r["nnz_ok"] for rec in recs for r in rec["truth"]) and all(
            rec["blank"]["nnz_ok"] for rec in recs)

        results[gname] = dict(wX=wXf, wY=wYf, hist=hist, recs=recs,
                              writes=writes, fb_ok=fb_ok, integ=integ,
                              c5=c5g, acct=acct, conv_prim=prim, conv_alt=alt,
                              conv_used=conv_used, last_err=last_err,
                              nerr10=nerr10, tail10=(t10min, t10max),
                              margin=margin, reset_ok=reset_ok)

    # ══════════════════════════ [H] 汇总表
    log("\n" + "═" * 104)
    log("[H1] 24 格判定表（2 组 × 3 档 × 4 组真值；空白单列不计格）")
    hr("═")
    log(f"  {'组':<6s}{'档':>3s}{'amp':>6s}   " + "".join(
        f"{n:>18s}" for n, _, _ in TRUTH) + f"{'空白 全脑/D/判':>16s}")
    log(f"  {'':<6s}{'':>3s}{'':>6s}   " + "".join(
        f"{'判/D总/末电位':>18s}" for _ in TRUTH) + f"{'':>16s}")
    n_cells = 0
    for gname, _, _, _ in GROUPS:
        for li, rec in enumerate(results[gname]["recs"]):
            cells = []
            for row in rec["truth"]:
                cells.append(f"{'ON' if row['on'] else 'OFF':>4s}/{row['d_cnt']:>3d}/{row['v']:.3f}")
                n_cells += 1
            b = rec["blank"]
            cells.append(f"{b['total']:>7d}/{b['d_cnt']:>3d}/{'点' if b['lit'] else '静'}")
            log(f"  {gname:<6s}{li + 1:>3d}{rec['amp']:>6.2f}   " + "".join(
                f"{c:>18s}" for c in cells[:4]) + f"{cells[4]:>16s}")
    log("")
    log("  判读口径：判 = 末窗 t≥220 ≥1 拍 ⇒ ON；D总 = D 全程放电数；末电位 = t=319 的 v[D]。")

    log("\n" + "═" * 104)
    log("[H2] 真值表逐格明细（期望 vs 实测；✗ = 与期望不符）")
    hr("═")
    for gname, _, _, _ in GROUPS:
        wr = results[gname]
        log(f"  {gname}  w_X={wr['wX']:.6f} w_Y={wr['wY']:.6f}  "
            f"余量 {wr['margin']:.6f}  收敛：{wr['conv_used']}")
        for li, rec in enumerate(wr["recs"]):
            bits4 = "  ".join(
                f"{r['name']}={'ON' if r['on'] else 'OFF'}{'✓' if r['on'] == r['exp'] else '✗'}"
                for r in rec["truth"])
            n_ok = sum(1 for r in rec["truth"] if r["on"] == r["exp"])
            log(f"    amp={rec['amp']:<5g} {bits4}   = {n_ok}/4    "
                f"空白 {'点着' if rec['blank']['lit'] else '静默'}"
                f"(全脑 {rec['blank']['total']}, D {rec['blank']['d_cnt']})")

    # 首失真档
    log("\n" + "═" * 104)
    log("[H3] 首失真档对比（核心）")
    hr("═")
    fd_all = {}
    for gname, _, _, _ in GROUPS:
        fd, detail, fe = first_distortion(results[gname]["recs"])
        fd_all[gname] = (fd, detail, fe)
        if fd is None:
            log(f"  {gname}：3 档内判定向量与 amp=0 完全一致 ⇒ 首失真档 > 0.1（未测出，≥0.1）")
        else:
            log(f"  {gname}：首失真档 amp={fd:g}   变化：{detail}")
        log(f"    附口径（与期望不符的最早档）："
            f"{('amp=' + format(fe, 'g')) if fe is not None else '3 档内全对'}")

    # ══════════════════════════ [J] 判据
    log("\n" + "═" * 104)
    log("[J] 判据")
    hr("═")

    # 判据1：[D] 解析预测先行
    c1 = (SIM_AT_D == 0)
    log(f"  判据1【[D] 假设与预期终值区间先行】[D] 写入时仿真计数 SIM = {SIM_AT_D}"
        f"（=0 ⇒ 位于日志首部、任何 load_fb/仿真之前）：{'✓' if c1 else '✗'}")
    log("           假设与公式：单发安全界 w_safe(amp)=[(1−amp)(1−decay)−tonic]/gain，"
        "amp=0.1 ⇒ 0.077140；预期区间 (0.068782, 0.077140]（[D] 已写）")

    # 判据2：干净组复现 0.134
    wc = results["干净组"]
    dev = max(abs(wc["wX"] - GIVEN_W_LEARN), abs(wc["wY"] - GIVEN_W_LEARN))
    c2 = dev < 1e-4
    log(f"  判据2【干净组复现 0.134】w_X={wc['wX']:.6f}  w_Y={wc['wY']:.6f}  "
        f"|Δ|={dev:.6f}（容差 1e-4；[D] 预测 0.134000）：{'✓' if c2 else '✗'}"
        "  ⇒ 接线/规则/η 无错的证据")

    # 判据3：噪声组终值 < 0.134 且在窗口内，amp=0 真值表 4/4
    wn = results["噪声组"]
    in_win = (W_THR_D < wn["wX"] < W_THR) and (W_THR_D < wn["wY"] < W_THR)
    lower = (wn["wX"] < GIVEN_W_LEARN - 1e-9) and (wn["wY"] < GIVEN_W_LEARN - 1e-9)
    rec_n0 = wn["recs"][0]
    n0_ok = sum(1 for r in rec_n0["truth"] if r["on"] == r["exp"])
    c3 = in_win and lower and (n0_ok == 4)
    log(f"  判据3【噪声组终值 < 0.134 且在窗口、学习没学坏】")
    log(f"           w_X={wn['wX']:.6f}  w_Y={wn['wY']:.6f}  < 0.134："
        f"{'✓' if lower else '✗'}   窗口 ({W_THR_D:.6f}, {W_THR:.6f}) 内："
        f"{'✓' if in_win else '✗'}   余量 {wn['margin']:.6f}"
        f"（干净组 0.005897；单发安全需 ≥0.1 ⇒ "
        f"{'达标' if wn['margin'] >= 0.1 else '未达 0.1（终值高于 0.077140 或跌破下沿）'}）")
    log(f"           amp=0 真值表 = {n0_ok}/4" + "".join(
        f"  {r['name']}→{'ON' if r['on'] else 'OFF'}" for r in rec_n0["truth"])
        + f"：{'✓' if n0_ok == 4 else '✗'}   ⇒ {'✓' if c3 else '✗'}")

    # 判据4：24 格完整 + 首失真档对比
    c4_cells = (n_cells == 2 * 3 * 4)
    log(f"  判据4【24 格完整 + 首失真档对比】2 组 × 3 档 × 4 组真值 = 24 格，实测 {n_cells} 格："
        f"{'✓' if c4_cells else '✗'}")
    fd_c, det_c, _ = fd_all["干净组"]
    fd_n, det_n, _ = fd_all["噪声组"]
    log(f"           首失真档：干净组 "
        f"{('amp=' + format(fd_c, 'g')) if fd_c is not None else '无（≥0.15）'}   "
        f"噪声组 {('amp=' + format(fd_n, 'g')) if fd_n is not None else '无（>0.1）'}")
    if fd_n is None:
        core_ok = True
        log("           核心【噪声组首失真 ≥0.1】：✓（3 档内不失真，首失真档超出测试上限 0.1）")
    else:
        core_ok = (fd_n >= 0.1)
        log(f"           核心【噪声组首失真 ≥0.1】：{'✓' if core_ok else '✗'}"
            f"（噪声组 {fd_n:g} {'≥' if fd_n >= 0.1 else '<'} 0.1）")
    if fd_c is not None and fd_n is not None:
        rel = ("噪声组更稳" if fd_n > fd_c else
               ("同档" if fd_n == fd_c else "噪声组未更稳"))
        log(f"           对比：干净组 {fd_c:g} vs 噪声组 {fd_n:g} ⇒ {rel}")
    elif fd_n is None:
        log(f"           对比：干净组 {fd_c if fd_c is not None else '无'} vs 噪声组 无失真 ⇒ 噪声组更稳")
    c4 = c4_cells   # 完整性；核心达成情况在 [K] 单列

    # 判据5：误差对账（噪声当老师）
    log("  判据5【误差对账·噪声当老师】（逐条见各组 [误差对账] 段）")
    c5_all = True
    for gname, _, _, _ in GROUPS:
        a = results[gname]["acct"]
        ok = results[gname]["c5"]
        c5_all = c5_all and ok
        log(f"           {gname}：单输入误报 {a['n_serr']} ⇔ 下调 {a['n_dec']}  "
            f"双输入漏报 {a['n_derr']} ⇔ 上调 {a['n_inc']}  "
            f"其中噪声引起误报 {a['n_noise']} 条、权重误报 {a['n_weight']} 条、"
            f"噪声救报 {a['n_rescued']} 条、异常 {a['n_anom']} 条  ⇒ {'✓' if ok else '✗'}")
    log(f"           ⇒ {'✓' if c5_all else '✗'}")

    # 判据6：nnz 恒定、回读、空白对照
    blank0_ok = (blank0["total"] == 0 and blank0["counts"][D] == 0)
    b_amp0 = {g: (results[g]["recs"][0]["blank"]["total"] == 0
                  and results[g]["recs"][0]["blank"]["d_cnt"] == 0)
              for g, _, _, _ in GROUPS}
    c6 = integ_all and blank0_ok and all(b_amp0.values())
    log(f"  判据6【nnz 恒定·回读·空白】全部运行 nnz 恒 {EXPECT_NNZ:,}、每组接线/复位回读一致、"
        f"训练写盘回读全过：{'✓' if integ_all else '✗'}   "
        f"空白 amp=0（[C] 基线）全脑 {blank0['total']:,} D {blank0['counts'][D]}："
        f"{'✓' if blank0_ok else '✗'}   "
        + "  ".join(f"{g} 测试空白 amp=0 全脑 {results[g]['recs'][0]['blank']['total']}"
                    f"/D {results[g]['recs'][0]['blank']['d_cnt']}"
                    f"：{'✓' if b_amp0[g] else '✗'}" for g, _, _, _ in GROUPS)
        + f"  ⇒ {'✓' if c6 else '✗'}")

    # ══════════════════════════ [K] 判定
    log("\n" + "═" * 104)
    log("[K] 判定")
    hr("═")
    log(f"    判据1 [D] 解析先行（SIM=0）：{'✓' if c1 else '✗'}")
    log(f"    判据2 干净组复现 0.134（{wc['wX']:.6f}/{wc['wY']:.6f}）：{'✓' if c2 else '✗'}")
    log(f"    判据3 噪声组终值 <0.134 且在窗 + amp=0 4/4（{wn['wX']:.6f}/{wn['wY']:.6f}，"
        f"{n0_ok}/4）：{'✓' if c3 else '✗'}")
    log(f"    判据4 24 格完整：{'✓' if c4 else '✗'}   核心（噪声组首失真 ≥0.1）："
        f"{'✓' if core_ok else '✗'}")
    log(f"    判据5 误差对账（噪声当老师逐条）：{'✓' if c5_all else '✗'}")
    log(f"    判据6 nnz/回读/空白：{'✓' if c6 else '✗'}")
    log("")
    # 噪声是否被学到权重里
    if lower and in_win and wn["margin"] > wc["margin"]:
        learned = "是——噪声把均衡点从贴上沿下压（余量 "
        learned += f"{wc['margin']:.4f} → {wn['margin']:.4f}"
        learned += "），噪声引起的误报逐条驱动下调（噪声当老师）"
    elif lower:
        learned = "部分——终值下压但余量未达 0.1（可能停在预算内 0.086~0.110 或跌破下沿），见 w 轨迹"
    else:
        learned = "否——终值未低于 0.134（噪声未推动均衡点下移），见 w 轨迹与误差对账"
    log(f"    ⇒ 噪声是否被学到权重里：{learned}")
    log(f"    ⇒ 首失真档：干净组 {fd_c if fd_c is not None else '无'} / "
        f"噪声组 {fd_n if fd_n is not None else '无'}"
        f"（核心目标：噪声组 ≥0.1 ⇒ {'达成' if core_ok else '未达成'}）")
    all_ok = c1 and c2 and c3 and c4 and c5_all and c6 and core_ok
    log(f"    ⇒ P52 {'成立（噪声中学出抗噪权重）' if all_ok else '部分成立 / 有未通过项（如实报，不调参）'}")
    if not all_ok:
        log("    未通过项与 w 轨迹分析见上方 [W-噪声组] 曲线、[误差对账]、[J] 逐条")
    log("")
    log(f"输出：{LOG_PATH}")
    log("数据：data/fly-data-robust/（本次唯一新建目录；其他 data 目录未碰）")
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
