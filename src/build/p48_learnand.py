#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P48 误差驱动学习学出 AND 窗口：逻辑门是学出来的，不是被告知的。

结构：
  D = 新读出节点（KCab 选法，沿用 P36/P41/P46：与全部 E/I 双向无原生边、无自接边、
      原生出边 max|w| < 0.130 ⇒ D 放电不会把别的细胞推过阈）
  X = E5（#E[5]）  Y = E10（#E[10]）：链上节点直接刺激（drive=25、刺激窗全程在场）
      = duty-100% 连续源（P46 源造法）；剪 E5→E6 … E9→E10 五条 data→0
      ⇒ X/Y 通路完全独立（单输入试次只有一路到达 D）。
  初始 W[D,X] = W[D,Y] = w0（对称）。

训练：交替 40 试次（奇 = 单输入、偶 = 双输入；每试次刺激 150 步、跑 320 步、统计 D 放电 r）
  单输入试次（期望 D OFF；X/Y 两侧交替刺激一侧）：
      r > 0（单路过阈误报）⇒ 被刺激侧 w ← w − η·r；r == 0 ⇒ 不动
  双输入试次（X、Y 同时，期望 D ON）：
      r == 0（双路没点着漏报）⇒ w_X、w_Y 各 += η·150；r > 0 ⇒ 不动
  无误差 ⇒ 权重不动；nnz 恒定；每次改权重回读校验；逐条对账（判据5）。

关于「只刺激 X」的字面读法：若单试次恒刺激 X 且只动 w_X，则 w_Y 永远收不到误差信号
  ⇒ 起点 0.300 时 w_Y 终值 0.300 ∉ 窗口（判据3 必挂）、OFF,ON 真值表必 ON（判据4 必挂）
  —— 与任务书判据3/4 及不动点推导（标量 w 收敛进窗口）矛盾。故单输入试次在 X/Y 两侧
  交替、误差记给被刺激侧：这是与全部判据自洽的读法，且对称初值下每侧递推与标量不动点
  推导是同一条轨迹（预测见日志 [D]）。

两个起点各跑一遍完整 40 试次：
  起点1 w0 = 0.300（太强，单输入必误报）→ 误差驱动下调进窗口
  起点2 w0 = 0.010（太弱，双输入必漏报）→ 误差驱动上调进窗口

测试（每起点训练前后各一次 4 组真值表）：ON,ON / ON,OFF / OFF,ON / OFF,OFF
  期望 ON/OFF/OFF/OFF；判 ON = 末窗 t≥220 ≥1 拍；测试刺激持续 320 步（输入在场判据）。

η = 2e-3：解析选定（不动点推导、两起点预测轨迹、η 对照、失败预案全部写在日志 [D]，
  在任何网络运行之前）。权重修改流程（P41/P46 已验证）：读 npz(CSR) → 只改 data →
  save_npz 写回 → 回读校验；nnz 恒 BASE+2。方向 W[post, pre]。
  只碰 data/fly-data-learnand/（从 fly-data-depth20 复制）。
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
DD = os.path.join(ROOT, "data", "fly-data-learnand")        # 本次新建（唯一写的数据目录）
LOG_PATH = os.path.join(ROOT, "results", "p48_learnand.log")

STEPS = 320
TRAIN_STIM = 150              # 训练刺激窗（前 150 步）
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220（STEPS=320）
ETA = 2e-3                    # 学习率（[D] 解析选定）
W0_STRONG = 0.300             # 起点1：太强（单输入必误报）
W0_WEAK = 0.010               # 起点2：太弱（双输入必漏报）
BASE_NNZ = 25582997
EXPECT_NNZ = BASE_NNZ + 2     # 新增 W[D,X]、W[D,Y] 两条
CELL_TYPE = "KCab"
CHAIN_W = 30.0
MAX_TRIAL = 40                # 20 单 + 20 双交替
TRACE_N = 30

# 任务书已验证事实（[D] 用；[C] 段用 FlyBrain 实测复核）
GIVEN_DECAY = 0.818731
GIVEN_TONIC = 0.14
GIVEN_THR_S = 0.137564        # 单路连续跨阈
GIVEN_THR_D = 0.068782        # 双路对称每路阈（= 单路阈 / 2）

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

X = E[5]                      # 输入 X = E5
Y = E[10]                     # 输入 Y = E10
# 剪断 X→…→Y 的原生链 5 条（data→0，nnz 不变）：不剪则单刺激 X 时 Y 被链式点着，
# 单输入试次实际是双输入（P41/P46 已验证剪后通路独立）。
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # (pre, post)

# 真值表：(标签, 在场输入, 期望 D)
TRUTH = [("ON,ON", ("X", "Y"), True),
         ("ON,OFF", ("X",), False),
         ("OFF,ON", ("Y",), False),
         ("OFF,OFF", (), False)]

M_DECAY = GIVEN_DECAY
M_TONIC = GIVEN_TONIC
W_THR = None                  # 实测单路阈 (1-decay-tonic)/gain
W_THR_D = None                # 实测双路对称每路阈 = W_THR/2
D = None                      # AND 读出节点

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


def integrity():
    """终态完整性：nnz、两权重、剪边全 0、对照链边 +30。"""
    W = read_W(DD)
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
def stim_single(side):
    """单输入试次：只刺激一侧，前 TRAIN_STIM 步。"""
    nodes = [X] if side == "X" else [Y]

    def f(t):
        return nodes if t < TRAIN_STIM else None
    return f


def stim_dual(t):
    """双输入试次：X、Y 同时，前 TRAIN_STIM 步。"""
    if t < TRAIN_STIM:
        return [X, Y]
    return None


def stim_none(t):
    return None


# ────────────────────────────────────────────────────────── r(w) 解析模型
def r_model(w, steps=TRAIN_STIM):
    """连续源权重和为 w 时 D 的放电数（解析）。

    v ← v·decay + gain·w + tonic，放电阈 1.0、放电后 v 归零（P41 六点验证）。
    v_ss = (gain·w + tonic)/(1-decay)；v_ss ≤ 1 ⇒ 永不点火 ⇒ r=0。
    T = ceil(ln(1-1/v_ss)/ln(decay))；r = steps // T。
    """
    v_ss = (GAIN * w + M_TONIC) / (1.0 - M_DECAY)
    if v_ss <= 1.0:
        return 0
    T = int(math.ceil(math.log(1.0 - 1.0 / v_ss) / math.log(M_DECAY)))
    if T < 1:
        T = 1
    return steps // T


def pred_table(wX, wY):
    """4 组真值表的解析预测（测试窗 STEPS 步）。"""
    return [("ON,ON", r_model(wX + wY, STEPS) > 0),
            ("ON,OFF", r_model(wX, STEPS) > 0),
            ("OFF,ON", r_model(wY, STEPS) > 0),
            ("OFF,OFF", False)]


def predict_run(w0, eta=ETA):
    """误差驱动规则的解析递推（纯算术，不跑网络）：40 试次轨迹。"""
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


def solve_eta_adj(w0):
    """[ADJ] 失败预案：r_model 递推二分求 η_new（纯算术，未跑网络）。
    目标：末次误差 ≤ tr33（留 ≥7 试次干净尾）且终值进窗。"""
    def ok_eta(eta):
        rows = predict_run(w0, eta)
        le = max((h["k"] for h in rows if h["err"]), default=0)
        fx, fy = rows[-1]["wX1"], rows[-1]["wY1"]
        return (le <= MAX_TRIAL - 7
                and W_THR_D < fx < W_THR and W_THR_D < fy < W_THR)
    lo, hi = 1e-6, 1e-1
    if not ok_eta(hi):
        return float("nan")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if ok_eta(mid):
            hi = mid
        else:
            lo = mid
    return hi


# ────────────────────────────────────────────────────────── 真值表测试
def run_truth_table(tag, wX, wY):
    """4 组真值表（刺激持续 STEPS 步 = 输入在场；判 ON = 末窗 t≥220 ≥1 拍）。"""
    rows = []
    for name, present, exp in TRUTH:
        nodes = []
        if "X" in present:
            nodes.append(X)
        if "Y" in present:
            nodes.append(Y)

        def stim(t, _n=nodes):
            return _n if _n else None
        fb = load_fb(DD, f"{tag} {name}")
        r = run_sim(fb, stim, (X, Y, D))
        del fb
        gc.collect()
        late_D = sum(1 for t in range(LATE_T, STEPS) if D in r["per"][t])
        on = late_D >= 1
        late = {"X": sum(1 for t in range(LATE_T, STEPS) if X in r["per"][t]),
                "Y": sum(1 for t in range(LATE_T, STEPS) if Y in r["per"][t])}
        pres_ok = True
        for nm, node in (("X", X), ("Y", Y)):
            if nm in present:
                if late[nm] != STEPS - LATE_T:
                    pres_ok = False
            else:
                if r["counts"][node] != 0:
                    pres_ok = False
        ok = (on == exp) and pres_ok
        li = lock_info(r["times"][D])
        log(f"  ── {tag} {name}  期望 {'ON' if exp else 'OFF'}  "
            f"w_X={wX:.6f} w_Y={wY:.6f}   刺激 {len(nodes)} 路 × {DRIVE:g} 全程 {STEPS} 步")
        log(f"     D #{D}  首放 {(str(r['first'][D]) if D in r['first'] else '—'):>4s}  "
            f"总 {r['counts'][D]:>3d}  末窗 {late_D:>3d}/{STEPS - LATE_T}  "
            f"末电位 {r['v'][D]:.6f}  周期 {li['G']}  间隔 {li['gaps']}  "
            f"→ {'ON' if on else 'OFF'}（在场判据：末窗 ≥1 拍）"
            f"  {'✓' if on == exp else '✗'}")
        log(f"     X 总 {r['counts'][X]:>3d}/{STEPS} 末窗 {late['X']:>3d}/100   "
            f"Y 总 {r['counts'][Y]:>3d}/{STEPS} 末窗 {late['Y']:>3d}/100   "
            f"在场/缺席判据 {'✓' if pres_ok else '✗'}   "
            f"全脑 {r['total']:,}   耗时 {r['secs']:.1f}s")
        log(f"     D 时刻 {fmt_times(r['times'][D])}")
        log("     尾30 t=%d..%d" % (STEPS - TRACE_N, STEPS - 1))
        log("       X " + bits(r["per"], X, STEPS - TRACE_N, STEPS))
        log("       Y " + bits(r["per"], Y, STEPS - TRACE_N, STEPS))
        log("       D " + bits(r["per"], D, STEPS - TRACE_N, STEPS))
        rows.append(dict(name=name, present=present, exp=exp, on=on, ok=ok,
                         pres_ok=pres_ok, d_cnt=r["counts"][D], d_late=late_D,
                         v=r["v"][D], x_cnt=r["counts"][X], y_cnt=r["counts"][Y],
                         x_late=late["X"], y_late=late["Y"], total=r["total"],
                         d_times=list(r["times"][D])))
    return rows


def print_truth(tag, rows, wX, wY):
    log(f"  {tag}  w_X={wX:.6f}  w_Y={wY:.6f}")
    for t in rows:
        log(f"    {t['name']:<8s} 期望 {'ON' if t['exp'] else 'OFF'}  "
            f"实测 {'ON' if t['on'] else 'OFF'}  D总 {t['d_cnt']:>3d} "
            f"末窗 {t['d_late']:>3d} 末电位 {t['v']:.6f}  "
            f"X {t['x_cnt']:>3d}/末{t['x_late']:>3d}  Y {t['y_cnt']:>3d}/末{t['y_late']:>3d}  "
            f"{'✓' if t['ok'] else '✗'}")


# ────────────────────────────────────────────────────────── 训练
def train(tag, wX, wY):
    """交替 40 试次（奇=单 X/Y、偶=双）。返回 (hist, writes_ok)。"""
    hist = []
    writes_ok = True
    for k in range(1, MAX_TRIAL + 1):
        wX0, wY0 = wX, wY
        if k % 2 == 1:
            side = "X" if ((k - 1) // 2) % 2 == 0 else "Y"
            kind = "单" + side
            fb = load_fb(DD, f"{tag} tr{k:02d}")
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
            pred = r_model(wX0 if side == "X" else wY0)
            changed = [side] if err else []
        else:
            kind = "双"
            fb = load_fb(DD, f"{tag} tr{k:02d}")
            r = run_sim(fb, stim_dual, (X, Y, D))
            del fb
            gc.collect()
            rc = int(r["counts"][D])
            err = rc == 0                      # 期望 ON 却没放 = 漏报误差
            if err:                            # 误差驱动：两路同幅长
                wX = wX + ETA * TRAIN_STIM
                wY = wY + ETA * TRAIN_STIM
            pred = r_model(wX0 + wY0)
            changed = ["X", "Y"] if err else []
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
        # 更新文案
        if kind[0] == "单":
            if err and side == "X":
                upd = (f"w_X {wX0:.6f} → {wX:.6f}（-η·r={-ETA * rc:+.6f}，误差）  "
                       f"w_Y {wY0:.6f} 不动")
            elif err:
                upd = (f"w_Y {wY0:.6f} → {wY:.6f}（-η·r={-ETA * rc:+.6f}，误差）  "
                       f"w_X {wX0:.6f} 不动")
            else:
                upd = (f"w_X {wX0:.6f}、w_Y {wY0:.6f} 无误差不动")
        else:
            if err:
                upd = (f"w_X {wX0:.6f} → {wX:.6f}、w_Y {wY0:.6f} → {wY:.6f}"
                       f"（各 +η·150={ETA * TRAIN_STIM:+.6f}，误差）")
            else:
                upd = f"w_X {wX0:.6f}、w_Y {wY0:.6f} 无误差不动"
        wr = (f"  写盘{len(vres)}次 nnz={nnz_now:,} {'✓' if nnz_ok else '✗'}  "
              f"回读 {fmt_w(rb_now)} {'✓' if val_ok else '✗'}") if vres else "  未写盘（无误差）"
        log(f"     tr{k:02d} [{kind}试次] r={rc:<3d} 模型r={pred:<3d} "
            f"误差={'是' if err else '否'}  {upd}{wr}  "
            f"X={r['counts'][X]:<4d} Y={r['counts'][Y]:<4d}  ({r['secs']:.1f}s)")
        hist.append(dict(k=k, kind=kind, r=rc, model=pred, err=err,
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


# ────────────────────────────────────────────────────────── 判据评估
def evaluate(tag, hist, truth_final, blank, writes_ok, integ, wX_f, wY_f):
    """任务书 6 条判据。返回 (ok, core)。"""
    log("\n" + "═" * 104)
    log(f"[J] 判据（{tag}；η = {ETA:.3e}）")
    hr("═")

    # 判据1 解析预测先行
    c1 = (SIM_AT_D == 0)
    log(f"  判据1【解析预测先行】[D] 段写入时仿真计数 = {SIM_AT_D}（=0 ⇒ 位于日志首部、"
        f"任何 load_fb/仿真之前）：{'✓' if c1 else '✗'}")

    # 判据2 收敛：两类误差都消失（末 4 试次 = 单X+双+单Y+双，恰各查一遍）
    errs = [h for h in hist if h["err"]]
    last_err = max((h["k"] for h in errs), default=0)
    tail4 = hist[-4:]
    tail_clean = not any(h["err"] for h in tail4)
    c2 = tail_clean
    tail_desc = "、".join(f"tr{h['k']}{h['kind']} r={h['r']}" for h in tail4)
    log(f"  判据2【收敛·两类误差消失】末次误差 tr{last_err}；干净尾 "
        f"tr{last_err + 1}..{MAX_TRIAL}（{MAX_TRIAL - last_err} 试次）；"
        f"末4 试次 [{tail_desc}] 全无误差：{'✓' if c2 else '✗'}")

    # 判据3 终值在窗口
    c3 = (W_THR_D < wX_f < W_THR) and (W_THR_D < wY_f < W_THR)
    log(f"  判据3【终值在窗口】w_X={wX_f:.6f}  w_Y={wY_f:.6f}  "
        f"窗口 ({W_THR_D:.6f}, {W_THR:.6f})：{'✓' if c3 else '✗'}")

    # 判据4 真值表 4/4
    hits = sum(1 for t in truth_final if t["ok"])
    c4 = (hits == 4)
    det = "  ".join(f"{t['name']}→{'ON' if t['on'] else 'OFF'}"
                    f"（期望 {'ON' if t['exp'] else 'OFF'}）{'✓' if t['ok'] else '✗'}"
                    for t in truth_final)
    log(f"  判据4【真值表 4/4】{det}  = {hits}/4：{'✓' if c4 else '✗'}")

    # 判据5 误差驱动因果（逐条对账）
    n_serr = sum(1 for h in hist if h["kind"][0] == "单" and h["err"])
    n_dec = sum(1 for h in hist
                if h["wX1"] < h["wX0"] - 1e-15 or h["wY1"] < h["wY0"] - 1e-15)
    n_derr = sum(1 for h in hist if h["kind"] == "双" and h["err"])
    n_inc = sum(1 for h in hist
                if h["wX1"] > h["wX0"] + 1e-15 or h["wY1"] > h["wY0"] + 1e-15)
    per_ok = all(acct_ok(h) for h in hist)
    c5 = per_ok and (n_serr == n_dec) and (n_derr == n_inc)
    log(f"  判据5【误差驱动因果·逐条对账】单输入误报 {n_serr} 次 ⇔ 下调 {n_dec} 次："
        f"{'✓' if n_serr == n_dec else '✗'}   "
        f"双输入漏报 {n_derr} 次 ⇔ 上调 {n_inc} 次："
        f"{'✓' if n_derr == n_inc else '✗'}   "
        f"逐条 Δ=−η·r / +η·150 精确、无误差不动、交叉不动：{'✓' if per_ok else '✗'}"
        f"  ⇒ {'✓' if c5 else '✗'}")

    # 判据6 nnz 恒定、回读一致、空白对照 0
    bok = blank_ok(blank)
    c6 = bok and writes_ok and integ["ok"]
    log(f"  判据6【nnz·回读·空白】每次写盘 nnz 恒 {EXPECT_NNZ:,} 且回读一致："
        f"{'✓' if writes_ok else '✗'}   "
        f"终态完整性 nnz={integ['nnz']:,} 剪边全0={all(v is not None and abs(v) < 1e-12 for v in integ['cuts'])} "
        f"对照边={integ['ctrl']}：{'✓' if integ['ok'] else '✗'}   "
        f"空白全脑 {blank['total']:,}、D {blank['counts'][D]}（应 0）："
        f"{'✓' if bok else '✗'}  ⇒ {'✓' if c6 else '✗'}")

    ok = c1 and c2 and c3 and c4 and c5 and c6
    log(f"  ⇒ {tag} {'学成' if ok else '未学成'}"
        f"（末次误差 tr{last_err}，收敛于 tr{last_err + 1}；"
        f"终值 w_X={wX_f:.6f} w_Y={wY_f:.6f}；真值表 {hits}/4）")
    core = dict(c1=c1, c2=c2, c3=c3, c4=c4, c5=c5, c6=c6, ok=ok,
                last_err=last_err, conv=last_err + 1,
                n_serr=n_serr, n_dec=n_dec, n_derr=n_derr, n_inc=n_inc,
                wX_f=wX_f, wY_f=wY_f, hits=hits)
    return ok, core


def blank_ok(blank):
    return blank["total"] == 0 and blank["counts"][D] == 0


# ────────────────────────────────────────────────────────── 打印
def print_curve(hist, title, w0):
    log("\n" + "═" * 104)
    log(title)
    hr("═")
    log(f"  {'tr':>4s} {'试次':>5s} {'r':>4s} {'模型r':>5s} {'误差':>4s} │"
        f"{'w_X':>10s} {'Δw_X':>10s} │{'w_Y':>10s} {'Δw_Y':>10s}")
    log(f"  {'0':>4s} {'起点':>5s} {'—':>4s} {'—':>5s} {'—':>4s} │"
        f"{w0:>10.6f} {'—':>10s} │{w0:>10.6f} {'—':>10s}")
    for h in hist:
        dX = h["wX1"] - h["wX0"]
        dY = h["wY1"] - h["wY0"]
        log(f"  {h['k']:>4d} {h['kind']:>5s} {h['r']:>4d} {h['model']:>5d} "
            f"{('是' if h['err'] else '否'):>4s} │"
            f"{h['wX1']:>10.6f} {dX:>10.6f} │{h['wY1']:>10.6f} {dY:>10.6f}")


def diagnose(tag, hist, core):
    """40 试次未收敛的分层诊断（任务书：震荡 / 卡住 / 单调不够快）。"""
    log("\n  ⚠ 未收敛 —— 分层诊断（w 曲线见 [W]）")
    log("    最后 5 个试次：")
    for h in hist[-5:]:
        log(f"      tr{h['k']:02d} [{h['kind']}] r={h['r']} 模型r={h['model']} "
            f"误差={'是' if h['err'] else '否'}  "
            f"w_X={h['wX1']:.6f} w_Y={h['wY1']:.6f}")
    last_err = core["last_err"]
    tail_clean = last_err <= MAX_TRIAL - 4
    outside = not (W_THR_D < core["wX_f"] < W_THR
                   and W_THR_D < core["wY_f"] < W_THR)
    deltas = [(h["wX1"] - h["wX0"]) + (h["wY1"] - h["wY0"]) for h in hist[-12:]]
    signs = [1 if d > 1e-15 else (-1 if d < -1e-15 else 0) for d in deltas]
    signs = [s for s in signs if s != 0]
    flips = sum(1 for i in range(len(signs) - 1) if signs[i] != signs[i + 1])
    if flips >= 2:
        log("    层1 震荡：权重在窗口边界来回跳（上调/下调交替 ≥2 次）"
            "—— 检查单/双判据读法与 η 是否过大。")
        return
    if tail_clean and outside:
        log(f"    层2 卡住：末次误差 tr{last_err} 后两类误差已消失，但终值 "
            f"w_X={core['wX_f']:.6f} w_Y={core['wY_f']:.6f} 在窗口 "
            f"({W_THR_D:.6f}, {W_THR:.6f}) 之外 —— 逻辑上不应发生，"
            "发生了就是判据读法有 bug（单/双在场判据、末窗 t≥220 读法、r 统计窗）。")
        return
    if not tail_clean:
        eta_new = solve_eta_adj(W0_STRONG if core.get("w0", W0_STRONG) == W0_STRONG
                                else W0_WEAK)
        log(f"    层3 单调但不够快：误差仍在、权重单调逼近但 {MAX_TRIAL} 试次未到窗口。")
        log(f"    [ADJ] 解析求一次 η（r_model 递推二分，纯算术、未跑网络）："
            f"η_new = {eta_new:.6e}")
        log("    依据：[D] 同一递推式；目标 = 末次误差 ≤ tr33（留 ≥7 试次干净尾）"
            "且终值进窗；二分域 [1e-6, 1e-1]、80 次迭代。")
        return
    log("    （单项判据失败，详见上方 [J] 逐条）")


# ────────────────────────────────────────────────────────── [D] 解析预测
def write_D():
    global SIM_AT_D
    SIM_AT_D = SIM_N
    log("\n" + "═" * 104)
    log("[D] 解析预测（任何网络运行之前写入；不动点推导 + η 依据 + 两起点预测 + 失败预案）")
    hr("═")
    log(f"    本段写入时仿真计数 SIM = {SIM_AT_D}（必须 = 0 ⇒ 解析预测先行，判据1）")
    log("")
    log("    动力学（任务书已验证事实，[C] 段用 FlyBrain 实测复核）：")
    log("        v ← v·decay + gain·ΣW·s + tonic    decay=0.818731  tonic=0.1400  gain=0.3")
    log("        静息 v_rest = 0.772332    v_ss(w) = 0.772332 + 1.6550·w")
    log("        单路连续源跨阈 w > (1-decay-tonic)/gain = 0.137564")
    log("        双路（X、Y 同相、每步都到）阈值在和上：w_X + w_Y > 0.137564")
    log("        ⇒ 对称每路 > 0.068782   ⇒ AND 窗口（对称口径）(0.068782, 0.137564)")
    log("")
    log("    误差驱动规则（本次）：")
    log("        单输入试次（刺激 X 或 Y 一侧，期望 D OFF）：r > 0 = 单路过阈误报")
    log("            ⇒ 被刺激侧 w ← w − η·r；r == 0 ⇒ 不动")
    log("        双输入试次（X、Y 同时，期望 D ON）：r == 0 = 双路没点着漏报")
    log("            ⇒ w_X、w_Y 各 += η·150；r > 0 ⇒ 不动")
    log("        无误差 ⇒ 权重不动（nnz 恒定、逐条对账 = 判据5）")
    log("        单试次在 X/Y 两侧交替：任务书字面「只刺激 X」下 w_Y 永远得不到误差信号")
    log("        ⇒ 判据3（两路终值进窗）、判据4（OFF,ON→OFF）均不可达，与不动点推导")
    log("        （标量 w 收敛）矛盾；交替 + 误差归被刺激侧是与全部判据自洽的读法，")
    log("        且对称初值下每侧递推与下方标量推导是同一条轨迹。")
    log("")
    log("    不动点推导（对称标量 w，w_X = w_Y = w）：")
    log("        w ≥ 0.137564：单输入必误报（r > 0）⇒ 下调，直到 w < 0.137564")
    log("        w ≤ 0.068782：双输入必漏报（w_X+w_Y ≤ 0.137564 ⇒ r == 0）")
    log("            ⇒ 上调，直到 w > 0.068782")
    log("        0.068782 < w < 0.137564：单输入 r = 0（无误报）、")
    log("            双输入 2w > 0.137564 ⇒ r > 0（无漏报）⇒ 两类误差都消失 ⇒ 停止（不动点）")
    log("        ⇒ 窗口 (0.068782, 0.137564) 是该规则的不动点吸引域，")
    log("          从任何初值出发应收敛进窗口")
    log("        （中途非对称：单试次只动被刺激侧、双试次同幅同向，交替配对后回到对称；")
    log("          双试次判据只看和 w_X+w_Y，非对称不改变吸引性）")
    log("")
    log(f"    η = {ETA:g}（解析选定，非扫参）。依据：")
    log("        预算：40 试次 = 20 单（X/Y 交替 ⇒ 每侧 10 次）+ 20 双。")
    log("        下调侧（0.300 → <0.137564）用 r(w) 模型逐步递推（下表）：需 7 次单试次。")
    log("        越界防护：任一单试次步长 ≤ η·r_max = 0.002×18 = 0.036 < 窗宽 0.068782")
    log("            ⇒ 不可能整窗跳过；跨阈落点 ≥ 0.137564 − 0.036 = 0.101564 > 0.068782")
    log("            ⇒ 不会跌出下界。")
    log("        上调侧（0.010）：首个双试次 +η·150 = +0.300 ⇒ 0.010 → 0.310，")
    log("            随后同轨迹递推回窗（下表）。")
    log("")
    log("    η 对照（同一 r_model 递推，纯算术、不跑网络，非实验扫参）：")
    for w0c, nmc in ((W0_STRONG, "起点1 0.300"), (W0_WEAK, "起点2 0.010")):
        for eta_c in (1e-4, 1e-3, 2e-3, 4e-3):
            rows_c = predict_run(w0c, eta_c)
            le_c = max((h["k"] for h in rows_c if h["err"]), default=0)
            fxc, fyc = rows_c[-1]["wX1"], rows_c[-1]["wY1"]
            inw_c = (0.068782 < fxc < 0.137564) and (0.068782 < fyc < 0.137564)
            conv = inw_c and le_c < MAX_TRIAL
            log(f"        {nmc}  η={eta_c:g}: 末次误差 tr{le_c:<3d} 终值 {fxc:.6f} "
                f"窗口内 {'✓' if inw_c else '✗'}  40 试次收敛 {'✓' if conv else '✗'}"
                f"{'   ← 选取' if abs(eta_c - ETA) < 1e-12 else ''}")
    log("        （η=1e-4 下调侧 40 试次降不完 ⇒ 不取；η=4e-3 步长上界 0.072 > 窗宽，")
    log("          有整窗跨过的先验风险 ⇒ 不取；η=2e-3 两侧都收敛且步长上界 < 窗宽 ⇒ 选取）")
    log("")
    for w0, nm in ((W0_STRONG, "起点1 w0=0.300（太强，单输入必误报 → 下调）"),
                   (W0_WEAK, "起点2 w0=0.010（太弱，双输入必漏报 → 上调）")):
        rows = predict_run(w0, ETA)
        log(f"    {nm} —— 预测轨迹（r_model 精确递推，仅列有误差/有更新的试次）：")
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
        inw = (0.068782 < fx < 0.137564) and (0.068782 < fy < 0.137564)
        log(f"        ⇒ 末次误差试次 tr{last_err}；干净尾 tr{last_err + 1}..{MAX_TRIAL}"
            f"（{MAX_TRIAL - last_err} 试次）；终值 w_X={fx:.6f} w_Y={fy:.6f} "
            f"∈ 窗口 {'✓' if inw else '✗'} ⇒ "
            f"预测{'收敛（学成）' if inw and last_err < MAX_TRIAL else '不收敛'}")
        seq_s = [h["r"] for h in rows if h["kind"][0] == "单"]
        seq_d = [h["r"] for h in rows if h["kind"] == "双"]
        log(f"        预测 r 序列：单 {seq_s}")
        log(f"                     双 {seq_d}")
        log("")
    log("    起点真值表预测（训练前）：")
    for w0, nm in ((W0_STRONG, "起点1 0.300"), (W0_WEAK, "起点2 0.010")):
        tp = pred_table(w0, w0)
        hits = sum(1 for (n, p), (_, _, exp) in zip(tp, TRUTH) if p == exp)
        detail = "  ".join(f"{n}→{'ON' if p else 'OFF'}"
                           f"{'✓' if p == exp else '✗'}"
                           for (n, p), (_, _, exp) in zip(tp, TRUTH))
        log(f"        {nm}: {detail}  = {hits}/4")
    log("    终态预测（两起点均收敛到 ~0.134 后）：")
    log("        ON,ON→ON（2×0.134 > 0.1376 点火）、ON,OFF→OFF、OFF,ON→OFF、"
        "OFF,OFF→OFF = 4/4")
    log("")
    log("    失败预案（40 试次未收敛时的分层诊断；任务书允许按 [ADJ] 方式解析求一次 η）：")
    log("        层1 震荡：权重在窗口边界来回跳（上调/下调交替 ≥2 次）")
    log("            —— 检查单/双判据读法与 η 是否过大")
    log("        层2 卡住：误差已消失但终值在窗口外 —— 逻辑上不应发生，")
    log("            发生了就是判据读法有 bug（单/双在场判据、末窗 t≥220 读法、r 统计窗）")
    log("        层3 单调但不够快：误差仍在、单调逼近 —— 用 r_model 递推二分解析求 η_new")
    log("            （目标：末次误差 ≤ tr33、留 ≥7 试次干净尾、终值进窗；纯算术，未跑网络）")


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P48  误差驱动学习学出 AND 窗口：把权重放在窗口外，让试次误差自己拉进来")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"X=E5(#{X})  Y=E10(#{Y})  D=新读出(KCab)  初始 W[D,X]=W[D,Y]=w0（对称）")
    log(f"训练：交替 40 试次（奇=单输入 X/Y 交替 −η·r / 偶=双输入 +η·150）  η={ETA:g}  "
        f"刺激 {TRAIN_STIM} 步跑 {STEPS} 步")
    log(f"起点1 w0={W0_STRONG:g}（太强）  起点2 w0={W0_WEAK:g}（太弱）  "
        f"窗口 ({GIVEN_THR_D:g}, {GIVEN_THR_S:g})")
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
    global D, W_THR, W_THR_D, M_DECAY, M_TONIC

    # ─────────────────────────────── [D] 解析预测（最先写，任何运行之前）
    write_D()

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-learnand（从 fly-data-depth20 复制；本次唯一写的数据目录）")
    if os.path.isdir(DD):
        for _ in range(5):
            try:
                shutil.rmtree(DD)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-learnand")
    os.makedirs(DD, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DD, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DD, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DD, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验 + 选 AND 节点 D
    log("\n[A] 读基线 W，校验 nnz；选 AND 节点 D（KCab 选法，沿用 P36/P41/P46）")
    W0 = read_W(DD)
    nnz_base_ok = W0.nnz == BASE_NNZ
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if nnz_base_ok else '✗'}")
    if not nnz_base_ok:
        log("    ✗ 基线 nnz 不符，终止")
        return False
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
    safe = []
    for c in cand:
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
        if mx < 0.130:
            wmax_out[c] = mx
            safe.append(c)
    safe.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
    log(f"    {CELL_TYPE} {len(members):,} 个；有原生边剔除 {n_clash:,} 个；"
        f"合格 {len(cand):,} 个；max|w|<0.130 的 {len(safe):,} 个")
    if not safe:
        log("    ✗ 无合格读出节点，终止")
        return False
    D = int(safe[0])
    log(f"    ⇒ D = #{D}  out_deg={int(out_deg[D])}  in_deg={int(in_deg[D])}  "
        f"max|w|={wmax_out[D]:.6f}")
    d_free = (all(edge_val(W0, x, D) is None and edge_val(W0, D, x) is None
                  for x in chain_nodes)
              and edge_val(W0, D, D) is None)
    log(f"    D 与 X/Y 及全部 E/I 双向无原生边、无自接边：{'✓' if d_free else '✗'}")

    # ─────────────────────────────── [B] 接线（唯一一次结构性改动）
    log("\n[B] 接线（读 CSR → 改 data → save → 回读校验）")
    Wn = add_edges(W0, [(X, D, W0_STRONG), (Y, D, W0_STRONG)])
    nnz_add_ok = Wn.nnz == EXPECT_NNZ
    log(f"    ① 新增 W[D,X]={W0_STRONG:g}、W[D,Y]={W0_STRONG:g}：{BASE_NNZ:,} + 2 = "
        f"{EXPECT_NNZ:,}  实测 {Wn.nnz:,}  {'✓' if nnz_add_ok else '✗'}"
        f"（起点1 初值：双侧对称、故意太强）")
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
    log(f"    ② 剪 X→Y 原生链 {len(CUT_EDGES)} 条（W[E6,E5]…W[E10,E9] data→0，"
        f"原值 +{CHAIN_W:g}）：nnz {'不变 ✓' if nnz_cut_ok else '变了 ✗'}   "
        f"原值全 +{CHAIN_W:g}：{'✓' if cut_ok else '✗ ' + '; '.join(cut_detail)}")
    log("      理由：不剪则单刺激 X 时 Y 被链式点着（P41 实测 t≈5 起），"
        "单输入试次实际是双输入、被刺激侧误报判据失效。")
    sz = save_W(DD, Wn)
    del Wn
    gc.collect()
    Wv = read_W(DD)
    rb = dict(nnz=int(Wv.nnz),
              wdx=edge_val(Wv, X, D),
              wdy=edge_val(Wv, Y, D),
              cuts=[edge_val(Wv, pre, post) for pre, post in CUT_EDGES],
              ctrl=edge_val(Wv, E[10], E[11]))
    del Wv
    rb_ok = (rb["nnz"] == EXPECT_NNZ
             and rb["wdx"] is not None and abs(rb["wdx"] - W0_STRONG) < 1e-6
             and rb["wdy"] is not None and abs(rb["wdy"] - W0_STRONG) < 1e-6
             and all(v is not None and abs(v) < 1e-12 for v in rb["cuts"])
             and rb["ctrl"] is not None and abs(rb["ctrl"] - CHAIN_W) < 1e-3)
    log(f"    ③ 回读校验：nnz={rb['nnz']:,}（期望 {EXPECT_NNZ:,}）  "
        f"W[D,X]={rb['wdx']}  W[D,Y]={rb['wdy']}  "
        f"剪后 5 条={rb['cuts']}  对照 W[E11,E10]={rb['ctrl']:+g}  {'✓' if rb_ok else '✗'}")
    log(f"    写盘 {sz / 1e6:.1f} MB；此后训练中每次改权重只改 data 值，"
        f"nnz 恒 {EXPECT_NNZ:,}")

    # ─────────────────────────────── [C] 加载 / 模型参数 / 空白对照
    log("\n[C] 加载 FlyBrain，fb 回读自检 + 空白对照（不刺激任何东西）")
    fb = load_fb(DD, "接线后")
    fbx = fb_edge(fb, D, X)
    fby = fb_edge(fb, D, Y)
    fbcut = [fb_edge(fb, post, pre) for pre, post in CUT_EDGES]
    fbctrl = fb_edge(fb, E[11], E[10])
    fb_ok = (isinstance(fbx, float) and abs(fbx - W0_STRONG) < 1e-6
             and isinstance(fby, float) and abs(fby - W0_STRONG) < 1e-6
             and all((v == 0.0 or v is None) for v in fbcut)
             and isinstance(fbctrl, float) and abs(fbctrl - CHAIN_W) < 1e-3)
    log(f"        fb_edge(post=D, pre=X)={fbx}（应 {W0_STRONG:g}）  "
        f"fb_edge(post=D, pre=Y)={fby}（应 {W0_STRONG:g}）  "
        f"剪后 5 条={fbcut}  未剪链边 {fbctrl}（应 +{CHAIN_W:g}）  {'✓' if fb_ok else '✗'}")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank1 = run_sim(fb, stim_none, (X, Y, D))
    M_DECAY = float(fb.decay)
    M_TONIC = float(fb.tonic)
    W_THR = (1.0 - M_DECAY - M_TONIC) / GAIN
    W_THR_D = 0.5 * W_THR
    del fb
    gc.collect()
    log(f"        空白跑 {STEPS} 步：全脑放电 {blank1['total']:,}  "
        f"X {blank1['counts'][X]}  Y {blank1['counts'][Y]}  D {blank1['counts'][D]}  "
        f"末电位 {blank1['v'][D]:.6f}  耗时 {blank1['secs']:.1f}s")
    log(f"        空白对照 D=0 且全脑静默：{'✓' if blank_ok(blank1) else '✗'}")
    log(f"        实测 decay={M_DECAY:.6f}（任务书 {GIVEN_DECAY}）  "
        f"tonic={M_TONIC:.4f}（{GIVEN_TONIC}）  gain={GAIN:g}")
    log(f"        实测单路阈 W_THR=(1-decay-tonic)/gain={W_THR:.6f}"
        f"（任务书 {GIVEN_THR_S}）  双路每路阈 {W_THR_D:.6f}"
        f"（任务书 {GIVEN_THR_D}）")
    param_ok = (abs(M_DECAY - GIVEN_DECAY) < 1e-6
                and abs(M_TONIC - GIVEN_TONIC) < 1e-6
                and abs(W_THR - GIVEN_THR_S) < 1e-5)
    log(f"        实测与任务书已验证事实一致：{'✓' if param_ok else '✗'}")
    if abs(W_THR - GIVEN_THR_S) > 1e-4:
        log("    ✗ 实测阈与任务书事实偏差过大，[D] 预测失效，终止")
        return False

    # ─────────────────────────────── [S1] 起点1 真值表（训练前）
    log("\n" + "═" * 104)
    log(f"[S1] 起点1 真值表（w0={W0_STRONG:g} 太强；[D] 预测 2/4：两个单输入档误报）")
    hr("═")
    truth_s1 = run_truth_table("起点1", W0_STRONG, W0_STRONG)
    print_truth("起点1", truth_s1, W0_STRONG, W0_STRONG)

    # ─────────────────────────────── [F1] 训练起点1
    log("\n" + "═" * 104)
    log(f"[F1] 训练起点1（w0={W0_STRONG:g}，η={ETA:g}）：40 试次交替"
        "（奇=单 X/Y、偶=双），逐条对账 + 每次写盘 nnz/回读")
    hr("═")
    hist1, writes1 = train("起点1训练", W0_STRONG, W0_STRONG)
    print_curve(hist1, "[W1] 起点1 w 曲线（太强 → 误差驱动下调进窗口）", W0_STRONG)
    Wf = read_W(DD)
    wX1f = float(edge_val(Wf, X, D))
    wY1f = float(edge_val(Wf, Y, D))
    del Wf
    gc.collect()
    integ1 = integrity()

    # ─────────────────────────────── [T1] 起点1 终态真值表
    log("\n" + "═" * 104)
    log("[T1] 起点1 训练后 4 组真值表")
    hr("═")
    truth_f1 = run_truth_table("起点1终态", wX1f, wY1f)
    print_truth("起点1终态", truth_f1, wX1f, wY1f)

    ok1, core1 = evaluate("起点1", hist1, truth_f1, blank1, writes1,
                          integ1, wX1f, wY1f)
    if not ok1:
        core1["w0"] = W0_STRONG
        diagnose("起点1", hist1, core1)

    # ─────────────────────────────── [R] 复位到起点2 + 空白
    log("\n" + "═" * 104)
    log(f"[R] 复位两权重到起点2 w0={W0_WEAK:g}（nnz 自检 + 回读），空白对照")
    hr("═")
    v1 = write_edge(X, D, W0_WEAK, EXPECT_NNZ)
    v2 = write_edge(Y, D, W0_WEAK, EXPECT_NNZ)
    integ_r = integrity()
    reset_ok = (v1["ok"] and v2["ok"] and integ_r["ok"]
                and integ_r["wX"] is not None
                and abs(integ_r["wX"] - W0_WEAK) < 1e-6
                and integ_r["wY"] is not None
                and abs(integ_r["wY"] - W0_WEAK) < 1e-6)
    log(f"    复位回读：W[D,X]={v1['got']}  W[D,Y]={v2['got']}  "
        f"nnz={integ_r['nnz']:,}  剪边={integ_r['cuts']}  对照={integ_r['ctrl']:+g}  "
        f"{'✓' if reset_ok else '✗'}")
    fb = load_fb(DD, "复位后")
    blank2 = run_sim(fb, stim_none, (X, Y, D))
    del fb
    gc.collect()
    log(f"    复位后空白跑：全脑 {blank2['total']:,}  D {blank2['counts'][D]}  "
        f"{'✓' if blank_ok(blank2) else '✗'}")

    # ─────────────────────────────── [S2] 起点2 真值表（训练前）
    log("\n" + "═" * 104)
    log(f"[S2] 起点2 真值表（w0={W0_WEAK:g} 太弱；[D] 预测 3/4：仅 ON,ON 漏报）")
    hr("═")
    truth_s2 = run_truth_table("起点2", W0_WEAK, W0_WEAK)
    print_truth("起点2", truth_s2, W0_WEAK, W0_WEAK)

    # ─────────────────────────────── [F2] 训练起点2
    log("\n" + "═" * 104)
    log(f"[F2] 训练起点2（w0={W0_WEAK:g}，η={ETA:g}）：40 试次交替"
        "（奇=单 X/Y、偶=双），逐条对账 + 每次写盘 nnz/回读")
    hr("═")
    hist2, writes2 = train("起点2训练", W0_WEAK, W0_WEAK)
    print_curve(hist2, "[W2] 起点2 w 曲线（太弱 → 误差驱动上调进窗口）", W0_WEAK)
    Wf = read_W(DD)
    wX2f = float(edge_val(Wf, X, D))
    wY2f = float(edge_val(Wf, Y, D))
    del Wf
    gc.collect()
    integ2 = integrity()

    # ─────────────────────────────── [T2] 起点2 终态真值表
    log("\n" + "═" * 104)
    log("[T2] 起点2 训练后 4 组真值表")
    hr("═")
    truth_f2 = run_truth_table("起点2终态", wX2f, wY2f)
    print_truth("起点2终态", truth_f2, wX2f, wY2f)

    ok2, core2 = evaluate("起点2", hist2, truth_f2, blank2, writes2,
                          integ2, wX2f, wY2f)
    if not ok2:
        core2["w0"] = W0_WEAK
        diagnose("起点2", hist2, core2)

    # ─────────────────────────────── [K] 判定
    hr("═")
    all_ok = ok1 and ok2
    log(f"[K] 判定：误差驱动学习学出 AND 窗口 "
        f"{'成立（学成）' if all_ok else '不成立 / 有未通过项'}（η = {ETA:g}）")
    for nm, okx, corex, tf in (("起点1 0.300", ok1, core1, truth_f1),
                               ("起点2 0.010", ok2, core2, truth_f2)):
        log(f"    {nm}：判据1 解析先行 {'✓' if corex['c1'] else '✗'}  "
            f"判据2 收敛 {'✓' if corex['c2'] else '✗'}（末次误差 tr{corex['last_err']}）  "
            f"判据3 窗口 {'✓' if corex['c3'] else '✗'}  "
            f"判据4 真值表 {corex['hits']}/4 {'✓' if corex['c4'] else '✗'}  "
            f"判据5 对账 {'✓' if corex['c5'] else '✗'}  "
            f"判据6 nnz/回读/空白 {'✓' if corex['c6'] else '✗'}  ⇒ "
            f"{'学成' if okx else '未学成'}")
        log(f"        单输入误报 {corex['n_serr']} 次 ⇔ 下调 {corex['n_dec']} 次；"
            f"双输入漏报 {corex['n_derr']} 次 ⇔ 上调 {corex['n_inc']} 次；"
            f"终值 w_X={corex['wX_f']:.6f} w_Y={corex['wY_f']:.6f}")
        log(f"        真值表：" + "  ".join(
            f"{t['name']}→{'ON' if t['on'] else 'OFF'}{'✓' if t['ok'] else '✗'}"
            for t in tf))
    if not all_ok:
        log("    未通过项诊断见上方分层行（[W] 曲线、[J] 逐条）")
    hr("═")
    log(f"输出：{LOG_PATH}")
    log("数据：data/fly-data-learnand/（本次唯一新建目录；其他 data 目录未碰）")
    log("═" * 104)
    return all_ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
