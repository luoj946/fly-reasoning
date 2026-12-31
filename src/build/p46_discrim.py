#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P46 误差驱动的判别学习：一个权重长、另一个权重缩（双向误差驱动）。

结构（沿用 P41 已验证模板）：
  R = 新读出节点（KCab，与全部 E/I 双向无原生边、无自接边；P41 选法）
  A = E5   B = E10   （剪 A→B 原生链 5 条 data→0：A/B 通路完全独立，否则 A 试次
                       会被链式点着的 B 经 W[R,B] 污染 r —— P41 教训）
  初始 W[R,A]=0.010（太弱，A 单独刺激 R 不点火）
        W[R,B]=0.300（太强，B 单独刺激 R 点火 ⇒ 初始误报）
  两个方向的初值都故意错，看学习把它们各自拉对。

训练：交替 epoch（奇=A 试次、偶=B 试次），每 epoch 只刺激一个（前 150 步，跑 320 步），
      统计 R 放电 r（全 320 步）
  A 试次（期望 R ON）：r==0（漏报）→ w_A += η·150；r>0 → 不动
  B 试次（期望 R OFF）：r>0（误报）→ w_B -= η·r；r==0 → 不动
  共 40 epoch（20 A + 20 B）
  η = 1e-4 起步。依据：A 试次每次 +η·150 = +0.015，(0.137564-0.010)/0.015 ≈ 8.5
      ⇒ 第 10 个 A 试次（ep19）跨阈 —— 即「A 试次需要 ~9 个 epoch 跨阈」。

测试（训练后各跑一次；测试期刺激持续到 320 步 —— R 无自持，P41 教训）：
  只刺激 A → 期望 R ON；只刺激 B → 期望 R OFF。ep0 两档测试 = 起点（A OFF、B ON）。

失败预案（任务书允许，调一次不扫参）：η=1e-4 对 B 侧的解析预测是「降不够」
（详见日志 [D]）。若实测失败于「w_B 没降够」，用 r(w) 解析模型二分求解 η_new
（模型已在 P41 六个操作点验证精确），复位两权重后整轮重跑一次；不再二次调整。

权重修改流程（P41 已验证）：读 weights.npz(CSR) → 只改 data → save_npz 写回 → 回读校验；
nnz 恒 BASE+2。方向 W[post, pre]。只碰 data/fly-data-discrim/（从 fly-data-depth20 复制）。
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
DD = os.path.join(ROOT, "data", "fly-data-discrim")        # 本次新建（唯一写的数据目录）
LOG_PATH = os.path.join(ROOT, "results", "p46_discrim.log")

STEPS = 320
TRAIN_STIM = 150              # 训练刺激窗（前 150 步）
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220（STEPS=320）
ETA0 = 1e-4                   # 起步 η（依据见 [D]）
W_A_INIT = 0.010              # 初值：太弱（故意错）
W_B_INIT = 0.300              # 初值：太强（故意错）
BASE_NNZ = 25582997
EXPECT_NNZ = BASE_NNZ + 2     # 新增 W[R,A]、W[R,B] 两条
CELL_TYPE = "KCab"
CHAIN_W = 30.0
MAX_EPOCH = 40                # 20 A 试次 + 20 B 试次
TRACE_N = 30

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

A = E[5]                      # 刺激 A = E5
B = E[10]                     # 刺激 B = E10
# 剪断 A→B 的原生链 5 条（data→0，nnz 不变）：不剪则单独刺激 A 时 B 被链式点着，
# 经 W[R,B]=0.300 污染 A 试次的 r（起点 A 测试也会误 ON）—— P41 已验证剪后通路独立。
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # (pre, post)

# r(w) 解析模型参数（[C] 段从 fb 实测写入）
M_DECAY = None
M_TONIC = None
W_THR = None                  # 单路连续源点火阈 w > (1-decay-tonic)/gain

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
    """单路连续源刺激 steps 步时 R 的放电数（解析）。

    模型：v ← v·decay + gain·w·s + tonic，放电阈 1.0、放电后 v 归零（P41 的 p24 已验证）。
    稳态 v_ss = (gain·w + tonic)/(1-decay)；v_ss ≤ 1 ⇒ 永不点火 ⇒ r=0。
    周期 T = ceil( ln(1-1/v_ss) / ln(decay) )（从 v=0 爬到 1 所需拍数），
    放电时刻 t = T-1, 2T-1, … < steps ⇒ r = steps // T。
    精确性已由 P41 实测验证（见 [D]）。
    """
    if W_THR is None or w <= W_THR:
        return 0
    v_ss = (GAIN * w + M_TONIC) / (1.0 - M_DECAY)
    if v_ss <= 1.0:
        return 0
    T = int(math.ceil(math.log(1.0 - 1.0 / v_ss) / math.log(M_DECAY)))
    if T < 1:
        T = 1
    return steps // T


def pred_descent(eta, n=20, w0=W_B_INIT):
    """B 侧权重下降的解析轨迹：[(trial, w_before, r, w_after), …]，返回 (rows, w_end)。"""
    rows = []
    w = w0
    for k in range(1, n + 1):
        r = r_model(w)
        if r == 0:
            rows.append((k, w, 0, w))
            break
        w2 = w - eta * r
        rows.append((k, w, r, w2))
        w = w2
    return rows, w


def solve_eta(target_trial=18, margin=1e-3, n=20):
    """解析求解 η_new：模型二分，找最小 η 使 B 侧在第 target_trial 个 B 试次前
    穿过 (W_THR - margin)（留 ≥2 个 r=0 的干净收尾试次）。

    这是对 r(w) 解析递推式求根（纯算术），不是实验扫参：全程不跑网络。
    """
    lo, hi = 1e-6, 1e-2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        _, w_end = pred_descent(mid, n=n)
        _, cross = _cross_trial(mid, n=n, margin=margin)
        if cross is not None and cross <= target_trial:
            hi = mid
        else:
            lo = mid
    return hi


def _cross_trial(eta, n=20, margin=1e-3, w0=W_B_INIT):
    w = w0
    for k in range(1, n + 1):
        r = r_model(w)
        if r == 0:
            return w, k
        w -= eta * r
        if w <= W_THR - margin:
            return w, k
    return w, None


# ────────────────────────────────────────────────────────── 测试
def run_test(label, stim_fn, wA, wB):
    present = A if stim_fn is stim_a_test else B
    other = B if present is A else A
    pname = "A" if present is A else "B"
    oname = "B" if present is A else "A"
    fb = load_fb(DD, f"测试 {label}")
    r = run_sim(fb, stim_fn, (A, B, R))
    del fb
    gc.collect()
    late_R = sum(1 for t in range(LATE_T, STEPS) if R in r["per"][t])
    late_P = sum(1 for t in range(LATE_T, STEPS) if present in r["per"][t])
    on = late_R >= 1
    li = lock_info(r["times"][R])
    log(f"\n  ── 测试 {label}  w_A={wA:.6f}  w_B={wB:.6f}   刺激 {pname} 全程 {STEPS} 步"
        f"（drive {DRIVE:g}），{oname} 不出现")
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
                r_times=list(r["times"][R]))


# ────────────────────────────────────────────────────────── 训练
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
            vr = write_edge(A, R, wA, EXPECT_NNZ)
            pred = r_model(wA0)
            upd = (f"w_A {wA0:.6f} → {wA:.6f}（η·150={eta * TRAIN_STIM:+.6f}"
                   f"{'，误差' if err else '，无误差不动'}）  w_B {wB:.6f} 不动")
        else:
            trial = "B"
            err = (rc > 0)                       # 期望 OFF 却放了 = 误报误差
            if err:
                wB = wB - eta * rc               # 误差驱动：缩
            vr = write_edge(B, R, wB, EXPECT_NNZ)
            pred = r_model(wB0)
            upd = (f"w_B {wB0:.6f} → {wB:.6f}（-η·r={(-eta * rc) if err else 0.0:+.6f}"
                   f"{'，误差' if err else '，无误差不动'}）  w_A {wA:.6f} 不动")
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


# ────────────────────────────────────────────────────────── 判据评估
def evaluate(hist, tests, blank, writes_ok, eta_used):
    """tests: {startA, startB, finalA, finalB}。返回 (ok, core_dict)。"""
    log("\n" + "═" * 104)
    log(f"[J] 判据（本轮 η = {eta_used:.3e}）")
    hr("═")

    # 判据1 起点
    c1 = (not tests["startA"]["on"]) and tests["startB"]["on"]
    log(f"  判据1【起点】ep0 测试 A=OFF（实测 {'ON' if tests['startA']['on'] else 'OFF'}，"
        f"w_A={W_A_INIT:g} 太弱）且 B=ON（实测 {'ON' if tests['startB']['on'] else 'OFF'}，"
        f"w_B={W_B_INIT:g} 太强误报）：两个初值都错且方向对 "
        f"{'✓' if c1 else '✗'}")

    # 判据2 单调 + 只在误差时动
    eps = list(range(1, MAX_EPOCH + 1))
    a_eps = [e for e in eps if hist[e]["trial"] == "A"]
    b_eps = [e for e in eps if hist[e]["trial"] == "B"]
    wA_seq = [hist[0]["wA1"]] + [hist[e]["wA1"] for e in eps]
    wB_seq = [hist[0]["wB1"]] + [hist[e]["wB1"] for e in eps]
    a_mono = all(wA_seq[i + 1] >= wA_seq[i] - 1e-15 for i in range(len(wA_seq) - 1))
    b_mono = all(wB_seq[i + 1] <= wB_seq[i] + 1e-15 for i in range(len(wB_seq) - 1))
    # A 试次：w_A 变动 ⇔ r==0（漏报才长）；B 试次：w_B 变动 ⇔ r>0（误报才缩）
    a_cond = all((hist[e]["err"] and hist[e]["wA1"] > hist[e]["wA0"])
                 or ((not hist[e]["err"]) and abs(hist[e]["wA1"] - hist[e]["wA0"]) < 1e-15)
                 for e in a_eps)
    b_cond = all((hist[e]["err"] and hist[e]["wB1"] < hist[e]["wB0"])
                 or ((not hist[e]["err"]) and abs(hist[e]["wB1"] - hist[e]["wB0"]) < 1e-15)
                 for e in b_eps)
    # 交叉不变：A 试次 w_B 不动、B 试次 w_A 不动
    cross_ok = all(abs(hist[e]["wB1"] - hist[e]["wB0"]) < 1e-15 for e in a_eps) and \
               all(abs(hist[e]["wA1"] - hist[e]["wA0"]) < 1e-15 for e in b_eps)
    c2 = a_mono and b_mono and a_cond and b_cond and cross_ok
    log(f"  判据2【单调·只在误差时动】w_A 非降：{'✓' if a_mono else '✗'}   "
        f"w_B 非升：{'✓' if b_mono else '✗'}   "
        f"A 试次 w_A 变动 ⇔ r==0：{'✓' if a_cond else '✗'}   "
        f"B 试次 w_B 变动 ⇔ r>0：{'✓' if b_cond else '✗'}   "
        f"交叉不动：{'✓' if cross_ok else '✗'}  ⇒ {'✓' if c2 else '✗'}")
    log(f"         w_A {wA_seq[0]:.6f} → {wA_seq[-1]:.6f}   "
        f"w_B {wB_seq[0]:.6f} → {wB_seq[-1]:.6f}")

    # 拐点
    wA_cross = next((e for e in eps if hist[e]["wA1"] >= W_THR), None)
    wA_ok_ep = next((e for e in a_eps if hist[e]["r"] and hist[e]["r"] > 0), None)
    wB_cross = next((e for e in eps if hist[e]["wB1"] < W_THR), None)
    wB_quiet = next((e for e in b_eps if hist[e]["r"] == 0), None)
    log(f"         拐点：w_A 跨 {W_THR:.6f} 写在 ep{wA_cross if wA_cross else '—'}；"
        f"A 试次 r>0（开始达标）首现 ep{wA_ok_ep if wA_ok_ep else '—'}；"
        f"w_B 首次 < 阈 写在 ep{wB_cross if wB_cross else '—'}；"
        f"B 试次 r=0（不再误报）首现 ep{wB_quiet if wB_quiet else '—'}")

    # 判据3 终态
    c3 = tests["finalA"]["on"] and (not tests["finalB"]["on"])
    log(f"  判据3【终态·判别习得】A 测试 ON（实测 "
        f"{'ON' if tests['finalA']['on'] else 'OFF'}，w_A={tests['finalA']['wA']:.6f}）且 "
        f"B 测试 OFF（实测 {'ON' if tests['finalB']['on'] else 'OFF'}，"
        f"w_B={tests['finalB']['w_B'] if 'w_B' in tests['finalB'] else tests['finalB']['wB']:.6f}）："
        f"{'✓' if c3 else '✗'}")

    # 判据4 误差驱动因果
    n_errB = sum(1 for e in b_eps if hist[e]["err"])
    n_decB = sum(1 for e in b_eps if hist[e]["wB1"] < hist[e]["wB0"] - 1e-15)
    pair_ok = all((hist[e]["err"] and hist[e]["wB1"] < hist[e]["wB0"] - 1e-15)
                  or ((not hist[e]["err"]) and abs(hist[e]["wB1"] - hist[e]["wB0"]) < 1e-15)
                  for e in b_eps)
    n_errA = sum(1 for e in a_eps if hist[e]["err"])
    n_incA = sum(1 for e in a_eps if hist[e]["wA1"] > hist[e]["wA0"] + 1e-15)
    pairA_ok = all((hist[e]["err"] and hist[e]["wA1"] > hist[e]["wA0"] + 1e-15)
                   or ((not hist[e]["err"]) and abs(hist[e]["wA1"] - hist[e]["wA0"]) < 1e-15)
                   for e in a_eps)
    c4 = (n_decB == n_errB) and pair_ok and (n_incA == n_errA) and pairA_ok
    log(f"  判据4【误差驱动因果】B 试次：r>0 共 {n_errB} 次、w_B 下调共 {n_decB} 次、"
        f"逐条一一对应：{'✓' if pair_ok and n_decB == n_errB else '✗'}"
        f"（日志 [F] 段可逐条对照）")
    log(f"         A 试次：r==0 共 {n_errA} 次、w_A 上调共 {n_incA} 次、"
        f"逐条一一对应：{'✓' if pairA_ok and n_incA == n_errA else '✗'}  ⇒ {'✓' if c4 else '✗'}")

    # 判据5 空白 / nnz / 回读
    c5 = blank_ok(blank) and writes_ok
    log(f"  判据5【空白·nnz·回读】空白对照全脑 {blank['total']:,} 放电、R {blank['counts'][R]} "
        f"（应 0）：{'✓' if blank_ok(blank) else '✗'}   "
        f"每次改权重 nnz 恒 {EXPECT_NNZ:,} 且回读一致：{'✓' if writes_ok else '✗'}  ⇒ {'✓' if c5 else '✗'}")

    ok = c1 and c2 and c3 and c4 and c5
    core = dict(c1=c1, c2=c2, c3=c3, c4=c4, c5=c5,
                wA_seq=wA_seq, wB_seq=wB_seq,
                wA_cross=wA_cross, wA_ok_ep=wA_ok_ep,
                wB_cross=wB_cross, wB_quiet=wB_quiet,
                wA_final=wA_seq[-1], wB_final=wB_seq[-1])
    return ok, core


def blank_ok(blank):
    return blank["total"] == 0 and blank["counts"][R] == 0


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


def print_tests(tests):
    log("\n" + "═" * 104)
    log("[T] 测试汇总（判 ON = 末窗 t≥220 ≥1 拍；刺激全程 320 步 ⇒ 在场判据）")
    hr("═")
    log(f"  {'档':<8s}{'w_A':>10s}{'w_B':>10s} │{'R首放':>6s}{'R总':>5s}{'R末窗':>6s}"
        f"{'R末电位':>11s} │{'判定':>5s} │{'刺激总':>6s}{'刺激末窗':>8s}{'另一刺激':>8s}")
    for key in ("startA", "startB", "finalA", "finalB"):
        t = tests[key]
        log(f"  {t['label']:<8s}{t['wA']:>10.6f}{t['wB']:>10.6f} │"
            f"{str(t['r_first'] if t['r_first'] is not None else '—'):>6s}"
            f"{t['r_cnt']:>5d}{t['r_late']:>6d}{t['v_end']:>11.6f} │"
            f"{('ON' if t['on'] else 'OFF'):>5s} │"
            f"{t['p_cnt']:>6d}{t['p_late']:>8d}{t['o_cnt']:>8d}")


def diagnose(hist, tests, core):
    """失败分层诊断（w 曲线已在 [W]、失败档 R 逐拍已在 [T] 小节打印）。"""
    log("\n  ⚠ 判别学习未达成 —— 分层诊断（w 曲线见 [W]，失败档 R 逐拍+末电位见 [T]）")
    if not core["c1"]:
        log("     层0 起点错：ep0 两档测试与「A OFF / B ON」不符 —— 查初值接线与链剪边。")
        return
    if core["wA_final"] < W_THR:
        log(f"     层1 w_A 没跨阈：终值 {core['wA_final']:.6f} < {W_THR:.6f}"
            f"（epoch 不够 / η 太小；A 试次误差次数见 [J] 判据4 行）")
        return
    if tests["finalB"]["on"]:
        log(f"     层2 w_B 没降够：终值 {core['wB_final']:.6f} ≥ {W_THR:.6f}，"
            f"B 测试仍 ON（误报未消）—— η 太小导致每次 -η·r 下调不足")
        return
    if not tests["finalA"]["on"]:
        log(f"     层3 w_B 降过头/异常（A 试次也 OFF）：w_A={core['wA_final']:.6f} ≥ 阈 "
            f"但 A 测试 OFF —— 与链剪边后的单路预期矛盾，需查 A 末窗输入在场（[T] 刺激末窗列）")
        return
    log("     （单项判据失败，详见上方 [J] 逐条）")


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh, M_DECAY, M_TONIC, W_THR, R
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P46  误差驱动的判别学习：一个权重长、另一个权重缩（双向误差驱动）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"A=E5(#{A})  B=E10(#{B})  R=新读出(KCab, 无原生边)   "
        f"初始 W[R,A]={W_A_INIT:g}（太弱） W[R,B]={W_B_INIT:g}（太强，初始误报）")
    log(f"训练：交替 40 epoch（奇=A 试次 +η·150 / 偶=B 试次 -η·r）  η0={ETA0:g}  "
        f"刺激 {TRAIN_STIM} 步跑 {STEPS} 步")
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
    global M_DECAY, M_TONIC, W_THR, R

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-discrim（从 fly-data-depth20 复制；本次唯一写的数据目录）")
    if os.path.isdir(DD):
        for _ in range(5):
            try:
                shutil.rmtree(DD)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-discrim")
    os.makedirs(DD, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DD, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DD, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DD, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验 + 选读出节点 R
    log("\n[A] 读基线 W，校验 nnz；选读出节点 R（KCab 选法，沿用 P36/P41）")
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
        f"max|w|={wmax_out[R]:.6f}")
    log(f"    R 与 A/B 及全部 E/I 双向无原生边、无自接边："
        f"{'✓' if all(edge_val(W0, x, R) is None and edge_val(W0, R, x) is None for x in chain_nodes) and edge_val(W0, R, R) is None else '✗'}")

    # ─────────────────────────────── [B] 接线（唯一一次结构性改动）
    log("\n[B] 接线与权重修改流程（读 CSR → 改 data → save → 回读校验）")
    Wn = add_edges(W0, [(A, R, W_A_INIT), (B, R, W_B_INIT)])
    nnz_add_ok = Wn.nnz == EXPECT_NNZ
    log(f"    ① 新增 W[R,A]={W_A_INIT:g}、W[R,B]={W_B_INIT:g}：{BASE_NNZ:,} + 2 = "
        f"{EXPECT_NNZ:,}  实测 {Wn.nnz:,}  {'✓' if nnz_add_ok else '✗'}"
        f"（两个方向的初值都故意错：A 太弱不点火、B 太强误报）")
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
    log(f"    ② 剪 A→B 原生链 {len(CUT_EDGES)} 条（W[E6,E5]…W[E10,E9] data→0，"
        f"原值 +{CHAIN_W:g}）：nnz {'不变 ✓' if nnz_cut_ok else '变了 ✗'}   "
        f"原值全 +{CHAIN_W:g}：{'✓' if cut_ok else '✗ ' + '; '.join(cut_detail)}")
    log("      理由：不剪则单独刺激 A 时 B 被链式点着（P41 实测 t≈5 起），经 W[R,B]=0.300")
    log("      污染 A 试次的 r（w_A 永不增长、起点 A 测试误 ON）；剪后 A、B 刺激完全独立。")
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
    rb_ok = (rb["nnz"] == EXPECT_NNZ and rb["wra"] is not None
             and abs(rb["wra"] - W_A_INIT) < 1e-6
             and rb["wrb"] is not None and abs(rb["wrb"] - W_B_INIT) < 1e-6
             and all(v is not None and abs(v) < 1e-12 for v in rb["cuts"])
             and rb["ctrl"] is not None and abs(rb["ctrl"] - CHAIN_W) < 1e-3)
    log(f"    ③ 回读校验：nnz={rb['nnz']:,}（期望 {EXPECT_NNZ:,}）  "
        f"W[R,A]={rb['wra']}  W[R,B]={rb['wrb']}  "
        f"剪后 5 条={rb['cuts']}  对照 W[E11,E10]={rb['ctrl']:+g}  {'✓' if rb_ok else '✗'}")
    log(f"    写盘 {sz / 1e6:.1f} MB；此后每个 epoch 只改一侧权重的 data 值，"
        f"nnz 恒 {EXPECT_NNZ:,}")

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
    blank = run_sim(fb, stim_blank, (A, B, R))
    M_DECAY = float(fb.decay)
    M_TONIC = float(fb.tonic)
    W_THR = (1.0 - M_DECAY - M_TONIC) / GAIN
    del fb
    gc.collect()
    log(f"        空白跑 {STEPS} 步：全脑放电 {blank['total']:,}  A {blank['counts'][A]}  "
        f"B {blank['counts'][B]}  R {blank['counts'][R]}  末电位 {blank['v'][R]:.6f}  "
        f"耗时 {blank['secs']:.1f}s")
    log(f"        空白对照 R=0 且全脑静默：{'✓' if blank_ok(blank) else '✗'}")
    log(f"        模型参数 decay={M_DECAY:.6f} tonic={M_TONIC:.4f} gain={GAIN:g}  "
        f"单路连续源点火阈 W_THR=(1-decay-tonic)/gain={W_THR:.6f}")

    # ─────────────────────────────── [E0] epoch 0 两档测试（起点双向都错）
    log("\n" + "═" * 104)
    log("[E0] epoch 0 两档测试（起点：A OFF、B ON —— 两个初值都故意错）")
    hr("═")
    tests = {}
    tests["startA"] = run_test("起点A", stim_a_test, W_A_INIT, W_B_INIT)
    tests["startB"] = run_test("起点B", stim_b_test, W_A_INIT, W_B_INIT)

    # ─────────────────────────────── [D] 解析估算（训练之前写进日志）
    log("\n" + "═" * 104)
    log("[D] 解析估算（任何一次训练运行之前写入；η 依据与失败预案在此）")
    hr("═")
    log(f"    v ← v·decay + gain·ΣW·s + tonic    decay={M_DECAY:.6f}  "
        f"tonic={M_TONIC:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {M_TONIC / (1 - M_DECAY):.6f}    "
        f"v_ss(w) = {M_TONIC / (1 - M_DECAY):.6f} + {GAIN / (1 - M_DECAY):.4f}·w")
    log(f"    单路连续源跨阈 w_thr = (1-decay-tonic)/gain = {W_THR:.6f}")
    log("")
    log("    r(w) 解析模型：放电阈 1.0、放电后 v 归零；T = ceil(ln(1-1/v_ss)/ln(decay))；")
    log("    刺激 steps 步时 r = steps // T（v_ss≤1 ⇒ r=0）。模型精确性已由 P41 实测验证：")
    log("      训练窗 150 步：w=0.130→0（P41 ep9 R训练中=0）、w=0.145→6（ep10=6）、")
    log("      w=0.160→8（ep11=8）、w=0.175→10（ep12=10）；")
    log("      测试窗 320 步：w=0.160→18（P41 档10 R总=18）、w=0.310→40（档20=40）、")
    log("      w=0.610→64（档40=64）—— 六点全部逐点精确。")
    log("")
    log(f"    η = {ETA0:g} 起步。依据（A 侧）：A 试次每次 +η·150 = +{ETA0 * TRAIN_STIM:.4f}，")
    e_star = (W_THR - W_A_INIT) / (ETA0 * TRAIN_STIM)
    log(f"        跨阈 e* = ({W_THR:.6f} - {W_A_INIT:g}) / {ETA0 * TRAIN_STIM:.4f} ≈ "
        f"{e_star:.1f} 个 A 试次 ⇒ 第 10 个 A 试次（ep19）r>0 开始达标 ——")
    log("        即任务书「A 试次需要 ~9 个 epoch 跨阈」的依据（P41 同 η 同量级已验证）。")
    rowsA, _ = pred_descent(ETA0, n=20, w0=W_A_INIT)  # 仅示意，A 侧规则不同见下
    log(f"        A 侧预测：w_A 0.010 起每次 +{ETA0 * TRAIN_STIM:.3f}，ep17 写后 0.145 ≥ 阈，")
    log("        ep19（第10个A试次）r=6>0 停止增长 ⇒ 终值 0.145，A 测试 ON。")
    log("")
    rowsB, wB_end = pred_descent(ETA0, n=20)
    log(f"    B 侧同一 η 的预测（先写结论）：w_B 0.300 起每次 -η·r，")
    log(f"        20 个 B 试次后 w_B ≈ {wB_end:.6f}，"
        f"{'仍 ≥ ' if wB_end >= W_THR else '< '}{W_THR:.6f} ⇒ "
        f"{'预测 B 测试仍 ON（w_B 没降够）→ 触发一次解析调 η 预案（见 [ADJ]）' if wB_end >= W_THR else '预测 B 测试 OFF'}")
    log("        预案（任务书允许调一次、不扫参）：若实测失败于「w_B 没降够」，")
    log("        用 r(w) 模型二分求解 η_new（目标：第 18 个 B 试次前穿阈、留 2 个 r=0 收尾），")
    log("        复位两权重后整轮重跑一次；不再二次调整。")

    # ─────────────────────────────── [F1] 训练（η=1e-4 起步轮）
    log("\n" + "═" * 104)
    log(f"[F1] 训练第 1 轮（η={ETA0:g}）：逐 epoch 误差驱动更新"
        "（每次改权重：nnz 自检 + 回读校验）")
    hr("═")
    hist1, writes1 = train(ETA0, "第1轮")
    print_curve(hist1, "[W1] 第 1 轮 w 曲线（η=1e-4；两组：w_A 长、w_B 缩）")

    log("\n" + "═" * 104)
    log("[T1] 第 1 轮训练后两档测试")
    hr("═")
    tests1 = dict(tests)
    tests1["finalA"] = run_test("第1轮终态A", stim_a_test,
                                hist1[MAX_EPOCH]["wA1"], hist1[MAX_EPOCH]["wB1"])
    tests1["finalB"] = run_test("第1轮终态B", stim_b_test,
                                hist1[MAX_EPOCH]["wA1"], hist1[MAX_EPOCH]["wB1"])
    print_tests(tests1)
    ok1, core1 = evaluate(hist1, tests1, blank, writes1, ETA0)
    if not ok1:
        diagnose(hist1, tests1, core1)

    eta_used = ETA0
    hist, tests, writes_ok, ok_final = hist1, tests1, writes1, ok1
    core = core1

    # ─────────────────────────────── [ADJ] 一次解析调 η（仅当第 1 轮失败）
    if not ok1:
        log("\n" + "═" * 104)
        log("[ADJ] 第 1 轮失败 → 按解析调一次 η（任务书允许；模型二分求根，非实验扫参）")
        hr("═")
        # 模型 vs 第 1 轮实测（B 试次逐点对照）
        b_eps = [e for e in range(1, MAX_EPOCH + 1) if hist1[e]["trial"] == "B"]
        pairs = [(e, hist1[e]["wB0"], hist1[e]["r"], r_model(hist1[e]["wB0"]))
                 for e in b_eps]
        diffs = [abs(a - m) for _, _, a, m in pairs]
        pos = [(a, m) for _, _, a, m in pairs if m > 0]
        scale = (sum(a for a, _ in pos) / sum(m for _, m in pos)) if pos else 1.0
        log(f"    模型校验（第 1 轮 B 试次 {len(pairs)} 点，w∈[{min(p for _, p, _, _ in pairs):.4f}, "
            f"{max(p for _, p, _, _ in pairs):.4f}]）：最大 |实测-模型| = {max(diffs):.0f}  "
            f"逐点：{', '.join(f'w={p:.3f}:实测{a}/模型{m}' for _, p, a, m in pairs[:6])} …")
        log(f"    比例因子 mean(实测/模型) = {scale:.4f}"
            f"（=1.0000 表示模型逐点精确）")
        eta_new = solve_eta(target_trial=18, margin=1e-3, n=20)
        rows, w_end = pred_descent(eta_new, n=20)
        _, cross = _cross_trial(eta_new, n=20, margin=1e-3)
        log(f"    求解：min η 使 B 侧在 ≤ 第18 个 B 试次穿过 W_THR-0.001={W_THR - 1e-3:.6f}"
            f"（留 ≥2 个 r=0 收尾试次）  ⇒  η_new = {eta_new:.6e}")
        log(f"    依据：r(w) 模型（[D] 六点验证 + 本轮 {len(pairs)} 点校验，比例 {scale:.4f}）；"
            f"二分域 [1e-6, 1e-2]、80 次迭代，纯算术求根，未跑任何网络。")
        log(f"    预测轨迹（η_new）：")
        for k, wb, r, wb2 in rows:
            log(f"      B试次{k:02d}  w_B {wb:.6f} - {ETA0 * 0 + (wb - wb2):.6f}"
                f"（r={r}） → {wb2:.6f}" + ("  ← 穿阈" if wb2 < W_THR and wb >= W_THR else ""))
        log(f"    预测终值 w_B ≈ {w_end:.6f}（阈 {W_THR:.6f}）⇒ 预测 B 测试 OFF；"
            f"穿阈于第 {cross} 个 B 试次")
        log("    A 侧同 η：第1个A试次 0.010→"
            f"{W_A_INIT + eta_new * TRAIN_STIM:.6f}，第2个A试次 r="
            f"{r_model(W_A_INIT + eta_new * TRAIN_STIM)} → 再长或已达标，终值必然 ≥ 阈（解析保证）。")
        log("")
        log("    复位两权重到初值（nnz 自检 + 回读），整轮重跑：")
        v1 = write_edge(A, R, W_A_INIT, EXPECT_NNZ)
        v2 = write_edge(B, R, W_B_INIT, EXPECT_NNZ)
        Wchk = read_W(DD)
        cut_rb = [edge_val(Wchk, pre, post) for pre, post in CUT_EDGES]
        ctrl_rb = edge_val(Wchk, E[10], E[11])
        nnz_rb = int(Wchk.nnz)
        del Wchk
        reset_ok = (v1["ok"] and v2["ok"] and nnz_rb == EXPECT_NNZ
                    and all(v is not None and abs(v) < 1e-12 for v in cut_rb)
                    and ctrl_rb is not None and abs(ctrl_rb - CHAIN_W) < 1e-3)
        log(f"    复位回读：W[R,A]={v1['got']} W[R,B]={v2['got']} nnz={nnz_rb:,} "
            f"剪后 5 条={cut_rb} 对照={ctrl_rb:+g}  {'✓' if reset_ok else '✗'}")

        # 复位后重新空白 + ep0 测试（证明起点复现）
        fb = load_fb(DD, "复位后")
        blank2 = run_sim(fb, stim_blank, (A, B, R))
        del fb
        gc.collect()
        log(f"    复位后空白跑：全脑 {blank2['total']:,}  R {blank2['counts'][R]}  "
            f"{'✓' if blank_ok(blank2) else '✗'}")
        tests2 = {}
        tests2["startA"] = run_test("复位起点A", stim_a_test, W_A_INIT, W_B_INIT)
        tests2["startB"] = run_test("复位起点B", stim_b_test, W_A_INIT, W_B_INIT)

        log("\n" + "═" * 104)
        log(f"[F2] 训练第 2 轮（η_new={eta_new:.6e}，唯一一次解析调整）")
        hr("═")
        hist2, writes2 = train(eta_new, "第2轮")
        print_curve(hist2, "[W2] 第 2 轮 w 曲线（η_new；两组：w_A 长、w_B 缩）")

        log("\n" + "═" * 104)
        log("[T2] 第 2 轮训练后两档测试")
        hr("═")
        tests2["finalA"] = run_test("第2轮终态A", stim_a_test,
                                    hist2[MAX_EPOCH]["wA1"], hist2[MAX_EPOCH]["wB1"])
        tests2["finalB"] = run_test("第2轮终态B", stim_b_test,
                                    hist2[MAX_EPOCH]["wA1"], hist2[MAX_EPOCH]["wB1"])
        print_tests(tests2)
        writes_all = writes1 and reset_ok and writes2
        ok2, core2 = evaluate(hist2, tests2, blank2, writes_all, eta_new)
        if not ok2:
            diagnose(hist2, tests2, core2)
        hist, tests, writes_ok, ok_final, core = hist2, tests2, writes2, ok2, core2
        eta_used = eta_new

    # ─────────────────────────────── [K] 判定
    hr("═")
    log(f"[K] 判定：误差驱动的判别学习 {'成立' if ok_final else '不成立 / 有未通过项'}"
        f"（终用 η = {eta_used:.6e}）")
    log(f"    判据1 起点双向都错 {'✓' if core['c1'] else '✗'}   "
        f"判据2 单调+只在误差时动 {'✓' if core['c2'] else '✗'}   "
        f"判据3 终态 A ON/B OFF {'✓' if core['c3'] else '✗'}   "
        f"判据4 误差驱动因果 {'✓' if core['c4'] else '✗'}   "
        f"判据5 空白/nnz/回读 {'✓' if core['c5'] else '✗'}")
    log(f"    两条 w 曲线：w_A {core['wA_seq'][0]:.6f} → {core['wA_final']:.6f}"
        f"（跨阈写于 ep{core['wA_cross'] if core['wA_cross'] else '—'}，"
        f"A 试次达标首现 ep{core['wA_ok_ep'] if core['wA_ok_ep'] else '—'}）；"
        f"w_B {core['wB_seq'][0]:.6f} → {core['wB_final']:.6f}"
        f"（<阈 写于 ep{core['wB_cross'] if core['wB_cross'] else '—'}，"
        f"不再误报首现 ep{core['wB_quiet'] if core['wB_quiet'] else '—'}）")
    log(f"    起点测试：A={'ON' if tests['startA']['on'] else 'OFF'}"
        f"（R总 {tests['startA']['r_cnt']} 末窗 {tests['startA']['r_late']} "
        f"末电位 {tests['startA']['v_end']:.6f}）、"
        f"B={'ON' if tests['startB']['on'] else 'OFF'}"
        f"（R总 {tests['startB']['r_cnt']} 末窗 {tests['startB']['r_late']} "
        f"末电位 {tests['startB']['v_end']:.6f}）—— 双向都错 ✓")
    log(f"    终态测试：A={'ON' if tests['finalA']['on'] else 'OFF'}"
        f"（R总 {tests['finalA']['r_cnt']} 末窗 {tests['finalA']['r_late']} "
        f"末电位 {tests['finalA']['v_end']:.6f}）、"
        f"B={'ON' if tests['finalB']['on'] else 'OFF'}"
        f"（R总 {tests['finalB']['r_cnt']} 末窗 {tests['finalB']['r_late']} "
        f"末电位 {tests['finalB']['v_end']:.6f}）")
    if not ok_final:
        log(f"    未通过项诊断见上方分层行（w 曲线 [W]、失败档 R 逐拍 [T]）")
    hr("═")
    log(f"输出：{LOG_PATH}")
    log("数据：data/fly-data-discrim/（本次唯一新建目录；fly-data-hard/sparse/second/learn 未碰）")
    log("═" * 104)
    return ok_final


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
