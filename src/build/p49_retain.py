#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P49 序贯学习的保持与干扰：学完任务1 再学任务2（目标相反），任务1 被覆盖还是保留。

模板沿用 P46（误差驱动判别学习，已验证）：
  R = 新读出节点（KCab 选法，P41）；A = E5、B = E10；剪 A→B 原生链 5 条（data→0，nnz 不变）。
  W[R,A]、W[R,B] 一对权重贯穿全部阶段（同一标量、同一对节点）。
  测试读法：判 ON = 末窗 t≥220 ≥1 拍（刺激全程 320 步 ⇒ 在场判据）。
  逐条对账：每 epoch 一行（r、模型 r、误差与否、权重前后、nnz、回读）。

三阶段 + 第四阶段（保持 / 可逆）：
  阶段1（任务1，同 P46）：A 试次期望 ON（r==0 → w_A += η·150）、
                          B 试次期望 OFF（r>0 → w_B −= η·r），训练至两类误差消失（≤40 epoch）。
    终态1 测试：A=ON、B=OFF —— 应复现 P46（w_A=0.243480、w_B=0.136564）。
  阶段2（任务2，目标反转）：A 试次期望 OFF（r>0 → w_A −= η·r，误报下调）、
                          B 试次期望 ON（r==0 → w_B += η·150，漏报上调），≤40 epoch。
    【反向误差驱动：P46 只做过正向（0.010 → 0.243480），本阶段 w_A 要反向降到阈下】
  阶段3（保持测试，不再训练）：测 A、B 两档 → 记录判定与权重。
  阶段4（第三次反转 = 再学任务1）：检验权重轨迹可逆性（读写 vs 烧录）。

[D] 段在任何训练之前写入四问设计分析（含「任务1 的 B=OFF 必然被覆盖」的逻辑推演）。

η = 7.782662e-04（P46 [ADJ] 解析求根的验证值，三阶段照用）。若阶段2 失败，按 P46 [ADJ]
方式对 r(w) 模型二分再求一次 η（不扫参），复位到阶段1 终态后整段重跑；再失败如实报。

权重流程（P41/P46 已验证）：读 weights.npz(CSR) → 只改 data → save → 回读校验；
nnz 恒 BASE+2；方向 W[post, pre]。只碰 data/fly-data-retain/（从 fly-data-depth20 复制）。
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
DD = os.path.join(ROOT, "data", "fly-data-retain")          # 本次新建（唯一写的数据目录）
LOG_PATH = os.path.join(ROOT, "results", "p49_retain.log")

STEPS = 320
TRAIN_STIM = 150              # 训练刺激窗（前 150 步）
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220（STEPS=320）
ETA = 7.782662e-04            # P46 [ADJ] 验证值，三阶段照用
W_A_INIT = 0.010              # 初值：太弱（故意错）
W_B_INIT = 0.300              # 初值：太强（故意错）
BASE_NNZ = 25582997
EXPECT_NNZ = BASE_NNZ + 2     # 新增 W[R,A]、W[R,B] 两条
CELL_TYPE = "KCab"
CHAIN_W = 30.0
MAX_EPOCH = 40                # 单阶段 epoch 上限（20 A + 20 B）
TRACE_N = 30
P46_WA = 0.243480             # P46 终态 w_A（阶段1 复现比对值）
P46_WB = 0.136564             # P46 终态 w_B

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

A = E[5]                      # 刺激 A = E5
B = E[10]                     # 刺激 B = E10
# 剪断 A→B 的原生链 5 条（data→0，nnz 不变）：不剪则单独刺激 A 时 B 被链式点着，
# 经 W[R,B] 污染 A 试次的 r —— P41 已验证剪后通路独立。
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # (pre, post)

# r(w) 解析模型参数（[C] 段从 fb 实测写入）
M_DECAY = None
M_TONIC = None
W_THR = None                  # 单路连续源点火阈 w > (1-decay-tonic)/gain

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

    模型：v ← v·decay + gain·w·s + tonic，放电阈 1.0、放电后 v 归零（P41 p24 已验证）。
    稳态 v_ss = (gain·w + tonic)/(1-decay)；v_ss ≤ 1 ⇒ 永不点火 ⇒ r=0。
    周期 T = ceil( ln(1-1/v_ss) / ln(decay) )，放电时刻 t = T-1, 2T-1, … < steps
    ⇒ r = steps // T。精确性已由 P41 实测六点验证（见 [D]）。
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


def pred_path(w0, expect_on, eta, n=20):
    """解析预测该阶段一侧权重的轨迹（纯算术，不跑网络）。

    expect_on=True：r==0（漏报）→ +η·150，r>0 即达标停；
    expect_on=False：r>0（误报）→ −η·r，r==0 即达标停。
    返回 (rows=[(k, w_before, r, w_after), …], w_end, n_err, stopped)。
    """
    rows, w, nerr, stopped = [], w0, 0, False
    for k in range(1, n + 1):
        r = r_model(w)
        if expect_on:
            if r > 0:
                rows.append((k, w, r, w))
                stopped = True
                break
            w2 = w + eta * TRAIN_STIM
            nerr += 1
        else:
            if r == 0:
                rows.append((k, w, r, w))
                stopped = True
                break
            w2 = w - eta * r
            nerr += 1
        rows.append((k, w, r, w2))
        w = w2
    return rows, w, nerr, stopped


def log_pred_rows(title, rows, stopped, n):
    log(f"    {title}")
    for k, wb, r, wa in rows:
        if abs(wa - wb) < 1e-15:
            log(f"      试次{k:02d}  w {wb:.6f}（r={r}） → 不动（r 达标，停止）")
        else:
            log(f"      试次{k:02d}  w {wb:.6f} {wa - wb:+.6f}（r={r}） → {wa:.6f}")
    if not stopped:
        log(f"      …（{n} 个试次用尽仍未达标）")


def _s2_fit(eta, wA0, wB0, n_fit=16, margin=1e-3):
    """阶段2 解析判定：A 侧降到 ≤ 阈−margin、B 侧升到 ≥ 阈+margin，
    双侧都 ≤ n_fit 个误差试次（留 ≥4 个干净收尾试次）。"""
    wA = wA0
    for _ in range(n_fit):
        r = r_model(wA)
        if r == 0:
            break
        wA -= eta * r
    wB = wB0
    for _ in range(n_fit):
        r = r_model(wB)
        if r > 0:
            break
        wB += eta * TRAIN_STIM
    ok = (wA <= W_THR - margin) and (wB >= W_THR + margin)
    return ok, wA, wB


def solve_eta_s2(wA0, wB0, n_fit=16, margin=1e-3):
    """[ADJ] 解析求 η：二分找 min η 使阶段2 双侧 ≤ n_fit 个误差试次穿到安全边距外。

    这是对 r(w) 解析递推式求根（纯算术），不是实验扫参：全程不跑网络。
    谓词对 η 单调（η 越大两侧步长越大、试次越少），二分域 [1e-6, 1e-2]、80 次迭代。
    """
    lo, hi = 1e-6, 1e-2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        ok, _, _ = _s2_fit(mid, wA0, wB0, n_fit=n_fit, margin=margin)
        if ok:
            hi = mid
        else:
            lo = mid
    return hi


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
def train(eta, tag, expect_a_on, expect_b_on, wA, wB, max_epoch=MAX_EPOCH):
    """交替 epoch 训练（奇=A、偶=B），按该阶段期望做误差驱动更新。

    误差消失判据：连续 4 个 epoch 无误差（且 ep≥8）→ 提前停（≤40 epoch）。
    返回 (hist, writes_ok, stop_ep, stop_reason)。
    """
    hist = {0: dict(ep=0, trial="—", r=None, err=False,
                    wA0=wA, wA1=wA, wB0=wB, wB1=wB, ok=True, secs=0.0)}
    writes_ok = True
    stop_ep = max_epoch
    stop_reason = f"跑满 {max_epoch} epoch"
    for ep in range(1, max_epoch + 1):
        isA = (ep % 2 == 1)
        fb = load_fb(DD, f"{tag} ep{ep}")
        r = run_sim(fb, stim_a_train if isA else stim_b_train, (A, B, R))
        del fb
        gc.collect()
        rc = int(r["counts"][R])
        wA0, wB0 = wA, wB
        if isA:
            trial = "A"
            expect = expect_a_on
            if expect and rc == 0:
                err = True
                wA = wA + eta * TRAIN_STIM
            elif (not expect) and rc > 0:
                err = True
                wA = wA - eta * rc
            else:
                err = False
            vr = write_edge(A, R, wA, EXPECT_NNZ)
            pred = r_model(wA0)
            dA = wA - wA0
            upd = (f"w_A {wA0:.6f} → {wA:.6f}（{dA:+.6f}"
                   f"{'，误差' if err else '，无误差不动'}，期望 {'ON' if expect else 'OFF'}）"
                   f"  w_B {wB:.6f} 不动")
        else:
            trial = "B"
            expect = expect_b_on
            if expect and rc == 0:
                err = True
                wB = wB + eta * TRAIN_STIM
            elif (not expect) and rc > 0:
                err = True
                wB = wB - eta * rc
            else:
                err = False
            vr = write_edge(B, R, wB, EXPECT_NNZ)
            pred = r_model(wB0)
            dB = wB - wB0
            upd = (f"w_B {wB0:.6f} → {wB:.6f}（{dB:+.6f}"
                   f"{'，误差' if err else '，无误差不动'}，期望 {'ON' if expect else 'OFF'}）"
                   f"  w_A {wA:.6f} 不动")
        writes_ok = writes_ok and vr["ok"]
        log(f"     ep{ep:02d} [{trial}试次] r={rc:<3d} 模型r={pred:<3d} "
            f"误差={'是' if err else '否'}  {upd}  "
            f"nnz={vr['nnz']:,} {'✓' if vr['nnz_ok'] else '✗'}  "
            f"回读 {fmt_w(vr['got'])} {'✓' if vr['val_ok'] else '✗'}  "
            f"A={r['counts'][A]:<4d} B={r['counts'][B]:<4d}  ({r['secs']:.1f}s)")
        hist[ep] = dict(ep=ep, trial=trial, r=rc, err=err,
                        wA0=wA0, wA1=wA, wB0=wB0, wB1=wB, ok=vr["ok"],
                        secs=r["secs"])
        if ep >= 8:
            recent = [hist[e]["err"] for e in range(ep - 3, ep + 1)]
            if not any(recent):
                stop_ep = ep
                stop_reason = (f"连续 4 epoch（ep{ep - 3}–ep{ep}）两类误差均消失 → 提前停"
                               f"（≤{max_epoch}）")
                break
    n_errA = sum(1 for e in hist if e >= 1 and hist[e]["trial"] == "A" and hist[e]["err"])
    n_errB = sum(1 for e in hist if e >= 1 and hist[e]["trial"] == "B" and hist[e]["err"])
    log(f"    ⇒ {tag} {stop_reason}；A 误差 {n_errA} 次、B 误差 {n_errB} 次；"
        f"终值 w_A={wA:.6f}  w_B={wB:.6f}")
    return hist, writes_ok, stop_ep, stop_reason


# ────────────────────────────────────────────────────────── 判据评估（通用）
def judge(phase, expect_a_on, expect_b_on, entry, final, hist, blank, writes_ok, eta):
    """通用阶段判据。entry=(tests_AB_dict, 描述)；final={'A':…, 'B':…}。
    该阶段 A/B 的期望决定：单调方向、误差定义、终态目标。返回 (ok, core)。"""
    e_tests, e_desc = entry
    eps = sorted(k for k in hist if k >= 1)
    a_eps = [e for e in eps if hist[e]["trial"] == "A"]
    b_eps = [e for e in eps if hist[e]["trial"] == "B"]
    wA_seq = [hist[0]["wA1"]] + [hist[e]["wA1"] for e in eps]
    wB_seq = [hist[0]["wB1"]] + [hist[e]["wB1"] for e in eps]

    log("\n" + "═" * 104)
    log(f"[J] {phase} 判据（η = {eta:.3e}；入口：{e_desc}）")
    hr("═")

    want_a = "ON" if expect_a_on else "OFF"
    want_b = "ON" if expect_b_on else "OFF"

    # 判据1 入口与新目标相反（学习有明确的误差要消）
    eA_on = bool(e_tests["A"]["on"])
    eB_on = bool(e_tests["B"]["on"])
    c1 = (eA_on != expect_a_on) and (eB_on != expect_b_on)
    log(f"  判据1【入口】{e_desc}：A={'ON' if eA_on else 'OFF'}（新目标 {want_a}）、"
        f"B={'ON' if eB_on else 'OFF'}（新目标 {want_b}）—— 入口两档都与新目标相反 "
        f"{'✓' if c1 else '✗'}")

    # 判据2 单调（按期望方向）+ 只在误差时动 + 交叉不动
    def mono_ge(seq):
        return all(seq[i + 1] >= seq[i] - 1e-15 for i in range(len(seq) - 1))

    def mono_le(seq):
        return all(seq[i + 1] <= seq[i] + 1e-15 for i in range(len(seq) - 1))

    a_mono = mono_ge(wA_seq) if expect_a_on else mono_le(wA_seq)
    b_mono = mono_ge(wB_seq) if expect_b_on else mono_le(wB_seq)

    def moved_ok(h, which):
        if which == "A":
            expect, d0, d1 = expect_a_on, h["wA0"], h["wA1"]
        else:
            expect, d0, d1 = expect_b_on, h["wB0"], h["wB1"]
        if h["err"]:
            return d1 > d0 + 1e-15 if expect else d1 < d0 - 1e-15
        return abs(d1 - d0) < 1e-15

    a_cond = all(moved_ok(hist[e], "A") for e in a_eps)
    b_cond = all(moved_ok(hist[e], "B") for e in b_eps)
    cross_ok = all(abs(hist[e]["wB1"] - hist[e]["wB0"]) < 1e-15 for e in a_eps) and \
               all(abs(hist[e]["wA1"] - hist[e]["wA0"]) < 1e-15 for e in b_eps)
    c2 = a_mono and b_mono and a_cond and b_cond and cross_ok
    a_dir = "非降" if expect_a_on else "非升"
    b_dir = "非降" if expect_b_on else "非升"
    a_rule = "r==0" if expect_a_on else "r>0"
    b_rule = "r==0" if expect_b_on else "r>0"
    log(f"  判据2【单调·只在误差时动】w_A {a_dir}：{'✓' if a_mono else '✗'}   "
        f"w_B {b_dir}：{'✓' if b_mono else '✗'}   "
        f"A 试次 w_A 变动 ⇔ {a_rule}：{'✓' if a_cond else '✗'}   "
        f"B 试次 w_B 变动 ⇔ {b_rule}：{'✓' if b_cond else '✗'}   "
        f"交叉不动：{'✓' if cross_ok else '✗'}  ⇒ {'✓' if c2 else '✗'}")
    log(f"         w_A {wA_seq[0]:.6f} → {wA_seq[-1]:.6f}   "
        f"w_B {wB_seq[0]:.6f} → {wB_seq[-1]:.6f}")

    # 拐点
    if expect_a_on:
        wA_cross = next((e for e in eps if hist[e]["wA1"] >= W_THR), None)
        wA_ok_ep = next((e for e in a_eps if hist[e]["r"] and hist[e]["r"] > 0), None)
        pA = (f"w_A 跨 {W_THR:.6f} 写在 ep{wA_cross if wA_cross else '—'}；"
              f"A 试次 r>0（开始达标）首现 ep{wA_ok_ep if wA_ok_ep else '—'}")
    else:
        wA_cross = next((e for e in eps if hist[e]["wA1"] < W_THR), None)
        wA_ok_ep = next((e for e in a_eps if hist[e]["r"] == 0), None)
        pA = (f"w_A 跌破 {W_THR:.6f} 写在 ep{wA_cross if wA_cross else '—'}；"
              f"A 试次 r=0（开始达标）首现 ep{wA_ok_ep if wA_ok_ep else '—'}")
    if expect_b_on:
        wB_cross = next((e for e in eps if hist[e]["wB1"] >= W_THR), None)
        wB_ok_ep = next((e for e in b_eps if hist[e]["r"] and hist[e]["r"] > 0), None)
        pB = (f"w_B 跨 {W_THR:.6f} 写在 ep{wB_cross if wB_cross else '—'}；"
              f"B 试次 r>0（开始达标）首现 ep{wB_ok_ep if wB_ok_ep else '—'}")
    else:
        wB_cross = next((e for e in eps if hist[e]["wB1"] < W_THR), None)
        wB_ok_ep = next((e for e in b_eps if hist[e]["r"] == 0), None)
        pB = (f"w_B 跌破 {W_THR:.6f} 写在 ep{wB_cross if wB_cross else '—'}；"
              f"B 试次 r=0（不再误报）首现 ep{wB_ok_ep if wB_ok_ep else '—'}")
    log(f"         拐点：{pA}；{pB}")

    # 判据3 终态
    fA_on = bool(final["A"]["on"])
    fB_on = bool(final["B"]["on"])
    c3 = (fA_on == expect_a_on) and (fB_on == expect_b_on)
    log(f"  判据3【终态】A 测试 {'ON' if fA_on else 'OFF'}（实测，w_A={final['A']['wA']:.6f}，"
        f"目标 {want_a}）且 B 测试 {'ON' if fB_on else 'OFF'}（实测，"
        f"w_B={final['B']['wB']:.6f}，目标 {want_b}）：{'✓' if c3 else '✗'}")

    # 判据4 误差驱动因果（逐条对账）
    n_errA = sum(1 for e in a_eps if hist[e]["err"])
    n_chgA = sum(1 for e in a_eps if (hist[e]["wA1"] > hist[e]["wA0"] + 1e-15
                                      if expect_a_on else hist[e]["wA1"] < hist[e]["wA0"] - 1e-15))
    n_errB = sum(1 for e in b_eps if hist[e]["err"])
    n_chgB = sum(1 for e in b_eps if (hist[e]["wB1"] > hist[e]["wB0"] + 1e-15
                                      if expect_b_on else hist[e]["wB1"] < hist[e]["wB0"] - 1e-15))
    a_dir_w = "上调" if expect_a_on else "下调"
    b_dir_w = "上调" if expect_b_on else "下调"
    c4 = a_cond and b_cond and n_errA == n_chgA and n_errB == n_chgB
    log(f"  判据4【误差驱动因果】A 试次：{a_rule} 共 {n_errA} 次、w_A {a_dir_w} 共 {n_chgA} 次、"
        f"逐条一一对应：{'✓' if a_cond and n_errA == n_chgA else '✗'}（日志 [F] 段可逐条对照）")
    log(f"         B 试次：{b_rule} 共 {n_errB} 次、w_B {b_dir_w} 共 {n_chgB} 次、"
        f"逐条一一对应：{'✓' if b_cond and n_errB == n_chgB else '✗'}  ⇒ {'✓' if c4 else '✗'}")

    # 判据5 空白 / nnz / 回读
    c5 = blank_ok(blank) and writes_ok
    log(f"  判据5【空白·nnz·回读】空白对照全脑 {blank['total']:,} 放电、R {blank['counts'][R]} "
        f"（应 0）：{'✓' if blank_ok(blank) else '✗'}   "
        f"每次改权重 nnz 恒 {EXPECT_NNZ:,} 且回读一致：{'✓' if writes_ok else '✗'}  ⇒ "
        f"{'✓' if c5 else '✗'}")

    ok = c1 and c2 and c3 and c4 and c5
    core = dict(c1=c1, c2=c2, c3=c3, c4=c4, c5=c5,
                wA_seq=wA_seq, wB_seq=wB_seq,
                wA_cross=wA_cross, wA_ok_ep=wA_ok_ep,
                wB_cross=wB_cross, wB_ok_ep=wB_ok_ep,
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
    for ep in sorted(hist):
        h = hist[ep]
        dA = h["wA1"] - h["wA0"]
        dB = h["wB1"] - h["wB0"]
        log(f"  {ep:>4d} {h['trial']:>4s} "
            f"{('—' if h['r'] is None else h['r']):>4} "
            f"{('—' if ep == 0 else ('是' if h['err'] else '否')):>4} │"
            f"{h['wA1']:>10.6f} {(0.0 if ep == 0 else dA):>10.6f} │"
            f"{h['wB1']:>10.6f} {(0.0 if ep == 0 else dB):>10.6f}")


def print_tests(tests, keys, title):
    log("\n" + "═" * 104)
    log(title)
    hr("═")
    log(f"  {'档':<8s}{'w_A':>10s}{'w_B':>10s} │{'R首放':>6s}{'R总':>5s}{'R末窗':>6s}"
        f"{'R末电位':>11s} │{'判定':>5s} │{'刺激总':>6s}{'刺激末窗':>8s}{'另一刺激':>8s}")
    for key in keys:
        t = tests[key]
        log(f"  {t['label']:<8s}{t['wA']:>10.6f}{t['wB']:>10.6f} │"
            f"{str(t['r_first'] if t['r_first'] is not None else '—'):>6s}"
            f"{t['r_cnt']:>5d}{t['r_late']:>6d}{t['v_end']:>11.6f} │"
            f"{('ON' if t['on'] else 'OFF'):>5s} │"
            f"{t['p_cnt']:>6d}{t['p_late']:>8d}{t['o_cnt']:>8d}")


def diagnose(phase, expect_a_on, expect_b_on, final, core):
    """失败分层诊断。"""
    log(f"\n  ⚠ {phase} 未达成 —— 分层诊断（w 曲线见 [W]，失败档 R 逐拍见 [T]）")
    fA, fB = final["A"], final["B"]
    if bool(fA["on"]) != expect_a_on:
        log(f"     层1 A 档未达目标：实测 {'ON' if fA['on'] else 'OFF'}"
            f"（目标 {'ON' if expect_a_on else 'OFF'}），w_A={fA['wA']:.6f}（阈 {W_THR:.6f}）"
            f"—— 反向/正向试次不够或 η 不合适；误差次数见 [J] 判据4")
        return
    if bool(fB["on"]) != expect_b_on:
        log(f"     层2 B 档未达目标：实测 {'ON' if fB['on'] else 'OFF'}"
            f"（目标 {'ON' if expect_b_on else 'OFF'}），w_B={fB['wB']:.6f}（阈 {W_THR:.6f}）"
            f"—— 同上")
        return
    log("     （单项判据失败，详见上方 [J] 逐条）")


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh, M_DECAY, M_TONIC, W_THR, R
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P49  序贯学习的保持与干扰：任务1 → 任务2（目标相反）→ 保持测试 → 第三次反转")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"A=E5(#{A})  B=E10(#{B})  R=新读出(KCab, 无原生边)   "
        f"W[R,A]={W_A_INIT:g}（太弱） W[R,B]={W_B_INIT:g}（太强，初始误报）")
    log(f"三阶段同一对权重、同一 η={ETA:.6e}（P46 [ADJ] 验证值照用）：")
    log("  阶段1 任务1：A 期望 ON（r==0 → +η·150）、B 期望 OFF（r>0 → −η·r）")
    log("  阶段2 任务2：A 期望 OFF（r>0 → −η·r）、B 期望 ON（r==0 → +η·150）【目标反转】")
    log("  阶段3 保持：不再训练，只读测 A/B 两档")
    log("  阶段4 第三次反转：再跑任务1 目标（检验可逆性）")
    log(f"训练：交替 epoch（奇=A、偶=B），连续 4 epoch 无误差提前停，上限 {MAX_EPOCH}；"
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
    log("\n[0] 建 data/fly-data-retain（从 fly-data-depth20 复制；本次唯一写的数据目录）")
    if os.path.isdir(DD):
        for _ in range(5):
            try:
                shutil.rmtree(DD)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-retain")
    os.makedirs(DD, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DD, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DD, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DD, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验 + 选读出节点 R
    log("\n[A] 读基线 W，校验 nnz；选读出节点 R（KCab 选法，沿用 P36/P41/P46）")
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
    log("      理由：不剪则单独刺激 A 时 B 被链式点着（P41 实测 t≈5 起），经 W[R,B] 污染")
    log("      A 试次的 r（w_A 永不按预期变化）；剪后 A、B 刺激完全独立。")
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
    log(f"    写盘 {sz / 1e6:.1f} MB；此后每 epoch 只改一侧权重的 data 值，"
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

    # ─────────────────────────────── [D] 设计分析 + 解析预测（训练之前写入）
    log("\n" + "═" * 104)
    log("[D] 设计分析与解析预测（任何一次训练运行之前写入）")
    hr("═")
    log("    问题：学完任务1（A→ON、B→OFF）再学任务2（目标相反），任务1 的能力被覆盖还是保留？")
    log("")
    log("    四问（训练前作答，事后不改）：")
    log("    1. A 的新能力：阶段2 学成 A=OFF（A 试次误报下调）应达成——这本身就是任务2 的")
    log("       目标，达成与否见 [J2] 判据3。解析预测：可达成（轨迹见下）。")
    log("    2. B 的旧能力（B=OFF 是任务1 教的，任务2 恰恰要求 B=ON）：阶段2 的 B 试次漏报")
    log("       误差（r==0 → w_B += η·150）必然把 w_B 推高去满足新目标 ⇒ **任务1 的 B=OFF")
    log("       必然被覆盖——这是逻辑必然**：同一标量 w_B 不可能同时 <0.137564（OFF）与")
    log("       >0.137564（ON），两个目标对 w_B 要求方向相反，学习按新目标走 ⇒ 旧能力必失；")
    log("       不是「可能干扰」，是「本设计下逻辑上不可能保持」。")
    log("    3. 真正要测的：阶段2 结束时 A=OFF（任务2 达成）且 w_A 的轨迹单调（非升）——")
    log("       A 从 ON→OFF 需要 w_A 从 0.243480 降到 <0.137564，这是**反向误差驱动**")
    log("       （r>0 → −η·r），P46 只做过正向（0.010 → 0.243480）。反向段是否同样干净")
    log("       （单调、只在误差时动、逐条对账）见 [J2] 判据2/判据4。")
    log("    4. 干扰的不对称性：任务2 同时需要 w_A 下调（消 A 误报）与 w_B 上调（补 B 漏报）")
    log("       ——两个权重各自都被目标反转拉着走，所以「保持」在本设计中不可实现；如实写明：")
    log("       本实验测的不是「能否保持」，而是「反向学习是否同样干净 + 权重是否可逆」。")
    log("       真正的保持/可逆测试 = 阶段4（第三次反转，再学任务1）：三轮目标各自达成 ⇒")
    log("       权重轨迹可逆，学习是「读写」不是「烧录」；第三轮失败 ⇒ 滞后/饱和，如实报。")
    log("")
    log("    阶段3 预期（训练前写明）：A=OFF（任务1 的 A=ON 被阶段2 直接反转）、B=ON")
    log("    （任务1 的 B=OFF 被 w_B 上调覆盖）⇒ 任务1 保持 0/2 —— 与四问2 的逻辑必然一致。")
    log("")
    log(f"    解析预测（r(w) 模型；η = {ETA:.6e} = P46 [ADJ] 验证值照用；全部训练前实算）：")
    log(f"      v_ss(w) = {M_TONIC / (1 - M_DECAY):.6f} + {GAIN / (1 - M_DECAY):.4f}·w；"
        f"点火阈 w_thr = (1-decay-tonic)/gain = {W_THR:.6f}")
    log("      模型精确性：P41 实测六点全部逐点精确（150 步窗与 320 步窗），P46 [ADJ] 段")
    log("      对第 1 轮 20 个 B 试次逐点校验最大 |实测−模型| = 0、比例因子 1.0000。")
    rows1a, w1a, n1a, st1a = pred_path(W_A_INIT, True, ETA, 20)
    rows1b, w1b, n1b, st1b = pred_path(W_B_INIT, False, ETA, 20)
    log(f"      阶段1（任务1，同 P46 第2轮同 η 同起点）：A 侧 {n1a} 个误差试次 → "
        f"终值 {w1a:.6f}（P46 实测 {P46_WA:.6f}）；B 侧 {n1b} 个误差试次 → "
        f"终值 {w1b:.6f}（P46 实测 {P46_WB:.6f}）—— 应逐值复现。")
    rows2a, w2a, n2a, st2a = pred_path(w1a, False, ETA, 20)
    rows2b, w2b, n2b, st2b = pred_path(w1b, True, ETA, 20)
    log(f"      阶段2（任务2 反转）—— 核心测量（反向误差驱动）：")
    log_pred_rows(f"A 侧（期望 OFF，r>0 → −η·r）：从 {w1a:.6f} 递降，"
                  f"预测 {n2a} 个误差试次，终值 {w2a:.6f}"
                  f"（{'≤' if w2a < W_THR else '>' } 阈 {W_THR:.6f} ⇒ 预测 A 测试 "
                  f"{'OFF' if w2a < W_THR else 'ON'}）：",
                  rows2a, st2a, 20)
    log(f"      B 侧（期望 ON，r==0 → +η·150）：从 {w1b:.6f} 起，第 1 个 B 试次 r=0 → "
        f"+η·150={ETA * TRAIN_STIM:.6f} → {w1b + ETA * TRAIN_STIM:.6f} > 阈，"
        f"第 2 个 B 试次 r>0 即达标 ⇒ {n2b} 个误差试次，终值 {w2b:.6f}"
        f"（⇒ 预测 B 测试 {'ON' if w2b > W_THR else 'OFF'}）。")
    log_pred_rows("      B 侧轨迹：", rows2b, st2b, 20)
    rows4a, w4a, n4a, st4a = pred_path(w2a, True, ETA, 20)
    rows4b, w4b, n4b, st4b = pred_path(w2b, False, ETA, 20)
    log(f"      阶段4（第三次反转 = 任务1）：A 侧 {n4a} 个误差试次 → 终值 {w4a:.6f}"
        f"（{'≥' if w4a >= W_THR else '<'} 阈 ⇒ 预测 A 测试 "
        f"{'ON' if w4a >= W_THR else 'OFF'}）；B 侧 {n4b} 个误差试次 → 终值 {w4b:.6f}"
        f"（{'<' if w4b < W_THR else '≥'} 阈 ⇒ 预测 B 测试 "
        f"{'OFF' if w4b < W_THR else 'ON'}）—— 预测三轮目标全部达成（可逆）。")
    log("    失败预案（任务书允许，调一次不扫参）：若阶段2 实测失败，按 P46 [ADJ] 方式用")
    log("    r(w) 模型二分求一次 η_new（min η 使 A 侧 ≤16 个误差试次降到阈−0.001、")
    log("    B 侧 ≤16 个试次升到阈+0.001，留 ≥4 个干净收尾），复位到阶段1 终态后整段重跑；")
    log("    再失败如实报，不再二次调整。")

    # ─────────────────────────────── [F1] 阶段1（任务1，同 P46）
    log("\n" + "═" * 104)
    log(f"[F1] 阶段1 训练（任务1：A 期望 ON、B 期望 OFF；η={ETA:.6e}）"
        "—— 逐 epoch 误差驱动更新（每次改权重：nnz 自检 + 回读校验）")
    hr("═")
    hist1, writes1, stop1, reason1 = train(ETA, "阶段1", True, False, W_A_INIT, W_B_INIT)
    print_curve(hist1, "[W1] 阶段1 w 曲线（任务1：w_A 长、w_B 缩；同 P46）")

    log("\n" + "═" * 104)
    log("[T1] 阶段1 终态两档测试（应复现 P46：A=ON、B=OFF）")
    hr("═")
    tests["s1A"] = run_test("终态1A", stim_a_test, hist1[stop1]["wA1"], hist1[stop1]["wB1"])
    tests["s1B"] = run_test("终态1B", stim_b_test, hist1[stop1]["wA1"], hist1[stop1]["wB1"])
    print_tests(tests, ("startA", "startB", "s1A", "s1B"),
                "[T] 起点 + 阶段1 终态测试汇总（判 ON = 末窗 t≥220 ≥1 拍；刺激全程 320 步）")
    entry1 = ({"A": tests["startA"], "B": tests["startB"]},
              "起点（w_A=0.010 太弱、w_B=0.300 太强，两档都与任务1 目标相反）")
    fin1 = {"A": tests["s1A"], "B": tests["s1B"]}
    ok1, core1 = judge("阶段1（任务1，同 P46）", True, False, entry1, fin1,
                       hist1, blank, writes1, ETA)
    if not ok1:
        diagnose("阶段1", True, False, fin1, core1)
    # P46 复现比对（逐值）
    repro_a = abs(hist1[stop1]["wA1"] - P46_WA) < 1e-5
    repro_b = abs(hist1[stop1]["wB1"] - P46_WB) < 1e-5
    log(f"  P46 复现比对：w_A {hist1[stop1]['wA1']:.6f} vs {P46_WA:.6f} "
        f"{'✓' if repro_a else '✗'}   w_B {hist1[stop1]['wB1']:.6f} vs {P46_WB:.6f} "
        f"{'✓' if repro_b else '✗'}   "
        f"判定 A={'ON' if tests['s1A']['on'] else 'OFF'}（应 ON）、"
        f"B={'ON' if tests['s1B']['on'] else 'OFF'}（应 OFF）")
    stage1_repro = ok1 and repro_a and repro_b and tests["s1A"]["on"] and not tests["s1B"]["on"]

    wA_s1, wB_s1 = hist1[stop1]["wA1"], hist1[stop1]["wB1"]

    # ─────────────────────────────── [F2] 阶段2（任务2，目标反转）
    log("\n" + "═" * 104)
    log(f"[F2] 阶段2 训练（任务2 反转：A 期望 OFF（r>0 → −η·r）、B 期望 ON（r==0 → +η·150）；"
        f"入口 w_A={wA_s1:.6f}、w_B={wB_s1:.6f}）")
    hr("═")
    hist2, writes2, stop2, reason2 = train(ETA, "阶段2", False, True, wA_s1, wB_s1)
    print_curve(hist2, "[W2] 阶段2 w 曲线（任务2 反转：w_A 缩、w_B 长 —— 反向误差驱动）")

    log("\n" + "═" * 104)
    log("[T2] 阶段2 终态两档测试（目标：A=OFF、B=ON）")
    hr("═")
    tests["s2A"] = run_test("终态2A", stim_a_test, hist2[stop2]["wA1"], hist2[stop2]["wB1"])
    tests["s2B"] = run_test("终态2B", stim_b_test, hist2[stop2]["wA1"], hist2[stop2]["wB1"])
    print_tests(tests, ("s1A", "s1B", "s2A", "s2B"),
                "[T] 阶段1 终态（= 阶段2 入口）与 阶段2 终态测试汇总")
    entry2 = ({"A": tests["s1A"], "B": tests["s1B"]},
              "阶段1 终态（A=ON、B=OFF，任务1 已达成 —— 与任务2 目标两档相反）")
    fin2 = {"A": tests["s2A"], "B": tests["s2B"]}
    eta_used = ETA
    ok2, core2 = judge("阶段2（任务2 目标反转）", False, True, entry2, fin2,
                       hist2, blank, writes2, eta_used)
    if not ok2:
        diagnose("阶段2", False, True, fin2, core2)

    # ─────────────────────────────── [ADJ] 阶段2 失败 → 一次解析调 η
    writes_all = writes1 and writes2
    if not ok2:
        log("\n" + "═" * 104)
        log("[ADJ] 阶段2 失败 → 按 P46 方式解析调一次 η（任务书允许；模型二分求根，非实验扫参）")
        hr("═")
        # 模型 vs 阶段2 实测（A 侧逐点对照 —— 反向段）
        a_eps = [e for e in sorted(hist2) if e >= 1 and hist2[e]["trial"] == "A"]
        pairs = [(e, hist2[e]["wA0"], hist2[e]["r"], r_model(hist2[e]["wA0"]))
                 for e in a_eps]
        diffs = [abs(a - m) for _, _, a, m in pairs]
        pos = [(a, m) for _, _, a, m in pairs if m > 0]
        scale = (sum(a for a, _ in pos) / sum(m for _, m in pos)) if pos else 1.0
        log(f"    模型校验（阶段2 A 试次 {len(pairs)} 点，w∈[{min(p for _, p, _, _ in pairs):.4f}, "
            f"{max(p for _, p, _, _ in pairs):.4f}]）：最大 |实测-模型| = {max(diffs):.0f}  "
            f"逐点：{', '.join(f'w={p:.3f}:实测{a}/模型{m}' for _, p, a, m in pairs[:6])} …")
        log(f"    比例因子 mean(实测/模型) = {scale:.4f}（=1.0000 表示模型逐点精确）")
        eta_new = solve_eta_s2(wA_s1, wB_s1, n_fit=16, margin=1e-3)
        ok_fit, pA2, pB2 = _s2_fit(eta_new, wA_s1, wB_s1, n_fit=16, margin=1e-3)
        rowsA2, wA2p, nA2p, stA2p = pred_path(wA_s1, False, eta_new, 20)
        rowsB2, wB2p, nB2p, stB2p = pred_path(wB_s1, True, eta_new, 20)
        log(f"    求解：min η 使 A 侧 ≤16 个误差试次降到 W_THR-0.001={W_THR - 1e-3:.6f}、"
            f"B 侧 ≤16 个试次升到 W_THR+0.001={W_THR + 1e-3:.6f}（留 ≥4 个干净收尾试次）"
            f"  ⇒  η_new = {eta_new:.6e}（拟合 {'✓' if ok_fit else '✗'}）")
        log(f"    依据：r(w) 模型（[D] 六点验证 + 本段 {len(pairs)} 点实测校验，比例 {scale:.4f}）；"
            f"二分域 [1e-6, 1e-2]、80 次迭代，纯算术求根，未跑任何网络。")
        log(f"    预测轨迹（η_new）：A 侧 {nA2p} 个误差试次 → 终值 {wA2p:.6f}；"
            f"B 侧 {nB2p} 个 → 终值 {wB2p:.6f}")
        log_pred_rows("      A 侧：", rowsA2, stA2p, 20)
        log("")
        log("    复位两权重到阶段1 终态（nnz 自检 + 回读），阶段2 整段重跑：")
        v1 = write_edge(A, R, wA_s1, EXPECT_NNZ)
        v2 = write_edge(B, R, wB_s1, EXPECT_NNZ)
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

        fb = load_fb(DD, "复位后")
        blank_b = run_sim(fb, stim_blank, (A, B, R))
        del fb
        gc.collect()
        log(f"    复位后空白跑：全脑 {blank_b['total']:,}  R {blank_b['counts'][R]}  "
            f"{'✓' if blank_ok(blank_b) else '✗'}")
        tests["r2A"] = run_test("复位2A", stim_a_test, wA_s1, wB_s1)
        tests["r2B"] = run_test("复位2B", stim_b_test, wA_s1, wB_s1)

        log("\n" + "═" * 104)
        log(f"[F2b] 阶段2 重跑（η_new={eta_new:.6e}，唯一一次解析调整）")
        hr("═")
        hist2b, writes2b, stop2b, reason2b = train(eta_new, "阶段2-ADJ", False, True,
                                                   wA_s1, wB_s1)
        print_curve(hist2b, "[W2-ADJ] 阶段2 重跑 w 曲线（η_new）")
        log("\n" + "═" * 104)
        log("[T2b] 阶段2 重跑终态两档测试")
        hr("═")
        tests["s2A"] = run_test("终态2A", stim_a_test,
                                hist2b[stop2b]["wA1"], hist2b[stop2b]["wB1"])
        tests["s2B"] = run_test("终态2B", stim_b_test,
                                hist2b[stop2b]["wA1"], hist2b[stop2b]["wB1"])
        print_tests(tests, ("r2A", "r2B", "s2A", "s2B"),
                    "[T] 复位入口（= 阶段1 终态）与 阶段2 重跑终态测试汇总")
        entry2 = ({"A": tests["r2A"], "B": tests["r2B"]},
                  "阶段2 重跑入口（复位回阶段1 终态：A=ON、B=OFF）")
        fin2 = {"A": tests["s2A"], "B": tests["s2B"]}
        eta_used = eta_new
        ok2, core2 = judge("阶段2（任务2 目标反转，η_new 重跑）", False, True, entry2, fin2,
                           hist2b, blank_b, writes2b, eta_new)
        if not ok2:
            diagnose("阶段2（重跑）", False, True, fin2, core2)
            log("    阶段2 第二次仍失败 —— 如实报（任务书：不再二次调整），后续阶段照常执行。")
        hist2, writes2, stop2, reason2 = hist2b, writes2b, stop2b, reason2b
        writes_all = writes1 and reset_ok and writes2b

    # ─────────────────────────────── [T3] 阶段3 保持测试（不再训练）
    log("\n" + "═" * 104)
    log("[T3] 阶段3 保持测试（不再训练，只读测 A、B 两档 —— 权重自阶段2 终态起未动）")
    hr("═")
    tests["keepA"] = run_test("保持A", stim_a_test, tests["s2A"]["wA"], tests["s2A"]["wB"])
    tests["keepB"] = run_test("保持B", stim_b_test, tests["s2A"]["wA"], tests["s2A"]["wB"])
    print_tests(tests, ("s2A", "s2B", "keepA", "keepB"),
                "[T] 阶段2 终态 = 阶段3 保持测试汇总（保持测试为独立重读，验证状态不变）")

    log("\n" + "═" * 104)
    log("[R] 阶段3 保持报告（任务1 = A=ON、B=OFF；不再训练）")
    hr("═")
    keep_a, keep_b = bool(tests["keepA"]["on"]), bool(tests["keepB"]["on"])
    ret_n = int(keep_a) + int(not keep_b)
    log(f"    保持A（任务1 目标 ON，w_A={tests['keepA']['wA']:.6f}）：实测 "
        f"{'ON' if keep_a else 'OFF'} → {'保持 ✓' if keep_a else '被覆盖（任务2 直接要求 A=OFF）'}")
    log(f"    保持B（任务1 目标 OFF，w_B={tests['keepB']['wB']:.6f}）：实测 "
        f"{'ON' if keep_b else 'OFF'} → {'保持 ✓' if not keep_b else '被覆盖（w_B 被漏报误差推高）'}")
    log(f"    任务1 保持 {ret_n}/2 —— [D] 四问2 预判：B=OFF 必然被覆盖（逻辑必然）、"
        f"A=ON 被阶段2 直接反转 ⇒ 预期 0/2；实测 {'一致 ✓' if ret_n == 0 else '不一致（如实报）'}")
    log(f"    任务2 达成核对（= 阶段2 终态）：A={'ON' if tests['s2A']['on'] else 'OFF'}"
        f"（目标 OFF）{'✓' if not tests['s2A']['on'] else '✗'}、"
        f"B={'ON' if tests['s2B']['on'] else 'OFF'}（目标 ON）"
        f"{'✓' if tests['s2B']['on'] else '✗'}")

    # ─────────────────────────────── [F3] 阶段4（第三次反转 = 再学任务1）
    log("\n" + "═" * 104)
    log(f"[F3] 阶段4 训练（第三次反转 = 任务1 目标：A 期望 ON、B 期望 OFF；"
        f"入口 w_A={tests['s2A']['wA']:.6f}、w_B={tests['s2A']['wB']:.6f}）—— 可逆性测试")
    hr("═")
    wA_s2 = hist2[stop2]["wA1"]
    wB_s2 = hist2[stop2]["wB1"]
    hist3, writes3, stop3, reason3 = train(eta_used, "阶段4", True, False, wA_s2, wB_s2)
    print_curve(hist3, "[W3] 阶段4 w 曲线（第三次反转回任务1：w_A 长、w_B 缩 —— 可逆性）")

    log("\n" + "═" * 104)
    log("[T4] 阶段4 终态两档测试（任务1 目标：A=ON、B=OFF）")
    hr("═")
    tests["s4A"] = run_test("终态3A", stim_a_test, hist3[stop3]["wA1"], hist3[stop3]["wB1"])
    tests["s4B"] = run_test("终态3B", stim_b_test, hist3[stop3]["wA1"], hist3[stop3]["wB1"])
    print_tests(tests, ("s2A", "s2B", "s4A", "s4B"),
                "[T] 阶段2 终态 与 阶段4 终态测试汇总")
    entry3 = ({"A": tests["keepA"], "B": tests["keepB"]},
              "阶段3 保持态（A=OFF、B=ON，任务2 已达成 —— 与任务1 目标两档相反）")
    fin3 = {"A": tests["s4A"], "B": tests["s4B"]}
    ok3, core3 = judge("阶段4（第三次反转 = 任务1）", True, False, entry3, fin3,
                       hist3, blank, writes3, eta_used)
    if not ok3:
        diagnose("阶段4", True, False, fin3, core3)

    # ─────────────────────────────── [BL] 终态空白 + 审计
    log("\n" + "═" * 104)
    log("[BL] 终态空白对照 + 权重审计（nnz / 剪链 / 对照边 / 两权重回读）")
    hr("═")
    fb = load_fb(DD, "终态")
    blank2 = run_sim(fb, stim_blank, (A, B, R))
    fb_final_a = fb_edge(fb, R, A)
    fb_final_b = fb_edge(fb, R, B)
    del fb
    gc.collect()
    log(f"    终态空白跑 {STEPS} 步：全脑 {blank2['total']:,}  A {blank2['counts'][A]}  "
        f"B {blank2['counts'][B]}  R {blank2['counts'][R]}  "
        f"{'✓' if blank_ok(blank2) else '✗'}")
    Wf = read_W(DD)
    cut_f = [edge_val(Wf, pre, post) for pre, post in CUT_EDGES]
    ctrl_f = edge_val(Wf, E[10], E[11])
    nnz_f = int(Wf.nnz)
    wA_disk = edge_val(Wf, A, R)
    wB_disk = edge_val(Wf, B, R)
    del Wf
    gc.collect()
    wA_fin, wB_fin = hist3[stop3]["wA1"], hist3[stop3]["wB1"]
    audit_ok = (nnz_f == EXPECT_NNZ
                and all(v is not None and abs(v) < 1e-12 for v in cut_f)
                and ctrl_f is not None and abs(ctrl_f - CHAIN_W) < 1e-3
                and wA_disk is not None and abs(wA_disk - wA_fin) < 1e-5
                and wB_disk is not None and abs(wB_disk - wB_fin) < 1e-5
                and isinstance(fb_final_a, float) and abs(fb_final_a - wA_fin) < 1e-5
                and isinstance(fb_final_b, float) and abs(fb_final_b - wB_fin) < 1e-5)
    log(f"    权重审计：nnz={nnz_f:,}（期望 {EXPECT_NNZ:,}）{'✓' if nnz_f == EXPECT_NNZ else '✗'}  "
        f"剪后 5 条={cut_f}  对照={ctrl_f:+g}  "
        f"W[R,A] disk={wA_disk} fb={fb_final_a}（hist {wA_fin:.6f}）  "
        f"W[R,B] disk={wB_disk} fb={fb_final_b}（hist {wB_fin:.6f}）  "
        f"{'✓' if audit_ok else '✗'}")

    # ─────────────────────────────── [K] 判定
    hr("═")
    r1 = bool(core1["c3"])
    r2 = bool(core2["c3"])
    r3 = bool(core3["c3"])
    rounds = int(r1) + int(r2) + int(r3)
    infra_ok = (blank_ok(blank) and blank_ok(blank2) and writes_all and audit_ok
                and core1["c5"] and core2["c5"] and core3["c5"])
    ok_final = (stage1_repro and core1["c2"] and core1["c4"]
                and core2["c2"] and core2["c3"] and core2["c4"]
                and core3["c2"] and core3["c3"] and core3["c4"]
                and infra_ok)
    log(f"[K] 判定：序贯学习的保持与干扰 "
        f"{'全部成立' if ok_final else '有未通过项（如实报）'}（终用 η = {eta_used:.6e}）")
    log(f"    阶段1 复现 P46（A=ON、B=OFF 且 w_A={P46_WA:.6f}、w_B={P46_WB:.6f} 逐值）："
        f"{'✓' if stage1_repro else '✗'}"
        f"（实测 w_A={wA_s1:.6f}、w_B={wB_s1:.6f}，A="
        f"{'ON' if tests['s1A']['on'] else 'OFF'}、B={'ON' if tests['s1B']['on'] else 'OFF'}）")
    log(f"    阶段2 反向目标（A=OFF、B=ON；w_A 非升、w_B 非降、逐条对账）："
        f"{'✓' if (core2['c2'] and core2['c3'] and core2['c4']) else '✗'}"
        f"（实测 w_A={core2['wA_final']:.6f}、w_B={core2['wB_final']:.6f}，A="
        f"{'ON' if tests['s2A']['on'] else 'OFF'}、B={'ON' if tests['s2B']['on'] else 'OFF'}）")
    log(f"    阶段3 保持（不再训练）：A={'ON' if keep_a else 'OFF'}、"
        f"B={'ON' if keep_b else 'OFF'} ⇒ 任务1 保持 {ret_n}/2"
        f"（[D] 预判 0/2 —— B=OFF 被 w_B 上调覆盖、A=ON 被阶段2 直接反转，逻辑必然）")
    log(f"    阶段4 第三次反转（A=ON、B=OFF）：{'✓' if r3 else '✗'}"
        f"（实测 w_A={core3['wA_final']:.6f}、w_B={core3['wB_final']:.6f}，A="
        f"{'ON' if tests['s4A']['on'] else 'OFF'}、B={'ON' if tests['s4B']['on'] else 'OFF'}）")
    log(f"    三轮目标各自达成：阶段1 {'✓' if r1 else '✗'}、阶段2 {'✓' if r2 else '✗'}、"
        f"阶段4 {'✓' if r3 else '✗'} ⇒ {rounds}/3")
    if rounds == 3:
        log("    可逆性结论：三轮目标各自达成 ⇒ 权重轨迹可逆，学习是「读写」不是「烧录」；"
            "任务1 的能力被任务2 覆盖（保持 0/2，逻辑必然）但可被第三轮完整重建。")
    else:
        bad = [n for n, r in (("阶段1", r1), ("阶段2", r2), ("阶段4", r3)) if not r]
        log(f"    可逆性结论：{ '、'.join(bad) } 未达成 ⇒ 出现滞后/饱和（如实报，"
            f"分层诊断见各 [J] 段）")
    log(f"    w 轨迹（三阶段 + 第四阶段，同一对权重）：")
    log(f"      w_A {W_A_INIT:.6f} → 阶段1 {wA_s1:.6f} → 阶段2 {core2['wA_final']:.6f}"
        f" → 阶段4 {core3['wA_final']:.6f}"
        f"   （阈 {W_THR:.6f}；阶段2 反向穿过、阶段4 正向穿回）")
    log(f"      w_B {W_B_INIT:.6f} → 阶段1 {wB_s1:.6f} → 阶段2 {core2['wB_final']:.6f}"
        f" → 阶段4 {core3['wB_final']:.6f}")
    log(f"    基础判据：起点/终态空白对照全脑 0 且回读 {'✓' if infra_ok else '✗'}   "
        f"nnz 恒 {EXPECT_NNZ:,}  剪链 5 条恒 0  对照边恒 +{CHAIN_W:g}  "
        f"每次改权重回读一致 {'✓' if (writes_all and audit_ok) else '✗'}")
    log(f"    停止原因：阶段1「{reason1}」、阶段2「{reason2}」、阶段4「{reason3}」")
    hr("═")
    log(f"输出：{LOG_PATH}")
    log("数据：data/fly-data-retain/（本次唯一新建目录；fly-data-learnand/discrim/sort 等未碰）")
    log("═" * 104)
    return ok_final


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
