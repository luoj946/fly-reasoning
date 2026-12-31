#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P41 赫布联想学习（经典条件反射）：让回路通过「经验」长出连接。

范式：A=E5(CS)、B=E10(US)、R=新读出（KCab，无原生边），初始 W[R,A]=w0=0.01。
  PAIRED   每 epoch 同时刺激 A、B（前 150 步，drive 25）→ co=Σ_t[A∧B] → w += η·co
  UNPAIRED epoch 内 A、B 分开刺激（前 75 步 A、后 75 步 B，不共现）→ 同一 η、同一统计代码
  测试     只刺激 A（全程 320 步，保证输入在场到末窗），判 ON = 末窗 t≥220 ≥1 拍（在场判据）
  档位     epoch 0/5/10/20/40 各测一次「A 单独刺激 → R 是否点火」
  η        1e-4（解析估算见日志 [D] 段；若预测拐点 >35 档按解析一次性调 η，依据写进日志）

权重修改流程（已验证）：读 weights.npz(CSR) → 只改 data → sparse.save_npz 写回 → 回读校验
方向 W[post, pre]；只碰 data/fly-data-learn/（从 fly-data-depth20 复制）。
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
import time
import traceback
from collections import defaultdict

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D20 = os.path.join(ROOT, "data", "fly-data-depth20")       # 原件（只读）
DLEARN = os.path.join(ROOT, "data", "fly-data-learn")      # 本次新建（唯一写的数据目录）
LOG_PATH = os.path.join(ROOT, "results", "p41_learn.log")

STEPS = 320
TRAIN_STIM = 150              # 训练刺激窗（前 150 步）
UNP_A_STEPS = 75              # UNPAIRED：A 用前 75 步、B 用后 75 步
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220（STEPS=320）
ETA0 = 1e-4
W_INIT = 0.01
BASE_NNZ = 25582997
CELL_TYPE = "KCab"
CHAIN_W = 30.0
CKPT = (5, 10, 20, 40)
TRACE_N = 30

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

A = E[5]                      # 条件刺激 CS = E5
B = E[10]                     # 非条件刺激 US = E10
# 剪断 A→B 的原生链 5 条（data→0，nnz 不变）：不剪则单独刺激 A 时 B 会被链式点着，
# UNPAIRED 的 co ≈ 75 ≠ 0，对照失效（判据2 要求 co≈0）。剪后 A、B 通路完全独立。
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # (pre, post)

_fh = None


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)
    if _fh is not None:
        _fh.write(msg + "\n")
        _fh.flush()


def hr(ch="=", n=104):
    log(ch * n)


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
    """edges: [(pre, post, w)]；只增结构，用于新建 W[R,A]。"""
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
    W = read_W(DLEARN)
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        del W
        return dict(ok=False, nnz_ok=False, val_ok=False, err="边不存在",
                    nnz=None, got=None)
    k = s + int(hit[0])
    W.data[k] = value
    nnz_mod = int(W.nnz)
    save_W(DLEARN, W)
    del W
    gc.collect()
    W2 = read_W(DLEARN)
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


def stim_paired(t):
    return [A, B] if t < TRAIN_STIM else None


def stim_unpaired(t):
    if t < UNP_A_STEPS:
        return [A]
    if t < TRAIN_STIM:
        return [B]
    return None


def stim_a_only(t):
    return [A]           # 测试：A 全程在场（末窗读法要求输入持续到 t≥220）


def stim_blank(t):
    return None


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P41  赫布联想学习：连接由活动共现自己长出来（经典条件反射）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"A=E5(#{A})=CS   B=E10(#{B})=US   R=新读出(KCab, 无原生边)   初始 W[R,A]={W_INIT:g}")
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
    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-learn（从 fly-data-depth20 复制；本次唯一写的数据目录）")
    if os.path.isdir(DLEARN):
        for _ in range(5):
            try:
                shutil.rmtree(DLEARN)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-learn")
    os.makedirs(DLEARN, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DLEARN, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DLEARN, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DLEARN, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验 + 选读出节点 R
    log("\n[A] 读基线 W，校验 nnz；选读出节点 R（KCab 选法，沿用 P36/P37）")
    W0 = read_W(DLEARN)
    nnz_base_ok = W0.nnz == BASE_NNZ
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    E 链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}")

    with np.load(os.path.join(DLEARN, "brain.npz")) as meta:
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
    # 安全前提：R 放电不得把别的节点推过阈（v_ss(w)=0.772332+1.655w<1 ⇒ max|w_out|<0.1376）
    safe = []
    for c in cand:
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
        if mx < 0.130:
            wmax_out[c] = mx
            safe.append(c)
    safe.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
    log(f"    {CELL_TYPE} {len(members):,} 个；有原生边剔除 {n_clash:,} 个；合格 {len(cand):,} 个；"
        f"max|w_out|<0.130 的 {len(safe):,} 个")
    if not safe:
        log("    ✗ 无合格读出节点，终止")
        return False
    R = int(safe[0])
    log(f"    ⇒ R = #{R}  out_deg={int(out_deg[R])}  in_deg={int(in_deg[R])}  "
        f"max|w_out|={wmax_out[R]:.6f}（单步注入 {GAIN * wmax_out[R]:.6f}）")
    log(f"    R 与 A/B 及全部 E/I 双向无原生边、无自接边："
        f"{'✓' if all(edge_val(W0, x, R) is None and edge_val(W0, R, x) is None for x in chain_nodes) and edge_val(W0, R, R) is None else '✗'}")

    # ─────────────────────────────── [B] 接线（唯一一次结构性改动）
    log("\n[B] 接线与权重修改流程（读 CSR → 改 data → save → 回读校验）")
    Wn = add_edges(W0, [(A, R, W_INIT)])
    nnz_add_ok = Wn.nnz == BASE_NNZ + 1
    log(f"    ① 新增 W[R,A]={W_INIT:g}：{BASE_NNZ:,} + 1 = {BASE_NNZ + 1:,}  "
        f"实测 {Wn.nnz:,}  {'✓' if nnz_add_ok else '✗'}")
    cut_ok, cut_detail = True, []
    for pre, post in CUT_EDGES:
        s, e = int(Wn.indptr[post]), int(Wn.indptr[post + 1])
        hit = np.where(Wn.indices[s:e] == pre)[0]
        if len(hit) == 0:
            cut_ok = False
            cut_detail.append(f"W[E{E.index(post)},E{E.index(pre)}] 不存在")
            continue
        k = s + int(hit[0])
        old = float(Wn.data[k])
        if abs(old - CHAIN_W) > 1e-3:
            cut_ok = False
            cut_detail.append(f"原值 {old} ≠ +{CHAIN_W:g}")
        Wn.data[k] = 0.0                 # 只改 data，nnz 不变（显式 0 保留）
    nnz_cut_ok = Wn.nnz == BASE_NNZ + 1
    log(f"    ② 剪 A→B 原生链 {len(CUT_EDGES)} 条（W[E6,E5]…W[E10,E9] data→0，原值 +{CHAIN_W:g}）："
        f"nnz {'不变 ✓' if nnz_cut_ok else '变了 ✗'}   原值全 +{CHAIN_W:g}："
        f"{'✓' if cut_ok else '✗ ' + '; '.join(cut_detail)}")
    log("      理由：不剪则单独刺激 A 时 B 于 t≈5 起被链式点着，UNPAIRED 的 co≈75≠0，对照失效；")
    log("      剪后 A→B 无任何通路（E 链仅 19 条相邻边，已实测无旁路），A、B 刺激完全独立。")
    sz = save_W(DLEARN, Wn)
    del Wn
    gc.collect()
    Wv = read_W(DLEARN)
    rb = dict(nnz=int(Wv.nnz),
              wra=edge_val(Wv, A, R),
              cuts=[edge_val(Wv, pre, post) for pre, post in CUT_EDGES],
              ctrl=edge_val(Wv, E[10], E[11]))   # W[post=E11, pre=E10] 未剪链边
    del Wv
    expect_nnz = BASE_NNZ + 1
    rb_ok = (rb["nnz"] == expect_nnz and rb["wra"] is not None
             and abs(rb["wra"] - W_INIT) < 1e-6
             and all(v is not None and abs(v) < 1e-12 for v in rb["cuts"])
             and rb["ctrl"] is not None and abs(rb["ctrl"] - CHAIN_W) < 1e-3)
    log(f"    ③ 回读校验：nnz={rb['nnz']:,}（期望 {expect_nnz:,}）  W[R,A]={rb['wra']}  "
        f"剪后 5 条={rb['cuts']}  对照 W[E11,E10]={rb['ctrl']:+g}  {'✓' if rb_ok else '✗'}")
    log(f"    写盘 {sz / 1e6:.1f} MB；此后每个 epoch 只改 W[R,A] 的 data 值，nnz 恒 {expect_nnz:,}")

    # ─────────────────────────────── [C] 加载 / 空白对照
    log("\n[C] 加载 FlyBrain，fb CSC 回读自检 + 空白对照（不刺激任何东西）")
    fb = load_fb(DLEARN, "接线后")
    fbra = fb_edge(fb, R, A)
    fbcut = [fb_edge(fb, post, pre) for pre, post in CUT_EDGES]
    fbctrl = fb_edge(fb, E[10], E[11])          # 反方向对照（应 None）
    fbctrl2 = fb_edge(fb, E[11], E[10])         # 未剪的链边（应 +30）
    fb_ok = (isinstance(fbra, float) and abs(fbra - W_INIT) < 1e-6
             and all((v == 0.0 or v is None) for v in fbcut)
             and fbctrl is None
             and isinstance(fbctrl2, float) and abs(fbctrl2 - CHAIN_W) < 1e-3)
    log(f"        fb_edge(post=R, pre=A)={fbra}（应 {W_INIT:g}）  剪后 5 条={fbcut}  "
        f"反向对照 {fbctrl}（应 None）  未剪链边 {fbctrl2}（应 +{CHAIN_W:g}）  {'✓' if fb_ok else '✗'}")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = run_sim(fb, stim_blank, (A, B, R))
    decay = float(fb.decay)
    tonic = float(fb.tonic)
    v_rest = tonic / (1 - decay)
    w_thr = (1 - decay - tonic) / GAIN
    del fb
    gc.collect()
    log(f"        空白跑 {STEPS} 步：全脑放电 {blank['total']:,}  A {blank['counts'][A]}  "
        f"B {blank['counts'][B]}  R {blank['counts'][R]}  末电位 {blank['v'][R]:.6f}  "
        f"耗时 {blank['secs']:.1f}s")
    blank_ok = blank["counts"][R] == 0 and blank["total"] == 0
    log(f"        空白对照 R=0 且全脑静默：{'✓' if blank_ok else '✗'}")

    # ─────────────────────────────── [E0] epoch 0 测试（两组同权重，先实测 w0 不足）
    log("\n" + "═" * 104)
    log("[E0] epoch 0 测试：只刺激 A（全程 320 步，B 不出现），实测 w0=0.01 不足以让 R 点火")
    log("     （两组各测一次：起点一致，判据3）")
    hr("═")
    tests = []

    def run_test(group, ep, w):
        fb = load_fb(DLEARN, f"测试 {group} ep{ep}")
        r = run_sim(fb, stim_a_only, (A, B, R))
        del fb
        gc.collect()
        late_R = sum(1 for t in range(LATE_T, STEPS) if R in r["per"][t])
        late_A = sum(1 for t in range(LATE_T, STEPS) if A in r["per"][t])
        on = late_R >= 1
        li = lock_info(r["times"][R])
        log(f"\n  ── 测试 {group} epoch={ep}  w={w:.6f}   刺激 A 全程 {STEPS} 步（drive {DRIVE:g}），B 不出现")
        log(f"     R #{R}  首放 {(str(r['first'][R]) if R in r['first'] else '—'):>4s}  "
            f"总 {r['counts'][R]:>3d}  "
            f"末窗 {late_R:>3d}/{STEPS - LATE_T}  末电位 {r['v'][R]:.6f}  "
            f"周期 {li['G']}  间隔 {li['gaps']}  → {'ON' if on else 'OFF'}（在场判据：末窗 ≥1 拍）")
        log(f"     A 总 {r['counts'][A]:>3d}/{STEPS} 末窗 {late_A:>3d}/{STEPS - LATE_T}"
            f"（输入在场 {'✓' if late_A == STEPS - LATE_T else '✗'}）   "
            f"B 总 {r['counts'][B]:>3d}（应 0 {'✓' if r['counts'][B] == 0 else '✗'}）   "
            f"全脑 {r['total']:,}   耗时 {r['secs']:.1f}s")
        log(f"     R 时刻 {fmt_times(r['times'][R])}")
        log("     尾30 t=%d..%d" % (STEPS - TRACE_N, STEPS - 1))
        log("       A " + bits(r["per"], A, STEPS - TRACE_N, STEPS))
        log("       B " + bits(r["per"], B, STEPS - TRACE_N, STEPS))
        log("       R " + bits(r["per"], R, STEPS - TRACE_N, STEPS))
        rec = dict(group=group, ep=ep, w=w, on=on,
                   r_first=r["first"].get(R), r_cnt=r["counts"][R], r_late=late_R,
                   v_end=r["v"][R], a_cnt=r["counts"][A], a_late=late_A,
                   b_cnt=r["counts"][B], total=r["total"], G=li["G"])
        tests.append(rec)
        return rec

    t_p0 = run_test("PAIRED", 0, W_INIT)
    t_u0 = run_test("UNPAIRED", 0, W_INIT)
    duty0 = t_p0["a_cnt"] / STEPS
    same0 = (t_p0["on"] == t_u0["on"] and t_p0["r_cnt"] == t_u0["r_cnt"]
             and t_p0["r_late"] == t_u0["r_late"] and t_p0["r_first"] == t_u0["r_first"]
             and abs(t_p0["v_end"] - t_u0["v_end"]) < 1e-12)
    log(f"\n  起点一致（两组 epoch0 同权重同结果）：{'✓' if same0 else '✗'}   "
        f"w0 下 R 点火：{'✗ 预期不点火' if not t_p0['on'] else '⚠ 点火了（不符合预期）'}")

    # ─────────────────────────────── [D] 解析估算（训练之前写进日志）
    log("\n" + "═" * 104)
    log("[D] 解析估算（任何一次训练运行之前写入；η 依据在此）")
    hr("═")
    log(f"    v ← v·decay + gain·ΣW·s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    v_ss(w) = {v_rest:.6f} + {GAIN / (1 - decay):.4f}·w")
    log(f"    单路连续源跨阈 w_thr = (1-decay-tonic)/gain = {w_thr:.6f}")
    log(f"    实测 epoch0：A 全程刺激占空 duty0 = {t_p0['a_cnt']}/{STEPS} = {duty0:.2f}"
        f"（stimulate 直接 +{DRIVE:g} 电压 ⇒ 刺激窗内每拍必放电）")
    log(f"    ⇒ 测试期 R 点火需 w ≥ w_thr/duty0 = {w_thr / max(duty0, 1e-9):.6f}")
    log("")
    log("    训练共现（PAIRED）：A、B 同在 t<150 被刺激，duty 均 =1，完全重叠")
    log(f"        ⇒ co ≈ {TRAIN_STIM}×1 = {TRAIN_STIM}/epoch（= 150×占空比，任务书口径）")
    log(f"    η = {ETA0:g} ⇒ Δw = {ETA0 * TRAIN_STIM:.4f}/epoch")
    e_star = (w_thr / max(duty0, 1e-9) - W_INIT) / (ETA0 * TRAIN_STIM)
    log(f"        跨阈 e* = ({w_thr / max(duty0, 1e-9):.6f} - {W_INIT:g}) / {ETA0 * TRAIN_STIM:.4f} "
        f"≈ {e_star:.1f} epoch ⇒ 预期档 0/5 OFF、档 10 起 ON（拐点 5~10 之间）")
    log(f"    UNPAIRED：A∈[0,{UNP_A_STEPS})、B∈[{UNP_A_STEPS},{TRAIN_STIM}) 刺激窗不相交")
    log("        + A→B 原生链已剪 ⇒ co 预期恒 = 0 ⇒ w 恒 0.01、测试恒 OFF")
    log("    （若 ep1 实测 co 显著偏离或 duty0<1：按实测值重算 e*；e*>35 档时按解析一次性调 η，")
    log("     公式 η_new=(w_target-w1)/(co1×17)，目标 ep≈18 跨阈落在档 20，依据随调随记）")

    # ─────────────────────────────── [F] 训练（两组，同一统计代码）
    log("\n" + "═" * 104)
    log("[F] 训练：逐 epoch 共现统计 + 权重更新（每次改权重：nnz 自检 + 回读校验）")
    hr("═")
    P = dict(eta=ETA0, rescaled=False)
    hist = {"PAIRED": {}, "UNPAIRED": {}}
    stim_of = {"PAIRED": stim_paired, "UNPAIRED": stim_unpaired}
    all_writes_ok = True
    max_epochs = 40

    for group in ("PAIRED", "UNPAIRED"):
        log(f"\n  ══ 组 {group}（η={P['eta']:.3e}）" + (
            "  —— 从同一起点 w0 重新出发（写回 0.01）" if group == "UNPAIRED" else ""))
        if group == "UNPAIRED":
            vr = write_edge(A, R, W_INIT, expect_nnz)
            all_writes_ok = all_writes_ok and vr["ok"]
            log(f"     组间复位 W[R,A]={W_INIT:g}：nnz={vr['nnz']:,} "
                f"{'✓' if vr['nnz_ok'] else '✗'}  回读 {vr['got']} "
                f"{'✓' if vr['val_ok'] else '✗'}")
        w = W_INIT
        hist[group][0] = dict(ep=0, co=None, w=W_INIT, r_train=None,
                              a=None, b=None, ok=True)
        for ep in range(1, max_epochs + 1):
            fb = load_fb(DLEARN, f"{group} ep{ep}")
            r = run_sim(fb, stim_of[group], (A, B, R))
            del fb
            gc.collect()
            co = sum(1 for s in r["per"] if A in s and B in s)
            new_w = w + P["eta"] * co
            vr = write_edge(A, R, new_w, expect_nnz)
            all_writes_ok = all_writes_ok and vr["ok"]
            log(f"     ep{ep:02d}  co={co:<4d}  A={r['counts'][A]:<4d} B={r['counts'][B]:<4d}  "
                f"w {w:.6f} → {new_w:.6f}  nnz={vr['nnz']:,} {'✓' if vr['nnz_ok'] else '✗'}  "
                f"回读 {vr['got'] if vr['got'] is None else format(vr['got'], '.6f')} "
                f"{'✓' if vr['val_ok'] else '✗'}  R训练中={r['counts'][R]:<3d}  "
                f"({r['secs']:.1f}s)")
            hist[group][ep] = dict(ep=ep, co=co, w=new_w, r_train=r["counts"][R],
                                   a=r["counts"][A], b=r["counts"][B], ok=vr["ok"])
            w = new_w
            # 一次性解析调 η（仅 PAIRED ep1；UNPAIRED 同用此 η）
            if group == "PAIRED" and ep == 1 and not P["rescaled"]:
                w_thr_t = w_thr / max(duty0, 1e-9)
                w_tgt = w_thr_t + 0.05
                if co > 0:
                    e_pred = (w_tgt - w) / (P["eta"] * co)
                    log(f"     └ 解析预估：w_thr_test={w_thr_t:.6f}  w_target={w_tgt:.6f}"
                        f"（+0.05 余量）  co1={co}  η={P['eta']:.2e} ⇒ 预测拐点 ep≈{e_pred:.1f}")
                    if e_pred > 35:
                        eta_new = (w_tgt - w) / (co * 17)
                        log(f"     ⚠ 预测拐点 >35 档（40 档前可能跨不过阈）⇒ 按解析一次性调 η："
                            f"{P['eta']:.3e} → {eta_new:.3e}")
                        log(f"       依据：η_new = (w_target - w1)/(co1×17) = "
                            f"({w_tgt:.6f}-{w:.6f})/({co}×17)，目标 ep≈18 跨阈落在档 20；")
                        log("       UNPAIRED 同用此 η（其 co=0，w 不受影响，保持对照同参数）。")
                        P["eta"] = eta_new
                        P["rescaled"] = True
                else:
                    log("     ⚠ PAIRED ep1 co=0 —— 共现为 0，学习无法发生（预期 ≈150×占空比），如实记录")
            if ep in CKPT:
                run_test(group, ep, w)

    # ─────────────────────────────── [W] w 曲线
    log("\n" + "═" * 104)
    log("[W] w 曲线（逐 epoch 的 co 与 w；两组同一统计代码、同一 η）")
    hr("═")
    log(f"  {'ep':>4s} │{'PAIRED co':>10s} {'w':>10s} {'R训练中':>8s} │"
        f"{'UNPAIRED co':>12s} {'w':>10s} {'R训练中':>8s}")
    for ep in range(0, max_epochs + 1):
        hp, hu = hist["PAIRED"][ep], hist["UNPAIRED"][ep]
        log(f"  {ep:>4d} │{('—' if hp['co'] is None else hp['co']):>10} {hp['w']:>10.6f} "
            f"{('—' if hp['r_train'] is None else hp['r_train']):>8} │"
            f"{('—' if hu['co'] is None else hu['co']):>12} {hu['w']:>10.6f} "
            f"{('—' if hu['r_train'] is None else hu['r_train']):>8}")
    p_coes = [hist["PAIRED"][e]["co"] for e in range(1, max_epochs + 1)]
    u_coes = [hist["UNPAIRED"][e]["co"] for e in range(1, max_epochs + 1)]
    p_ws = [hist["PAIRED"][e]["w"] for e in range(0, max_epochs + 1)]
    u_ws = [hist["UNPAIRED"][e]["w"] for e in range(0, max_epochs + 1)]
    p_mono = all(p_ws[i + 1] > p_ws[i] for i in range(len(p_ws) - 1))
    u_flat = all(abs(x - W_INIT) < 1e-12 for x in u_ws)
    r_train_first = next((e for e in range(1, max_epochs + 1)
                          if hist["PAIRED"][e]["r_train"]), None)
    log(f"\n    PAIRED   co 范围 [{min(p_coes)}, {max(p_coes)}]  "
        f"w {p_ws[0]:.6f} → {p_ws[-1]:.6f}  单调上升：{'✓' if p_mono else '✗'}  "
        f"训练中 R 首亮 ep{r_train_first if r_train_first else '—'}")
    log(f"    UNPAIRED co 范围 [{min(u_coes)}, {max(u_coes)}]  "
        f"w {u_ws[0]:.6f} → {u_ws[-1]:.6f}  基本不动：{'✓' if u_flat else '✗'}")

    # ─────────────────────────────── [T] 测试档汇总
    log("\n" + "═" * 104)
    log("[T] 测试档汇总（只刺激 A；判 ON = 末窗 t≥220 ≥1 拍；A 末窗 100 = 输入在场）")
    hr("═")
    log(f"  {'组':<9s}{'ep':>4s} {'w':>9s} │{'R首放':>6s}{'R总':>5s}{'R末窗':>6s}{'R末电位':>11s} │"
        f"{'判定':>5s} │{'A总':>5s}{'A末窗':>6s}{'B总':>5s}")
    for t in tests:
        ep_s = "—" if t["ep"] is None else str(t["ep"])
        log(f"  {t['group']:<9s}{ep_s:>4s} {t['w']:>9.6f} │"
            f"{str(t['r_first'] if t['r_first'] is not None else '—'):>6s}"
            f"{t['r_cnt']:>5d}{t['r_late']:>6d}{t['v_end']:>11.6f} │"
            f"{('ON' if t['on'] else 'OFF'):>5s} │"
            f"{t['a_cnt']:>5d}{t['a_late']:>6d}{t['b_cnt']:>5d}")

    # ─────────────────────────────── [J] 判据
    log("\n" + "═" * 104)
    log("[J] 判据")
    hr("═")
    ck_t = {t["group"] + str(t["ep"]): t for t in tests}
    p_ckpt = {e: ck_t.get(f"PAIRED{e}") for e in CKPT}
    u_ckpt = {e: ck_t.get(f"UNPAIRED{e}") for e in CKPT}
    c1 = p_mono
    p_learn_ep = next((e for e in CKPT if p_ckpt[e] and p_ckpt[e]["on"]), None)
    c1b = p_learn_ep is not None
    log(f"  判据1  PAIRED w 随 epoch 单调上升：{'✓' if c1 else '✗'}"
        f"（co 恒 >0：{min(p_coes) > 0}）；习得拐点："
        + (f"epoch {p_learn_ep}（档 0/5 OFF、档 {p_learn_ep} 起 ON）" if p_learn_ep
           else "未出现（40 epoch 内测试全 OFF）"))
    log(f"         各档： " + "  ".join(
        f"ep{e}={'ON' if p_ckpt[e]['on'] else 'OFF'}(w={p_ckpt[e]['w']:.4f})" for e in CKPT))
    u_c0 = max(u_coes) == 0
    u_tests_off = all(t and not t["on"] for t in u_ckpt.values())
    c2 = u_c0 and u_flat and u_tests_off
    log(f"  判据2  UNPAIRED co≈0（max={max(u_coes)}）：{'✓' if u_c0 else '✗'}   "
        f"w 基本不动（max|Δw|={max(abs(x - W_INIT) for x in u_ws):.2e}）：{'✓' if u_flat else '✗'}   "
        f"测试恒 OFF：{'✓' if u_tests_off else '✗'}  ⇒ {'✓' if c2 else '✗'}")
    log(f"         各档： " + "  ".join(
        f"ep{e}={'ON' if u_ckpt[e]['on'] else 'OFF'}(w={u_ckpt[e]['w']:.4f})" for e in CKPT))
    c3 = same0
    log(f"  判据3  两组 epoch0 起点一致（同判定/同放电/同末电位）：{'✓' if c3 else '✗'}   "
        f"且 w0 下 R 不点火（先实测确认）：{'✓' if not t_p0['on'] else '✗'}")
    c4 = blank_ok
    log(f"  判据4  空白对照 R=0（全脑 {blank['total']:,} 放电）：{'✓' if c4 else '✗'}")
    n_write = 1 + 1 + max_epochs * 2          # 接线1 + 组间复位1 + 80 epoch
    c5 = all_writes_ok
    log(f"  判据5  每次改权重 nnz 恒 {expect_nnz:,}（只改 data）且回读一致："
        f"{'✓' if c5 else '✗'}（共 {n_write} 次写权重，含接线与组间复位）")
    c6 = c1b and u_tests_off and c2
    log(f"  判据6【核心】PAIRED 习得（拐点 {p_learn_ep}）且 UNPAIRED 未习得（全 OFF）："
        f"{'✓' if c6 else '✗'}")

    # ─────────────────────────────── 失败诊断
    if not c1b:
        log("\n  ⚠ PAIRED 未习得 —— 诊断（打印 w 曲线与测试档 R 逐拍+末电位已见 [W][T] 段）")
        w_final = p_ws[-1]
        w_need = w_thr / max(duty0, 1e-9)
        log(f"     w 曲线末值 {w_final:.6f} vs 测试跨阈口径 {w_need:.6f}：")
        if w_final < w_need:
            log(f"     ⇒ 判为「w 没涨够」：η·co={P['eta']:.3e}×{max(p_coes)} ×40 = "
                f"{P['eta'] * max(p_coes) * 40:.4f} 涨幅不足以跨阈"
                f"（解析允许按依据再调一次 η，本轮已调：{'是' if P['rescaled'] else '否'}）")
        else:
            log("     ⇒ 判为「涨够了但 R 点不着」：w 已超单路连续源口径，需查 A 末窗输入是否在场"
                "（见 [T] A末窗列）或 R 有别的输入；不作无依据扫参。")
        log("     测试档 R 逐拍见 [T] 前的各「测试」小节尾30 行，末电位见 [T] 表。")

    # ─────────────────────────────── [K] 判定
    ok = c1 and c1b and c2 and c3 and c4 and c5 and c6
    hr("═")
    log(f"[K] 判定：赫布联想学习 {'成立' if ok else '不成立 / 有未通过项'}")
    log(f"    判据1 w单调+拐点 {'✓' if c1 and c1b else '✗'}   判据2 对照干净 {'✓' if c2 else '✗'}   "
        f"判据3 起点一致 {'✓' if c3 else '✗'}   判据4 空白 {'✓' if c4 else '✗'}   "
        f"判据5 nnz/回读 {'✓' if c5 else '✗'}   判据6【核心】{'✓' if c6 else '✗'}")
    log(f"    机制读数：PAIRED co={min(p_coes)}~{max(p_coes)}/epoch、"
        f"w {p_ws[0]:.4f}→{p_ws[-1]:.4f}（η={P['eta']:.3e}"
        f"{'，ep1 后按解析调过一次' if P['rescaled'] else '，全程未调'}）；"
        f"UNPAIRED co≡0、w≡{W_INIT:g}")
    if p_learn_ep:
        log(f"    拐点 epoch {p_learn_ep}：w={p_ckpt[p_learn_ep]['w']:.6f} ≥ "
            f"w_thr {w_thr:.6f} ⇒ A 单独刺激 → R 点火；UNPAIRED 同档 w={W_INIT:g} 恒 OFF")
    else:
        log(f"    未出现拐点（40 epoch 内 PAIRED 测试全 OFF）；UNPAIRED w≡{W_INIT:g} 恒 OFF")
    log("═" * 104)
    log(f"输出：{LOG_PATH}")
    log("数据：data/fly-data-learn/（本次唯一新建目录；fly-data-noise / fly-data-fix 未碰）")
    log("═" * 104)
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
