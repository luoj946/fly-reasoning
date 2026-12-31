#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P54 完整流水线：学的前提 → 诊断 → 修复 → 复验（学习件进推理栈的深集成）

把 P37+P40 闭环中的前提 P1 换成学出来的判别器 R，端到端验证整条流水线成立。

前提 P1（学的）：R = P46 判别器（40 epoch 误差驱动复现终态 w_A=0.243480 / w_B=0.136564）；
  A 刺激 ⇒ R ON（周期 10 稀疏）、B 刺激 ⇒ R OFF。
  P1 的真/假两态 = 换刺激 A/B 实现（学件的两态在输入侧，不在接线侧）。
前提 P2、P3（造的）：手工比较器（P31/P32/P34 结构：置位 +60 / 复位 −60 / 自持 +30，不重标定）。
  位置对（index ≥3 稳态波节点；剪链保留时 E6–E9 全程不可达、E10+ 仅 B 组可达 ⇒ 只能取 E3/E4/E5）：
    P2 对 (E5, E4)：ON = 置位 E5 / 复位 E4 —— P51 已验证比较器（E4 末写 153；E5 末写
      319(A 直激)/154(B 波尾) 恒晚于 153 ⇒ 后写者胜 ⇒ ON）；OFF = 交换（置位 E4 / 复位 E5）。
    P3 对 (E4, E3)：ON = 置位 E4 / 复位 E3（末写 153 > 152 ⇒ ON）；OFF = 交换。
  两态在 A/B 两种刺激下都稳定：E3/E4 是纯波节点（A/B 直激都影响不到）；E5 在 A 组 319、
  B 组 154 都晚于 E4 的 153 ⇒ 比较器真值只由接线方向决定，与刺激选择解耦（推演关键）。
诊断：F_1 = P2∧P3、F_2 = P1∧P3、F_3 = M12 = P1∧P2、F_all = M12∧P3；diag_of 同 P37/P40。
修复：
  P1 阻塞 ⇒ 换刺激 B→A（学件的修复 = 换输入而非换接线 —— 与 P40 交换边修复的区别）；
  P2/P3 阻塞 ⇒ 交换置位/复位输入对（P40 式；同两条 (pre→post) 对仅 +60/−60 对调 ⇒ nnz 不变）。
双阻塞组 T4/T5 ⇒ 诊断「无单一解」；任一单一修复都修不好（阴性对照，与 T2/T3 修好构成对照）。

AND 口径（[D] 段：任何 P2/P3/AND 接线之前写入日志）：
  P1 稀疏腿：训练后 A 测试实测 R 周期 10 ⇒ 精确递推窗口 [0.615990, 0.656189) 取 0.64
    （P51 同款 and_window/pick_weight，算术取值非搜索）；R→M12、R→F_2 用此腿。
  M12→F_all：M12 = R∧P2 每 R 脉冲发一发 ⇒ 输出同为周期 10 稀疏 ⇒ 同窗口 0.64。
  连续腿 0.103（P26/P32 双连续口径：单路 v_ss=0.9428 静默 / 双路 1.1133 周期 12）；
  F_1 = P2∧P3 双比较器连续源 ⇒ 0.103/0.103。

实验矩阵 11 组（5 基线 + 2 正确修复 + 4 单一修复阴性对照；组内 stim/p2/p3 均为修复后有效值）：
  T1      A ON  ON  → F_all ON   诊断 无阻塞
  T2      B ON  ON  → OFF        诊断 阻塞=P1 → 修复 换刺激 B→A → ON
  T3      A OFF ON  → OFF        诊断 阻塞=P2 → 修复 交换 P2 → ON
  T4      B ON  OFF → OFF        诊断 无单一解（P1、P3 双假）
          T4-fix1 换刺激 B→A（P1 修好、P3 仍假）→ 仍 OFF；T4-fix2 交换 P3（P3 修好、P1 仍假）→ 仍 OFF
  T5      B OFF ON  → OFF        诊断 无单一解（P1、P2 双假）
          T5-fix1 换刺激 B→A（P1 修好、P2 仍假）→ 仍 OFF；T5-fix2 交换 P2（P2 修好、P1 仍假）→ 仍 OFF

判据（5 条）
  1 [D] 期望表 + P1 稀疏腿权重推导先行（接线前；磁盘状态自检 14 条流水线边全部不存在）
  2 训练阶段复现 P46 终值（w_A=0.243480 / w_B=0.136564、A=ON/B=OFF、每次写 nnz 自检+回读）
  3 5 组基线诊断全部正确（含 T4/T5 两组无单一解）
  4【核心】T2/T3 修复后 F_all 翻 ON 且诊断变「无阻塞」；T4/T5 四个单一修复后 F_all 仍 OFF（阴性对照）
  5 前提层 R/比较器各自正确（11×3）、链外残余 0、nnz 自检（11 组恒 BASE+16）、空白对照 0

读法：末窗 t≥220（STEPS=320，刺激全程 320 步 + E0 前 150 步）；判 ON = 末窗 ≥1 发。
失败分层（不调参、不扫参）：层1 学件（训练复现）/ 层2 前提层 / 层3 AND 腿权重（允许按占空比重推一次，
  须写依据）/ 层4 修复动作 / 层5 基础项（残余·nnz·回读·空白）。

硬约束：只写 src/build/p54_pipeline.py、results/p54_pipeline.log、新建 data/fly-data-pipeline/；
        不碰其他 data 目录（fly-data-robust2 等并行任务目录）；不改 docs；不 commit；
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")        # 原件（只读）
DD = os.path.join(ROOT, "data", "fly-data-pipeline")         # 本次新建（唯一写的数据目录）
LOG_PATH = os.path.join(ROOT, "results", "p54_pipeline.log")

STEPS = 320
TRAIN_STIM = 150              # 训练刺激窗（前 150 步）
STIM_STEPS = 150              # 流水线运行的 E0 链驱动窗
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                  # 末窗 t≥220（STEPS=320）
TRACE_N = 30
ETA = 7.782662e-04            # P46 第 2 轮验证 η（P49/P51 同值复现过）
W_A_INIT = 0.010              # 初值：太弱（故意错）
W_B_INIT = 0.300              # 初值：太强（故意错）
BASE_NNZ = 25582997
NNZ_R = BASE_NNZ + 2          # 训练态：+W[R,A]、+W[R,B]（剪链只改 data，nnz 不变）
NNZ_PIPE = BASE_NNZ + 16      # 流水线态：训练态 +14（比较器 6 + 自持含在内 6 + AND 8 → 共 14）
CELL_TYPE = "KCab"
CHAIN_W = 30.0
MAX_EPOCH = 40                # 20 A 试次 + 20 B 试次（P46 同）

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

A = E[5]                      # 刺激 A = E5（直激每步/波尾，末写恒晚于 E4）
B = E[10]                     # 刺激 B = E10
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # 剪 A→B 原生链 5 条（data→0）

# 比较器位置对（index ≥3 稳态波节点；ON 态 = (置位, 复位)）
P2_IDX = (5, 4)               # ON: set E5 / rst E4；OFF = 交换
P3_IDX = (4, 3)               # ON: set E4 / rst E3；OFF = 交换

NAMES = ["R", "P2", "P3", "M12", "F_all", "F_1", "F_2"]
ND = {}                       # 节点名 → int（[A] 段填充）

# 11 组：stim/p2/p3 均为「修复后」有效值
CASES = [
    dict(tag="T1",      stim="A", p2=True,  p3=True,  fix="—",
         fix_kind=None, src=None),
    dict(tag="T2",      stim="B", p2=True,  p3=True,  fix="—",
         fix_kind=None, src=None),
    dict(tag="T2-fix",  stim="A", p2=True,  p3=True,
         fix="换刺激 B→A（学件修复：换输入不换接线）", fix_kind="stim", src="T2"),
    dict(tag="T3",      stim="A", p2=False, p3=True,  fix="—",
         fix_kind=None, src=None),
    dict(tag="T3-fix",  stim="A", p2=True,  p3=True,
         fix="交换 P2 置位/复位输入对（P40 式，nnz 不变）", fix_kind="swapP2", src="T3"),
    dict(tag="T4",      stim="B", p2=True,  p3=False, fix="—",
         fix_kind=None, src=None),
    dict(tag="T4-fix1", stim="A", p2=True,  p3=False,
         fix="对照单一修复① 换刺激 B→A（P1 修好、P3 仍假 → 预期仍 OFF）",
         fix_kind="stim", src="T4"),
    dict(tag="T4-fix2", stim="B", p2=True,  p3=True,
         fix="对照单一修复② 交换 P3（P3 修好、P1 仍假 → 预期仍 OFF）",
         fix_kind="swapP3", src="T4"),
    dict(tag="T5",      stim="B", p2=False, p3=True,  fix="—",
         fix_kind=None, src=None),
    dict(tag="T5-fix1", stim="A", p2=False, p3=True,
         fix="对照单一修复① 换刺激 B→A（P1 修好、P2 仍假 → 预期仍 OFF）",
         fix_kind="stim", src="T5"),
    dict(tag="T5-fix2", stim="B", p2=True,  p3=True,
         fix="对照单一修复② 交换 P2（P2 修好、P1 仍假 → 预期仍 OFF）",
         fix_kind="swapP2", src="T5"),
]
BASE_TAGS = ["T1", "T2", "T3", "T4", "T5"]
FIX_ON_TAGS = ["T2-fix", "T3-fix"]                    # 修复后应翻 ON
FIX_OFF_TAGS = ["T4-fix1", "T4-fix2", "T5-fix1", "T5-fix2"]   # 单一修复阴性对照，应保持 OFF

M_DECAY = None
M_TONIC = None
W_THR = None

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
    """流水线运行：E0 链驱动前 150 步 + 刺激全程 320 步（P51 组合口径）。"""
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
def run_test(label, stim_fn, wA, wB):
    pname = "A" if stim_fn is stim_a_test else "B"
    present = A if pname == "A" else B
    other = B if pname == "A" else A
    oname = "B" if pname == "A" else "A"
    fb = load_fb(DD, f"测试 {label}")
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


# ────────────────────────────────────────────────────────── 训练（P46 模板）
def train(eta, tag, wA=W_A_INIT, wB=W_B_INIT):
    """交替 epoch 训练 40 次（奇=A、偶=B）。返回 (hist, writes_ok)。"""
    R = ND["R"]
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
    return blank["total"] == 0


# ────────────────────────────────────────────────────────── AND 权重解析窗口
def and_window(T, w_cont):
    """稀疏路（周期 T）→ AND 的解析窗口（精确递推，P46 r_model 同款语义）。

    下界（双输入必须点火）：F 每逢稀疏脉冲放电 ⇒ 上次放电后 T−1 拍只有连续腿，
      脉冲拍 v = v_pre·d + tonic + gain·(w_cont + W) ≥ 1。
    上界（仅稀疏脉冲必须静默）：无连续腿时的周期轨道峰值 V∞ < 1。
    返回 (lower, upper, 诊断用中间量 dict)。
    """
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
    """诊断规则（期望与实测共用同一函数，P37/P40 同款）：F_all ON ⇒ 无阻塞；否则看 ON 的 F_i。"""
    if f_all:
        return "无阻塞"
    on = [i for i, x in ((1, f1), (2, f2), (3, f3)) if x]
    if len(on) == 1:
        return f"阻塞=P{on[0]}"
    if len(on) == 0:
        return "无单一解"
    return "多阻塞(" + "+".join(f"P{i}" for i in on) + ")"


def expect_case(c):
    """由语义逐组算出期望；不读任何实测。stim/p2/p3 = 修复后有效值。"""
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


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh, M_DECAY, M_TONIC, W_THR, W_SPARSE
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P54  完整流水线：学的前提 → 诊断 → 修复 → 复验（学习件进推理栈的深集成）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"A=E5(#{A})  B=E10(#{B})  η={ETA:g}（P46 第 2 轮验证值，P49/P51 同值复现过）")
    log("前提 P1 = 学的 R（P46 判别器，40 epoch 复现终态；真/假两态 = 换刺激 A/B）")
    log("前提 P2/P3 = 造的比较器（P31/P32/P34 结构；位置对 P2=(E5,E4)、P3=(E4,E3)，index ≥3 稳态节点）")
    log("诊断 F_1=P2∧P3、F_2=P1∧P3、F_3=M12=P1∧P2、F_all=M12∧P3（P37 结构）")
    log("修复 P1 阻塞 ⇒ 换刺激 B→A（学件：换输入不换接线）；P2/P3 阻塞 ⇒ 交换边（P40 式）")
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
    log("\n[0] 建 data/fly-data-pipeline（从 fly-data-depth20 复制；本次唯一写的数据目录）")
    if os.path.isdir(DD):
        for _ in range(5):
            try:
                shutil.rmtree(DD)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-pipeline")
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
    log("      剪链保留 ⇒ 流水线运行中 R 的输入与 P46 复现测试逐拍等价（[D] 段论证）。")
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
    tests = {}
    tests["finalA"] = run_test("终态A", stim_a_test, wA_fin, wB_fin)
    tests["finalB"] = run_test("终态B", stim_b_test, wA_fin, wB_fin)

    # 判据2：训练阶段复现 P46 终态
    log("\n" + "─" * 104)
    log("[J2] 判据2【训练复现 P46 终态】")
    c_w = (abs(wA_fin - 0.243480) < 1e-6 and abs(wB_fin - 0.136564) < 1e-6)
    c_t = tests["finalA"]["on"] and (not tests["finalB"]["on"])
    c2 = c_w and c_t and writes_ok
    log(f"    w_A={wA_fin:.6f}（P46 终态 0.243480）"
        f"{'✓' if abs(wA_fin - 0.243480) < 1e-6 else '✗'}   "
        f"w_B={wB_fin:.6f}（P46 终态 0.136564）"
        f"{'✓' if abs(wB_fin - 0.136564) < 1e-6 else '✗'}")
    log(f"    A 测试 {'ON' if tests['finalA']['on'] else 'OFF'}"
        f"（R总 {tests['finalA']['r_cnt']} 末窗 {tests['finalA']['r_late']} 周期 {tests['finalA']['G']} "
        f"间隔 {tests['finalA']['gaps']}）  "
        f"B 测试 {'ON' if tests['finalB']['on'] else 'OFF'}"
        f"（R总 {tests['finalB']['r_cnt']} 末窗 {tests['finalB']['r_late']} "
        f"末电位 {tests['finalB']['v_end']:.6f}）"
        f"  ⇒ {'✓' if c_t else '✗'}")
    log(f"    训练期每次改权重 nnz 恒 {NNZ_R:,} 且回读一致：{'✓' if writes_ok else '✗'}  "
        f"⇒ {'✓' if c2 else '✗'}")

    # ─────────────────────────────── [D] 占空比实测 + 稀疏腿推导 + 期望表（流水线接线之前）
    log("\n" + "═" * 104)
    log("[D] 第一步（必须）：R 占空比实测 + P1 稀疏腿解析推导 + 11 组期望表 —— 写入时点：")
    log("    weights.npz = 训练终态（仅 W[R,A]/W[R,B] 两条终值 + 5 条剪链 data=0），")
    log(f"    P2/P3/M12/F_1/F_2/F_all 尚未接任何边（nnz={NNZ_R:,}）；")
    log("    本段之后才进入 [G] 流水线接线（任何比较器/AND 接线 = 本段之后）。")
    hr("═")

    # 自检：14 条流水线边此刻全部不存在（磁盘状态证明 [D] 先行）
    # （直接列 (pre,post) 对，不走 build_spec —— 那时 W_SPARSE 还没定值）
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
    log(f"\n    实测（刺激 A 全程 320 步，P46 复现口径）：R 首放 {finA['r_first']}  "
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
    log("      E6–E9 不放电、B 不被链点着；A 直激下 A 每步都放（P51 探针 320/320）⇒")
    log("      R 输入逐拍相同、周期同为 10；R 的原生入边邻居在流水线中不放电（选点保证）")
    log("      且 R 的出边只有 →M12/→F_2（无回授）⇒ R 占空比在流水线运行中不变。")
    log("      B 组：A 走波尾（~38 发，t≤154），P51 K3 实测 R 末窗 0；本实验逐组前提层复验。")
    log("")
    log("    AND 结构（诊断栈 4 个 AND，P37 同构）：")
    log("      F_1 = P2∧P3   双比较器连续源：每路 {W_AND:g}（P26/P32 双连续口径，单路静默/双路周期12）")
    log("      F_2 = P1∧P3   P1 稀疏腿 + P3 连续腿")
    log("      M12 = P1∧P2   P1 稀疏腿 + P2 连续腿（F_3 复用）")
    log("      F_all = M12∧P3  M12 稀疏腿（M12 每 R 脉冲发一发 ⇒ 同为周期 10）+ P3 连续腿")
    log("")
    T_eff = min(gap_set) if gap_set else 10
    if not gap_set:
        log("    ⚠ 无实测间隔（R 未放电）—— 退化用 P46 已验证周期 10 定窗（如实标注）")
    lower, upper, dg = and_window(T_eff, W_AND)
    W_SPARSE, w_note = pick_weight(lower, upper)
    log(f"    P1 稀疏腿解析窗口（周期 T={T_eff}，精确递推 = P46 r_model 同款语义："
        f"v←v·d+输入，≥1 当拍放电并归零）：")
    log(f"      参数 decay={dg['d']:.6f} tonic={dg['ton']:.4f} v_rest={dg['v_rest']:.6f}  "
        f"连续腿单路稳态 v_ss({W_AND:g})={dg['vss_c']:.6f}（<1 静默 ✓）")
    log(f"      下界【双输入必点火】：放电后 T−1={T_eff - 1} 拍连续输入到达 "
        f"v_pre = v_ss·(1-d^({T_eff}-1)) = {dg['v_pre']:.6f}；脉冲拍")
    log(f"        v' = v_pre·d + tonic + gain·({W_AND:g}+W) = "
        f"{dg['v_pre'] * dg['d'] + dg['ton'] + GAIN * W_AND:.6f} + {GAIN:g}·W ≥ 1  "
        f"⇒ W ≥ {lower:.6f}")
    log(f"      上界【仅稀疏脉冲必静默】：周期轨道 V∞ = (plain·d + tonic + gain·W)/(1-d^T)，"
        f"plain={dg['plain']:.6f}")
    log(f"        V∞ < 1 ⇒ W < {upper:.6f}")
    log(f"      窗口 W ∈ [{lower:.6f}, {upper:.6f})  ⇒ 取值：{w_note}")
    log(f"      （P51 组合同口径窗口 [0.615990, 0.656189) 取 0.64 —— "
        f"{'逐值一致 ✓' if abs(lower - 0.615990) < 1e-5 and abs(upper - 0.656189) < 1e-5 else f'本实测 [{lower:.6f},{upper:.6f})'}）")
    log(f"      取值余量：下界侧 v'={dg['v_pre'] * dg['d'] + dg['ton'] + GAIN * (W_AND + W_SPARSE):.6f}"
        f"（≥1 需点火）；上界侧峰值 "
        f"{(dg['plain'] * dg['d'] + dg['ton'] + GAIN * W_SPARSE) / (1 - dg['d'] ** T_eff):.6f}"
        f"（<1 需静默）")
    in_win = lower <= W_SPARSE < upper
    log(f"      落窗自检：{'✓' if in_win else '✗'}")
    log("")
    log("    比较器位置对选择（index ≥3 稳态节点；为什么不是 P37 的 E12/E8/E16）：")
    log("      剪链保留（R 的 P46 结构必须保留）⇒ E6–E9 全程不可达；")
    log("      E10+ 仅 B 组经 E10 直激可达、A 组全程不可达 ⇒ E8/E12/E16 无法在两种刺激下")
    log("      同时给出稳定的置位/复位末写序（A 组死节点当置位端 ⇒ 比较器恒 OFF，T1 无法 ON）。")
    log("      ⇒ 只能取剪链下两刺激都可达的稳态波节点 E3/E4/E5（index ≥3）：")
    log("        末写序（P51 探针实测，E0×150 波 + 直激）：E3=152、E4=153、E5=154(A 波尾)/319(A 直激)")
    log("        P2 对 (E5,E4)：ON 置位 E5/复位 E4 —— 154(B)/319(A) > 153 恒成立；")
    log("          OFF 交换后置位 E4(153)/复位 E5(154/319) 恒更晚 ⇒ 恒 OFF。")
    log("        P3 对 (E4,E3)：ON 置位 E4(153)/复位 E3(152) 恒晚 ⇒ ON；OFF 交换 ⇒ OFF。")
    log("        E3/E4 纯波节点不受 A/B 直激影响（无回边）⇒ 比较器真值只由接线方向决定，")
    log("        与刺激选择解耦（换刺激 B→A 的修复只动 P1，不翻转 P2/P3 —— 推演关键）。")
    log("      比较器权重：W_SET=+60  W_RST=−60  W_SELF=+30（P31/P32/P34 已验证，不重标定）。")
    log("")
    log("    修复动作定义（区别写清）：")
    log("      P1（学的）阻塞 ⇒ 换刺激 B→A：P1 由假变真 —— 不改任何边（学件修复在输入侧）。")
    log("      P2/P3（造的）阻塞 ⇒ 交换置位/复位输入对（P40 式）：同两条 (pre→post) 对，")
    log("        仅 +60/−60 对调 ⇒ nnz 不变（比较器真值翻转）。")
    log("")
    log("    诊断规则（同 P37/P40）：F_all ON ⇒ 无阻塞；否则看 ON 的 F_i 集合 ——")
    log("        恰 1 个 ON ⇒ 阻塞=该前提；0 个 ON ⇒ 无单一解（≥2 前提为假）；≥2 个 ON ⇒ 逻辑不可达")
    log("")
    log("    11 组完整期望表（跑之前写入；stim/p2/p3 = 修复后有效值；判 ON = 末窗 t≥220 ≥1 发）：")
    log(f"  {'组':<9s}{'刺激':>4s}{'P2cfg':>7s}{'P3cfg':>7s} │{'修复动作':<44s} │"
        f"{'P1':>5s}{'P2':>5s}{'P3':>5s} │{'F_1':>5s}{'F_2':>5s}{'M12':>5s}{'F_all':>7s} │ 诊断")
    EXPECT = {}
    for c in CASES:
        x = expect_case(c)
        EXPECT[c["tag"]] = x
        log(f"  {c['tag']:<9s}{c['stim']:>4s}"
            f"{'ON' if c['p2'] else 'OFF':>7s}{'ON' if c['p3'] else 'OFF':>7s} │"
            f"{c['fix']:<44s} │"
            f"{onoff(x['P1']):>5s}{onoff(x['P2']):>5s}{onoff(x['P3']):>5s} │"
            f"{onoff(x['F_1']):>5s}{onoff(x['F_2']):>5s}{onoff(x['M12']):>5s}"
            f"{onoff(x['F_all']):>7s} │ {x['diag']}")
    log("")
    log("    期望推演对账（任务书 5 行矩阵）：")
    log("      T1 (A,ON,ON) → F_all ON 诊断「无阻塞」；T2 (B,ON,ON) → OFF「阻塞=P1」，换刺激 → ON")
    log("      T3 (A,OFF,ON) → OFF「阻塞=P2」，交换 P2 → ON")
    log("      T4 (B,ON,OFF)：P1、P3 双假 ⇒ 3 个 F_i 全 OFF ⇒「无单一解」；")
    log("        fix1 换刺激只修 P1（P3 仍假）、fix2 交换 P3 只修 P3（P1 仍假）⇒ 任一单一修复仍 OFF")
    log("      T5 (B,OFF,ON)：P1、P2 双假 ⇒「无单一解」；fix1 只修 P1、fix2 只修 P2 ⇒ 仍 OFF")
    log("")
    log("    权重表：比较器 置位 {W_SET:+g} / 复位 {W_RST:+g} / 自持 {W_SELF:+g}；"
        "AND 连续腿 {W_AND:g}；P1 稀疏腿 {W_SPARSE:g}（R→M12、R→F_2、M12→F_all 同腿）".replace(
            "{W_SET:+g}", f"{W_SET:+g}").replace("{W_RST:+g}", f"{W_RST:+g}")
        .replace("{W_SELF:+g}", f"{W_SELF:+g}").replace("{W_AND:g}", f"{W_AND:g}")
        .replace("{W_SPARSE:g}", f"{W_SPARSE:g}"))
    log(f"    边数预算：训练态 {NNZ_R:,}（+2）；每组流水线态 = 训练态 +14"
        f"（比较器输入 4 + 自持 2 + AND 8）= {NNZ_PIPE:,}（= {BASE_NNZ:,}+16）；")
    log("      11 组边集合完全相同（ON/OFF 只调 +60/−60 方向，换刺激不改边）⇒ nnz 恒等")
    log("    nnz 预算自检项：11 组全部 = NNZ_PIPE 且彼此相同（判据5）")

    # ─────────────────────────────── [G] 流水线 11 组
    log("\n" + "═" * 104)
    log("[G] 流水线接线 + 11 组运行（学的前提 P1 × 造的前提 P2/P3 → 诊断 → 修复 → 复验）")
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
    res = {}
    runs_ok = True
    link_rows = []
    for c in CASES:
        tag = c["tag"]
        present = A if c["stim"] == "A" else B
        x = EXPECT[tag]
        spec = build_spec(c["p2"], c["p3"], ND)

        # 诊断 → 修复 联动日志（修复动作必须由上组实测诊断引出 / 或对照协议）
        if c["src"] is not None:
            src_diag = res[c["src"]]["diag_meas"]
            if src_diag.startswith("阻塞="):
                indicated = src_diag.split("=")[1]
                want_kind = {"P1": "stim", "P2": "swapP2", "P3": "swapP3"}[indicated]
                link_ok = (c["fix_kind"] == want_kind)
                link_rows.append((tag, link_ok))
                log(f"\n    联动：上组 {c['src']} 诊断「{src_diag}」⇒ 应执行修复 "
                    f"{want_kind}；本组实际 {c['fix_kind']}  "
                    f"{'✓ 匹配' if link_ok else '✗ 不匹配'}")
            else:
                link_rows.append((tag, True))     # 无单一解 ⇒ 无指修复，对照尝试不参与匹配
                log(f"\n    联动：上组 {c['src']} 诊断「{src_diag}」⇒ 无指修复；"
                    f"本组为对照协议单一修复「{c['fix']}」（预期仍 OFF）")

        log(f"\n  ── 组 {tag}  刺激 {c['stim']}（{'A' if present == A else 'B'}）全程 {STEPS} 步 "
            f"+ E0 前 {STIM_STEPS} 步   P2={'ON' if c['p2'] else 'OFF'} "
            f"P3={'ON' if c['p3'] else 'OFF'}   修复：{c['fix']}")
        log(f"     期望 P1={onoff(x['P1'])} P2={onoff(x['P2'])} P3={onoff(x['P3'])} │ "
            f"F_1={onoff(x['F_1'])} F_2={onoff(x['F_2'])} M12={onoff(x['M12'])} "
            f"F_all={onoff(x['F_all'])} │ 诊断期望「{x['diag']}」")
        for pre, post, w, lab in spec:
            log(f"     接线 {lab:<52s} W[{post}, {pre}] = {w:+g}")

        # nnz 自检 + 写盘
        Wg = add_edges(W_train, [(a, b, cc) for a, b, cc, _ in spec])
        nnz_ok = int(Wg.nnz) == NNZ_PIPE
        log(f"     nnz 自检：{NNZ_R:,} + {len(spec)} = {NNZ_PIPE:,}  实测 {Wg.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        save_W(DD, Wg)
        del Wg
        gc.collect()

        # 回读（CSR + fb CSC）
        Wchk = read_W(DD)
        cuts_rb = [edge_val(Wchk, pre, post) for pre, post in CUT_EDGES]
        ctrl_rb = edge_val(Wchk, E[10], E[11])
        nnz_rb = int(Wchk.nnz)
        want_pairs = [(A, R, wA_fin), (B, R, wB_fin)] + \
                     [(a, b, cc) for a, b, cc, _ in spec]
        bad_csr = check_pairs(Wchk, want_pairs)
        cuts_ok = all(v is not None and abs(v) < 1e-12 for v in cuts_rb)
        ctrl_ok = ctrl_rb is not None and abs(ctrl_rb - CHAIN_W) < 1e-3
        csr_ok = (nnz_rb == NNZ_PIPE and not bad_csr and cuts_ok and ctrl_ok)
        del Wchk
        gc.collect()
        log(f"     回读 CSR：nnz={nnz_rb:,}  16 条目标边全一致：{'✓' if not bad_csr else '✗ ' + str(bad_csr)}  "
            f"剪链={cuts_rb} 对照={ctrl_rb:+g}  {'✓' if csr_ok else '✗'}")

        fb = load_fb(DD, f"组 {tag}")
        bad_fb = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            if not (isinstance(got, float) and abs(got - w) < 1e-6):
                bad_fb.append((lab, got, w))
        log(f"     回读 fb CSC 全 {len(spec)} 条一致：{'✓' if not bad_fb else '✗ ' + str(bad_fb)}")
        runs_ok = runs_ok and nnz_ok and csr_ok and not bad_fb

        r = run_sim(fb, make_group_stim(present), watch)
        del fb
        gc.collect()
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][ND[nm]] for nm in NAMES)
        resid = r["total"] - e_sum - i_sum - n_sum
        late_present = sum(1 for t in range(LATE_T, STEPS) if present in r["per"][t])
        stim_ok = (late_present == STEPS - LATE_T)
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  读出 {n_sum} "
            f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        gE = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
              if r["first"].get(E[i]) is not None and r["first"].get(E[i + 1]) is not None]
        log(f"     E 首放 {[r['first'].get(e) for e in E][:10]}...  每跳延迟 "
            f"{sorted(set(gE)) if gE else '—'}   "
            f"刺激 {c['stim']} 末窗 {late_present}/{STEPS - LATE_T} "
            f"{'✓' if stim_ok else '✗'}")
        row = dict(tag=tag, resid=resid, nnz_ok=nnz_ok, nnz=nnz_rb, csr_ok=csr_ok,
                   fb_ok=not bad_fb, total=r["total"], late_present=late_present,
                   stim_ok=stim_ok, spec_ok=True, per=r["per"], exp=x, case=c)
        m = {}
        for nm in NAMES:
            nd = ND[nm]
            late = [t for t in r["times"][nd] if t >= LATE_T]
            li = lock_info(r["times"][nd])
            duty = len(late) / float(STEPS - LATE_T)
            on = len(late) > 0
            m[nm] = on
            log(f"     {nm:<5s}#{nd:<7d} 首放 {str(r['first'].get(nd)):>4s}  "
                f"总 {r['counts'][nd]:>4d}  末窗 {len(late):>3d}  占空 {duty:>5.2f}  "
                f"末电位 {r['v'][nd]:.6f}  间隔 {li['gaps']}  周期 {li['G']}  "
                f"→ {onoff(on)}")
            log(f"          时刻 {fmt_times(r['times'][nd])}")
            row[nm] = dict(on=on, late=len(late), cnt=r["counts"][nd], duty=duty,
                           v_end=r["v"][nd], gaps=li["gaps"], G=li["G"],
                           times=list(r["times"][nd]), first=r["first"].get(nd))
        m["P1"] = m["R"]      # 前提 P1 的读数挂在学件节点 R 上（期望表键名是 P1）
        log("     尾30 t=%d..%d" % (STEPS - TRACE_N, STEPS - 1))
        log("       刺激 " + bits(r["per"], present, STEPS - TRACE_N, STEPS))
        for nm in NAMES:
            log(f"       {nm:<5s}" + bits(r["per"], ND[nm], STEPS - TRACE_N, STEPS))
        ok_p = {k: (m[k] == x[k]) for k in ("P1", "P2", "P3")}
        ok_f = {k: (m[k] == x[k]) for k in ("F_1", "F_2", "M12", "F_all")}
        f_all_by_meas = m["P1"] and m["P2"] and m["P3"]
        ok_fall_meas = (m["F_all"] == f_all_by_meas)
        diag_m = diag_of(m["F_all"], m["F_1"], m["F_2"], m["M12"])
        ok_diag = (diag_m == x["diag"])
        row["ok_p"], row["ok_f"], row["ok_diag"] = ok_p, ok_f, ok_diag
        row["diag_meas"], row["diag_exp"] = diag_m, x["diag"]
        row["ok_fall_meas"] = ok_fall_meas
        row["meas"] = m
        log(f"     ⇒ 末窗判定 P1 {onoff(m['P1'])} / P2 {onoff(m['P2'])} / P3 {onoff(m['P3'])} │ "
            f"F_1 {onoff(m['F_1'])} F_2 {onoff(m['F_2'])} M12 {onoff(m['M12'])} │ "
            f"F_all {onoff(m['F_all'])}")
        log(f"     ⇒ 前提实测 {sum(ok_p.values())}/3 {'✓' if all(ok_p.values()) else '✗'}   "
            f"F 层实测 {sum(ok_f.values())}/4 {'✓' if all(ok_f.values()) else '✗'}   "
            f"F_all=实测前提AND {'✓' if ok_fall_meas else '✗'}")
        log(f"     ⇒ 诊断：实测「{diag_m}」 期望「{x['diag']}」  {'✓' if ok_diag else '✗'}")
        res[tag] = row

    del W_train
    gc.collect()

    # ─────────────────────────────── [H] 结果表
    log("\n" + "═" * 104)
    log("[H] 11 组结果表（前提 → F 层 → F_all → 诊断；修复组与源组并列）")
    hr("═")
    log(f"  {'组':<9s}{'刺激':>4s}{'P2':>5s}{'P3':>5s} │"
        f"{'P1':>5s}{'P2':>5s}{'P3':>5s} │{'F_1':>5s}{'F_2':>5s}{'M12':>5s}{'F_all':>7s} │"
        f"{'F_all期':>8s} │{'诊断实测':<12s}{'诊断期望':<12s}{'✓':>3s} │{'残余':>5s}")
    for c in CASES:
        tag = c["tag"]
        r, x = res[tag], EXPECT[tag]
        m = r["meas"]
        log(f"  {tag:<9s}{c['stim']:>4s}{'ON' if c['p2'] else 'OFF':>5s}"
            f"{'ON' if c['p3'] else 'OFF':>5s} │"
            f"{onoff(m['P1']):>5s}{onoff(m['P2']):>5s}{onoff(m['P3']):>5s} │"
            f"{onoff(m['F_1']):>5s}{onoff(m['F_2']):>5s}{onoff(m['M12']):>5s}"
            f"{onoff(m['F_all']):>7s} │"
            f"{onoff(x['F_all']):>8s} │{r['diag_meas']:<12s}{r['diag_exp']:<12s}"
            f"{'✓' if r['ok_diag'] else '✗':>3s} │{r['resid']:>5d}")

    # ─────────────────────────────── [Z] 最终空白对照（T1 全接线配置）
    log("\n" + "═" * 104)
    log("[Z] 最终空白对照（T1 全接线配置下不刺激任何东西）")
    hr("═")
    # 当前盘 = 末组 T5-fix2 配置；其 14 条边集合与 T1 完全相同（ON/OFF 只调方向），
    # 把 14 条边值写成 T1 目标值即为 T1 全接线配置（刺激在空白对照中不存在，stim 无关）
    Wcur = read_W(DD)
    nnz_cur = int(Wcur.nnz)
    del Wcur
    gc.collect()
    Wb = read_W(DD)
    t1_spec = build_spec(True, True, ND)
    modified = 0
    for a, b, w, _ in t1_spec:
        s, e = int(Wb.indptr[b]), int(Wb.indptr[b + 1])
        hit = np.where(Wb.indices[s:e] == a)[0]
        if len(hit) == 0:
            continue
        Wb.data[s + int(hit[0])] = w
        modified += 1
    nnz_ok_z = (int(Wb.nnz) == NNZ_PIPE and modified == 14)
    save_W(DD, Wb)
    del Wb
    gc.collect()
    log(f"    当前盘 nnz={nnz_cur:,}（末组 T5-fix2 配置）；改为 T1 全接线配置："
        f"14 条边写为目标值 {modified}/14  nnz={NNZ_PIPE:,}  {'✓' if nnz_ok_z else '✗'}")
    fb = load_fb(DD, "最终空白")
    blank2 = run_sim(fb, stim_blank, watch)
    del fb
    gc.collect()
    log(f"    空白跑 {STEPS} 步：全脑 {blank2['total']:,}  耗时 {blank2['secs']:.1f}s")
    log(f"    空白对照全静默：{'✓' if blank_ok(blank2) else '✗'}")

    # ─────────────────────────────── [J] 失配详查 + 判据
    log("\n" + "═" * 104)
    log("[J] 失配详查 + 判据汇总")
    hr("═")

    def print_detail(tag):
        r = res[tag]
        m, x = r["meas"], r["exp"]
        log(f"    ⚠ {tag} 失配：")
        log(f"      实测 P1 {onoff(m['P1'])}/期望 {onoff(x['P1'])}  "
            f"P2 {onoff(m['P2'])}/{onoff(x['P2'])}  P3 {onoff(m['P3'])}/{onoff(x['P3'])}  "
            f"F_1 {onoff(m['F_1'])}/{onoff(x['F_1'])}  F_2 {onoff(m['F_2'])}/{onoff(x['F_2'])}  "
            f"M12 {onoff(m['M12'])}/{onoff(x['M12'])}  "
            f"F_all {onoff(m['F_all'])}/{onoff(x['F_all'])}  "
            f"诊断「{r['diag_meas']}」/期望「{x['diag']}」")
        for nm in NAMES:
            e = r[nm]
            log(f"      {nm:<5s}#{ND[nm]:<7d} 末窗 {e['late']:>3d} 占空 {e['duty']:.2f} "
                f"末电位 {e['v_end']:.6f} 间隔 {e['gaps']}")
            log("        尾30 " + bits(r["per"], ND[nm], STEPS - TRACE_N, STEPS))

    n_mismatch = 0
    for c in CASES:
        tag = c["tag"]
        r = res[tag]
        fully_ok = all(r["ok_p"].values()) and all(r["ok_f"].values()) and r["ok_diag"]
        if not fully_ok:
            n_mismatch += 1
            print_detail(tag)
    if n_mismatch == 0:
        log("    无失配：11 组 × 7 节点全部与推演一致"
            "（前提层 33/33、F 层 44/44、诊断 11/11）。")

    # ── 判据1：[D] 先行
    log("\n" + "─" * 104)
    log("判据1【[D] 期望表 + P1 稀疏腿推导先行（接线前）】")
    c1 = d先行
    log(f"    [D] 段在 [G] 任何流水线接线之前写入（代码顺序 + 磁盘状态自检："
        f"nnz={nnz_d:,}={NNZ_R:,}、14 条流水线边全不存在）"
        f"  实测周期 {finA['G']} 间隔 {gap_set} → 窗口 [{lower:.6f}, {upper:.6f}) 取 {W_SPARSE:g}  "
        f"{'✓' if c1 else '✗'}")

    # ── 判据2 已在 [J2] 计算（c2）

    # ── 判据3：5 组基线诊断
    log("\n" + "─" * 104)
    log("判据3【5 组基线诊断全部正确（含两组无单一解）】")
    c3_rows = []
    for tag in BASE_TAGS:
        r = res[tag]
        hit = r["diag_meas"] == r["diag_exp"]
        c3_rows.append(hit)
        log(f"    {tag:<9s} 诊断实测「{r['diag_meas']:<10s}」期望「{r['diag_exp']:<10s}」  "
            f"F_all {onoff(r['meas']['F_all'])}  {'✓' if hit else '✗'}")
    c3 = all(c3_rows)

    # ── 判据4：核心 —— 修复后翻 ON / 单一修复阴性
    log("\n" + "─" * 104)
    log("判据4【核心】T2/T3 修复后 F_all 翻 ON；T4/T5 单一修复后仍 OFF（阴性对照）")
    c4_rows = []
    for tag in FIX_ON_TAGS:
        r = res[tag]
        hit = bool(r["meas"]["F_all"]) and r["diag_meas"] == "无阻塞"
        c4_rows.append(hit)
        log(f"    {tag:<9s} F_all {onoff(r['meas']['F_all'])}（期望 ON）  "
            f"诊断「{r['diag_meas']}」（期望 无阻塞）  "
            f"修复动作：{r['case']['fix']}  {'✓' if hit else '✗'}")
    for tag in FIX_OFF_TAGS:
        r = res[tag]
        hit = not r["meas"]["F_all"]
        c4_rows.append(hit)
        log(f"    {tag:<9s} F_all {onoff(r['meas']['F_all'])}（期望 OFF，阴性对照）  "
            f"诊断「{r['diag_meas']}」/期望「{r['diag_exp']}」  "
            f"修复动作：{r['case']['fix'][:30]}…  {'✓' if hit else '✗'}")
    link_ok_all = all(ok for _, ok in link_rows)
    log(f"    诊断→修复联动匹配（T2-fix/T3-fix 动作须由实测诊断引出）："
        f"{sum(1 for _, ok in link_rows if ok)}/{len(link_rows)}  "
        f"{'✓' if link_ok_all else '✗'}")
    c4 = all(c4_rows) and link_ok_all

    # ── 判据5：前提层 / 残余 / nnz / 空白
    log("\n" + "─" * 104)
    log("判据5【前提层 R/比较器各自正确、链外残余 0、nnz 自检、空白对照 0】")
    prem_hits = 0
    prem_total = 0
    for c in CASES:
        tag = c["tag"]
        r = res[tag]
        for k in ("P1", "P2", "P3"):
            prem_total += 1
            prem_hits += 1 if r["ok_p"][k] else 0
        if not all(r["ok_p"].values()):
            log(f"    {tag:<9s} 前提失配：P1 {onoff(r['meas']['P1'])}/"
                f"{onoff(r['exp']['P1'])} P2 {onoff(r['meas']['P2'])}/"
                f"{onoff(r['exp']['P2'])} P3 {onoff(r['meas']['P3'])}/"
                f"{onoff(r['exp']['P3'])}  ✗")
    log(f"    前提层（11 组 × 3 = {prem_total}）：{prem_hits}/{prem_total}  "
        f"{'✓' if prem_hits == prem_total else '✗'}")
    resid_rows = {t: res[t]["resid"] for t in res}
    c5_resid = all(v == 0 for v in resid_rows.values())
    log(f"    链外残余 11 组：{sorted(set(resid_rows.values()))}  "
        f"{'✓ 全 0' if c5_resid else '✗ 非 0'}")
    nnzs = {t: res[t]["nnz"] for t in res}
    nnz_set = set(nnzs.values())
    c5_nnz = (len(nnz_set) == 1 and NNZ_PIPE in nnz_set
              and all(res[t]["nnz_ok"] for t in res))
    log(f"    nnz 11 组：{sorted(nnz_set)}  期望均为 {NNZ_PIPE:,}（= {BASE_NNZ:,}+16）  "
        f"{'✓ 边集合恒等（ON/OFF 只调方向）' if c5_nnz else '✗'}")
    c5_read = all(res[t]["csr_ok"] and res[t]["fb_ok"] for t in res) and runs_ok
    log(f"    回读一致（CSR 16 条 + fb CSC 14 条，11 组全部）："
        f"{'✓' if c5_read else '✗'}   训练期写回读：{'✓' if writes_ok else '✗'}   "
        f"训练终态底稿：{'✓' if tr_ok else '✗'}")
    c5_stim = all(res[t]["stim_ok"] for t in res)
    log(f"    刺激在场（11 组末窗 100/100）：{'✓' if c5_stim else '✗'}")
    c5_blank = blank_ok(blank1) and blank_ok(blank2)
    log(f"    空白对照（接线后 {blank1['total']:,} / T1 全接线 {blank2['total']:,}）："
        f"{'✓ 全 0' if c5_blank else '✗ 非 0'}")
    c5 = (prem_hits == prem_total and c5_resid and c5_nnz and c5_read
          and c5_stim and c5_blank and nnz_ok_z)

    # ── 附：信息项
    f_hits = sum(sum(res[c["tag"]]["ok_f"].values()) for c in CASES)
    diag_hits = sum(1 for c in CASES if res[c["tag"]]["ok_diag"])
    log(f"\n    附：前提层 {prem_hits}/{prem_total}   F 层 {f_hits}/44   "
        f"诊断与推演一致 {diag_hits}/11   失配详查 {n_mismatch} 组")

    # ── 失败分层（不调参、不搜索）
    ok = c1 and c2 and c3 and c4 and c5
    if not ok:
        log("\n  ⚠ 有未通过项 —— 分层诊断（不调参、不扫参）：")
        if not c2:
            log("     层1 学件：训练未复现 P46 终值 / 终态两档失真 —— 查 [F] w 曲线与 [T] 测试。")
        bad_p = [c["tag"] for c in CASES if not all(res[c["tag"]]["ok_p"].values())]
        if bad_p:
            log(f"     层2 前提层失配组 {bad_p} —— R（换刺激）或比较器（位置对末写序）在流水线条件下失真"
                f"（查 [D] 等价性论证与位置对推演）。")
        if not c3 or not (c4 and link_ok_all):
            bad_f = [c["tag"] for c in CASES
                     if not (all(res[c["tag"]]["ok_f"].values()) and res[c["tag"]]["ok_diag"])]
            if bad_f and not bad_p:
                log(f"     层3 AND 腿权重：前提层全对而 F/诊断失配组 {bad_f} —— "
                    f"回看 [D] 占空比实测与窗口推导（当前 T={T_eff} 窗口 "
                    f"[{lower:.6f}, {upper:.6f}) 取 {W_SPARSE:g}）；"
                    f"允许按占空比重推一次（本脚本不自动重跑，重推须写依据）。")
            if bad_f and bad_p:
                log(f"     层3a F 层失配但源于前提失配（{bad_p}），先修层2。")
        if not c4 and c3 and all(all(res[c['tag']]['ok_f'].values()) for c in CASES):
            log("     层4 修复动作本身：诊断与 F 层全对但修复不灵 —— "
                "查 T2-fix 刺激切换是否生效（刺激在场行）、T3-fix 交换是否写盘回读一致。")
        if not c5:
            log("     层5 基础项：残余/nnz/回读/空白/刺激在任一失败 —— 查 [B][G][Z] 对应行。")
    else:
        log("\n  全部判据通过。")

    # ─────────────────────────────── [K] 判定
    hr("═")
    log(f"[K] 判定：完整流水线（学的前提 → 诊断 → 修复 → 复验）"
        f"{'成立' if ok else '不成立 / 有未通过项'}")
    log(f"    判据1 [D] 先行 {'✓' if c1 else '✗'}   "
        f"判据2 训练复现 P46 {'✓' if c2 else '✗'}   "
        f"判据3 基线诊断 5/5 {sum(c3_rows)}/5 {'✓' if c3 else '✗'}   "
        f"判据4【核心】修复 {sum(c4_rows)}/{len(c4_rows)}+联动 {'✓' if c4 else '✗'}   "
        f"判据5 基础项 {'✓' if c5 else '✗'}")
    log("    逐组读数：")
    for c in CASES:
        tag = c["tag"]
        r = res[tag]
        log(f"      {tag:<9s} F_all {onoff(r['meas']['F_all'])}/期望"
            f"{onoff(r['exp']['F_all'])}  诊断「{r['diag_meas']}」/「{r['diag_exp']}」  "
            f"前提 {sum(r['ok_p'].values())}/3  F层 {sum(r['ok_f'].values())}/4  "
            f"{'✓' if (all(r['ok_p'].values()) and all(r['ok_f'].values()) and r['ok_diag']) else '✗'}")
    log("    流水线读数：")
    log(f"      - 学的零件：R 终态 w_A={wA_fin:.6f} w_B={wB_fin:.6f}（A=ON/B=OFF），"
        f"实测占空比 周期 {finA['G']} 末窗占空 {late_duty:.2f}；P1 两态 = 换刺激 A/B 实现")
    log(f"      - 造的零件：P2=(E5,E4)、P3=(E4,E3) 比较器（置位 {W_SET:+g}/复位 {W_RST:+g}/"
        f"自持 {W_SELF:+g}），ON/OFF 只由接线方向决定、与刺激解耦")
    log(f"      - 诊断栈：F_1/F_2/M12/F_all 四 AND，连续腿 {W_AND:g} + P1 稀疏腿 {W_SPARSE:g}"
        f"（窗口 [{lower:.6f}, {upper:.6f})，M12 同周期复用）")
    log(f"      - 修复二分：P1 阻塞 ⇒ 换刺激（学件，不改边）；P2/P3 阻塞 ⇒ 交换边（P40 式，nnz 不变）；"
        f"双阻塞 ⇒ 无单一解且单一修复无效（阴性对照）")
    log(f"    链外残余 {'全 0' if c5_resid else '有非 0'}   nnz {'全过' if c5_nnz else '有失败'}   "
        f"回读 {'全过' if c5_read else '有失败'}   "
        f"空白 {'全 0' if c5_blank else '非 0'}   前提层 {prem_hits}/{prem_total}")
    hr("═")
    log(f"输出：{LOG_PATH}")
    log("数据：data/fly-data-pipeline/（本次唯一新建目录；其他 data 目录未碰）")
    log("═" * 104)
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
        (M12, FALL, W_SPARSE, f"M12 → F_all 稀疏腿 {W_SPARSE:g}（周期 {T_HINT}）"),
        (P3, FALL, W_AND, f"P3 → F_all 连续腿 {W_AND:g}"),
    ]
    assert len(spec) == 14, len(spec)
    return spec


T_HINT = 10   # 仅日志展示用（[D] 段实测后如不同会打印实测值；权重由 W_SPARSE 决定）


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
