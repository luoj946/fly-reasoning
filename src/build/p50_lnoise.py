#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P50 学成 AND vs 手工 AND 的噪声鲁棒性（5 档噪声 × 2 版 × 5 组）。

核心疑问：P48 误差驱动学习把权重收敛到 0.134（窗口 (0.068782, 0.137564) 上沿，
离单路阈 0.137564 只差 0.0036，单路 v_ss=0.994101 离阈 1 仅 0.0059），
而手工选的 0.103 单路 v_ss=0.942795 离阈 0.0572 —— 学习解「刚好满足约束」贴边，
边界上的解鲁棒性可能最差。本次实测两版在噪声下的首个失真档。

结构（完全沿用 P48，只差两条权重的数值）：
  D = #70608（P48 KCab 选点终值）  X = E5  Y = E10  剪 E5→E6…E9→E10 五条 data→0
  学习版 w_X=w_Y=0.134（P48 起点1/2 共同终值）  手工版 w_X=w_Y=0.103（P39 W_MAJ 口径）
  判 ON = 末窗 t≥220 ≥1 拍（输入在场判据，刺激全程 320 步）

噪声（P39 口径）：每拍每神经元以 p=hz*dt（dt=0.020）得 +amp，判 v≥1。
  档位 amp ∈ {0, 0.05, 0.1, 0.15, 0.2}，hz：amp=0 → 0，其余 → 1.2（P39 枚举表口径）。
  所有运行 reset(seed=11) ⇒ 噪声流相同、档间严格可比。

组：4 组真值表（ON,ON / ON,OFF / OFF,ON / OFF,OFF）+ 空白对照（不刺激）= 5 组/档/版。

只碰 data/fly-data-learnnoise/（从 fly-data-depth20 复制）；不改其他 data 目录、不改 docs。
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")        # 原件（只读）
DLN = os.path.join(ROOT, "data", "fly-data-learnnoise")     # 本次唯一写的数据目录
LOG_PATH = os.path.join(ROOT, "results", "p50_lnoise.log")

STEPS = 320
LATE_T = 220                 # 末窗 t≥220（在场判据，P48 同口径）
DRIVE = 25.0
GAIN = 0.3
BASE_NNZ = 25582997
EXPECT_NNZ = BASE_NNZ + 2    # 新增 W[D,X]、W[D,Y]
CHAIN_W = 30.0
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

X = E[5]                     # 输入 X = E5
Y = E[10]                    # 输入 Y = E10
D = 70608                    # AND 读出节点（P48 终态日志：D #70608）
CUT_EDGES = [(E[i], E[i + 1]) for i in range(5, 10)]       # (pre, post)，data→0

TRUTH = [("ON,ON", ("X", "Y"), True),
         ("ON,OFF", ("X",), False),
         ("OFF,ON", ("Y",), False),
         ("OFF,OFF", (), False)]

# (amp, hz, 理由) —— 5 档；hz 按 P39 枚举表口径（amp>0 取包默认 1.2）
NOISE_LEVELS = [
    (0.00, 0.0, "零噪声基线：两版都应 4/4（基线一致 ⇒ 接线无错）"),
    (0.05, 1.2, "P39 口径（包默认 1.2，p=0.024/拍）；空白需 9 连、学习版单路仅差 0.0059 单发即跨"),
    (0.10, 1.2, "P39 口径；空白需 3 连；手工版单路差 0.0572 单发即跨（0.10>0.0572）"),
    (0.15, 1.2, "P39 口径；空白需 2 连 ⇒ 预期开始出现自发点火"),
    (0.20, 1.2, "P39 已验证：手工锁存电路 0.2 空白点火（OFF 被推过 0.2277 → 假 ON）"),
]

# 两版（同一脚本、同一接线，只差 W[D,X]=W[D,Y] 的数值）
VERSIONS = [("学习版", 0.134, "P48 误差驱动学习终值（窗口上沿，离阈 0.0036）"),
            ("手工版", 0.103, "手工选值（P39 W_MAJ 口径，离阈 0.0346）")]

# 模型参数（P48 实测与任务书已验证事实一致：decay/tonic/gain ⇒ 单路阈 0.137564）
DECAY = 0.818731
TONIC = 0.14
W_THR = 0.137564             # 单路连续跨阈权重
V_LEARN = 0.994101           # P48 实测：学习版单路末电位
V_MANUAL = 0.942795          # 解析：(0.3*0.103+0.14)/(1-0.818731)（任务书 0.9428）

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
    """edges: [(pre, post, w)]；只用于「边不存在」时新建。"""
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


def set_edge(W, pre, post, value):
    """存在 ⇒ 只改 data（nnz 不变）；不存在 ⇒ 新建。返回 (W, 是否新建)。"""
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit):
        W.data[s + int(hit[0])] = np.float32(value)
        return W, False
    return add_edges(W, [(pre, post, value)]), True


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


def run_sim(fb, stim_fn, watch):
    """跑 STEPS 步；stim_fn(t) 返回该拍要刺激的节点列表或 None。
    噪声由 fb.step() 内部产生（noise_amp/noise_hz 在调用前设好）。"""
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


def stim_fn_for(nodes):
    def f(t, _n=nodes):
        return _n if _n else None
    return f


# ────────────────────────────────────────────────────────── [N1] 解析推演
def min_consecutive_n(amp, need):
    """amp*(1-d+…+d^(n-1)) ≥ need 的最小连续事件数；不可达返回 None。"""
    if amp <= 0:
        return None
    s, n, d = 0.0, 0, 1.0
    while n < 400:
        s += d
        if amp * s >= need - 1e-12:
            return n + 1
        d *= DECAY
        n += 1
    return None


def expected_runs(n, p):
    """320 拍里出现至少一次「n 连事件」的期望次数（泊松近似 (STEPS-n+1)*p^n）。"""
    return (STEPS - n + 1) * (p ** n)


def v_ss(w):
    """单路连续源稳态电位：v = (gain*w + tonic)/(1-decay)。"""
    return (GAIN * w + TONIC) / (1.0 - DECAY)


def write_N1():
    hr("═")
    log("[N1] 跨阈推演（跑之前先算清；[N1] 式，照 P39 写法）")
    hr("═")
    v_rest = TONIC / (1.0 - DECAY)
    need_blank = 1.0 - v_rest
    p = 1.2 * 0.020
    log("    模型（flybrain/brain.py step() 实读，P39 [N1] 同款）：")
    log("        每拍每神经元以 p = noise_hz*dt（dt=0.020）的概率获得 +noise_amp 电压")
    log("        （在 v ← v*decay + 输入 + tonic 之后叠加），随后判 v ≥ 1")
    log(f"    静息 v_rest = {v_rest:.6f}（tonic/(1-decay)）  阈值 1 ⇒ 噪声自发跨阈需叠加 ≥ {need_blank:.6f}")
    log(f"    单路连续源稳态 v_ss(w) = (gain*w+tonic)/(1-decay)；单路阈 w={W_THR:.6f} ⇔ v_ss=1")
    log(f"    连续 n 拍事件叠加 = amp*Σd^i，d={DECAY:.6f}，级数上限 = {1 / (1 - DECAY):.4f}")
    log("")
    log("    ── 两版单路余量（本实验的核心差异）")
    log(f"      学习版 w=0.134 ⇒ v_ss = {v_ss(0.134):.6f}（P48 实测末电位 {V_LEARN:.6f}）  "
        f"离阈余量 = {1 - V_LEARN:.6f}")
    log(f"      手工版 w=0.103 ⇒ v_ss = {v_ss(0.103):.6f}（任务书 0.9428）  "
        f"离阈余量 = {1 - v_ss(0.103):.6f}")
    log(f"      ⇒ 学习版余量只有手工版的 {(1 - V_LEARN) / (1 - v_ss(0.103)):.3f} 倍"
        f"（差 {(1 - v_ss(0.103)) - (1 - V_LEARN):.6f} = {(1 - v_ss(0.103)) / (1 - V_LEARN):.1f}×）")
    log("")
    log("    ── 单输入 OFF 组（D 坐在单路稳态上，被噪声点着 ⇒ 假 ON）所需连续事件数")
    log(f"      {'档':>3s}{'amp':>7s}{'hz':>6s}{'p/拍':>9s}   "
        f"{'学习版(n, 期望次数)':>24s}   {'手工版(n, 期望次数)':>24s}")
    for amp, hz, _ in NOISE_LEVELS:
        row = []
        for need, tag in ((1 - V_LEARN, "学"), (1 - v_ss(0.103), "手")):
            n = min_consecutive_n(amp, need)
            if amp == 0:
                row.append("—（无噪声）".rjust(24))
            elif n is None:
                row.append("不可达".rjust(24))
            else:
                row.append(f"n={n}  期望 {expected_runs(n, p):.3f} 次/跑".rjust(24))
        log(f"  {NOISE_LEVELS.index((amp, hz, [w for a, h, w in NOISE_LEVELS if a == amp][0])) + 1:>3d}"
            f"{amp:>7.3f}{hz:>6.2f}{hz * 0.020:>9.4f}   {row[0]}   {row[1]}")
    log("")
    log("    ── 空白/OFF,OFF（D 坐在静息 0.772332 上，与权重无关 ⇒ 两版同曲线）")
    log(f"      {'档':>3s}{'amp':>7s}   {'n(静息)':>10s}   {'期望次数/跑':>12s}   理由")
    for i, (amp, hz, why) in enumerate(NOISE_LEVELS, 1):
        n = min_consecutive_n(amp, need_blank)
        if amp == 0:
            ns, ex = "—", "—"
        elif n is None:
            ns, ex = "不可达", "0"
        else:
            ns, ex = f"n={n}", f"{expected_runs(n, p):.3f}"
        log(f"  {i:>3d}{amp:>7.3f}   {ns:>10s}   {ex:>12s}   {why}")
    log("")
    log("    ── 未刺激输入路的噪声单发注入（另一条失真通路）")
    log("      未刺激的 X/Y 被噪声点着后给 D 注入 gain*w：")
    for name, w in (("学习版", 0.134), ("手工版", 0.103)):
        log(f"        {name} 单次注入 {GAIN * w:.6f}：单输入稳态 {v_ss(w):.6f} + 注入 "
            f"= {v_ss(w) + GAIN * w:.6f} ⇒ {'单发即跨阈 ✱' if v_ss(w) + GAIN * w >= 1 else '单发不跨阈'}")
    log("      而 X/Y 自身被噪声点着的门槛与静息相同（需 0.227668 的叠加）——两版一致。")
    log("")
    log("    方向性预判（噪声只增加放电 ⇒ 只有 OFF→ON 一个失真方向）：")
    log("      ON,ON 已在放电，不可能被打灭；失真只会出现在单输入 OFF 组（假 ON）与空白点火。")
    log("      ⇒ 预测：学习版单输入 OFF 组 amp=0.05 起 n=1、期望 7.68 次/跑 ⇒ 几乎必失真；")
    log("         手工版 amp=0.05 需 2 连（期望 0.18 次/跑 ≈ 17% 概率）、amp≥0.10 才 n=1 ⇒")
    log("         预测学习版首失真档 0.05、手工版首失真档 ≥0.05（大概率 0.10）。以实测为准，不调参。")
    log("      注：X/Y 单发注入通路对学习版额外加分（0.9941+0.0402>1），手工版不加分。")
    log("")


# ────────────────────────────────────────────────────────── 接线
def wire(wv, tag):
    """按 P48 接线重建（剪 5 条 + 新增/改写两条 D 输入边），回读校验。"""
    W = read_W(DLN)
    added = 0
    W, a1 = set_edge(W, X, D, wv)
    W, a2 = set_edge(W, Y, D, wv)
    added = int(a1) + int(a2)
    cut_ok, cut_old = True, []
    for pre, post in CUT_EDGES:
        old = edge_val(W, pre, post)
        cut_old.append(old)
        if old is None or abs(old - CHAIN_W) > 1e-3:
            cut_ok = False
        W, _ = set_edge(W, pre, post, 0.0)
    nnz_mod = int(W.nnz)
    sz = save_W(DLN, W)
    del W
    gc.collect()
    W2 = read_W(DLN)
    rb = dict(nnz=int(W2.nnz),
              wX=edge_val(W2, X, D),
              wY=edge_val(W2, Y, D),
              cuts=[edge_val(W2, pre, post) for pre, post in CUT_EDGES],
              ctrl=edge_val(W2, E[10], E[11]))
    del W2
    gc.collect()
    rb_ok = (rb["nnz"] == EXPECT_NNZ
             and rb["wX"] is not None and abs(rb["wX"] - wv) < 1e-6
             and rb["wY"] is not None and abs(rb["wY"] - wv) < 1e-6
             and all(v is not None and abs(v) < 1e-12 for v in rb["cuts"])
             and rb["ctrl"] is not None and abs(rb["ctrl"] - CHAIN_W) < 1e-3)
    log(f"    [{tag}] 新增 {added} 条（W[D,X]、W[D,Y]）→ nnz {nnz_mod:,} 期望 {EXPECT_NNZ:,} "
        f"{'✓' if nnz_mod == EXPECT_NNZ else '✗'}   写盘 {sz / 1e6:.1f} MB")
    log(f"    [{tag}] 剪 5 条原值全 +{CHAIN_W:g}：{'✓' if cut_ok else '✗ ' + str(cut_old)}  "
        f"回读 W[D,X]={rb['wX']} W[D,Y]={rb['wY']} 剪后={rb['cuts']} 对照={rb['ctrl']:+g}  "
        f"{'✓' if rb_ok else '✗'}")
    return rb_ok and nnz_mod == EXPECT_NNZ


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
    hr("═")
    log("P50  学成 AND vs 手工 AND 的噪声鲁棒性（5 档噪声 × 2 版 × 5 组）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("问题：P48 误差驱动学习把 w 收敛到 0.134（贴窗口上沿，单路 v_ss=0.994101 离阈仅 0.0059），")
    log("      手工选 0.103（v_ss=0.942795 离阈 0.0572）。学习解「刚好满足约束」⇒ 鲁棒性可能最差。")
    log("      同一接线、同一噪声流、只差两条权重的数值，实测两版首个失真档。")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-learnnoise（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DLN):
        for _ in range(5):
            try:
                shutil.rmtree(DLN)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-learnnoise")
    os.makedirs(DLN, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DLN, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DLN, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DLN, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [N1] 推演先行（任何 load_fb/仿真之前）
    write_N1()

    # ─────────────────────────────── [A] 基线自检（接线前）
    log("\n[A] 基线自检（depth20 副本）")
    W0 = read_W(DLN)
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if W0.nnz == BASE_NNZ else '✗'}")
    d_free = (add_is_missing(W0, X, D) and add_is_missing(W0, Y, D)
              and edge_val(W0, D, D) is None)
    log(f"    D #{D} 与 X/Y 及自身均无原生边（可新建两条输入边）：{'✓' if d_free else '✗'}")
    cuts0 = [edge_val(W0, pre, post) for pre, post in CUT_EDGES]
    log(f"    剪边 5 条原值 +30：{'✓' if all(v is not None and abs(v - CHAIN_W) < 1e-3 for v in cuts0) else '✗'}")
    with np.load(os.path.join(DLN, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
    log(f"    D 的 cell_type = {cell_type[D]}（应 {CELL_TYPE}）："
        f"{'✓' if cell_type[D] == CELL_TYPE else '✗'}")
    del W0
    gc.collect()

    # ─────────────────────────────── [E] 期望（先写）
    log("\n" + "═" * 104)
    log("[E] 期望（先写）")
    hr("═")
    log("  组：ON,ON→ON  ON,OFF→OFF  OFF,ON→OFF  OFF,OFF→OFF  空白→全静默（两版、各档相同）")
    log("  判 ON = 末窗 t≥220 ≥1 拍（在场判据，刺激全程 320 步）")
    log("  方向：噪声只加放电 ⇒ 只有 OFF→ON 失真；首失真档 = 真值表任一组与 amp=0 不一致的最小档")
    log("  基线：amp=0 两版都必须 4/4（否则接线有错，终止判读）")

    watch = (X, Y, D)
    # res[version][amp_index] = dict(truth=[...], blank=..., ...)
    res = {}

    # ─────────────────────────────── [G] 主实验：2 版 × 5 档 × (4 真值 + 空白)
    log("\n" + "═" * 104)
    log("[G] 逐版逐档运行（顺序：学习版接线 → 5 档（4 真值 + 空白）→ 手工版接线 → 同 5 档）")
    hr("═")
    integ_all = True
    for vname, wv, why in VERSIONS:
        log(f"\n  ═══ 版本 {vname}  w_X=w_Y={wv:g}（{why}）")
        ok_wire = wire(wv, vname)
        integ_all = integ_all and ok_wire
        fb = load_fb(DLN, vname)
        fbx = fb_edge(fb, D, X)
        fby = fb_edge(fb, D, Y)
        fb_ok = (isinstance(fbx, float) and abs(fbx - wv) < 1e-6
                 and isinstance(fby, float) and abs(fby - wv) < 1e-6)
        log(f"        fb 回读 W[D,X]={fbx} W[D,Y]={fby}（应 {wv:g}）  {'✓' if fb_ok else '✗'}")
        integ_all = integ_all and fb_ok
        res[vname] = []
        for li, (amp, hz, why_l) in enumerate(NOISE_LEVELS, 1):
            fb.noise_amp = float(amp)
            fb.noise_hz = float(hz)
            log(f"\n  ── {vname} 档#{li} amp={amp:g} hz={hz:g} p={hz * 0.020:.4f}/拍（{why_l}）")
            rec = dict(amp=amp, hz=hz, truth=[], blank=None)
            for name, present, exp in TRUTH:
                nodes = []
                if "X" in present:
                    nodes.append(X)
                if "Y" in present:
                    nodes.append(Y)
                r = run_sim(fb, stim_fn_for(nodes), watch)
                late_D = sum(1 for t in range(LATE_T, STEPS) if D in r["per"][t])
                on = late_D >= 1
                late_X = sum(1 for t in range(LATE_T, STEPS) if X in r["per"][t])
                late_Y = sum(1 for t in range(LATE_T, STEPS) if Y in r["per"][t])
                nnz = int(fb.weights.size)
                nnz_ok = (nnz == EXPECT_NNZ)
                integ_all = integ_all and nnz_ok
                log(f"     {name:<8s} 期望 {'ON' if exp else 'OFF'}  "
                    f"→ {'ON' if on else 'OFF'} {'✓' if on == exp else '✗'}   "
                    f"D 总 {r['counts'][D]:>3d}  末窗 {late_D:>3d}/100  末电位 {r['v'][D]:.6f}  "
                    f"首放 {str(r['first'].get(D, '—')):>4s}")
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
            # 空白对照
            r = run_sim(fb, stim_fn_for([]), watch)
            late_D = sum(1 for t in range(LATE_T, STEPS) if D in r["per"][t])
            nnz = int(fb.weights.size)
            nnz_ok = (nnz == EXPECT_NNZ)
            integ_all = integ_all and nnz_ok
            lit = (r["total"] > 0)
            rec["blank"] = dict(on=(late_D >= 1), d_cnt=r["counts"][D], d_late=late_D,
                                v=r["v"][D], total=r["total"], lit=lit, nnz_ok=nnz_ok,
                                times=list(r["times"][D]))
            log(f"     空白     全脑 {r['total']:,}  D 总 {r['counts'][D]}  末窗 {late_D}/100  "
                f"末电位 {r['v'][D]:.6f}  → {'点着' if lit else '静默'}  "
                f"nnz {nnz:,} {'✓' if nnz_ok else '✗'}   耗时 {r['secs']:.1f}s")
            log(f"        D 时刻 {compress_ranges(r['times'][D])}")
            res[vname].append(rec)
        del fb
        gc.collect()

    # ══════════════════════════ [H] 汇总表
    log("\n" + "═" * 104)
    log("[H1] 判定表（5 档 × 2 版 × 4 组真值 + 空白）")
    hr("═")
    log(f"  {'版':<6s}{'档':>3s}{'amp':>6s}   " + "".join(
        f"{n:>18s}" for n, _, _ in TRUTH) + f"{'空白':>14s}")
    log(f"  {'':<6s}{'':>3s}{'':>6s}   " + "".join(
        f"{'判/总/末电位':>18s}" for _ in TRUTH) + f"{'全脑/D/判':>14s}")
    for vname, _, _ in VERSIONS:
        for li, rec in enumerate(res[vname]):
            cells = []
            for row in rec["truth"]:
                cells.append(f"{'ON' if row['on'] else 'OFF':>4s}/{row['d_cnt']:>3d}/{row['v']:.3f}")
            b = rec["blank"]
            cells.append(f"{b['total']:>6d}/{b['d_cnt']:>3d}/{'点' if b['lit'] else '静'}")
            log(f"  {vname:<6s}{li + 1:>3d}{rec['amp']:>6.2f}   " + "".join(
                f"{c:>18s}" for c in cells))
    log("")
    log("  判读口径：判 = 末窗 t≥220 ≥1 拍 ⇒ ON；总 = D 全程放电数；末电位 = t=319 的 v[D]。")

    log("\n" + "═" * 104)
    log("[H2] 真值表逐格明细（期望 vs 实测；✗ = 与期望不符）")
    hr("═")
    for vname, wv, _ in VERSIONS:
        log(f"  {vname} w={wv:g}")
        for li, rec in enumerate(res[vname]):
            bits4 = "  ".join(
                f"{r['name']}={'ON' if r['on'] else 'OFF'}{'✓' if r['on'] == r['exp'] else '✗'}"
                for r in rec["truth"])
            n_ok = sum(1 for r in rec["truth"] if r["on"] == r["exp"])
            log(f"    amp={rec['amp']:<5g} {bits4}   = {n_ok}/4    "
                f"空白 {'点着' if rec['blank']['lit'] else '静默'}(全脑 {rec['blank']['total']})")

    # ══════════════════════════ [J] 判据
    log("\n" + "═" * 104)
    log("[J] 判据")
    hr("═")

    # 判据1：amp=0 基线两版 4/4
    base_ok = {}
    for vname, _, _ in VERSIONS:
        rec = res[vname][0]
        n_ok = sum(1 for r in rec["truth"] if r["on"] == r["exp"])
        base_ok[vname] = (n_ok == 4)
        log(f"  判据1【amp=0 基线】{vname} {n_ok}/4  {'✓' if n_ok == 4 else '✗'}"
            + "".join(f"  {r['name']}={'ON' if r['on'] else 'OFF'}" for r in rec["truth"]))
    c1 = all(base_ok.values())
    log(f"    ⇒ 两版零噪声都 4/4（接线一致）：{'✓' if c1 else '✗'}")

    # 判据2：表完整性 5 档 × 2 版 × 5 组
    n_cells = sum(len(res[v][i]["truth"]) + (1 if res[v][i]["blank"] else 0)
                  for v, _, _ in VERSIONS for i in range(len(NOISE_LEVELS)))
    c2 = (n_cells == 5 * 2 * 5)
    log(f"  判据2【表完整】5 档 × 2 版 × 5 组 = {5 * 2 * 5} 格，实测 {n_cells} 格：{'✓' if c2 else '✗'}")

    # 判据3：首个失真档（真值表任一组与 amp=0 不一致）
    log("  判据3【首个失真档】（真值表任一组判定与本版 amp=0 不一致的最小档）")
    first_dist = {}
    for vname, wv, _ in VERSIONS:
        base_vec = [r["on"] for r in res[vname][0]["truth"]]
        fd = None
        detail = None
        for li, rec in enumerate(res[vname]):
            if li == 0:
                continue
            vec = [r["on"] for r in rec["truth"]]
            if vec != base_vec:
                fd = rec["amp"]
                diffs = [f"{r['name']}: {'ON' if base else 'OFF'}→{'ON' if now else 'OFF'}"
                         for r, base, now in zip(rec["truth"], base_vec, vec) if base != now]
                detail = "; ".join(diffs)
                break
        first_dist[vname] = fd
        if fd is None:
            log(f"    {vname}（w={wv:g}）：5 档内无失真（全部与 amp=0 一致）  首失真档 = 无")
        else:
            log(f"    {vname}（w={wv:g}）：首失真档 amp={fd:g}   变化：{detail}")
    # 附：与期望不符的最早档（另一种口径，补充报告）
    log("    附口径（与期望不符的最早档，不改变上面判据）：")
    exp_first = {}
    for vname, _, _ in VERSIONS:
        fe = None
        for rec in res[vname]:
            if any(r["on"] != r["exp"] for r in rec["truth"]):
                fe = rec["amp"]
                break
        exp_first[vname] = fe
        log(f"      {vname}：{('amp=' + format(fe, 'g')) if fe is not None else '5 档内全对'}")

    # 判据4：空白点火档对比
    log("  判据4【空白点火档】（全脑放电 > 0 即点着；D 是否被点着单列）")
    for vname, _, _ in VERSIONS:
        lit_amps, d_amps = [], []
        for rec in res[vname]:
            b = rec["blank"]
            if b["lit"]:
                lit_amps.append(rec["amp"])
            if b["on"]:
                d_amps.append(rec["amp"])
        log(f"    {vname}：全脑点火档 {lit_amps if lit_amps else '无'}   "
            f"D 被点着档 {d_amps if d_amps else '无'}")
    c4 = True   # 记录性判据（两版空白应一致：D 在静息、与权重无关）
    same_blank = all(
        res[VERSIONS[0][0]][i]["blank"]["total"] == res[VERSIONS[1][0]][i]["blank"]["total"]
        and res[VERSIONS[0][0]][i]["blank"]["on"] == res[VERSIONS[1][0]][i]["blank"]["on"]
        for i in range(len(NOISE_LEVELS)))
    log(f"    两版空白逐档一致（D 静息与权重无关、同一 seed ⇒ 应相同）："
        f"{'✓' if same_blank else '✗ 不一致（如实报）'}")
    c4 = same_blank

    # 判据5：nnz 自检 + 接线完整性
    log(f"  判据5【nnz/接线自检】全部 {n_cells} 次运行 nnz 恒 {EXPECT_NNZ:,}、"
        f"两版接线回读一致：{'✓' if integ_all else '✗'}")

    # ══════════════════════════ [K] 判定
    log("\n" + "═" * 104)
    log("[K] 判定")
    hr("═")
    fl, fm = first_dist[VERSIONS[0][0]], first_dist[VERSIONS[1][0]]
    log(f"    判据1 amp=0 两版 4/4：{'✓' if c1 else '✗'}")
    log(f"    判据2 表完整 {n_cells}/50：{'✓' if c2 else '✗'}")
    log(f"    判据3 首失真档：学习版 {('amp=' + format(fl, 'g')) if fl is not None else '无'}  "
        f"手工版 {('amp=' + format(fm, 'g')) if fm is not None else '无'}")
    log(f"    判据4 空白点火一致：{'✓' if c4 else '✗'}")
    log(f"    判据5 nnz/接线：{'✓' if integ_all else '✗'}")
    log("")
    if fl is None and fm is None:
        verdict = "两版 5 档内都无失真（一样稳）"
    elif fl is None:
        verdict = f"学习版更稳（手工版先失真 amp={fm:g}）——与「学习解贴边更脆」的预判相反"
    elif fm is None:
        verdict = f"学习版更脆（学习版 amp={fl:g} 失真，手工版 5 档内不失真）"
    else:
        if fl < fm:
            verdict = (f"学习版更脆：首失真档 学习版 {fl:g} < 手工版 {fm:g}"
                       f"（差 {(fm / fl) if fl else float('inf'):.2f}×）")
        elif fl == fm:
            verdict = f"两版同档失真（{fl:g}）——噪声失真可能由空白点火等与 D 余量无关的因素主导"
        else:
            verdict = f"手工版更脆：首失真档 手工版 {fm:g} < 学习版 {fl:g}"
    log(f"    ⇒ {verdict}")
    log("")
    log(f"输出：{LOG_PATH}")
    log("数据：data/fly-data-learnnoise/（本次唯一新建目录；其他 data 目录未碰）")
    hr("═")


if __name__ == "__main__":
    try:
        main()
    except Exception:                                           # noqa: BLE001
        log(traceback.format_exc())
        raise
    sys.exit(0)
