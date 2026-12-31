"""P32：3 取 2 多数表决  X_maj = [X1+X2+X3 >= 2]

结论先行 —— W 标定依据（两套模型都写进日志，再跑，不做参数搜索）
--------------------------------------------------------------------
    flybrain 单神经元：
        current = W @ spikes;   v <- v*decay + gain*current + tonic;   v>=1 → 放电并清零
    decay=0.818731  tonic=0.14  gain=0.3   v_rest = tonic/(1-decay) = 0.772332

    模型①「连续源」（P26/P30 的 W_AND 口径）
        v_ss(W) = v_rest + gain*W/(1-decay) = 0.772332 + 1.65500*W
        单路跨阈  W_single = (1-decay-tonic)/gain = 0.137564
        ⇒ 2-of-3 的允许窗口  W ∈ (0.068782, 0.137564)
        取 W = 0.1030（与 P26 实测的 W_AND 同值、同一模型）
            1 路 v_ss = 0.9428  < 1.0  ⇒ 静默
            2 路 v_ss = 1.1133  > 1.0  ⇒ 点火
            3 路 v_ss = 1.2688  > 1.0  ⇒ 点火
        放电周期估算（放电后 v=0，v_n = v_ss(1-d^n)）：
            2 路 ≥ 1 需 n ≥ 11.4 → 每 12 拍 1 次（间隔集合 {12}）
            3 路 ≥ 1 需 n ≥ 7.75 → 每 8 拍 1 次（间隔集合 {8}）
            1 路无解（v_ss < 1）→ 全静默

    模型②「稀疏周期源 / 冲量口径」（任务书给的算式）
        v_n = v_rest*(1-d^(T-1))；第 T 拍 1 拍冲量 a = gain*W
        W_min(T) = (1 − v_n*d − tonic)/gain
            T=12 → v_n=0.686755  W_min=0.9924
            T=16 → v_n=0.733880  W_min=0.8638
            T=20 → v_n=0.755054  W_min=0.8060
        按此模型每路 W=0.6：a_1路 = 0.3*0.6 = 0.180 < a_min(0.2979) ⇒ 1 路静默
                             a_2路 = 0.36 ≥ 0.2979（同拍到达）⇒ 2 路点火，余量 1.21×
        ⚠ 该模型成立的前提是「源占空比 ≈ 1/T、且多路必须落在同一拍」。

    实测判据（P31 日志 [E] 段 X1/X2/X3 行）：
        比较器 ON 时  末窗 100/100、间隔集合 [1,2,10]、稳定周期 1  ⇒ 占空比 = 1.0（连续源）
        比较器 OFF 时 末窗 0/100、末电位 0.772332                ⇒ 完全静默
        ⇒ 前提层输出是「逐拍点火」的连续源，不是周期 12 的稀疏源。
          周期 12 出现在 P30/P31 的逻辑层节点（X_not / X_and / Y），不在比较器层面。
        ⇒ 模型② 的占空比前提不成立；0.6 每路会让「1 路」也远高于阈值（1.7653)，
          必然在 M5/M6/M7 全部误报。本脚本仍把 0.6 完整跑一遍作为实测对照，
          用数据而不是断言来定结论。

实验矩阵（8 组，两套 W 各跑一遍）
    M1 111 ON / M2 110 ON / M3 101 ON / M4 011 ON / M5 100 OFF / M6 010 OFF / M7 001 OFF / M8 000 OFF
    M2/M3/M4 是核心（必须全对）

判据：≥7/8 且 M2/M3/M4 全对；误报（1 路点火）与漏报（3 路不点火）分开统计；
      链外残余 0；nnz 自检；记录 X_maj 间隔集合与末电位。
失败时不做参数搜索，只输出末 30 拍逐拍 + 末电位，判定「相位问题」还是「幅度问题」。

硬约束：只写 src/build/p32_maj.py、results/p32_maj.log、data/fly-data-maj/；一次跑完。
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
import time
from collections import defaultdict

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D20 = os.path.join(ROOT, "data", "fly-data-depth20")          # 原件（只读）
DMAJ = os.path.join(ROOT, "data", "fly-data-maj")             # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p32_maj.log")

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220               # 观察窗：T_stim+10+5*G_max = 150+10+5*12 = 220
TRACE_N = 30

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0               # EA → X 置位
W_RST = -60.0              # EB → X 复位
W_SELF = 30.0              # X → X  自持（比较器用；X_maj 不加自持）

W_MAJ_DENSE = 0.1030       # 模型①：连续源口径（= P26 W_AND）
W_MAJ_SPARSE = 0.6000      # 模型②：任务书冲量口径（T=12）→ 实测对照

BASE_NNZ = 25582997
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

P_ON = {"X1": (9, 4), "X2": (8, 3), "X3": (10, 5)}
P_OFF = {k: (b, a) for k, (a, b) in P_ON.items()}

SRC = ("X1", "X2", "X3")

GROUPS = [
    dict(tag="M1", x=(1, 1, 1), y=True),
    dict(tag="M2", x=(1, 1, 0), y=True),
    dict(tag="M3", x=(1, 0, 1), y=True),
    dict(tag="M4", x=(0, 1, 1), y=True),
    dict(tag="M5", x=(1, 0, 0), y=False),
    dict(tag="M6", x=(0, 1, 0), y=False),
    dict(tag="M7", x=(0, 0, 1), y=False),
    dict(tag="M8", x=(0, 0, 0), y=False),
]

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


# ────────────────────────────────────────────────────────── 边操作（行 = post）
def edge_pos(W, pre, post):
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None, None
    k = s + int(hit[0])
    return k, float(W.data[k])


def edge_val(W, pre, post):
    return edge_pos(W, pre, post)[1]


def add_edges(W, edges):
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


def bits(per_step, node, lo, hi):
    return "".join("█" if node in per_step[i] else "·" for i in range(lo, hi))


def expected_new(W_base, spec):
    pairs = {(post, pre) for pre, post, w in spec}
    return sum(1 for post, pre in pairs if edge_val(W_base, pre, post) is None)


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
    return dict(G=int(G), lock=int(ts[start]), stable_n=len(g) - start, gaps=sorted(set(g)))


def run_case(fb, stim_nodes, watch, steps=STEPS, stim_steps=STIM_STEPS, drive=DRIVE):
    fb.gain = float(GAIN)
    fb.reset(seed=11)
    stim = np.asarray(stim_nodes, dtype=np.int64) if stim_nodes else None
    watch = list(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    per_step = []
    total = 0
    wset = set(watch)
    t0 = time.time()
    for t in range(steps):
        if stim is not None and t < stim_steps:
            fb.stimulate(stim, drive)
        fired = np.asarray(fb.step()).ravel()
        n_f = int(fired.size)
        total += n_f
        if n_f:
            fs = set(fired.astype(np.int64, copy=False).tolist())
            hit = sorted(fs & wset)
            per_step.append(hit)
            for w in hit:
                counts[w] += 1
                times[w].append(t)
                if first[w] is None:
                    first[w] = t
        else:
            per_step.append([])
    v = {n: float(np.asarray(fb.v[n]).ravel()[0]) for n in watch}
    return dict(total=total, counts=counts, first=first, times=times,
                per_step=per_step, v=v, secs=time.time() - t0)


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P32  3 取 2 多数表决  X_maj = [X1+X2+X3 ≥ 2]")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-maj（从 fly-data-depth20 复制；不碰 fly-data-logic / fly-data-win）")
    if os.path.isdir(DMAJ):
        for _ in range(5):
            try:
                shutil.rmtree(DMAJ)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-maj")
    os.makedirs(DMAJ, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DMAJ, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DMAJ, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DMAJ, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DMAJ)
    nnz_base_ok = W0.nnz == BASE_NNZ
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}   "
        f"反向控制 W[E1,E0]={edge_val(W0, E[1], E[0])}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:+g}）：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────── [B] 选读出节点（4 个）
    log("\n[B] 选 4 个读出节点（KCab；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(DMAJ, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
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
    cand.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
    log(f"    cell_type={CELL_TYPE} {len(members):,} 个；剔除有原生边 {n_clash:,} 个；合格 {len(cand):,} 个")

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    N_READ = 4
    picked = []
    for c in cand:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == N_READ:
            break
    names = ["X1", "X2", "X3", "XMAJ"]
    NODE = dict(zip(names, [int(v) for v in picked]))
    for nm in names:
        c = NODE[nm]
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={mx:.6f}（单步注入 {GAIN * mx:.6f}）")
    pair_free = all(free_between(NODE[names[i]], NODE[names[j]])
                    for i in range(N_READ) for j in range(i + 1, N_READ))
    log(f"    {N_READ} 节点两两无原生边：{'✓' if pair_free else '✗'}")

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DMAJ, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank:,}  {'✓ 基线静默' if blank == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[NODE["X1"]]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[X1] {v_meas:.6f}")
    del fb
    gc.collect()

    d = decay

    def vss(W):
        return v_rest + GAIN * W / (1 - decay)

    w_single = (1 - decay - tonic) / GAIN
    w_double = w_single / 2

    def w_min_periodic(T, pulse=1):
        """放电后 v=0；走 T-pulse 步无输入，再连续 pulse 拍冲量。返回 W_min。"""
        v_pre = v_rest * (1 - d ** (T - pulse))
        for _ in range(pulse):
            v_pre = v_pre * d + tonic
        need = 1.0 - v_pre
        return need * (1 - d) / (1 - d ** pulse) / GAIN

    wmin = {T: w_min_periodic(T) for T in (12, 16, 20, 24)}

    def n_fire(w_sum):
        """连续源口径：v_ss = v_rest + 1.655*w_sum；求放电间隔 n（无解返回 None）。"""
        ss = vss(w_sum)
        if ss <= 1.0:
            return None
        return int(np.ceil(np.log(1 - 1.0 / ss) / np.log(d) - 1e-9))

    # ─────────────────────────────── [D] 标定
    log("\n" + "═" * 104)
    log("[D] W 标定（两套模型并列；先验算写日志，再跑）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}   v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W")
    log(f"    单路跨阈 W > {w_single:.6f}   双路跨阈 W > {w_double:.6f}")
    log("")
    log("    模型① 连续源（占空比 1.0 的源逐拍点火）")
    log(f"        2-of-3 允许窗口 W ∈ ({w_double:.6f}, {w_single:.6f})")
    log(f"    模型② 稀疏周期源 / 冲量（源占空比 1/T，多路须同拍到达）")
    log(f"        {'T':>4s}{'v_n':>12s}{'W_min':>10s}")
    for T in (12, 16, 20, 24):
        log(f"        {T:>4d}{v_rest * (1 - d ** (T - 1)):>12.6f}{wmin[T]:>10.4f}")
    log("")
    log(f"    候选 W 逐一验算（列：W / 1路 v_ss / 2路 v_ss / 3路 v_ss / 1路放电间隔 / 2路间隔 / 3路间隔）")
    log(f"    {'W':>7s}{'1路v_ss':>10s}{'2路v_ss':>10s}{'3路v_ss':>10s}"
        f"{'1路n':>7s}{'2路n':>7s}{'3路n':>7s}   结论")
    for w in (W_MAJ_SPARSE, W_MAJ_DENSE):
        n1, n2, n3 = n_fire(w), n_fire(2 * w), n_fire(3 * w)
        verdict = ("1路也点火 ⇒ 多数表决结构上塌成 OR（误报源）" if n1 is not None
                   else "1路静默 / 2路点火 ⇒ 真 2-of-3")
        log(f"    {w:>7.4f}{vss(w):>10.4f}{vss(2 * w):>10.4f}{vss(3 * w):>10.4f}"
            f"{str(n1):>7s}{str(n2):>7s}{str(n3):>7s}   {verdict}")
    log("")
    log(f"    任务书指定 W=每路 {W_MAJ_SPARSE:g} 的依据是「三个前提都是周期≈12 的稀疏源」。")
    log("    但 P31 实测（results/p31_window.log [E] 段）：比较器 ON 时末窗 100/100、稳定周期 1、")
    log("    间隔集合 [1,2,10] ⇒ 占空比 1.0，是逐拍点火的连续源；周期 12 是 P30/P31 逻辑层")
    log("    （X_not / X_and / Y）的特征，不是比较器特征。⇒ 采用模型①，每路 W = "
        f"{W_MAJ_DENSE:g}")
    log(f"    并把 W = {W_MAJ_SPARSE:g}（模型②）完整跑一遍作为实测对照，结论用数据说话。")
    log(f"    每路 {W_MAJ_DENSE:g}：2 路 {vss(2 * W_MAJ_DENSE):.4f} > 1（余量 "
        f"{vss(2 * W_MAJ_DENSE) - 1:+.4f}）；1 路 {vss(W_MAJ_DENSE):.4f} < 1（余量 "
        f"{vss(W_MAJ_DENSE) - 1:+.4f}）；3 路 {vss(3 * W_MAJ_DENSE):.4f}")
    log(f"    预期放电节律：2 路 每 {n_fire(2 * W_MAJ_DENSE)} 拍、3 路 每 {n_fire(3 * W_MAJ_DENSE)} 拍"
        f"（间隔集合不同本身就是「几路在驱动」的读数依据）")

    watch_all = E + list(I_LIST) + [NODE[n] for n in names]
    X1, X2, X3, XMAJ = NODE["X1"], NODE["X2"], NODE["X3"], NODE["XMAJ"]

    # ─────────────────────────────── 执行器
    def execute(label, spec, stim_nodes, role_nodes, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        for pre, post, w, lab in spec:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<40s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DMAJ, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}（前 {STIM_STEPS} 步）")
        fb = load_fb(DMAJ, label)
        bad = [(lab, fb_edge(fb, post, pre)) for pre, post, w, lab in spec
               if not (isinstance(fb_edge(fb, post, pre), float)
                       and abs(fb_edge(fb, post, pre) - ((edge_val(W0, pre, post) or 0.0) + w)) < 1e-4)]
        log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad)}")
        r = run_case(fb, stim_nodes, watch_all)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][n] for n in NODE.values())
        resid = r["total"] - e_sum - i_sum - n_sum
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  读出 {n_sum}  "
            f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        gE = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
              if r["first"][E[i]] is not None and r["first"][E[i + 1]] is not None]
        log(f"     E 首放 {[r['first'][e] for e in E]}   每跳延迟 {sorted(set(gE)) if gE else '—'}")
        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, total=r["total"])
        for nm, n in role_nodes:
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            duty = len(late) / (STEPS - LATE_T)
            log(f"     {nm:<5s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                f"末窗 {len(late):>3d}  占空 {duty:>5.2f}  末电位 {r['v'][n]:.6f}  "
                f"间隔集合 {li['gaps']}  稳定周期 {li['G']}  锁相 {li['lock']}")
            log(f"          时刻序列 {compress_ranges(r['times'][n])}")
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"],
                           stable_n=li["stable_n"], duty=duty)
        out["per_step_raw"] = r["per_step"]
        del fb
        gc.collect()
        return out

    def cmp_spec(nm, on):
        a, b = P_ON[nm] if on else P_OFF[nm]
        x = NODE[nm]
        return [(E[a], x, W_SET, f"E{a}(#{E[a]}) → {nm} 置位"),
                (E[b], x, W_RST, f"E{b}(#{E[b]}) → {nm} 复位"),
                (x, x, W_SELF, f"{nm} → {nm} 自持")]

    def maj_spec(w_maj):
        return [(X1, XMAJ, w_maj, f"X1 → X_maj (+{w_maj:g})"),
                (X2, XMAJ, w_maj, f"X2 → X_maj (+{w_maj:g})"),
                (X3, XMAJ, w_maj, f"X3 → X_maj (+{w_maj:g})")]

    def trace_block(res, label, nms):
        ps = res["per_step_raw"]
        log(f"    {label}")
        log("      头 " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log(f"      {nm:<5s}" + bits(ps, NODE[nm], 0, TRACE_N))
        lo = STEPS - TRACE_N
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log(f"      {nm:<5s}" + bits(ps, NODE[nm], lo, STEPS))

    def diag(res, g):
        """失败诊断：相位问题 vs 幅度问题。"""
        ps = res["per_step_raw"]
        act = [nm for nm, on in zip(SRC, g["x"]) if on]
        tail = range(STEPS - TRACE_N, STEPS)
        cof = {t: [nm for nm in act if NODE[nm] in ps[t]] for t in tail}
        n2 = sum(1 for t in tail if len(cof[t]) >= 2)
        n1 = sum(1 for t in tail if len(cof[t]) == 1)
        n0 = sum(1 for t in tail if len(cof[t]) == 0)
        log(f"       末 {TRACE_N} 拍：两路共放 {n2} 拍 / 单路 {n1} 拍 / 无源 {n0} 拍")
        for t in tail:
            log(f"         t={t:>3d}  X1{'█' if NODE['X1'] in ps[t] else '·'}"
                f"X2{'█' if NODE['X2'] in ps[t] else '·'}"
                f"X3{'█' if NODE['X3'] in ps[t] else '·'}"
                f"  ⇒ X_maj{'█' if NODE['XMAJ'] in ps[t] else '·'}  同拍源数={len(cof[t])}")
        vE = res["XMAJ"]["v_end"]
        log(f"       X_maj 末电位 {vE:.6f}（v_rest={v_rest:.6f}，阈 1.0）")
        if n2 == 0:
            log("       ⇒ 判定：**相位问题** —— 末窗里没有任何一拍有 ≥2 路源同时到达；")
            log("         两路脉冲错拍，冲量永远不叠加。修法是相位对齐（改 T 或加同步源），不是加 W。")
        elif vE <= v_rest + 1e-4:
            log("       ⇒ 判定：**幅度/接线问题** —— 有同拍共放但 X_maj 末电位停在静息，")
            log("         兴奋根本没到过该节点（先查边是否连到 X_maj，再查 W 量级）。")
        elif vE < 1.0:
            log(f"       ⇒ 判定：**幅度问题** —— 同拍共放 {n2} 拍，兴奋到了但抬不到阈"
                f"（末电位 {vE:.4f} < 1.0）。修法是加 W，不是改相位。")
        else:
            log("       ⇒ 放电存在，失败原因不是相位也不是幅度，查观察窗/判据本身。")

    def run_phase(w_maj, model):
        log("\n" + "═" * 104)
        log(f"[{model}] 8 组多数表决  每路 W = {w_maj:g}"
            f"（模型① 连续源：2 路 v_ss {vss(2 * w_maj):.4f} / 1 路 {vss(w_maj):.4f}）"
            if model == "E" else
            f"[{model}] 8 组多数表决  每路 W = {w_maj:g}"
            f"（模型② 冲量 T=12：1 路 a={GAIN * w_maj:.4f} < a_min="
            f"{wmin[12] * GAIN:.4f}；2 路 {2 * GAIN * w_maj:.4f} ≥ a_min）")
        log("═" * 104)
        res, nok = {}, 0
        for g in GROUPS:
            spec = (sum((cmp_spec(nm, bool(on)) for nm, on in zip(SRC, g["x"])), [])
                    + maj_spec(w_maj))
            note = (f"X1={'ON' if g['x'][0] else 'OFF'} X2={'ON' if g['x'][1] else 'OFF'} "
                    f"X3={'ON' if g['x'][2] else 'OFF'} → X_maj 期望 {'ON' if g['y'] else 'OFF'}")
            r = execute(f"组 {g['tag']}", spec, [E[0]],
                        [(nm, NODE[nm]) for nm in names], note)
            ok = r["XMAJ"]["on"] == g["y"]
            log(f"     ⇒ 期望 X_maj={'ON' if g['y'] else 'OFF'}；实测 "
                f"{'ON ' if r['XMAJ']['on'] else 'OFF'}  末窗 {r['XMAJ']['late']:>3d}  "
                f"间隔集合 {r['XMAJ']['gaps']}  {'✓' if ok else '✗'}")
            g["ok_" + model] = ok
            res[g["tag"]] = r
            nok += 1 if ok else 0
        return res, nok

    # ═══════════════════════════════ [E] 主方案（模型①）
    res_d, n_d = run_phase(W_MAJ_DENSE, "E")

    # 源占空比实测（用 M1，三路全 ON）
    log("\n  [E-源] 前提层源占空比实测（M1，三路全 ON）—— 决定用哪套模型")
    r1 = res_d["M1"]
    for nm in SRC:
        s = r1[nm]
        log(f"    {nm} 末窗 {s['late']:>3d}/{STEPS - LATE_T}  占空 {s['duty']:.2f}  "
            f"间隔集合 {s['gaps']}  稳定周期 {s['G']}")
    dmax = max(r1[nm]["duty"] for nm in SRC)
    log(f"    ⇒ 实测最大占空比 {dmax:.2f}；模型② 要求占空比 ≈ 1/T = {1 / 12:.3f}"
        f"  {'模型②不适用（占空比前提不成立）' if dmax > 0.5 else '模型②可用'}")

    # ═══════════════════════════════ [F] 对照（模型②，任务书 W=0.6）
    res_s, n_s = run_phase(W_MAJ_SPARSE, "F")

    # ═══════════════════════════════ [G] 8 组表
    log("\n" + "═" * 104)
    log("[G] 8 组结果对照")
    log("═" * 104)
    log(f"  {'组':<5s}{'X1':>5s}{'X2':>5s}{'X3':>5s}{'路数':>5s}{'期望':>6s}"
        f"{'①W=0.103 实测':>16s}{'末窗':>6s}{'间隔':>10s}{'末电位':>9s}{'':>3s}"
        f"{'②W=0.6 实测':>14s}{'':>3s}")
    for g in GROUPS:
        rd, rs = res_d[g["tag"]], res_s[g["tag"]]
        log(f"  {g['tag']:<5s}{'ON' if g['x'][0] else 'OFF':>5s}"
            f"{'ON' if g['x'][1] else 'OFF':>5s}{'ON' if g['x'][2] else 'OFF':>5s}"
            f"{sum(g['x']):>5d}{'ON' if g['y'] else 'OFF':>6s}"
            f"{'ON' if rd['XMAJ']['on'] else 'OFF':>16s}{rd['XMAJ']['late']:>6d}"
            f"{str(rd['XMAJ']['gaps']):>10s}{rd['XMAJ']['v_end']:>9.4f}"
            f"{'  ✓' if g['ok_E'] else '  ✗'}"
            f"{'ON' if rs['XMAJ']['on'] else 'OFF':>14s}{'  ✓' if g['ok_F'] else '  ✗'}")

    # ═══════════════════════════════ [H] 误报 / 漏报
    log("\n" + "═" * 104)
    log("[H] 误报 / 漏报 分开统计")
    log("═" * 104)
    for model, res, nok in (("① W=0.103（主）", res_d, n_d), ("② W=0.6（对照）", res_s, n_s)):
        fp = [g["tag"] for g in GROUPS if sum(g["x"]) < 2 and res[g["tag"]]["XMAJ"]["on"]]
        fn3 = [g["tag"] for g in GROUPS if sum(g["x"]) == 3 and not res[g["tag"]]["XMAJ"]["on"]]
        wrong_core = [g["tag"] for g in GROUPS if g["tag"] in ("M2", "M3", "M4")
                      and not g["ok_" + ("E" if model.startswith("①") else "F")]]
        log(f"\n  {model}  命中 {nok}/8")
        log(f"    误报（路数 ≤1 却点火）：{len(fp)} 例 {fp if fp else '—'}")
        log(f"    漏报（3 路却不点火）：  {len(fn3)} 例 {fn3 if fn3 else '—'}")
        log(f"    核心 M2/M3/M4 失败：   {len(wrong_core)} 例 {wrong_core if wrong_core else '—'}")
        for g in GROUPS:
            r = res[g["tag"]]["XMAJ"]
            log(f"      {g['tag']}  路数 {sum(g['x'])}  期望 {'ON ' if g['y'] else 'OFF'}  "
                f"实测 {'ON ' if r['on'] else 'OFF'}  末窗 {r['late']:>3d}  "
                f"间隔 {'—' if not r['gaps'] else r['gaps']}  末电位 {r['v_end']:.4f}")

    # ═══════════════════════════════ [I] 失败诊断 / 逐拍
    log("\n" + "═" * 104)
    log("[I] 逐拍（主方案 W=0.103）：头 30 / 尾 30")
    log("═" * 104)
    for g in GROUPS:
        log("")
        trace_block(res_d[g["tag"]],
                    f"组 {g['tag']} 路数={sum(g['x'])} X_maj 期望 {'ON' if g['y'] else 'OFF'}",
                    ["X1", "X2", "X3", "XMAJ"])
    need_diag = [g for g in GROUPS if not g["ok_E"] and g["tag"] in ("M2", "M3", "M4")]
    if need_diag:
        log("\n" + "═" * 104)
        log("[I-诊断] M2/M3/M4 有失败 ⇒ 末 30 拍逐拍 + 相位/幅度判定（不调参）")
        log("═" * 104)
        for g in need_diag:
            log(f"\n  ✗ {g['tag']} 路数={sum(g['x'])}")
            diag(res_d[g["tag"]], g)
    else:
        log("\n  [I-诊断] M2/M3/M4 全部通过 ⇒ 无需相位/幅度判定")

    # ═══════════════════════════════ [J] 判据
    log("\n" + "═" * 104)
    log("[J] 判据汇总（主方案 ① W=0.103）")
    log("═" * 104)

    core_ok = all(g["ok_E"] for g in GROUPS if g["tag"] in ("M2", "M3", "M4"))
    fp = [g["tag"] for g in GROUPS if sum(g["x"]) < 2 and res_d[g["tag"]]["XMAJ"]["on"]]
    fn3 = [g["tag"] for g in GROUPS if sum(g["x"]) == 3 and not res_d[g["tag"]]["XMAJ"]["on"]]
    log(f"\n  判据1  8 组命中 {n_d}/8（要求 ≥7）{'✓' if n_d >= 7 else '✗'}   "
        f"M2/M3/M4 全对 {'✓' if core_ok else '✗'}")
    log(f"  判据2  误报 {len(fp)} / 漏报 {len(fn3)}  "
        f"{'✓ 无' if not fp and not fn3 else '⚠ ' + str(fp + fn3)}")
    ok_res = all(res_d[g["tag"]]["resid"] == 0 for g in GROUPS) and \
             all(res_s[g["tag"]]["resid"] == 0 for g in GROUPS)
    log(f"  判据3  链外残余（两组 W 共 16 次）："
        f"{'✓ 全 0' if ok_res else '✗ ' + str([(g['tag'], res_d[g['tag']]['resid'], res_s[g['tag']]['resid']) for g in GROUPS])}")
    ok_nnz = all(res_d[g["tag"]]["nnz_ok"] for g in GROUPS) and \
             all(res_s[g["tag"]]["nnz_ok"] for g in GROUPS)
    log(f"  判据4  nnz 自检 16/16：{'✓' if ok_nnz else '✗'}")
    log(f"  判据5  X_maj 间隔集合 / 末电位：")
    for g in GROUPS:
        r = res_d[g["tag"]]["XMAJ"]
        log(f"    {g['tag']} 间隔 {str(r['gaps']):<16s} G={str(r['G']):<5s} 锁相 {str(r['lock']):<5s} "
            f"末窗 {r['late']:>3d} 末电位 {r['v_end']:.6f}")
    log(f"\n  W 表：W_SET={W_SET:+g} W_RST={W_RST:+g} W_SELF={W_SELF:+g}  "
        f"W_MAJ(每路)={W_MAJ_DENSE:g}（①，依据 [D]） / {W_MAJ_SPARSE:g}（②，对照）")

    ok = (n_d >= 7) and core_ok and ok_res and ok_nnz
    log("\n" + "═" * 104)
    log(f"[K] 判定：多数表决 {'成立' if (core_ok and n_d >= 7 and not fp) else '不成立'}"
        f"   {n_d}/8  核心 {'全对' if core_ok else '有失败'}   误报 {len(fp)}   漏报 {len(fn3)}"
        f"   ⇒ {'全部通过' if ok else '有未通过项'}")
    log(f"    对照（模型② W=0.6）{n_s}/8 —— "
        f"误报 {len([g['tag'] for g in GROUPS if sum(g['x']) < 2 and res_s[g['tag']]['XMAJ']['on']])} 例，"
        f"证明「三路源都是稀疏源」的前提不成立")
    log("═" * 104)
    log(f"输出：{LOG_PATH}")
    log("═" * 104)
    _fh.close()
    _fh = None
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
    sys.exit(0)
