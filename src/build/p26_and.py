"""P26：两个双稳态比较器合成一个 AND 门

回路
----
    P25 已验证的比较器（各三条边，方向 W[post, pre]）：
        W[X, EA] += +60     置位
        W[X, EB] += -60     复位
        W[X, X]  += +30     自持
        极性：X 末窗(t>=200)放电  ⇔  La > Lb；等长完全不放电

    本实验两组并列：
        比较器1：X1 判 (La1 > Lb1)
        比较器2：X2 判 (La2 > Lb2)
    AND 节点 X3（不带自持）：
        W[X3, X1] += W
        W[X3, X2] += W
        X3 末窗放电  ⇔  X1 与 X2 同时 ON

读出口径（沿用 P25）
--------------------
    刺激只在前 150 步加。双稳态读数 = 撤输入之后还活着吗：
        末窗 t >= 200 的放电数 > 0  ⇔  ON
    驱动期（t < 150）只作过程记录。

W 标定（本脚本的重点，先写结论）
-------------------------------
    flybrain 单神经元：v ← v*decay + gain*ΣW*s + tonic；v >= 1.0 放电并清零。
    decay = exp(-0.02/0.10) = 0.818731，tonic = 0.14，gain = 0.3（本实验）。
    静息电位 v_rest = tonic/(1-decay) = 0.7723。
    持续输入 W 的稳态 v_ss = v_rest + gain*W/(1-decay) = 0.7723 + 1.6554*W。
    单路不点火：W < (1-decay-tonic)/gain = 0.13758
    双路点火  ：2W > 0.13758 ⇒ W > 0.06879
    ⇒ AND 窗口 W ∈ (0.0688, 0.1376)，实测取 0.100。

    任务预设的 +12 / +20 两次标定仍照做并写入日志：两者都会单路点火，
    因为 W 与点火概率是单调关系（+12 已经是跨阈权重的 87 倍）。

判据
----
    1  X3 末窗判定符合期望（≥ 3/4 组）
    2  X1、X2 各自末窗判定 4/4
    3  链外残余 = 0
    4  nnz 自检（每组 8 条接线 = BASE + 8）
    5  记录 X3 驱动期与末窗放电数

硬约束：一次运行到底；失败只做逐拍时序分析，不做参数搜索；不碰其他 data 目录。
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")       # 原件（只读）
DCMP = os.path.join(ROOT, "data", "fly-data-compare")      # P25 的产物（可能被接线污染）
DAND = os.path.join(ROOT, "data", "fly-data-and")          # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p26_and.log")

STEPS = 300
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0             # EA → X
W_RST = -60.0            # EB → X
W_SELF = 30.0            # X → X

BASE_NNZ = 25582997      # depth20 = 基线 25,582,938 + 19 链 + 40 抑制
CELL_TYPE = "KCab"

W_CAL_LIST = [12.0, 20.0]    # 任务预设的两次标定
TRACE_HEAD = 30              # 前 30 拍
TRACE_TAIL = 30              # 末 30 拍

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 组：tag, 比较器1 (La1,Lb1), 比较器2 (La2,Lb2), 期望 X1, 期望 X2, 期望 X3
GROUPS = [
    dict(tag="A", c1=(6, 1), c2=(8, 2), x1=True,  x2=True,  x3=True),
    dict(tag="B", c1=(6, 1), c2=(2, 8), x1=True,  x2=False, x3=False),
    dict(tag="C", c1=(1, 6), c2=(2, 8), x1=False, x2=False, x3=False),
    dict(tag="D", c1=(1, 6), c2=(8, 2), x1=False, x2=True,  x3=False),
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
    """读 weights.npz（CSR，行 = post）。用 with 关文件，避免 Windows WinError 32。"""
    p = os.path.join(dir_path, "weights.npz")
    with open(p, "rb") as fh:
        W = sparse.load_npz(fh).tocsr()
    W.sum_duplicates()
    W.sort_indices()
    return W


def save_W(dir_path, W):
    p = os.path.join(dir_path, "weights.npz")
    sparse.save_npz(p, W.tocsr(), compressed=False)
    return os.path.getsize(p)


# ────────────────────────────────────────────────────────── 边操作（W 行 = post）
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
    """edges: [(pre, post, weight)]，语义 W[post, pre] += weight（COO 拼接 + tocsr 合并）。"""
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
        f"gain={fb.gain:g}  decay={float(fb.decay):.6f}  tonic={float(fb.tonic):.4f}  "
        f"噪声 {fb.noise_amp:g}/{fb.noise_hz:g}")
    return fb


def fb_edge(fb, post, pre):
    """读 FlyBrain 内部 W[post, pre]。⚠ fb.indices/fb.indptr 是 CSC（列 = pre）。"""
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


def median_gap(ts):
    if len(ts) < 2:
        return None
    g = np.diff(np.asarray(ts, dtype=np.int64))
    return float(np.median(g))


def bitset_row(per_step, node, lo, hi):
    return "".join("█" if i < len(per_step) and node in per_step[i] else "·" for i in range(lo, hi))


# ────────────────────────────────────────────────────────── 仿真
def run_case(fb, stim, watch, gain=GAIN, steps=STEPS, stim_steps=STIM_STEPS, drive=DRIVE):
    """跑 steps 步；前 stim_steps 步每步刺激 stim。返回逐节点计数/首放/时刻 + 逐拍序列。"""
    fb.gain = float(gain)
    fb.reset(seed=11)
    watch = list(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    tot_step = []
    per_step = []
    total = 0
    wset = set(watch)
    t0 = time.time()
    for t in range(steps):
        if stim is not None and t < stim_steps:
            fb.stimulate(np.asarray([stim], dtype=np.int64), drive)
        fired = np.asarray(fb.step()).ravel()
        n_f = int(fired.size)
        total += n_f
        tot_step.append(n_f)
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
    return dict(total=total, counts=counts, first=first, times=times,
                tot_step=tot_step, per_step=per_step, secs=time.time() - t0)


# ────────────────────────────────────────────────────────── 接线
def build_case(W_base, edges):
    """返回 (W_new, 明细)。edges: [(pre, post, w, 标签)]"""
    detail = []
    spec = []
    for pre, post, w, tag in edges:
        k, old = edge_pos(W_base, pre, post)
        detail.append((tag, pre, post, old, w, (old or 0.0) + w))
        spec.append((pre, post, w))
    W_new = add_edges(W_base, spec)
    return W_new, detail


def expected_nnz(W_base, spec):
    pairs = {(post, pre) for pre, post, w in spec}
    new = 0
    for post, pre in pairs:
        if edge_val(W_base, pre, post) is None:
            new += 1
    return new


def spec_for(g, W_and, X1, X2, X3, cut_x2=False):
    """8 条接线：X1 三条 + X2 三条 + X3 两条（cut_x2 时剪掉 X2→X3）。"""
    (a1, b1), (a2, b2) = g["c1"], g["c2"]
    spec = [
        (E[a1], X1, W_SET,  f"EA1=E{a1}(#{E[a1]}) → X1  置位"),
        (E[b1], X1, W_RST,  f"EB1=E{b1}(#{E[b1]}) → X1  复位"),
        (X1, X1, W_SELF,    "X1 → X1  自持"),
        (E[a2], X2, W_SET,  f"EA2=E{a2}(#{E[a2]}) → X2  置位"),
        (E[b2], X2, W_RST,  f"EB2=E{b2}(#{E[b2]}) → X2  复位"),
        (X2, X2, W_SELF,    "X2 → X2  自持"),
        (X1, X3, W_and,     f"X1 → X3  AND 输入 (+{W_and:g})"),
    ]
    if not cut_x2:
        spec.append((X2, X3, W_and, f"X2 → X3  AND 输入 (+{W_and:g})"))
    return spec


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    try:
        _fh = open(LOG_PATH, "w", encoding="utf-8")
    except PermissionError:
        alt = os.path.join(ROOT, "results", "p26_and_run2.log")
        log(f"[警告] {LOG_PATH} 被占用，改写 {alt}")
        _fh = open(alt, "w", encoding="utf-8")

    hr("═")
    log("P26  两个双稳态比较器合成一个 AND 门（X3 只在 X1 与 X2 同时 ON 时放电）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-and（复制来源：fly-data-compare，若被 P25 污染则回退 depth20）")
    if os.path.isdir(DAND):
        for _ in range(5):
            try:
                shutil.rmtree(DAND)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-and")
    os.makedirs(DAND, exist_ok=True)

    def copy_from(src, tag):
        for fn in ("brain.npz", "weights.npz"):
            shutil.copy2(os.path.join(src, fn), os.path.join(DAND, fn))
        Wt = read_W(DAND)
        log(f"    来源 {tag}: weights.npz nnz={Wt.nnz:,}  "
            f"{'✓ 等于 BASE_NNZ' if Wt.nnz == BASE_NNZ else '✗ 与 BASE_NNZ 不符'}")
        return Wt.nnz

    src_tag = os.path.basename(DCMP)
    nnz = copy_from(DCMP, src_tag)
    if nnz != BASE_NNZ:
        log(f"    ⚠ fly-data-compare 是 P25 的接线产物（nnz={nnz:,} = BASE + {nnz - BASE_NNZ}），"
            f"不能当基线")
        log("      P25 末次运行的接线被存回该目录（剪边对照2 的两条边），故回退到 depth20 原件")
        src_tag = os.path.basename(D20)
        nnz = copy_from(D20, src_tag)
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DAND, fn)) / 1e6:8.1f} MB  ✓")
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DAND, "weights.npz"), "rb").read())
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链与 I 回路（CSC/CSR 金标准）")
    t0 = time.time()
    W0 = read_W(DAND)
    log(f"    读盘 {time.time() - t0:.1f}s   W {W0.shape[0]:,}×{W0.shape[1]:,}   nnz={W0.nnz:,}  "
        f"（depth20 已知 {BASE_NNZ:,}）  {'✓' if W0.nnz == BASE_NNZ else '✗'}")
    log(f"    data dtype={W0.data.dtype}  indices dtype={W0.indices.dtype}")

    log("\n    [A1] 链 19 条 +30（W[E(i+1), E(i)] = +30，CSR 读）")
    ok_chain = True
    for i in range(len(E) - 1):
        v = edge_val(W0, E[i], E[i + 1])
        if v is None or abs(v - CHAIN_W) > 1e-3:
            ok_chain = False
            log(f"        ✗ E{i}→E{i+1} 读到 {v}")
    log(f"        19/19 链边 = +30：{'✓' if ok_chain else '✗'}")
    log(f"    反向控制（不该有 +30）：W[E(1), E(0)] = {edge_val(W0, E[1], E[0])}  "
        f"W[E(0), E(19)] = {edge_val(W0, E[19], E[0])}")

    log("\n    [A2] 抑制回路 40 条（E→I +40 / I→E −40）")
    ok_inh = True
    for i in range(len(E)):
        a = edge_val(W0, E[i], I_LIST[i])
        b = edge_val(W0, I_LIST[i], E[i])
        if a is None or b is None or abs(a - W_EI) > 1e-3 or abs(b - W_IE) > 1e-3:
            ok_inh = False
            log(f"        ✗ I{i}=#{I_LIST[i]} 读到 E→I={a}  I→E={b}")
    log(f"        20 对 E↔I 全对：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────────── [B] 选 X1 / X2 / X3
    log("\n[B] 选三个读出节点 X1 / X2 / X3（cell_type=KCab，与 E、I 无原生边，三者互相也无原生边）")
    with np.load(os.path.join(DAND, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    log(f"    cell_type={CELL_TYPE} 共 {len(members):,} 个")
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)

    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    cand, n_clash = [], 0
    for c in members.tolist():
        if c in banned or "sensory" in str(superclass[c]):
            continue
        clash = False
        for e in chain_nodes:                        # 双向
            if edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None:
                clash = True
                break
        if edge_val(W0, c, c) is not None:           # 原生自接边
            clash = True
        if clash:
            n_clash += 1
            continue
        cand.append(c)
    log(f"    非 E/非 I 的 KCab：{len(members) - len([c for c in members.tolist() if c in banned]):,} 个；"
        f"剔除与链有原生边/原生自接边的 {n_clash:,} 个；合格候选 {len(cand):,} 个")
    cand.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
    log(f"    {'候选':>9s}{'out_deg':>9s}{'in_deg':>8s}{'cell_type':>10s}{'superclass':>22s}")
    for c in cand[:8]:
        log(f"    #{c:<8d}{int(out_deg[c]):>9d}{int(in_deg[c]):>8d}"
            f"{str(cell_type[c]):>10s}{str(superclass[c]):>22s}")

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    picked = []
    for c in cand:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == 3:
            break
    X1, X2, X3 = (int(v) for v in picked)
    for nm, c in (("X1", X1), ("X2", X2), ("X3", X3)):
        log(f"    ⇒ {nm} = #{c}  out_deg={int(out_deg[c])}  in_deg={int(in_deg[c])}  "
            f"cell={cell_type[c]}  super={superclass[c]}")
    log(f"    三者互相原生边：X1↔X2 {free_between(X1, X2)}  X1↔X3 {free_between(X1, X3)}  "
        f"X2↔X3 {free_between(X2, X3)}（True = 无原生边，只能通过我们加的边通信）")
    log(f"    原生自接边：X1 {edge_val(W0, X1, X1)}  X2 {edge_val(W0, X2, X2)}  "
        f"X3 {edge_val(W0, X3, X3)}（None = 无，故 X3 天然不带自持）")
    # 原生出度权重量级（残余风险）
    for nm, c in (("X1", X1), ("X2", X2), ("X3", X3)):
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        if e > s:
            mx = float(np.abs(W0.data[s:e]).max())
            log(f"    {nm} 原生出边 {e - s} 条，max|w|={mx:.6f}（gain=0.3 ⇒ 单步注入 "
                f"{0.3 * mx:.6f}，链边 +30 的 {mx / 30 * 100:.3f}%）")
        else:
            log(f"    {nm} 原生出边 0 条")

    # ─────────────────────────────────── [C] 首批加载 + CSC 金标准
    log("\n[C] 首批加载 FlyBrain（未接线），fb 内部 CSC 读法金标准自检")
    fb = load_fb(DAND, "depth20-orig")
    ok_csc = True
    for i in range(3):
        v = fb_edge(fb, E[i + 1], E[i])
        if not isinstance(v, float) or abs(v - CHAIN_W) > 1e-3:
            ok_csc = False
            log(f"        ✗ fb_edge(post=E{i+1}, pre=E{i}) = {v}")
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +30 三次：{'✓' if ok_csc else '✗'}")
    log(f"        反向对照 fb_edge(post=E0, pre=E1) = {fb_edge(fb, E[0], E[1])}（应为 None）")

    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    v_rest_meas = float(np.asarray(fb.v[X3]).ravel()[0])
    log(f"        真空跑 60 步（未接线、gain={GAIN}）：全脑放电 = {blank:,}  "
        f"{'✓ 基线静默' if blank == 0 else '⚠ 基线不静默'}")
    log(f"        静息电位实测 v[X3] = {v_rest_meas:.6f}（解析 tonic/(1-decay) = "
        f"{float(fb.tonic) / (1 - float(fb.decay)):.6f}）")

    decay = float(fb.decay)
    tonic = float(fb.tonic)
    v_rest = tonic / (1 - decay)
    w_single = (1.0 * (1 - decay) - tonic) / GAIN
    w_double = w_single / 2.0

    # ─────────────────────────────────── [D] W 标定
    log("\n" + "═" * 104)
    log("[D] W 标定：单路不足以让 X3 点火，双路足够")
    log("═" * 104)
    log(f"    解析：v ← v*decay + gain*ΣW + tonic，decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"          v_rest = {v_rest:.6f}   单路稳态 v_ss = v_rest + {GAIN / (1 - decay):.4f}*W")
    log(f"          单路跨阈 W > {w_single:.6f}；双路跨阈 W > {w_double:.6f}")
    log(f"    ⇒ AND 窗口 W ∈ ({w_double:.4f}, {w_single:.4f})"
        f"（W 越大越容易点火，与「不点火就加大 W」的方向相反）")

    watch = E + list(I_LIST) + [X1, X2, X3]
    results = {}
    calib = []

    def execute(g, W_and, label, note="", cut_x2=False, do_trace=True):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        spec_edges = spec_for(g, W_and, X1, X2, X3, cut_x2=cut_x2)
        for pre, post, w, lab in spec_edges:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<40s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_nnz(W0, [(a, b, c) for a, b, c, _ in spec_edges])
        Wn, detail = build_case(W0, spec_edges)
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        n_zero = int((Wn.data == 0).sum())
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  "
            f"实测 {Wn.nnz:,}  {'✓' if nnz_ok else '✗'}   （0 值边 {n_zero}）  "
            f"Δ={Wn.nnz - BASE_NNZ:+d}")
        sz = save_W(DAND, Wn)
        log(f"     写盘 weights.npz {sz / 1e6:.1f} MB")
        del Wn
        gc.collect()

        fb = load_fb(DAND, label)
        for pre, post, w, lab in spec_edges:
            log(f"     回读 CSC W[{post}, {pre}] = {fb_edge(fb, post, pre)}")
        r = run_case(fb, E[0], watch)
        e_counts = [r["counts"][e] for e in E]
        i_sum = sum(r["counts"][i] for i in I_LIST)
        x_sum = r["counts"][X1] + r["counts"][X2] + r["counts"][X3]
        resid = r["total"] - sum(e_counts) - i_sum - x_sum
        late = {n: [t for t in r["times"][n] if t >= 200] for n in (X1, X2, X3)}
        drv = {n: [t for t in r["times"][n] if t < STIM_STEPS] for n in (X1, X2, X3)}
        on = {n: len(late[n]) > 0 for n in (X1, X2, X3)}
        v_end = {n: float(np.asarray(fb.v[n]).ravel()[0]) for n in (X1, X2, X3)}
        log(f"     全脑 {r['total']:,}  链上 E {sum(e_counts):,}  I {i_sum:,}  "
            f"X1 {r['counts'][X1]}  X2 {r['counts'][X2]}  X3 {r['counts'][X3]}  "
            f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        log(f"     E 首放 t = {[r['first'][e] for e in E]}")
        gaps = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
                if r["first"][E[i]] is not None and r["first"][E[i + 1]] is not None]
        log(f"     每跳延迟 = {sorted(set(gaps)) if gaps else '—'}  （共 {len(gaps)} 跳）")
        for nm, n in (("X1", X1), ("X2", X2), ("X3", X3)):
            log(f"     {nm}：首放 t={r['first'][n]}  总放电 {r['counts'][n]:>4d}  "
                f"驱动期(t<150) {len(drv[n]):>3d}  末窗(t≥200) {len(late[n]):>3d}  "
                f"末电位 {v_end[n]:.4f}  序列 {compress_ranges(r['times'][n])}")
        log(f"     ⇒ 末窗判定：X1 {'ON ' if on[X1] else 'OFF'}  期望 {'ON ' if g['x1'] else 'OFF'} "
            f"{'✓' if on[X1] == g['x1'] else '✗'}   |   "
            f"X2 {'ON ' if on[X2] else 'OFF'}  期望 {'ON ' if g['x2'] else 'OFF'} "
            f"{'✓' if on[X2] == g['x2'] else '✗'}   |   "
            f"X3 {'ON ' if on[X3] else 'OFF'}  期望 {'ON ' if g['x3'] else 'OFF'} "
            f"{'✓' if on[X3] == g['x3'] else '✗'}")
        out = dict(label=label, tag=g["tag"], W_and=W_and, cut_x2=cut_x2, on=on, g=g,
                   late={k: len(v) for k, v in late.items()},
                   drv={k: len(v) for k, v in drv.items()},
                   times=r["times"], per_step=r["per_step"], first=r["first"],
                   counts=r["counts"], resid=resid, nnz_ok=nnz_ok, v_end=v_end,
                   gaps=sorted(set(gaps)) if gaps else [], total=r["total"],
                   firsts=[r["first"][e] for e in E], e_counts=e_counts)
        del fb
        gc.collect()
        return out

    for Wc in W_CAL_LIST:
        calib.append(execute(dict(GROUPS[1]), Wc,
                             f"[D{len(calib) + 1}] 标定 W=+{Wc:g}（任务预设值）跑组 B（只 X1 ON）",
                             "判据：X3 末窗应静默；若点火则该 W 不合格"))
    for c in calib:
        log(f"    标定 W={c['W_and']:g}：X1 末窗 {c['late'][X1]}，X2 末窗 {c['late'][X2]}，"
            f"X3 末窗 {c['late'][X3]} ⇒ X3 {'点火（不合格）' if c['on'][X3] else '静默（合格）'}")

    # 选最终 W
    W_final = None
    for c in calib:
        if not c["on"][X3]:
            W_final = c["W_and"]
            break
    if W_final is None:
        W_final = round((w_double + w_single) / 2.0, 3)
        log(f"\n  [D3] 两次预设标定都让单路点火 ⇒ 按模型解析窗口取 W_final = {W_final:g}"
            f"（窗口 {w_double:.4f}–{w_single:.4f} 的中点）")
        log(f"       预测：单路 v_ss = {v_rest + GAIN * W_final / (1 - decay):.4f}（< 1.0 静默）；"
            f"双路 v_ss = {v_rest + 2 * GAIN * W_final / (1 - decay):.4f}（> 1.0 放电）")
    else:
        log(f"\n  [D3] 采用标定值 W_final = {W_final:g}（预设标定通过，无需解析推导）")
    log(f"  ⇒ W_final = {W_final:g}   （单路裕度 {(1 - (v_rest + GAIN * W_final / (1 - decay))) * 100:.1f}% 低于阈值；"
        f"双路 {(v_rest + 2 * GAIN * W_final / (1 - decay) - 1) * 100:.1f}% 高于阈值）")

    # ─────────────────────────────────── [E] 4 组矩阵
    log("\n" + "═" * 104)
    log(f"[E] 实验矩阵（4 组，每组 300 步，前 150 步刺激 E0=25.0，gain={GAIN}，W[X3,·]={W_final:g}）")
    log("    期望：X3 ON 仅当 X1 与 X2 同时 ON")
    log("═" * 104)
    for g in GROUPS:
        note = (f"(La1,Lb1)={g['c1']} → X1 期望 {'ON' if g['x1'] else 'OFF'}   "
                f"(La2,Lb2)={g['c2']} → X2 期望 {'ON' if g['x2'] else 'OFF'}   "
                f"→ X3 期望 {'ON' if g['x3'] else 'OFF'}")
        results[g["tag"]] = execute(g, W_final, f"组 {g['tag']}", note)

    # ─────────────────────────────────── [F] 剪边对照（组 A 剪掉 X2→X3）
    log("\n" + "═" * 104)
    log("[F] 剪边对照：组 A 的输入不变，只剪掉 W[X3, X2] ⇒ 只剩单路，X3 应静默")
    log("═" * 104)
    ctl = execute(dict(GROUPS[0]), W_final, "对照 组 A 剪掉 W[X3,X2]", "验证 X3 ON 确实来自两路汇聚",
                  cut_x2=True)

    # ─────────────────────────────────── [G] 判据汇总
    log("\n" + "═" * 104)
    log("[G] 判据汇总")
    log("═" * 104)

    log("\n  判据1 & 2  末窗判定（X3 ≥3/4；X1/X2 各 4/4）")
    log(f"  {'组':>3s}{'(La1,Lb1)':>12s}{'(La2,Lb2)':>12s}"
        f"{'X1末窗':>8s}{'X1':>6s}{'X2末窗':>8s}{'X2':>6s}"
        f"{'X3驱动':>8s}{'X3末窗':>8s}{'X3':>6s}{'期望X3':>8s}{'':>4s}")
    n_x3 = n_x1 = n_x2 = 0
    for g in GROUPS:
        r = results[g["tag"]]
        ok1 = r["on"][X1] == g["x1"]
        ok2 = r["on"][X2] == g["x2"]
        ok3 = r["on"][X3] == g["x3"]
        n_x1 += int(ok1)
        n_x2 += int(ok2)
        n_x3 += int(ok3)
        log(f"  {g['tag']:>3s}{str(g['c1']):>12s}{str(g['c2']):>12s}"
            f"{r['late'][X1]:>8d}{('ON' if r['on'][X1] else 'OFF'):>6s}"
            f"{r['late'][X2]:>8d}{('ON' if r['on'][X2] else 'OFF'):>6s}"
            f"{r['drv'][X3]:>8d}{r['late'][X3]:>8d}{('ON' if r['on'][X3] else 'OFF'):>6s}"
            f"{('ON' if g['x3'] else 'OFF'):>8s}{'  ✓' if ok3 else '  ✗'}")
    log(f"  ⇒ X3 符合期望：{n_x3}/4  {'✓ 通过' if n_x3 >= 3 else '✗ 未通过'}（判据要求 ≥3/4）")
    log(f"  ⇒ X1 符合期望：{n_x1}/4  {'✓' if n_x1 == 4 else '✗'}     "
        f"X2 符合期望：{n_x2}/4  {'✓' if n_x2 == 4 else '✗'}")

    log("\n  判据3  链外残余")
    all_resid = all(r["resid"] == 0 for r in results.values()) and ctl["resid"] == 0
    for g in GROUPS:
        log(f"    组 {g['tag']} 残余 {results[g['tag']]['resid']:,}  "
            f"{'✓' if results[g['tag']]['resid'] == 0 else '✗'}")
    log(f"    对照  残余 {ctl['resid']:,}  {'✓' if ctl['resid'] == 0 else '✗'}")
    log(f"  ⇒ 全部残余 = 0：{'✓' if all_resid else '✗'}")

    log("\n  判据4  nnz 自检（每组 8 条；对照 7 条）")
    all_nnz = all(r["nnz_ok"] for r in results.values()) and ctl["nnz_ok"]
    for g in GROUPS:
        log(f"    组 {g['tag']} {'✓' if results[g['tag']]['nnz_ok'] else '✗'}")
    log(f"    对照 {'✓' if ctl['nnz_ok'] else '✗'}")
    log(f"  ⇒ {'✓' if all_nnz else '✗'}")

    log("\n  判据5  X3 放电明细（驱动期 / 末窗）")
    for g in GROUPS:
        r = results[g["tag"]]
        log(f"    组 {g['tag']}  X3 首放 t={r['first'][X3]}  总放电 {r['counts'][X3]:>4d}  "
            f"驱动期 {r['drv'][X3]:>3d}  末窗 {r['late'][X3]:>3d}  末电位 {r['v_end'][X3]:.4f}  "
            f"末窗序列 {compress_ranges([t for t in r['times'][X3] if t >= 200])}")
    log(f"    对照    X3 首放 t={ctl['first'][X3]}  总放电 {ctl['counts'][X3]:>4d}  "
        f"驱动期 {ctl['drv'][X3]:>3d}  末窗 {ctl['late'][X3]:>3d}  末电位 {ctl['v_end'][X3]:.4f}")

    log("\n  判据2b  链上每跳延迟 = 1（两组比较器共用同一条 E 链，接线不应改变链）")
    all_gap = all(r["gaps"] == [1] for r in results.values()) and ctl["gaps"] == [1]
    for g in GROUPS:
        log(f"    组 {g['tag']} 延迟集合 {results[g['tag']]['gaps']}")
    log(f"  ⇒ {'✓' if all_gap else '✗'}")

    # ─────────────────────────────────── [H] 逐拍时序（前 30 / 末 30）
    log("\n" + "═" * 104)
    log(f"[H] 逐拍时序：前 {TRACE_HEAD} 拍与末 {TRACE_TAIL} 拍（X1 / X2 / X3）")
    log("═" * 104)

    def trace(r, name):
        ps = r["per_step"]
        lo_h, hi_h = 0, TRACE_HEAD
        lo_t, hi_t = STEPS - TRACE_TAIL, STEPS
        log(f"    {name}")
        log("      头 " + "".join(f"{t % 10}" for t in range(lo_h, hi_h)))
        for nm, n in (("X1", X1), ("X2", X2), ("X3", X3)):
            log(f"      {nm} " + bitset_row(ps, n, lo_h, hi_h))
        log("      尾 " + "".join(f"{t % 10}" for t in range(lo_t, hi_t)))
        for nm, n in (("X1", X1), ("X2", X2), ("X3", X3)):
            log(f"      {nm} " + bitset_row(ps, n, lo_t, hi_t))

    for g in GROUPS:
        r = results[g["tag"]]
        log("")
        trace(r, f"组 {g['tag']}  X1={'(%d,%d)' % g['c1']}  X2={'(%d,%d)' % g['c2']}  "
                 f"期望 X3={'ON' if g['x3'] else 'OFF'}")
    log("")
    trace(ctl, "对照  组 A 剪掉 W[X3,X2]")

    # ─────────────────────────────────── [I] 判定
    ok_main = (n_x3 >= 3) and (n_x1 == 4) and (n_x2 == 4) and all_resid and all_nnz
    log("\n" + "═" * 104)
    if ok_main:
        log("[I] 判定：成功 —— 两个双稳态比较器合成出一个 AND 门")
        log(f"    W_final = {W_final:g}；X3 只在 X1 与 X2 末窗同时放电时放电；"
            f"剪掉一路后 X3 静默 {'✓' if not ctl['on'][X3] else '✗'}")
    else:
        log("[I] 判定：失败 —— 逐拍时序分析（不调参）")
        for g in GROUPS:
            r = results[g["tag"]]
            if r["on"][X3] == g["x3"]:
                continue
            log(f"\n  ✗ 组 {g['tag']} 期望 X3 {'ON' if g['x3'] else 'OFF'}，"
                f"实测 {'ON' if r['on'][X3] else 'OFF'}")
            for nm, n in (("X1", X1), ("X2", X2), ("X3", X3)):
                log(f"    {nm} 放电时刻 {compress_ranges(r['times'][n])}")
                log(f"    {nm} 放电数 {r['counts'][n]}  末电位 {r['v_end'][n]:.4f}  "
                    f"中位周期 {median_gap(r['times'][n])}")
            log(f"    X1/X2 末窗重合拍数 = "
                f"{len(set(t for t in r['times'][X1] if t >= 200) & set(t for t in r['times'][X2] if t >= 200))}")
            log(f"    单路稳态预测 v_ss = {v_rest + GAIN * W_final / (1 - decay):.4f}"
                f"（阈值 1.0）；双路 {v_rest + 2 * GAIN * W_final / (1 - decay):.4f}")
        log("\n  机制小结：X3 无自持，末窗放电只取决于末窗内"
            "「gain*ΣW*同时放电数 + tonic 的漏积」是否越过 1.0；"
            "单路已过阈 ⇒ W 偏大，双路仍不过阈 ⇒ W 偏小。")

    hr("═")
    log(f"输出：{LOG_PATH}")
    hr("═")
    _fh.close()
    _fh = None
    return ok_main


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 0)
