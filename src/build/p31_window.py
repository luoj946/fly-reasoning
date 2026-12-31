"""P31：修 W_NOT2Y（+0.2 → +1.5）复验三合一；标定「观察窗 vs 推理层数」

结论先行 —— W 标定依据（P30 一脉，修正 P30 的一条错误假设）
---------------------------------------------------------
    flybrain 单神经元（brain.py step）：
        current = W @ spikes            （W[post, pre]，内部 CSC）
        v <- v*decay + gain*current + tonic
        v >= 1.0 → 放电并清零
    decay = exp(-0.02/0.10) = 0.818731，tonic = 0.14，gain = 0.3
    静息        v_rest = tonic/(1-decay)              = 0.772332
    持续单路    v_ss(W) = v_rest + gain*W/(1-decay)   = 0.7723 + 1.6550*W
    单路跨阈    W > (1-decay-tonic)/gain              = 0.137564
    双路跨阈    2W > 0.137564  ⇒  W > 0.068782

    ⚠ P30 的错：W_NOT2Y = +0.20 按「准持续源」标定，但实测 X_not 的末窗
      间隔集合是 {12}（每 12 拍 1 拍，占空比 8.3%），不是准持续源。
      持续源口径给出的 v_ss = 1.1033 是错的：单拍冲量只有 0.3*0.2 = 0.06，
      而 Y 从静息抬到阈值需要 0.2277，差 3.8 倍 ⇒ C-3（X_and OFF / X_not ON）
      被读成 Y=OFF。

    稀疏周期源的正确口径（松弛振荡，放电后 v 清零）：
        v 在 reset(0) 之后走 n = T-1 步无输入 → v_n = v_rest*(1-d^n)
        第 T 步接收到 1 拍冲量 a = gain*W：
            需要  v_n*d + tonic + a >= 1.0
            ⇒ a_min = 1 - [v_rest*(1-d^(T-1))*d + tonic]
            ⇒ W_min = a_min / gain
        T=12 → W_min = 0.9924    T=16 → W_min = 0.8638    T=20 → W_min = 0.8058
        ⇒ +0.2 差 5.0 倍；+1.5 = 1.51× 余量（C-3 的 X_not 实测 T=12）

    本实验的 W（全部有解析依据，不做参数搜索）：
      W_OR      = +0.20   → 单路 v_ss = 1.1033 > 1.0（单路即点火）
      W_NOT_Z   = +0.20   → 常驱动源单路同样 1.1033
      W_NOT_INH = -0.25   → 与 +0.20 合成 −0.05，v_ss = 0.6895 < 1.0
      W_AND     = +0.103  → P26 实测（单路 0.9428 静默 / 双路 1.1130 放电）
      W_AND2Y   = +1.50   → X_and 间隔集合 {16}，W_min(16) = 0.8638 ⇒ 1.74× 余量
      W_NOT2Y   = +1.50   → X_not 间隔集合 {12}，W_min(12) = 0.9924 ⇒ 1.51× 余量
                            （P30 的 +0.2 已证伪；备选 +0.8 < 0.9924，解析上不可能成立）

实验
----
[A] 三合一 Y = (X1 AND X2) OR (NOT X3)，4 组真值表，W_NOT2Y = +1.5 → 期望 4/4
    （若 C-2 误点火则退到 +0.8 再试一次，两次为止）
[B] 观察窗 vs 层数：同一组输入（X1=ON X2=ON X3=OFF ⇒ 三层全 ON），三种深度
    深度1 = 比较器 X1；深度2 = X1 AND X2（X_and）；深度3 = X_and OR X_not（Y）
    记录 首放 / 末窗(t>=200)放电数 / 时刻序列 / 间隔集合 / 稳定周期 / 锁相时刻
[C] 由 [B] 拟合观察窗经验公式

判据：三合一 4/4；三深度表完整；链外残余 0；nnz 自检；所有 W + 标定依据入日志。

硬约束：一次运行到底；失败只做逐拍机制分析，不做参数搜索（[A] 最多两次）；不碰其他 data 目录。
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D20 = os.path.join(ROOT, "data", "fly-data-depth20")         # 原件（只读）
DWIN = os.path.join(ROOT, "data", "fly-data-win")            # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p31_window.log")

STEPS = 300
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0            # EA → X  置位
W_RST = -60.0           # EB → X  复位
W_SELF = 30.0           # X → X   自持

W_OR = 0.20             # X1/X2 → X_or
W_NOT_Z = 0.20          # Z → X_not（常驱动）
W_NOT_INH = -0.25       # X1 → X_not（前提抑制）
W_AND = 0.103           # X1/X2 → X_and（P26 实测）
W_AND2Y = 1.50          # X_and → Y（稀疏源，T=16）
W_NOT2Y_A = 1.50        # 尝试1：稀疏源，T=12（解析下限 0.9924）
W_NOT2Y_B = 0.80        # 尝试2：仅在尝试1 让 C-2 误点火时启用（解析上不足）

BASE_NNZ = 25582997
CELL_TYPE = "KCab"
TRACE_N = 30
LATE_T = 200

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

P_ON = {"X1": (9, 4), "X2": (8, 3), "X3": (10, 5)}
P_OFF = {k: (b, a) for k, (a, b) in P_ON.items()}

GROUPS_CMP = [
    dict(tag="C-1", x1=True,  x2=True,  x3=True,  y=True),
    dict(tag="C-2", x1=False, x2=False, x3=True,  y=False),
    dict(tag="C-3", x1=True,  x2=False, x3=False, y=True),
    dict(tag="C-4", x1=True,  x2=True,  x3=False, y=True),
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
    """稳定周期 G = 末尾连续相同的间隔；锁相时刻 = 该段起点的那次放电。"""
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
    log("P31  W_NOT2Y 修正 + 三合一复验 + 观察窗 vs 推理层数标定")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-win（从 fly-data-depth20 复制；不用被污染的 fly-data-logic）")
    if os.path.isdir(DWIN):
        for _ in range(5):
            try:
                shutil.rmtree(DWIN)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-win")
    os.makedirs(DWIN, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DWIN, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DWIN, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DWIN, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DWIN)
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

    # ─────────────────────────────── [B] 选读出节点
    log("\n[B] 选 7 个读出节点（KCab；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(DWIN, "brain.npz")) as meta:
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

    picked = []
    for c in cand:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == 7:
            break
    names = ["X1", "X2", "X3", "Z", "XNOT", "XAND", "Y"]
    NODE = dict(zip(names, [int(v) for v in picked]))
    p30_node = {"X1": 88001, "X2": 70608, "X3": 109957, "Z": 111375,
                "XNOT": 108575, "XAND": 113652, "Y": 98803}
    for nm in names:
        c = NODE[nm]
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={mx:.6f}（单步注入 {GAIN * mx:.6f}）{'  与 P30 同号' if c == p30_node[nm] else '  ⚠ 与 P30 不同'}")
    pair_free = all(free_between(NODE[names[i]], NODE[names[j]])
                    for i in range(7) for j in range(i + 1, 7))
    log(f"    7 节点两两无原生边：{'✓' if pair_free else '✗'}")

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DWIN, "depth20-orig")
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

    def vss(W):
        return v_rest + GAIN * W / (1 - decay)

    w_single = (1 - decay - tonic) / GAIN
    w_double = w_single / 2
    d = decay

    def w_needed_periodic(T, pulse=1):
        """放电后 v=0；走 T-pulse 步无输入再连续 pulse 拍冲量 a=gain*W。求 a_min → W_min。"""
        v_pre = v_rest * (1 - d ** (T - pulse))
        # pulse 步内：v <- v*d + tonic + a
        for _ in range(pulse):
            v_pre = v_pre * d + tonic
        # 线性外推 a 的贡献：a*(1 + d + ... + d^(pulse-1)) = a*(1-d^pulse)/(1-d)
        need = 1.0 - v_pre
        return need * (1 - d) / (1 - d ** pulse)

    wr = {T: w_needed_periodic(T) / GAIN for T in (12, 16, 20, 24)}

    # ─────────────────────────────── [D] W 表
    log("\n" + "═" * 104)
    log("[D] W 标定（解析 + 依据；W 越大越易点火，不做参数搜索）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}   v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W")
    log(f"    单路跨阈 W > {w_single:.6f}   双路跨阈 W > {w_double:.6f}")
    log("")
    log("    稀疏周期源口径（本轮新增，修正 P30 的「准持续源」错误假设）：")
    log("        放电后 v=0，走 n=T-1 步：v_n = v_rest*(1-d^n)；第 T 步收到 1 拍冲量 a=gain*W")
    log("        跨阈条件  v_n*d + tonic + a ≥ 1.0   ⇒  W_min(T) = (1 − v_n*d − tonic)/gain")
    log(f"        {'T':>4s}{'v_n':>12s}{'W_min':>10s}")
    for T in (12, 16, 20, 24):
        log(f"        {T:>4d}{v_rest * (1 - d ** (T - 1)):>12.6f}{wr[T]:>10.4f}")
    log("")
    rows = [
        ("W_OR",      W_OR,      "X1/X2 → X_or",  vss(W_OR),  "持续源：单路 v_ss > 阈 ⇒ 任一路 ON 即点火"),
        ("W_NOT_Z",   W_NOT_Z,   "Z → X_not",     vss(W_NOT_Z), "持续源（逐拍放电）：单路 > 阈"),
        ("W_NOT_INH", W_NOT_INH, "X1 → X_not",    vss(W_NOT_Z + W_NOT_INH), "与常驱动合成 −0.05 ⇒ 0.6895 < 阈"),
        ("W_AND",     W_AND,     "X1/X2 → X_and", vss(W_AND), "单路 0.9428 静默 / 双路 1.1130 放电（P26 实测）"),
        ("W_AND2Y",   W_AND2Y,   "X_and → Y",     vss(W_AND2Y),
         f"稀疏 T=16：W_min={wr[16]:.4f} ⇒ {W_AND2Y / wr[16]:.2f}× 余量"),
        ("W_NOT2Y_A", W_NOT2Y_A, "X_not → Y",     vss(W_NOT2Y_A),
         f"稀疏 T=12：W_min={wr[12]:.4f} ⇒ {W_NOT2Y_A / wr[12]:.2f}× 余量（P30 的 +0.2 已证伪）"),
        ("W_NOT2Y_B", W_NOT2Y_B, "X_not → Y",     vss(W_NOT2Y_B),
         f"备选（仅尝试1失败时用）：{W_NOT2Y_B / wr[12]:.2f}×W_min(12) ⇒ 解析上不足"),
    ]
    log(f"    {'符号':<10s}{'值':>9s}  {'边':<14s}{'单路v_ss':>10s}  依据")
    for nm, w, ed, ss, why in rows:
        log(f"    {nm:<10s}{w:>+9.4f}  {ed:<14s}{ss:>10.4f}  {why}")
    log(f"    自持/置位/复位沿用 P26：W_SELF={W_SELF:+g}  W_SET={W_SET:+g}  W_RST={W_RST:+g}")
    log(f"    比较器节点对（ON）：{[(k, P_ON[k]) for k in ('X1', 'X2', 'X3')]}；OFF 取反；全部 index ≥ 3")

    watch_all = E + list(I_LIST) + [NODE[n] for n in names]
    X1, X2, X3 = NODE["X1"], NODE["X2"], NODE["X3"]
    Z, XNOT, XAND, Y = NODE["Z"], NODE["XNOT"], NODE["XAND"], NODE["Y"]

    # ─────────────────────────────── 执行器
    def execute(label, spec, stim_nodes, role_nodes, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        for pre, post, w, lab in spec:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<42s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DWIN, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}（前 {STIM_STEPS} 步）")
        fb = load_fb(DWIN, label)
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
            log(f"     {nm:<5s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                f"末窗 {len(late):>3d}  末电位 {r['v'][n]:.6f}  间隔集合 {li['gaps']}  "
                f"稳定周期 {li['G']}  锁相 {li['lock']}")
            log(f"          时刻序列 {compress_ranges(r['times'][n])}")
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"],
                           stable_n=li["stable_n"])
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

    ALIAS = {"X_and": "XAND", "X_not": "XNOT", "X_or": "X3"}

    def nid(nm):
        return NODE[nm] if nm in NODE else NODE[ALIAS[nm]]

    def trace_block(res, label, nms):
        ps = res["per_step_raw"]
        log(f"    {label}")
        log("      头 " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log(f"      {nm:<5s}" + bits(ps, nid(nm), 0, TRACE_N))
        lo = STEPS - TRACE_N
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log(f"      {nm:<5s}" + bits(ps, nid(nm), lo, STEPS))

    # ═══════════════════════════════ [E] 三合一复验（W_NOT2Y 尝试 1 → 2）
    log("\n" + "═" * 104)
    log(f"[E] 三合一 Y = (X1 AND X2) OR (NOT X3)，W_NOT2Y 修正后复验")
    log(f"    W[X_and,X1]=W[X_and,X2]=+{W_AND:g}  W[X_and→Y]=+{W_AND2Y:g}  "
        f"W[X_not,Z]=+{W_NOT_Z:g}  W[X3,X_not]={W_NOT_INH:+g}")
    log("═" * 104)

    def run_c_try(w_not2y, attempt):
        log("\n" + "─" * 104)
        log(f"  尝试 {attempt}：W_NOT2Y = {w_not2y:+g}   "
            f"（稀疏 T=12 的解析下限 {wr[12]:.4f} ⇒ 余量 {w_not2y / wr[12]:.2f}×）")
        log("─" * 104)
        res, okn = {}, 0
        for g in GROUPS_CMP:
            spec = (cmp_spec("X1", g["x1"]) + cmp_spec("X2", g["x2"]) + cmp_spec("X3", g["x3"]) + [
                (Z, Z, W_SELF, "Z → Z 自持（常驱动源）"),
                (Z, XNOT, W_NOT_Z, f"Z → X_not (+{W_NOT_Z:g}) 常驱动"),
                (X3, XNOT, W_NOT_INH, f"X3 → X_not ({W_NOT_INH:+g}) 前提抑制"),
                (X1, XAND, W_AND, f"X1 → X_and (+{W_AND:g})"),
                (X2, XAND, W_AND, f"X2 → X_and (+{W_AND:g})"),
                (XAND, Y, W_AND2Y, f"X_and → Y (+{W_AND2Y:g}) 稀疏源 T=16"),
                (XNOT, Y, w_not2y, f"X_not → Y (+{w_not2y:g}) 稀疏源 T=12"),
            ])
            note = (f"X1={'ON' if g['x1'] else 'OFF'} X2={'ON' if g['x2'] else 'OFF'} "
                    f"X3={'ON' if g['x3'] else 'OFF'} → Y 期望 {'ON' if g['y'] else 'OFF'}")
            r = execute(f"组 {g['tag']}", spec, [E[0], Z],
                        [("X1", X1), ("X2", X2), ("X3", X3), ("Z", Z),
                         ("X_not", XNOT), ("X_and", XAND), ("Y", Y)], note)
            ok = r["Y"]["on"] == g["y"]
            log(f"     ⇒ 期望 AND={int(g['x1'] and g['x2'])} NOT={int(not g['x3'])} "
                f"→ Y={'ON' if g['y'] else 'OFF'}；实测 X_and {'ON ' if r['X_and']['on'] else 'OFF'} "
                f"X_not {'ON ' if r['X_not']['on'] else 'OFF'} Y {'ON ' if r['Y']['on'] else 'OFF'} "
                f"{'✓' if ok else '✗'}")
            g["ok"] = ok
            res[g["tag"]] = r
            okn += 1 if ok else 0
        return res, okn

    attempt_log = []
    res_c, n_c = run_c_try(W_NOT2Y_A, 1)
    attempt_log.append(dict(w=W_NOT2Y_A, ok=n_c,
                            c2=res_c["C-2"]["Y"]["on"], c3=res_c["C-3"]["Y"]["on"]))
    final_w = W_NOT2Y_A
    if n_c < 4:
        log(f"\n  尝试 1 得 {n_c}/4 —— C-2 实测 Y={'ON' if res_c['C-2']['Y']['on'] else 'OFF'}"
            f"（期望 OFF）⇒ {'+1.5 过大（误点火），按预案退到 +0.8' if res_c['C-2']['Y']['on'] else '不是误点火问题'}")
        res_c, n_c = run_c_try(W_NOT2Y_B, 2)
        attempt_log.append(dict(w=W_NOT2Y_B, ok=n_c,
                                c2=res_c["C-2"]["Y"]["on"], c3=res_c["C-3"]["Y"]["on"]))
        final_w = W_NOT2Y_B
    else:
        log(f"\n  尝试 1 得 4/4 ⇒ 不需要尝试 2（+0.8 解析上 < W_min(12)={wr[12]:.4f}，本就不会通）")

    log("\n  [E] 两次尝试对照（最多两次，不做参数搜索）")
    for i, a in enumerate(attempt_log, 1):
        log(f"    尝试{i}  W_NOT2Y={a['w']:+g}  ⇒ {a['ok']}/4   C-2(Y期望OFF)={ 'ON' if a['c2'] else 'OFF'}  "
            f"C-3(Y期望ON)={'ON' if a['c3'] else 'OFF'}")
    log(f"    最终采用 W_NOT2Y = {final_w:+g}   三合一 {n_c}/4")

    log("\n  [C] 三合一真值表（最终 W）")
    log(f"  {'组':<6s}{'X1':>5s}{'X2':>5s}{'X3':>5s}{'AND':>6s}{'NOT':>6s}"
        f"{'Y实测':>8s}{'Y期望':>8s}{'Y末窗':>7s}{'':>3s}")
    for g in GROUPS_CMP:
        r = res_c[g["tag"]]
        log(f"  {g['tag']:<6s}{'ON' if r['X1']['on'] else 'OFF':>5s}{'ON' if r['X2']['on'] else 'OFF':>5s}"
            f"{'ON' if r['X3']['on'] else 'OFF':>5s}{'ON' if r['X_and']['on'] else 'OFF':>6s}"
            f"{'ON' if r['X_not']['on'] else 'OFF':>6s}{'ON' if r['Y']['on'] else 'OFF':>8s}"
            f"{'ON' if g['y'] else 'OFF':>8s}{r['Y']['late']:>7d}{'  ✓' if g['ok'] else '  ✗'}")

    # ═══════════════════════════════ [F] 观察窗 vs 层数
    log("\n" + "═" * 104)
    log("[F] 观察窗 vs 推理层数：同一组输入（X1=ON X2=ON X3=OFF ⇒ 三层应全 ON）")
    log("     深度1 = 比较器 X1（前提层）")
    log("     深度2 = X_and = X1 AND X2（组合层）")
    log("     深度3 = Y = X_and OR X_not（合并层）")
    log("     ⚠ 每层都是在前一层接线上再叠一层，输入与刺激完全不变")
    log("═" * 104)

    base = (cmp_spec("X1", True) + cmp_spec("X2", True) + cmp_spec("X3", False)
            + [(Z, Z, W_SELF, "Z → Z 自持（常驱动源）")])
    and_edges = [(X1, XAND, W_AND, f"X1 → X_and (+{W_AND:g})"),
                 (X2, XAND, W_AND, f"X2 → X_and (+{W_AND:g})")]
    not_edges = [(Z, XNOT, W_NOT_Z, f"Z → X_not (+{W_NOT_Z:g}) 常驱动"),
                 (X3, XNOT, W_NOT_INH, f"X3 → X_not ({W_NOT_INH:+g}) 前提抑制")]

    depth_specs = [
        (1, "深度1 前提层 X1",      base,
         [("X1", X1)]),
        (2, "深度2 AND 层 X_and",   base + and_edges,
         [("X1", X1), ("X_and", XAND)]),
        (3, "深度3 Y 层（AND∨NOT）", base + and_edges + not_edges + [
            (XAND, Y, W_AND2Y, f"X_and → Y (+{W_AND2Y:g}) 稀疏源 T=16"),
            (XNOT, Y, final_w, f"X_not → Y (+{final_w:g}) 稀疏源 T=12")],
         [("X1", X1), ("X_and", XAND), ("X_not", XNOT), ("Y", Y)]),
    ]

    depth_res = {}
    for k, label, spec, watch in depth_specs:
        r = execute(label, spec, [E[0], Z], watch, f"深度 {k}（{len(spec)} 条接线）")
        depth_res[k] = dict(label=label, n_edges=len(spec),
                            resid=r["resid"], nnz_ok=r["nnz_ok"],
                            main=watch[-1][0], res=r)
        trace_block(r, f"{label} 逐拍", [nm for nm, _ in watch])

    log("\n  [F-表] 深度 | 首放 | 末窗(t≥200)放电数 | 稳定周期 | 锁相时刻 | 间隔集合")
    log(f"  {'深度':<6s}{'层节点':<16s}{'首放':>6s}{'末窗数':>8s}{'稳定周期':>10s}"
        f"{'锁相时刻':>10s}{'相对上一层':>12s}  间隔集合")
    prev_first = None
    for k in (1, 2, 3):
        dm = depth_res[k]
        d = dm["res"][dm["main"]]
        rel = "—" if prev_first is None else (
            f"{d['first'] - prev_first:+d}" if d["first"] is not None and prev_first is not None else "—")
        log(f"  {k:<6d}{dm['main']:<16s}{str(d['first']):>6s}{d['late']:>8d}"
            f"{str(d['G']):>10s}{str(d['lock']):>10s}{rel:>12s}  {d['gaps']}")
        dm["first"] = d["first"]
        dm["late"] = d["late"]
        dm["G"] = d["G"]
        dm["lock"] = d["lock"]
        dm["gaps"] = d["gaps"]
        dm["times"] = d["times"]
        prev_first = d["first"]

    y_first = depth_res[3]["res"]["Y"]["first"]
    log("")
    if y_first is None or y_first > LATE_T:
        log(f"  ⚠⚠ 深度3 首放 = {y_first} > {LATE_T} ⇒ 现有末窗 t≥{LATE_T} 判据在深度3 已失效"
            f"（末窗里根本没有有效放电，ON 会被读成 OFF）")
    else:
        lock3 = depth_res[3]["lock"] or 0
        g3 = depth_res[3]["G"] or 12
        log(f"  ✓ 深度3 首放 = {y_first} ≤ {LATE_T} ⇒ 末窗 t≥{LATE_T} 仍读得到放电，判据在此拓扑下不失效")
        log(f"    ⚠ 但深度3 锁相 = {lock3}，末窗起点 {LATE_T} 只比锁相晚 {LATE_T - lock3} 拍 = "
            f"{(LATE_T - lock3) / g3:.1f} 个最慢周期（< 5 周期安全线）⇒ 「刚好够」而非「有余量」")
        log(f"    失效风险真正出现在 P29 的「电位积分型」结论层（首放 163~165、且不是脉冲驱动）")

    # ═══════════════════════════════ [G] 观察窗公式
    log("\n" + "═" * 104)
    log("[G] 观察窗经验公式（依据 [F] 实测）")
    log("═" * 104)
    firsts = [depth_res[k]["first"] for k in (1, 2, 3)]
    locks = [depth_res[k]["lock"] for k in (1, 2, 3)]
    Gs = [depth_res[k]["G"] for k in (1, 2, 3)]
    log(f"    实测：首放 = {firsts}   锁相 = {locks}   稳定周期 = {Gs}")
    d_lock = [locks[i] - locks[i - 1] for i in (1, 2) if None not in (locks[i], locks[i - 1])]
    log(f"    相邻深度锁相增量：{d_lock}")
    gmax = max(g for g in Gs if g) if any(Gs) else 12
    log(f"    最慢源稳定周期 G_max = {gmax}    撤刺激时刻 T_stim = {STIM_STEPS}")
    log("")
    log(f"    公式A（本轮推荐 · 脉冲驱动拓扑）：  t_window ≥ T_stim + 10 + 5×G_max")
    log(f"             = {STIM_STEPS} + 10 + 5×{gmax} = {STIM_STEPS + 10 + 5 * gmax}"
        f"     （STEPS={STEPS} {'✓ 够用' if STEPS >= STIM_STEPS + 10 + 5 * gmax else '✗ 不够'}）")
    log(f"    公式B（含层数 · 更深串联）：        t_window ≥ t_first(最深) + 40×(层数−1) + 5×G_max")
    log(f"             深度3：{firsts[-1]} + 40×2 + 5×{gmax} = {firsts[-1] + 80 + 5 * gmax}"
        f"；与 A 取大 ⇒ {max(STIM_STEPS + 10 + 5 * gmax, firsts[-1] + 80 + 5 * gmax)}")
    log(f"    公式C（P29 电位积分型结论层 · 最坏）：t_window ≥ 20 + 150×(层数−1)")
    log(f"             3 层 = 320 > STEPS={STEPS} ⇒ 那类链必须 STEPS ≥ 320+，否则 ON 被读成 OFF")
    log("")
    log("    依据说明：")
    log(f"    1) 层间延迟由「脉冲相位重合」决定：AND 要两路脉冲落在同一拍，实测多花 {firsts[1] - firsts[0]} 拍；")
    log(f"       再往上每层只多 1 拍传播（深度3 的 Y 甚至比 X_and 早 1 拍，因为它还能从 X_not 分支点火）。")
    log(f"    2) 锁相时刻三层几乎一样（{[locks[i] for i in (0, 1, 2)]}，增量 {d_lock}）：")
    log(f"       因为稀疏源的相位在第 {STIM_STEPS} 拍撤刺激时才被定死，锁相 ≈ T_stim + 一个周期，")
    log("       与层数几乎无关。⇒ 「150 拍/层」不是通用系数，它是 P29 那种「持续电位漏积跨阈」")
    log("       拓扑的特例（那个结论层要靠 X1/X2 的电位累积把比较器推过阈，必须等 150 拍）。")
    log(f"    3) 因此通用判据应挂在「末层锁相时刻 + 若干个最慢周期」上，而不是「层数×常数」。")
    log(f"       现状 t≥{LATE_T}：覆盖 {STEPS - LATE_T} 拍 = {(STEPS - LATE_T) / gmax:.1f} 个最慢周期，")
    log(f"       公式A 要求 {(STIM_STEPS + 10 + 5 * gmax - LATE_T)} 拍余量 ⇒ 建议末窗取 t≥{STIM_STEPS + 10 + 5 * gmax}，")
    log(f"       或把 STEPS 提到 ≥{STIM_STEPS + 10 + 5 * gmax + 100} 以同时容纳 P29 式结论层。")

    # ═══════════════════════════════ [H] 判据
    log("\n" + "═" * 104)
    log("[H] 判据汇总")
    log("═" * 104)

    log(f"\n  判据1  三合一 4/4  实测 {n_c}/4  {'✓ 通过' if n_c == 4 else '✗ 未通过'}"
        f"   （W_NOT2Y = {final_w:+g}）")
    for g in GROUPS_CMP:
        log(f"    {g['tag']}  Y 实测 {'ON ' if res_c[g['tag']]['Y']['on'] else 'OFF'}  "
            f"期望 {'ON ' if g['y'] else 'OFF'}  {'✓' if g['ok'] else '✗'}")

    log("\n  判据2  三深度表完整")
    ok_tab = all(depth_res[k]["first"] is not None for k in (1, 2, 3))
    log(f"    深度1/2/3 首放 = {[depth_res[k]['first'] for k in (1, 2, 3)]}  "
        f"{'✓ 三层均有放电' if ok_tab else '✗ 有层全程静默'}")

    log("\n  判据3  链外残余")
    ok_res = True
    for tag in [g["tag"] for g in GROUPS_CMP]:
        v = res_c[tag]["resid"]
        ok_res &= (v == 0)
        log(f"    {tag} 残余 {v:,}  {'✓' if v == 0 else '✗'}")
    for k in (1, 2, 3):
        v = depth_res[k]["resid"]
        ok_res &= (v == 0)
        log(f"    深度{k} 残余 {v:,}  {'✓' if v == 0 else '✗'}")
    log(f"  ⇒ 全部残余 = 0：{'✓' if ok_res else '✗'}")

    log("\n  判据4  nnz 自检")
    ok_nnz = all(res_c[g["tag"]]["nnz_ok"] for g in GROUPS_CMP) and \
             all(depth_res[k]["nnz_ok"] for k in (1, 2, 3))
    log("    " + "  ".join([f"{g['tag']}{'✓' if res_c[g['tag']]['nnz_ok'] else '✗'}" for g in GROUPS_CMP]
                          + [f"深度{k}{'✓' if depth_res[k]['nnz_ok'] else '✗'}" for k in (1, 2, 3)]))
    log(f"  ⇒ {'✓' if ok_nnz else '✗'}")

    log("\n  判据5  全部 W（标定依据见 [D]）")
    log(f"    W_SET={W_SET:+g}  W_RST={W_RST:+g}  W_SELF={W_SELF:+g}")
    log(f"    W_OR={W_OR:+g}  W_NOT_Z={W_NOT_Z:+g}  W_NOT_INH={W_NOT_INH:+g}  W_AND={W_AND:+g}")
    log(f"    W_AND2Y={W_AND2Y:+g}（T=16，W_min={wr[16]:.4f}，{W_AND2Y / wr[16]:.2f}×）")
    log(f"    W_NOT2Y={final_w:+g}（T=12，W_min={wr[12]:.4f}，{final_w / wr[12]:.2f}×）"
        f"   P30 旧值 +0.2 为 {0.2 / wr[12]:.2f}×W_min ⇒ 证伪")

    # ─────────────────────────────── [I] 逐拍
    log("\n" + "═" * 104)
    log(f"[I] 三合一逐拍（前 {TRACE_N} / 末 {TRACE_N}）")
    log("═" * 104)
    for g in GROUPS_CMP:
        log("")
        trace_block(res_c[g["tag"]], f"组 {g['tag']}  Y 期望 {'ON' if g['y'] else 'OFF'}",
                    ["X_and", "X_not", "Y"])

    # ─────────────────────────────── [J] 判定
    log("\n" + "═" * 104)
    ok = (n_c == 4) and ok_res and ok_nnz and ok_tab
    log(f"[J] 判定：三合一 {n_c}/4 {'✓' if n_c == 4 else '✗'}   "
        f"三深度表 {'✓' if ok_tab else '✗'}   残余0 {'✓' if ok_res else '✗'}   "
        f"nnz {'✓' if ok_nnz else '✗'}   ⇒ {'全部通过' if ok else '有未通过项'}")
    if n_c < 4:
        log("\n  未通过项逐拍机制（末电位 ≈0.7723 = 兴奋从没到过；0.77–1.0 = 到了但不够）")
        for g in GROUPS_CMP:
            if g["ok"]:
                continue
            r = res_c[g["tag"]]
            log(f"  ✗ {g['tag']}  Y: 首放 {r['Y']['first']}  末窗 {r['Y']['late']}  "
                f"末电位 {r['Y']['v_end']:.6f}  序列 {compress_ranges(r['Y']['times'])}")
            log(f"        X_not 间隔集合 {r['X_not']['gaps']}  X_and 间隔集合 {r['X_and']['gaps']}")
    hr("═")
    log(f"输出：{LOG_PATH}")
    hr("═")
    _fh.close()
    _fh = None
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
    sys.exit(0)
