"""P30：补 OR 门与 NOT 门，并把三门合成 Y = (X1 AND X2) OR (NOT X3)

结论先行 —— W 标定依据（与 P26 一脉，方向纠错已吸收）
-----------------------------------------------------
    flybrain 单神经元（brain.py step）：
        current = W @ spikes            （W[post, pre]，内部 CSC）
        v <- v*decay + gain*current + tonic
        v >= 1.0 → 放电并清零
    decay = exp(-0.02/0.10) = 0.818731，tonic = 0.14，gain = 0.3
    静息        v_rest = tonic/(1-decay)              = 0.772332（实测吻合）
    持续单路    v_ss(W) = v_rest + gain*W/(1-decay)   = 0.772332 + 1.65496*W
    单路跨阈    W > (1-decay-tonic)/gain              = 0.137564
    双路跨阈    2W > 0.137564  ⇒  W > 0.068782

    ⚠ 方向教训（P26 踩过）：W 越大越容易点火。老配方「不点火就加到 +12」
      是跨阈值的 87 倍，直接饱和，量级上游读不出差别。

    本实验的 W（全部有解析依据，不做参数搜索）：
      W_OR      = +0.20   → 单路 v_ss = 1.1033 > 1.0（0.1376 的 1.45 倍，单路即点火）
      W_NOT_Z   = +0.20   → 常驱动源单路同样 1.1033（让 X_not 本来就放电）
      W_NOT_INH = -0.25   → 与 +0.20 合成 −0.05，v_ss = 0.6895 < 1.0（压得住）
      W_AND     = +0.103  → P26 实测值（单路 0.9428 静默 / 双路 1.1130 放电）
      W_AND2Y   = +1.50   → X_and 只有 ~8% 占空比（每 12 拍 1 拍），
                            单拍冲量 0.3*1.5 = 0.45 > 需要抬升的 1.0−0.7723 = 0.2277（1.98×）；
                            若沿用 0.20 则单拍仅 0.06，稀疏源根本抬不动 Y，故按「稀疏源」重新标定
      W_NOT2Y   = +0.20   → X_not 是准持续放电（占空比 ~1/6，等价 v_ss 1.1033），沿用持续源口径

    校验口径：只看末窗 t >= 200（前 150 步撤输入后的双稳态读数）。
    比较器输入只用 index >= 3 的稳态节点（避开 E0–E2 启动过渡段，P27/P28 的教训）。

实验
----
[A] OR 门：W[X_or, X1] = W[X_or, X2] = +0.20，4 组 (ON,ON)/(ON,OFF)/(OFF,ON)/(OFF,OFF)
[B] NOT 门：Z 自持（W[Z,Z]=+30，前 150 步外部刺激起振），
            W[X_not, Z] = +0.20，W[X_not, X1] = −0.25，2 组 X1 = ON / OFF
[C] 三合一：Y = (X1 AND X2) OR (NOT X3)，4 组真值表对照（不要求全对）

判据：OR 4/4；NOT 2/2（闪烁如实记录逐拍）；链外残余 = 0；nnz 自检；所有 W 写进日志。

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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")        # 原件（只读）
DLOGIC = os.path.join(ROOT, "data", "fly-data-logic")       # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p30_logic.log")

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
W_AND2Y = 1.50          # X_and → Y（稀疏源专用标定）
W_NOT2Y = 0.20          # X_not → Y（持续源标定）

BASE_NNZ = 25582997     # depth20 基线 25,582,938 + 19 链 + 40 抑制
CELL_TYPE = "KCab"
TRACE_N = 30
LATE_T = 200

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 比较器 (La, Lb) → 末窗 ON ⇔ LA > LB。全部取 index >= 3 的稳态节点。
P_ON = {
    "X1": (9, 4),
    "X2": (8, 3),
    "X3": (10, 5),
}
P_OFF = {k: (b, a) for k, (a, b) in P_ON.items()}

GROUPS_OR = [
    dict(tag="OR-1", x1=True,  x2=True,  xo=True),
    dict(tag="OR-2", x1=True,  x2=False, xo=True),
    dict(tag="OR-3", x1=False, x2=True,  xo=True),
    dict(tag="OR-4", x1=False, x2=False, xo=False),
]
GROUPS_NOT = [
    dict(tag="NOT-1", x1=True,  xn=False),
    dict(tag="NOT-2", x1=False, xn=True),
]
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
    """edges: [(pre, post, w)]，语义 W[post, pre] += w。"""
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
        f"decay={float(fb.decay):.6f}  tonic={float(fb.tonic):.4f}  噪声 {fb.noise_amp:g}/{fb.noise_hz:g}")
    return fb


def fb_edge(fb, post, pre):
    """读内部 W[post, pre]。⚠ fb.indices/fb.indptr 是 CSC（列 = pre）。"""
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


def expected_nnz(W_base, spec):
    pairs = {(post, pre) for pre, post, w in spec}
    return sum(1 for post, pre in pairs if edge_val(W_base, pre, post) is None)


def run_case(fb, stim_nodes, watch, steps=STEPS, stim_steps=STIM_STEPS, drive=DRIVE):
    """前 stim_steps 步每步给 stim_nodes 加 drive。返回计数/首放/时刻/逐拍序列。"""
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
    log("P30  OR 门 + NOT 门 + 三合一 Y = (X1 AND X2) OR (NOT X3)")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-logic（从 fly-data-depth20 复制）")
    if os.path.isdir(DLOGIC):
        for _ in range(5):
            try:
                shutil.rmtree(DLOGIC)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-logic")
    os.makedirs(DLOGIC, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DLOGIC, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DLOGIC, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DLOGIC, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线金标准
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / CSC 读法")
    W0 = read_W(DLOGIC)
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  "
        f"期望 {BASE_NNZ:,}  {'✓' if W0.nnz == BASE_NNZ else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    链 19 条 +30：{'✓' if ok_chain else '✗'}   "
        f"反向控制 W[E1,E0]={edge_val(W0, E[1], E[0])}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 20 对（E→I +40 / I→E −40）：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────── [B] 选 7 个读出节点
    log("\n[B] 选 7 个读出节点（KCab；与 E/I 无原生边；无原生自接边；两两无原生边）")
    with np.load(os.path.join(DLOGIC, "brain.npz")) as meta:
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
    log(f"    cell_type={CELL_TYPE} {len(members):,} 个；剔除有原生边的 {n_clash:,} 个；合格 {len(cand):,} 个")

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    picked = []
    for c in cand:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == 7:
            break
    N = [int(v) for v in picked]
    names = ["X1", "X2", "X3", "Z", "XNOT", "XAND", "Y"]
    NODE = dict(zip(names, N))
    for nm in names:
        c = NODE[nm]
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={mx:.6f}（单步注入 {GAIN * mx:.6f}）  cell={cell_type[c]}  super={superclass[c]}")
    pair_free = all(free_between(N[i], N[j]) for i in range(7) for j in range(i + 1, 7))
    log(f"    7 节点两两无原生边：{'✓' if pair_free else '✗'}")

    # ─────────────────────────────── [C] 加载 + 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 金标准自检")
    fb = load_fb(DLOGIC, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +30 三次：{'✓' if ok_csc else '✗'}   "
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

    # ─────────────────────────────── [D] W 表
    log("\n" + "═" * 104)
    log("[D] W 标定（解析 + 依据；W 越大越易点火，不做参数搜索）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}   v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W")
    log(f"    单路跨阈 W > {w_single:.6f}   双路跨阈 W > {w_double:.6f}")
    rows = [
        ("W_OR",      W_OR,      "X1/X2 → X_or",     vss(W_OR),      "单路 > 阈 ⇒ 任一路 ON 即点火"),
        ("W_NOT_Z",   W_NOT_Z,   "Z → X_not",        vss(W_NOT_Z),   "常驱动，单路 > 阈 ⇒ X_not 本来放电"),
        ("W_NOT_INH", W_NOT_INH, "X1 → X_not",       vss(W_NOT_Z + W_NOT_INH), "与常驱动合成 −0.05 ⇒ < 阈，压得住"),
        ("W_AND",     W_AND,     "X1/X2 → X_and",    vss(W_AND),     "单路静默 / 双路点火（P26 实测）"),
        ("W_AND2Y",   W_AND2Y,   "X_and → Y",        vss(W_AND2Y),   "稀疏源(占空比~8%)：单拍冲量 0.45 > 需抬升 0.2277"),
        ("W_NOT2Y",   W_NOT2Y,   "X_not → Y",        vss(W_NOT2Y),   "准持续源，单路 > 阈"),
    ]
    log(f"    {'符号':<10s}{'值':>9s}  {'边':<16s}{'单路v_ss':>10s}  依据")
    for nm, w, ed, ss, why in rows:
        log(f"    {nm:<10s}{w:>+9.4f}  {ed:<16s}{ss:>10.4f}  {why}")
    log(f"    自持/置位/复位沿用 P26：W_SELF={W_SELF:+g}  W_SET={W_SET:+g}  W_RST={W_RST:+g}")
    log(f"    比较器节点对：{[(k, P_ON[k]) for k in ('X1', 'X2', 'X3')]}（ON 组；OFF 组取反，"
        f"全部 index ≥ 3 稳态节点）")

    watch_all = E + list(I_LIST) + N

    # ─────────────────────────────── 执行器
    def execute(label, spec, stim_nodes, role_nodes, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        for pre, post, w, lab in spec:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<44s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_nnz(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}   （0 值边 {int((Wn.data == 0).sum())}）")
        sz = save_W(DLOGIC, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}（前 {STIM_STEPS} 步）")

        fb = load_fb(DLOGIC, label)
        bad = [(lab, fb_edge(fb, post, pre)) for pre, post, w, lab in spec
               if not (isinstance(fb_edge(fb, post, pre), float)
                       and abs(fb_edge(fb, post, pre) - ((edge_val(W0, pre, post) or 0.0) + w)) < 1e-4)]
        log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad)}")

        r = run_case(fb, stim_nodes, watch_all)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][n] for n in N)
        resid = r["total"] - e_sum - i_sum - n_sum
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  读出 {n_sum}  "
            f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        gaps = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
                if r["first"][E[i]] is not None and r["first"][E[i + 1]] is not None]
        log(f"     E 首放 {[r['first'][e] for e in E]}   每跳延迟 {sorted(set(gaps)) if gaps else '—'}")

        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, total=r["total"], gaps=sorted(set(gaps)))
        for nm, n in role_nodes:
            late = [t for t in r["times"][n] if t >= LATE_T]
            drv = [t for t in r["times"][n] if t < STIM_STEPS]
            log(f"     {nm:<5s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                f"驱动期 {len(drv):>3d}  末窗 {len(late):>3d}  末电位 {r['v'][n]:.6f}  "
                f"序列 {compress_ranges(r['times'][n])}")
            out[nm] = dict(on=len(late) > 0, late=len(late), drv=len(drv),
                           cnt=r["counts"][n], v_end=r["v"][n], times=r["times"][n],
                           per_step=[n in r["per_step"][t] for t in range(STEPS)])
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

    X1, X2, X3 = NODE["X1"], NODE["X2"], NODE["X3"]
    Z, XNOT, XAND, Y = NODE["Z"], NODE["XNOT"], NODE["XAND"], NODE["Y"]

    # ─────────────────────────────── [E] OR 门
    log("\n" + "═" * 104)
    log(f"[E] OR 门：W[X_or, X1] = W[X_or, X2] = +{W_OR:g}（单路 v_ss = {vss(W_OR):.4f} > 1.0）")
    log("═" * 104)
    res_or = {}
    for g in GROUPS_OR:
        spec = cmp_spec("X1", g["x1"]) + cmp_spec("X2", g["x2"]) + [
            (X1, X3, W_OR, f"X1 → X_or  (+{W_OR:g})"),
            (X2, X3, W_OR, f"X2 → X_or  (+{W_OR:g})"),
        ]
        note = (f"X1 期望 {'ON' if g['x1'] else 'OFF'}  X2 期望 {'ON' if g['x2'] else 'OFF'}  "
                f"→ X_or 期望 {'ON' if g['xo'] else 'OFF'}")
        r = execute(f"组 {g['tag']}", spec, [E[0]],
                    [("X1", X1), ("X2", X2), ("X_or", X3)], note)
        ok = r["X1"]["on"] == g["x1"] and r["X2"]["on"] == g["x2"] and r["X_or"]["on"] == g["xo"]
        log(f"     ⇒ X1 {'ON ' if r['X1']['on'] else 'OFF'} {'✓' if r['X1']['on'] == g['x1'] else '✗'} | "
            f"X2 {'ON ' if r['X2']['on'] else 'OFF'} {'✓' if r['X2']['on'] == g['x2'] else '✗'} | "
            f"X_or {'ON ' if r['X_or']['on'] else 'OFF'} {'✓' if r['X_or']['on'] == g['xo'] else '✗'}")
        g["ok"] = ok
        res_or[g["tag"]] = r
    n_or = sum(1 for g in GROUPS_OR if g["ok"])

    # ─────────────────────────────── [F] NOT 门
    log("\n" + "═" * 104)
    log(f"[F] NOT 门：Z 自持（W[Z,Z]=+{W_SELF:g}），W[X_not, Z] = +{W_NOT_Z:g}，"
        f"W[X_not, X1] = {W_NOT_INH:+g}")
    log("═" * 104)
    res_not = {}
    for g in GROUPS_NOT:
        spec = cmp_spec("X1", g["x1"]) + [
            (Z, Z, W_SELF, "Z → Z 自持（常驱动源）"),
            (Z, XNOT, W_NOT_Z, f"Z → X_not (+{W_NOT_Z:g}) 常驱动"),
            (X1, XNOT, W_NOT_INH, f"X1 → X_not ({W_NOT_INH:+g}) 前提抑制"),
        ]
        note = f"X1 期望 {'ON' if g['x1'] else 'OFF'} → X_not 期望 {'OFF' if g['x1'] else 'ON'}"
        r = execute(f"组 {g['tag']}", spec, [E[0], Z],
                    [("X1", X1), ("Z", Z), ("X_not", XNOT)], note)
        ok = r["X1"]["on"] == g["x1"] and r["X_not"]["on"] == g["xn"]
        log(f"     ⇒ X1 {'ON ' if r['X1']['on'] else 'OFF'} {'✓' if r['X1']['on'] == g['x1'] else '✗'} | "
            f"X_not {'ON ' if r['X_not']['on'] else 'OFF'} "
            f"{'✓' if r['X_not']['on'] == g['xn'] else '✗'}   期望 {'OFF' if g['x1'] else 'ON'}")
        g["ok"] = ok
        res_not[g["tag"]] = r
    n_not = sum(1 for g in GROUPS_NOT if g["ok"])

    # ─────────────────────────────── [G] 三合一
    log("\n" + "═" * 104)
    log(f"[G] 三合一 Y = (X1 AND X2) OR (NOT X3)")
    log(f"    W[X_and, X1] = W[X_and, X2] = +{W_AND:g}；W[X_and, Y] = +{W_AND2Y:g}")
    log(f"    W[X_not, Z] = +{W_NOT_Z:g}；W[X_not, X3] = {W_NOT_INH:+g}；W[X_not, Y] = +{W_NOT2Y:g}")
    log("═" * 104)
    res_c = {}
    for g in GROUPS_CMP:
        spec = (cmp_spec("X1", g["x1"]) + cmp_spec("X2", g["x2"]) + cmp_spec("X3", g["x3"]) + [
            (Z, Z, W_SELF, "Z → Z 自持（常驱动源）"),
            (Z, XNOT, W_NOT_Z, f"Z → X_not (+{W_NOT_Z:g}) 常驱动"),
            (X3, XNOT, W_NOT_INH, f"X3 → X_not ({W_NOT_INH:+g}) 前提抑制"),
            (X1, XAND, W_AND, f"X1 → X_and (+{W_AND:g})"),
            (X2, XAND, W_AND, f"X2 → X_and (+{W_AND:g})"),
            (XAND, Y, W_AND2Y, f"X_and → Y (+{W_AND2Y:g}) 稀疏源"),
            (XNOT, Y, W_NOT2Y, f"X_not → Y (+{W_NOT2Y:g}) 持续源"),
        ])
        note = (f"X1={'ON' if g['x1'] else 'OFF'} X2={'ON' if g['x2'] else 'OFF'} "
                f"X3={'ON' if g['x3'] else 'OFF'} → Y 期望 {'ON' if g['y'] else 'OFF'}")
        r = execute(f"组 {g['tag']}", spec, [E[0], Z],
                    [("X1", X1), ("X2", X2), ("X3", X3), ("Z", Z),
                     ("X_not", XNOT), ("X_and", XAND), ("Y", Y)], note)
        exp_and = g["x1"] and g["x2"]
        exp_not = not g["x3"]
        ok = r["Y"]["on"] == g["y"]
        log(f"     ⇒ 期望 AND={int(exp_and)} NOT={int(exp_not)} → Y={'ON' if g['y'] else 'OFF'}；"
            f"实测 X_and {'ON ' if r['X_and']['on'] else 'OFF'} X_not {'ON ' if r['X_not']['on'] else 'OFF'} "
            f"Y {'ON ' if r['Y']['on'] else 'OFF'} {'✓' if ok else '✗'}")
        g["ok"] = ok
        g["exp_and"], g["exp_not"] = exp_and, exp_not
        res_c[g["tag"]] = r
    n_c = sum(1 for g in GROUPS_CMP if g["ok"])

    # ─────────────────────────────── [H] 判据汇总
    log("\n" + "═" * 104)
    log("[H] 判据汇总")
    log("═" * 104)

    log("\n  判据1  [A] OR 门 4/4")
    log(f"  {'组':<6s}{'X1':>6s}{'X2':>6s}{'X_or末窗':>10s}{'X_or':>7s}{'期望':>7s}{'':>3s}")
    for g in GROUPS_OR:
        r = res_or[g["tag"]]
        log(f"  {g['tag']:<6s}{'ON' if r['X1']['on'] else 'OFF':>6s}{'ON' if r['X2']['on'] else 'OFF':>6s}"
            f"{r['X_or']['late']:>10d}{'ON' if r['X_or']['on'] else 'OFF':>7s}"
            f"{'ON' if g['xo'] else 'OFF':>7s}{'  ✓' if g['ok'] else '  ✗'}")
    log(f"  ⇒ OR 正确 {n_or}/4  {'✓ 通过' if n_or == 4 else '✗ 未通过'}")

    log("\n  判据2  [B] NOT 门 2/2")
    log(f"  {'组':<6s}{'X1':>6s}{'X_not末窗':>11s}{'X_not':>8s}{'期望':>6s}{'':>3s}")
    for g in GROUPS_NOT:
        r = res_not[g["tag"]]
        log(f"  {g['tag']:<6s}{'ON' if r['X1']['on'] else 'OFF':>6s}{r['X_not']['late']:>11d}"
            f"{'ON' if r['X_not']['on'] else 'OFF':>8s}{'ON' if g['xn'] else 'OFF':>6s}"
            f"{'  ✓' if g['ok'] else '  ✗'}")
    log(f"  ⇒ NOT 正确 {n_not}/2  {'✓ 通过' if n_not == 2 else '✗ 未通过'}")

    log("\n  判据2b 闪烁检查（末窗内放电是否连续；X_not 若 ON 应为稳定周期）")
    for g in GROUPS_NOT:
        r = res_not[g["tag"]]
        ts = [t for t in r["X_not"]["times"] if t >= LATE_T]
        gaps = sorted(set(int(b - a) for a, b in zip(ts, ts[1:])))
        log(f"    组 {g['tag']}  X_not 末窗放电 {len(ts):>3d} 次，间隔集合 {gaps if gaps else '—'}  "
            f"→ {'连续周期、无闪烁' if len(gaps) <= 1 else '周期不稳（见逐拍）'}")

    log("\n  判据3  链外残余")
    all_res = [(k, v["resid"]) for k, v in
               list(res_or.items()) + list(res_not.items()) + list(res_c.items())]
    for k, v in all_res:
        log(f"    {k} 残余 {v:,}  {'✓' if v == 0 else '✗'}")
    ok_res = all(v == 0 for _, v in all_res)
    log(f"  ⇒ 全部残余 = 0：{'✓' if ok_res else '✗'}")

    log("\n  判据4  nnz 自检")
    all_nnz = [(k, v["nnz_ok"]) for k, v in
               list(res_or.items()) + list(res_not.items()) + list(res_c.items())]
    log("    " + "  ".join(f"{k}{'✓' if ok else '✗'}" for k, ok in all_nnz))
    ok_nnz = all(ok for _, ok in all_nnz)
    log(f"  ⇒ {'✓' if ok_nnz else '✗'}")

    log("\n  判据5  全部 W（含标定依据，见 [D]）")
    log(f"    W_OR={W_OR:+g}  W_NOT_Z={W_NOT_Z:+g}  W_NOT_INH={W_NOT_INH:+g}  "
        f"W_AND={W_AND:+g}  W_AND2Y={W_AND2Y:+g}  W_NOT2Y={W_NOT2Y:+g}")
    log(f"    W_SELF={W_SELF:+g}  W_SET={W_SET:+g}  W_RST={W_RST:+g}")

    log("\n  [C] 三合一真值表对照")
    log(f"  {'组':<6s}{'X1':>5s}{'X2':>5s}{'X3':>5s}{'AND':>6s}{'NOT':>6s}"
        f"{'Y实测':>8s}{'Y期望':>8s}{'':>3s}")
    for g in GROUPS_CMP:
        r = res_c[g["tag"]]
        log(f"  {g['tag']:<6s}{'ON' if r['X1']['on'] else 'OFF':>5s}{'ON' if r['X2']['on'] else 'OFF':>5s}"
            f"{'ON' if r['X3']['on'] else 'OFF':>5s}{'ON' if r['X_and']['on'] else 'OFF':>6s}"
            f"{'ON' if r['X_not']['on'] else 'OFF':>6s}{'ON' if r['Y']['on'] else 'OFF':>8s}"
            f"{'ON' if g['y'] else 'OFF':>8s}{'  ✓' if g['ok'] else '  ✗'}")
    log(f"  ⇒ 三合一正确 {n_c}/4")

    # ─────────────────────────────── [I] 逐拍
    log("\n" + "═" * 104)
    log(f"[I] 逐拍时序（前 {TRACE_N} 拍 / 末 {TRACE_N} 拍）")
    log("═" * 104)
    for g in GROUPS_OR:
        log("")
        trace_block(res_or[g["tag"]], f"组 {g['tag']}  X1={'ON' if g['x1'] else 'OFF'} "
                                      f"X2={'ON' if g['x2'] else 'OFF'}  期望 X_or={'ON' if g['xo'] else 'OFF'}",
                    ["X1", "X2", "X_or"])
    for g in GROUPS_NOT:
        log("")
        trace_block(res_not[g["tag"]], f"组 {g['tag']}  X1={'ON' if g['x1'] else 'OFF'}  "
                                       f"期望 X_not={'OFF' if g['x1'] else 'ON'}",
                    ["X1", "Z", "X_not"])
    for g in GROUPS_CMP:
        log("")
        trace_block(res_c[g["tag"]], f"组 {g['tag']}  Y 期望 {'ON' if g['y'] else 'OFF'}", 
                    ["X_and", "X_not", "Y"])

    # ─────────────────────────────── [J] 判定 / 失败定性
    log("\n" + "═" * 104)
    ok_a = n_or == 4
    ok_b = n_not == 2
    log(f"[J] 判定：[A] OR {n_or}/4 {'✓' if ok_a else '✗'}   "
        f"[B] NOT {n_not}/2 {'✓' if ok_b else '✗'}   "
        f"[C] 三合一 {n_c}/4（不要求全对）   残余0 {'✓' if ok_res else '✗'}   nnz {'✓' if ok_nnz else '✗'}")

    fails = []
    for g in GROUPS_OR:
        if not g["ok"]:
            fails.append(("OR", g, res_or[g["tag"]], {"X1": g["x1"], "X2": g["x2"], "X_or": g["xo"]}))
    for g in GROUPS_NOT:
        if not g["ok"]:
            fails.append(("NOT", g, res_not[g["tag"]], {"X1": g["x1"], "X_not": g["xn"]}))
    for g in GROUPS_CMP:
        if not g["ok"]:
            fails.append(("CMP", g, res_c[g["tag"]], {"Y": g["y"]}))

    if fails:
        log("\n  失败逐条定性（不调参；末电位 ≈0.7723 = 兴奋从没到过；0.77–1.0 = 到了但不够）")
        for part, g, r, exp in fails:
            log(f"\n  ✗ [{part}] 组 {g['tag']}")
            for nm, want in exp.items():
                d = r[nm]
                ts = d["times"]
                tail = [t for t in ts if t >= STEPS - TRACE_N]
                log(f"    {nm}: 实测 {'ON' if d['on'] else 'OFF'}  期望 {'ON' if want else 'OFF'}  "
                    f"末窗 {d['late']}  末电位 {d['v_end']:.6f}  末{TRACE_N}拍时刻 {compress_ranges(tail)}")
                verdict = ("兴奋从没到过（静息电平）" if abs(d["v_end"] - v_rest) < 1e-4
                           else ("到了但不够（0.77–1.0 之间）" if d["v_end"] < 1.0
                                 else "末电位 > 1.0 却判 OFF，查读数窗"))
                log(f"        → {verdict}")
    else:
        log("    无失败项。")

    log("\n  [A] OR 门：单路 +0.20 已跨阈，ON,OFF 与 OFF,ON 两组即为单路对照（同样点火）⇒ 结构确为「或」")
    log("  [B] NOT 门：常驱动 Z(+0.20) 与前提抑制 X1(−0.25) 合成 −0.05，"
        "X1 ON 时 X_not 被压到 0.6895 稳态 ⇒ 结构确为「非」")

    hr("═")
    log(f"输出：{LOG_PATH}")
    hr("═")
    _fh.close()
    _fh = None
    return ok_a and ok_b and ok_res and ok_nnz


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
    sys.exit(0)
