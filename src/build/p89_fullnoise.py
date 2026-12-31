"""P89：完整流水线（P88 版）的噪声边界 —— 只加噪声档，其余一律不动

本轮唯一变量 = 噪声档 amp ∈ {0, 0.05, 0.1}
    fb.noise_amp = amp；fb.noise_hz = 1.2 ⇒ p = 1.2×0.020 = 0.024/拍/神经元
    单发恰加 +amp（P39/P50/P57 已确认：amp=0.05 档单发推量 0.05，amp=0.1 档单发即 0.1）
    reset(seed=11) 固定噪声流；amp=0 是回归门（P88 原判据必须全过）

目标：找最脆的一环 —— W=0.65 下树内【单腿峰 0.986787，距阈仅 0.0132】
  0.0132 ≪ 0.05 ⇒ 预测 amp=0.05 档就破，且先破在【树内第 4 级 L4_1 的单腿】，
  再经 L4_1 → F_2/F_3 传到诊断层（诊断层自己的稀疏腿 0.56 余量 0.0462 也在 0.05 档内）。

硬约束：只写 src/build/p89_fullnoise.py、results/p89_stdout.txt、
        新建 data/fly-data-fullchain3/；不碰其他 data 目录、不改 docs、不 commit。
        **不许调参救**：若 0.05 档就破，如实报「单腿余量 0.0132 是深度 4 的代价」。

────────────────── 以下为 P88 原文（结构、权重、判据全部沿用） ──────────────────

P88：完整推理流水线 v2 —— 修正 P87 的两个混杂因素，分两步验

P87 的两个混杂因素
-------------------------------------------------------------------
① 选点不严格：诊断层 6 个新节点只对「E/I 链」做了零边过滤，没有对「31 个树内节点」
   和「彼此」做零边；且零边断言把【设计边】也数成违反（836/840 的 4 条正是
   E19→P2 / E18→P2 / E17→P3 / E16→P3 四条设计边，不是原生污染）。
   ⇒ 本次：原生零边在 W0（接线前）上度量，范围扩大到 E(20) + I(20) + 树(31) + 彼此(5) + 自接，
      合计 918 条（诊断层）+ 600 条（树 L 层 vs E）= 1518 条，要求【真 0 违反】。
② 一步验完：P1（G=16、duty 0.05）与诊断层同时上线，F 层全灭时分不清是诊断层本身坏
   还是 P1 的锅。⇒ 本次 Step A 先【不接 P1、也不接树】，只验 P2/P3 + F_all 两级；
   A 3/3 过了才上 Step B（P1 接上）。

Step B 的定量修复（解析重算一次，不扫参）
-------------------------------------------------------------------
P87 的混合腿两根都是 0.56：连续腿（P2/P3，duty-100）单独就能把 F 推过阈
   v_ss(0.56) = v_rest + g*0.56/(1-d) = 0.7723 + 0.9267 = 1.6990 > 1
⇒ 混合腿 AND 退化成 OR ⇒ T2（P1 假）仍读「无阻塞」、T3/T4 读「矛盾」。
正确口径（[D0] 解析给出，与 P87 自己的窗口推导一致：那里连续腿就是按 0.103 算的 v_c）：
   连续腿 w_c < w_single = (1-d-tonic)/g = 0.1377       ← 单腿静默
   稀疏腿 w_s < (1-v_rest)/g = 0.7589                   ← 单腿静默
   双腿点火：v_ss(w_c) + g*w_s >= 1 ⇒ w_s >= (1-v_c*S16)/g = 0.3193
   ⇒ 稀疏腿取 0.56（在 [0.3193, 0.7589) 内），连续腿取 0.103（= 一级 AND 口径，< 0.1377）
   ⇒ 三组条件同时成立，AND 才是 AND。

硬约束：只写 src/build/p88_fullchain2.py、results/p88_stdout.txt、
       新建 data/fly-data-fullchain2/；不碰其他 data 目录、不改 docs、不 commit。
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")            # 原件（只读）
DF = os.path.join(ROOT, "data", "fly-data-fullchain3")          # 本次新建（P89）

AMPS = [0.0, 0.05, 0.1]     # 三档（0 是回归门）
NOISE_HZ = 1.2              # p = 1.2×0.020 = 0.024/拍/神经元；单发恰加 +amp
SEED = 11                   # reset(seed) 固定噪声流
AMP = [0.0]                 # 当前档（execute 读它）

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220               # 观察窗 t>=220（STEPS=320）
TRACE_N = 30

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0               # 比较器置位
W_RST = -60.0              # 比较器复位
W_SELF = 30.0              # 比较器自持
W_AND = 0.103              # 双【连续】腿（一级 AND / F_1 / 混合腿里的连续腿）
W_SPARSE2 = 0.65           # 双【稀疏】腿（二级以上 AND，P85 已验证 31/31）
W_MIX = 0.56               # 混合腿里的【稀疏】腿（P1 / F_3）

BASE_NNZ = 25582997
CELL_TYPE = "T2a"
# 池扩展顺序（T2a 凑不齐时按 P65 做法扩；都凑不齐再退到「任一非 sensory 神经元」）
POOL_ORDER = ["T2a", "T5a", "T3", "pDm8", "KCab"]

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

D = 4
GLOBAL_NAMES = ([f"C{i}" for i in range(1, 17)]
                + [f"L1_{j}" for j in range(1, 9)]
                + [f"L2_{j}" for j in range(1, 5)]
                + [f"L3_{j}" for j in range(1, 3)]
                + ["L4_1"])
assert len(GLOBAL_NAMES) == 31

DIAG_NAMES = ["P2", "P3", "F_1", "F_2", "F_3", "FA"]
ALL_NAMES = GLOBAL_NAMES + DIAG_NAMES
PICK_N = len(ALL_NAMES)
assert PICK_N == 37

POS4 = (19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3)
assert len(POS4) == 2 ** D + 1
assert min(POS4) >= 3

# P2 = (a1>a2)：set=E19（晚）、rst=E18（早）；P3 = (a3>a4)：set=E17（晚）、rst=E16（早）
P2_SET, P2_RST = 19, 18
P3_SET, P3_RST = 17, 16
DESIGNED = [(E[P2_SET], "P2"), (E[P2_RST], "P2"), (E[P3_SET], "P3"), (E[P3_RST], "P3")]


def _swap(pos, i, j):
    p = list(pos)
    p[i], p[j] = p[j], p[i]
    return tuple(p)


BRK_LOW = _swap(POS4, 0, 1)


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)


def hr(ch="=", n=110):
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
def edge_val(W, pre, post):
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None
    return float(W.data[s + int(hit[0])])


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
def bits(per_step, node, lo, hi):
    return "".join("█" if node in per_step[i] else "·" for i in range(lo, hi))


def gaps_of(ts):
    return [b - a for a, b in zip(ts, ts[1:])]


def lock_info(ts):
    g = gaps_of(ts)
    if not g:
        return dict(G=None, lock=None, stable_n=0, gaps=[], med=None)
    G = g[-1]
    j = len(g) - 1
    while j >= 0 and g[j] == G:
        j -= 1
    start = j + 1
    return dict(G=int(G), lock=int(ts[start]), stable_n=len(g) - start,
                gaps=sorted(set(g)), med=float(np.median(g)))


def dedupe_spec(spec):
    acc, order = {}, []
    for pre, post, w, lab in spec:
        k = (post, pre)
        if k in acc:
            acc[k][0] += w
            acc[k][1].append(lab)
        else:
            acc[k] = [w, [lab]]
        if k not in order:
            order.append(k)
    out, merged = [], []
    for k in order:
        post, pre = k
        w, labs = acc[k]
        if len(labs) > 1:
            merged.append((pre, post, float(w), labs))
        out.append((pre, post, float(w), " + ".join(labs)))
    return out, merged


def expected_new(W_base, edges):
    pairs = {(post, pre) for pre, post, w in edges}
    return sum(1 for post, pre in pairs if edge_val(W_base, pre, post) is None)


def run_case(fb, stim_nodes, watch, steps=STEPS, stim_steps=STIM_STEPS, drive=DRIVE,
             amp=None):
    """amp=None ⇒ 用外部 AMP[0]；噪声档在 reset 之前设好（reset 固定噪声流）。"""
    a = AMP[0] if amp is None else float(amp)
    fb.gain = float(GAIN)
    fb.noise_amp = float(a)
    fb.noise_hz = float(NOISE_HZ) if a > 0 else 0.0
    fb.reset(seed=SEED)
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
                per_step=per_step, v=v, secs=time.time() - t0, amp=a)


def onoff(x):
    return "ON " if x else "OFF"


# ────────────────────────────────────────────────────────── 结构（一般式）
def levels_of(Dx):
    out = []
    for k in range(1, Dx + 1):
        for j in range(1, 2 ** (Dx - k) + 1):
            out.append((k, j, f"L{k}_{j}"))
    return out


def names_of(Dx):
    return [f"C{i}" for i in range(1, 2 ** Dx + 1)] + [nm for _, _, nm in levels_of(Dx)]


def kids_of(k, j):
    if k == 1:
        return [f"C{2 * j - 1}", f"C{2 * j}"]
    return [f"L{k - 1}_{2 * j - 1}", f"L{k - 1}_{2 * j}"]


def span_of(pos, k, j):
    return pos[(j - 1) * 2 ** k], pos[j * 2 ** k]


def expect_states(pos, Dx):
    st = {}
    for i in range(1, len(pos)):
        st[f"C{i}"] = bool(pos[i - 1] > pos[i])
    for k, j, nm in levels_of(Dx):
        a, b = kids_of(k, j)
        st[nm] = bool(st[a] and st[b])
    return st


def tree_spec(pos, NODE, Dx):
    edges = []
    for i in range(1, len(pos)):
        nm = f"C{i}"
        edges.append((E[pos[i - 1]], NODE[nm], W_SET, f"E{pos[i - 1]} → {nm} 置位 {W_SET:+g}"))
        edges.append((E[pos[i]], NODE[nm], W_RST, f"E{pos[i]} → {nm} 复位 {W_RST:+g}"))
        edges.append((NODE[nm], NODE[nm], W_SELF, f"{nm} 自持 {W_SELF:+g}"))
    for k, j, nm in levels_of(Dx):
        w = W_AND if k == 1 else W_SPARSE2
        for kid in kids_of(k, j):
            edges.append((NODE[kid], NODE[nm], w,
                          f"{kid} → {nm} {w:g}（{'双连续' if k == 1 else '双稀疏'}腿）"))
    return edges


def comparators(NODE, p2_good, p3_good):
    """P2/P3 两个独立直接比较器（不进树）：set 用晚的那个、rst 用早的那个 ⇒ 锁存"""
    de = []
    if p2_good:
        de.append((E[P2_SET], NODE["P2"], W_SET, f"E{P2_SET} → P2 置位 {W_SET:+g}（a1>a2 正确序：置位晚于复位）"))
        de.append((E[P2_RST], NODE["P2"], W_RST, f"E{P2_RST} → P2 复位 {W_RST:+g}（正确序）"))
    else:
        de.append((E[P2_RST], NODE["P2"], W_SET, f"E{P2_RST} → P2 置位 {W_SET:+g}（★反序：置位早于复位 ⇒ 锁存失效）"))
        de.append((E[P2_SET], NODE["P2"], W_RST, f"E{P2_SET} → P2 复位 {W_RST:+g}（★反序）"))
    de.append((NODE["P2"], NODE["P2"], W_SELF, f"P2 自持 {W_SELF:+g}"))
    if p3_good:
        de.append((E[P3_SET], NODE["P3"], W_SET, f"E{P3_SET} → P3 置位 {W_SET:+g}（a3>a4 正确序）"))
        de.append((E[P3_RST], NODE["P3"], W_RST, f"E{P3_RST} → P3 复位 {W_RST:+g}（正确序）"))
    else:
        de.append((E[P3_RST], NODE["P3"], W_SET, f"E{P3_RST} → P3 置位 {W_SET:+g}（★反序：置位早于复位 ⇒ 锁存失效）"))
        de.append((E[P3_SET], NODE["P3"], W_RST, f"E{P3_SET} → P3 复位 {W_RST:+g}（★反序）"))
    de.append((NODE["P3"], NODE["P3"], W_SELF, f"P3 自持 {W_SELF:+g}"))
    return de


def spec_A(NODE, p2_good, p3_good):
    """Step A：只接 P2/P3 + 一个 AND（双连续 0.103）。不接树、不接 P1。"""
    de = comparators(NODE, p2_good, p3_good)
    de.append((NODE["P2"], NODE["FA"], W_AND, f"P2 → F_all {W_AND:g}（双连续腿）"))
    de.append((NODE["P3"], NODE["FA"], W_AND, f"P3 → F_all {W_AND:g}（双连续腿）"))
    return de


def spec_B(NODE, pos, p2_good):
    """Step B：树 + P2/P3 + F 层。混合腿 = 稀疏腿 0.56 + 连续腿 0.103（见 [D0]）"""
    de = tree_spec(pos, NODE, D) + comparators(NODE, p2_good, True)
    de.append((NODE["P2"], NODE["F_1"], W_AND, f"P2 → F_1 {W_AND:g}（双连续腿）"))
    de.append((NODE["P3"], NODE["F_1"], W_AND, f"P3 → F_1 {W_AND:g}（双连续腿）"))
    de.append((NODE["L4_1"], NODE["F_2"], W_MIX, f"P1(L4_1) → F_2 {W_MIX:g}（稀疏 G=16 腿）"))
    de.append((NODE["P3"], NODE["F_2"], W_AND, f"P3 → F_2 {W_AND:g}（连续腿，单腿静默）"))
    de.append((NODE["L4_1"], NODE["F_3"], W_MIX, f"P1(L4_1) → F_3 {W_MIX:g}（稀疏 G=16 腿）"))
    de.append((NODE["P2"], NODE["F_3"], W_AND, f"P2 → F_3 {W_AND:g}（连续腿，单腿静默）"))
    de.append((NODE["F_3"], NODE["FA"], W_MIX, f"F_3 → F_all {W_MIX:g}（稀疏腿）"))
    de.append((NODE["P3"], NODE["FA"], W_AND, f"P3 → F_all {W_AND:g}（连续腿，单腿静默）"))
    return de


def expect_A(p2_good, p3_good):
    return dict(P2=bool(p2_good), P3=bool(p3_good), FA=bool(p2_good and p3_good))


def expect_B(pos, p2_good):
    st = expect_states(pos, D)
    st["P2"] = bool(p2_good)
    st["P3"] = True
    st["F_1"] = st["P2"] and st["P3"]
    st["F_2"] = st["L4_1"] and st["P3"]
    st["F_3"] = st["L4_1"] and st["P2"]
    st["FA"] = st["F_3"] and st["P3"]
    return st


# ────────────────────────────────────────────────────────── 标量预测器
def sim_node(leg_trains, w_legs, d, tonic, gain, steps):
    sets = [set(int(x) for x in tr) for tr in leg_trains]
    v, fires = 0.0, []
    for t in range(steps):
        s = 0.0
        for w, ts in zip(w_legs, sets):
            if (t - 1) in ts:
                s += w
        v = v * d + tonic + gain * s
        if v >= 1.0 - 1e-12:
            fires.append(t)
            v = 0.0
    return fires


# ────────────────────────────────────────────────────────── 诊断规则
def diagnose_A(r):
    """Step A：只看 P2/P3 的实测态 + F_all（诊断层自证，不看期望）"""
    p2, p3, fa = r["P2"]["on"], r["P3"]["on"], r["FA"]["on"]
    if fa and p2 and p3:
        return "无阻塞", "F_all ON 且 P2/P3 都 ON ⇒ 两级 AND 成立"
    if fa and not (p2 and p3):
        return "矛盾", f"F_all ON 但 P2={onoff(p2)}/P3={onoff(p3)} ⇒ AND 漏电（单腿就能点火）"
    if p2 and not p3:
        return "P3", "F_all OFF 且 P2 ON、P3 OFF ⇒ 阻塞=P3"
    if p3 and not p2:
        return "P2", "F_all OFF 且 P3 ON、P2 OFF ⇒ 阻塞=P2"
    if not p2 and not p3:
        return "无单一解", "F_all OFF 且 P2/P3 双假 ⇒ 无单一解"
    return "矛盾", "组合不自洽"


def diagnose_B(r):
    on = {n: r[n]["on"] for n in ("F_1", "F_2", "F_3")}
    fa = r["FA"]["on"]
    mp = {"F_1": "P1", "F_2": "P2", "F_3": "P3"}
    if fa and all(on.values()):
        return "无阻塞", "F_all ON 且 F_1/F_2/F_3 全 ON ⇒ 三个前提都成立"
    if not fa and len([n for n in on if on[n]]) == 1:
        only = [n for n in on if on[n]][0]
        return mp[only], f"F_all OFF 且只有 {only} ON ⇒ 该 AND 的两条腿都真 ⇒ 阻塞={mp[only]}"
    if not fa and not any(on.values()):
        return "无单一解", "F_all OFF 且 F_1/F_2/F_3 全 OFF ⇒ ≥2 个前提同时假，单点定位不可能"
    return "矛盾", f"F_all={onoff(fa)} 与 F 层 {on} 组合不自洽"


CASES_A = [
    dict(tag="A1", p2=True, p3=True, block="无阻塞",
         act="P2 ON、P3 ON", role="F_all = P2∧P3 两级 AND ⇒ 应 ON（诊断层自证）"),
    dict(tag="A2", p2=False, p3=True, block="P2",
         act="P2 置位/复位反序", role="P2 OFF、P3 ON ⇒ F_all OFF ⇒ 阻塞=P2"),
    dict(tag="A3", p2=True, p3=False, block="P3",
         act="P3 置位/复位反序", role="P2 ON、P3 OFF ⇒ F_all OFF ⇒ 阻塞=P3"),
]

CASES_B = [
    dict(tag="B1", pos=POS4, p2=True, block="无阻塞", kind="baseline", base=None,
         act="—", role="三个前提全真 ⇒ F_1/F_2/F_3/F_all 全 ON，无阻塞"),
    dict(tag="B2", pos=BRK_LOW, p2=True, block="P1", kind="baseline", base=None,
         act="破最低级 C1（位置对调）", role="P1=L4_1 OFF，P2/P3 真 ⇒ 只 F_1 ON ⇒ 阻塞=P1"),
    dict(tag="B3", pos=POS4, p2=False, block="P2", kind="baseline", base=None,
         act="P2 置位/复位反序", role="P2 OFF，P1/P3 真 ⇒ 只 F_2 ON ⇒ 阻塞=P2"),
    dict(tag="B4", pos=BRK_LOW, p2=False, block="无单一解", kind="baseline", base=None,
         act="破 C1 + P2 反序（双假）", role="P1、P2 双假 ⇒ F 层全 OFF ⇒ 无单一解"),
    dict(tag="R1", pos=POS4, p2=True, block="无阻塞", kind="repair", base="B2",
         act="换位置：C1 的位置对换回 a1>a2 序", role="修复 P1 阻塞 ⇒ F_all 应自 OFF 翻 ON"),
    dict(tag="R2", pos=POS4, p2=True, block="无阻塞", kind="repair", base="B3",
         act="交换边：P2 换回 set=E19 / rst=E18", role="修复 P2 阻塞 ⇒ F_all 应自 OFF 翻 ON"),
    dict(tag="B5", pos=BRK_LOW, p2=True, block="P1", kind="negative", base="B4",
         act="双假只修 P2（P1 仍未修）", role="阴性：只修一个 ⇒ F_all 仍 OFF"),
]


# ────────────────────────────────────────────────────────── 主流程
def main():
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)

    hr("═")
    log("P89  完整流水线（P88）的噪声边界：amp ∈ {0, 0.05, 0.1} × B1–B4 + 每档空白")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("唯一变量 = 噪声档；结构 / 权重 / 比较器 / 混合腿 0.56+0.103 一律沿用 P88，不调参")
    log(f"噪声口径：noise_hz={NOISE_HZ:g} ⇒ p={NOISE_HZ * 0.020:.3f}/拍/神经元，单发 +amp；reset(seed={SEED})")
    log("预测（[D6] 先行）：W=0.65 下树内单腿峰 0.986787、距阈 0.0132 ≪ 0.05 ⇒ 0.05 档必破，"
        "先破在树 L4_1 单腿，再传到诊断层稀疏腿 0.56（余量 0.0462）")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-fullchain3（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DF):
        for _ in range(5):
            try:
                shutil.rmtree(DF)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-fullchain3")
    os.makedirs(DF, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DF, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DF, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DF, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DF)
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
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:g}）：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────── [B] 严格选点
    log(f"\n[B] 严格选 {PICK_N} 个读出节点（树 31 + 诊断层 6）")
    log(f"    树 31 个：{CELL_TYPE} 池，与 E/I 双向零边、无自接、两两双向零边、max|w_out|<0.130")
    log("    诊断层 6 个：在上面基础上再要求 —— 与【全部 31 个树内节点】双向零边、与【彼此】"
        "双向零边；")
    log("                 凑不齐就按 P65 做法扩池（" + " → ".join(POOL_ORDER) + " → 任一非 sensory）")
    with np.load(os.path.join(DF, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    wmax_out = {}

    def pool_of(ctype):
        if ctype == "*ANY*":
            members = np.arange(W0.shape[0])
        else:
            members = np.flatnonzero(cell_type == ctype)
        cand, n_clash, unsafe = [], 0, 0
        for c in members.tolist():
            if ctype == "*ANY*" and len(cand) >= 800:
                break
            if c in banned or "sensory" in str(superclass[c]):
                continue
            clash = any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                        for e in chain_nodes)
            if clash or edge_val(W0, c, c) is not None:
                n_clash += 1
                continue
            s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
            mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
            if mx < 0.130:
                wmax_out[c] = mx
                cand.append(c)
            else:
                unsafe += 1
        cand.sort(key=lambda c: (wmax_out[c], int(out_deg[c]), int(in_deg[c]), c))
        log(f"    {ctype:<6s} 成员 {len(members):,}；剔原生边 {n_clash:,}；合格 {len(cand):,}"
            f"（另 {unsafe} 个出权 ≥0.130 会推残余）")
        return cand

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    pools_seen = {}
    picked = []
    for ctype in POOL_ORDER + ["*ANY*"]:
        if len(picked) >= len(GLOBAL_NAMES):
            break
        if ctype not in pools_seen:
            pools_seen[ctype] = pool_of(ctype)
        pool = pools_seen[ctype]
        for c in pool:
            if len(picked) >= len(GLOBAL_NAMES):
                break
            if all(free_between(c, p) for p in picked):
                picked.append(c)
        log(f"      → 树已选 {len(picked)}/{len(GLOBAL_NAMES)}（当前池 {ctype}）")
    if len(picked) < len(GLOBAL_NAMES):
        log(f"    ✗ 树凑不齐 {len(GLOBAL_NAMES)} 个（得 {len(picked)}）——池诊断异常，终止")
        return False
    tree_picked = list(picked)

    # 诊断层：在树的基础上加严
    diag_picked = []
    for ctype in POOL_ORDER + ["*ANY*"]:
        if len(diag_picked) >= len(DIAG_NAMES):
            break
        if ctype not in pools_seen:
            pools_seen[ctype] = pool_of(ctype)
        for c in pools_seen[ctype]:
            if len(diag_picked) >= len(DIAG_NAMES):
                break
            if c in tree_picked or c in diag_picked:
                continue
            if not all(free_between(c, p) for p in tree_picked):
                continue
            if not all(free_between(c, p) for p in diag_picked):
                continue
            diag_picked.append(c)
        log(f"      → 诊断层已选 {len(diag_picked)}/{len(DIAG_NAMES)}（当前池 {ctype}）")
    if len(diag_picked) < len(DIAG_NAMES):
        log(f"    ✗ 诊断层凑不齐 {len(DIAG_NAMES)} 个（得 {len(diag_picked)}）——扩池后仍不足，终止")
        return False

    picked = tree_picked + diag_picked
    ACTIVE = names_of(D) + DIAG_NAMES
    NODE = {nm: int(v) for nm, v in zip(ACTIVE, picked)}
    log(f"    ⇒ 共 {len(picked)} 个：树 {len(tree_picked)} + 诊断层 {len(diag_picked)}"
        f"（触发扩池：{'否' if len(pools_seen) == 1 else '是，池序 ' + ','.join(pools_seen)}）")
    for nm in ACTIVE:
        c = NODE[nm]
        log(f"       {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}")

    # ─────────────────────────────── [C] 加载 / 静息 / 空白
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平 + 空白")
    fb = load_fb(DF, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank:,}  {'✓ 基线静默' if blank == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    log(f"        静息：解析 {v_rest:.6f}")
    del fb
    gc.collect()

    d = decay

    def vss(W):
        return v_rest + GAIN * W / (1 - decay)

    w_single = (1 - decay - tonic) / GAIN

    def n_fire(w_sum):
        ss = vss(w_sum)
        if ss <= 1.0:
            return None
        return int(np.ceil(np.log(1 - 1.0 / ss) / np.log(d) - 1e-9))

    # ═══════════════════════════════ [D] 先写推演，再跑
    log("\n" + "═" * 110)
    log("[D] 语义推演（跑之前先算清；权重只按解析式取，不扫参、不加新旋钮）")
    log("═" * 110)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:g}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W")
    log(f"    单腿静默线（连续腿稳态不得跨阈）：w < w_single = (1−d−tonic)/gain = {w_single:.6f}")

    # ═══════════════ [D0] ★ 混合腿权重窗口（含 P1 的腿）：三条约束一起解
    Tp = 16
    v_c = (tonic + GAIN * W_AND) / (1 - d)
    S16 = 1 - d ** Tp
    lo16 = (1 - v_c * S16) / GAIN
    hi_mix = (1 - v_rest) / GAIN
    log("\n    [D0] ★ 混合腿（一条稀疏 G=16 + 一条连续 duty-100）的权重窗口：三条约束一起解")
    log(f"        连续腿：P2/P3 是 duty-100 的比较器 ⇒ 它的贡献是【稳态】不是尖峰")
    log(f"          v_c = (tonic + gain*{W_AND:g})/(1−d) = {v_c:.6f}  ⇒ {v_c:.4f} < 1 ✓ 连续腿单腿不点亮")
    log(f"        条件 1（连续腿单腿静默）：w_c < w_single = {w_single:.4f}   ⇒ 0.103 {'✓' if W_AND < w_single else '✗'}")
    log(f"        条件 2（稀疏腿单腿静默）：v_rest + gain*w_s < 1 ⇒ w_s < {hi_mix:.4f}"
        f"   ⇒ {W_MIX:g} {'✓' if W_MIX < hi_mix else '✗'}")
    log(f"        条件 3（双腿必须点火）：v_c*(1−d^{Tp}) + gain*w_s ≥ 1 ⇒ w_s ≥ {lo16:.4f}"
        f"   ⇒ {W_MIX:g} {'✓' if W_MIX >= lo16 else '✗'}")
    for k in (0, 4, 8, 12, 16):
        log(f"          k={k:>2d}  v_k=v_c*(1−d^k)={v_c * (1 - d ** k):.6f}   +稀疏尖峰 = "
            f"{v_c * (1 - d ** k) + GAIN * W_MIX:.6f}")
    log(f"        ⇒ 稀疏腿窗口 [{lo16:.4f}, {hi_mix:.4f})；取 {W_MIX:g}"
        f"（离下界 +{W_MIX - lo16:.4f}、离上界 {W_MIX - hi_mix:+.4f}）")
    log(f"        ★ P87 的病根：混合腿【两根都取 0.56】⇒ 连续腿单独 v_ss(0.56) = {vss(W_MIX):.4f} ≫ 1")
    log(f"          ⇒ 单腿就能点亮 ⇒ 混合 AND 退化成 OR：")
    log(f"             v_ss(0.56)={vss(W_MIX):.4f} > 1，而 w_single={w_single:.4f}，0.56 是它的 "
        f"{W_MIX / w_single:.1f} 倍")
    log(f"          ⇒ B2（P1 假）只剩 P3 一条 0.56 腿也照样点火 ⇒ 读成「无阻塞」；")
    log(f"             B3/B4 的 F 层图案自相矛盾 ⇒ 「矛盾」。这与 P87 的实测（0/4、T2 无阻塞、T3/T4 矛盾）一致。")
    log(f"        ⇒ 本次修正：混合腿【稀疏腿 0.56 + 连续腿 0.103】，三条件同时成立，AND 才是 AND。")
    log(f"        F_1（P2∧P3 双连续）不受 P1 影响 ⇒ 沿用 {W_AND:g}：预测 v_ss={vss(2 * W_AND):.6f}"
        f" ⇒ G={n_fire(2 * W_AND)}、占空 {100 / n_fire(2 * W_AND):.1f}%")

    # ═══════════════ [D1] 结构 / 语义
    log("\n    [D1] 两段结构（Step A 只验第二段，Step B 两段一起）")
    log("        Step A（修正②：不接 P1、不接树）")
    log(f"                  P2 := (a1>a2) = (E{P2_SET}>E{P2_RST})，set=E{P2_SET}(晚)、rst=E{P2_RST}(早) ⇒ 锁存、duty-100")
    log(f"                  P3 := (a3>a4) = (E{P3_SET}>E{P3_RST})，set=E{P3_SET}(晚)、rst=E{P3_RST}(早) ⇒ 锁存、duty-100")
    log("                  F_all := P2 ∧ P3（双连续 0.103；v_ss 单腿 "
        f"{vss(W_AND):.4f} < 1、双腿 {vss(2 * W_AND):.4f} > 1）")
    log("                  ⇒ 这一步若也不过，说明诊断层本身有问题（选点/权重/接线），与 P1 无关。")
    log("        Step B（接上 P1 = L4_1）")
    log("                  树：17 位置 E19..E3 严格递减 ⇒ 16 比较器全锁存；L1 双连续 0.103；")
    log("                      L2/L3/L4 双稀疏 0.65 ⇒ 根 L4_1 ⟺ a1>a17（8 条相邻前提全真）")
    log("                  F_1=P2∧P3（双连续）；F_2=P1∧P3、F_3=P1∧P2（稀疏+连续）；")
    log("                  F_all=(P1∧P2)∧P3 = F_3∧P3（稀疏 F_3 + 连续 P3）")

    # ═══════════════ [D2] 预期
    log("\n    [D2] 预期（结构推算，跑前写死）")
    log("        Step A：")
    log(f"          {'组':<4s}{'P2':>6s}{'P3':>6s}{'F_all':>8s}{'预期阻塞':>10s}   动作")
    for c in CASES_A:
        x = expect_A(c["p2"], c["p3"])
        log(f"          {c['tag']:<4s}{onoff(x['P2']):>6s}{onoff(x['P3']):>6s}{onoff(x['FA']):>8s}"
            f"{c['block']:>10s}   {c['act']}")
    log("        Step B：")
    log(f"          {'组':<4s}{'P1':>4s}{'P2':>4s}{'P3':>4s}{'F_1':>6s}{'F_2':>6s}{'F_3':>6s}{'F_all':>7s}"
        f"{'预期阻塞':>10s}   角色")
    for c in CASES_B:
        x = expect_B(c["pos"], c["p2"])
        log(f"          {c['tag']:<4s}{onoff(x['L4_1']):>4s}{onoff(x['P2']):>4s}{onoff(x['P3']):>4s}"
            f"{onoff(x['F_1']):>6s}{onoff(x['F_2']):>6s}{onoff(x['F_3']):>6s}{onoff(x['FA']):>7s}"
            f"{c['block']:>10s}   {c['role']}")

    log("\n    [D3] 风险（如实预判）")
    log(f"        风险1：P2/P3 的锁存依赖 E{P2_RST}<E{P2_SET}、E{P3_RST}<E{P3_SET} 的链序相位（间隔 1 拍）。")
    log("               若两者同拍齐放 ⇒ 置位/复位同拍抵消 ⇒ 两个比较器全 OFF ⇒ Step A 直接崩。")
    log("               测法：[G] 打印 P2/P3 的首放/占空/G/锁相；占空 < 0.5 即判风险成立。")
    log(f"        风险2：P1 占空只有 0.05（末窗 100 拍约 5 次，间隔集 [16,20,32] 有抖动）⇒ 含 P1 的")
    log("               腿会把抖动原样继承（G 可能是 16/20/32 混合，末窗只有 3~5 次）。")
    log("               判 ON 一律用「末窗 > 0」，不用计数阈值。")
    log("        风险3：混合腿的连续腿降到 0.103 后，若 P2/P3 的占空不是 1.0 而掉到 0.5 以下，")
    log("               v_c 就达不到 0.9428 ⇒ 条件 3 的余量（+0.168）会被吃掉一部分。")

    # ═══════════════ [D4] 零边清单（修正①）
    n_diag_t = len(DIAG_NAMES) * (len(E) + len(I_LIST) + len(GLOBAL_NAMES) + (len(DIAG_NAMES) - 1)) * 2
    n_diag_self = len(DIAG_NAMES)
    n_tree_e = len(levels_of(D)) * len(E) * 2
    log("\n    [D4] 零边断言清单（修正①：结构断言，接线前在 W0 上度量）")
    log(f"        诊断层 {len(DIAG_NAMES)} 个 × [E {len(E)} + I {len(I_LIST)} + 树 {len(GLOBAL_NAMES)} + "
        f"彼此 {len(DIAG_NAMES) - 1}] 双向 × 2 = {n_diag_t} 条")
    log(f"        诊断层自接 {len(DIAG_NAMES)} 条 ⇒ 诊断层小计 {n_diag_t + n_diag_self} 条")
    log(f"        树 L 层 {len(levels_of(D))} 个 × 全 E 双向 = {n_tree_e} 条")
    log(f"        ⇒ 合计 {n_diag_t + n_diag_self + n_tree_e} 条，要求【真 0 违反】")
    log(f"        （P87 的 840 = 树 600 + 诊断层 vs E 240；本次把诊断层从 240 扩到 "
        f"{n_diag_t + n_diag_self}：多查 I、树、彼此、自接）")
    log(f"        接线后：4 条设计边（E{P2_SET}→P2、E{P2_RST}→P2、E{P3_SET}→P3、E{P3_RST}→P3）"
        f"单列白名单，其余仍必须 0。")

    # 原生零边（接线前，在 W0 上，真 0 要求）
    def zero_ok(W, a, b):
        return (edge_val(W, a, b) is None) and (edge_val(W, b, a) is None)

    ze_diag_bad, ze_diag_n = [], 0
    diag_targets = list(E) + list(I_LIST) + [NODE[nm] for nm in GLOBAL_NAMES]
    for nm in DIAG_NAMES:
        c = NODE[nm]
        for t in diag_targets + [NODE[o] for o in DIAG_NAMES if o != nm]:
            ze_diag_n += 2
            if not zero_ok(W0, c, t):
                ze_diag_bad.append((nm, t))
        ze_diag_n += 1
        if edge_val(W0, c, c) is not None:
            ze_diag_bad.append((nm, "self"))
    ze_tree_bad, ze_tree_n = [], 0
    for k, j, nm in levels_of(D):
        c = NODE[nm]
        for e in E:
            ze_tree_n += 2
            if not zero_ok(W0, c, e):
                ze_tree_bad.append((nm, e))
    n_ze_tot = ze_diag_n + ze_tree_n
    n_bad_tot = len(ze_diag_bad) + len(ze_tree_bad)
    ze_native_ok = (n_bad_tot == 0)
    log(f"\n    [D4'] 原生零边实测（W0，接线前）：诊断层 {ze_diag_n - len(ze_diag_bad)}/{ze_diag_n}"
        f"{'✓' if not ze_diag_bad else '✗ ' + str(ze_diag_bad[:4])}   "
        f"树 vs E {ze_tree_n - len(ze_tree_bad)}/{ze_tree_n}{'✓' if not ze_tree_bad else '✗'}")
    log(f"        ⇒ 合计 {n_ze_tot - n_bad_tot}/{n_ze_tot} 零边成立（违反 {n_bad_tot}）"
        f" {'✓ 真 0 违反' if ze_native_ok else '✗'}")
    log(f"        P87 的 840 子集（树 600 + 诊断层 vs E 240）："
        f"{n_tree_e + len(DIAG_NAMES) * len(E) * 2 - len([1 for nm, t in ze_diag_bad if t in E])}/"
        f"{n_tree_e + len(DIAG_NAMES) * len(E) * 2}")
    if not ze_native_ok:
        log("        ✗ 选点仍不干净 ⇒ 按规程终止（不许带污染跑）")
        return False

    # ═══════════════ [D5] 标量预测（树）
    log("\n    [D5] 标量预测（Step B 的树：用 sim_node 逐拍推；诊断层含锁存比较器，标量器不含复位语义）")
    tr = {}
    for i in range(1, len(POS4)):
        tr[f"C{i}"] = list(range(POS4[i - 1], STEPS)) if POS4[i - 1] < STEPS else []
    for k, j, nm in levels_of(D):
        w = W_AND if k == 1 else W_SPARSE2
        kids = kids_of(k, j)
        tr[nm] = sim_node([tr[x] for x in kids], [w, w], d, tonic, GAIN, STEPS)
    line = []
    for k, j, nm in levels_of(D):
        ts = tr[nm]
        late = [t for t in ts if t >= LATE_T]
        li = lock_info(ts)
        line.append(f"{nm}:{'ON' if late else 'OFF'}/d{len(late) / (STEPS - LATE_T):.2f}/G{li['G']}")
    log("        " + "  ".join(line))

    # ═══════════════ [D6] ★ 噪声余量清单 + 预测（跑前写死）
    log("\n    [D6] ★ 噪声余量清单与预测（跑前写；只引用已验数字，不新拟合）")
    log(f"        单发推量：amp 一次噪声把当前电位再加 amp（amp=0.05 ⇒ +0.05；amp=0.1 ⇒ +0.1）")
    log(f"        只有在「腿自己的尖峰同拍」上才可能把节点推过阈 ⇒ 每尖峰概率 p = {NOISE_HZ * 0.020:.4f}")
    log("        ┌─────────────────────────────────────────────┬───────────┬──────────────────────────────┐")
    log("        │ 环节                                        │ 余量 δ=1−v│ amp=0.05 / 0.1 判定          │")
    log("        ├─────────────────────────────────────────────┼───────────┼──────────────────────────────┤")
    log("        │ 树 L4_1（也是所有二级以上 AND 的腿，W=0.65） │  0.0132   │ 0.05>δ ⇒ 单发即过（先破这里）│")
    log("        │ 树 L1（W=0.103 双连续，腿=比较器 duty-100）  │  0.0572   │ 0.05<δ 需双拍同现；0.1>δ 单发即过│")
    log("        │ 诊断 F_1（W=0.103 双连续）                   │  0.0572   │ 同上                         │")
    log("        │ 诊断混合腿连续侧（0.103，F_2/F_3/FA）        │  0.0572   │ 同上                         │")
    log("        │ 诊断混合腿稀疏侧（0.56，G≈16）               │  0.0462   │ 0.05>δ ⇒ 单发即过            │")
    log("        │ 比较器锁存（自持 30，duty-100）              │  ≈1.0     │ 噪声只多打一拍 ⇒ 最稳        │")
    log("        └─────────────────────────────────────────────┴───────────┴──────────────────────────────┘")
    log("        预测 P89-1：amp=0 全对（回归门，P88 判据原样）")
    log("        预测 P89-2：amp=0.05 档就破 —— 0.0132 ≪ 0.05，这是深度 4 用 W=0.65 换来的代价")
    log("        预测 P89-3：首破层 = 树内【最浅的 0.65 级】= L2_x（单腿静默余量只有 0.0132），")
    log("                    然后顺链上推 L3/L4_1 → F_2/F_3 → F_all ⇒ 诊断层被「假 ON」污染，")
    log("                    读成「无阻塞」（B2/B3 假阴性）或「矛盾」，而不是诊断层自己先坏")
    log("        预测 P89-4：修复 R1/R2 在 0.05 档仍可能翻 ON（因为 FA 本就易被噪声点着），")
    log("                    但 B5 阴性也会跟着「假通过失败」⇒ 阴性组在噪声下失去鉴别力")
    log("        预测 P89-5：amp=0.1 档连 L1 的 0.103 腿也单发即过 ⇒ 树内「全 ON」自噪声，")
    log("                    31/31 的判定仍在（ON 只会更多），但 B2/B3/B4 的图案全糊")

    # ─────────────────────────────── [E] 权重表
    log("\n" + "═" * 110)
    log("[E] 权重表（全部沿用已验证值；唯一的改动是混合腿的连续腿从 0.56 降到 0.103，见 [D0]）")
    log("═" * 110)
    log(f"    比较器（树 16 + 诊断 2）W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}  P31/P32/P34 已验")
    log(f"    双连续腿（一级 AND / F_1 / 混合腿的连续侧）  W_AND={W_AND:g}     P26/P32 已验")
    log(f"    双稀疏腿（二级以上 AND）                   W_SPARSE2={W_SPARSE2:g}  P85 已验 31/31")
    log(f"    混合腿的稀疏侧（P1 / F_3）                 W_MIX={W_MIX:g}     [D0] 窗口 [{lo16:.4f}, {hi_mix:.4f})")
    log(f"    时序 观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")

    watch_all = E + list(I_LIST) + [NODE[n] for n in ACTIVE]
    fb_cache = {"key": None, "fb": None}

    def wiring_key(spec, stim_nodes):
        return (tuple(sorted((pre, post, round(float(w), 9)) for pre, post, w in spec)),
                tuple(stim_nodes))

    def execute(label, spec_raw, role_names, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        spec, merged = dedupe_spec(spec_raw)
        for pre, post, w, labs in merged:
            log(f"     ⚠ 合并同 (post,pre) 的边：{labs} ⇒ W[{post}, {pre}] 净 {w:+g}")
        keep = []
        for pre, post, w, lab in spec:
            if abs(w) < 1e-12:
                log(f"     省略净零边 {lab}")
                continue
            keep.append((pre, post, w, lab))
        spec = keep
        for pre, post, w, lab in spec:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<62s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")

        # 接线后零边复检：白名单 = 本组 spec 自己接的边（设计边按组自适应，含反序组）
        designed_pairs = {(pre, post) for pre, post, _w, _l in spec}
        bad = []
        n_chk = 0
        for nm in DIAG_NAMES:
            c = NODE[nm]
            for t in diag_targets + [NODE[o] for o in DIAG_NAMES if o != nm]:
                for pre, post in ((c, t), (t, c)):
                    n_chk += 1
                    if edge_val(Wn, pre, post) is not None and (pre, post) not in designed_pairs:
                        bad.append((nm, pre, post))
            n_chk += 1
            if edge_val(Wn, c, c) is not None and (c, c) not in designed_pairs:
                bad.append((nm, "self", "self"))
        ze_designed_hit = sum(1 for pre, post in designed_pairs
                             if edge_val(Wn, pre, post) is not None)
        n_tree_chk, tree_bad = 0, 0
        for k, j, nm in levels_of(D):
            c = NODE[nm]
            for e in E:
                for pre, post in ((c, e), (e, c)):
                    n_tree_chk += 1
                    if edge_val(Wn, pre, post) is not None:
                        tree_bad += 1
        ze_post_ok = (not bad) and tree_bad == 0 and ze_designed_hit == len(designed_pairs)
        log(f"     零边（接线后）：诊断层 {n_chk - len(bad)}/{n_chk} 非设计边为 0；"
            f"设计边 {ze_designed_hit}/{len(designed_pairs)} 命中；树 vs E {n_tree_chk - tree_bad}/{n_tree_chk}"
            f"  {'✓' if ze_post_ok else '✗ ' + str(bad[:3])}")

        key = wiring_key([(a, b, c) for a, b, c, _ in spec], [E[0]])
        if fb_cache["key"] == key and fb_cache["fb"] is not None:
            log("     接线与上一组逐条相同 ⇒ 复用已加载的 FlyBrain（结果应与该组一致，作为复现自检）")
            fb = fb_cache["fb"]
            reused = True
        else:
            sz = save_W(DF, Wn)
            log(f"     写盘 {sz / 1e6:.1f} MB；刺激 ['#' + str(E[0])] × {DRIVE:g}（前 {STIM_STEPS} 步）")
            fb = load_fb(DF, label)
            fb_cache["fb"] = None
            gc.collect()
            fb_cache["fb"], fb_cache["key"] = fb, key
            reused = False
        del Wn
        gc.collect()

        if not reused:
            bad2 = []
            for pre, post, w, lab in spec:
                got = fb_edge(fb, post, pre)
                want = (edge_val(W0, pre, post) or 0.0) + w
                if not (isinstance(got, float) and abs(got - want) < 1e-4):
                    bad2.append((lab, got, want))
            log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad2 else '✗ ' + str(bad2[:3])}")

        r = run_case(fb, [E[0]], watch_all)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][NODE[nm]] for nm in role_names)
        resid = r["total"] - e_sum - i_sum - n_sum
        if r["amp"] > 0:
            log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  读出 {n_sum}  "
                f"⇒ 链外残余 {resid:,}（amp={r['amp']:g}：噪声点亮背景神经元，记环境本底、不判死）"
                f"   耗时 {r['secs']:.1f}s")
        else:
            log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  读出 {n_sum}  "
                f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, base_nnz_ok=nnz_base_ok,
                   per_step_raw=r["per_step"], first=r["first"], times=r["times"],
                   v_all=r["v"], secs=r["secs"], ze_post_ok=ze_post_ok,
                   ze_designed_hit=ze_designed_hit, reused=reused)
        for nm in role_names:
            n = NODE[nm]
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"],
                           duty=len(late) / (STEPS - LATE_T))
        return out

    # ═══════════════════════════════ [F] Step A
    log("\n" + "═" * 110)
    log("[F] Step A（修正②）：不接 P1、不接树 —— 只验诊断层本身（P2 / P3 / F_all=P2∧P3）")
    log("═" * 110)
    resA = {}
    order_A = ["P2", "P3", "FA"]
    for c in CASES_A:
        x = expect_A(c["p2"], c["p3"])
        note = f"P2={'真' if c['p2'] else '假'}  P3={'真' if c['p3'] else '假'}  动作：{c['act']}"
        r = execute(f"Step A 组 {c['tag']}", spec_A(NODE, c["p2"], c["p3"]), order_A, note)
        r["exp"] = x
        dg, why = diagnose_A(r)
        r["diag"], r["diag_why"] = dg, why
        r["diag_ok"] = (dg == c["block"])
        r["ok"] = {nm: (r[nm]["on"] == x[nm]) for nm in order_A}
        resA[c["tag"]] = r
        log(f"     ⇒ 诊断读数：阻塞 = {dg}   {'✓ 与预期一致' if r['diag_ok'] else '✗ 与预期不符'}"
            f"（预期 {c['block']}）")
        log(f"        依据：{why}")
        log(f"     ⇒ 逐节点一致 {sum(r['ok'].values())}/{len(order_A)}"
            + ("" if all(r["ok"].values()) else
               "   不一致：" + ", ".join(f"{nm}(实测{onoff(r[nm]['on'])}/期望{onoff(x[nm])})"
                                       for nm in order_A if not r["ok"][nm])))

    a_hits = sum(1 for c in CASES_A if resA[c["tag"]]["diag_ok"]
                 and all(resA[c["tag"]]["ok"].values()))
    a_ok = (a_hits == 3)

    log("\n  [F-A 明细] Step A 逐节点 duty / G")
    for c in CASES_A:
        r = resA[c["tag"]]
        log(f"    组 {c['tag']}（{c['act']}）")
        log(f"      {'节点':<7s}{'实测':>6s}{'期望':>6s}{'首放':>6s}{'总':>5s}{'末窗':>5s}{'占空':>7s}"
            f"{'G':>5s}{'间隔集合':>14s}{'锁相':>6s}{'末电位':>11s}")
        for nm in order_A:
            y = r[nm]
            log(f"      {nm:<7s}{onoff(y['on']):>6s}{onoff(r['exp'][nm]):>6s}{str(y['first']):>6s}"
                f"{y['cnt']:>5d}{y['late']:>5d}{y['duty']:>7.2f}{str(y['G']):>5s}"
                f"{str(y['gaps']):>14s}{str(y['lock']):>6s}{y['v_end']:>11.6f}")
    log(f"     ⇒ Step A：{a_hits}/3 {'✓ 诊断层本身干净' if a_ok else '✗ 诊断层本身有问题'}")

    if not a_ok:
        log("\n  ⇒ 按规程：Step A 未过 ⇒ 不上 Step B（先把诊断层修好再谈 P1）。")
        log("     定量线索（Step A 已经测到的东西）：")
        for c in CASES_A:
            r = resA[c["tag"]]
            log(f"       {c['tag']}：P2 duty={r['P2']['duty']:.2f} G={r['P2']['G']} gap={r['P2']['gaps']}"
                f"；P3 duty={r['P3']['duty']:.2f} G={r['P3']['G']} gap={r['P3']['gaps']}"
                f"；F_all={onoff(r['FA']['on'])} duty={r['FA']['duty']:.2f}")
        log(f"     若 P2/P3 的 duty < 0.5 ⇒ 锁存失效（风险1：置位/复位同拍或反序）；")
        log(f"     若 duty = 1.00 而 F_all 仍 OFF ⇒ F_all 的 AND 权重口径错（v_ss(2*{W_AND:g})="
            f"{vss(2 * W_AND):.4f}，应 >1）。")
        return _verdicts(resA, {}, False, ze_native_ok, n_ze_tot, n_bad_tot, blank,
                         nnz_base_ok, n_tree_e)

    # ═══════════════════════════════ [G] Step B
    log("\n" + "═" * 110)
    log("[G] Step B（修正②）：接上 P1 = L4_1 —— 4 组诊断 + 2 组修复 + 1 组阴性")
    log("═" * 110)
    res = {}
    order_B = ["L4_1", "P2", "P3", "F_1", "F_2", "F_3", "FA"]
    for c in CASES_B:
        x = expect_B(c["pos"], c["p2"])
        note = (f"pos={c['pos']}  P2={'真' if c['p2'] else '假'}  动作：{c['act']}")
        r = execute(f"Step B 组 {c['tag']}（{c['kind']}）", spec_B(NODE, c["pos"], c["p2"]),
                    ACTIVE, note)
        r["exp"] = x
        r["ok"] = {nm: (r[nm]["on"] == x[nm]) for nm in order_B}
        dg, why = diagnose_B(r)
        r["diag"], r["diag_why"] = dg, why
        r["diag_ok"] = (dg == c["block"])
        res[c["tag"]] = r
        log(f"     ⇒ 诊断读数：阻塞 = {dg}   {'✓ 与预期一致' if r['diag_ok'] else '✗ 与预期不符'}"
            f"（预期 {c['block']}）")
        log(f"        依据：{why}")
        log(f"     ⇒ 逐节点一致 {sum(r['ok'].values())}/{len(order_B)}"
            + ("" if all(r["ok"].values()) else
               "   不一致：" + ", ".join(f"{nm}(实测{onoff(r[nm]['on'])}/期望{onoff(x[nm])})"
                                       for nm in order_B if not r["ok"][nm])))

    # ═══════════════════════════════ [H] duty / G 表
    log("\n" + "═" * 110)
    log("[H] 逐级 duty / G 表（每组先看三个前提，再看 F 层）")
    log("═" * 110)
    for c in CASES_B:
        r = res[c["tag"]]
        log(f"\n  组 {c['tag']}（{c['kind']}，pos={c['pos']}，P2={'真' if c['p2'] else '假'}）  {c['role']}")
        log(f"    {'节点':<7s}{'实测':>6s}{'期望':>6s}{'首放':>6s}{'总':>5s}{'末窗':>5s}{'占空':>7s}"
            f"{'G':>5s}{'间隔集合':>18s}{'锁相':>6s}{'末电位':>11s}")
        for nm in order_B:
            y = r[nm]
            log(f"    {nm:<7s}{onoff(y['on']):>6s}{onoff(r['exp'][nm]):>6s}{str(y['first']):>6s}"
                f"{y['cnt']:>5d}{y['late']:>5d}{y['duty']:>7.2f}{str(y['G']):>5s}"
                f"{str(y['gaps']):>18s}{str(y['lock']):>6s}{y['v_end']:>11.6f}")
        if c["tag"] == "B1":
            log("    ── 第一段全树（P85 31/31 的复现检查：挂上诊断层负载后是否退化）")
            for k in range(1, D + 1):
                nms = [nm for kk, _, nm in levels_of(D) if kk == k]
                s = "  ".join(f"{nm}={onoff(r[nm]['on'])}/d{r[nm]['duty']:.2f}/G{r[nm]['G']}" for nm in nms)
                log(f"    深度{k}：{s}")
            log("    ── 各腿相位（含 P1 的腿：稀疏腿只看「尖峰落点」是否踩在连续腿拉起来的电位上）")
            for nm, legs in (("F_1", ("P2", "P3")), ("F_2", ("L4_1", "P3")),
                             ("F_3", ("L4_1", "P2")), ("FA", ("F_3", "P3"))):
                lk = [r[l]["lock"] for l in legs]
                du = [r[l]["duty"] for l in legs]
                gk = [r[l]["G"] for l in legs]
                ph = (lk[0] - lk[1]) if all(v is not None for v in lk) else None
                log(f"      {nm:<4s} ← {legs[0]}(d={du[0]:.2f} G={gk[0]} lock={lk[0]}) ∧ "
                    f"{legs[1]}(d={du[1]:.2f} G={gk[1]} lock={lk[1]})   锁相差={ph}   "
                    f"⇒ {onoff(r[nm]['on'])}")
            ps = r["per_step_raw"]
            lo = STEPS - TRACE_N
            log("    ── 末 30 拍逐拍（P1 / F 层）")
            log("       " + "".join(str(t % 10) for t in range(lo, STEPS)))
            for nm in order_B:
                log("      " + f"{nm:<6s}" + bits(ps, NODE[nm], lo, STEPS))

    # ═══════════════════════════════ [I] 含 P1 的腿定点排查
    log("\n" + "═" * 110)
    log("[I] 含 P1 的腿（F_2/F_3/F_all）稳定性定点排查（P87 要求：给 P1 的 duty/G 与末窗+末电位）")
    log("═" * 110)
    r1 = res["B1"]
    log(f"    P1 = L4_1：首放 {r1['L4_1']['first']}  总 {r1['L4_1']['cnt']}  末窗 {r1['L4_1']['late']}  "
        f"占空 {r1['L4_1']['duty']:.2f}  G={r1['L4_1']['G']}  间隔集合 {r1['L4_1']['gaps']}")
    log(f"       解析：稀疏腿窗口 [{lo16:.4f}, {hi_mix:.4f})、取值 {W_MIX:g}（离下界 +{W_MIX - lo16:.4f}）")
    log(f"       连续腿 v_c = {v_c:.6f}（w={W_AND:g}，单腿静默余量 {1 - v_c:.4f}）")
    for nm in ("F_2", "F_3", "FA"):
        y = r1[nm]
        log(f"    {nm:<4s}：末窗 {y['late']:>3d}  末电位 {y['v_end']:.6f}  G={y['G']}  "
            f"间隔集合 {y['gaps']}  ⇒ {onoff(y['on'])}")
    if r1["F_2"]["on"] and r1["F_3"]["on"] and r1["FA"]["on"]:
        log("    ⇒ 含 P1 的腿全部点着 ⇒ 不是「重合概率」问题（P2/P3 duty-100，任何一拍都重合）")
    else:
        log("    ⇒ 含 P1 的腿有点不着 ⇒ 按 [D0] 三条件逐条对：条件1 连续腿静默、"
            "条件2 稀疏腿静默、条件3 双腿点火")
        log(f"       P1 占空 {r1['L4_1']['duty']:.2f} ⇒ 与连续腿的重合概率 "
            f"= 1 − (1 − {r1['L4_1']['duty']:.2f})^{r1['P3']['duty']:.2f} = "
            f"{1 - (1 - r1['L4_1']['duty']) ** max(r1['P3']['duty'], 1e-9):.4f}")

    # ═══════════════════════════════ [I2] 各层余量实测（用 B1 实测尖峰序列反推 δ）
    log("\n" + "═" * 110)
    log("[I2] ★ 各层余量清单（实测版）：把 B1 的实测尖峰序列单独喂一条腿，不给复位，看能爬到多高")
    log("═" * 110)

    def peak_from(times, w, steps=STEPS):
        ts = set(int(t) for t in times)
        v, pk = 0.0, 0.0
        for t in range(steps):
            s = w if (t - 1) in ts else 0.0
            v = v * d + tonic + GAIN * s
            pk = max(pk, v)
        return pk

    leg_tab = []
    for k, j, nm in levels_of(D):
        w = W_AND if k == 1 else W_SPARSE2
        for kid in kids_of(k, j):
            if kid not in r1:
                continue
            pk = peak_from(r1[kid]["times"], w)
            leg_tab.append((nm, kid, w, pk, 1.0 - pk))
    for nm, legs, ws in (("F_1", ("P2", "P3"), (W_AND, W_AND)),
                         ("F_2", ("L4_1", "P3"), (W_MIX, W_AND)),
                         ("F_3", ("L4_1", "P2"), (W_MIX, W_AND)),
                         ("FA", ("F_3", "P3"), (W_MIX, W_AND))):
        for leg, w in zip(legs, ws):
            pk = peak_from(r1[leg]["times"], w)
            leg_tab.append((nm, leg, w, pk, 1.0 - pk))
    log(f"    {'节点':<7s}{'单独腿':<8s}{'w':>7s}{'单腿峰':>11s}{'δ=1−峰':>10s}"
        f"{'amp=0.05':>10s}{'amp=0.1':>10s}  读法")
    worst = None
    for nm, leg, w, pk, dl in leg_tab:
        v5 = "单发即过" if 0.05 >= dl else "需同拍连击"
        v10 = "单发即过" if 0.10 >= dl else "需同拍连击"
        if worst is None or dl < worst[4]:
            worst = (nm, leg, w, pk, dl)
        log(f"    {nm:<7s}{leg:<8s}{w:>7.3f}{pk:>11.6f}{dl:>10.4f}{v5:>10s}{v10:>10s}"
            f"  {'← 最脆' if dl < 0.02 else ''}")
    log(f"    ⇒ 最脆一环：{worst[0]} ← {worst[1]}（w={worst[2]:g}）单腿峰 {worst[3]:.6f}，"
        f"余量 δ={worst[4]:.6f}")
    log(f"      0.05 {">" if 0.05 >= worst[4] else "<"} δ ⇒ amp=0.05 档"
        f"{'必破这一环' if 0.05 >= worst[4] else '不破这一环'}"
        f"（每尖峰同拍概率 p={NOISE_HZ * 0.020:.3f}，320 拍 ≈ {int(320 / 18)} 个尖峰 ⇒ "
        f"P(至少一次) ≈ {1 - (1 - NOISE_HZ * 0.020) ** 17:.2f}）")


    log("\n" + "═" * 110)
    log("[J] 修复联动（B5 修复 + 阴性）")
    log("═" * 110)
    for tag, base, act in (("R1", "B2", "换位置：C1 的位置对换回 a1>a2 序"),
                           ("R2", "B3", "交换边：P2 换回 set=E19 / rst=E18"),
                           ("B5", "B4", "双假只修 P2（阴性）")):
        rb, rr = res[base], res[tag]
        flip = (not rb["FA"]["on"]) and rr["FA"]["on"]
        log(f"    {tag}（基线 {base}）：{act}")
        log(f"      基线 {base}  F_all={onoff(rb['FA']['on'])}（阻塞={rb['diag']}）  总放电 {rb['FA']['cnt']}"
            f"  末窗 {rb['FA']['late']}")
        log(f"      修复 {tag}  F_all={onoff(rr['FA']['on'])}  总放电 {rr['FA']['cnt']}"
            f"  末窗 {rr['FA']['late']}  占空 {rr['FA']['duty']:.2f}  G={rr['FA']['G']}")
        if tag == "B5":
            good = (not rr["FA"]["on"])
            log(f"      ⇒ 阴性：只修一个后 F_all 仍 {onoff(rr['FA']['on'])}  {'✓ 通过' if good else '✗ 失败'}"
                f"（诊断此时读成 {rr['diag']}，但结论仍 OFF —— 修一半不等于修好）")
        else:
            log(f"      ⇒ OFF → ON 翻转：{'✓ 通过' if flip else '✗ 失败'}")
        rr["flip"] = flip

    # ═══════════════════════════════ [L] 噪声档 × B1–B4（核心基线）
    log("\n" + "═" * 110)
    log("[L] 噪声档 amp ∈ {0.05, 0.1} × B1–B4 + 每档空白（结构 / 权重 / 刺激一律与 amp=0 相同）")
    log("═" * 110)
    GRID = {0.0: dict(res)}
    BLANKS = {0.0: blank}

    def lvl(nm):
        if nm.startswith("C"):
            return 0
        if nm.startswith("L"):
            return int(nm.split("_")[0][1:])
        return 9

    def mismatch(r, exp, names):
        out = []
        for nm in names:
            if r[nm]["on"] != exp[nm]:
                out.append((lvl(nm), nm, r[nm]["on"], exp[nm], r[nm]["duty"], r[nm]["G"]))
        out.sort()
        return out

    for amp in AMPS[1:]:
        AMP[0] = amp
        rb = run_case(fb_cache["fb"], [], watch_all, amp=amp)
        BLANKS[amp] = rb["total"]
        log(f"\n  [L0] 空白 amp={amp:g}：无刺激 320 拍，全脑放电 {rb['total']:,}"
            f"（噪声本底，只记不判死）")
        cur = {}
        for c in CASES_B:
            x = expect_B(c["pos"], c["p2"])
            note = f"pos={c['pos']}  P2={'真' if c['p2'] else '假'}  动作：{c['act']}  amp={amp:g}"
            r = execute(f"amp={amp:g} 组 {c['tag']}（{c['kind']}）",
                        spec_B(NODE, c["pos"], c["p2"]), ACTIVE, note)
            r["exp"] = x
            r["ok"] = {nm: (r[nm]["on"] == x[nm]) for nm in order_B}
            dg, why = diagnose_B(r)
            r["diag"], r["diag_why"] = dg, why
            r["diag_ok"] = (dg == c["block"])
            r["tree_bad"] = mismatch(r, x, GLOBAL_NAMES)
            r["diag_bad"] = mismatch(r, x, order_B)
            cur[c["tag"]] = r
            n_on = sum(1 for nm in GLOBAL_NAMES if r[nm]["on"])
            brk = ("，最浅失配 " + r["tree_bad"][0][1] + f"（L{r['tree_bad'][0][0]}）"
                   if r["tree_bad"] else "")
            log(f"     ⇒ 树 {n_on}/31 ON；树内失配 {len(r['tree_bad'])} 个{brk}")
            log(f"     ⇒ 诊断读数 {dg}（预期 {c['block']}）{'✓' if r['diag_ok'] else '✗ 与预期不符'}")
            if r["diag_bad"]:
                log("        诊断层失配：" + ", ".join(
                    f"{nm}(实测{onoff(o)}/预期{onoff(e)},d={du:.2f},G={g})"
                    for _k, nm, o, e, du, g in r["diag_bad"]))
        for tag, base in (("R1", "B2"), ("R2", "B3")):
            cur[tag]["flip"] = (not cur[base]["FA"]["on"]) and cur[tag]["FA"]["on"]
        GRID[amp] = cur
    AMP[0] = 0.0

    # ═══════════════════════════════ [M] 三档 × 4 组判定表（核心基线）
    log("\n" + "═" * 110)
    log("[M] 三档 × 4 组判定表（核心基线；F 层 ON/OFF 实测）")
    log("═" * 110)
    for amp in AMPS:
        G = GRID[amp]
        log(f"\n  档 amp={amp:g}   空白本底 {BLANKS[amp]:,}"
            f"{'（amp=0 ⇒ 必须 0）' if amp == 0 else '（环境，记而不判）'}")
        log(f"    {'组':<4s}{'动作':<26s}{'树ON':>5s}{'树失配':>7s}{'最浅失配':>12s}"
            f"{'F_1':>5s}{'F_2':>5s}{'F_3':>5s}{'F_all':>7s}{'诊断读数':>11s}{'预期':>9s}{'判':>3s}")
        for c in CASES_B:
            r = G[c["tag"]]
            if "tree_bad" not in r:          # amp=0 的 res 来自 [G]，补算失配清单
                r["tree_bad"] = mismatch(r, r["exp"], GLOBAL_NAMES)
                r["diag_bad"] = mismatch(r, r["exp"], order_B)
            n_on = sum(1 for nm in GLOBAL_NAMES if r[nm]["on"])
            fb0 = (r["tree_bad"][0][1] + f"/L{r['tree_bad'][0][0]}") if r["tree_bad"] else "—"
            log(f"    {c['tag']:<4s}{c['act'][:24]:<26s}{n_on:>5d}{len(r['tree_bad']):>7d}"
                f"{fb0:>12s}{onoff(r['F_1']['on']):>5s}{onoff(r['F_2']['on']):>5s}"
                f"{onoff(r['F_3']['on']):>5s}{onoff(r['FA']['on']):>7s}"
                f"{r['diag']:>11s}{c['block']:>9s}{'✓' if r['diag_ok'] else '✗':>3s}")
        # 逐级 ON 计数
        for k in range(1, D + 1):
            nms = [nm for kk, _, nm in levels_of(D) if kk == k]
            s = " ".join(f"{nm}:{sum(1 for c in CASES_B if G[c['tag']][nm]['on'])}/7"
                         for nm in nms[:8])
            log(f"      深度{k} ON 组数：{s}{' …' if len(nms) > 8 else ''}")

    # ── 首破档 / 首破层
    log("\n" + "═" * 110)
    log("[M2] 首破档与首破层（先看树内，再看诊断层）")
    log("═" * 110)
    first_amp = None
    for amp in AMPS[1:]:
        G = GRID[amp]
        tree_first, diag_first = None, None
        for c in CASES_B:
            r = G[c["tag"]]
            if r["tree_bad"] and tree_first is None:
                tree_first = (c["tag"], r["tree_bad"][0])
            if not r["diag_ok"] and diag_first is None:
                diag_first = (c["tag"], r["diag"], c["block"], r.get("diag_bad"))
        log(f"\n  档 amp={amp:g}")
        if tree_first:
            tag, (k, nm, got, exp, du, g) = tree_first
            log(f"    首破【树内】：组 {tag} 的 {nm}（深度 {k}）实测 {onoff(got)} / 预期 {onoff(exp)}"
                f"  duty={du:.2f} G={g}")
            lv = sorted({kk for c in CASES_B for kk, *_ in G[c['tag']]["tree_bad"]})
            cnt = {}
            for c in CASES_B:
                for kk, nn, *_ in G[c["tag"]]["tree_bad"]:
                    cnt.setdefault(kk, set()).add(nn)
            log("    破在哪一级：" + "；".join(
                f"深度{kk} 破 {len(cnt[kk])} 个节点（{', '.join(sorted(cnt[kk])[:6])}"
                f"{'…' if len(cnt[kk]) > 6 else ''}）" for kk in lv))
            first_amp = first_amp or amp
        else:
            log("    树内 31 节点无失配（ON 只会变多，不会变少）")
        if diag_first:
            tag, dg, exp, dbad = diag_first
            log(f"    首破【诊断层】：组 {tag} 读成「{dg}」（预期「{exp}」）")
            if dbad:
                log("      诊断层节点失配：" + ", ".join(
                    f"{nm}(实测{onoff(o)}/预期{onoff(e)})" for _k, nm, o, e, _d, _g in dbad))
        else:
            log("    诊断层 4 组读数全对")
        log("    ⇒ 判定：树内先破 ⇒ F 层被「假 ON」污染 ⇒ 诊断读成无阻塞/矛盾；"
            "不是诊断层自己先坏" if tree_first else "    ⇒ 诊断层先破")
    log(f"\n  ⇒ 首破档 = amp {first_amp if first_amp is not None else '无（两档都不破）'}")

    # ── 修复表现
    log("\n" + "═" * 110)
    log("[M3] 修复在两档下的表现（R1/R2 能否把 F_all 自 OFF 翻 ON；B5 阴性）")
    log("═" * 110)
    log(f"    {'档':<7s}{'R1(基线B2→修P1)':<26s}{'R2(基线B3→修P2)':<26s}{'B5(阴性)':<26s}")
    for amp in AMPS:
        G = GRID[amp]
        r1_, r2_, r5 = G["R1"], G["R2"], G["B5"]
        s1 = f"基线F_all={onoff(G['B2']['FA']['on'])} → 修复={onoff(r1_['FA']['on'])} " \
             f"{'✓翻ON' if r1_['flip'] else '✗未翻'}"
        s2 = f"基线F_all={onoff(G['B3']['FA']['on'])} → 修复={onoff(r2_['FA']['on'])} " \
             f"{'✓翻ON' if r2_['flip'] else '✗未翻'}"
        s5 = f"F_all={onoff(r5['FA']['on'])} " \
             f"{'✓阴性成立' if not r5['FA']['on'] else '✗阴性失效(假ON)'}"
        log(f"    {amp:<7g}{s1:<26s}{s2:<26s}{s5:<26s}")

    return _verdicts(resA, res, a_ok, ze_native_ok, n_ze_tot, n_bad_tot, blank,
                     nnz_base_ok, n_tree_e, GRID=GRID, BLANKS=BLANKS)


def _verdicts(resA, res, a_ok, ze_native_ok, n_ze_tot, n_bad_tot, blank, nnz_base_ok, n_tree_e,
              GRID=None, BLANKS=None):
    """判据汇总"""
    D_ = D
    log("\n" + "═" * 110)
    log("[K] 判据汇总")
    log("═" * 110)

    log("\n  判据1  [D] 先行：[D0]（三条件窗口）[D1]（结构）[D2]（A/B 期望表）[D3]（风险）"
        "[D4]（零边清单）全部写在跑之前 ✓")

    log("\n  判据2  零边真 0 违反（修正①）：")
    log(f"    原生零边（W0，接线前）：{n_ze_tot - n_bad_tot}/{n_ze_tot}  违反 {n_bad_tot}"
        f" {'✓' if n_bad_tot == 0 else '✗'}")
    sub = n_tree_e + len(DIAG_NAMES) * len(E) * 2
    log(f"    （P87 的 840 子集口径 = 树 {n_tree_e} + 诊断层 vs E "
        f"{len(DIAG_NAMES) * len(E) * 2} = {sub} 条，本次全过；另外把 I/树/彼此/自接 "
        f"{n_ze_tot - sub} 条也查了）")
    ze_ok = ze_native_ok and all(r["ze_post_ok"] for r in list(resA.values()) + list(res.values()))

    log("\n  判据3  步骤 A（诊断层本身，3/3）：")
    a_hits = 0
    for c in CASES_A:
        r = resA[c["tag"]]
        hit = r["diag_ok"] and all(r["ok"].values())
        a_hits += 1 if hit else 0
        log(f"    {c['tag']}：实测阻塞={r['diag']:<7s} 预期={c['block']:<7s} "
            f"P2={onoff(r['P2']['on'])} P3={onoff(r['P3']['on'])} F_all={onoff(r['FA']['on'])}  "
            f"{'✓' if hit else '✗'}")
    log(f"    ⇒ 步骤 A {a_hits}/3 {'✓' if a_hits == 3 else '✗'}")

    if not res:
        log("\n  判据4/5：Step A 未过 ⇒ 未执行 Step B（按规程）")
        log("\n  判据6  残余/空白：" + f"空白 {blank} {'✓' if blank == 0 else '✗'}")
        log("\n" + "═" * 110)
        log("[K] 总判：✗ Step A 未过 —— 诊断层本身有问题，先修 A，不上 B")
        return False

    log("\n  判据4  步骤 B：4 组诊断 + 2 组修复 + 1 组阴性（核心）：")
    diag_hits = 0
    for c in CASES_B[:4]:
        r = res[c["tag"]]
        ok = r["diag_ok"] and all(r["ok"][nm] for nm in ("L4_1", "P2", "P3", "F_1", "F_2", "F_3", "FA"))
        diag_hits += 1 if r["diag_ok"] else 0
        log(f"    {c['tag']}：实测阻塞={r['diag']:<7s} 预期={c['block']:<7s} "
            f"F 层逐节点一致={'✓' if all(r['ok'][nm] for nm in ('F_1', 'F_2', 'F_3', 'FA')) else '✗'}  "
            f"{'✓' if ok else '✗'}")
    log(f"    ⇒ 诊断命中 {diag_hits}/4 {'✓' if diag_hits == 4 else '✗'}")
    rep_ok = res["R1"]["flip"] and res["R2"]["flip"] and (not res["B5"]["FA"]["on"])
    log(f"    R1（P1 阻塞 → 换位置）：F_all {'OFF → ON ✓' if res['R1']['flip'] else '未翻 ✗'}")
    log(f"    R2（P2 阻塞 → 交换边）：F_all {'OFF → ON ✓' if res['R2']['flip'] else '未翻 ✗'}")
    log(f"    B5（双假只修一个）    ：F_all 仍 {onoff(res['B5']['FA']['on'])}"
        f" {'✓' if not res['B5']['FA']['on'] else '✗'}")
    log(f"    ⇒ 修复联动 {'✓ 通过' if rep_ok else '✗ 失败'}")

    log("\n  判据5  树 31/31 不退化（B1 已挂诊断层负载）：")
    f4 = res["B1"]
    chain_ok = True
    for k in range(1, D_ + 1):
        nms = [nm for kk, _, nm in levels_of(D_) if kk == k]
        ok_k = all(f4[nm]["on"] for nm in nms)
        log(f"    深度 {k}：{sum(1 for nm in nms if f4[nm]['on'])}/{len(nms)} ON  {'✓' if ok_k else '✗'}")
        chain_ok = chain_ok and ok_k
    n_on = sum(1 for nm in GLOBAL_NAMES if f4[nm]["on"])
    log(f"    ⇒ 树 {n_on}/31 {'✓' if n_on == 31 else '✗'}")

    allr = list(resA.values()) + list(res.values())
    resid_ok = all(r["resid"] == 0 for r in allr)
    nnz_ok_all = all(r["nnz_ok"] for r in allr) and nnz_base_ok
    log("\n  判据6  残余 / nnz / 空白：")
    log(f"    残余 0：{'✓' if resid_ok else '✗'}（{len(allr)} 组逐组见上）")
    log(f"    nnz 自检：{'✓' if nnz_ok_all else '✗'}；基线 nnz {'✓' if nnz_base_ok else '✗'}")
    log(f"    空白 0：{'✓' if blank == 0 else '✗'}")

    ok_all = (ze_ok and a_hits == 3 and diag_hits == 4 and rep_ok and chain_ok
              and resid_ok and nnz_ok_all and blank == 0)
    log("\n" + "═" * 110)
    log(f"[K] 总判（amp=0 回归门）：{'✓ 全过' if ok_all else '✗ 有判据未过（见上）'}")
    if ok_all:
        log("    一句话结论：amp=0 下 P88 的流水线原样成立（诊断层零边、Step A 3/3、"
            "Step B 4/4 + 2 修复 + 1 阴性、树 31/31、残余 0）。")
    log("═" * 110)

    # ═══════════════════════════════ [N] 噪声判据汇总
    if GRID:
        log("\n" + "═" * 110)
        log("[N] 噪声边界判据（判据 2–6）")
        log("═" * 110)
        hit0 = sum(1 for c in CASES_B[:4]
                   if GRID[0.0][c["tag"]]["diag_ok"]
                   and all(GRID[0.0][c["tag"]]["ok"][nm]
                           for nm in ("L4_1", "P2", "P3", "F_1", "F_2", "F_3", "FA")))
        log(f"\n  判据2  amp=0 全对（回归门）：B 组 4/4 命中 {hit0}/4，Step A {a_hits}/3，"
            f"空白 {BLANKS[0.0]}  {'✓' if (hit0 == 4 and a_hits == 3 and BLANKS[0.0] == 0) else '✗'}")
        for amp in AMPS[1:]:
            G = GRID[amp]
            ok4 = sum(1 for c in CASES_B[:4] if G[c["tag"]]["diag_ok"])
            nn = sum(1 for c in CASES_B[:4]
                     if all(G[c["tag"]]["ok"][nm]
                            for nm in ("L4_1", "P2", "P3", "F_1", "F_2", "F_3", "FA")))
            tr = sum(1 for c in CASES_B[:4] if not G[c["tag"]]["tree_bad"])
            log(f"  判据3  amp={amp:g}：诊断命中 {ok4}/4；F 层逐节点全对 {nn}/4；"
                f"树内无失配组 {tr}/4")
        log(f"\n  判据6  空白两侧口径：amp=0 {BLANKS[0.0]}（必须 0）；"
            + "；".join(f"amp={a:g} {BLANKS[a]:,}（环境，记而不判）" for a in AMPS[1:]))
        log("  硬约束：本轮不调参救 —— 破了就报破在哪一级、破几个节点，不改 W。")
        log("═" * 110)
    return ok_all


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
