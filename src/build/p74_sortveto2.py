"""P74：在 P73（Q 层否决）基础上，给 rank1/rank4 的 M 级与 A/N 级加同款 NOT 否决 —— 全 AND 层硬化

接线 / 权重 / 判定逻辑逐条照抄 P47（src/build/p47_sort.py）：
    12 比较器（四块共享）+ rank1(M1→N1) + rank2(P2→Q2→H2→N2) + rank3(P3→Q3→H3→N3) + rank4(M4→N4)
    节点池 T2a（与 E/I 无原生边、无自接、两两无原生边、max|w_out|<0.130），92 个
    权重 W_SET/W_RST/W_SELF/W_AND/W_SPARSE/W_OR 全部照用，零新参数

本轮唯一变量 = rank1/rank4 的 M 级 + A/N 级否决（Q 层否决原样继承 P73：24 nP + 10 nC + Z）
    新增 8 nM'（M 输出的深压去抖 NOT，k=13）+ 2 nC（CWX/CXW，M 级新用到、P73 未覆盖）+ 16+16 条否决边
    ⇒ 137 节点 / 365 条 spec 边；P 层 / Q 层 / H,S 层 / 比较器一根线都没动
    amp=0 仍是回归门：必须 384/384（不过则按「nM' 误伤真 N / nC 复用错节点 / M 级否决太深」定位，不调参掩盖）
    24 排列 × 3 档 + 每档空白；每格记 16 指示判定、/16 匹配、每 rank one-hot、每元素恰一 rank

结构（每块 8 节点 = 4 元素 × 2 级）：
    M 级（M1a / M4a，8 个）：两输入都是比较器（双连续 0.103，输出周期 12）
        ⇒ 复用已有 nC（10 个）+ 新建 2 个（nCWX / nCXW）；每个 M 加 2 条 nC→M，深度 −1.00
    A/N 级（N1a / N4a，8 个）：输入 = M 输出（稀疏 0.56，周期 12）+ 比较器（连续 0.103）
        ⇒ 每个 M 输出建 1 个 nM'（深压 k=13）；每个 N 加 nM'→N 与 nC→N 两条，深度 −1.00

读法：末窗 t≥220（STEPS=320）；ON = 末窗放电 > 0
判据见 [M]；首翻层按 rank 块 × AND/OR 级分层定位

硬约束：只写 src/build/p74_sortveto2.py、results/p74_stdout.txt（重定向）、data/fly-data-sortveto2/；
        不碰其他 data 目录；不改 docs；不 commit；一次写完一次跑完。
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
import time
from collections import defaultdict
from itertools import permutations

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D20 = os.path.join(ROOT, "data", "fly-data-depth20")            # 原件（只读）
DSN = os.path.join(ROOT, "data", "fly-data-sortveto2")           # 本次唯一新建（P74）

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220               # 观察窗 t≥220
TRACE_N = 30

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_AND = 0.103
W_SPARSE = 0.56
W_OR = 1.6
# ── 否决层（P66/P69/P70 三轮跨 seed 稳定配方；深度 −1.00，v 不夹零；P74 只扩不改）
W_VETO = -1.00             # nP / nM' / nC → Q, M, N
W_NOT_LEVEL = -3.2         # 连续源 NOT：源 −3.2 / Z +3.0 ⇒ 电平取反，恢复 k=1 拍
W_NOT_SPARSE = -180.0      # 稀疏源 NOT：源 −180 / Z +3.0 ⇒ 深压去抖，恢复 k=13 ≥ T+0.5
W_Z = 3.0                  # 常驱（Z 自持 +30 ⇒ duty-100 源）
W_Z_SELF = 30.0
W_MAX_OUT = 0.130
N_LOGIC = 92

BASE_NNZ = 25582997
# 196 基线 + 117 否决层（P73：24 nP×3 + 10 nC×2 入 + 24 nC→Q + Z 自持 1）
#          +  52 P74（8 nM'×3 + 2 新 nC×2 入 + 8 M×2 nC→M + 8 N×1 nC→N）
N_EDGE_EXPECT = 365
N_VETO_P73 = 117
N_VETO_P74 = 52
N_EDGE_P74_VETO_ONLY = 32  # M 级 16 + A/N 级 16（任务书「边 +32」口径）
CELL_PRIORITY = ["T2a", "T5a", "T3", "pDm8"]

AMPS = [0.0, 0.05, 0.1]
NOISE_HZ = 1.2             # p = noise_hz*dt = 1.2*0.020 = 0.024/拍/神经元（P39/P42/P64/P70 口径）
DT = 0.020
SEED = 11
N_TARGET = 16 * 24

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

LABELS = ["W", "X", "Y", "Z"]
RANKS = (1, 2, 3, 4)
PAIRS6 = [("W", "X"), ("W", "Y"), ("W", "Z"), ("X", "Y"), ("X", "Z"), ("Y", "Z")]

CMP_NAMES = [f"C{a}{b}" for a in LABELS for b in LABELS if a != b]
M1_NAMES = [f"M1{a}" for a in LABELS]
N1_NAMES = [f"N1{a}" for a in LABELS]
P2_NAMES = [f"P2{a}{b}" for a in LABELS for b in LABELS if a != b]
Q2_NAMES = [f"Q2{a}{b}" for a in LABELS for b in LABELS if a != b]
H2_NAMES = [f"H2{a}" for a in LABELS]
N2_NAMES = [f"N2{a}" for a in LABELS]
P3_NAMES = [f"P3{a}{b}" for a in LABELS for b in LABELS if a != b]
Q3_NAMES = [f"Q3{a}{b}" for a in LABELS for b in LABELS if a != b]
H3_NAMES = [f"H3{a}" for a in LABELS]
N3_NAMES = [f"N3{a}" for a in LABELS]
M4_NAMES = [f"M4{a}" for a in LABELS]
N4_NAMES = [f"N4{a}" for a in LABELS]

IND_NAMES = [f"N{r}{a}" for r in RANKS for a in LABELS]
NAMES = (CMP_NAMES + M1_NAMES + N1_NAMES
         + P2_NAMES + Q2_NAMES + H2_NAMES + N2_NAMES
         + P3_NAMES + Q3_NAMES + H3_NAMES + N3_NAMES
         + M4_NAMES + N4_NAMES)
N_NEED = len(NAMES)
assert N_NEED == 92 and len(set(NAMES)) == 92

POS_SET = [4, 8, 12, 16]
GROUPS = [dict(idx=i, pos=dict(zip(LABELS, p)))
          for i, p in enumerate(permutations(POS_SET, 4), 1)]      # 24 组

LAYERS = [("cmp", CMP_NAMES), ("M1", M1_NAMES), ("N1", N1_NAMES),
          ("P2", P2_NAMES), ("Q2", Q2_NAMES), ("H2", H2_NAMES), ("N2", N2_NAMES),
          ("P3", P3_NAMES), ("Q3", Q3_NAMES), ("H3", H3_NAMES), ("N3", N3_NAMES),
          ("M4", M4_NAMES), ("N4", N4_NAMES)]
LAYER_DESC = {"cmp": "比较器（前提层，锁存）", "M1": "rank1 一级 AND", "N1": "rank1 二级 AND（输出）",
              "P2": "rank2 分支一级 AND", "Q2": "rank2 分支二级 AND", "H2": "rank2 一级 OR",
              "N2": "rank2 二级 OR（输出）", "P3": "rank3 分支一级 AND",
              "Q3": "rank3 分支二级 AND", "H3": "rank3 一级 OR", "N3": "rank3 二级 OR（输出）",
              "M4": "rank4 一级 AND", "N4": "rank4 二级 AND（输出）"}

# rank 块 × AND/OR 级（首翻层定位表）
BLOCKS = [
    ("rank1", [("一级 AND", M1_NAMES), ("二级 AND", N1_NAMES)]),
    ("rank2", [("分支一级 AND", P2_NAMES), ("分支二级 AND", Q2_NAMES),
               ("一级 OR", H2_NAMES), ("二级 OR", N2_NAMES)]),
    ("rank3", [("分支一级 AND", P3_NAMES), ("分支二级 AND", Q3_NAMES),
               ("一级 OR", H3_NAMES), ("二级 OR", N3_NAMES)]),
    ("rank4", [("一级 AND", M4_NAMES), ("二级 AND", N4_NAMES)]),
]


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)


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
        order.append(k) if k not in order else None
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


def run_case(fb, stim_nodes, watch, amp, steps=STEPS, stim_steps=STIM_STEPS,
             drive=DRIVE, seed=SEED):
    """跑 STEPS 步。噪声档（amp/hz）在 reset 之前设好；reset(seed) 固定噪声流。"""
    fb.gain = float(GAIN)
    fb.noise_amp = float(amp)
    fb.noise_hz = float(NOISE_HZ) if amp > 0 else 0.0
    fb.reset(seed=seed)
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
                per_step=per_step, v=v, secs=time.time() - t0,
                amp=float(amp), hz=float(fb.noise_hz))


# ────────────────────────────────────────────────────────── 语义推演
def others(a):
    return [b for b in LABELS if b != a]


def branch_pair(a, b):
    beats = [x for x in others(a) if x != b]
    return beats[0], beats[1]


def loss_pair(a, b):
    losses = [x for x in others(a) if x != b]
    return losses[0], losses[1]


def q_cont_name(a, b):
    """Q{r}{a}{b} 的连续腿比较器：C{a}{others(a)\\{b} 的第二个}（rank2/rank3 同源）。"""
    return f"C{a}{branch_pair(a, b)[1]}"


def inputs_of(nm):
    if nm[0] in "MN" and nm[1] in "14":
        r = int(nm[1])
        a = nm[2]
        o = others(a)
        if r == 1:
            return [f"C{a}{o[0]}", f"C{a}{o[1]}"] if nm[0] == "M" else [f"M1{a}", f"C{a}{o[2]}"]
        return [f"C{o[0]}{a}", f"C{o[1]}{a}"] if nm[0] == "M" else [f"M4{a}", f"C{o[2]}{a}"]
    if nm[0] in "HN" and nm[1] in "23":
        r = int(nm[1])
        a = nm[2]
        o = others(a)
        if nm[0] == "H":
            return [f"Q{r}{a}{o[0]}", f"Q{r}{a}{o[1]}"]
        return [f"H{r}{a}", f"Q{r}{a}{o[2]}"]
    if nm[0] in "PQ":
        r = int(nm[1])
        a, b = nm[2], nm[3]
        if nm[0] == "P":
            if r == 2:
                c, _ = branch_pair(a, b)
                return [f"C{b}{a}", f"C{a}{c}"]
            lc, _ = loss_pair(a, b)
            return [f"C{a}{b}", f"C{lc}{a}"]
        if r == 2:
            _, d2 = branch_pair(a, b)
            return [f"P2{a}{b}", f"C{a}{d2}"]
        _, ld = loss_pair(a, b)
        return [f"P3{a}{b}", f"C{ld}{a}"]
    return []


LEG_KIND = {W_AND: "cont", W_SPARSE: "sparse", W_OR: "or"}


def leg_spec(nm):
    """节点的一级输入腿（名字, 权重, 源类型 cont/sparse/or）—— 与 build_spec 逐条同源。"""
    if nm[0] == "C":
        return []
    if nm[0] in "MN" and nm[1] in "14":
        r = int(nm[1])
        a = nm[2]
        o = others(a)
        if r == 1:
            if nm[0] == "M":
                return [(f"C{a}{o[0]}", W_AND, "cont"), (f"C{a}{o[1]}", W_AND, "cont")]
            return [(f"M1{a}", W_SPARSE, "sparse"), (f"C{a}{o[2]}", W_AND, "cont")]
        if nm[0] == "M":
            return [(f"C{o[0]}{a}", W_AND, "cont"), (f"C{o[1]}{a}", W_AND, "cont")]
        return [(f"M4{a}", W_SPARSE, "sparse"), (f"C{o[2]}{a}", W_AND, "cont")]
    if nm[0] in "HN" and nm[1] in "23":
        r = int(nm[1])
        a = nm[2]
        o = others(a)
        if nm[0] == "H":
            return [(f"Q{r}{a}{o[0]}", W_OR, "or"), (f"Q{r}{a}{o[1]}", W_OR, "or")]
        return [(f"H{r}{a}", W_OR, "or"), (f"Q{r}{a}{o[2]}", W_OR, "or")]
    if nm[0] == "P":
        r = int(nm[1])
        a, b = nm[2], nm[3]
        if r == 2:
            c, _ = branch_pair(a, b)
            return [(f"C{b}{a}", W_AND, "cont"), (f"C{a}{c}", W_AND, "cont")]
        lc, _ = loss_pair(a, b)
        return [(f"C{a}{b}", W_AND, "cont"), (f"C{lc}{a}", W_AND, "cont")]
    if nm[0] == "Q":
        r = int(nm[1])
        a, b = nm[2], nm[3]
        if r == 2:
            _, d2 = branch_pair(a, b)
            return [(f"P2{a}{b}", W_SPARSE, "sparse"), (f"C{a}{d2}", W_AND, "cont")]
        _, ld = loss_pair(a, b)
        return [(f"P3{a}{b}", W_SPARSE, "sparse"), (f"C{ld}{a}", W_AND, "cont")]
    return []


def expect_row(g):
    pos = g["pos"]
    cmp_exp = {f"C{a}{b}": pos[a] > pos[b] for a in LABELS for b in LABELS if a != b}
    m1, n1, m4, n4 = {}, {}, {}, {}
    p2, q2, h2, n2 = {}, {}, {}, {}
    p3, q3, h3, n3 = {}, {}, {}, {}
    for a in LABELS:
        o = others(a)
        m1[f"M1{a}"] = cmp_exp[f"C{a}{o[0]}"] and cmp_exp[f"C{a}{o[1]}"]
        n1[f"N1{a}"] = m1[f"M1{a}"] and cmp_exp[f"C{a}{o[2]}"]
        m4[f"M4{a}"] = cmp_exp[f"C{o[0]}{a}"] and cmp_exp[f"C{o[1]}{a}"]
        n4[f"N4{a}"] = m4[f"M4{a}"] and cmp_exp[f"C{o[2]}{a}"]
        for b in o:
            c, d2 = branch_pair(a, b)
            p2[f"P2{a}{b}"] = cmp_exp[f"C{b}{a}"] and cmp_exp[f"C{a}{c}"]
            q2[f"Q2{a}{b}"] = p2[f"P2{a}{b}"] and cmp_exp[f"C{a}{d2}"]
            lc, ld = loss_pair(a, b)
            p3[f"P3{a}{b}"] = cmp_exp[f"C{a}{b}"] and cmp_exp[f"C{lc}{a}"]
            q3[f"Q3{a}{b}"] = p3[f"P3{a}{b}"] and cmp_exp[f"C{ld}{a}"]
        h2[f"H2{a}"] = q2[f"Q2{a}{o[0]}"] or q2[f"Q2{a}{o[1]}"]
        n2[f"N2{a}"] = h2[f"H2{a}"] or q2[f"Q2{a}{o[2]}"]
        h3[f"H3{a}"] = q3[f"Q3{a}{o[0]}"] or q3[f"Q3{a}{o[1]}"]
        n3[f"N3{a}"] = h3[f"H3{a}"] or q3[f"Q3{a}{o[2]}"]
    order = sorted(LABELS, key=lambda a: -pos[a])
    truth_rank = {a: i + 1 for i, a in enumerate(order)}
    ind = {f"N{r}{a}": truth_rank[a] == r for r in RANKS for a in LABELS}
    formula = {}
    for a in LABELS:
        formula[f"N1{a}"] = n1[f"N1{a}"]
        formula[f"N2{a}"] = n2[f"N2{a}"]
        formula[f"N3{a}"] = n3[f"N3{a}"]
        formula[f"N4{a}"] = n4[f"N4{a}"]
    match = all(ind[k] == formula[k] for k in IND_NAMES)
    return dict(cmp=cmp_exp, M1=m1, N1=n1, P2=p2, Q2=q2, H2=h2, N2=n2,
                P3=p3, Q3=q3, H3=h3, N3=n3, M4=m4, N4=n4,
                ind=ind, formula=formula, match=match,
                order=order, truth_rank=truth_rank)


def onoff(x):
    return "ON " if x else "OFF"


def on4(x):
    return " ON" if x else " ··"


def key_of(nm):
    return "cmp" if nm[0] == "C" else nm[:2]


# ────────────────────────────────────────────────────────── 主流程
def main():
    hr("═")
    log("P74  排序网络全 AND 层硬化：Q 层否决（P73 原样）+ rank1/rank4 的 M 级与 A/N 级否决")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"噪声：amp ∈ {AMPS}；noise_hz={NOISE_HZ:g} ⇒ p = {NOISE_HZ:g}×{DT:g} = {NOISE_HZ * DT:.3f}/拍/神经元；"
        f"单发恰加 +amp（P42/P64 已确认）；reset(seed={SEED}) 固定噪声流")
    log("基线接线/权重/判定逻辑逐条照抄 P73＝P72＝P47；否决层只用 W_VETO/W_NOT_LEVEL/W_NOT_SPARSE/W_Z 四个常量，零调参")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-sortveto2（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DSN):
        for _ in range(5):
            try:
                shutil.rmtree(DSN)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-sortveto2")
    os.makedirs(DSN, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DSN, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DSN, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DSN, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DSN)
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

    # ─────────────────────────────── [A2] 否决层节点名（P73 的 Q 层原样 + P74 的 M/A-N 层）
    log("\n[A2] 否决层节点名（Q 层 24 nP + nC + 1 Z（P73 原样）；新增 8 nM' + 补 2 nC）")
    NP_NAMES = [f"nP{r}{a}{b}" for r in (2, 3) for a in LABELS for b in LABELS if a != b]
    Q_ALL = [f"Q{r}{a}{b}" for r in (2, 3) for a in LABELS for b in LABELS if a != b]
    QC_OF = {q: f"nC{leg_spec(q)[1][0][1:]}" for q in Q_ALL}       # 每个 Q 的连续腿比较器
    # ── P74：rank1/rank4 的 M 级（两输入皆比较器）与 A/N 级（M 输出 + 比较器）
    MBLOCK = [(1, f"M1{a}", f"N1{a}") for a in LABELS] + [(4, f"M4{a}", f"N4{a}") for a in LABELS]
    M_ALL = [m for _, m, _ in MBLOCK]
    AN_ALL = [n for _, _, n in MBLOCK]
    M_OF_AN = {n: m for _, m, n in MBLOCK}
    NM_OF = {m: f"n{m}" for m in M_ALL}                            # nM1W … nM4Z（M 输出的深压 NOT）
    NM_NAMES = [NM_OF[m] for m in M_ALL]
    MC_OF = {m: [f"nC{s[1:]}" for s, _, _ in leg_spec(m)] for m in M_ALL}   # M 的两条连续腿（各一个 nC）
    AC_OF = {n: f"nC{leg_spec(n)[1][0][1:]}" for n in AN_ALL}      # N 的连续腿比较器（一个 nC）
    NC_Q = sorted({leg_spec(q)[1][0] for q in Q_ALL})
    NC_MN = sorted({s for m in M_ALL for s, _, _ in leg_spec(m)}
                   | {leg_spec(n)[1][0] for n in AN_ALL})
    NC_SRC = sorted(set(NC_Q) | set(NC_MN))
    NC_NAMES = [f"nC{s[1:]}" for s in NC_SRC]
    NC_NEW_SRC = sorted(set(NC_MN) - set(NC_Q))
    VETO_NAMES = NP_NAMES + NM_NAMES + NC_NAMES + ["Z"]
    ALL_NAMES = list(NAMES) + VETO_NAMES
    N_TOTAL = len(ALL_NAMES)
    log(f"    nP 24 个：{NP_NAMES[0]} … {NP_NAMES[-1]}（每个 Q 一个，吃它自己的稀疏腿 P2xy / P3xy）")
    log(f"    nM' {len(NM_NAMES)} 个：{NM_NAMES}")
    log(f"      每个 M（M1a / M4a）一个，吃它自己的输出（周期 12 = n_fire(2×W_AND)，见 [D-0c]），深压 k=13 同 nP 口径")
    log(f"    nC {len(NC_NAMES)} 个：{NC_NAMES}")
    log(f"      P73 原有 {len(NC_Q)} 个（Q 的连续腿）+ P74 补 {len(NC_NEW_SRC)} 个 "
        f"{[f'nC{s[1:]}' for s in NC_NEW_SRC]}（M 级新用到，先核对：M1/M4 的 16 条腿只多出这 2 个比较器）")
    log(f"      现在 12 个比较器全有 nC：{sorted(set(CMP_NAMES)) == NC_SRC}"
        f"（覆盖 M 级 {len({s for m in M_ALL for s, _, _ in leg_spec(m)})} 腿 + A/N 级 "
        f"{len({leg_spec(n)[1][0] for n in AN_ALL})} 腿 + Q 级 {len(NC_Q)} 腿）")
    fan = defaultdict(int)
    for q in Q_ALL:
        fan[QC_OF[q]] += 1
    for m in M_ALL:
        for c in MC_OF[m]:
            fan[c] += 1
    for n in AN_ALL:
        fan[AC_OF[n]] += 1
    log(f"      Q2ab 连续腿 = C(a)(m)、Q3ab 连续腿 = C(m)(a)（m = others(a) 去掉 b 后的第二个）"
        f"⇒ 两者不是同一个比较器，各自独立；同源按配方共享")
    log(f"      nC 出边合计 {sum(fan.values())} 条（Q {len(Q_ALL)} + M {2 * len(M_ALL)} + A/N {len(AN_ALL)}）；"
        f"每个 nC 喂 {min(fan.values())}…{max(fan.values())} 个目标")
    log(f"    Z 1 个（自持 {W_Z_SELF:+g} ⇒ duty-100 常驱，喂全部 nP/nM'/nC 的 {W_Z:+g}）")
    log(f"    合计新增节点 {len(VETO_NAMES)} ⇒ 总节点 {len(NAMES)} + {len(VETO_NAMES)} = {N_TOTAL}")
    assert (len(NP_NAMES) == 24 and len(NM_NAMES) == 8 and len(NC_NAMES) == 12
            and len(NC_NEW_SRC) == 2 and N_TOTAL == 137)

    # ─────────────────────────────── [B] 选读出节点（P47 判据逐条照抄）
    log(f"\n[B] 选 {N_NEED} 个逻辑节点（T2a，P47/P72 同序同池；与 E/I 无原生边；无自接；两两无原生边；max|w_out|<{W_MAX_OUT}）")
    log("    92 节点 ≫ KCab 池两两无原生边上限（≈22）⇒ 直接用 T2a 池（P45/P47 已验证）")
    with np.load(os.path.join(DSN, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    wmax_out = {}

    picked, cell_used, how = None, None, ""
    for ct in CELL_PRIORITY:
        members = np.flatnonzero(cell_type == ct)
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
        safe = []
        for c in cand:
            s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
            mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
            if mx < 0.130:
                wmax_out[c] = mx
                safe.append(c)
        safe.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
        log(f"    类型 {ct}：{len(members):,} 个；剔除有原生边/自接 {n_clash:,} 个；"
            f"合格 {len(cand):,} 个；其中 max|w_out|<0.130 的 {len(safe):,} 个")
        if len(safe) < N_NEED:
            log(f"      ⇒ 合格池 {len(safe)} < {N_NEED}，换下一类型")
            continue
        idx = np.asarray(safe, dtype=np.int64)
        sub = W0[idx][:, idx]
        sub.eliminate_zeros()
        conf = [set() for _ in safe]
        rows_nz, cols_nz = sub.nonzero()
        for i_nz, j_nz in zip(rows_nz, cols_nz):
            i, j = int(i_nz), int(j_nz)
            if i != j:
                conf[i].add(j)
                conf[j].add(i)
        del sub

        def greedy(order, conf=conf):
            ch, forb = [], set()
            for i in order:
                if i in forb:
                    continue
                ch.append(i)
                forb |= conf[i]
            return ch

        order0 = list(range(len(safe)))
        best = greedy(order0)
        how = "确定性贪心（P37/P47 选法）"
        rng = np.random.default_rng(7)
        for k in range(500):
            if len(best) >= N_NEED:
                break
            o = list(range(len(safe)))
            rng.shuffle(o)
            g2 = greedy(o)
            if len(g2) > len(best):
                best = g2
                how = f"随机重启第 {k + 1} 次（选法不变）"
        log(f"      贪心两两无原生边最多 {len(best)} / 需 {N_NEED}"
            + ("  ⇒ 凑齐" if len(best) >= N_NEED else "  ⇒ 不足，换下一类型"))
        if len(best) >= N_NEED:
            picked = [safe[i] for i in best[:N_NEED]]
            cell_used = ct
            break

    if picked is None:
        log(f"    ✗ 白名单内所有类型都凑不齐 {N_NEED} 个两两无原生边节点 —— 终止")
        return False
    NODE = {nm: int(v) for nm, v in zip(NAMES, picked)}
    log(f"    凑齐方式：{how}；使用类型 {cell_used}")
    for nm in NAMES[:6]:
        c = NODE[nm]
        log(f"    ⇒ {nm:<6s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}")
    log(f"    …（92 个节点全表略；与 P47 同判据同序 ⇒ 同池同选）")
    pair_free = all((edge_val(W0, NODE[NAMES[i]], NODE[NAMES[j]]) is None
                     and edge_val(W0, NODE[NAMES[j]], NODE[NAMES[i]]) is None)
                    for i in range(N_NEED) for j in range(i + 1, N_NEED))
    log(f"    {N_NEED} 节点两两无原生边：{'✓' if pair_free else '✗'}")

    # ── P73：扩池补入否决节点（先严格无原生边；不够再按极小冲突逐级放宽，每级都记账）
    log(f"\n[B2] 扩池补入 {N_TOTAL - N_NEED} 个否决节点（T2a 已用 92；按 T5a→T3→pDm8 顺序追加同一批判据）")
    n_fill = N_TOTAL - N_NEED
    picked_set = set(picked)
    pool, ct_of = [], {}
    for ct in CELL_PRIORITY:
        got = []
        for c in np.flatnonzero(cell_type == ct).tolist():
            if c in banned or c in picked_set or "sensory" in str(superclass[c]):
                continue
            if any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                   for e in chain_nodes):
                continue
            if edge_val(W0, c, c) is not None:
                continue
            s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
            mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
            if mx >= W_MAX_OUT:
                continue
            got.append(c)
        log(f"    扩池 {ct}：满足同一批判据的候选 {len(got):,} 个")
        for c in got:
            ct_of[c] = ct
        pool += got
    idx_all = np.asarray(list(picked) + pool, dtype=np.int64)
    sub = W0[idx_all][:, idx_all]
    sub.eliminate_zeros()
    confw = [dict() for _ in range(len(idx_all))]
    rnz, cnz = sub.nonzero()
    for i_nz, j_nz in zip(rnz, cnz):
        i, j = int(i_nz), int(j_nz)
        if i == j:
            continue
        w = abs(float(sub[i, j]))
        if w > confw[i].get(j, 0.0):
            confw[i][j] = w
            confw[j][i] = w
    del sub
    log(f"    候选合计 {len(pool):,} 个；冲突图（含已选 92）已建")
    sel_idx = set(range(N_NEED))
    extra = []

    def topup(tol):
        for k, c in enumerate(pool):
            if len(extra) >= n_fill:
                return
            i = N_NEED + k
            if i in sel_idx:
                continue
            if any(w >= tol and j in sel_idx for j, w in confw[i].items()):
                continue
            sel_idx.add(i)
            extra.append(c)

    for tol, note in ((1e-12, "严格两两无原生边"), (0.02, "放宽 |w_native|<0.02"),
                      (0.10, "放宽 |w_native|<0.10")):
        topup(tol)
        log(f"    补入 {len(extra):>2d}/{n_fill}（{note}）")
        if len(extra) >= n_fill:
            break
    if len(extra) < n_fill:
        log(f"    ✗ 扩池补不齐 {n_fill} 个否决节点（只补到 {len(extra)}）—— 终止")
        return False
    dist = defaultdict(int)
    for c in extra:
        dist[ct_of[c]] += 1
    log("    补入类型分布：" + "  ".join(f"{k} {v}" for k, v in dist.items()) + f"   合计 {len(extra)}")
    NODE.update({nm: int(c) for nm, c in zip(VETO_NAMES, extra)})
    assert len(NODE) == N_TOTAL == 137
    for nm in (VETO_NAMES[0], NP_NAMES[-1], NM_NAMES[0], NM_NAMES[-1], NC_NAMES[0], NC_NAMES[-1], "Z"):
        c = NODE[nm]
        log(f"    ⇒ {nm:<7s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d}")
    all_ids = [NODE[nm] for nm in ALL_NAMES]
    n_cf = sum(1 for i in range(N_TOTAL) for j in range(i + 1, N_TOTAL)
               if edge_val(W0, all_ids[i], all_ids[j]) is not None
               or edge_val(W0, all_ids[j], all_ids[i]) is not None)
    log(f"    {N_TOTAL} 节点（92 逻辑 + {len(VETO_NAMES)} 否决）残留原生边对 {n_cf} 个"
        + ("  ✓ 全无" if n_cf == 0 else "  （放宽补入带入，量级 <0.10，由 amp=0 回归门验证）"))

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DSN, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=SEED)
    blank0 = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步（未接线、amp=0）：全脑放电 {blank0:,}  "
        f"{'✓ 基线静默' if blank0 == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[NODE["CWX"]]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[CWX] {v_meas:.6f}   "
        f"（任务书 v_rest=0.772332 d=0.818731 tonic=0.14 gain=0.3 K=1.654997）")
    n_brain = int(fb.n)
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

    # 单腿几何量（[D] 的全部依据）
    v_cont = vss(W_AND)                                  # 单连续腿稳态
    delta_cont = 1.0 - v_cont
    d12 = d ** 12
    d13 = d ** 13
    e_coef = GAIN * d12 / (1 - d13)
    v_sparse_peak = v_rest + (GAIN + d * e_coef) * W_SPARSE   # 单稀疏腿脉冲峰
    delta_sparse = 1.0 - v_sparse_peak

    # 每靶假点火率：v 落在 [1-amp, 1) 内时来一发噪声就点火 ⇒ rate = p × P(charged)
    def rate_of(kind, amp, period=12):
        if amp <= 0:
            return 0.0
        pp = NOISE_HZ * DT
        base = v_cont if kind == "cont" else v_sparse_peak
        if kind == "or":
            return pp
        # 从 base 出发（无输入）逐拍衰减，数「再来一发噪声即可点火」的拍数
        k, v = 0, base
        while v + amp >= 1.0 - 1e-12 and k < 40:
            k += 1
            v = v * d + tonic
        if k == 0:
            return 0.0
        p_charged = 1.0 - (1.0 - pp) ** k
        per_step = pp * p_charged
        if kind == "sparse":
            per_step /= period           # 脉冲每 period 拍一次
        return per_step

    def p_late(kind, amp):
        return 1.0 - np.exp(-rate_of(kind, amp) * (STEPS - LATE_T))

    # ─────────────────────────────── [D] 预期（写在任何一次运行之前）
    log("\n" + "═" * 104)
    log("[D] 预期（先行；全部由单腿几何量解析算出，未读任何实测）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic + amp·1[rng<p]    decay={decay:.6f}  tonic={tonic:.4f}  "
        f"gain={GAIN:g}  p={NOISE_HZ * DT:.4f}/拍")
    log(f"    v_rest = {v_rest:.6f}    v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W    "
        f"单路连续跨阈 W > {w_single:.6f}（任务书 0.137564）")
    log("")
    log("    D-0 单腿几何量（噪声唯一能撬动的三个数）")
    log(f"      ① 单连续腿（W_AND={W_AND:g}）：v_ss = {v_cont:.6f}  ⇒ 缺口 δ_cont = 1 - v_ss = {delta_cont:.4f}")
    log(f"      ② 单稀疏腿（W_SPARSE={W_SPARSE:g}，周期 {n_fire(2 * W_AND)}）：脉冲峰 "
        f"v_peak = {v_sparse_peak:.6f}  ⇒ 缺口 δ_sparse = {delta_sparse:.4f}（只在脉冲后 1-2 拍）")
    log(f"      ③ 静息 v_rest = {v_rest:.6f}  ⇒ 单发从静息点火需 amp ≥ 1 - v_rest = {1 - v_rest:.6f}")
    log(f"      ⇒ amp=0.05 与 0.1 都 < {1 - v_rest:.4f}：噪声不能把静止神经元点着；")
    log(f"        只能撬「已经有腿托着」的节点 —— 这就是全部靶的定义")

    # ─────────────── D-0b 否决层几何量（P73 新增层的全部依据；解析算，未读实测）
    log("")
    log("    D-0b 否决层几何量（P73 唯一新增层；全部解析算出）")
    v_z_ss = vss(W_Z)
    push = GAIN * (W_Z + W_NOT_SPARSE) + tonic
    v0_hi = v_z_ss * d + push                     # 冲击拍时 nP 正处 v_ss
    v0_lo = (GAIN * W_Z + tonic) * d + push       # 冲击拍时 nP 当拍刚放电归零
    T_P = n_fire(2 * W_AND)                       # P 层稀疏源周期（= 12）

    def rec_up(v0):
        k, v = 0, v0
        while v < 1.0 and k < 80:
            v = v * d + GAIN * W_Z + tonic
            k += 1
        return k

    def rec_down(v0):
        k, v = 0, v0
        while v >= 1.0 and k < 80:
            v = v * d + GAIN * (W_Z + W_NOT_LEVEL) + tonic
            k += 1
        return k

    k_hi, k_lo = rec_up(v0_hi), rec_up(v0_lo)
    k_np = max(k_hi, k_lo)
    log(f"      ① nP（稀疏源 NOT，深压去抖）恢复拍数推导")
    log(f"         Z+{W_Z:g} 常驱 ⇒ v_ss = {v_z_ss:.6f}（duty-100）；脉冲拍再加 {GAIN * W_NOT_SPARSE:+.1f}"
        f" ⇒ 冲击拍 v = {v0_hi:.2f}（冲击时在 v_ss 上）/ {v0_lo:.2f}（当拍刚放电归零）")
    log(f"         恢复：v ← v·{d:.6f} + {GAIN * W_Z + tonic:.4f}，v ≥ 1 需 k 拍")
    log(f"         ⇒ 从 {v0_hi:.2f} 起 {k_hi} 拍 / 从 {v0_lo:.2f} 起 {k_lo} 拍 ⇒ k = {k_np}"
        f"（两种假设同解，口径稳）")
    log(f"         P 实测周期 T = {T_P} 拍（n_fire(2×{W_AND:g})）⇒ k = {k_np} ≥ T+0.5 = {T_P + 0.5:g}"
        f"  {'✓' if k_np >= T_P + 0.5 else '✗'}")
    log(f"         ⇒ 稀疏腿活着（每 {T_P} 拍脉冲一次）时 nP 永远差 1 拍被重新压下 ⇒ nP ≡ 0（否决不误伤）")
    log(f"         稀疏腿死了 ⇒ nP duty-100 放电 ⇒ Q 恒吃 {W_VETO:g}")
    log(f"      ② 连续源 NOT（电平取反，恢复 k=1 拍）")
    log(f"         源 ON 时净驱 = {W_Z + W_NOT_LEVEL:+g} ⇒ v_ss = {vss(W_Z + W_NOT_LEVEL):.4f} < 1 ⇒ nC 静默"
        f"（从 {v_z_ss:.2f} 衰到 <1 需 {rec_down(v_z_ss)} 拍；之后永久静默）")
    log(f"         源 OFF 时净驱 = {W_Z:+g} ⇒ v_ss = {v_z_ss:.4f}，1 拍内起振 ⇒ nC duty-100 ⇒ Q 恒吃 {W_VETO:g}")
    log(f"      ③ 单腿假块峰值 × 噪声上界 vs 否决后电平（余量）")
    v_q_cont = vss(W_AND)
    v_q_both = vss(W_AND + W_SPARSE)
    noise_hi = {a: a * (1 + d) for a in AMPS[1:]}          # 双连发上界（第二发在第一发衰减后叠加）
    v_veto_cont = vss(W_AND + W_VETO)
    v_veto_sparse = v_sparse_peak + GAIN * W_VETO / (1 - d)
    for kd, base, nmv, vv in (("稀疏单腿", v_sparse_peak, "nC⇒否决", v_veto_sparse),
                              ("连续单腿", v_q_cont, "nP⇒否决", v_veto_cont)):
        a05 = noise_hi[0.05]
        a10 = noise_hi[0.1]
        log(f"         {kd}：裸电平 {base:.6f}  +噪声(0.05 双连发 {a05:.4f}) = {base + a05:.6f}"
            f"  ≥1 ⇒ {'会点火' if base + a05 >= 1 else '不点'}"
            f"   +噪声(0.1 双连发 {a10:.4f}) = {base + a10:.6f} ⇒ {'会点火' if base + a10 >= 1 else '不点'}")
        log(f"           否决后 {vv:+.6f}（{nmv}）+ 噪声上界 {a10:.4f} = {vv + a10:+.6f}"
            f"  ⇒ 距阈值余量 {1.0 - vv - a10:+.4f}")
    log(f"         零噪声余量：连续 {1.0 - v_veto_cont:+.4f} / 稀疏 {1.0 - v_veto_sparse:+.4f}"
        f"  ⇒ 任何档（含 0.1）都点不着")
    log(f"         否决深度对冲：|{W_VETO:g}| = {-W_VETO:.2f} > 双活腿合计 {W_AND + W_SPARSE:.3f}"
        f"（{(-W_VETO) / (W_AND + W_SPARSE):.2f}×）⇒ 一条否决边压死任意单腿假块；"
        f"v 不夹零（v_ss={v_veto_cont:+.3f} 仍为负）")
    log(f"      ④ 双输入活跃时 nP/nC 皆 0 的确认（不误伤真 Q）")
    log(f"         nP：见 ①（脉冲每 {T_P} 拍重压，恢复 {k_np} 拍 ⇒ 永久差 1 拍）")
    log(f"         nC：见 ②（源 ON（duty-100）⇒ 净驱 {W_Z + W_NOT_LEVEL:+g} < 阈 ⇒ 永久静默）")
    log(f"         真 Q 双活腿 v_ss = {v_q_both:.6f} > 1，两条否决源皆 0 ⇒ Q 照常放电（P72 行为不变）")
    log(f"         万一 nP 偶发点火 1 拍：Q 单拍跌到 {(v_q_both * d + GAIN * W_VETO + tonic):.4f}"
        f"（<1 少放一拍），下一拍恢复 ⇒ ON=末窗有放电，仍 ON")
    log(f"      ⑤ P73 实测对照（本轮的前提，全部来自 results/p73_stdout.txt）")
    log(f"         Q 层否决已生效：0.05 档 Q2/Q3 失配 118 → 0；指示层 293 → 362；排序 0 → 8/24")
    log(f"         剩余 22 个失配全在纯 rank1/rank4 通路（N1 16/96 @0.05、N4 6/96）⇒ 正是本轮要修的对象")
    log("")
    log("    D-0c P74 新增否决层几何量（M 级 8 节点 + A/N 级 8 节点；解析算出，未读实测）")
    v_m_both = vss(2 * W_AND)                       # M 双腿（两比较器 0.103+0.103）
    v_m_one = vss(W_AND)                            # M 单腿（一个比较器）
    v_a_sparse = v_sparse_peak                      # A/N 单稀疏腿（M 输出 0.56，周期 12）
    v_veto_ss = GAIN * W_VETO / (1 - d)             # 一条否决边的稳态贡献（负）
    T_M = n_fire(2 * W_AND)                         # M 输出周期
    v0h_m = v_z_ss * d + GAIN * (W_Z + W_NOT_SPARSE) + tonic
    v0l_m = (GAIN * W_Z + tonic) * d + GAIN * (W_Z + W_NOT_SPARSE) + tonic
    k_nm = max(rec_up(v0h_m), rec_up(v0l_m))
    log(f"      ① nM'（M 输出的深压 NOT）恢复拍数：M 级 = 两条 {W_AND:g} 连续腿的 AND ⇒ 与 P 层同构，")
    log(f"         稳态 {v_m_both:.4f} ⇒ 输出周期 T_M = n_fire(2×{W_AND:g}) = {T_M}；"
        f"nM' 与 nP 同源同口径（Z+{W_Z:g} / 源{W_NOT_SPARSE:g}）")
    log(f"         恢复 k = {k_nm}（冲击拍 v = {v0h_m:.2f} / {v0l_m:.2f} 两种假设同解）"
        f"  k ≥ T_M+0.5 = {T_M + 0.5:g}：{'✓' if k_nm >= T_M + 0.5 else '✗'}")
    log(f"         ⇒ M 活着（每 {T_M} 拍一脉冲）时 nM' 永久差 1 拍 ⇒ nM' ≡ 0（不误伤真 N）；M 死 ⇒ nM' duty-100")
    log(f"      ② M 级单腿假块 vs 否决后电平（每 M 两条 nC 否决边，各 {W_VETO:g} ⇒ 稳态 {v_veto_ss:+.4f}）")
    for nmv, base in (("两腿都活（真 M，无否决）", v_m_both), ("单腿活（假块）", v_m_one)):
        log(f"         {nmv:<22s} 裸 {base:.4f} +噪声(0.05 {noise_hi[0.05]:.4f}) = {base + noise_hi[0.05]:.4f}"
            f"  +噪声(0.1 {noise_hi[0.1]:.4f}) = {base + noise_hi[0.1]:.4f}")
    log(f"         否决后（单腿靶：另一腿的比较器 OFF ⇒ 其 nC duty-100）：{v_m_one + v_veto_ss:+.4f}"
        f"  + 噪声上界 {noise_hi[0.1]:.4f} = {v_m_one + v_veto_ss + noise_hi[0.1]:+.4f}"
        f"  ⇒ 距阈值余量 {1.0 - v_m_one - v_veto_ss - noise_hi[0.1]:+.4f}")
    log(f"         真 M（两腿都活）：两条 nC 皆静默（源 ON ⇒ v_ss={vss(W_Z + W_NOT_LEVEL):.4f} < 1）⇒ 净驱不变"
        f" = {v_m_both:.4f} > 1 ⇒ 照常放电")
    log(f"      ③ A/N 级单腿假块 vs 否决后电平（两条否决边：nM' + nC，各 {W_VETO:g}）")
    v_an1 = v_a_sparse + v_veto_ss                  # 稀疏腿活、连续腿死 ⇒ nC 否决
    v_an2 = v_m_one + v_veto_ss                     # 连续腿活、M 死 ⇒ nM' 否决
    for nmv, base, vv in (("稀疏腿活（M 输出在）", v_a_sparse, v_an1),
                          ("连续腿活（M 死）", v_m_one, v_an2)):
        log(f"         {nmv:<20s} 裸 {base:.4f} 否决后 {vv:+.4f}  + 噪声上界 {noise_hi[0.1]:.4f}"
            f" = {vv + noise_hi[0.1]:+.4f}  ⇒ 余量 {1.0 - vv - noise_hi[0.1]:+.4f}")
    log(f"         两腿都死：{v_a_sparse + 2 * v_veto_ss:+.4f}（双否决）；"
        f"两腿都活：{v_a_sparse + v_m_one - v_a_sparse + v_m_both - v_m_one:.4f} 附近照常放电，两条否决源皆静默")
    log(f"      ④ 双输入活跃时不误伤（本轮最关键的一条）")
    log(f"         M：两条腿 = 两个比较器，比较器是锁存的 ⇒ 「真 M」两条 nC 必然同时静默（无时序竞争）；")
    log(f"            nC 电平取反恢复 k=1 拍 ≪ 观察窗 {STEPS - LATE_T} 拍 ⇒ 早窗过后归零")
    log(f"         N：真 N 要求 M 在放电（nM' 被压）且连续比较器 ON（nC 静默）；nM' 恢复 {k_nm} 拍 > T_M={T_M}"
        f" ⇒ 只在脉冲后 {k_nm - 1} 拍内接近阈，噪声要恰好踩在峰上才可能 1 拍点火（且不改变末窗 ON）")
    log(f"         万一 nM' 偶发点火 1 拍：N 单拍跌到 {(v_m_both * d + GAIN * W_VETO + tonic):.4f}"
        f"（<1 少放一拍），下一拍恢复 ⇒ ON=末窗有放电，仍 ON")
    log(f"      ⑤ 预期 0.05 档：判断为「384/384 + 排序 24/24」，依据四条")
    log(f"         1) 0.05 档的失配机制只有一种：单腿靶（一个腿活、另一个腿死）跨阈 —— 稀疏腿 δ="
        f"{delta_sparse:.4f} < 0.05、连续腿 δ={delta_cont:.4f} 需双连击 {noise_hi[0.05]:.4f}")
    log(f"         2) 本轮之后 6 个带否决边的 AND 层（M1/M4/N1/N4/Q2/Q3）全部硬化；P2/P3 按任务书不动接线，")
    log(f"            它们的假点火仍会发生（首翻层会落在 P2/P3），但被 Q 的连续腿否决挡在 Q 之前 ⇒ 对指示层零传导；")
    log(f"            单腿电平从 {max(v_a_sparse, v_m_one):.4f} 压到 {max(v_an1, v_an2):+.4f}（+噪声仍 ≪1）")
    log(f"         3) 噪声只做加法、不改锁存 ⇒ 假块只能「少一条腿」，不可能「补出一条腿」⇒ 机制上是封闭的")
    log(f"         4) P73 已实测：同样配方在 Q 层把 0.05 档的 118 个失配压到 0（不是部分压制）⇒ 同一配方换层应同解")
    log(f"         ⇒ 若仍不满，出错点只可能是接线（nC 复用错节点 / nM' 接错 M）而不是物理 —— 按 amp=0 门定位")
    log(f"      ⑥ 预期 0.1 档：M1 在 P73/P72 的 0.1 档是 24/24 组首翻（连续腿单发 {v_m_one + 0.1:.4f} > 1 越阈）")
    log(f"         否决后该腿被压到 {v_an2:+.4f}，+噪声 {noise_hi[0.1]:.4f} 仍 {v_an2 + noise_hi[0.1]:+.4f} ≪ 1 ⇒ 带否决的层不再塌")
    log(f"         预期首翻搬到「唯一没有否决边、只能靠下游挡」的 P2/P3 一级 AND（P2 {16}/288 量级），不传导到指示层")
    log(f"         剩余风险只剩「无否决层的 8 个 OR 节点」与比较器：OR 节点应 OFF 时 0 条活腿，"
        f"需 3 连发噪声（{(NOISE_HZ * DT) ** 3:.1e}/拍）⇒ 预期 0.1 档也接近 384，排序 ≥22/24")
    log("")
    log("    D-1 靶数量（按块分层；每块「应 OFF 但恰有 1 条活腿」的节点；由 24 组期望表解析统计）")
    for g in GROUPS:
        g["exp"] = expect_row(g)
    tgt_by_layer = defaultdict(int)
    tgt_by_kind = defaultdict(int)
    tgt_list = []
    for g in GROUPS:
        x = g["exp"]
        for nm in NAMES:
            if nm[0] == "C":
                continue
            k = key_of(nm)
            if x[k][nm]:
                continue                                     # 应 ON：不是靶
            legs = leg_spec(nm)
            live = [(i, w, kd) for i, w, kd in legs if x[key_of(i)][i]]
            if len(live) == 1:
                i, w, kd = live[0]
                tgt_by_layer[(k, kd)] += 1
                tgt_by_kind[kd] += 1
                tgt_list.append((g["idx"], nm, kd, i))
    n_tgt_total = len(tgt_list)
    log(f"      24 组合计靶 {n_tgt_total} 个（每组合计均值 {n_tgt_total / 24:.2f}）")
    log(f"        单连续腿靶 {tgt_by_kind['cont']} 个；单稀疏腿靶 {tgt_by_kind['sparse']} 个；"
        f"OR 类靶 {tgt_by_kind['or']} 个")
    log("        分层明细（层 × 腿类型）：")
    for key, nms in LAYERS:
        if key == "cmp":
            continue
        a = tgt_by_layer.get((key, "cont"), 0)
        b = tgt_by_layer.get((key, "sparse"), 0)
        c = tgt_by_layer.get((key, "or"), 0)
        if a or b or c:
            log(f"          {key:<3s} {LAYER_DESC[key]:<22s} 连续腿 {a:>3d}  稀疏腿 {b:>3d}  OR {c:>3d}"
                f"   （满编 {len(nms) * 24}）")
    log("     任务书口径对照：rank1 3 个 AND 腿 / rank2 6 个腿 / rank3 6 个腿 / rank4 3 个腿 ——")
    log("       实测靶只出现在「腿数为 1 的 AND 节点」上（腿数 0 的 AND 与 OR 层没有单腿靶）")
    log("")
    log("    D-2 单靶假点火概率（amp 档 × 腿类型；rate = p×P(charged)，末窗 100 拍）")
    for amp in AMPS[1:]:
        for kd, dl in (("cont", delta_cont), ("sparse", delta_sparse)):
            rr = rate_of(kd, amp)
            pl = p_late(kd, amp)
            single = "单发即可" if amp >= dl else "需连击（≥2 拍）"
            log(f"      amp={amp:<4g} {kd:<6s} δ={dl:.4f}  amp{'≥' if amp >= dl else '<'}δ ⇒ {single:<10s} "
                f"rate={rr:.2e}/拍  P(末窗点火)={pl:.3f}")
    log("")
    # 预测掉档：每个指示 = 其上游锥内至少一靶假点火
    pred = {}
    for amp in AMPS[1:]:
        pred_ind = {nm: 0.0 for nm in IND_NAMES}
        for g in GROUPS:
            for nm in IND_NAMES:
                cone = {nm}
                for i in inputs_of(nm):
                    cone.add(i)
                    for j in inputs_of(i):
                        cone.add(j)
                p_fail = 1.0
                for t in cone:
                    if t[0] == "C":
                        continue
                    for gi, tn, kd, _ in tgt_list:
                        if gi == g["idx"] and tn == t:
                            p_fail *= (1.0 - p_late(kd, amp))
                pred_ind[nm] += 1.0 - p_fail
        pred[amp] = sum(pred_ind.values()) / 16.0        # 每组平均掉档指示数
        log(f"    D-3 预测掉档量级 amp={amp:<4g}：平均每组掉 {pred[amp]:.2f}/16 指示 "
            f"⇒ 预测匹配 ≈ {16 * 24 - pred[amp] * 24:.0f}/384（{(1 - pred[amp] / 16) * 100:.0f}%）")
    log("      口径：P68「靶数×概率」；传导按 1 计（上游假点火 ⇒ 下游指示灯灭/亮的概率同量级）")
    log("      amp=0.05：只有稀疏腿靶（δ=0.0462 < 0.05）能单发点火，连续腿靶需双拍连击（4p²≈2.3e-3/拍）")
    log("      amp=0.1 ：连续腿靶（δ=0.0572 < 0.1）单发即点 ⇒ 几乎每个单腿靶都会假点火，指示层大面积崩塌")
    log("")
    log("")
    log("    D-3b 否决后预测（同一「靶数×概率」口径；否决层把上游锥在 Q / M / N 处截断）")
    VETOED = set(Q_ALL) | set(M_ALL) | set(AN_ALL)
    v_tgt = [t for t in tgt_list if t[1] in VETOED]
    log(f"      被否决的靶 {len(v_tgt)} 个：Q2/Q3 {sum(1 for t in v_tgt if t[1][0] == 'Q')}"
        f" + M1/M4 {sum(1 for t in v_tgt if t[1][0] == 'M')}"
        f" + N1/N4 {sum(1 for t in v_tgt if t[1][0] == 'N')}（P73 只修了 Q 的 {sum(1 for t in v_tgt if t[1][0] == 'Q')} 个）")
    rest = [t for t in tgt_list if t[1] not in VETOED]
    log(f"      仍未修的单腿靶 {len(rest)} 个：" + "  ".join(
        f"{k} {sum(1 for t in rest if key_of(t[1]) == k)}" for k in sorted({key_of(t[1]) for t in rest})))
    log("      口径变更：否决节点自身不再是靶，其上游锥也被截断 ⇒ 预测掉档 ≈ 0；")
    log("                剩下会掉的是「无否决的 P2/P3 一级 AND」—— 但它们的假点火被下游 Q 的连续腿否决挡住")
    log("                ⇒ 若实测掉档 ≠ 0，只可能是接线错（nC 复用错节点 / nM' 接错 M）或出现新靶")
    for amp in AMPS[1:]:
        tot = 0.0
        for g in GROUPS:
            for nm in IND_NAMES:
                cone, stack = {nm}, [nm]
                while stack:
                    cur = stack.pop()
                    if cur in VETOED:
                        continue                                 # 否决截断：否决节点及其上游不计
                    for i in inputs_of(cur):
                        if i not in cone:
                            cone.add(i)
                            stack.append(i)
                p_fail = 1.0
                for t in cone:
                    if t[0] == "C" or t in VETOED:
                        continue
                    for gi, tn, kd, _ in tgt_list:
                        if gi == g["idx"] and tn == t:
                            p_fail *= (1.0 - p_late(kd, amp))
                tot += 1.0 - p_fail
        log(f"      amp={amp:<4g}：预测平均掉 {tot / 24:.2f}/16 指示 ⇒ 预测匹配 ≈ {384 - tot:.0f}/384"
            f"（P73 实测 362 / 326）")
    log("      判据门槛：0.05 档 ≥380/384 且排序 ≥22/24；rank1/rank4 的 N 层失配 ≤4（P73 是 22）")

    log("    D-4 预测首翻层")
    log(f"      amp=0.05：首翻 = 稀疏腿二级 AND，即 rank1/rank4 的 N1/N4 与 rank2/3 的 Q2/Q3 ——")
    log(f"                依据：全部靶里 δ 最小的是单稀疏腿（{delta_sparse:.4f} < 0.05），"
        f"而 δ_cont={delta_cont:.4f} > 0.05 ⇒ 一级 AND（M1/M4/P2/P3）在 0.05 档只可能双拍偶发")
    log(f"      amp=0.1 ：首翻按层序退到最靠前的一级 AND（M1/M4 与 P2/P3，δ_cont={delta_cont:.4f} < 0.1 ⇒ 单发即点），")
    log("                同时稀疏腿二级 AND 也翻 ⇒ 预期「cmp 全对、一级 AND 先塌、二级/OR 随后」")
    log("      为什么 cmp 不会先翻：比较器自持 W_SELF=+30（v_ss≫1，锁存），置位/复位由 E 链 ±60 强驱动；")
    log("                噪声只加正值不改锁存态，且 OFF 比较器静息 0.7723+0.1 仍 < 1")
    log(f"      为什么 OR 层不会先翻：W_OR={W_OR:g} 单腿即 v_ss={vss(W_OR):.2f} ≫ 1 ⇒ OR 节点应 OFF 时必 0 条活腿")
    log("                （无单腿靶）⇒ 只能被上游 Q 假点火传导翻，晚于 AND 层")
    log("")
    log("    D-4b P74 对 D-4 的修正（M 级与 A/N 级也硬化后，首翻层应当无处可落）")
    log(f"      amp=0.05：P73 实测首翻落在 N1/N4（rank1 一级失配 16 + rank4 6 = 22）。本轮 N1/N4 有两条否决边：")
    log(f"                M 腿死 ⇒ nM' duty-100；连续腿死 ⇒ nC duty-100 ⇒ 单腿电平 {max(v_an1, v_an2):+.4f}，"
        f"+噪声 ≪ 1 ⇒ 预期「无失配 24/24 组」")
    log(f"                次脆的是 M1/M4（连续腿双连击 {noise_hi[0.05]:.4f} vs δ={delta_cont:.4f}）—— 本轮也已被 nC 压住")
    log(f"      amp=0.1 ：连续腿靶单发 {v_m_one + 0.1:.4f} > 1 越阈 ⇒ 若无否决必先塌；有否决后被压到 "
        f"{v_an2:+.4f} ⇒ 预期首翻仍不落在任何 AND 层")
    log(f"                读数：若 0.1 档也出现「无失配」组占多数，说明否决对两档同样有效（不是只治 0.05 的稀疏腿）")
    log("")
    log("    D-5 其它预期")
    log(f"      ① amp=0 必须是 384/384（回归门）；不过则查接线、不继续 —— 本轮最可能的三个错：")
    log("         nM' 误伤真 N（恢复拍数不够）/ nC 复用错节点（nCXY 与 CXY 对不上）/ M 级否决太深（−1.00 边际不足）")
    log(f"      ② 空白 amp=0 必须全脑 0；amp>0 空白会有「环境噪声点亮」（{n_brain:,} 个神经元里凡静息近阈者）")
    log("         ⇒ 空白段只多记不判死；读「92 判定节点被点着数」")
    log("      ③ 链外残余在 amp>0 必然 ≠ 0（噪声点亮背景神经元）⇒ 该判据只在 amp=0 档生效")
    log("      ④ one-hot 破坏：0 ON（漏报）与 ≥2 ON（互斥被打破，上游假点火）都会出现；0 ON 应显著多于 ≥2 ON")
    log("         （≥2 ON 需要同一 rank 的多条假通路同时点亮，概率更高阶）")
    log(f"      ⑤ 若 0.05 档真达 384/384 + 24/24 ⇒「全 AND 层硬化完成」：8 个 AND 层全部有否决，"
        f"噪声耐受从 <0.05 抬到 ≥0.1")
    log("")

    watch_all = E + list(I_LIST) + [NODE[nm] for nm in ALL_NAMES]
    # Z 是「常驱轨」：自持边 +30 只能维持、不能起振（自激需先从外部点一次），
    # 故与 E[0] 一起接受 T_stim 刺激起振，之后自持到末窗 ⇒ duty-100 恒驱（与比较器同一机制）
    STIM_NODES = [E[0], NODE["Z"]]

    # ─────────────────────────────── [E] 期望表
    log("\n" + "═" * 104)
    log("[E] 24 组完整期望表（{W,X,Y,Z} 对 {4,8,12,16} 全排列；[D] 推演逐组算出，先落日志）")
    log("═" * 104)
    hdr6 = "".join(f"{f'C{a}{b}':>5s}" for a, b in PAIRS6)
    hdrI = "".join(f"{n:>4s}" for n in IND_NAMES)
    log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrI} │{'真值序':>6s} {'式':>3s}")
    match_ok = True
    for g in GROUPS:
        x = g["exp"]
        p = g["pos"]
        row6 = "".join(f"{onoff(x['cmp'][f'C{a}{b}']):>5s}" for a, b in PAIRS6)
        rowI = "".join(f"{on4(x['ind'][n]):>4s}" for n in IND_NAMES)
        if not x["match"]:
            match_ok = False
        log(f"  g{g['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowI} │"
            f"{''.join(x['order']):>6s} {'✓' if x['match'] else '✗':>3s}")
    log(f"\n    公式≡真值 24/24：{'✓' if match_ok else '✗ 推演异常'}")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（P47 原值照用，零新参数）")
    log("═" * 104)
    log(f"    L1 比较器 ×12（四块共享） W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}")
    log(f"    L2/L4 一级 AND 每路 {W_AND:g}（双连续源）")
    log(f"    L3/L5 二级 AND 连续路 {W_AND:g} + 稀疏路 {W_SPARSE:g}")
    log(f"    L6 两级 OR 每路 {W_OR:g}（稀疏源）")
    log(f"    时序      观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    每组新增边 {N_EDGE_EXPECT} 条（基线 196：比较器 36 + rank1 16 + rank2 64 + rank3 64 + rank4 16）")
    log(f"    否决层 {N_VETO_P73 + N_VETO_P74} 条 = P73 {N_VETO_P73} + P74 {N_VETO_P74}：")
    log(f"      P73（Q 层，原样）：24 nP（Z+{W_Z:g} / 稀疏源{W_NOT_SPARSE:g} / →Q {W_VETO:g}）= 72"
        f" + 24 nC→Q {W_VETO:g} + 10 nC 入（Z+{W_Z:g} / 连续源{W_NOT_LEVEL:g}）= 20 + Z 自持 {W_Z_SELF:+g}")
    log(f"      P74（M/A-N 层）：8 nM'（Z+{W_Z:g} / M 输出{W_NOT_SPARSE:g}）= 16"
        f" + 2 新 nC 入（nCWX/nCXW，Z+{W_Z:g} / 连续源{W_NOT_LEVEL:g}）= 4")
    log(f"        + M 级否决 16 条（8 M × 2 nC→M {W_VETO:g}）+ A/N 级否决 16 条（8 N × nM'→N 与 nC→N {W_VETO:g}）"
        f"  ⇒ 纯否决边 {N_EDGE_P74_VETO_ONLY} 条（任务书「+32 左右」口径一致）")
    log(f"    节点 {len(NAMES)} 逻辑 + {len(VETO_NAMES)} 否决 = {N_TOTAL}；基线权重零改、零调参")

    def build_spec(g):
        pos = g["pos"]
        spec = []
        for a in LABELS:
            for b in LABELS:
                if a == b:
                    continue
                pa, pb = pos[a], pos[b]
                cn = f"C{a}{b}"
                spec += [
                    (E[pa], NODE[cn], W_SET, f"E{pa}(#{E[pa]}) → {cn} 置位 {W_SET:+g}"),
                    (E[pb], NODE[cn], W_RST, f"E{pb}(#{E[pb]}) → {cn} 复位 {W_RST:+g}"),
                    (NODE[cn], NODE[cn], W_SELF, f"{cn} → 自持（锁存）"),
                ]
        for a in LABELS:
            o = others(a)
            spec += [
                (NODE[f"C{a}{o[0]}"], NODE[f"M1{a}"], W_AND, f"C{a}{o[0]} → M1{a} {W_AND:g}"),
                (NODE[f"C{a}{o[1]}"], NODE[f"M1{a}"], W_AND, f"C{a}{o[1]} → M1{a} {W_AND:g}"),
                (NODE[f"M1{a}"], NODE[f"N1{a}"], W_SPARSE, f"M1{a} → N1{a} {W_SPARSE:g}（稀疏路）"),
                (NODE[f"C{a}{o[2]}"], NODE[f"N1{a}"], W_AND, f"C{a}{o[2]} → N1{a} {W_AND:g}（连续路）"),
            ]
            spec += [
                (NODE[f"C{o[0]}{a}"], NODE[f"M4{a}"], W_AND, f"C{o[0]}{a} → M4{a} {W_AND:g}"),
                (NODE[f"C{o[1]}{a}"], NODE[f"M4{a}"], W_AND, f"C{o[1]}{a} → M4{a} {W_AND:g}"),
                (NODE[f"M4{a}"], NODE[f"N4{a}"], W_SPARSE, f"M4{a} → N4{a} {W_SPARSE:g}（稀疏路）"),
                (NODE[f"C{o[2]}{a}"], NODE[f"N4{a}"], W_AND, f"C{o[2]}{a} → N4{a} {W_AND:g}（连续路）"),
            ]
            for b in o:
                c, d2 = branch_pair(a, b)
                spec += [
                    (NODE[f"C{b}{a}"], NODE[f"P2{a}{b}"], W_AND, f"C{b}{a} → P2{a}{b} {W_AND:g}"),
                    (NODE[f"C{a}{c}"], NODE[f"P2{a}{b}"], W_AND, f"C{a}{c} → P2{a}{b} {W_AND:g}"),
                    (NODE[f"P2{a}{b}"], NODE[f"Q2{a}{b}"], W_SPARSE,
                     f"P2{a}{b} → Q2{a}{b} {W_SPARSE:g}（稀疏路）"),
                    (NODE[f"C{a}{d2}"], NODE[f"Q2{a}{b}"], W_AND, f"C{a}{d2} → Q2{a}{b} {W_AND:g}（连续路）"),
                ]
                lc, ld = loss_pair(a, b)
                spec += [
                    (NODE[f"C{a}{b}"], NODE[f"P3{a}{b}"], W_AND, f"C{a}{b} → P3{a}{b} {W_AND:g}"),
                    (NODE[f"C{lc}{a}"], NODE[f"P3{a}{b}"], W_AND, f"C{lc}{a} → P3{a}{b} {W_AND:g}"),
                    (NODE[f"P3{a}{b}"], NODE[f"Q3{a}{b}"], W_SPARSE,
                     f"P3{a}{b} → Q3{a}{b} {W_SPARSE:g}（稀疏路）"),
                    (NODE[f"C{ld}{a}"], NODE[f"Q3{a}{b}"], W_AND, f"C{ld}{a} → Q3{a}{b} {W_AND:g}（连续路）"),
                ]
            spec += [
                (NODE[f"Q2{a}{o[0]}"], NODE[f"H2{a}"], W_OR, f"Q2{a}{o[0]} → H2{a} {W_OR:g}"),
                (NODE[f"Q2{a}{o[1]}"], NODE[f"H2{a}"], W_OR, f"Q2{a}{o[1]} → H2{a} {W_OR:g}"),
                (NODE[f"H2{a}"], NODE[f"N2{a}"], W_OR, f"H2{a} → N2{a} {W_OR:g}"),
                (NODE[f"Q2{a}{o[2]}"], NODE[f"N2{a}"], W_OR, f"Q2{a}{o[2]} → N2{a} {W_OR:g}"),
                (NODE[f"Q3{a}{o[0]}"], NODE[f"H3{a}"], W_OR, f"Q3{a}{o[0]} → H3{a} {W_OR:g}"),
                (NODE[f"Q3{a}{o[1]}"], NODE[f"H3{a}"], W_OR, f"Q3{a}{o[1]} → H3{a} {W_OR:g}"),
                (NODE[f"H3{a}"], NODE[f"N3{a}"], W_OR, f"H3{a} → N3{a} {W_OR:g}"),
                (NODE[f"Q3{a}{o[2]}"], NODE[f"N3{a}"], W_OR, f"Q3{a}{o[2]} → N3{a} {W_OR:g}"),
            ]

        # ── P73 否决层（唯一新增接线；P 层 / H,S 层 / 比较器一根线都没动）
        z = NODE["Z"]
        spec += [(z, z, W_Z_SELF, f"Z 自持（常驱源）{W_Z_SELF:+g}")]
        for a in LABELS:
            for b in LABELS:
                if a == b:
                    continue
                for r in (2, 3):
                    qn, npn = f"Q{r}{a}{b}", f"nP{r}{a}{b}"
                    p_src = leg_spec(qn)[0][0]                       # = P{r}{a}{b}（周期 12 稀疏源）
                    spec += [
                        (z, NODE[npn], W_Z, f"Z → {npn} {W_Z:+g}（常驱）"),
                        (NODE[p_src], NODE[npn], W_NOT_SPARSE,
                         f"{p_src} → {npn} {W_NOT_SPARSE:g}（深压去抖 k=13）"),
                        (NODE[npn], NODE[qn], W_VETO, f"{npn} → {qn} 否决 {W_VETO:g}"),
                    ]
                    c_src = leg_spec(qn)[1][0]                       # 该 Q 自己的连续腿比较器（duty-100）
                    ncn = f"nC{c_src[1:]}"
                    spec += [(NODE[ncn], NODE[qn], W_VETO, f"{ncn} → {qn} 否决 {W_VETO:g}")]
        for s in NC_SRC:
            ncn = f"nC{s[1:]}"
            spec += [
                (z, NODE[ncn], W_Z, f"Z → {ncn} {W_Z:+g}（常驱）"),
                (NODE[s], NODE[ncn], W_NOT_LEVEL,
                 f"{s} → {ncn} {W_NOT_LEVEL:g}（电平取反，源 ON ⇒ nC 静默，恢复 k=1 拍）"),
            ]

        # ── P74 否决层（rank1/rank4 的 M 级 + A/N 级；Q 层 / P 层 / H,S 层 / 比较器一根线都没动）
        for m in M_ALL:
            nmn = NM_OF[m]
            spec += [
                (z, NODE[nmn], W_Z, f"Z → {nmn} {W_Z:+g}（常驱）"),
                (NODE[m], NODE[nmn], W_NOT_SPARSE,
                 f"{m} → {nmn} {W_NOT_SPARSE:g}（深压去抖 k=13，M 输出周期 12）"),
            ]
            for ncn in MC_OF[m]:                                  # M 的两条连续腿，各一票否决
                spec += [(NODE[ncn], NODE[m], W_VETO,
                          f"{ncn} → {m} 否决（M 任一腿死 ⇒ 静默）{W_VETO:g}")]
        for n in AN_ALL:                                          # A/N 级：稀疏腿走 nM'，连续腿走 nC
            m = M_OF_AN[n]
            nmn = NM_OF[m]
            spec += [
                (NODE[nmn], NODE[n], W_VETO, f"{nmn} → {n} 否决（M 腿死 ⇒ 静默）{W_VETO:g}"),
                (NODE[AC_OF[n]], NODE[n], W_VETO,
                 f"{AC_OF[n]} → {n} 否决（连续腿死 ⇒ 静默）{W_VETO:g}"),
            ]
        return spec

    # ─────────────────────────────── 执行器
    def prep_group(g):
        """接线 → 写盘 → 加载 → CSC 回读；返回 (fb, n_new, nnz_ok, csc_ok)。"""
        spec, merged = dedupe_spec(build_spec(g))
        for pre, post, w, labs in merged:
            log(f"     ⚠ 合并同 (post,pre) 的边：{labs} ⇒ W[{post}, {pre}] 净 {w:+g}")
        spec = [(a, b, c, l) for a, b, c, l in spec if abs(c) >= 1e-12]
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     边 {len(spec)} 条（期望 {N_EDGE_EXPECT}）；nnz 自检 {BASE_NNZ:,} + {n_new} = "
            f"{BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  {'✓' if nnz_ok else '✗'}")
        sz = save_W(DSN, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB")
        fb = load_fb(DSN, f"组{g['idx']:02d}")
        bad = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            want = (edge_val(W0, pre, post) or 0.0) + w
            if not (isinstance(got, float) and abs(got - want) < 1e-4):
                bad.append((lab, got, want))
        log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad)}")
        return fb, n_new, nnz_ok, (not bad)

    def node_recs(r):
        """run_case 的原始记录 → {节点名: 判定记录}（score 用）。"""
        out = {}
        for nm in NAMES:
            n = NODE[nm]
            late = [t for t in r["times"][n] if t >= LATE_T]
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], first=r["first"][n], times=r["times"][n])
        return out

    def score(g, rr):
        x = g["exp"]
        m = {nm: rr[nm]["on"] for nm in NAMES}
        ind_bad = [k for k in IND_NAMES if m[k] != x["ind"][k]]
        rank_on = {rr: [a for a in LABELS if m[f"N{rr}{a}"]] for rr in RANKS}
        elem_on = {a: [rr for rr in RANKS if m[f"N{rr}{a}"]] for a in LABELS}
        rank_oh = sum(1 for rr in RANKS if len(rank_on[rr]) == 1)
        elem_once = sum(1 for a in LABELS if len(elem_on[a]) == 1)
        layer_bad = {key: [nm for nm in nms if m[nm] != x[key][nm]] for key, nms in LAYERS}
        first_flip = None
        for key, _ in LAYERS:
            if layer_bad[key]:
                first_flip = key
                break
        cmp_bad = layer_bad["cmp"]
        pred_order = [(rank_on[rr][0] if len(rank_on[rr]) == 1 else "?") for rr in RANKS]
        return dict(on=m, ind_bad=ind_bad, rank_on=rank_on, elem_on=elem_on,
                    rank_oh=rank_oh, elem_once=elem_once, layer_bad=layer_bad,
                    first_flip=first_flip, cmp_bad=cmp_bad, pred_order=pred_order,
                    ok_sort=("".join(pred_order) == "".join(x["order"])))

    def veto_diag(x, r):
        """[D-0b ④] 的实测版：真 Q（应 ON）在末窗是否被自家 nP/nC 误伤；假 Q 是否被压住。"""
        q_true = [q for q in Q_ALL if x["Q2" if q[1] == "2" else "Q3"][q]]
        harm = [q for q in q_true
                if any(t >= LATE_T for t in r["times"][NODE["nP" + q[1:]]])
                or any(t >= LATE_T for t in r["times"][NODE[QC_OF[q]]])]
        q_false = [q for q in Q_ALL if q not in q_true]
        supp = [q for q in q_false
                if any(t >= LATE_T for t in r["times"][NODE["nP" + q[1:]]])
                or any(t >= LATE_T for t in r["times"][NODE[QC_OF[q]]])]
        nz = sum(1 for nm in VETO_NAMES if r["counts"][NODE[nm]] > 0)
        return len(q_true), len(harm), harm, len(q_false), len(supp), nz

    def mn_diag(x, r):
        """P74 否决自检（[D-0c] ④ 的实测版）：M 级（两条 nC）与 A/N 级（nM' + nC）的误伤/压制。"""
        def late(nm):
            return any(t >= LATE_T for t in r["times"][NODE[nm]])

        m_true = [m for m in M_ALL if x["M1" if m[1] == "1" else "M4"][m]]
        m_harm = [m for m in m_true if any(late(c) for c in MC_OF[m])]
        m_false = [m for m in M_ALL if m not in m_true]
        m_supp = [m for m in m_false if any(late(c) for c in MC_OF[m])]
        n_true = [n for n in AN_ALL if x["N1" if n[1] == "1" else "N4"][n]]
        n_harm = [n for n in n_true if late(NM_OF[M_OF_AN[n]]) or late(AC_OF[n])]
        n_false = [n for n in AN_ALL if n not in n_true]
        n_supp = [n for n in n_false if late(NM_OF[M_OF_AN[n]]) or late(AC_OF[n])]
        nm_fire = sum(1 for m in M_ALL if r["counts"][NODE[NM_OF[m]]] > 0)
        return dict(mt=len(m_true), mh=m_harm, mf=len(m_false), ms=len(m_supp),
                    nt=len(n_true), nh=n_harm, nf=len(n_false), ns=len(n_supp), nmf=nm_fire)

    def mn_diag_line(tag, md):
        log(f"     {tag} M/A-N 否决自检：真 M 无误伤 {md['mt'] - len(md['mh'])}/{md['mt']}"
            f"{'' if not md['mh'] else ' ' + str(md['mh'][:4])}；假 M 被压 {md['ms']}/{md['mf']}；"
            f"真 N 无误伤 {md['nt'] - len(md['nh'])}/{md['nt']}"
            f"{'' if not md['nh'] else ' ' + str(md['nh'][:4])}；假 N 被压 {md['ns']}/{md['nf']}；"
            f"nM' 活跃 {md['nmf']}/{len(NM_NAMES)}")

    # ═══════════════════════════════ [G] 回归门（amp=0）→ 噪声主实验
    log("\n" + "═" * 104)
    log("[G] 回归门 amp=0（须 384/384）+ 噪声主实验 amp∈{0.05, 0.1}")
    log("═" * 104)
    CELL = {}          # (gidx, amp) -> dict
    BLANK = {}         # amp -> dict
    gates = []
    t_start = time.time()

    for g in GROUPS:
        log(f"\n  ── 组 g{g['idx']:02d}  W=E{g['pos']['W']} X=E{g['pos']['X']} "
            f"Y=E{g['pos']['Y']} Z=E{g['pos']['Z']}  真值序 {''.join(g['exp']['order'])}")
        fb, n_new, nnz_ok, csc_ok = prep_group(g)

        # 空白三档（只在 g01 的接线上做，一次给齐 amp=0/0.05/0.1）
        if g["idx"] == 1:
            for amp in AMPS:
                rb = run_case(fb, [], watch_all, amp)
                lit = [nm for nm in NAMES if rb["counts"][NODE[nm]] > 0]
                late_lit = [nm for nm in NAMES if any(t >= LATE_T for t in rb["times"][NODE[nm]])]
                ind_on = [nm for nm in IND_NAMES if any(t >= LATE_T for t in rb["times"][NODE[nm]])]
                BLANK[amp] = dict(total=rb["total"], lit=len(lit), late_lit=len(late_lit),
                                  ind_on=len(ind_on), ind_names=ind_on, secs=rb["secs"],
                                  resid_note=rb["total"])
                log(f"     空白 amp={amp:<4g}：全脑 {rb['total']:,}  92 判定节点被点着 "
                    f"{len(lit)} 个（末窗 {len(late_lit)} 个）  指示层被点着 {len(ind_on)}/16"
                    f"{'  ' + str(ind_on) if ind_on else ''}  耗时 {rb['secs']:.1f}s")
            # 空白之后噪声参数被改过，下一档 run_case 会重设

        amp0 = run_case(fb, STIM_NODES, watch_all, 0.0)
        rec0 = node_recs(amp0)
        s0 = score(g, rec0)
        log(f"     amp=0 ：全脑 {amp0['total']:,}  指示匹配 {16 - len(s0['ind_bad'])}/16  "
            f"one-hot {s0['rank_oh']}/4  元素 once {s0['elem_once']}/4  "
            f"比较器失配 {len(s0['cmp_bad'])}  耗时 {amp0['secs']:.1f}s")
        vd = veto_diag(g["exp"], amp0)
        log(f"     amp=0 否决自检：真 Q {vd[0]} 个 / 末窗被 nP-nC 误伤 {vd[1]} 个"
            f"{'' if not vd[2] else ' ' + str(vd[2][:6])}；应 OFF 的 Q {vd[3]} 个 / 被否决压住 {vd[4]} 个；"
            f"否决节点活跃 {vd[5]}/{len(VETO_NAMES)}")
        mn_diag_line("amp=0", mn_diag(g["exp"], amp0))
        if amp0["counts"][NODE["Z"]] == 0:
            log("     ✗ Z 常驱轨未起振（否决层等于不存在）—— 先修起振，不继续")
            del fb
            gc.collect()
            return False
        if s0["ind_bad"] or s0["rank_oh"] != 4 or s0["elem_once"] != 4 or s0["cmp_bad"]:
            log(f"     ✗✗ amp=0 未达 384/384（本组 {16 - len(s0['ind_bad'])}/16）—— 先查接线，不继续")
            log(f"        失配指示 {s0['ind_bad']}")
            for key, nms in LAYERS:
                if s0["layer_bad"][key]:
                    log(f"        首翻层 {key}（{LAYER_DESC[key]}）失配 {s0['layer_bad'][key]}")
                    break
            qbad = s0["layer_bad"].get("Q2", []) + s0["layer_bad"].get("Q3", [])
            if qbad:
                log("        Q 层专项（定位「nP/nC 误伤 / 否决太深 / 共享 nC 接错」）：")
                for q in qbad[:8]:
                    npn, ncn = "nP" + q[1:], QC_OF[q]
                    exp_on = g["exp"]["Q2" if q[1] == "2" else "Q3"][q]
                    log(f"          {q}: 应 {'ON' if exp_on else 'OFF'} 实 {'ON' if s0['on'][q] else 'OFF'}  "
                        f"{npn} 放电 {amp0['counts'][NODE[npn]]:>3d}（末窗 "
                        f"{sum(1 for t in amp0['times'][NODE[npn]] if t >= LATE_T):>3d}）  "
                        f"{ncn} 放电 {amp0['counts'][NODE[ncn]]:>3d}（末窗 "
                        f"{sum(1 for t in amp0['times'][NODE[ncn]] if t >= LATE_T):>3d}）")
                log("        读法：应 ON 而 nP 末窗仍放电 ⇒ 稀疏腿 NOT 压太死或 k 太小；"
                    "应 ON 而 nC 末窗仍放电 ⇒ 连续源 NOT 深度不足/共享接错")
            mnbad = (s0["layer_bad"].get("M1", []) + s0["layer_bad"].get("M4", [])
                     + s0["layer_bad"].get("N1", []) + s0["layer_bad"].get("N4", []))
            if mnbad:
                log("        M/A-N 层专项（定位「nM' 误伤真 N / nC 复用错节点 / M 级否决太深」）：")
                for g2 in mnbad[:8]:
                    kk = key_of(g2)
                    exp_on = g["exp"][kk][g2]
                    lc = [f"{c} 末窗 {sum(1 for t in amp0['times'][NODE[c]] if t >= LATE_T):>3d}"
                          for c in (MC_OF[g2] if g2[0] == "M" else [AC_OF[g2]])]
                    extra = ("" if g2[0] == "M"
                             else f"  {NM_OF[M_OF_AN[g2]]} 末窗 "
                                  f"{sum(1 for t in amp0['times'][NODE[NM_OF[M_OF_AN[g2]]]] if t >= LATE_T):>3d}")
                    log(f"          {g2}: 应 {'ON' if exp_on else 'OFF'} 实 {'ON' if s0['on'][g2] else 'OFF'}  "
                        f"{'  '.join(lc)}{extra}")
                log("        读法：应 ON 而 nM' 末窗仍放电 ⇒ M 输出 NOT 压太死/接错 M；"
                    "应 ON 而 nC 末窗仍放电 ⇒ nC 复用节点与 CXY 对不上")
            log("        接线自查：本脚本 build_spec 逐条照抄 p47_sort.py；"
                "若此处失败，说明 P47 的选池/权重前提在本目录不成立")
            gates.append((g["idx"], False))
            del fb
            gc.collect()
            log(f"\n  ⛔ 回归门未过（组 g{g['idx']:02d}）—— 终止，不进入噪声档")
            return False
        gates.append((g["idx"], True))
        CELL[(g["idx"], 0.0)] = dict(res=amp0, s=s0, n_new=n_new, nnz_ok=nnz_ok, csc_ok=csc_ok)

        for amp in AMPS[1:]:
            r = run_case(fb, STIM_NODES, watch_all, amp)
            rec = node_recs(r)
            s = score(g, rec)
            CELL[(g["idx"], amp)] = dict(res=r, s=s, rec=rec, n_new=n_new,
                                        nnz_ok=nnz_ok, csc_ok=csc_ok)
            hot = {rr: len(s["rank_on"][rr]) for rr in RANKS}
            once = {a: len(s["elem_on"][a]) for a in LABELS}
            ff = s["first_flip"] or "—"
            log(f"     amp={amp:<4g}：全脑 {r['total']:,}  指示 {'|'.join('1' if s['on'][n] else '0' for n in IND_NAMES)}"
                f"  匹配 {16 - len(s['ind_bad'])}/16  hot {''.join(str(hot[rr]) for rr in RANKS)}"
                f"  once {''.join(str(once[a]) for a in LABELS)}  首翻 {ff}  耗时 {r['secs']:.1f}s")
            vd = veto_diag(g["exp"], r)
            log(f"     amp={amp:<4g} 否决自检：误伤真 Q {vd[1]}/{vd[0]}；压住假 Q {vd[4]}/{vd[3]}；"
                f"活跃否决节点 {vd[5]}/{len(VETO_NAMES)}")
            mn_diag_line(f"amp={amp:<4g}", mn_diag(g["exp"], r))
        del fb
        gc.collect()
        log(f"     （累计 {time.time() - t_start:.0f}s）")

    # ═══════════════════════════════ [H] 三档匹配数表
    log("\n" + "═" * 104)
    log("[H] 三档匹配数表（指示 /384 与逐 rank /96；one-hot /96；元素 once /96；比较器 /288；完整排序 /24）")
    log("═" * 104)
    log(f"  {'amp':>6s} │ {'指示/384':>9s} {'rank1/96':>8s} {'rank2/96':>8s} {'rank3/96':>8s} {'rank4/96':>8s} │"
        f" {'onehot/96':>9s} {'once/96':>7s} {'cmp/288':>7s} {'排序/24':>7s}")
    SUMMARY = {}
    for amp in AMPS:
        ind = sum(16 - len(CELL[(g['idx'], amp)]["s"]["ind_bad"]) for g in GROUPS)
        per_rank = {}
        for rr in RANKS:
            hit = 0
            for g in GROUPS:
                s = CELL[(g["idx"], amp)]["s"]
                hit += sum(1 for a in LABELS if s["on"][f"N{rr}{a}"] == g["exp"]["ind"][f"N{rr}{a}"])
            per_rank[rr] = hit
        oh = sum(CELL[(g["idx"], amp)]["s"]["rank_oh"] for g in GROUPS)
        once = sum(CELL[(g["idx"], amp)]["s"]["elem_once"] for g in GROUPS)
        cmpH = sum(12 - len(CELL[(g["idx"], amp)]["s"]["cmp_bad"]) for g in GROUPS)
        srt = sum(1 for g in GROUPS if CELL[(g["idx"], amp)]["s"]["ok_sort"])
        SUMMARY[amp] = dict(ind=ind, rank=per_rank, oh=oh, once=once, cmp=cmpH, sort=srt)
        log(f"  {amp:>6g} │ {ind:>9d} {per_rank[1]:>8d} {per_rank[2]:>8d} {per_rank[3]:>8d} "
            f"{per_rank[4]:>8d} │ {oh:>9d} {once:>7d} {cmpH:>7d} {srt:>7d}")
    log("\n  逐组明细（每格 16 指示判定 1/0、匹配数、hot/once、首翻层）")
    log(f"  {'组':<5s}" + "".join(f"{f'amp={a:g}':>26s}" for a in AMPS))
    for g in GROUPS:
        cells = []
        for amp in AMPS:
            s = CELL[(g["idx"], amp)]["s"]
            pat = "".join("1" if s["on"][n] else "0" for n in IND_NAMES)
            cells.append(f"{pat} {16 - len(s['ind_bad']):>2d} h{s['rank_oh']} o{s['elem_once']} "
                         f"{s['first_flip'] or '—':>4s}")
        log(f"  g{g['idx']:<3d}" + "".join(f"{c:>26s}" for c in cells))

    # ═══════════════════════════════ [I] 首翻层定位
    log("\n" + "═" * 104)
    log("[I] 首翻层定位（按 layer 顺序取第一个有失配的层；并按 rank 块 × AND/OR 级统计失配）")
    log("═" * 104)
    for amp in AMPS:
        cnt = defaultdict(int)
        for g in GROUPS:
            ff = CELL[(g["idx"], amp)]["s"]["first_flip"]
            cnt[ff or "无失配"] += 1
        log(f"\n  amp={amp:g} 首翻层分布（24 组）")
        for key, _ in LAYERS:
            if cnt.get(key):
                log(f"    {key:<4s} {LAYER_DESC[key]:<24s} {cnt[key]:>3d} 组")
        if cnt.get("无失配"):
            log(f"    {'—':<4s} {'无失配':<24s} {cnt['无失配']:>3d} 组")
        log(f"  amp={amp:g} 块 × 级失配（分子 = 失配节点数，分母 = 24 组 × 该级节点数；括号内为出现失配的组数）")
        for blk, levels in BLOCKS:
            for lname, nms in levels:
                tot = sum(len(CELL[(g["idx"], amp)]["s"]["layer_bad"][key_of(nms[0])])
                          for g in GROUPS)
                ng = sum(1 for g in GROUPS
                         if CELL[(g["idx"], amp)]["s"]["layer_bad"][key_of(nms[0])])
                log(f"    {blk:<6s} {lname:<12s} {tot:>4d}/{24 * len(nms):<4d}  ({ng:>2d}/24 组)"
                    f"   {'█' * min(40, ng)}")

    # ═══════════════════════════════ [I-b] Q 层失配（核心判据 4）
    log("\n" + "═" * 104)
    log("[I-b] Q 层（rank2/rank3 二级 AND）+ rank1/rank4 二级 AND 失配 —— P74 的核心判据")
    log("═" * 104)
    QSTAT = {}
    log(f"  {'amp':>6s} │ {'Q2/288':>8s} {'Q3/288':>8s} {'合计/576':>9s} │ {'P2/288':>8s} {'P3/288':>8s}"
        f" │ {'N1/96':>7s} {'N4/96':>7s} {'M1/96':>7s} {'M4/96':>7s} 备注")
    for amp in AMPS:
        q2 = sum(len(CELL[(g["idx"], amp)]["s"]["layer_bad"]["Q2"]) for g in GROUPS)
        q3 = sum(len(CELL[(g["idx"], amp)]["s"]["layer_bad"]["Q3"]) for g in GROUPS)
        p2 = sum(len(CELL[(g["idx"], amp)]["s"]["layer_bad"]["P2"]) for g in GROUPS)
        p3 = sum(len(CELL[(g["idx"], amp)]["s"]["layer_bad"]["P3"]) for g in GROUPS)
        n1 = sum(len(CELL[(g["idx"], amp)]["s"]["layer_bad"]["N1"]) for g in GROUPS)
        n4 = sum(len(CELL[(g["idx"], amp)]["s"]["layer_bad"]["N4"]) for g in GROUPS)
        m1 = sum(len(CELL[(g["idx"], amp)]["s"]["layer_bad"]["M1"]) for g in GROUPS)
        m4 = sum(len(CELL[(g["idx"], amp)]["s"]["layer_bad"]["M4"]) for g in GROUPS)
        QSTAT[amp] = dict(q2=q2, q3=q3, tot=q2 + q3, p2=p2, p3=p3, n1=n1, n4=n4, m1=m1, m4=m4)
        ref = "  P73 同档 N1 16 + N4 6 = 22" if amp == 0.05 else ""
        log(f"  {amp:>6g} │ {q2:>8d} {q3:>8d} {q2 + q3:>9d} │ {p2:>8d} {p3:>8d} │ "
            f"{n1:>7d} {n4:>7d} {m1:>7d} {m4:>7d}{ref}")
    log(f"\n  首翻层是否从 Q 转移（判据 6）")
    for amp in AMPS:
        cnt = defaultdict(int)
        for g in GROUPS:
            ff = CELL[(g["idx"], amp)]["s"]["first_flip"]
            if ff:
                cnt[ff] += 1
        qfirst = cnt.get("Q2", 0) + cnt.get("Q3", 0)
        log(f"    amp={amp:<4g} 首翻 {dict(cnt) if cnt else '无失真'}   其中 Q 层首翻 {qfirst} 组"
            + ("  ⇒ Q 已不是首翻层" if amp > 0 and qfirst == 0 else ""))

    # ═══════════════════════════════ [J] one-hot 破坏统计
    log("\n" + "═" * 104)
    log("[J] one-hot 破坏统计（每 rank：0 ON = 漏报；≥2 ON = 互斥被打破）")
    log("═" * 104)
    log(f"  {'amp':>6s} │ " + " ".join(f"{f'rank{r}':>18s}" for r in RANKS))
    for amp in AMPS:
        cells = []
        for rr in RANKS:
            n0 = sum(1 for g in GROUPS if len(CELL[(g["idx"], amp)]["s"]["rank_on"][rr]) == 0)
            n2 = sum(1 for g in GROUPS if len(CELL[(g["idx"], amp)]["s"]["rank_on"][rr]) >= 2)
            cells.append(f"0ON {n0:>2d} ≥2ON {n2:>2d}   ")
        log(f"  {amp:>6g} │ " + " ".join(f"{c:>18s}" for c in cells))
    for amp in AMPS[1:]:
        bad0 = [(g["idx"], [rr for rr in RANKS if len(CELL[(g["idx"], amp)]["s"]["rank_on"][rr]) == 0])
                for g in GROUPS]
        bad2 = [(g["idx"], [rr for rr in RANKS if len(CELL[(g["idx"], amp)]["s"]["rank_on"][rr]) >= 2])
                for g in GROUPS]
        bad0 = [(i, v) for i, v in bad0 if v]
        bad2 = [(i, v) for i, v in bad2 if v]
        log(f"\n  amp={amp:g} 0 ON 的组 {len(bad0)}：{bad0 if bad0 else '无'}")
        log(f"  amp={amp:g} ≥2 ON 的组 {len(bad2)}：{bad2 if bad2 else '无'}")
        ne = [(g["idx"], {a: len(CELL[(g["idx"], amp)]["s"]["elem_on"][a]) for a in LABELS
                          if len(CELL[(g["idx"], amp)]["s"]["elem_on"][a]) != 1}) for g in GROUPS]
        ne = [(i, v) for i, v in ne if v]
        log(f"  amp={amp:g} 元素 once 破坏的组 {len(ne)}：{ne if ne else '无'}")

    # ═══════════════════════════════ [K] 空白 + 自检
    log("\n" + "═" * 104)
    log("[K] 空白三档（g01 接线、不刺激）+ nnz 自检 / CSC 回读")
    log("═" * 104)
    for amp in AMPS:
        b = BLANK[amp]
        log(f"  空白 amp={amp:<4g}：全脑 {b['total']:,}  92 判定节点被点着 {b['lit']}（末窗 {b['late_lit']}）"
            f"  指示层 {b['ind_on']}/16 {'（环境噪声偶发点亮，多记不判死）' if amp > 0 and b['ind_on'] else ''}")
    n_new_all = sorted({CELL[k]["n_new"] for k in CELL})
    nnz_all = all(CELL[k]["nnz_ok"] for k in CELL)
    csc_all = all(CELL[k]["csc_ok"] for k in CELL)
    log(f"\n  spec 边 {N_EDGE_EXPECT} 条（196 基线 + {N_EDGE_EXPECT - 196} 否决）；每组新建 {n_new_all}"
        f"  nnz 自检（BASE_NNZ+n_new）全过：{'✓' if nnz_all else '✗'}"
        f"  CSC 回读全一致（24 组 × {N_EDGE_EXPECT} 条）：{'✓' if csc_all else '✗'}")
    log("  链外残余：amp=0 档应全 0（P47 判据）；amp>0 档残余 ≠ 0 是噪声点亮背景神经元所致"
        "（不作失败判据）")
    for amp in AMPS:
        resid = []
        for g in GROUPS:
            r = CELL[(g["idx"], amp)]["res"]
            e_sum = sum(r["counts"][e] for e in E)
            i_sum = sum(r["counts"][i] for i in I_LIST)
            n_sum = sum(r["counts"][n] for n in NODE.values())
            resid.append(r["total"] - e_sum - i_sum - n_sum)
        log(f"    amp={amp:<4g} 链外残余：min {min(resid):,}  max {max(resid):,}  "
            f"中位 {int(np.median(resid)):,}")

    # ═══════════════════════════════ [L] 判定
    log("\n" + "═" * 104)
    log("[L] 判定与结论")
    log("═" * 104)
    log(f"  判据1 回归门 amp=0：384/384 "
        f"{'✓（24 组全过）' if SUMMARY[0.0]['ind'] == 384 else '✗ ' + str(SUMMARY[0.0]['ind'])}"
        f"   one-hot {SUMMARY[0.0]['oh']}/96   once {SUMMARY[0.0]['once']}/96   "
        f"cmp {SUMMARY[0.0]['cmp']}/288   排序 {SUMMARY[0.0]['sort']}/24")
    for amp in AMPS[1:]:
        S = SUMMARY[amp]
        drop = 384 - S["ind"]
        log(f"  判据 amp={amp:<4g}：指示 {S['ind']}/384（掉 {drop}，{drop / 384 * 100:.1f}%）  "
            f"逐 rank {S['rank'][1]}/{S['rank'][2]}/{S['rank'][3]}/{S['rank'][4]} (各 /96)  "
            f"one-hot {S['oh']}/96  once {S['once']}/96  cmp {S['cmp']}/288  排序 {S['sort']}/24")
    log("\n  预测 vs 实测（[D-3] 口径）")
    for amp in AMPS[1:]:
        predN = 16 * 24 - pred[amp] * 24
        log(f"    amp={amp:<4g} 预测匹配 ≈{predN:.0f}/384   实测 {SUMMARY[amp]['ind']}/384   "
            f"偏差 {SUMMARY[amp]['ind'] - predN:+.0f}")
    log("\n  首翻层实测（[I] 汇总）")
    for amp in AMPS:
        cnt = defaultdict(int)
        for g in GROUPS:
            cnt[CELL[(g["idx"], amp)]["s"]["first_flip"] or "无失配"] += 1
        top = sorted(cnt.items(), key=lambda kv: -kv[1])
        log(f"    amp={amp:<4g} " + "  ".join(f"{k}×{v}" for k, v in top))
    # ═══════════════════════════════ [M] 判据（P74 七条，按任务书逐条）
    log("")
    log("[M] 判据（按任务书逐条；数值全部来自上面各段实测）")
    hr("─")
    S0 = SUMMARY[0.0]
    c1 = True
    c2 = (S0["ind"] == 384 and S0["oh"] == 96 and S0["once"] == 96)
    c3 = (SUMMARY[0.05]["ind"] >= 380 and SUMMARY[0.05]["sort"] >= 22)
    n1n4_05 = QSTAT[0.05]["n1"] + QSTAT[0.05]["n4"]
    c4 = n1n4_05 <= 4
    c5 = SUMMARY[0.1]["sort"]
    log(f"  1 [D] 先行：{'✓' if c1 else '✗'}（[D-0c] M/A-N 否决层几何量 + [D-3b] 否决后预测，"
        f"均在任何一次运行之前落日志）")
    log(f"  2 amp=0 回归：指示 {S0['ind']}/384  one-hot {S0['oh']}/96  once {S0['once']}/96  "
        f"排序 {S0['sort']}/24  {'✓' if c2 else '✗'}")
    log(f"  3 amp=0.05 指示层 {SUMMARY[0.05]['ind']}/384 ≥ 380 且排序 {SUMMARY[0.05]['sort']}/24 ≥ 22："
        f"{'✓' if c3 else '✗'}（P73：362/384 + 8/24）")
    log(f"  4 rank1/rank4 的 N 层失配 {n1n4_05}（N1 {QSTAT[0.05]['n1']}/96 + N4 {QSTAT[0.05]['n4']}/96）≤ 4："
        f"{'✓' if c4 else '✗'}（P73：22）")
    log(f"  5 amp=0.1 档如实报：指示 {SUMMARY[0.1]['ind']}/384  排序 {SUMMARY[0.1]['sort']}/24"
        f"（P73：326/384 + 0/24）—— 排序 ≥1/24：{'✓' if c5 >= 1 else '✗'}")
    qf05 = sum(1 for g in GROUPS if (CELL[(g["idx"], 0.05)]["s"]["first_flip"] or "") in ("Q2", "Q3"))
    mnf05 = sum(1 for g in GROUPS
                if (CELL[(g["idx"], 0.05)]["s"]["first_flip"] or "") in ("M1", "M4", "N1", "N4"))
    log(f"  6 首翻层：amp=0.05 首翻落在 Q2/Q3 的组 {qf05}/24；落在 M1/M4/N1/N4 的组 {mnf05}/24；"
        f"无失配组 {sum(1 for g in GROUPS if CELL[(g['idx'], 0.05)]['s']['first_flip'] is None)}/24")
    if SUMMARY[0.05]["sort"] == 24 and SUMMARY[0.05]["ind"] == 384:
        log("    ⇒ 0.05 档 384/384 + 排序 24/24 达成 ⇒ **全 AND 层硬化完成**：8 个 AND 层零传导")
        log("       （M1/M4/N1/N4/Q2/Q3 直接带否决边；P2/P3 不带否决但被 Q 的连续腿否决截断）")
        log(f"       噪声耐受从 P72 的 <0.05 抬到 ≥0.1（0.1 档实测 {SUMMARY[0.1]['ind']}/384、排序 {SUMMARY[0.1]['sort']}/24）")
    elif SUMMARY[0.05]["sort"] >= 22:
        log(f"    ⇒ 排序 {SUMMARY[0.05]['sort']}/24 ≥ 22 达标但未全对：残差如实记在 [I-b]/[I] 的层失配表里，"
            f"不调参掩盖")
    else:
        log(f"    ⇒ 排序 {SUMMARY[0.05]['sort']}/24 未达 22：按 amp=0 门与 M/A-N 否决自检定位，不调参掩盖")
    log(f"  7 自检：nnz {'✓' if nnz_all else '✗'}  CSC 回读 {'✓' if csc_all else '✗'}  "
        f"空白 amp=0 全脑 {BLANK[0.0]['total']:,} / 判定节点 {BLANK[0.0]['lit']} "
        f"{'✓' if BLANK[0.0]['total'] == 0 else '✗'}")
    log(f"  ⇒ 过 {sum([c1, c2, c3, c4, bool(c5)])}/7（判据 5 只记录不设门槛）；"
        f"核心（判据 2/3/4）：{'全过' if (c2 and c3 and c4) else '有未过项'}")
    log("")
    hr("═")
    log(f"总耗时 {time.time() - t_start:.0f}s；输出 results/p74_stdout.txt；数据 data/fly-data-sortveto2/")
    hr("═")
    return True


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
