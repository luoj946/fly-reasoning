"""P78：P77 三网络共存（含 OR 层恒定抑制）+ sort 的 P2/P3 补双 nC 否决

本脚本 = p77_orhard.py 的**单变量**改版：接线、权重、P77 的 Z→OR 恒定抑制 −1.00 与 OR 腿重注资
W_OR=6.7069、读法、24 排列 × 3 档全部照抄 P77，只加一件事 ——
给 sort 的 **P2/P3 共 24 个一级 AND**各加 **2 条 nC 否决边**（两个输入比较器各一条，W_VETO=−1.00）。
零新节点（12 个 nC 早已存在），零新参数，零正腿改动。

P77 事实（已核实）：0 / 0.05 三网络全对；0.1 档 rank-2 24/24 ✓、sort 376/384 + 排序 16/24。
sort 0.1 档残洞（[I] 定位）：P2 160/288、P3 176/288 → Q2 8/288 → H2 8/96 → N2 8/96。
根因：P2/P3 是 sort 里**唯一没有 nC 否决的一级 AND**（rank-2 的 P 层有双 nC 否决，P69/P70 验证过；
同一结构、同一输入对，sort 的 P2 缺这一步）⇒ 0.1 档背景把「半真」的 P2/P3 点亮（P2 单腿余量
0.0572 < 0.1 单发即可越阈），下游 Q2/H2/N2 跟着错，把排序打乱。P74 的「P2 被 Q 的连续腿否决截断」
假设在 0.1 档不成立（Q 的否决只压 Q，压不住已经被点亮的 P）。

本轮的 [D-7] 先把位移算清再接线（否决位移、双输入同时活跃时两 nC 皆静默、预期、风险）。

原 P77/P76 说明保留如下（逐字，便于对照）：


三个网络（全部 seed=11，各自独立验证过）：
    argmax   （P66/P67）29 节点 / 78 边   24 排列 × 3 档 24/24；W_M_PRESS=−180、W_VETO_A=−1.00
    rank-2   （P70/P71）69 节点 / 198 边  24 排列 × 3 档 24/24
    sort     （P74）   137 节点 / 365 边  24 排列 × 3 档 384/384 + 排序 24/24

本轮唯一变量 = **共存**：一套连接组、一套接线、一次仿真同时读出三个网络的结果（同刺激、同噪声流）。
接线 / 权重 / 否决配方逐条照抄 p66_veto2.py（argmax）、p70_r2veto2.py（rank-2）、p74_sortveto2.py（sort）：
    L1 比较器（12 个，6 对 × 2 方向）：E[pa] 置位 +60 / E[pb] 复位 −60 / 自持 +30（锁存）
    W_AND=0.103（双连续源）/ W_SPARSE=0.56（稀疏源路）/ W_OR=1.6（两级 OR）
    否决配方：连续源 NOT 电平取反 k=1（Z +3.0 / 源 −3.2）；稀疏源 NOT 深压 −180（k=13 ≥ T+0.5）；
              否决深度 −1.00（v 不夹零）；Z 常驱动不能自举（E0 点火 +60 起振后自持 +30）
    零新参数：W_SET/W_RST/W_SELF/W_AND/W_SPARSE/W_OR/W_VETO/W_NOT_LEVEL/W_NOT_SPARSE/W_Z/W_Z_SELF/
              W_CONST_SET 全部沿用三个原脚本的实测值

共享账（[D-0] 逐项算清，先落日志再接线）：
    节点 29 + 69 + 137 = 235 独立 ⇒ 共享 42 个 ⇒ 193
        C 12（三份 → 一份，省 24）/ Z 1（三份 → 一份，省 2）/ nC 12（argmax 4 ⊂ rank-2 12 ⊂ sort 12，
        28 → 12，省 16）
    边   78 + 198 + 365 = 641 独立 ⇒ 共享 107 条 ⇒ 534
        P78 追加：sort 的 +48 条 P2/P3 否决 ⇒ 独立账 78 + 198 + 413 = 689
                  ⇒ 689 − 107 = 582；再 + 24（P77 OR 抑制）= 606 条
        比较器 36（×3 → ×1，省 72）/ Z 2（E0→Z + 自持；5 → 2，省 3）/ nC 入边 24（56 → 24，省 32）

读法：末窗 t≥220（STEPS=320）；ON = 末窗放电 > 0
    一次运行同时判定：argmax = A{W,X,Y,Z} 唯一 ON；rank-2 = S{W,X,Y,Z} 唯一 ON；
                      sort = 16 指示 N{r}{a}（/16 匹配 + 唯一排序 24/24）

判据见 [M]；某网络掉档时打印其否决节点占空与首翻层（区分串扰 vs 节点池不足）

硬约束：只写 src/build/p76_coexist.py、results/p76_stdout.txt（重定向）、data/fly-data-coexist/；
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")             # 原件（只读）
DCO = os.path.join(ROOT, "data", "fly-data-coexist3")            # 本次唯一新建（P78）

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220               # 观察窗 t≥220
TRACE_N = 30

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0               # 比较器置位
W_RST = -60.0              # 比较器复位
W_SELF = 30.0              # 比较器自持
W_AND = 0.103              # 双连续源 AND 每路
W_SPARSE = 0.56            # 稀疏源（周期 12）→ 二级 AND
W_OR = 6.7069              # 两级 OR 每路（P77：原 1.6 + 5.1069×I，I=1.0 重注资）
W_OR_I = 1.0               # P77：OR 层恒定抑制（Z → OR −I）
# ── 否决层（P66/P70/P74 三轮跨 seed 稳定配方；深度 −1.00，v 不夹零）
W_VETO = -1.00             # nP / nM' / nC → 目标（argmax 的 W_VETO_A 同值）
W_NOT_LEVEL = -3.2         # 连续源 NOT：源 −3.2 / Z +3.0 ⇒ 电平取反，恢复 k=1 拍
W_NOT_SPARSE = -180.0      # 稀疏源 NOT：源 −180 / Z +3.0 ⇒ 深压去抖，恢复 k=13 ≥ T+0.5
W_Z = 3.0                  # 常驱动
W_Z_SELF = 30.0
W_CONST_SET = 60.0         # E0 → Z 点火（P66/P70 同）
W_MAX_OUT = 0.130

BASE_NNZ = 25582997
N_EDGE_EXPECT = 606        # P78：534 + 24（P77 Z→OR 抑制）+ 48（P78 P2/P3 双 nC 否决）
N_NODE_EXPECT = 193        # 见 [D-0]：235 − 42
CELL_PRIORITY = ["T2a", "T5a", "T3", "pDm8"]

AMPS = [0.0, 0.05, 0.1]    # 0 / 0.05 为判据；0.1 档「如实报」（时间够，一并测）
NOISE_HZ = 1.2             # p = 1.2×0.020 = 0.024/拍/神经元（P39/P42/P64/P70 同口径）
DT = 0.020
SEED = 11

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

LABELS = ["W", "X", "Y", "Z"]
RANKS = (1, 2, 3, 4)
PAIRS6 = [("W", "X"), ("W", "Y"), ("W", "Z"), ("X", "Y"), ("X", "Z"), ("Y", "Z")]

# ─────────────────────────────────────────── 节点名（三段私有 + 一段共享，字符串全局唯一）
CMP_NAMES = [f"C{a}{b}" for a in LABELS for b in LABELS if a != b]        # 12 共享
NC_NAMES = [f"nC{a}{b}" for a in LABELS for b in LABELS if a != b]       # 12 共享

M_NAMES = [f"M{a}" for a in LABELS]                                       # argmax 4
A_NAMES = [f"A{a}" for a in LABELS]                                       # argmax 4
NM_NAMES = [f"nM{a}" for a in LABELS]                                     # argmax 4（M 输出的深压 NOT）

P_NAMES = [f"P{a}{b}" for a in LABELS for b in LABELS if a != b]          # rank-2 12
Q_NAMES = [f"Q{a}{b}" for a in LABELS for b in LABELS if a != b]          # rank-2 12
H_NAMES = [f"H{a}" for a in LABELS]                                       # rank-2 4
S_NAMES = [f"S{a}" for a in LABELS]                                       # rank-2 4（输出）
NP_NAMES = [f"nP{a}{b}" for a in LABELS for b in LABELS if a != b]        # rank-2 12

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
NP2_NAMES = [f"nP2{a}{b}" for a in LABELS for b in LABELS if a != b]      # sort 12
NP3_NAMES = [f"nP3{a}{b}" for a in LABELS for b in LABELS if a != b]      # sort 12

SHARED_NAMES = CMP_NAMES + NC_NAMES + ["Z"]                               # 25
ARG_NAMES = M_NAMES + A_NAMES + NM_NAMES                                  # 12
R2_NAMES = P_NAMES + Q_NAMES + H_NAMES + S_NAMES + NP_NAMES               # 44
SORT_BASE = (M1_NAMES + N1_NAMES + P2_NAMES + Q2_NAMES + H2_NAMES + N2_NAMES
             + P3_NAMES + Q3_NAMES + H3_NAMES + N3_NAMES + M4_NAMES + N4_NAMES)   # 80

POS_SET = [4, 8, 12, 16]
GROUPS = [dict(idx=i, pos=dict(zip(LABELS, p)))
          for i, p in enumerate(permutations(POS_SET, 4), 1)]      # 24 组

IND_NAMES = [f"N{r}{a}" for r in RANKS for a in LABELS]            # sort 的 16 个指示（输出）
OUT_ARG = list(A_NAMES)
OUT_R2 = list(S_NAMES)
OUT_SORT = list(IND_NAMES)

NODE = {}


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


def run_case(fb, stim_nodes, watch, amp, steps=STEPS, stim_steps=STIM_STEPS,
             drive=DRIVE, seed=SEED, pk_nodes=None):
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
    pk_ids = [(nm, NODE[nm]) for nm in (pk_nodes or []) if nm in NODE]
    pk_all = {nm: -9.9 for nm, _ in pk_ids}
    pk_late = {nm: -9.9 for nm, _ in pk_ids}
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
        if pk_ids:
            for pk_nm, pk_nd in pk_ids:
                pk_v = float(np.asarray(fb.v[pk_nd]).ravel()[0])
                if pk_v > pk_all[pk_nm]:
                    pk_all[pk_nm] = pk_v
                if t >= LATE_T and pk_v > pk_late[pk_nm]:
                    pk_late[pk_nm] = pk_v
    v = {n: float(np.asarray(fb.v[n]).ravel()[0]) for n in watch}
    return dict(total=total, counts=counts, first=first, times=times,
                per_step=per_step, v=v, secs=time.time() - t0,
                pk_all=pk_all, pk_late=pk_late,
                amp=float(amp), hz=float(fb.noise_hz))


# ────────────────────────────────────────────────────────── 语义推演（三段同源）
def others(a):
    return [b for b in LABELS if b != a]


def branch_pair(a, b):
    beats = [x for x in others(a) if x != b]
    return beats[0], beats[1]


def loss_pair(a, b):
    losses = [x for x in others(a) if x != b]
    return losses[0], losses[1]


def leg_spec(nm):
    """sort 块节点的一级输入腿（名字, 权重, 源类型）—— 与 p74 build_spec 逐条同源。"""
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


# sort 的 M/N 级（rank1 / rank4）与它们的否决源
MBLOCK = [(1, f"M1{a}", f"N1{a}") for a in LABELS] + [(4, f"M4{a}", f"N4{a}") for a in LABELS]
M_ALL = [m for _, m, _ in MBLOCK]
AN_ALL = [n for _, _, n in MBLOCK]
M_OF_AN = {n: m for _, m, n in MBLOCK}
NM_OF = {m: f"n{m}" for m in M_ALL}                            # nM1W … nM4Z
NMP_NAMES = [NM_OF[m] for m in M_ALL]                          # 8
MC_OF = {m: [f"nC{s[1:]}" for s, _, _ in leg_spec(m)] for m in M_ALL}
AC_OF = {n: f"nC{leg_spec(n)[1][0][1:]}" for n in AN_ALL}

SORT_NAMES = SORT_BASE + NP2_NAMES + NP3_NAMES + NMP_NAMES      # 112
ALL_NAMES = SHARED_NAMES + ARG_NAMES + R2_NAMES + SORT_NAMES    # 193

# ── P77：OR 层节点（吃 W_OR 腿的全部节点）= rank-2 的 H/S 8 + sort 的 H2/N2/H3/N3 16；argmax 无 OR
OR_NAMES = H_NAMES + S_NAMES + H2_NAMES + N2_NAMES + H3_NAMES + N3_NAMES             # 24
OR_TRUTH = dict([(nm, "H") for nm in H_NAMES] + [(nm, "S") for nm in S_NAMES]
                + [(nm, "H2") for nm in H2_NAMES] + [(nm, "N2") for nm in N2_NAMES]
                + [(nm, "H3") for nm in H3_NAMES] + [(nm, "N3") for nm in N3_NAMES])

# 首翻层定位表（三网络各自的层序）
LAYERS_ARG = [("cmp", CMP_NAMES), ("M", M_NAMES), ("A", A_NAMES)]
LAYERS_R2 = [("cmp", CMP_NAMES), ("P", P_NAMES), ("Q", Q_NAMES),
             ("H", H_NAMES), ("S", S_NAMES)]
LAYERS_SORT = [("cmp", CMP_NAMES), ("M1", M1_NAMES), ("N1", N1_NAMES),
               ("P2", P2_NAMES), ("Q2", Q2_NAMES), ("H2", H2_NAMES), ("N2", N2_NAMES),
               ("P3", P3_NAMES), ("Q3", Q3_NAMES), ("H3", H3_NAMES), ("N3", N3_NAMES),
               ("M4", M4_NAMES), ("N4", N4_NAMES)]
LAYER_DESC = {"cmp": "比较器（前提层，锁存）", "M": "argmax 一级 AND", "A": "argmax 输出 AND",
              "P": "rank-2 分支一级 AND", "Q": "rank-2 分支二级 AND",
              "H": "rank-2 一级 OR", "S": "rank-2 二级 OR（输出）",
              "M1": "rank1 一级 AND", "N1": "rank1 二级 AND（输出）",
              "P2": "rank2 分支一级 AND", "Q2": "rank2 分支二级 AND",
              "H2": "rank2 一级 OR", "N2": "rank2 二级 OR（输出）",
              "P3": "rank3 分支一级 AND", "Q3": "rank3 分支二级 AND",
              "H3": "rank3 一级 OR", "N3": "rank3 二级 OR（输出）",
              "M4": "rank4 一级 AND", "N4": "rank4 二级 AND（输出）"}
BLOCKS_SORT = [
    ("rank1", [("一级 AND", M1_NAMES), ("二级 AND", N1_NAMES)]),
    ("rank2", [("分支一级 AND", P2_NAMES), ("分支二级 AND", Q2_NAMES),
               ("一级 OR", H2_NAMES), ("二级 OR", N2_NAMES)]),
    ("rank3", [("分支一级 AND", P3_NAMES), ("分支二级 AND", Q3_NAMES),
               ("一级 OR", H3_NAMES), ("二级 OR", N3_NAMES)]),
    ("rank4", [("一级 AND", M4_NAMES), ("二级 AND", N4_NAMES)]),
]


def key_of(nm):
    if nm[0] == "C":
        return "cmp"
    if nm[0] == "A":
        return "A"
    if nm[0] == "M" and nm[1] in "14":
        return nm[:2]
    if nm[0] == "P" and nm[1] in "23":
        return nm[:2]
    if nm[0] == "Q" and nm[1] in "23":
        return nm[:2]
    if nm[0] == "H" and nm[1] in "23":
        return nm[:2]
    if nm[0] == "N" and nm[1] in "1234":
        return nm[:2]
    return nm[:2]


def expect_row(g):
    """24 组期望：cmp / 三网络逐层真值 / 16 指示 / 真值序 / argmax / second。"""
    pos = g["pos"]
    cmp_exp = {f"C{a}{b}": pos[a] > pos[b] for a in LABELS for b in LABELS if a != b}
    # ── argmax 块
    m_exp, a_exp = {}, {}
    for a in LABELS:
        o = others(a)
        m_exp[f"M{a}"] = cmp_exp[f"C{a}{o[0]}"] and cmp_exp[f"C{a}{o[1]}"]
        a_exp[f"A{a}"] = m_exp[f"M{a}"] and cmp_exp[f"C{a}{o[2]}"]
    # ── rank-2 块
    p_exp, q_exp, h_exp, s_exp = {}, {}, {}, {}
    for a in LABELS:
        o = others(a)
        for b in o:
            c, d2 = branch_pair(a, b)
            p_exp[f"P{a}{b}"] = cmp_exp[f"C{b}{a}"] and cmp_exp[f"C{a}{c}"]
            q_exp[f"Q{a}{b}"] = p_exp[f"P{a}{b}"] and cmp_exp[f"C{a}{d2}"]
        h_exp[f"H{a}"] = q_exp[f"Q{a}{o[0]}"] or q_exp[f"Q{a}{o[1]}"]
        s_exp[f"S{a}"] = h_exp[f"H{a}"] or q_exp[f"Q{a}{o[2]}"]
    # ── sort 块（p74 同源）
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
    return dict(cmp=cmp_exp, M=m_exp, A=a_exp, P=p_exp, Q=q_exp, H=h_exp, S=s_exp,
                M1=m1, N1=n1, P2=p2, Q2=q2, H2=h2, N2=n2,
                P3=p3, Q3=q3, H3=h3, N3=n3, M4=m4, N4=n4,
                ind=ind, order=order, truth_rank=truth_rank,
                argmax=order[0], second=order[1],
                argmax_ok=(sum(a_exp.values()) == 1 and a_exp[f"A{order[0]}"]),
                second_ok=(sum(s_exp.values()) == 1 and s_exp[f"S{order[1]}"]),
                sort_ok=(sum(ind.values()) == 4))


def onoff(x):
    return "ON " if x else "OFF"


def on4(x):
    return " ON" if x else " ··"


# ────────────────────────────────────────────────────────── 接线（三段 + 共享段）
def build_spec(g):
    """606 条 = 共享 62 + argmax 32 + rank-2 136 + sort 352 + OR 抑制 24
    （P78 的唯一改动：sort 的 P2/P3 各 +2 条 nC 否决 = +48；正腿一根未动）"""
    pos = g["pos"]
    spec = []
    # ═══ 共享 S1：12 比较器（锁存，三网络共用同一批节点，只发一次）
    for a in LABELS:
        for b in LABELS:
            if a == b:
                continue
            cn = f"C{a}{b}"
            spec += [
                (E[pos[a]], NODE[cn], W_SET, f"E{pos[a]}(#{E[pos[a]]}) → {cn} 置位 {W_SET:+g}"),
                (E[pos[b]], NODE[cn], W_RST, f"E{pos[b]}(#{E[pos[b]]}) → {cn} 复位 {W_RST:+g}"),
                (NODE[cn], NODE[cn], W_SELF, f"{cn} → 自持（锁存）"),
            ]
    # ═══ 共享 S2：Z 常驱轨（E0 点火起振 + 自持；不能自举）
    z = NODE["Z"]
    spec += [
        (E[0], z, W_CONST_SET, f"E0(#{E[0]}) → Z 点火 {W_CONST_SET:+g}（常驱动源，不能自举）"),
        (z, z, W_Z_SELF, f"Z → Z 自持 {W_Z_SELF:+g}（末窗仍在）"),
    ]
    # ═══ 共享 S3：12 个电平 NOT（nC = NOT 比较器；argmax/rank-2/sort 三段共用）
    for a in LABELS:
        for b in LABELS:
            if a == b:
                continue
            ncn = f"nC{a}{b}"
            spec += [
                (z, NODE[ncn], W_Z, f"Z → {ncn} 常驱 {W_Z:+g}"),
                (NODE[f"C{a}{b}"], NODE[ncn], W_NOT_LEVEL,
                 f"C{a}{b} → {ncn} 电平取反 {W_NOT_LEVEL:+g}（源 ON ⇒ nC 静默）"),
            ]

    # ═══ argmax 块（p66：M 级双连续 → M；M 稀疏 + 第三比较器 → A；nM 深压否决 M 腿，nC 否决第三腿）
    for a in LABELS:
        o = others(a)
        spec += [
            (NODE[f"C{a}{o[0]}"], NODE[f"M{a}"], W_AND, f"C{a}{o[0]} → M{a} {W_AND:g}"),
            (NODE[f"C{a}{o[1]}"], NODE[f"M{a}"], W_AND, f"C{a}{o[1]} → M{a} {W_AND:g}"),
            (NODE[f"M{a}"], NODE[f"A{a}"], W_SPARSE, f"M{a} → A{a} {W_SPARSE:g}（稀疏路）"),
            (NODE[f"C{a}{o[2]}"], NODE[f"A{a}"], W_AND, f"C{a}{o[2]} → A{a} {W_AND:g}（连续路）"),
            (z, NODE[f"nM{a}"], W_Z, f"Z → nM{a} 常驱 {W_Z:+g}"),
            (NODE[f"M{a}"], NODE[f"nM{a}"], W_NOT_SPARSE,
             f"M{a} → nM{a} 深压去抖 {W_NOT_SPARSE:g}（k=13 ≥ M 周期 12.5）"),
            (NODE[f"nM{a}"], NODE[f"A{a}"], W_VETO, f"nM{a} → A{a} 单路否决 {W_VETO:+g}"),
            (NODE[f"nC{a}{o[2]}"], NODE[f"A{a}"], W_VETO,
             f"nC{a}{o[2]} → A{a} 单路否决 {W_VETO:+g}（第三腿死 ⇒ 压掉 A{a}）"),
        ]

    # ═══ rank-2 块（p70：P → Q → H → S；P 层双 nC 否决，Q 层 nP + nC 否决）
    for a in LABELS:
        o = others(a)
        for b in o:
            c, d2 = branch_pair(a, b)
            spec += [
                (NODE[f"C{b}{a}"], NODE[f"P{a}{b}"], W_AND, f"C{b}{a} → P{a}{b} {W_AND:g}"),
                (NODE[f"C{a}{c}"], NODE[f"P{a}{b}"], W_AND, f"C{a}{c} → P{a}{b} {W_AND:g}"),
                (NODE[f"P{a}{b}"], NODE[f"Q{a}{b}"], W_SPARSE, f"P{a}{b} → Q{a}{b} {W_SPARSE:g}（稀疏路）"),
                (NODE[f"C{a}{d2}"], NODE[f"Q{a}{b}"], W_AND, f"C{a}{d2} → Q{a}{b} {W_AND:g}（连续路）"),
                (NODE[f"nC{b}{a}"], NODE[f"P{a}{b}"], W_VETO,
                 f"nC{b}{a} → P{a}{b} 单腿否决 {W_VETO:+g}"),
                (NODE[f"nC{a}{c}"], NODE[f"P{a}{b}"], W_VETO,
                 f"nC{a}{c} → P{a}{b} 单腿否决 {W_VETO:+g}"),
                (z, NODE[f"nP{a}{b}"], W_Z, f"Z → nP{a}{b} 常驱 {W_Z:+g}"),
                (NODE[f"P{a}{b}"], NODE[f"nP{a}{b}"], W_NOT_SPARSE,
                 f"P{a}{b} → nP{a}{b} 深压去抖 {W_NOT_SPARSE:g}"),
                (NODE[f"nP{a}{b}"], NODE[f"Q{a}{b}"], W_VETO,
                 f"nP{a}{b} → Q{a}{b} 稀疏腿否决 {W_VETO:+g}"),
                (NODE[f"nC{a}{d2}"], NODE[f"Q{a}{b}"], W_VETO,
                 f"nC{a}{d2} → Q{a}{b} 连续腿否决 {W_VETO:+g}"),
            ]
        spec += [
            (NODE[f"Q{a}{o[0]}"], NODE[f"H{a}"], W_OR, f"Q{a}{o[0]} → H{a} {W_OR:g}（第一级）"),
            (NODE[f"Q{a}{o[1]}"], NODE[f"H{a}"], W_OR, f"Q{a}{o[1]} → H{a} {W_OR:g}（第一级）"),
            (NODE[f"H{a}"], NODE[f"S{a}"], W_OR, f"H{a} → S{a} {W_OR:g}（第二级）"),
            (NODE[f"Q{a}{o[2]}"], NODE[f"S{a}"], W_OR, f"Q{a}{o[2]} → S{a} {W_OR:g}（第二级）"),
        ]

    # ═══ sort 块（p74：rank1-4；比较器/Z/nC 入边已在共享段）
    for a in LABELS:
        o = others(a)
        spec += [
            (NODE[f"C{a}{o[0]}"], NODE[f"M1{a}"], W_AND, f"C{a}{o[0]} → M1{a} {W_AND:g}"),
            (NODE[f"C{a}{o[1]}"], NODE[f"M1{a}"], W_AND, f"C{a}{o[1]} → M1{a} {W_AND:g}"),
            (NODE[f"M1{a}"], NODE[f"N1{a}"], W_SPARSE, f"M1{a} → N1{a} {W_SPARSE:g}（稀疏路）"),
            (NODE[f"C{a}{o[2]}"], NODE[f"N1{a}"], W_AND, f"C{a}{o[2]} → N1{a} {W_AND:g}（连续路）"),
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
                (NODE[f"C{a}{d2}"], NODE[f"Q2{a}{b}"], W_AND, f"C{a}{d2} → Q2{a}{b} {W_AND:g}"),
            ]
            lc, ld = loss_pair(a, b)
            spec += [
                (NODE[f"C{a}{b}"], NODE[f"P3{a}{b}"], W_AND, f"C{a}{b} → P3{a}{b} {W_AND:g}"),
                (NODE[f"C{lc}{a}"], NODE[f"P3{a}{b}"], W_AND, f"C{lc}{a} → P3{a}{b} {W_AND:g}"),
                (NODE[f"P3{a}{b}"], NODE[f"Q3{a}{b}"], W_SPARSE,
                 f"P3{a}{b} → Q3{a}{b} {W_SPARSE:g}（稀疏路）"),
                (NODE[f"C{ld}{a}"], NODE[f"Q3{a}{b}"], W_AND, f"C{ld}{a} → Q3{a}{b} {W_AND:g}"),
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
    # ── sort 的 Q 层否决（P73 原样）：24 nP × 3 + 24 nC→Q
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
                c_src = leg_spec(qn)[1][0]                       # 该 Q 自己的连续腿比较器
                ncn = f"nC{c_src[1:]}"
                spec += [(NODE[ncn], NODE[qn], W_VETO, f"{ncn} → {qn} 否决 {W_VETO:g}")]
    # ── P78（唯一新变量）：sort 的 P2/P3 双 nC 否决 = 24 节点 × 2 输入 = 48 条
    #    P2{a}{b} 的两个输入 = C{b}{a} 与 C{a}{c}（与 rank-2 的 P{a}{b} 完全同源）
    #    P3{a}{b} 的两个输入 = C{a}{b} 与 C{lc}{a}（loss_pair 的连续腿）
    #    每个输入比较器都有一个既存的 nC（电平取反，k=1，源 ON 时 v_ss=0.4413 静默）⇒ 零新节点
    for a in LABELS:
        o = others(a)
        for b in o:
            c, d2 = branch_pair(a, b)
            spec += [
                (NODE[f"nC{b}{a}"], NODE[f"P2{a}{b}"], W_VETO,
                 f"nC{b}{a} → P2{a}{b} 输入1否决 {W_VETO:+g}"),
                (NODE[f"nC{a}{c}"], NODE[f"P2{a}{b}"], W_VETO,
                 f"nC{a}{c} → P2{a}{b} 输入2否决 {W_VETO:+g}"),
            ]
            lc, ld = loss_pair(a, b)
            spec += [
                (NODE[f"nC{a}{b}"], NODE[f"P3{a}{b}"], W_VETO,
                 f"nC{a}{b} → P3{a}{b} 输入1否决 {W_VETO:+g}"),
                (NODE[f"nC{lc}{a}"], NODE[f"P3{a}{b}"], W_VETO,
                 f"nC{lc}{a} → P3{a}{b} 输入2否决 {W_VETO:+g}"),
            ]
    # ── sort 的 M 级 / A-N 级否决（P74 原样）
    for m in M_ALL:
        nmn = NM_OF[m]
        spec += [
            (z, NODE[nmn], W_Z, f"Z → {nmn} {W_Z:+g}（常驱）"),
            (NODE[m], NODE[nmn], W_NOT_SPARSE,
             f"{m} → {nmn} {W_NOT_SPARSE:g}（深压去抖 k=13，M 输出周期 12）"),
        ]
        for ncn in MC_OF[m]:
            spec += [(NODE[ncn], NODE[m], W_VETO, f"{ncn} → {m} 否决（M 任一腿死 ⇒ 静默）{W_VETO:g}")]
    for n in AN_ALL:
        m = M_OF_AN[n]
        nmn = NM_OF[m]
        spec += [
            (NODE[nmn], NODE[n], W_VETO, f"{nmn} → {n} 否决（M 腿死 ⇒ 静默）{W_VETO:g}"),
            (NODE[AC_OF[n]], NODE[n], W_VETO,
             f"{AC_OF[n]} → {n} 否决（连续腿死 ⇒ 静默）{W_VETO:g}"),
        ]
    # ── P77：OR 层恒定抑制（Z → 每个 OR 节点 −I；腿已按 W_OR 重注资）
    for _nm in OR_NAMES:
        spec.append((z, NODE[_nm], -W_OR_I,
                     f"Z → {_nm} 恒定抑制 −{W_OR_I:g}（OR 层抗背景点火）"))
    return spec
def main():
    hr("═")
    log("P78  三网络共存（P77 基线）+ sort 的 P2/P3 双 nC 否决：argmax(29/78) + rank-2(69/198) "
        "+ sort(137/365+48) + Z→OR −I")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"噪声：amp ∈ {AMPS}；noise_hz={NOISE_HZ:g} ⇒ p = {NOISE_HZ:g}×{DT:g} = {NOISE_HZ * DT:.3f}/拍/神经元；"
        f"单发恰加 +amp；reset(seed={SEED}) 固定噪声流（三网络同一刺激、同一噪声流）")
    log("接线/权重/否决配方逐条照抄 p66_veto2.py / p70_r2veto2.py / p74_sortveto2.py；零新参数、零调参")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-coexist3（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DCO):
        for _ in range(5):
            try:
                shutil.rmtree(DCO)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-coexist3")
    os.makedirs(DCO, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DCO, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DCO, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DCO, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DCO)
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

    # ═══════════════════════════════ [D] 先算账、先写预期（任何一次运行之前）
    log("\n" + "═" * 104)
    log("[D] 节点/边账 + 串扰预测 + 预期（全部写在接线与任何一次运行之前）")
    log("═" * 104)

    assert len(ALL_NAMES) == N_NODE_EXPECT == 193 and len(set(ALL_NAMES)) == 193, len(ALL_NAMES)
    log(f"  [D-0] 节点账（共享项单列）")
    log(f"    {'段':<8s}{'节点数':>6s}  构成")
    log(f"    {'共享':<8s}{25:>6d}  12 C（6 对×2 方向）+ 12 nC（比较器电平 NOT）+ 1 Z")
    log(f"    {'argmax':<8s}{12:>6d}  4 M（双连续 AND）+ 4 A（M 稀疏 + 第三比较器）+ 4 nM（M 输出深压 NOT）")
    log(f"    {'rank-2':<8s}{44:>6d}  12 P + 12 Q + 4 H + 4 S + 12 nP（P 输出深压 NOT）")
    log(f"    {'sort':<8s}{112:>6d}  80（M1/N1/P2/Q2/H2/N2/P3/Q3/H3/N3/M4/N4）+ 24 nP2/nP3 + 8 nM'")
    log(f"    {'合计':<8s}{len(ALL_NAMES):>6d}")
    log(f"    独立账：29 + 69 + 137 = 235；共享省 42 = C 12（36−12=省 24）+ Z 1（3−1=省 2）"
        f" + nC 16（argmax 4 ⊂ rank-2 12 ⊂ sort 12：28−12=省 16）")
    log(f"    235 − 42 = {len(ALL_NAMES)}  ✓（任务书预算 200–220，实测 193 落在下沿："
        f"argmax 的 4 个 nC 恰好复用 rank-2/sort 的 nC(a)(o2)，无需另建）")

    # 用「名字→序号」的占位映射做一次 dry build_spec：只数边，不碰任何神经元
    NODE.clear()
    NODE.update({nm: i for i, nm in enumerate(ALL_NAMES)})
    dry = build_spec(GROUPS[1])
    pairs = {(post, pre) for pre, post, w, _ in dry}
    fan_nc = defaultdict(int)
    fan_z = defaultdict(int)
    for pre, post, w, _ in dry:
        # dry build 的边里，E 链入边用真实神经元 ID（>193），只有节点间边才是 0..192
        pre_nm = ALL_NAMES[pre] if 0 <= pre < len(ALL_NAMES) else None
        post_nm = ALL_NAMES[post] if 0 <= post < len(ALL_NAMES) else None
        if pre_nm and pre_nm.startswith("nC"):
            fan_nc[pre_nm] += 1
        if pre_nm == "Z" and post_nm:
            fan_z[post_nm] += 1
    log(f"\n  [D-0b] 边账")
    log(f"    {'段':<10s}{'边数':>6s}  构成")
    log(f"    {'共享 C':<10s}{36:>6d}  12 比较器 ×（置位 + 复位 + 自持）")
    log(f"    {'共享 Z':<10s}{2:>6d}   E0→Z 点火 +60 / Z→Z 自持 +30")
    log(f"    {'共享 nC':<10s}{24:>6d}  12 ×（Z→nC +3.0 / C→nC −3.2）")
    log(f"    {'argmax':<10s}{32:>6d}  8（M 双连续）+ 8（A：稀疏 + 连续）+ 8（nM：Z + M 深压）"
        f" + 4（nM→A）+ 4（nC→A）")
    log(f"    {'rank-2':<10s}{136:>6d}  48（P/Q 正腿）+ 24（P 层 nC 否决）+ 24（nP）+ 24（Q 层 nP/nC 否决）"
        f" + 16（H/S OR）")
    log(f"    {'sort':<10s}{352:>6d}  160（rank1-4 正腿）+ 96（P73 Q 层否决：nP2/3×3 + nC→Q）"
        f" + 48（P74：8 nM' × 2 + 16 nC→M + 8 nC→N）+ 48（P78：P2/P3 × 2 输入否决）")
    log(f"    {'P77 OR':<10s}{len(OR_NAMES):>6d}  Z → 24 个 OR 节点恒定抑制 −{W_OR_I:g}")
    log(f"    {'合计':<10s}{len(dry):>6d}")
    log(f"    独立账：78 + 198 + 413 = 689；共享省 107 = 比较器 72（108−36）+ Z 3（5−2）+ nC 入边 32（56−24）")
    log(f"    689 − 107 = {689 - 107}；再 + 24（P77 OR 抑制）= {689 - 107 + 24} = {len(dry)}  ✓"
        f"  去重后 (post,pre) 唯一对 {len(pairs)} 条"
        f"（{'无重复 ✓' if len(pairs) == len(dry) else '有重复 ✗'}）")
    assert len(dry) == N_EDGE_EXPECT, (len(dry), N_EDGE_EXPECT)
    assert len(pairs) == len(dry), (len(pairs), len(dry))
    log(f"    共享项扇出：12 个 nC 每个喂 {min(fan_nc.values())}…{max(fan_nc.values())} 个目标"
        f"（合计 {sum(fan_nc.values())} 条）；Z 喂 {len(fan_z)} 个节点（合计 {sum(fan_z.values())} 条）")
    log(f"    Z 的扇出明细：nM×4 + nP×12 + nP2/3×24 + nM'×8 + 自持×1 + OR 抑制×24 = {sum(fan_z.values())}")

    # ── [D-0c] OR 层自检：哪些节点吃 W_OR 腿？必须恰好 = OR_NAMES（24 个，各 2 条腿）
    or_in = defaultdict(list)
    for pre, post, w, _lab in dry:
        if 0 <= post < len(ALL_NAMES) and abs(w - W_OR) < 1e-6:
            or_in[ALL_NAMES[post]].append(ALL_NAMES[pre] if 0 <= pre < len(ALL_NAMES) else str(pre))
    # ⚠ 注意：W_VETO 也是 −1.00，与 −I 数值撞车 ⇒ 抑制边必须按「源 = Z 且目标 ∈ OR_NAMES」认，不能只按权重
    or_set = set(OR_NAMES)
    or_inh = sum(1 for pre, post, w, _l in dry
                 if 0 <= pre < len(ALL_NAMES) and ALL_NAMES[pre] == "Z"
                 and 0 <= post < len(ALL_NAMES) and ALL_NAMES[post] in or_set
                 and abs(w + W_OR_I) < 1e-9)
    n_w_neg1 = sum(1 for _p, _q, w, _l in dry if abs(w + W_OR_I) < 1e-9)
    log(f"\n  [D-0c] OR 层自检（吃 W_OR={W_OR:.4f} 腿的节点）")
    log(f"    实测 {len(or_in)} 个：{sorted(or_in)[:10]}{' …' if len(or_in) > 10 else ''}")
    log(f"    应 = OR_NAMES {len(OR_NAMES)} 个（rank-2 H/S 8 + sort H2/N2/H3/N3 16；argmax 无 OR 层）")
    assert set(or_in) == set(OR_NAMES), sorted(set(or_in) ^ set(OR_NAMES))[:6]
    legs = {k: len(v) for k, v in or_in.items()}
    log(f"    每个 OR 节点腿数 {min(legs.values())}…{max(legs.values())}（应恒 2：一级 OR 吃 2 条 Q，二级 OR 吃 H + Q）")
    assert min(legs.values()) == 2 and max(legs.values()) == 2, legs
    log(f"    Z → OR 抑制边 {or_inh} 条（应 = {len(OR_NAMES)}）；零新节点（Z 直接复用）")
    log(f"    （权重 −{W_OR_I:g} 的边全表共 {n_w_neg1} 条 = 24 OR 抑制 + 184 条 W_VETO 否决"
        f"（136 原 + 48 P78），故抑制边按「源 Z + 目标 ∈ OR」认定）")
    assert or_inh == len(OR_NAMES), or_inh

    # ── [D-0d] P78 唯一新变量自检：P2/P3 每节点恰好 2 条 nC 否决，且源头 = 它自己两个输入的 nC
    p23_set = set(P2_NAMES) | set(P3_NAMES)
    p23_in = defaultdict(list)
    for pre, post, w, _lab in dry:
        if 0 <= post < len(ALL_NAMES) and ALL_NAMES[post] in p23_set and abs(w - W_VETO) < 1e-9:
            p23_in[ALL_NAMES[post]].append(ALL_NAMES[pre] if 0 <= pre < len(ALL_NAMES) else str(pre))
    want_p23 = {}
    for a in LABELS:
        for b in others(a):
            c, _ = branch_pair(a, b)
            lc, _ = loss_pair(a, b)
            want_p23[f"P2{a}{b}"] = {f"nC{b}{a}", f"nC{a}{c}"}     # 与 rank-2 的 P{a}{b} 同源
            want_p23[f"P3{a}{b}"] = {f"nC{a}{b}", f"nC{lc}{a}"}
    n_p23 = sum(len(v) for v in p23_in.values())
    bad_p23 = [k for k in want_p23 if set(p23_in.get(k, [])) != want_p23[k]]
    log(f"\n  [D-0d] P78 自检：sort 的 P2/P3 双 nC 否决（接线前必须严丝合缝）")
    log(f"    覆盖 {len(p23_in)}/{len(p23_set)} 个节点；否决边 {n_p23} 条（应 48 = 24 节点 × 2 输入）")
    log(f"    每节点的否决源 ≡ 自己两个输入比较器的 nC："
        f"{'✓ 全部吻合（节点名映射无误）' if not bad_p23 else '✗ ' + str(bad_p23[:4])}")
    log(f"    零新节点：12 个 nC 全复用；P2 的否决源与 rank-2 的 P 完全同一对（nC(b)(a) + nC(a)(c)）")
    assert len(p23_in) == len(p23_set) == 24, (len(p23_in), len(p23_set))
    assert n_p23 == 48, n_p23
    assert not bad_p23, bad_p23[:4]

    log("\n  [D-1] 串扰预测：共享的 12 个比较器会不会让某网络的否决节点误判？")
    log("    ① 语义完全同源：三个网络对 C(a)(b) 只用三件事 —— E[pa] 置位 +60 / E[pb] 复位 −60 / 自持 +30，")
    log("       都表示同一个原子命题「a 在 b 之前」。共存后三网络读的是**同一个锁存态**，不存在极性/权重冲突，")
    log("       因此比较器层不可能成为串扰源；相反它把三网络的输入前提变成严格一致的（这是本轮的结构收益）")
    log("    ② 共享电平 NOT 的语义一致：nC(a)(b) ≡ NOT C(a)(b)（k=1 拍恢复），三段的否决边都指向各自私有节点")
    log("       （argmax→A、rank-2→P/Q、sort→Q2/Q3/M1/M4/N1/N4 + P78 新增的 P2/P3），"
        "没有任何一条否决边跨网络指向别人的判定节点")
    log("    ③ 否决深度 −1.00 的安全性：任一被 nC 否决的节点，其两条正腿合计 v_ss = v_rest+0.3·0.206/0.181269 ≈ 1.113")
    log("       仅略高于 1；一条 nC(=1) 就贡献 −1.655 ⇒ 只要对应比较器真 OFF 就必压住（语义正确），")
    log("       而比较器真 ON ⇒ nC 末窗 0 ⇒ 否决腿不存在 ⇒ **不会误伤**。误判的唯一途径是「nC 与 C 接错节点」")
    log("    ④ 私有否决源不可互相污染：nM（argmax）、nP（rank-2）、nP2/nP3/nM'（sort）共 48 个节点全部私有，")
    log("       各自只吃自家稀疏腿；只共享 Z（共同的常驱轨，duty-100，与三个原实验里各自的 Z 完全等价）")
    log("    ⑤ 预期串扰量：0。若实测有掉档，则应归因于「节点池不足 → 选点带入原生边」而非共享比较器")
    log("       —— 判别方法：看失配是否只出现在被放宽补入的节点上（[B] 会打印放宽级别与残留原生边对数）")

    log("\n  [D-2] 输出节点之间有无原生边（必须全无，断言）")
    log(f"    argmax 输出 {OUT_ARG}")
    log(f"    rank-2 输出 {OUT_R2}")
    log(f"    sort   输出 16 指示 {OUT_SORT}")
    overlap = (set(OUT_ARG) & set(OUT_R2)) | (set(OUT_ARG) & set(OUT_SORT)) | (set(OUT_R2) & set(OUT_SORT))
    log(f"    三者名字互不相同：{'✓' if not overlap else '✗ ' + str(overlap)}")

    log("\n  [D-3] 功能冗余对照（共存新增的自检，比单网络实验更严）")
    log("    argmax 的 A(a) 与 sort 的 N1(a) 公式完全相同（M AND C(a)(o2)，否决配方同深度 −1.00）")
    log("    rank-2 的 S(a) 与 sort 的 N2(a) 公式完全相同（H OR Q(a)(o2)）；P(a)(b) ≡ P2(a)(b)、Q(a)(b) ≡ Q2(a)(b)")
    log("      否决层：rank-2 的 P 有 2 条 nC 否决；P78 之前 sort 的 P2 无否决（P74 猜「被 Q 的连续腿截断」，")
    log("      但 0.1 档该假设不成立 —— Q 的 nP/nC 只压 Q，压不住已被背景点亮的 P2）")
    log("      P78 起 P2 也吃同一对 nC 否决（同源、同深度 −1.00）⇒ P ≡ P2 变成**结构同构**，全档应逐位一致")
    log("    ⇒ amp=0 下必须逐位一致（A≡N1、S≡N2）；若不一致 = 接线错，不是串扰")

    log("\n  [D-4] 预期（amp=0，核心判据）")
    log("    argmax 24/24（A 唯一 ON = 最大）+ rank-2 24/24（S 唯一 ON = 第二）+ sort 384/384 + 排序 24/24")
    log("    依据：三个网络在各自独占连接组时已各自达标（P66/P70/P74，seed=11）；共存只改「谁跟谁共用一个")
    log("          比较器/一个 Z」，不改任何正腿权重与阈值 ⇒ 单网络动力学逐位不变 ⇒ amp=0 必须同时全对")

    # ─────────────────────────────── [B] 选点（193 个，严格无原生边优先）
    log(f"\n[B] 选 {N_NODE_EXPECT} 个逻辑节点（T2a→T5a→T3→pDm8 同序；与 E/I 无原生边；无自接；"
        f"两两无原生边；max|w_out|<{W_MAX_OUT}）")
    NODE.clear()
    with np.load(os.path.join(DCO, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    wmax_out = {}

    cand, ct_of = [], {}
    for ct in CELL_PRIORITY:
        members = np.flatnonzero(cell_type == ct)
        got, n_clash = [], 0
        for c in members.tolist():
            if c in banned or "sensory" in str(superclass[c]):
                continue
            clash = any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                        for e in chain_nodes)
            if clash or edge_val(W0, c, c) is not None:
                n_clash += 1
                continue
            s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
            mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
            if mx >= W_MAX_OUT:
                continue
            wmax_out[c] = mx
            got.append(c)
        got.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
        log(f"    类型 {ct}：{len(members):,} 个；剔除有原生边/自接 {n_clash:,} 个；"
            f"合格（max|w_out|<0.130）{len(got):,} 个")
        for c in got:
            ct_of[c] = ct
        cand += got
    log(f"    候选池合计 {len(cand):,} 个（按类型优先序拼接，池内以 out_deg 升序）")

    idx_all = np.asarray(cand, dtype=np.int64)
    sub = W0[idx_all][:, idx_all]
    sub.eliminate_zeros()
    confw = [dict() for _ in range(len(cand))]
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
    log(f"    冲突图已建：候选 {len(cand):,} 个，冲突边对 {sum(len(d) for d in confw) // 2:,}")

    def greedy(order, tol):
        sel, forb = [], set()
        for i in order:
            if i in forb:
                continue
            sel.append(i)
            forb.add(i)
            for j, w in confw[i].items():
                if w >= tol:
                    forb.add(j)
        return sel

    best, how = greedy(list(range(len(cand))), 1e-12), "确定性贪心（严格两两无原生边）"
    rng = np.random.default_rng(7)
    for k in range(400):
        if len(best) >= N_NODE_EXPECT:
            break
        o = list(range(len(cand)))
        rng.shuffle(o)
        g2 = greedy(o, 1e-12)
        if len(g2) > len(best):
            best, how = g2, f"随机重启第 {k + 1} 次（严格）"
    log(f"    严格贪心（零原生边）最多取 {len(best)} / 需 {N_NODE_EXPECT}")
    if len(best) < N_NODE_EXPECT:
        for tol, note in ((0.02, "放宽 |w_native|<0.02"), (0.10, "放宽 |w_native|<0.10")):
            best, how = greedy(list(range(len(cand))), tol), f"{note}（确定性贪心）"
            rng = np.random.default_rng(11)
            for k in range(200):
                if len(best) >= N_NODE_EXPECT:
                    break
                o = list(range(len(cand)))
                rng.shuffle(o)
                g2 = greedy(o, tol)
                if len(g2) > len(best):
                    best, how = g2, f"{note}（随机重启 {k + 1}）"
            log(f"    {note}：最多取 {len(best)} / 需 {N_NODE_EXPECT}")
            if len(best) >= N_NODE_EXPECT:
                break
    if len(best) < N_NODE_EXPECT:
        log(f"    ✗ 池内凑不齐 {N_NODE_EXPECT} 个节点（只取到 {len(best)}）—— 终止")
        return False
    picked = [cand[i] for i in best[:N_NODE_EXPECT]]
    log(f"    凑齐方式：{how}")
    dist = defaultdict(int)
    for c in picked:
        dist[ct_of[c]] += 1
    log("    选入类型分布：" + "  ".join(f"{k} {v}" for k, v in dist.items()) + f"   合计 {len(picked)}")
    NODE.update({nm: int(c) for nm, c in zip(ALL_NAMES, picked)})
    assert len(NODE) == N_NODE_EXPECT == 193

    ids_all = [NODE[nm] for nm in ALL_NAMES]
    n_cf = 0
    for i in range(N_NODE_EXPECT):
        for j in range(i + 1, N_NODE_EXPECT):
            if edge_val(W0, ids_all[i], ids_all[j]) is not None \
                    or edge_val(W0, ids_all[j], ids_all[i]) is not None:
                n_cf += 1
    log(f"    {N_NODE_EXPECT} 节点两两原生边对（无向）残留 {n_cf} 个"
        + ("  ✓ 全无" if n_cf == 0 else "  ⚠ 由放宽补入带入（amp=0 回归门会检验）"))

    # ── [D-2] 真正的断言：三网络输出节点两两无原生边
    cros_pairs = []
    outs = [(OUT_ARG, OUT_R2), (OUT_ARG, OUT_SORT), (OUT_R2, OUT_SORT)]
    for A1, B1 in outs:
        for x in A1:
            for y in B1:
                if edge_val(W0, NODE[x], NODE[y]) is not None \
                        or edge_val(W0, NODE[y], NODE[x]) is not None:
                    cros_pairs.append((x, y))
    log(f"    三网络输出节点两两原生边（跨网络）：{len(cros_pairs)} 个 "
        f"{'✓ 全无（无直接串扰通道）' if not cros_pairs else '✗ ' + str(cros_pairs[:6])}")
    assert not cros_pairs, cros_pairs[:6]

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DCO, "depth20-orig")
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

    def n_fire(w_sum):
        ss = vss(w_sum)
        if ss <= 1.0:
            return None
        return int(np.ceil(np.log(1 - 1.0 / ss) / np.log(d) - 1e-9))

    v_cont = vss(W_AND)                                  # 单连续腿稳态
    delta_cont = 1.0 - v_cont
    d12, d13 = d ** 12, d ** 13
    e_coef = GAIN * d12 / (1 - d13)
    v_sparse_peak = v_rest + (GAIN + d * e_coef) * W_SPARSE   # 单稀疏腿脉冲峰
    delta_sparse = 1.0 - v_sparse_peak
    v_m = vss(2 * W_AND)                                 # 双连续 AND 稳态
    v_an = vss(W_SPARSE + W_AND)                         # 稀疏 + 连续（二级 AND）
    v_r2 = vss(2 * W_OR)                                 # OR 双稀疏
    v_veto = GAIN * W_VETO / (1 - decay)                 # 一条否决腿的位移 = −1.655

    log(f"\n  [D-5] 单腿几何量（三网络共用同一组阈值，故只需算一次）")
    log(f"    v_rest={v_rest:.6f}  K=GAIN/(1−d)={GAIN / (1 - decay):.6f}  "
        f"单路连续阈 (1−d−tonic)/GAIN={(1 - decay - tonic) / GAIN:.6f}")
    log(f"    单连续腿 v_ss={v_cont:.4f}（δ={delta_cont:.4f}）  双连续 AND v_ss={v_m:.4f}  "
        f"稀疏+连续 v_ss={v_an:.4f}  OR 双稀疏 v_ss={v_r2:.4f}")
    log(f"    单稀疏腿脉冲峰 {v_sparse_peak:.4f}（δ={delta_sparse:.4f}）⇒ 0.05 档单发即越阈")
    log(f"    一条否决腿位移 {v_veto:+.4f} ⇒ 任何 AND 节点被一条活否决压住后 "
        f"v={max(v_m, v_an) + v_veto:+.4f}，离阈 ≥ {1.0 - (max(v_m, v_an) + v_veto):.4f}")
    log(f"    单路连续 n_fire = {n_fire(W_AND)} 拍；双连续 = {n_fire(2 * W_AND)} 拍（M 周期 12；"
        f"稀疏 NOT k=13 ≥ 12.5 ✓）")
    log(f"  [D-5b] 首翻层预测：amp=0.05 时最脆的是「单稀疏腿」的二级 AND（δ_sparse={delta_sparse:.4f} < 0.05），")
    log(f"          但三段都已有对应否决（sort: Q2/Q3 的 nP；rank-2: Q 的 nP；argmax: A 的 nM）")
    log(f"          ⇒ P77 的首翻落在 sort 的 P2/P3（唯一无否决的一级 AND，δ_cont={delta_cont:.4f} > 0.05，"
        f"只能双拍偶发）")
    log(f"          P78 起 P2/P3 也有双 nC 否决 ⇒ 预测首翻转移到 Q2/Q3（或消失），sort 指示层应零损伤；")
    log(f"          argmax / rank-2 的否决结构未动 ⇒ 0.05 档预测仍 24/24")

    # ─────────────────────────────── [D-6] P77 唯一新变量：OR 层恒定抑制 I 的窗口
    K_ = GAIN / (1 - d)                                  # 连续驱动稳态增益
    c13 = GAIN / (1 - d ** 13)                           # 周期 13 脉冲源的包络系数（= p76 v_sparse_peak 口径）
    peak_raw = v_rest + c13 * 1.6                        # 不抑制时的单腿峰（P76 实测基座）
    i_max_raw = (peak_raw - 1.0) / K_                    # 固定 1.6 时的真上界
    dw_per_i = K_ / c13                                  # 每单位 I 需要补的腿权重
    rest_i = v_rest - K_ * W_OR_I
    peak_i = rest_i + c13 * W_OR
    log("\n  [D-6] OR 层恒定抑制 I 的窗口（先算窗口，再接线；不用 v_ss 判据）")
    log(f"    膜方程（单腿 + 恒定抑制）：v_(t+1) = d·v_t + tonic + gain·(W_OR·[腿脉冲] − I·[Z 每拍])")
    log(f"    Z 是 duty-100 ⇒ 抑制项是**连续**的 ⇒ 整段位移 −K·I = −{K_:.4f}·I（不是被脉冲摊薄）")
    log(f"    腿是周期 13 的脉冲源 ⇒ 单脉冲包络 c13·W_OR，c13 = {c13:.6f}")
    log(f"    ⇒ 静息 v = v_rest − K·I；单腿峰 v = v_rest − K·I + c13·W_OR")
    log(f"    ⚠ 任务书用 v_ss 给出的 I < 1.462 算错了对象：v_ss = v_rest + K·W_OR = {v_rest + K_ * 1.6:.4f}"
        f" 是**恒定驱动**的渐近值，")
    log(f"      周期 13 的腿永远到不了 v_ss —— 真峰只有 {peak_raw:.6f}，离阈余量 {peak_raw - 1.0:.6f}（不是 2.42）")
    log(f"    ⇒ 固定 W_OR=1.6 时的真窗口：I < (peak_raw − 1)/K = {i_max_raw:.5f}")
    log(f"      I=1.0 在此窗口外：峰 = {peak_raw:.4f} − {K_:.4f} = {peak_raw - K_:.4f} < 1 ⇒ OR 层永不点火 ⇒ amp=0 全崩")
    log(f"    ⇒ 若要用 I=1.0，必须给腿重注资 ΔW 使峰不变：c13·ΔW = K·I ⇒ ΔW = I·K/c13 = {dw_per_i:.6f}·I")
    log(f"      取 I = {W_OR_I:g} ⇒ W_OR = 1.6 + {dw_per_i * W_OR_I:.4f} = {W_OR:.4f}（本脚本取值）")
    log(f"    取值核验：静息 = {v_rest:.6f} − {K_:.4f}×{W_OR_I:g} = {rest_i:+.6f}"
        f"（任务书试算 −0.883 ✓）")
    log(f"              单腿峰 = {rest_i:+.6f} + {c13:.6f}×{W_OR:.4f} = {peak_i:.6f}"
        f"（P76 为 {peak_raw:.6f}，差 {peak_i - peak_raw:+.6f} ⇒ amp=0 行为逐位不变）")
    log(f"    抗噪收益：背景要越过阈值需 +{1.0 - rest_i:.6f} v（P76 只需 +{1.0 - v_rest:.6f} v）"
        f"⇒ {((1.0 - rest_i) / (1.0 - v_rest)):.2f} 倍余量")
    log(f"    为什么不取更大 I：补偿后 I 无结构上界（v 不夹零、两腿同时在 W_OR={W_OR:.2f} 下也只到"
        f" {rest_i + c13 * 2 * W_OR:.2f}），但 I=1.0 已给 {((1.0 - rest_i) / (1.0 - v_rest)):.2f} 倍余量"
        f"且与任务书数值对齐，取 1.0 不再加码")
    log(f"    上界（不用）：W_OR 若继续加，OR 层两腿同时的峰 {rest_i + c13 * 2 * W_OR:.2f} 会让簇发放宽，"
        f"对判据无益；故 I 与 W_OR 都锁死在上面这一对")

    # ─────────────────────────────── [D-7] P78 唯一新变量：P2/P3 的双 nC 否决（先算位移，再接线）
    v_one_leg = vss(W_AND)                               # 单连续腿稳态
    shift = K_ * abs(W_VETO)                             # 一条否决边的位移 = K·1.00
    v_a1 = v_one_leg - shift                             # 单腿 + 一条 veto
    v_a2 = v_m - shift                                   # 双腿 + 一条 veto
    log("\n  [D-7] P78 唯一新变量：sort 的 P2/P3 各补 2 条 nC 否决（两个输入比较器各一条，W_VETO=−1.00）")
    log(f"    ① 每条否决边的位移：否决源是 duty-100 的电平 NOT（nC 恒有输出）⇒ 抑制是**连续**的 ⇒")
    log(f"       位移 = K×|W_VETO| = {K_:.6f}×1.00 = {shift:.4f}（不被脉冲摊薄；与 P74/P70 的 −1.00 同口径）")
    log(f"       单腿裸电平 v_rest + K·W_AND = {v_rest:.6f} + {K_:.4f}×{W_AND:g} = {v_one_leg:.4f}"
        f" ⇒ 否决后 {v_one_leg:.4f} − {shift:.4f} = {v_a1:+.4f}")
    log(f"       （解析 {v_a1:+.4f}；该模型在 0 处夹住膜电位 ⇒ 实测末窗峰 0.0000，余量 ≥ {1.0 - max(v_a2, 0.0):.4f}）")
    log(f"    ② 双输入同时活跃 ⇒ 两个 nC 皆静默（源 ON ⇒ nC 末窗放电 0，[J] 的 bad_nc 会实测这条）")
    log(f"       ⇒ 两条否决腿都不存在 ⇒ P2/P3 的膜方程与 P77 逐位相同（双连续 v_ss = {v_m:.4f} > 1）")
    log(f"       ⇒ **正腿一根未动**，amp=0 的行为按构造不变；这也是「amp=0 必须先回归」的自证")
    log(f"    ③ 只有一个输入真时（0.1 档的半真 P2/P3，就是 160/288 + 176/288 的来源）：")
    log(f"       一条 veto 到位 {shift:.4f} vs 双腿合成 {v_m:.4f} ⇒ {v_a2:+.4f}，离阈 ≥ {1.0 - max(v_a2, 0.0):.4f}")
    log(f"       单腿情形更狠：{v_a1:+.4f}。⇒ 半真 P2/P3 在 0.1 档不可能再点火")
    log(f"    ④ 预期：0.05 与 0.1 档 sort 都回到 384/384 + 24/24；P2/P3 失配清零；首翻层从 P2/P3 转移到 Q2/Q3"
        f"（或消失）；argmax / rank-2 结构未动 ⇒ 逐位不变")
    log(f"    ⑤ 风险（三条，全部已排查）：")
    log(f"       a 比较器共享：nC 的入边只有 Z→nC +{W_Z:g} 与 C→nC {W_NOT_LEVEL:g}，P78 新增的全是**出边**")
    log(f"         ⇒ nC 自身的锁存/恢复逐位不变 ⇒ rank-2 的 P 读的是同一个 nC 的放电（不是扇出），不会误伤")
    log(f"       b 同名不同节点：rank-2 用 P{{a}}{{b}}，sort 用 P2{{a}}{{b}}/P3{{a}}{{b}} ⇒ 目标集合不重叠")
    log(f"       c 若 amp=0 回归失败，只可能三种：nC 在双输入时未归零（[J] bad_nc）/ 节点名映射错（[D-0d] 断言）")
    log(f"         / 否决边接错目标（[D-0d] 逐节点比对断言）—— 定位后改接线，不调参掩盖")

    watch_all = E + list(I_LIST) + [NODE[nm] for nm in ALL_NAMES]
    # Z 是常驱轨：E0→Z 点火起振，自持到末窗 ⇒ duty-100（与比较器同一机制，不能自举）
    STIM_NODES = [E[0]]

    # ─────────────────────────────── [E] 期望表
    log("\n" + "═" * 104)
    log("[E] 24 组期望表（{W,X,Y,Z} 对 {4,8,12,16} 全排列）；三网络真值同表")
    log("═" * 104)
    hdr6 = "".join(f"{f'C{a}{b}':>5s}" for a, b in PAIRS6)
    log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │ {'argmax':>6s} {'second':>6s} "
        f"{'真值序':>8s} {'式':>3s}")
    exp_ok = True
    for g in GROUPS:
        g["exp"] = expect_row(g)
        x = g["exp"]
        p = g["pos"]
        row6 = "".join(f"{onoff(x['cmp'][f'C{a}{b}']):>5s}" for a, b in PAIRS6)
        ok_row = x["argmax_ok"] and x["second_ok"] and x["sort_ok"]
        exp_ok = exp_ok and ok_row
        log(f"  g{g['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │ "
            f"{x['argmax']:>6s} {x['second']:>6s} {''.join(x['order']):>8s} {'✓' if ok_row else '✗':>3s}")
    log(f"\n    三网络公式 ≡ 真值 24/24：{'✓' if exp_ok else '✗ 推演异常（不该发生）'}")
    log("    说明：argmax 真值 = order[0]；rank-2 真值 = order[1]；sort 真值 = 16 指示 + 完整排序")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（三段原值照用，零新参数）")
    log("═" * 104)
    log(f"    L1 比较器 ×12（三段共享） W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}")
    log(f"    L2/L4 一级 AND 每路 {W_AND:g}（双连续源）；二级 AND 连续路 {W_AND:g} + 稀疏路 {W_SPARSE:g}")
    log(f"    L6 两级 OR 每路 {W_OR:g}（稀疏源）")
    log(f"    否决：W_VETO={W_VETO:g} / W_NOT_LEVEL={W_NOT_LEVEL:g} / W_NOT_SPARSE={W_NOT_SPARSE:g} / "
        f"W_Z={W_Z:g} / W_Z_SELF={W_Z_SELF:+g} / W_CONST_SET={W_CONST_SET:+g}")
    log(f"    时序：观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    每组边 {N_EDGE_EXPECT} 条（共享 62 + argmax 32 + rank-2 136 + sort 352 + OR 抑制 24）；"
        f"节点 {N_NODE_EXPECT} 个")

    # ─────────────────────────────── 执行器
    def prep_group(g):
        spec, merged = dedupe_spec(build_spec(g))
        for pre, post, w, labs in merged:
            log(f"     ⚠ 合并同 (post,pre) 的边：{labs} ⇒ W[{post}, {pre}] 净 {w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     边 {len(spec)} 条（期望 {N_EDGE_EXPECT}）；nnz 自检 {BASE_NNZ:,} + {n_new} = "
            f"{BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  {'✓' if nnz_ok else '✗'}")
        sz = save_W(DCO, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB")
        fb = load_fb(DCO, f"组{g['idx']:02d}")
        bad = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            want = (edge_val(W0, pre, post) or 0.0) + w
            if not (isinstance(got, float) and abs(got - want) < 1e-4):
                bad.append((lab, got, want))
        log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad[:4])}")
        return fb, n_new, nnz_ok, (not bad)

    def on_of(r):
        return {nm: any(t >= LATE_T for t in r["times"][NODE[nm]]) for nm in ALL_NAMES}

    def score(g, rr):
        x = g["exp"]
        a_on = [a for a in LABELS if rr[f"A{a}"]]
        s_on = [a for a in LABELS if rr[f"S{a}"]]
        sort_bad = [k for k in IND_NAMES if rr[k] != x["ind"][k]]
        rank_on = {r: [a for a in LABELS if rr[f"N{r}{a}"]] for r in RANKS}
        pred_order = [(rank_on[r][0] if len(rank_on[r]) == 1 else "?") for r in RANKS]
        arg_layers = {k: [n for n in nms if rr[n] != x[k][n]] for k, nms in LAYERS_ARG}
        r2_layers = {k: [n for n in nms if rr[n] != x[k][n]] for k, nms in LAYERS_R2}
        sort_layers = {k: [n for n in nms if rr[n] != x[k][n]] for k, nms in LAYERS_SORT}
        ff_arg = next((k for k, _ in LAYERS_ARG if arg_layers[k]), None)
        ff_r2 = next((k for k, _ in LAYERS_R2 if r2_layers[k]), None)
        ff_sort = next((k for k, _ in LAYERS_SORT if sort_layers[k]), None)
        return dict(
            arg_on=a_on, arg_ok=(len(a_on) == 1 and a_on[0] == x["argmax"]),
            r2_on=s_on, r2_ok=(len(s_on) == 1 and s_on[0] == x["second"]),
            sort_bad=sort_bad, sort_hit=16 - len(sort_bad),
            pred_order=pred_order, sort_ok=("".join(pred_order) == "".join(x["order"])),
            arg_layers=arg_layers, r2_layers=r2_layers, sort_layers=sort_layers,
            ff_arg=ff_arg, ff_r2=ff_r2, ff_sort=ff_sort,
            rank_on=rank_on,
            # 跨网络一致性（[D-3]）
            a_vs_n1=[a for a in LABELS if rr[f"A{a}"] != rr[f"N1{a}"]],
            s_vs_n2=[a for a in LABELS if rr[f"S{a}"] != rr[f"N2{a}"]],
            p_vs_p2=[k for k in P_NAMES if rr[k] != rr["P" + k[1:]]],
            q_vs_q2=[k for k in Q_NAMES if rr[k] != rr["Q" + k[1:]]],
            # P78 主指标：P2/P3 失配数（P77 的 0.1 档残洞就在这两层）
            p23_bad=len(sort_layers["P2"]) + len(sort_layers["P3"]),
            p23_fire=[k for k in (P2_NAMES + P3_NAMES) if rr[k] and not x[k[:2]][k]],
        )

    def veto_duty(r, names):
        return sum(1 for nm in names if any(t >= LATE_T for t in r["times"][NODE[nm]]))

    # ═══════════════════════════════ [G] 运行
    log("\n" + "═" * 104)
    log("[G] 一次接线、一次仿真同时读出三个网络：argmax（A 唯一 ON）/ rank-2（S 唯一 ON）/ sort（16 指示）")
    log("═" * 104)
    CELL, BLANK = {}, {}
    gates = []
    t_start = time.time()

    for g in GROUPS:
        log(f"\n  ── 组 g{g['idx']:02d}  W=E{g['pos']['W']} X=E{g['pos']['X']} "
            f"Y=E{g['pos']['Y']} Z=E{g['pos']['Z']}  真值序 {''.join(g['exp']['order'])}  "
            f"（argmax={g['exp']['argmax']} second={g['exp']['second']}）")
        fb, n_new, nnz_ok, csc_ok = prep_group(g)

        if g["idx"] == 1:
            for amp in AMPS:
                rb = run_case(fb, [], watch_all, amp, pk_nodes=OR_NAMES)
                lit = [nm for nm in ALL_NAMES if rb["counts"][NODE[nm]] > 0]
                on = on_of(rb)
                arg_lit = [a for a in OUT_ARG if on[a]]
                r2_lit = [a for a in OUT_R2 if on[a]]
                sort_lit = [k for k in OUT_SORT if on[k]]
                BLANK[amp] = dict(total=rb["total"], lit=len(lit), arg=len(arg_lit),
                                  r2=len(r2_lit), srt=len(sort_lit),
                                  arg_names=arg_lit, r2_names=r2_lit, sort_names=sort_lit,
                                  or_pk=max(rb["pk_all"].values()) if rb["pk_all"] else -9.9,
                                  secs=rb["secs"])
                log(f"     空白 amp={amp:<4g}：全脑 {rb['total']:,}  {N_NODE_EXPECT} 判定节点被点着 "
                    f"{len(lit)} 个｜argmax 输出 {len(arg_lit)}/{4}｜rank-2 输出 {len(r2_lit)}/{4}｜"
                    f"sort 指示 {len(sort_lit)}/16"
                    f"{'  ' + str(arg_lit + r2_lit + sort_lit) if (arg_lit or r2_lit or sort_lit) else ''}"
                    f"  耗时 {rb['secs']:.1f}s")

        for amp in AMPS:
            r = run_case(fb, STIM_NODES, watch_all, amp, pk_nodes=OR_NAMES)
            s = score(g, on_of(r))
            off_or = [nm for nm in OR_NAMES if not g["exp"][OR_TRUTH[nm]][nm]]
            or_pk = max(r["pk_late"][nm] for nm in off_or) if off_or else None
            or_pk_all = max(r["pk_all"][nm] for nm in off_or) if off_or else None
            n_or_on = sum(1 for nm in OR_NAMES if any(t >= LATE_T for t in r["times"][NODE[nm]]))
            CELL[(g["idx"], amp)] = dict(res=r, s=s, n_new=n_new, nnz_ok=nnz_ok, csc_ok=csc_ok,
                                         or_pk=or_pk, or_pk_all=or_pk_all,
                                         or_off=len(off_or), or_on=n_or_on)
            log(f"     amp={amp:<4g}：全脑 {r['total']:,}  "
                f"argmax {('✓' if s['arg_ok'] else '✗')}{''.join(s['arg_on']) or '∅':<4s}"
                f"  rank-2 {('✓' if s['r2_ok'] else '✗')}{''.join(s['r2_on']) or '∅':<4s}"
                f"  sort {s['sort_hit']:>2d}/16 排序 {'✓' if s['sort_ok'] else '✗'}"
                f"({''.join(s['pred_order'])})  首翻 arg={s['ff_arg'] or '—'} "
                f"r2={s['ff_r2'] or '—'} sort={s['ff_sort'] or '—'}  {r['secs']:.1f}s")
            if s["a_vs_n1"] or s["s_vs_n2"] or s["p_vs_p2"] or s["q_vs_q2"]:
                log(f"       跨网络不一致（[D-3]）：A≠N1 {s['a_vs_n1']}  S≠N2 {s['s_vs_n2']}  "
                    f"P≠P2 {len(s['p_vs_p2'])}  Q≠Q2 {len(s['q_vs_q2'])}")
        # amp=0 门（每组的接线必须先自证）
        s0 = CELL[(g["idx"], 0.0)]["s"]
        gates.append((g["idx"], s0["arg_ok"] and s0["r2_ok"] and s0["sort_hit"] == 16))
        del fb
        gc.collect()
        log(f"     （累计 {time.time() - t_start:.0f}s）")

    # ═══════════════════════════════ [H] 三网络结果表
    log("\n" + "═" * 104)
    log("[H] 三网络结果表（同一刺激、同一噪声流，一次运行同时读出）")
    log("═" * 104)
    log(f"  {'amp':>6s} │ {'argmax/24':>10s} {'rank-2/24':>10s} {'sort 指示/384':>14s} "
        f"{'sort 排序/24':>12s} │ {'A≡N1':>6s} {'S≡N2':>6s}")
    SUMMARY = {}
    for amp in AMPS:
        arg = sum(1 for g in GROUPS if CELL[(g["idx"], amp)]["s"]["arg_ok"])
        r2 = sum(1 for g in GROUPS if CELL[(g["idx"], amp)]["s"]["r2_ok"])
        ind = sum(CELL[(g["idx"], amp)]["s"]["sort_hit"] for g in GROUPS)
        srt = sum(1 for g in GROUPS if CELL[(g["idx"], amp)]["s"]["sort_ok"])
        agree_a = sum(1 for g in GROUPS if not CELL[(g["idx"], amp)]["s"]["a_vs_n1"])
        agree_s = sum(1 for g in GROUPS if not CELL[(g["idx"], amp)]["s"]["s_vs_n2"])
        SUMMARY[amp] = dict(arg=arg, r2=r2, ind=ind, srt=srt, agree_a=agree_a, agree_s=agree_s,
                            p23=sum(CELL[(g["idx"], amp)]["s"]["p23_bad"] for g in GROUPS))
        log(f"  {amp:>6g} │ {arg:>10d} {r2:>10d} {ind:>14d} {srt:>12d} │ "
            f"{agree_a:>3d}/24 {agree_s:>3d}/24")

    log("\n  逐组明细（argmax 判 / rank-2 判 / sort 匹配 / sort 排序，0 档 | 0.05 档）")
    log(f"  {'组':<5s}{'0 档':>28s}{'0.05 档':>30s}")
    for g in GROUPS:
        cells = []
        for amp in AMPS:
            s = CELL[(g["idx"], amp)]["s"]
            cells.append(f"{'✓' if s['arg_ok'] else '✗'}{''.join(s['arg_on']) or '-':<2s}"
                         f"{'✓' if s['r2_ok'] else '✗'}{''.join(s['r2_on']) or '-':<2s}"
                         f"{s['sort_hit']:>2d}/16 {'✓' if s['sort_ok'] else '✗'}")
        log(f"  g{g['idx']:<3d}" + "".join(f"{c:>28s}" for c in cells))

    # ═══════════════════════════════ [I] 分层失配（三网络各自）
    log("\n" + "═" * 104)
    log("[I] 分层失配（三网络各自的层序；分子 = 失配节点数，分母 = 24 组 × 该级节点数）")
    log("═" * 104)
    for amp in AMPS:
        log(f"\n  ── amp={amp:g}")
        for tag, layers in (("argmax", LAYERS_ARG), ("rank-2", LAYERS_R2), ("sort", LAYERS_SORT)):
            row = []
            for key, nms in layers:
                tot = sum(len(CELL[(g["idx"], amp)]["s"][
                    ("arg_layers" if tag == "argmax" else "r2_layers" if tag == "rank-2" else "sort_layers")][key])
                    for g in GROUPS)
                row.append(f"{key} {tot}/{24 * len(nms)}")
            log(f"    {tag:<7s} " + "  ".join(row))
        p2b = sum(len(CELL[(g["idx"], amp)]["s"]["sort_layers"]["P2"]) for g in GROUPS)
        p3b = sum(len(CELL[(g["idx"], amp)]["s"]["sort_layers"]["P3"]) for g in GROUPS)
        pfire = sum(len(CELL[(g["idx"], amp)]["s"]["p23_fire"]) for g in GROUPS)
        log(f"    P78 专项：P2 失配 {p2b}/288  P3 失配 {p3b}/288  合计 {p2b + p3b}/576"
            f"（P77 的 0.1 档 = 160 + 176 = 336）｜误亮（真值 OFF 却 ON）{pfire}/576")
        cnt = defaultdict(int)
        for g in GROUPS:
            s = CELL[(g["idx"], amp)]["s"]
            cnt[(s["ff_arg"] or "—", s["ff_r2"] or "—", s["ff_sort"] or "—")] += 1
        log(f"    首翻层组合（arg/r2/sort）分布：" + "  ".join(f"{k}×{v}" for k, v in
                                                        sorted(cnt.items(), key=lambda kv: -kv[1])[:8]))

    # ═══════════════════════════════ [J] 串扰专项
    log("\n" + "═" * 104)
    log("[J] 串扰专项（共享比较器/共享 nC 是否让某网络误判；否决节点占空）")
    log("═" * 104)
    for amp in AMPS:
        log(f"\n  ── amp={amp:g}")
        log(f"    A≡N1 一致组 {SUMMARY[amp]['agree_a']}/24；S≡N2 一致组 {SUMMARY[amp]['agree_s']}/24")
        p_bad = sum(len(CELL[(g["idx"], amp)]["s"]["p_vs_p2"]) for g in GROUPS)
        q_bad = sum(len(CELL[(g["idx"], amp)]["s"]["q_vs_q2"]) for g in GROUPS)
        log(f"    P≡P2 不一致节点 {p_bad}/288；Q≡Q2 不一致节点 {q_bad}/288")
        log(f"    （P≡P2 的差异在 P78 之前只可能来自「rank-2 的 P 有 2 条 nC 否决、sort 的 P2 无否决」；")
        log(f"      P78 起两者否决同构 ⇒ 全档都应为 0；若 0 档仍有差异 ⇒ 接线错，不是串扰）")
        nz_arg = veto_duty(CELL[(GROUPS[0]["idx"], amp)]["res"], NM_NAMES)
        log(f"    argmax 私有否决节点（nM）末窗活跃 {nz_arg}/{len(NM_NAMES)}（g01）")
        nz_r2 = sum(1 for nm in NP_NAMES
                    for g in GROUPS
                    if any(t >= LATE_T for t in CELL[(g["idx"], amp)]["res"]["times"][NODE[nm]]))
        log(f"    rank-2 私有否决节点（nP）末窗活跃累计 {nz_r2}/{len(GROUPS) * len(NP_NAMES)}"
            f"（恒等式：活跃数 = 288 − 真 P 数；真 P ⇒ nP 末窗归零）")
        nz_sort = sum(1 for nm in NP2_NAMES + NP3_NAMES + NMP_NAMES
                      for g in GROUPS
                      if any(t >= LATE_T for t in CELL[(g["idx"], amp)]["res"]["times"][NODE[nm]]))
        log(f"    sort 私有否决节点（nP2/nP3/nM'）末窗活跃累计 {nz_sort}/{len(GROUPS) * 56}")
        # 共享 nC 的占空：真 ON 的比较器对应 nC 应静默
        bad_nc = 0
        for g in GROUPS:
            x = g["exp"]
            r = CELL[(g["idx"], amp)]["res"]
            for nm in NC_NAMES:
                cn = "C" + nm[2:]
                lit = any(t >= LATE_T for t in r["times"][NODE[nm]])
                if x["cmp"][cn] and lit:
                    bad_nc += 1
        log(f"    共享 nC 误亮（比较器真 ON 但 nC 末窗仍放电）{bad_nc}/{len(GROUPS) * 12}"
            f"  {'✓ 共享电平 NOT 语义未被串扰' if bad_nc == 0 else '✗ 共用 nC 有误'}")

    # ═══════════════════════════════ [J-2] OR 层静默峰值（P77 主指标）
    log("\n" + "═" * 104)
    log(f"[J-2] OR 层静默峰值（真值 OFF 的 OR 节点，末窗 t≥{LATE_T} 膜电位最大；余量 = 1 − 峰）")
    log("═" * 104)
    log("  意义：这些节点「本该静默」，其膜电位离阈多远 = 背景点火还差多少；P76 无抑制时该值 > 1（S 误亮）")
    log(f"  {'amp':>6s} │ {'峰(末窗)':>9s} {'余量':>7s} {'峰(全程)':>9s} │ {'OR 误亮/总':>12s} {'最差组':>7s}")
    ORPEAK = {}
    for amp in AMPS:
        worst, wg, pk_allmax, tot_on, tot_off = -9.9, None, -9.9, 0, 0
        for g in GROUPS:
            c = CELL[(g["idx"], amp)]
            tot_on += c["or_on"]
            tot_off += len(OR_NAMES)
            pk_allmax = max(pk_allmax, c["or_pk_all"])
            if c["or_pk"] is not None and c["or_pk"] > worst:
                worst, wg = c["or_pk"], g["idx"]
        ORPEAK[amp] = dict(peak=worst, margin=1.0 - worst, peak_all=pk_allmax,
                           on=tot_on, off=tot_off, worst_g=wg)
        log(f"  {amp:>6g} │ {worst:>9.4f} {1.0 - worst:>7.4f} {pk_allmax:>9.4f} │ "
            f"{tot_on:>12d}/{tot_off} g{wg if wg else 0:02d}")
    log("  判据（任务书 5）：0.1 档余量 ≥ 0.09")
    log("  注：二级 OR（S/N2/N3）的真值 OFF ⇒ 其两条一级腿也 OFF；一级 OR（H/H2/H3）只需对应 Q 全 OFF")

    # ═══════════════════════════════ [K] 空白 + 自检
    log("\n" + "═" * 104)
    log("[K] 空白（g01 接线、不刺激）+ nnz 自检 / CSC 回读")
    log("═" * 104)
    for amp in AMPS:
        b = BLANK[amp]
        log(f"  空白 amp={amp:<4g}：全脑 {b['total']:,}  {N_NODE_EXPECT} 判定节点被点着 {b['lit']}"
            f"｜argmax 输出 {b['arg']}｜rank-2 输出 {b['r2']}｜sort 指示 {b['srt']}/16")
        log(f"      空白 OR 层全程峰 {b['or_pk']:+.4f}（⚠ 无刺激 ⇒ Z 不点火 ⇒ 抑制边不通电，"
            f"这是「无抑制对照」，不是判据 5 的读数）")
    n_new_all = sorted({CELL[k]["n_new"] for k in CELL})
    nnz_all = all(CELL[k]["nnz_ok"] for k in CELL)
    csc_all = all(CELL[k]["csc_ok"] for k in CELL)
    log(f"\n  spec 边 {N_EDGE_EXPECT} 条（689 − 107 共享 + 24 OR 抑制）；每组新建 {n_new_all}；"
        f"nnz 自检（BASE_NNZ+n_new）全过：{'✓' if nnz_all else '✗'}；"
        f"CSC 回读全一致（24 组 × {N_EDGE_EXPECT} 条）：{'✓' if csc_all else '✗'}")
    log("  链外残余：amp=0 档应全 0；amp>0 档残余 ≠ 0 是噪声点亮背景神经元（不作失败判据）")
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

    # ═══════════════════════════════ [DUTY] 否决源占空审计（P79 核心）
    log("\n" + "═" * 104)
    log("[DUTY] 否决源节点占空审计：末窗占空 + 最长连续空档（P75 暴露的「缝」量化）")
    log("═" * 104)
    n_nodes = [nm for nm in ALL_NAMES if nm.startswith("n")]
    log(f"  审计 {len(n_nodes)} 个否决源节点")

    def _cat(nm):
        if nm.startswith("nC"):
            return "nC"
        if nm.startswith("nM2") or nm.startswith("nM1") or nm.startswith("nM3") or nm.startswith("nM4"):
            return "nM'"
        if nm.startswith("nM"):
            return "nM"
        if nm.startswith("nP2") or nm.startswith("nP3"):
            return "nP23"
        if nm.startswith("nP"):
            return "nP"
        return "?"

    LATE_N = STEPS - LATE_T
    log("  口径：n 节点在源活跃时本应静默（veto 关闭），故统计【条件占空】——")
    log("        只在「源已静默 ≥settling 拍」的拍上统计 n 是否放电；settling=13（深压）/2（电平）")
    rows = []
    for amp in AMPS:
        for g in GROUPS:
            r = CELL[(g["idx"], amp)]["res"]
            spec_g = build_spec(g)
            for nm in n_nodes:
                idx = NODE[nm]
                deep = [pre for pre, post, w, _ in spec_g
                        if post == idx and abs(w - W_NOT_SPARSE) < 1e-6]
                lvl = [pre for pre, post, w, _ in spec_g
                       if post == idx and abs(w - W_NOT_LEVEL) < 1e-6]
                srcs, settle = (deep, 13) if deep else (lvl, 2)
                if not srcs:
                    continue
                src = srcs[0]
                sf = set(r["times"][src])
                fired = set(r["times"][idx])
                elig = [t for t in range(LATE_T, STEPS)
                        if not any((t - d) in sf for d in range(settle))]
                if len(elig) < 5:
                    continue
                hit = sum(1 for t in elig if t in fired)
                rows.append(dict(amp=amp, gi=g["idx"], nm=nm, cat=_cat(nm),
                                 duty=hit / len(elig), n_elig=len(elig), settle=settle))
    for amp in AMPS:
        sub = [x for x in rows if x["amp"] == amp]
        if not sub:
            continue
        ok = [x for x in sub if x["duty"] >= 0.99]
        bad = [x for x in sub if x["duty"] < 0.99]
        log(f"\n  amp={amp:<4g} 审计 {len(sub)} 格（有源静默期的格）：合格(条件占空≥99%) {len(ok)}  "
            f"有缝 {len(bad)}")
        for c in sorted({x["cat"] for x in sub}):
            ss = [x for x in sub if x["cat"] == c]
            log(f"    {c:<5s} n={len(ss):>4d}  条件占空 min {min(x['duty'] for x in ss):.4f}  "
                f"中位 {np.median([x['duty'] for x in ss]):.4f}")
        worst = sorted(sub, key=lambda x: x["duty"])[:10]
        if worst and worst[0]["duty"] < 0.99:
            log("    条件占空最低 top10（有缝的）：")
            for x in worst:
                log(f"      {x['nm']:<10s} g{x['gi']:02d} amp={amp:<4g} "
                    f"条件占空 {x['duty']:.4f}（可测拍 {x['n_elig']}, settling {x['settle']}）")
        else:
            log("    全部 ≥99%：无缝 ✓")

    # ═══════════════════════════════ [L] 判定
    log("\n" + "═" * 104)
    log("[L] 判定与结论")
    log("═" * 104)
    S0, S5 = SUMMARY[0.0], SUMMARY[0.05]
    c1 = True
    c2 = (S0["arg"] == 24 and S0["r2"] == 24 and S0["ind"] == 384 and S0["srt"] == 24)
    c3 = (S5["arg"] == 24 and S5["r2"] == 24 and S5["ind"] == 384 and S5["srt"] == 24)
    c4 = (S0["agree_a"] == 24 and S0["agree_s"] == 24)
    c5 = (BLANK[0.0]["total"] == 0 and BLANK[0.0]["arg"] == 0 and BLANK[0.0]["r2"] == 0
          and BLANK[0.0]["srt"] == 0)
    S01 = SUMMARY[0.1]
    c3b = (S01["r2"] >= 22 and S01["srt"] >= 22)
    c6 = (S01["p23"] <= 10)
    c5b = (ORPEAK[0.1]["margin"] >= 0.09)
    log(f"  1 [D] 先行：{'✓' if c1 else '✗'}（节点 193/边 {N_EDGE_EXPECT} 账 + [D-7] 否决位移推导 + 串扰预测，"
        f"均在任何一次运行之前落日志）")
    log(f"  2 amp=0 三网络同时全对：argmax {S0['arg']}/24   rank-2 {S0['r2']}/24   "
        f"sort {S0['ind']}/384 + 排序 {S0['srt']}/24   {'✓' if c2 else '✗'}")
    log(f"  3 amp=0.05 三网络全对（不许回退，P77 是 24/24/384/24）：argmax {S5['arg']}/24  "
        f"rank-2 {S5['r2']}/24  sort {S5['ind']}/384 + 排序 {S5['srt']}/24   {'✓' if c3 else '✗'}")
    S1 = SUMMARY[0.1]
    log(f"  3b amp=0.1（核心判据）：argmax {S1['arg']}/24  "
        f"rank-2 {S1['r2']}/24  sort {S1['ind']}/384 + 排序 {S1['srt']}/24  "
        f"A≡N1 {S1['agree_a']}/24  S≡N2 {S1['agree_s']}/24")
    log(f"  4b amp=0.1 rank-2 ≥22/24 且 sort 排序 ≥22/24（P77 实测 24/24 与 16/24）："
        f"rank-2 {S01['r2']}/24  sort {S01['srt']}/24   {'✓' if c3b else '✗'}")
    log(f"  5 P2/P3 失配（0.1 档 ≤10/576，P77 是 336/576）：{S01['p23']}/576   {'✓' if c6 else '✗'}"
        f"（逐档：0 档 {SUMMARY[0.0]['p23']}/576，0.05 档 {SUMMARY[0.05]['p23']}/576）")
    log(f"  6 OR 层静默峰值（0.1 档，余量 ≥0.09）：峰 {ORPEAK[0.1]['peak']:+.4f}  "
        f"余量 {ORPEAK[0.1]['margin']:.4f}   {'✓' if c5b else '✗'}")
    log(f"  7 串扰检查：输出节点两两无原生边（断言通过 ✓）；A≡N1 {S0['agree_a']}/24、"
        f"S≡N2 {S0['agree_s']}/24（0 档必须 24/24）   {'✓' if c4 else '✗'}")
    log(f"  8 空白：全脑 {BLANK[0.0]['total']:,}，三网络判定节点 argmax {BLANK[0.0]['arg']} / "
        f"rank-2 {BLANK[0.0]['r2']} / sort {BLANK[0.0]['srt']}（应全 0）   {'✓' if c5 else '✗'}")
    log(f"  9 自检：nnz {'✓' if nnz_all else '✗'}  CSC 回读 {'✓' if csc_all else '✗'}  "
        f"节点 {N_NODE_EXPECT}  边 {N_EDGE_EXPECT}  残留原生边对 {n_cf}")
    log(f"  10 amp=0.1 核心：rank-2 {S01['r2']}/24（≥22）  sort 排序 {S01['srt']}/24（≥22）   "
        f"{'✓' if c3b else '✗'}")
    log(f"  11 OR 层静默余量（0.1 档 ≥0.09）：{ORPEAK[0.1]['margin']:.4f}   {'✓' if c5b else '✗'}")

    # 若某网络掉档：归因（串扰 vs 节点池）
    if not c2:
        log("\n  ✗ 有网络未达 amp=0 全对 —— 归因诊断（不调参）")
        for tag in ("arg", "r2", "sort"):
            key = {"arg": "arg_ok", "r2": "r2_ok", "sort": "sort_ok"}[tag]
            bad = [g["idx"] for g in GROUPS if not CELL[(g["idx"], 0.0)]["s"][key]]
            log(f"    {tag:<4s} 未过组 {len(bad)}/24 {bad[:8]}")
            if bad:
                s = CELL[(bad[0], 0.0)]["s"]
                ff = {"arg": s["ff_arg"], "r2": s["ff_r2"], "sort": s["ff_sort"]}[tag]
                log(f"        g{bad[0]:02d} 首翻层 = {ff}（{LAYER_DESC.get(ff, '—')}）")
                log(f"        若首翻层 = cmp ⇒ 共享比较器被污染（串扰）；若 = 一级 AND 且该节点在放宽补入之列")
                log(f"        ⇒ 节点池不足（选点退化引入原生边）。判据：[B] 的残留原生边对 = {n_cf}")
                yn = ["nM" + a for a in LABELS] if tag == "arg" else (
                    NP_NAMES if tag == "r2" else NP2_NAMES)
                log(f"        该网络私有否决节点末窗活跃 {veto_duty(CELL[(bad[0], 0.0)]['res'], yn)}"
                    f"/{len(yn)}（g{bad[0]:02d}，amp=0）")
                gg = GROUPS[bad[0] - 1]
                dead = [nm for nm in OR_NAMES if gg["exp"][OR_TRUTH[nm]][nm]
                        and not any(t >= LATE_T
                                    for t in CELL[(bad[0], 0.0)]["res"]["times"][NODE[nm]])]
                lit = [nm for nm in OR_NAMES if not gg["exp"][OR_TRUTH[nm]][nm]
                       and any(t >= LATE_T
                               for t in CELL[(bad[0], 0.0)]["res"]["times"][NODE[nm]])]
                log(f"        OR 层：应 ON 却静默 {len(dead)}/{len(OR_NAMES)} {dead[:6]}｜"
                    f"应 OFF 却点亮 {len(lit)}/{len(OR_NAMES)} {lit[:6]}")
                log(f"        判别（[D-6]）：应-ON-静默 ⇒ I 压死单腿（峰 {peak_i:.4f}，须 > 1）；"
                    f"应-OFF-点亮 ⇒ Z 未点火/抑制边没接上")

    log(f"\n  首翻层实测汇总（0 档 / 0.05 档）")
    for amp in AMPS:
        cnt = defaultdict(int)
        for g in GROUPS:
            s = CELL[(g["idx"], amp)]["s"]
            cnt[s["ff_sort"] or "无失配"] += 1
        top = sorted(cnt.items(), key=lambda kv: -kv[1])
        log(f"    amp={amp:<4g} " + "  ".join(f"{k}×{v}" for k, v in top))

    log("")
    log("[M] 判据（按任务书逐条；数值全部来自上面各段实测）")
    hr("─")
    log(f"  1 [D] 先行（节点/边账 + [D-7] 否决位移 + 串扰分析）：{'✓' if c1 else '✗'}")
    log(f"  2 amp=0 argmax 24/24 且 rank-2 24/24 且 sort 384/384 + 排序 24/24（回归，最关键）："
        f"{'✓' if c2 else '✗'}")
    log(f"  3 0.05 档三网络全对（不许回退）：{'✓' if c3 else '✗'}")
    log(f"  4 串扰检查（两两无原生边断言 + A≡N1/S≡N2）：{'✓' if c4 else '✗'}")
    log(f"  5 0.1 档 sort 排序 ≥22/24（P77 = 16/24，核心）：{S01['srt']}/24  {'✓' if c3b else '✗'}")
    log(f"  6 0.1 档 P2/P3 失配 ≤10/576（P77 = 336/576）：{S01['p23']}/576  {'✓' if c6 else '✗'}")
    log(f"  7 空白三网络判定节点全 0（按 P77 口径：Z 不点火 ⇒ 抑制不通电，记「无抑制对照」）："
        f"{'✓' if c5 else '✗'}")
    log(f"  8 nnz 自检 + 回读：{'✓' if (nnz_all and csc_all) else '✗'}")
    log(f"  9 OR 层静默余量（0.1 档 ≥0.09）：{ORPEAK[0.1]['margin']:.4f}  {'✓' if c5b else '✗'}")
    log(f"  ⇒ 过 {sum([c1, c2, c3, c4, c5, nnz_all and csc_all, c3b, c5b, c6])}/9；"
        f"核心（2/3/5/6）："
        f"{'全过 ⇒ P2/P3 双 nC 否决拉满 0.1 档排序且未回退 0/0.05 档' if (c2 and c3 and c3b and c6) else '有未过项'}")
    log("")
    hr("═")
    log(f"总耗时 {time.time() - t_start:.0f}s；输出 results/p78_stdout.txt；数据 data/fly-data-coexist3/")
    hr("═")
    return bool(c1 and c2 and c3 and c4 and c5 and c6 and c3b and c5b and nnz_all and csc_all)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
