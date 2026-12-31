"""P45：第二大选择网络（rank-2 selection）—— 12 比较器（6 对×2 方向）+ 4 个 second 块（3 支两级 AND + 两级 OR）

结论先行 —— 语义推演（写进日志、再跑）
--------------------------------------------------------------------
L0 公式（rank-2 = 第二大）：
    second_W = (X>W ∧ W>Y ∧ W>Z) ∨ (Y>W ∧ W>X ∧ W>Z) ∨ (Z>W ∧ W>X ∧ W>Y)
    即 W 输给恰好一个、且赢其余两个 —— 三个「一输两赢」分支的 OR；second_X/Y/Z 同构。
    每个 second 块 = 3 个三文字分支 + 1 个 3 输入 OR（= 两级 2 输入 OR）。
    分支是三文字 AND ⇒ 两级：P（双连续源 AND）→ Q（混合源 AND）；
    块级 3 输入 OR ⇒ 两级：H（Q0∨Q1）→ S（H∨Q2）。
    为什么不用「先 OR 两个连续比较器再 AND」：那要求 (a>c)∨(a>d) ≡ (a>c)∧(a>d)，
    反例「a 输给 c 但赢 d」⇒ 前者真后者假 ⇒ 该等价变形不存在（beat 文字不可先 OR）；
    loss 文字的 OR 表示「输给至少一个」，与「恰好输一个」也不等价。
    ⇒ 最省的合法结构就是 P→Q（分支两级 AND）+ H→S（块级两级 OR），无更省变形。
    本结构全部权重取自已验证值（P26/P31/P32/P35/P36/P37），零新自由参数。

L1 比较器（P31/P32/P34/P37 已验证，不重标定）：W_SET=+60  W_RST=−60  W_SELF=+30
    E[i] 于 t=i 起放电；输入 index>=3 稳态节点（本实验 {4,8,12,16} ✓）
    C_ab = 比较器(set E[pos(a)], reset E[pos(b)]) ⇒ ON ⟺ pos(a) > pos(b)（a 更远 ⇒ 更大）

L2 P 层 = 分支前两文字（两个比较器，双连续源 duty-1）→ 每路 W_AND=0.103（P26/P32/P37 已验证）
    单路 v_ss(0.103)=0.9428 <1 静默；双路 v_ss(0.206)=1.1133 >1 点火，周期 12 拍
    P{a}{b} = C{b}{a} ∧ C{a}{c}（b=输的对手，c=其余对手中第一个）

L3 Q 层 = P（稀疏周期12）∧ C（连续 duty-1）—— 混合源，与 P37 F_all / P43 A 层完全同构
    连续路 C → 0.103；稀疏路 P → W_SPARSE=0.56（P37 解析窗口 [0.4241,0.7025) 中值，复算在内，非搜索）
    Q{a}{b} = P{a}{b} ∧ C{a}{d}（d=其余对手中第二个）⇒ Q ON ⟺ 该分支三文字全真

L4 H 层（块内第一级 OR，2 输入）：输入 = Q 输出（ON 时周期 12 稀疏，占空 ~8%）
    稀疏源口径 → 每路 W_OR=1.6（P35/P36 已验证；连续源口径 0.2 已验但本轮输入不是连续源，不适用）
    机理复算：单脉冲前 v≈v_rest*(1-decay^12)=0.702，脉冲后 v'=0.702*decay+tonic+0.3*1.6=1.195>1 ⇒ 每脉冲点火；
    无输入 → v→v_rest=0.772<1 静默（OR 无自持、不锁存）
    H{a} = Q{a}{o0} ∨ Q{a}{o1}（o = 其余对手按字母序前两个）

L5 S 层（块内第二级 OR，即 second 块输出）：输入 = H（ON 时周期12 稀疏）+ Q{a}{o2}（周期12 稀疏）
    两级输入类型相同（均为稀疏源）⇒ 每路仍 W_OR=1.6（同 L4 口径）
    S{a} = H{a} ∨ Q{a}{o2} ⇒ S ON ⟺ a 恰好输一个且赢其余两个 = a 是第二大

L6 瞬态：比较器瞬态放电 ⊆ [4,16)（set 先于 reset 的 OFF 比较器）；P/Q/H/S 均无自持不锁存
    ⇒ 末窗 t≥220 读数只由锁存态决定（P37 L3b / P43 L4 同理）

L7 互斥推演（one-hot，结构保证；[E] 表对全部 24 排列逐组验证）：
    (i) 块内：分支(b_i) 与 分支(b_j) 不可同真 —— 分支(b_i) 含文字 a>b_j，分支(b_j) 含文字 b_j>a，矛盾。
    (ii) 块间：S_a 真 ⇒ 恰一个 b>a 且 a 打赢其余两个 ⇒ a 恰为全序第 2 名；
         {4,8,12,16} 互异 ⇒ 第 2 名唯一 ⇒ 至多一个 S 块为真。
    (iii) 存在性：全序必有第 2 名 ⇒ 恰一个 S 块为真；对全部 24 排列 second 唯一，无「必然双 ON」组。
    (iv) 物理层：OR/AND 无自持 ⇒ 实测互斥 = 上游单路/双路静默的物理检验（双 ON ⇒ 静默被破坏，属接线/权重问题）。

24 组 = {W,X,Y,Z} 对 {4,8,12,16} 的全排列（沿用 P43 位置映射）；刺激 E0 前 150 步，STEPS=320，末窗 t≥220

节点/边规模（vs P43 的 20 节点 52 边）：
    12 比较器 + 12 P + 12 Q + 4 H + 4 S = 44 个读出节点
    36（比较器）+ 12×4（P/Q）+ 4×4（H/S）= 100 条新增边/组；nnz 期望 25,582,997+100
    44 个两两无原生边节点 > KCab 池上限（只读探针实测 KCab 独立集 ≈22，P43 要 20 已贴边）⇒
    节点选法沿用 P37/P43 全部判据（与 E/I 无原生边、无自接、两两无原生边、max|w_out|<0.130），
    但类型按白名单顺序尝试（KCab → T2a → T5a → T3 → pDm8），取第一个凑齐 44 的类型；不改任何权重口径。

判据（任务书 5 条）
  1 预测 second（唯一 ON 的 S 块）= 真值（位置第二远的元素）：24/24【核心】
  2 每组恰好 1 个 S 块 ON（one-hot 互斥）：24/24；记录 0 或 ≥2 ON 的组
  3 比较器判定与真值一致：任务书 6 对 24×6=144；附全 12 方向 24×12=288
  4 链外残余 0、nnz 自检（新增边数=接线数 100）、CSC 回读
  5 空白对照（不刺激）全 0
  失败处理：打印失败组 second 层（H/S）逐拍 + 末电位，分层判定
            「比较器错（前提层）/ P 没接住（0.103 双连续）/ Q 没接住（0.56+0.103 混合）/
              OR 没接住（1.6 窗口或相位）/ 逻辑推演错（期望表本身）」；不调参搜索，如实报。

硬约束：只写 src/build/p45_second.py、results/p45_second.log、data/fly-data-second/；
        不碰 fly-data-learn / fly-data-hard / fly-data-sp 等其他 data 目录；不改 docs；不 commit；一次跑完。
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")          # 原件（只读）
DSEC = os.path.join(ROOT, "data", "fly-data-second")          # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p45_second.log")

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220               # 观察窗 t≥220（STEPS=320）
TRACE_N = 30

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0               # 比较器置位（已验证照用）
W_RST = -60.0              # 比较器复位（已验证照用）
W_SELF = 30.0              # 比较器自持（已验证照用）
W_AND = 0.103              # 双连续源 AND 每路 / 混合源连续路（P26/P32/P37 已验证）
W_SPARSE = 0.56            # 稀疏源(周期12) → AND：P37 解析窗口 [0.4241,0.7025) 中值（本轮 [D] 复算）
W_OR = 1.6                 # 稀疏源(周期12) → OR 每路（P35/P36 已验证；连续源口径 0.2 不适用本轮）

BASE_NNZ = 25582997
CELL_PRIORITY = ["KCab", "T2a", "T5a", "T3", "pDm8"]   # 类型白名单（KCab 血统优先，池不足再顺延）

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

LABELS = ["W", "X", "Y", "Z"]
PAIRS6 = [("W", "X"), ("W", "Y"), ("W", "Z"), ("X", "Y"), ("X", "Z"), ("Y", "Z")]
CMP_NAMES = [f"C{a}{b}" for a in LABELS for b in LABELS if a != b]   # 12 个比较器
P_NAMES = [f"P{a}{b}" for a in LABELS for b in LABELS if a != b]     # 12 个分支一级 AND
Q_NAMES = [f"Q{a}{b}" for a in LABELS for b in LABELS if a != b]     # 12 个分支二级 AND（完整分支）
H_NAMES = [f"H{a}" for a in LABELS]                                  # 4 个块内一级 OR
S_NAMES = [f"S{a}" for a in LABELS]                                  # 4 个 second 块（输出）
NAMES = CMP_NAMES + P_NAMES + Q_NAMES + H_NAMES + S_NAMES           # 44 个新读出节点
N_NEED = len(NAMES)

POS_SET = [4, 8, 12, 16]                      # index 全 ≥3（稳态节点，避开启动过渡段）
GROUPS = [dict(idx=i, pos=dict(zip(LABELS, p)))
          for i, p in enumerate(permutations(POS_SET, 4), 1)]        # 24 组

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


# ────────────────────────────────────────────────────────── 语义推演
def block_others(a):
    """a 之外的三个对手（按字母序）。"""
    return [b for b in LABELS if b != a]


def branch_pair(a, b):
    """分支「a 输给 b」的两个胜文字标签 (c, d)（按字母序）。"""
    beats = [x for x in block_others(a) if x != b]
    return beats[0], beats[1]


def branch_nodes(a, b):
    """分支 (a 输给 b) 的两级 AND 节点名。"""
    return f"P{a}{b}", f"Q{a}{b}"


def expect_row(g):
    """由语义（pos(a)>pos(b) ⇒ 更大）逐组算出期望；不读任何实测。"""
    pos = g["pos"]
    cmp_exp = {f"C{a}{b}": pos[a] > pos[b] for a in LABELS for b in LABELS if a != b}
    p_exp, q_exp, h_exp, s_exp = {}, {}, {}, {}
    for a in LABELS:
        others = block_others(a)
        for b in others:
            c, d = branch_pair(a, b)
            pn, qn = branch_nodes(a, b)
            p_exp[pn] = cmp_exp[f"C{b}{a}"] and cmp_exp[f"C{a}{c}"]
            q_exp[qn] = p_exp[pn] and cmp_exp[f"C{a}{d}"]      # 三文字全真 = 该分支成立
        h_exp[f"H{a}"] = q_exp[f"Q{a}{others[0]}"] or q_exp[f"Q{a}{others[1]}"]
        s_exp[f"S{a}"] = h_exp[f"H{a}"] or q_exp[f"Q{a}{others[2]}"]
    order = sorted(LABELS, key=lambda a: -pos[a])              # 位置降序：最大、第二大…
    truth = order[1]
    n_on = sum(1 for a in LABELS if s_exp[f"S{a}"])
    consistent = (n_on == 1) and s_exp[f"S{truth}"]
    return dict(cmp=cmp_exp, P=p_exp, Q=q_exp, H=h_exp, S=s_exp,
                truth=truth, n_on=n_on, consistent=consistent)


def onoff(x):
    return "ON " if x else "OFF"


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P45  第二大选择网络（rank-2 selection）：12 比较器（6 对×2 方向）+ 4 个 second 块（3 支两级 AND + 两级 OR）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("在 P43（四选一 argmax 24/24 + one-hot）基础上升级到 rank-2：输出「第二大是谁」，one-hot")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-second（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DSEC):
        for _ in range(5):
            try:
                shutil.rmtree(DSEC)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-second")
    os.makedirs(DSEC, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DSEC, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DSEC, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DSEC, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DSEC)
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

    # ─────────────────────────────── [B] 选读出节点（P37/P43 判据不变；类型白名单顺序尝试，需 44 个）
    log(f"\n[B] 选 {N_NEED} 个读出节点（与 E/I 无原生边；无自接边；两两无原生边；max|w_out|<0.130）")
    log("    选法说明：本网络 44 节点 > KCab 池两两无原生边上限（只读探针实测 KCab 独立集 ≈22，")
    log("    P43 的 20 个已贴边）⇒ 判据一条不改，类型按白名单顺序尝试，取第一个凑齐的类型")
    with np.load(os.path.join(DSEC, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    wmax_out = {}

    picked = None
    cell_used = None
    how = ""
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
        # 安全性前提：本节点放电不得把任何其他节点推过阈（否则链外残余 ≠ 0）
        #   v_ss(w) = 0.772332 + 1.655*w < 1  ⇒  max|w_out| < 0.1376；取 0.130 留 5% 余量（P37 同口径）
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
        # 两两冲突邻接（候选子矩阵非零 = 任一方向原生边）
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

        order0 = list(range(len(safe)))                     # P37 选法：按 (out_deg, in_deg, id)
        best = greedy(order0)
        how = "确定性贪心（P37 选法）"
        rng = np.random.default_rng(7)
        for k in range(500):                                # 不足才随机重启（选法不变，只换遍历序）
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
        log(f"    ✗ 白名单内所有类型都凑不齐 {N_NEED} 个两两无原生边节点 —— 无法组成完整网络，终止")
        _fh.close()
        _fh = None
        return False
    NODE = {nm: int(v) for nm, v in zip(NAMES, picked)}
    log(f"    凑齐方式：{how}；使用类型 {cell_used}")
    for nm in NAMES:
        c = NODE[nm]
        log(f"    ⇒ {nm:<6s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}（单步注入 {GAIN * wmax_out.get(c, 0.0):.6f}）")
    pair_free = all((edge_val(W0, NODE[NAMES[i]], NODE[NAMES[j]]) is None
                     and edge_val(W0, NODE[NAMES[j]], NODE[NAMES[i]]) is None)
                    for i in range(N_NEED) for j in range(i + 1, N_NEED))
    log(f"    {N_NEED} 节点两两无原生边：{'✓' if pair_free else '✗'}")

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DSEC, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank0 = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank0:,}  {'✓ 基线静默' if blank0 == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[NODE["SW"]]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[SW] {v_meas:.6f}")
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

    # ─────────────────────────────── [D] 语义推演（先写日志，再跑）
    log("\n" + "═" * 104)
    log("[D] 语义推演（跑之前先算清；已验证权重全部照用，无新自由参数）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    口径① v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W")
    log(f"    单路跨阈 W > {w_single:.6f}")
    log("")
    log("    L0 结构（rank-2 公式与最省合法结构）")
    log("        second_a = OR_{b≠a} ( b>a ∧ a>c ∧ a>d )，{c,d} = 其余两个对手")
    log("            second_W = (X>W∧W>Y∧W>Z) ∨ (Y>W∧W>X∧W>Z) ∨ (Z>W∧W>X∧W>Y)；X/Y/Z 同构")
    log("        每分支 3 文字 ⇒ 分支两级 AND：P(双连续源) → Q(混合源)")
    log("        块级 3 输入 OR ⇒ 两级 2 输入 OR：H(Q0∨Q1) → S(H∨Q2)")
    log("        为什么 beat 文字不能先 OR 再 AND：(a>c)∨(a>d) 在「a 输 c 赢 d」时真、∧ 应为假 ⇒ 不等价；")
    log("        loss 文字的 OR =「输给至少一个」≠「恰好输一个」⇒ 也不等价。")
    log("        ⇒ P→Q + H→S 是最省的合法结构（每块 3×2+2×2 = 8 节点 / 16 边，无更省变形）")
    log("")
    log("    L1 比较器（P31/P32/P34/P37 已验证，本轮不重标定）")
    log(f"        W_SET={W_SET:+g}  W_RST={W_RST:+g}  W_SELF={W_SELF:+g}   自持 v_ss({W_SELF:g})={vss(W_SELF):.2f} ≫1 ⇒ 置位后 duty≡1")
    log(f"        C_ab = 比较器(set E[pos(a)], reset E[pos(b)]) ⇒ ON ⟺ pos(a) > pos(b)（更远 = 更大）")
    log(f"        本实验 pos ∈ {POS_SET} 全部 ≥3（避开 E0–E2 启动过渡段）✓   反向位另建节点，不用 NOT")
    log("")
    log("    L2 P 层 = 双连续源 AND（两个比较器 duty-1 → P26/P32/P37 同口径）")
    log(f"        每路 W_AND={W_AND:g}：单路 v_ss={vss(W_AND):.6f} <1 静默；"
        f"双路 v_ss={vss(2 * W_AND):.6f} >1 点火")
    log(f"        双路点火周期 n_fire={n_fire(2 * W_AND)} 拍 ⇒ 输出为周期 {n_fire(2 * W_AND)} 稀疏源")
    log("        P{a}{b} = C{b}{a} ∧ C{a}{c}（分支前两文字：输 + 第一个胜）")
    log("")
    log("    L3 Q 层 = P（稀疏周期12）∧ C（连续 duty-1）—— 混合源，与 P37 F_all / P43 A 层完全同构")
    log("        级联权重按该级输入源实测占空比选口径（P30 W_AND2Y / P37 F_all 教训）")
    log(f"        C（连续路）→ {W_AND:g}；P（稀疏路）→ W_SPARSE={W_SPARSE:g}（P37 解析窗口复算，非搜索）")
    d12 = d ** 12
    d13 = d ** 13
    v_pre = vss(W_AND) * (1 - d12)
    lower = (1 - (v_pre * d + tonic + GAIN * W_AND)) / GAIN
    e_coef = GAIN * d12 / (1 - d13)
    upper = (1 - v_rest) / (GAIN + d * e_coef)
    log("        下界（C ON 且 P ON ⇒ 必须点火）：")
    log(f"            周期稳态到达拍 v_pre = v_ss({W_AND:g})*(1-decay^12) = {v_pre:.6f}")
    log(f"            拍内 v' = v_pre*decay + tonic + gain*({W_AND:g}+W) = "
        f"{v_pre * d + tonic + GAIN * W_AND:.6f} + {GAIN:g}*W ≥ 1  ⇒  W ≥ {lower:.6f}")
    log("        上界（C OFF 且 P ON ⇒ 必须静默）：")
    log(f"            无连续输入，周期轨道 e = gain*decay^12/(1-decay^13)*W = {e_coef:.6f}*W")
    log(f"            峰值 v_peak = v_rest + (gain + decay*e_coef)*W = {v_rest:.6f} + "
        f"{GAIN + d * e_coef:.6f}*W < 1  ⇒  W < {upper:.6f}")
    win_ok = (lower <= W_SPARSE < upper)
    log(f"        窗口 W_SPARSE ∈ [{lower:.5f}, {upper:.5f})；取 {W_SPARSE:g}（P37/P43 已验证值，复算仍"
        f"{'✓ 在窗口内' if win_ok else '✗ 不在窗口内'}）")
    log(f"            余量：下界侧 v'={v_pre * d + tonic + GAIN * (W_AND + W_SPARSE):.4f}（≥1 需点火）；"
        f"上界侧峰值 {v_rest + (GAIN + d * e_coef) * W_SPARSE:.4f}（<1 需静默）")
    log(f"        四种输入组合：双 ON 点火（周期 {n_fire(2 * W_AND)}，占空 ~8%）/ 仅 C ON → {vss(W_AND):.4f} 静默 /"
        f" 仅 P ON → 峰值 {v_rest + (GAIN + d * e_coef) * W_SPARSE:.4f} 静默 / 全无静默")
    log("        ⇒ Q{a}{b} ON ⟺ 分支三文字全真")
    log("")
    log("    L4 H 层 = 块内第一级 OR（2 输入；输入 = Q 输出，周期12 稀疏）")
    log(f"        输入类型：稀疏源（Q ON 时占空 ~8%、周期 {n_fire(2 * W_AND)} 拍）⇒ 每路 W_OR={W_OR:g}")
    log("        口径依据：P35/P36 验证「周期12 稀疏输入 OR 每路 1.6」（连续源口径 0.2 已验但不适用本轮）")
    v_or_pulse = (v_rest * (1 - d12)) * d + tonic + GAIN * W_OR
    log(f"        机理复算：脉冲前 v≈v_rest*(1-decay^12)={v_rest * (1 - d12):.4f}，"
        f"单脉冲后 v'={v_or_pulse:.4f} {'>1 ⇒ 每脉冲点火 ✓' if v_or_pulse > 1 else '<1 ✗'}")
    log(f"        无输入 → v→v_rest={v_rest:.4f} <1 静默（OR 无自持、不锁存）")
    log("        H{a} = Q{a}{o0} ∨ Q{a}{o1}（o = 其余对手按字母序前两个）")
    log("")
    log("    L5 S 层 = 块内第二级 OR（2 输入；输入 = H（稀疏）+ Q{a}{o2}（稀疏））")
    log(f"        两级输入类型相同（均为周期12 稀疏源）⇒ 每路仍 W_OR={W_OR:g}（同 L4 口径，无新参数）")
    log("        S{a} = H{a} ∨ Q{a}{o2} ⇒ S ON ⟺ a 恰输一个且赢其余两个 = a 第二大")
    log("")
    log("    L6 瞬态：比较器瞬态放电 ⊆ [4,16)（set 先于 reset 的 OFF 比较器在刺激期短暂放电）；")
    log("        P/Q/H/S 均无自持、不锁存 ⇒ 末窗 t≥220 读数只由锁存态决定（P37 L3b / P43 L4 同理）")
    log("")
    log("    L7 互斥推演（one-hot，结构保证）：")
    log("        (i) 块内：分支(b_i) 含文字 a>b_j，分支(b_j) 含文字 b_j>a ⇒ 两分支不可同真")
    log("        (ii) 块间：S_a 真 ⇒ a 恰为全序第 2 名；{4,8,12,16} 互异 ⇒ 第 2 名唯一 ⇒ 至多一个 S 为真")
    log("        (iii) 存在性：全序必有第 2 名 ⇒ 恰一个 S 为真；24 组全部 second 唯一，无「必然双 ON」组")
    log("        (iv) 物理层：AND/OR 无自持 ⇒ 实测互斥 = 上游静默的物理检验（双 ON ⇒ 单路静默被破坏）")
    log("")
    log(f"    边数：比较器 12×3=36 + P/Q 层 12×4=48 + H/S 层 4×4=16 ⇒ 每组新增 {36 + 48 + 16} 条（全部为新增对，无原生边）")
    log(f"    节点：12 比较器 + 12 P + 12 Q + 4 H + 4 S = {N_NEED} 个（类型 {cell_used}，选法 {how}）")

    watch_all = E + list(I_LIST) + [NODE[nm] for nm in NAMES]

    # ─────────────────────────────── [E] 期望表（先写，跑之前）
    log("\n" + "═" * 104)
    log("[E] 24 组完整期望表（{W,X,Y,Z} 对 {4,8,12,16} 全排列；由 [D] 推演逐组算出，此表在任何一次运行之前写入日志）")
    log("═" * 104)
    log("    互斥推演（[D] L7 的逐组验证）：4 元素互异 ⇒ 严格全序 ⇒ 恰一个元素是第二大 ⇒ second 唯一，")
    log("    结构上不存在「必然双 ON」的组；下表 one-hot 列 = 该组期望 ON 的 S 块数是否恰为 1")
    log("    语义：C_ab ON ⟺ pos(a)>pos(b)（更远=更大）；S_a ON ⟺ a 恰输一个且赢其余两个 = a 第二大")
    log("    真值 = 位置第二远的元素（pos 降序第 2）；反向位（CXW 等 6 个）= 字母序位的逻辑补，入判据3 全 12 方向")
    log("")
    hdr6 = "".join(f"{f'C{a}{b}':>5s}" for a, b in PAIRS6)
    hdrS = "".join(f"{n:>5s}" for n in S_NAMES)
    log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrS} │{'真值':>4s} {'one-hot':>7s}")
    onehot_ok = True
    consist_ok = True
    for g in GROUPS:
        x = expect_row(g)
        g["exp"] = x
        p = g["pos"]
        row6 = "".join(f"{onoff(x['cmp'][f'C{a}{b}']):>5s}" for a, b in PAIRS6)
        rowS = "".join(f"{onoff(x['S'][f'S{a}']):>5s}" for a in LABELS)
        n_on = x["n_on"]
        if n_on != 1:
            onehot_ok = False
        if not x["consistent"]:
            consist_ok = False
        log(f"  g{g['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowS} │"
            f"{x['truth']:>4s} {'✓' if n_on == 1 else '✗'}")
    log(f"\n    期望 one-hot 24/24（second 唯一）：{'✓（结构保证：互异全序恰一个第二大）' if onehot_ok and consist_ok else '✗ 推演异常'}")
    log("    判据规模：second 24（核心）+ one-hot 24 + 比较器 144（6 对）/288（全 12）+ 空白 1 + 每组残余/nnz/CSC")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（已验证值照用不改；本轮零新参数）")
    log("═" * 104)
    log(f"    L1 比较器 ×12  W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}   P31/P32/P34/P37 已验证")
    log(f"    L2 P 层每路 {W_AND:g}（双连续源）                P26/P32/P37 已验证（单路 0.9428 静默/双路 1.1133 周期 12）")
    log(f"    L3 Q 层 连续路 {W_AND:g} + 稀疏路 {W_SPARSE:g}      P37 F_all 同构（窗口 [{lower:.4f}, {upper:.4f}) 复算在内）")
    log(f"    L4/L5 OR 每路 {W_OR:g}（输入均为周期12 稀疏源）   P35/P36 已验证（连续源口径 0.2 不适用本轮）")
    log(f"    时序      观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数      比较器 12×3=36 + P/Q 12×4=48 + H/S 4×4=16 ⇒ 每组新增 {36 + 48 + 16} 条（全部为新增对）")
    log("    未使用     NOT / D（本轮不涉及；反向比较用「另建比较器节点」实现，不用 NOT）")

    # ─────────────────────────────── 执行器
    def execute(label, spec, stim_nodes, role_nodes, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        spec, merged = dedupe_spec(spec)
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
            log(f"     接线 {lab:<64s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DSEC, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}"
            f"（前 {STIM_STEPS} 步）")
        fb = load_fb(DSEC, label)
        bad = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            want = (edge_val(W0, pre, post) or 0.0) + w
            if not (isinstance(got, float) and abs(got - want) < 1e-4):
                bad.append((lab, got, want))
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
        log(f"     E 首放 {[r['first'][e] for e in E][:10]}...   每跳延迟 {sorted(set(gE)) if gE else '—'}")
        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, total=r["total"],
                   per_step_raw=r["per_step"], first=r["first"], times_e=r["times"],
                   v_all=r["v"], secs=r["secs"], n_new=n_new, csc_ok=(not bad))
        for nm, n in role_nodes:
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            duty = len(late) / (STEPS - LATE_T)
            log(f"     {nm:<6s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                f"末窗 {len(late):>3d}  占空 {duty:>5.2f}  末电位 {r['v'][n]:.6f}  "
                f"间隔集合 {li['gaps']}  稳定周期 {li['G']}  锁相 {li['lock']}")
            log(f"          时刻序列 {compress_ranges(r['times'][n])}")
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"],
                           stable_n=li["stable_n"], duty=duty)
        del fb
        gc.collect()
        return out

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
            others = block_others(a)
            for b in others:
                c, d2 = branch_pair(a, b)
                pn, qn = branch_nodes(a, b)
                spec += [
                    (NODE[f"C{b}{a}"], NODE[pn], W_AND,
                     f"C{b}{a} → {pn} {W_AND:g}（分支前两文字，双连续源）"),
                    (NODE[f"C{a}{c}"], NODE[pn], W_AND,
                     f"C{a}{c} → {pn} {W_AND:g}（双连续源）"),
                    (NODE[pn], NODE[qn], W_SPARSE,
                     f"{pn} → {qn} {W_SPARSE:g}（稀疏路，周期12）"),
                    (NODE[f"C{a}{d2}"], NODE[qn], W_AND,
                     f"C{a}{d2} → {qn} {W_AND:g}（连续路）"),
                ]
            for i in (0, 1):
                bi = others[i]
                spec.append((NODE[f"Q{a}{bi}"], NODE[f"H{a}"], W_OR,
                             f"Q{a}{bi} → H{a} {W_OR:g}（稀疏源 OR 第一级）"))
            spec += [
                (NODE[f"H{a}"], NODE[f"S{a}"], W_OR,
                 f"H{a} → S{a} {W_OR:g}（稀疏源 OR 第二级）"),
                (NODE[f"Q{a}{others[2]}"], NODE[f"S{a}"], W_OR,
                 f"Q{a}{others[2]} → S{a} {W_OR:g}（稀疏源 OR 第二级）"),
            ]
        return spec

    def trace_block(res, label, nms):
        ps = res["per_step_raw"]
        log(f"    {label}")
        log("      头 " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log("      " + f"{nm:<6s}" + bits(ps, NODE[nm], 0, TRACE_N))
        lo = STEPS - TRACE_N
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log("      " + f"{nm:<6s}" + bits(ps, NODE[nm], lo, STEPS))

    # ═══════════════════════════════ [G] 空白对照 + 主实验
    log("\n" + "═" * 104)
    log("[G] 空白对照（不刺激）+ 24 组全排列逐组运行")
    log("═" * 104)
    res = {}
    g0 = GROUPS[0]
    blank = execute("空白对照（不刺激）", build_spec(g0), [],
                    [(nm, NODE[nm]) for nm in NAMES],
                    f"接线为组 g01 同款但无刺激 ⇒ 全脑放电应 0；期望真值={g0['exp']['truth']}")
    blank_ok = (blank["total"] == 0 and blank["resid"] == 0
                and all(blank[nm]["late"] == 0 for nm in NAMES))
    log(f"     ⇒ 空白对照：全脑 {blank['total']}  读出末窗全 0 "
        f"{'✓' if blank_ok else '✗'}")

    for g in GROUPS:
        x = g["exp"]
        p = g["pos"]
        note = (f"W=E{p['W']} X=E{p['X']} Y=E{p['Y']} Z=E{p['Z']}  "
                f"期望真值={x['truth']}（位置第二远）  期望 second 唯一 ON = S{x['truth']}")
        r = execute(f"组{g['idx']:02d}", build_spec(g), [E[0]],
                    [(nm, NODE[nm]) for nm in NAMES], note)
        m_on = {nm: r[nm]["on"] for nm in NAMES}
        on_blocks = [a for a in LABELS if m_on[f"S{a}"]]
        pred = on_blocks[0] if len(on_blocks) == 1 else None
        one_hot = (len(on_blocks) == 1)
        cmp_bad6 = [f"C{a}{b}" for a, b in PAIRS6
                    if m_on[f"C{a}{b}"] != x["cmp"][f"C{a}{b}"]]
        cmp_bad_all = [k for k in CMP_NAMES if m_on[k] != x["cmp"][k]]
        ok_pred = (pred == x["truth"])
        p_bad = [k for k in P_NAMES if m_on[k] != x["P"][k]]
        q_bad = [k for k in Q_NAMES if m_on[k] != x["Q"][k]]
        h_bad = [k for k in H_NAMES if m_on[k] != x["H"][k]]
        s_bad = [k for k in S_NAMES if m_on[k] != x["S"][k]]
        r.update(on_blocks=on_blocks, pred=pred, one_hot=one_hot,
                 cmp_bad6=cmp_bad6, cmp_bad_all=cmp_bad_all, ok_pred=ok_pred,
                 p_bad=p_bad, q_bad=q_bad, h_bad=h_bad, s_bad=s_bad,
                 meas=m_on, exp=x)
        log(f"     ⇒ second 实测 ON 块 {on_blocks if on_blocks else '∅'}（{len(on_blocks)} 个）  "
            f"预测 {pred if pred else '非one-hot'}  真值 {x['truth']}  "
            f"{'✓' if ok_pred else '✗'}   one-hot {'✓' if one_hot else '✗'}")
        log(f"     ⇒ 比较器 实测失配 任务书6对 {cmp_bad6 if cmp_bad6 else '无'}  "
            f"全12 {cmp_bad_all if cmp_bad_all else '无'}  "
            f"{'✓' if not cmp_bad_all else '✗'}"
            f"   中间层失配 P {len(p_bad)}/12  Q {len(q_bad)}/12  H {len(h_bad)}/4  S {len(s_bad)}/4")
        res[g["idx"]] = r

    # ═══════════════════════════════ [H] 结果表
    log("\n" + "═" * 104)
    log("[H] 结果表（24 组：6 比较器[任务书子集] + 4 second 块 + 预测/真值/one-hot）")
    log("═" * 104)
    hdr6 = "".join(f"{f'C{a}{b}':>5s}" for a, b in PAIRS6)
    hdrS = "".join(f"{n:>5s}" for n in S_NAMES)
    log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrS} │"
        f"{'nON':>4s} {'真值':>4s} {'预测':>4s} {'✓':>2s}")
    hit_pred = 0
    hit_onehot = 0
    hit6 = 0
    hit_all = 0
    for g in GROUPS:
        r = res[g["idx"]]
        x, p, m = r["exp"], g["pos"], r["meas"]
        row6 = "".join(f"{onoff(m[f'C{a}{b}']):>5s}" for a, b in PAIRS6)
        rowS = "".join(f"{onoff(m[f'S{a}']):>5s}" for a in LABELS)
        hit_pred += 1 if r["ok_pred"] else 0
        hit_onehot += 1 if r["one_hot"] else 0
        hit6 += (6 - len(r["cmp_bad6"]))
        hit_all += (12 - len(r["cmp_bad_all"]))
        log(f"  g{g['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowS} │"
            f"{len(r['on_blocks']):>4d} {x['truth']:>4s} "
            f"{str(r['pred']) if r['pred'] else '—':>4s} "
            f"{'✓' if r['ok_pred'] else '✗':>2s}")

    # ═══════════════════════════════ [I] 失败组详查（仅失败组打印逐拍 + 分层判定）
    log("\n" + "═" * 104)
    log("[I] 失败组详查（second 错或非 one-hot 的组；second 层逐拍头30/末30 + 分层诊断；无失败则本节只有一行）")
    log("═" * 104)
    failed = [g for g in GROUPS if not res[g["idx"]]["ok_pred"] or not res[g["idx"]]["one_hot"]]
    if not failed:
        log("    无失败：24 组预测 second 全部等于真值且全 one-hot，无需详查。")

    def dsc(nm, r):
        e = r[nm]
        return (f"{nm}={onoff(e['on'])} 末窗{e['late']} 占空{e['duty']:.2f} "
                f"末电位{e['v_end']:.6f} 间隔{e['gaps']}")

    for g in failed:
        r = res[g["idx"]]
        x, p, m = r["exp"], g["pos"], r["meas"]
        log(f"\n    ⚠ 组 g{g['idx']:02d}  W=E{p['W']} X=E{p['X']} Y=E{p['Y']} Z=E{p['Z']}  "
            f"真值 {x['truth']}  预测 {r['pred'] if r['pred'] else '非one-hot'}  "
            f"ON 块 {r['on_blocks']}")
        # 层1 比较器（前提层）
        if r["cmp_bad_all"]:
            log(f"      层1 比较器失配（前提层）：{r['cmp_bad_all']} —— 期望 "
                + " ".join(f"{k}={onoff(x['cmp'][k])}" for k in r["cmp_bad_all"]))
            log(f"           实测 " + " ".join(f"{k}={onoff(m[k])}" for k in r["cmp_bad_all"])
                + "  ⇒ 失配优先查接线（set/rst 是否接反）")
        else:
            log("      层1 比较器 12/12 全对 ⇒ 前提层无问题")
        # 层2 P（双连续源 AND 0.103）
        for nm in r["p_bad"]:
            a, b = nm[1], nm[2]
            c, _ = branch_pair(a, b)
            i1, i2 = m[f"C{b}{a}"], m[f"C{a}{c}"]
            log(f"      层2 {nm}#{NODE[nm]}：期望 {onoff(x['P'][nm])} 实测 {onoff(m[nm])}  "
                f"输入 C{b}{a}={onoff(i1)} C{a}{c}={onoff(i2)}  "
                f"末电位 {r[nm]['v_end']:.6f}（双路档 {vss(2 * W_AND):.4f} / 单路档 {vss(W_AND):.4f}）")
            if m[nm] and not x["P"][nm]:
                log("           判断：输入未全 ON 却点亮 ⇒ 接线错或期望错（不调参搜索）")
            elif (i1 and i2) and not m[nm]:
                log(f"           判断：双输入 ON 但静默 ⇒ 0.103 权重窗口问题（末电位 {r[nm]['v_end']:.4f}）")
            else:
                log("           判断：输入只有单路/全 OFF ⇒ 上游层1 比较器问题")
        if not r["p_bad"]:
            log("      层2 P 层 12/12 全对 ⇒ 分支一级 AND 无问题（0.103 双连续源）")
        # 层3 Q（混合源 AND 0.56+0.103）
        for nm in r["q_bad"]:
            a, b = nm[1], nm[2]
            _, d2 = branch_pair(a, b)
            i_p, i_c = m[f"P{a}{b}"], m[f"C{a}{d2}"]
            n_on = sum((i_p, i_c))
            log(f"      层3 {nm}#{NODE[nm]}：期望 {onoff(x['Q'][nm])} 实测 {onoff(m[nm])}  "
                f"输入 P={onoff(i_p)} 稀疏路 / C={onoff(i_c)} 连续路  "
                f"末电位 {r[nm]['v_end']:.6f}（双路点火 / 单路 {vss(W_AND):.4f} / 稀疏单路峰值 "
                f"{v_rest + (GAIN + d * e_coef) * W_SPARSE:.4f}）  末窗 {r[nm]['late']}  间隔 {r[nm]['gaps']}")
            if m[nm] and not x["Q"][nm]:
                log("           判断：分支三文字未全真却点亮 ⇒ 接线错或期望错（不调参搜索）")
            elif n_on == 2 and not m[nm]:
                log(f"           判断：双输入 ON 但未点火 ⇒ 0.56/0.103 权重窗口问题（末电位 {r[nm]['v_end']:.4f}）")
            elif n_on == 1 and not m[nm]:
                log("           判断：单路静默（0.9428/峰值0.9538 档）—— 上游只到一路 ⇒ 回看层2")
            else:
                log("           判断：0 路输入却点亮 ⇒ 接线错")
        if not r["q_bad"]:
            log("      层3 Q 层 12/12 全对 ⇒ 分支两级 AND 无问题（0.56+0.103 混合源）")
        # 层4 H（第一级 OR 1.6）
        for nm in r["h_bad"]:
            a = nm[1]
            o = block_others(a)
            i1, i2 = m[f"Q{a}{o[0]}"], m[f"Q{a}{o[1]}"]
            n_on = sum((i1, i2))
            log(f"      层4 {nm}#{NODE[nm]}：期望 {onoff(x['H'][nm])} 实测 {onoff(m[nm])}  "
                f"输入 Q{a}{o[0]}={onoff(i1)} Q{a}{o[1]}={onoff(i2)}  "
                f"末电位 {r[nm]['v_end']:.6f}  末窗 {r[nm]['late']}  间隔 {r[nm]['gaps']}")
            if m[nm] and not x["H"][nm]:
                log("           判断：两路 Q 全 OFF 却点亮 ⇒ 接线错或期望错（不调参搜索）")
            elif n_on >= 1 and not m[nm]:
                log(f"           判断：有 Q 输入 ON 但 OR 静默 ⇒ 1.6 权重窗口/相位问题（末电位 {r[nm]['v_end']:.4f}）")
            else:
                log("           判断：0 路输入 ⇒ 上游层3 Q 层问题")
        if not r["h_bad"]:
            log("      层4 H 层 4/4 全对 ⇒ 第一级 OR 无问题（1.6 稀疏源口径）")
        # 层5 S（第二级 OR 1.6，second 输出）
        for nm in r["s_bad"]:
            a = nm[1]
            o = block_others(a)
            i_h, i_q = m[f"H{a}"], m[f"Q{a}{o[2]}"]
            n_on = sum((i_h, i_q))
            log(f"      层5 {nm}#{NODE[nm]}：期望 {onoff(x['S'][nm])} 实测 {onoff(m[nm])}  "
                f"输入 H{a}={onoff(i_h)} Q{a}{o[2]}={onoff(i_q)}  "
                f"末电位 {r[nm]['v_end']:.6f}  末窗 {r[nm]['late']}  间隔 {r[nm]['gaps']}")
            if m[nm] and not x["S"][nm]:
                log("           判断：两输入全 OFF 却点亮 ⇒ 接线错或期望错（不调参搜索）")
            elif n_on >= 1 and not m[nm]:
                log(f"           判断：有输入 ON 但 OR 静默 ⇒ 1.6 权重窗口/相位问题（末电位 {r[nm]['v_end']:.4f}）")
            else:
                log("           判断：0 路输入 ⇒ 上游层4 H/层3 Q 问题")
        if not r["s_bad"]:
            log("      层5 S 层 4/4 全对")
        # 层6 逻辑推演
        if not r["cmp_bad_all"] and not r["p_bad"] and not r["q_bad"] \
                and not r["h_bad"] and not r["s_bad"] and not r["ok_pred"]:
            log("      层6 全部节点与期望一致但预测错 ⇒ 逻辑推演错（期望表本身），如实报")
        if len(r["on_blocks"]) >= 2:
            log(f"      层6 逻辑矛盾：{len(r['on_blocks'])} 个块同时 ON {r['on_blocks']} —— "
                f"互斥性被破坏（[D] L7 推演成立 ⇒ 物理单路静默被打破，查 {W_AND:g}/{W_SPARSE:g}/{W_OR:g} 档或接线）")
        if len(r["on_blocks"]) == 0:
            log("      层6 全 OFF：0 个块 ON —— 真值块的分支没成立（回看层1–层5）")
        trace_names = sorted(set(r["p_bad"] + r["q_bad"] + r["h_bad"] + r["s_bad"]
                                 + H_NAMES + S_NAMES))
        trace_block(r, f"组 g{g['idx']:02d} second 层逐拍（失配节点 + H/S 共 {len(trace_names)} 个）头 30 / 末 30",
                    trace_names)

    # ═══════════════════════════════ [J] 判据汇总
    log("\n" + "═" * 104)
    log("[J] 判据汇总")
    log("═" * 104)
    resid_ok = all(res[g["idx"]]["resid"] == 0 for g in GROUPS) and blank["resid"] == 0
    nnz_ok_all = all(res[g["idx"]]["nnz_ok"] for g in GROUPS) and blank["nnz_ok"]
    csc_ok_all = all(res[g["idx"]]["csc_ok"] for g in GROUPS) and blank["csc_ok"]
    n_new_all = sorted({res[g["idx"]]["n_new"] for g in GROUPS} | {blank["n_new"]})

    log("\n  附加  期望表 [E] 先落日志：✓（[D][E] 段在 [G] 首次运行之前写入，见文件时间序）")
    log(f"\n  判据1【核心】预测 second（唯一 ON 的 S 块）= 真值（位置第二远）：{hit_pred}/24  "
        f"{'✓' if hit_pred == 24 else '✗'}")
    for g in GROUPS:
        r = res[g["idx"]]
        p = g["pos"]
        log(f"    g{g['idx']:<3d} W={p['W']:<3d} X={p['X']:<3d} Y={p['Y']:<3d} Z={p['Z']:<3d}  "
            f"真值 {r['exp']['truth']}  预测 {str(r['pred']) if r['pred'] else '非one-hot'}  "
            f"{'✓' if r['ok_pred'] else '✗'}")
    non_oh = [g["idx"] for g in GROUPS if not res[g["idx"]]["one_hot"]]
    log(f"\n  判据2  每组恰好 1 个 S 块 ON（one-hot 互斥）：{hit_onehot}/24  "
        f"{'✓' if hit_onehot == 24 else '✗'}"
        + (f"   非 one-hot 组：{non_oh}（0 或 ≥2 ON 已在 [I] 详查）" if non_oh else "   （无 0/≥2 ON 组）"))
    log(f"\n  判据3  比较器判定与真值一致：任务书 6 对 {hit6}/144  "
        f"{'✓' if hit6 == 144 else '✗'}   ；全 12 方向 {hit_all}/288  "
        f"{'✓' if hit_all == 288 else '✗'}")
    for g in GROUPS:
        r = res[g["idx"]]
        log(f"    g{g['idx']:<3d}  6对失配 {r['cmp_bad6'] if r['cmp_bad6'] else '无'}  "
            f"全12失配 {r['cmp_bad_all'] if r['cmp_bad_all'] else '无'}  "
            f"中间层 P/Q/H/S 失配 {len(r['p_bad'])}/{len(r['q_bad'])}/{len(r['h_bad'])}/{len(r['s_bad'])}  "
            f"{'✓' if not r['cmp_bad_all'] else '✗'}")
    log(f"\n  判据4  链外残余 0：空白 {blank['resid']} + 24 组 "
        f"{sum(1 for g in GROUPS if res[g['idx']]['resid'] == 0)}/24  "
        f"{'✓' if resid_ok else '✗'}   ；nnz 自检（每组 +{n_new_all}）全通过：{'✓' if nnz_ok_all else '✗'}   "
        f"；CSC 回读逐条一致：{'✓' if csc_ok_all else '✗'}")
    log(f"\n  判据5  空白对照（不刺激）全 0：全脑 {blank['total']}  "
        f"{'✓' if blank_ok else '✗'}")
    log("\n  附：4 个 S 块末窗占空比（ON 块预期稀疏 ~8%，OR 每脉冲转发，占空小是机理而非缺陷）")
    log(f"    {'组':<5s}" + "".join(f"{n:>26s}" for n in S_NAMES))
    for g in GROUPS:
        r = res[g["idx"]]
        cells = []
        for nm in S_NAMES:
            e = r[nm]
            cells.append(f"{e['late']:>3d}/{STEPS - LATE_T} d={e['duty']:.2f} "
                         f"G={str(e['G']):<4s}")
        log(f"    g{g['idx']:<3d}" + "".join(f"{c:>26s}" for c in cells))

    # ═══════════════════════════════ [K] 判定
    ok = (hit_pred == 24) and (hit_onehot == 24) and (hit6 == 144) and (hit_all == 288) \
        and resid_ok and nnz_ok_all and csc_ok_all and blank_ok
    log("\n" + "═" * 104)
    log(f"[K] 判定：第二大选择网络（rank-2 selection）{'成立' if ok else '有未通过项'}")
    log(f"    second【核心】{hit_pred}/24   one-hot {hit_onehot}/24   "
        f"比较器 6对 {hit6}/144 全12 {hit_all}/288   残余 {'全 0' if resid_ok else '非 0'}   "
        f"nnz {'全过' if nnz_ok_all else '有失败'}   CSC {'全过' if csc_ok_all else '有失败'}   "
        f"空白 {'全 0' if blank_ok else '非 0'}")
    log("    机制读数：")
    log(f"      - 12 比较器（6 对×2 方向，W_SET/W_RST/W_SELF 已验证）—— 反向用「另建节点」实现，不用 NOT")
    log(f"      - 分支两级 AND：P 双连续源每路 {W_AND:g}（周期 {n_fire(2 * W_AND)} 稀疏）；"
        f"Q 混合源 连续 {W_AND:g} + 稀疏 {W_SPARSE:g}（P37 窗口 [{lower:.4f}, {upper:.4f})）")
    log(f"      - 块级两级 OR：H/S 输入均为周期12 稀疏源 ⇒ 每路 {W_OR:g}（P35/P36 口径）")
    log("      - 互异全序 ⇒ 期望 one-hot 结构保证（[D] L7 / [E] 逐组）；实测互斥即上游静默的物理检验")
    hr("═")
    log(f"输出：{LOG_PATH}")
    hr("═")
    _fh.close()
    _fh = None
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
