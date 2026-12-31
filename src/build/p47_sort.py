"""P47：四元素完整排序网络（full sorting network）—— 12 比较器（四块共享）+ 四个 rank 块 = 16 个指示节点 N[r,e]

结论先行 —— 语义推演（写进日志、再跑）
--------------------------------------------------------------------
L0 公式（rank r = 第 r 名，第 1 名 = 最远 = 最大）：
    rank1(e) = e 赢其余三个           = ∧_{b≠e} (e>b)                          3 输入 AND（两级，P43 同构）
    rank2(e) = e 恰输一个             = ∨_{b≠e} [ (b>e) ∧ (e>c) ∧ (e>d) ]      3 分支 × 两级 AND + 两级 OR（P45 同构）
    rank3(e) = e 恰赢一个             = ∨_{b≠e} [ (e>b) ∧ (c>e) ∧ (d>e) ]      rank2 的方向反演像（推演2 同构）
    rank4(e) = e 输给其余三个         = ∧_{b≠e} (b>e)                          3 输入 AND（两级；比较器方向全反）
    {c,d} = 除 {e,b} 外的两个对手（字母序）。12 比较器四个块共享，不重复建；反向文字用「反向比较器节点」，不用 NOT。

  推演1（互斥性）与 推演2（rank3≡ rank2 同构）见 [D]，两个推演都在任何一次运行之前写入日志。

节点/边规模（vs P45 的 44 节点 100 边）：
    12 比较器 + rank1(4 M1+4 N1) + rank2(12 P2+12 Q2+4 H2+4 N2)
              + rank3(12 P3+12 Q3+4 H3+4 N3) + rank4(4 M4+4 N4) = 92 个读出节点
    36（比较器）+ 16（rank1）+ 64（rank2）+ 64（rank3）+ 16（rank4）= 196 条新增边/组；nnz 期望 25,582,997+196
    92 个两两无原生边节点 ≫ KCab 池上限（实测 ≈22）⇒ 直接用 T2a 池（P45 已验证：合格 910、贪心可取 461 ≥ 92），
    选法判据一条不改（与 E/I 无原生边、无自接、两两无原生边、max|w_out|<0.130）。

权重（全部已验证照用，零新参数）：
    比较器 W_SET=+60 W_RST=−60 W_SELF=+30（duty 100%）
    P/M 一级 AND 每路 0.103（双连续源）；Q/N 二级 AND = 稀疏路 0.56 + 连续路 0.103（混合源）
    H/OR 两级 OR 每路 1.6（输入为周期12 稀疏源）
    读法：末窗 t≥220（STEPS=320）在场判据；ON 块占空 ~8% 是机理不是缺陷

判据（任务书 6 条）
  1 384/384：24 组 × 16 指示 N[r,e] 全部与真值一致【核心】
  2 每 rank one-hot 24×4=96（无 0、无 ≥2 ON）
  3 每元素跨 rank 恰出现一次 24×4=96
  4 比较器 288/288（附任务书 6 对 144/144）
  5 链外残余 0、nnz 自检（新增 196）、CSC 回读
  6 空白对照（不刺激）全脑 0
  失败处理：分层诊断「比较器（前提）/ rank1（AND 窗口）/ rank2、rank3（分支或 OR 层）/ rank4（反向比较器接线）」，
            打印失败组 16 指示末窗 + 末电位；不调参搜索，如实报。

硬约束：只写 src/build/p47_sort.py、results/p47_sort.log、data/fly-data-sort/；
        不碰 fly-data-sparse / fly-data-discrim 等其他 data 目录；不改 docs；不 commit；一次跑完。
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
DSORT = os.path.join(ROOT, "data", "fly-data-sort")           # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p47_sort.log")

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
N_EDGE_EXPECT = 196        # 每组新增边数（[D] 推导）
CELL_PRIORITY = ["T2a", "T5a", "T3", "pDm8"]   # 直接用 T2a 池（P45 已验证），不足再顺延

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

LABELS = ["W", "X", "Y", "Z"]
RANKS = (1, 2, 3, 4)
PAIRS6 = [("W", "X"), ("W", "Y"), ("W", "Z"), ("X", "Y"), ("X", "Z"), ("Y", "Z")]

CMP_NAMES = [f"C{a}{b}" for a in LABELS for b in LABELS if a != b]              # 12 比较器（四块共享）
M1_NAMES = [f"M1{a}" for a in LABELS]                                          # rank1 一级 AND
N1_NAMES = [f"N1{a}" for a in LABELS]                                          # rank1 输出
P2_NAMES = [f"P2{a}{b}" for a in LABELS for b in LABELS if a != b]             # rank2 分支一级 AND
Q2_NAMES = [f"Q2{a}{b}" for a in LABELS for b in LABELS if a != b]             # rank2 分支二级 AND
H2_NAMES = [f"H2{a}" for a in LABELS]                                          # rank2 一级 OR
N2_NAMES = [f"N2{a}" for a in LABELS]                                          # rank2 输出（二级 OR）
P3_NAMES = [f"P3{a}{b}" for a in LABELS for b in LABELS if a != b]             # rank3 分支一级 AND
Q3_NAMES = [f"Q3{a}{b}" for a in LABELS for b in LABELS if a != b]             # rank3 分支二级 AND
H3_NAMES = [f"H3{a}" for a in LABELS]                                          # rank3 一级 OR
N3_NAMES = [f"N3{a}" for a in LABELS]                                          # rank3 输出（二级 OR）
M4_NAMES = [f"M4{a}" for a in LABELS]                                          # rank4 一级 AND
N4_NAMES = [f"N4{a}" for a in LABELS]                                          # rank4 输出

IND_NAMES = [f"N{r}{a}" for r in RANKS for a in LABELS]                         # 16 个指示节点 N[r,e]
NAMES = (CMP_NAMES + M1_NAMES + N1_NAMES
         + P2_NAMES + Q2_NAMES + H2_NAMES + N2_NAMES
         + P3_NAMES + Q3_NAMES + H3_NAMES + N3_NAMES
         + M4_NAMES + N4_NAMES)                                                 # 92 个新读出节点
N_NEED = len(NAMES)
assert N_NEED == 92 and len(set(NAMES)) == 92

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
def others(a):
    """a 之外的三个对手（按字母序）。"""
    return [b for b in LABELS if b != a]


def branch_pair(a, b):
    """rank2 分支「a 输给 b」的两个胜文字对手 {c,d}（按字母序）。"""
    beats = [x for x in others(a) if x != b]
    return beats[0], beats[1]


def loss_pair(a, b):
    """rank3 分支「a 打赢 b」的两个负文字对手 {c,d}（按字母序）—— branch_pair 的方向反演像。"""
    losses = [x for x in others(a) if x != b]
    return losses[0], losses[1]


def layer_key(nm):
    """节点名 → 期望表字典键（cmp/M1/N1/P2/Q2/H2/N2/P3/Q3/H3/N3/M4/N4）。"""
    if nm[0] == "C":
        return "cmp"
    return nm[:2]


def inputs_of(nm):
    """节点的一级输入（诊断用；比较器输入为 E 链，不在此列）。"""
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


def expect_row(g):
    """由语义（pos(a)>pos(b) ⇒ 更大）逐组算出期望；不读任何实测。"""
    pos = g["pos"]
    cmp_exp = {f"C{a}{b}": pos[a] > pos[b] for a in LABELS for b in LABELS if a != b}
    m1, n1, m4, n4 = {}, {}, {}, {}
    p2, q2, h2, n2 = {}, {}, {}, {}
    p3, q3, h3, n3 = {}, {}, {}, {}
    for a in LABELS:
        o = others(a)
        # rank1 = 三文字 AND（两级）
        m1[f"M1{a}"] = cmp_exp[f"C{a}{o[0]}"] and cmp_exp[f"C{a}{o[1]}"]
        n1[f"N1{a}"] = m1[f"M1{a}"] and cmp_exp[f"C{a}{o[2]}"]
        # rank4 = 三文字 AND（比较器方向全反）
        m4[f"M4{a}"] = cmp_exp[f"C{o[0]}{a}"] and cmp_exp[f"C{o[1]}{a}"]
        n4[f"N4{a}"] = m4[f"M4{a}"] and cmp_exp[f"C{o[2]}{a}"]
        for b in o:
            # rank2 分支「a 恰输 b」：(b>a) ∧ (a>c) ∧ (a>d)
            c, d2 = branch_pair(a, b)
            p2[f"P2{a}{b}"] = cmp_exp[f"C{b}{a}"] and cmp_exp[f"C{a}{c}"]
            q2[f"Q2{a}{b}"] = p2[f"P2{a}{b}"] and cmp_exp[f"C{a}{d2}"]
            # rank3 分支「a 恰赢 b」：(a>b) ∧ (c>a) ∧ (d>a) —— 上式的逐文字反演
            lc, ld = loss_pair(a, b)
            p3[f"P3{a}{b}"] = cmp_exp[f"C{a}{b}"] and cmp_exp[f"C{lc}{a}"]
            q3[f"Q3{a}{b}"] = p3[f"P3{a}{b}"] and cmp_exp[f"C{ld}{a}"]
        h2[f"H2{a}"] = q2[f"Q2{a}{o[0]}"] or q2[f"Q2{a}{o[1]}"]
        n2[f"N2{a}"] = h2[f"H2{a}"] or q2[f"Q2{a}{o[2]}"]
        h3[f"H3{a}"] = q3[f"Q3{a}{o[0]}"] or q3[f"Q3{a}{o[1]}"]
        n3[f"N3{a}"] = h3[f"H3{a}"] or q3[f"Q3{a}{o[2]}"]
    # 真值：位置降序 = 第 1 名（最远）… 第 4 名
    order = sorted(LABELS, key=lambda a: -pos[a])
    truth_rank = {a: i + 1 for i, a in enumerate(order)}
    ind = {f"N{r}{a}": truth_rank[a] == r for r in RANKS for a in LABELS}
    formula = {}
    for a in LABELS:
        formula[f"N1{a}"] = n1[f"N1{a}"]
        formula[f"N2{a}"] = n2[f"N2{a}"]
        formula[f"N3{a}"] = n3[f"N3{a}"]
        formula[f"N4{a}"] = n4[f"N4{a}"]
    # 公式（四块布尔展开）≡ 真值（排序名次）—— 逐组验证推演1/2 的逻辑正确性
    match = all(ind[k] == formula[k] for k in IND_NAMES)
    return dict(cmp=cmp_exp, M1=m1, N1=n1, P2=p2, Q2=q2, H2=h2, N2=n2,
                P3=p3, Q3=q3, H3=h3, N3=n3, M4=m4, N4=n4,
                ind=ind, formula=formula, match=match,
                order=order, truth_rank=truth_rank)


def onoff(x):
    return "ON " if x else "OFF"


def on4(x):
    return " ON" if x else " ··"


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P47  四元素完整排序网络（full sorting）：12 比较器（四块共享）+ 四个 rank 块 = 16 指示节点 N[r,e]")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("在 P43（rank-1 24/24）与 P45（rank-2 24/24 + one-hot）基础上一次给出全部 4 个名次")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-sort（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DSORT):
        for _ in range(5):
            try:
                shutil.rmtree(DSORT)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-sort")
    os.makedirs(DSORT, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DSORT, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DSORT, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DSORT, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DSORT)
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

    # ─────────────────────────────── [B] 选读出节点（P37/P43/P45 判据不变；直接用 T2a 池，需 92 个）
    log(f"\n[B] 选 {N_NEED} 个读出节点（与 E/I 无原生边；无自接边；两两无原生边；max|w_out|<0.130）")
    log("    选法说明：92 节点 ≫ KCab 池两两无原生边上限（实测 ≈22）⇒ 直接用 T2a 池")
    log("    （P45 已验证：T2a 合格 910、贪心可取 461 ≥ 92）；判据一条不改，类型按白名单顺序尝试")
    with np.load(os.path.join(DSORT, "brain.npz")) as meta:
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
    fb = load_fb(DSORT, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank0 = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank0:,}  {'✓ 基线静默' if blank0 == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[NODE["CWX"]]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[CWX] {v_meas:.6f}")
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
    log("    L0 结构（四个 rank 块的公式与节点；12 比较器四块共享、不重复建）")
    log("        rank1(e) = ∧_{b≠e} (e>b)                3 输入 AND（两级）：M1(双连续 0.103) → N1(混合 0.56+0.103)")
    log("        rank2(e) = ∨_{b≠e} [ (b>e)∧(e>c)∧(e>d) ] 3 分支 × 两级 AND(P2→Q2) + 两级 OR(H2→N2)   （P45 同构）")
    log("        rank3(e) = ∨_{b≠e} [ (e>b)∧(c>e)∧(d>e) ] 3 分支 × 两级 AND(P3→Q3) + 两级 OR(H3→N3)   （推演2 同构）")
    log("        rank4(e) = ∧_{b≠e} (b>e)                3 输入 AND（两级）：M4(双连续 0.103) → N4(混合 0.56+0.103)")
    log("        {c,d} = 除 {e,b} 外两个对手（字母序）；反向文字用「反向比较器节点 C{b}{e}」，不用 NOT")
    log("        为什么 rank1/4 是两级 AND 而非一级：三文字 AND 需两级（一级双连续 0.103 → 二级混合 0.56+0.103），")
    log("            与 P43 的 M→A 完全同构；单级三输入需三路同时跨阈，无已验证口径")
    log("        为什么 rank2/3 不能「先 OR 再 AND」：loss 文字的 OR=「至少输一个」≠「恰输一个」、")
    log("            beat 文字的 OR 在「a 输 c 赢 d」时真而 ∧ 应为假 ⇒ 必须按三个「恰一」分支枚举（P45 L0 已推翻）")
    log("")
    log("    推演1 互斥性（每 rank 恰一个元素、每元素恰占一个 rank）—— 24 组全排列下逻辑必然")
    log("        (a) {4,8,12,16} 互异 ⇒ 任一排列都是严格全序 ⇒ 每个元素的「赢对手个数」∈{3,2,1,0} 恰取其一")
    log("            rank1 ⟺ 赢 3 个、rank2 ⟺ 赢 2 个（恰输 1）、rank3 ⟺ 赢 1 个、rank4 ⟺ 赢 0 个")
    log("            四个计数互斥（个数唯一）且覆盖（必为 0..3 之一）⇒ 每元素恰占一个 rank ✓")
    log("        (b) 每个 rank 恰一个元素：严格全序下名次是双射 {元素}→{1,2,3,4}（大小互异 ⇒ 名次无并列）")
    log("            ⇒ 每 rank 恰一个元素 ✓；两式都只依赖互异性，与具体数值无关 ⇒ 24 组全部成立")
    log("        (c) 结构层：块内分支互斥 —— rank2 分支(b_i) 含文字 b_j>e、分支(b_j) 含 e>b_j（矛盾）；")
    log("            rank3 分支(b_i) 含 e>b_j、分支(b_j) 含 b_j>e（矛盾）⇒ 同一时刻至多一个分支为真")
    log("        (d) 物理层：AND/OR 均无自持不锁存 ⇒ 实测 one-hot = 上游单路/双路静默的物理检验")
    log("            （双 ON ⇒ 静默被破坏，属接线/权重问题，非逻辑问题）")
    log("")
    log("    推演2 rank3 与 rank2 的对称性（分支枚举正确性 = 同构映射的像）")
    log("        (a) 文字映射 σ：(x>y) ↦ (y>x)。rank2 分支 (b>e)∧(e>c)∧(e>d) 在 σ 下 ↦ (e>b)∧(c>e)∧(d>e)")
    log("            = rank3 分支；对手集合 {b,c,d} 在 σ 下仍是 {b,c,d} 的枚举 ⇒ 分支集合双射、枚举不重不漏")
    log("        (b) 比较器闭包：12 比较器 = 6 对 × 2 方向，σ(C_ab)=C_ba ∈ 集合 ⇒ rank3 接线在比较器集内封闭，")
    log("            不需要新比较器、不需要 NOT（与 P43 反向位同一实现）")
    log("        (c) 骨架同构：P3 一级取前两文字（双比较器 duty-1 ⇒ 0.103 双连续源口径）、")
    log("            Q3 二级吃稀疏 P3 + 第三文字连续比较器（0.56+0.103 混合源口径）、")
    log("            H3/N3 两级 OR 输入均为周期12 稀疏 ⇒ 1.6 —— 逐层与 rank2 完全同权，无新参数")
    log("        (d) 结论：rank3 的接线 = rank2 接线在 σ 下的像；rank2 已由 P45 24/24 + one-hot 验证，")
    log("            故 rank3 正确性只取决于 (i) 比较器方向接对（判据4 单独 288/288 验证）、")
    log("            (ii) 分支枚举用 loss_pair 而非 branch_pair（本脚本 [E] 逐组公式≡真值验证）")
    log("")
    log("    L1 比较器（P31/P32/P34/P37 已验证，本轮不重标定；四块共享 12 个，不重复建）")
    log(f"        W_SET={W_SET:+g}  W_RST={W_RST:+g}  W_SELF={W_SELF:+g}   自持 v_ss({W_SELF:g})={vss(W_SELF):.2f} ≫1 ⇒ 置位后 duty≡1")
    log(f"        C_ab = 比较器(set E[pos(a)], reset E[pos(b)]) ⇒ ON ⟺ pos(a) > pos(b)（更远 = 更大）")
    log(f"        本实验 pos ∈ {POS_SET} 全部 ≥3（避开 E0–E2 启动过渡段）✓")
    log("")
    log("    L2 M1/M4 层 = 双连续源 AND（两个比较器 duty-1 → P26/P32/P37 同口径）")
    log(f"        每路 W_AND={W_AND:g}：单路 v_ss={vss(W_AND):.6f} <1 静默；"
        f"双路 v_ss={vss(2 * W_AND):.6f} >1 点火")
    log(f"        双路点火周期 n_fire={n_fire(2 * W_AND)} 拍 ⇒ 输出为周期 {n_fire(2 * W_AND)} 稀疏源")
    log("        M1{a}=C{a}{o0}∧C{a}{o1}（rank1 前两胜文字）  M4{a}=C{o0}{a}∧C{o1}{a}（rank4 前两负文字）")
    log("")
    log("    L3 N1/N4 层 = M（稀疏周期12）∧ C（连续 duty-1）—— 混合源，与 P43 A 层完全同构")
    log("        级联权重按该级输入源实测占空比选口径（P30 W_AND2Y / P37 F_all 教训）")
    log(f"        C（连续路）→ {W_AND:g}；M（稀疏路）→ W_SPARSE={W_SPARSE:g}（P37 解析窗口复算，非搜索）")
    d12 = d ** 12
    d13 = d ** 13
    v_pre = vss(W_AND) * (1 - d12)
    lower = (1 - (v_pre * d + tonic + GAIN * W_AND)) / GAIN
    e_coef = GAIN * d12 / (1 - d13)
    upper = (1 - v_rest) / (GAIN + d * e_coef)
    log("        下界（C ON 且 M ON ⇒ 必须点火）：")
    log(f"            周期稳态到达拍 v_pre = v_ss({W_AND:g})*(1-decay^12) = {v_pre:.6f}")
    log(f"            拍内 v' = v_pre*decay + tonic + gain*({W_AND:g}+W) = "
        f"{v_pre * d + tonic + GAIN * W_AND:.6f} + {GAIN:g}*W ≥ 1  ⇒  W ≥ {lower:.6f}")
    log("        上界（C OFF 且 M ON ⇒ 必须静默）：")
    log(f"            无连续输入，周期轨道 e = gain*decay^12/(1-decay^13)*W = {e_coef:.6f}*W")
    log(f"            峰值 v_peak = v_rest + (gain + decay*e_coef)*W = {v_rest:.6f} + "
        f"{GAIN + d * e_coef:.6f}*W < 1  ⇒  W < {upper:.6f}")
    win_ok = (lower <= W_SPARSE < upper)
    log(f"        窗口 W_SPARSE ∈ [{lower:.5f}, {upper:.5f})；取 {W_SPARSE:g}（P37/P43/P45 已验证值，复算仍"
        f"{'✓ 在窗口内' if win_ok else '✗ 不在窗口内'}）")
    log("        ⇒ N1{a} ON ⟺ a 赢全部三个（rank1）；N4{a} ON ⟺ a 输给全部三个（rank4）")
    log("")
    log("    L4 P2/P3 层 = 分支前两文字（两个比较器，双连续源 duty-1）→ 每路 W_AND=0.103")
    log("        P2{a}{b} = C{b}{a} ∧ C{a}{c}（a 恰输 b 的前两文字）")
    log("        P3{a}{b} = C{a}{b} ∧ C{lc}{a}（a 恰赢 b 的前两文字；σ 像）")
    log("")
    log("    L5 Q2/Q3 层 = P（稀疏周期12）∧ C（连续 duty-1）—— 混合源（同 L3 口径）")
    log(f"        连续路 {W_AND:g} + 稀疏路 {W_SPARSE:g}（窗口 [{lower:.5f}, {upper:.5f})）")
    log("        Q2{a}{b} = P2{a}{b} ∧ C{a}{d2}；Q3{a}{b} = P3{a}{b} ∧ C{ld}{a} ⇒ 分支三文字全真")
    log("")
    log("    L6 H2/H3 层（块内第一级 OR，2 输入）与 N2/N3 层（第二级 OR，即块输出）")
    log(f"        输入 = Q 输出（ON 时周期 {n_fire(2 * W_AND)} 稀疏，占空 ~8%）⇒ 每路 W_OR={W_OR:g}（P35/P36 口径）")
    log(f"        机理复算：脉冲前 v≈v_rest*(1-decay^12)={v_rest * (1 - d12):.4f}，"
        f"单脉冲后 v'={(v_rest * (1 - d12)) * d + tonic + GAIN * W_OR:.4f} "
        f"{'>1 ⇒ 每脉冲点火 ✓' if (v_rest * (1 - d12)) * d + tonic + GAIN * W_OR > 1 else '<1 ✗'}")
    log(f"        无输入 → v→v_rest={v_rest:.4f} <1 静默（OR 无自持、不锁存）")
    log("        H2{a}=Q2{a}{o0}∨Q2{a}{o1}  N2{a}=H2{a}∨Q2{a}{o2}；H3/N3 同构（σ 像）")
    log("")
    log("    L7 瞬态：比较器瞬态放电 ⊆ [4,16)；M/N/P/Q/H 各层均无自持不锁存 ⇒ 末窗 t≥220 读数只由锁存态决定")
    log("")
    log(f"    节点：12 比较器 + rank1 8 + rank2 32 + rank3 32 + rank4 8 = {N_NEED} 个（类型 {cell_used}，选法 {how}）")
    log(f"    边数：比较器 12×3=36 + rank1 4×4=16 + rank2 4×16=64 + rank3 4×16=64 + rank4 4×4=16 "
        f"⇒ 每组新增 {N_EDGE_EXPECT} 条（全部为新增对，无原生边）")

    watch_all = E + list(I_LIST) + [NODE[nm] for nm in NAMES]

    # ─────────────────────────────── [E] 期望表（先写，跑之前）
    log("\n" + "═" * 104)
    log("[E] 24 组完整期望表（{W,X,Y,Z} 对 {4,8,12,16} 全排列；由 [D] 推演逐组算出，此表在任何一次运行之前写入日志）")
    log("═" * 104)
    log("    语义：C_ab ON ⟺ pos(a)>pos(b)（更远=更大）；N[r,e] ON ⟺ 元素 e 是第 r 名（第 1 名 = 最远 = 最大）")
    log("    公式列 = 四块布尔展开（[D] L0）；真值列 = pos 降序名次；「式✓」= 逐指示验证 推演1/2 的公式≡真值")
    log("    one-hot 列 = 每 rank 恰 1 ON（推演1-b）；once 列 = 每元素跨 rank 恰 1 ON（推演1-a）")
    log("")
    hdr6 = "".join(f"{f'C{a}{b}':>5s}" for a, b in PAIRS6)
    hdrI = "".join(f"{n:>4s}" for n in IND_NAMES)
    log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrI} │{'真值序':>6s} {'式':>3s} {'hot':>4s} {'once':>5s}")
    onehot_ok = True
    once_ok = True
    match_ok = True
    for g in GROUPS:
        x = expect_row(g)
        g["exp"] = x
        p = g["pos"]
        row6 = "".join(f"{onoff(x['cmp'][f'C{a}{b}']):>5s}" for a, b in PAIRS6)
        rowI = "".join(f"{on4(x['ind'][n]):>4s}" for n in IND_NAMES)
        n_hot = sum(1 for r in RANKS if sum(1 for a in LABELS if x['ind'][f"N{r}{a}"]) == 1)
        n_once = sum(1 for a in LABELS if sum(1 for r in RANKS if x['ind'][f"N{r}{a}"]) == 1)
        if n_hot != 4:
            onehot_ok = False
        if n_once != 4:
            once_ok = False
        if not x["match"]:
            match_ok = False
        log(f"  g{g['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowI} │"
            f"{''.join(x['order']):>6s} {'✓' if x['match'] else '✗':>3s} "
            f"{n_hot:>2d}/4 {n_once:>2d}/4")
    log(f"\n    公式≡真值 24/24（推演1/推演2 的逐组逻辑验证）：{'✓' if match_ok else '✗ 推演异常'}")
    log(f"    期望 one-hot 24×4：{'✓（结构保证：互异全序恰一个名次）' if onehot_ok else '✗ 推演异常'}   "
        f"每元素跨 rank 恰一次 24×4：{'✓' if once_ok else '✗ 推演异常'}")
    log("    判据规模：指示 384（核心）+ 每 rank one-hot 96 + 每元素 once 96 + 比较器 288（附 6 对 144）"
        "+ 空白 1 + 每组残余/nnz/CSC")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（已验证值照用不改；本轮零新参数）")
    log("═" * 104)
    log(f"    L1 比较器 ×12（四块共享） W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}   P31/P32/P34/P37 已验证")
    log(f"    L2/L4 一级 AND 每路 {W_AND:g}（双连续源）      P26/P32/P37 已验证（单路 0.9428 静默/双路 1.1133 周期 12）")
    log(f"    L3/L5 二级 AND 连续路 {W_AND:g} + 稀疏路 {W_SPARSE:g}  P37 F_all 同构（窗口 [{lower:.4f}, {upper:.4f}) 复算在内）")
    log(f"    L6 两级 OR 每路 {W_OR:g}（输入均为周期12 稀疏源）   P35/P36 已验证（连续源口径 0.2 不适用本轮）")
    log(f"    时序      观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数      比较器 36 + rank1 16 + rank2 64 + rank3 64 + rank4 16 ⇒ 每组新增 {N_EDGE_EXPECT} 条")
    log("    未使用     NOT / D（反向比较用「另建比较器节点」实现，不用 NOT）")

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
            log(f"     接线 {lab:<70s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DSORT, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}"
            f"（前 {STIM_STEPS} 步）")
        fb = load_fb(DSORT, label)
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
        # 12 比较器（四个 rank 块共享，只建一次）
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
            # rank1 = 三胜文字 AND（P43 同构：M1 双连续 → N1 混合）
            spec += [
                (NODE[f"C{a}{o[0]}"], NODE[f"M1{a}"], W_AND,
                 f"C{a}{o[0]} → M1{a} {W_AND:g}（rank1 一级双连续源）"),
                (NODE[f"C{a}{o[1]}"], NODE[f"M1{a}"], W_AND,
                 f"C{a}{o[1]} → M1{a} {W_AND:g}"),
                (NODE[f"M1{a}"], NODE[f"N1{a}"], W_SPARSE,
                 f"M1{a} → N1{a} {W_SPARSE:g}（稀疏路，周期12）"),
                (NODE[f"C{a}{o[2]}"], NODE[f"N1{a}"], W_AND,
                 f"C{a}{o[2]} → N1{a} {W_AND:g}（连续路）"),
            ]
            # rank4 = 三负文字 AND（比较器方向全反：用 C{o}{a}）
            spec += [
                (NODE[f"C{o[0]}{a}"], NODE[f"M4{a}"], W_AND,
                 f"C{o[0]}{a} → M4{a} {W_AND:g}（rank4 一级双连续源，反向比较器）"),
                (NODE[f"C{o[1]}{a}"], NODE[f"M4{a}"], W_AND,
                 f"C{o[1]}{a} → M4{a} {W_AND:g}"),
                (NODE[f"M4{a}"], NODE[f"N4{a}"], W_SPARSE,
                 f"M4{a} → N4{a} {W_SPARSE:g}（稀疏路，周期12）"),
                (NODE[f"C{o[2]}{a}"], NODE[f"N4{a}"], W_AND,
                 f"C{o[2]}{a} → N4{a} {W_AND:g}（连续路）"),
            ]
            for b in o:
                # rank2 分支「a 恰输 b」= (b>a)∧(a>c)∧(a>d)
                c, d2 = branch_pair(a, b)
                spec += [
                    (NODE[f"C{b}{a}"], NODE[f"P2{a}{b}"], W_AND,
                     f"C{b}{a} → P2{a}{b} {W_AND:g}（rank2 分支前两文字，双连续源）"),
                    (NODE[f"C{a}{c}"], NODE[f"P2{a}{b}"], W_AND,
                     f"C{a}{c} → P2{a}{b} {W_AND:g}"),
                    (NODE[f"P2{a}{b}"], NODE[f"Q2{a}{b}"], W_SPARSE,
                     f"P2{a}{b} → Q2{a}{b} {W_SPARSE:g}（稀疏路，周期12）"),
                    (NODE[f"C{a}{d2}"], NODE[f"Q2{a}{b}"], W_AND,
                     f"C{a}{d2} → Q2{a}{b} {W_AND:g}（连续路）"),
                ]
                # rank3 分支「a 恰赢 b」= (a>b)∧(c>a)∧(d>a)（推演2 的 σ 像）
                lc, ld = loss_pair(a, b)
                spec += [
                    (NODE[f"C{a}{b}"], NODE[f"P3{a}{b}"], W_AND,
                     f"C{a}{b} → P3{a}{b} {W_AND:g}（rank3 分支前两文字，双连续源）"),
                    (NODE[f"C{lc}{a}"], NODE[f"P3{a}{b}"], W_AND,
                     f"C{lc}{a} → P3{a}{b} {W_AND:g}"),
                    (NODE[f"P3{a}{b}"], NODE[f"Q3{a}{b}"], W_SPARSE,
                     f"P3{a}{b} → Q3{a}{b} {W_SPARSE:g}（稀疏路，周期12）"),
                    (NODE[f"C{ld}{a}"], NODE[f"Q3{a}{b}"], W_AND,
                     f"C{ld}{a} → Q3{a}{b} {W_AND:g}（连续路）"),
                ]
            # 两级 OR（rank2 / rank3 各 4 条）
            spec += [
                (NODE[f"Q2{a}{o[0]}"], NODE[f"H2{a}"], W_OR,
                 f"Q2{a}{o[0]} → H2{a} {W_OR:g}（稀疏源 OR 第一级）"),
                (NODE[f"Q2{a}{o[1]}"], NODE[f"H2{a}"], W_OR,
                 f"Q2{a}{o[1]} → H2{a} {W_OR:g}"),
                (NODE[f"H2{a}"], NODE[f"N2{a}"], W_OR,
                 f"H2{a} → N2{a} {W_OR:g}（稀疏源 OR 第二级）"),
                (NODE[f"Q2{a}{o[2]}"], NODE[f"N2{a}"], W_OR,
                 f"Q2{a}{o[2]} → N2{a} {W_OR:g}"),
                (NODE[f"Q3{a}{o[0]}"], NODE[f"H3{a}"], W_OR,
                 f"Q3{a}{o[0]} → H3{a} {W_OR:g}（稀疏源 OR 第一级）"),
                (NODE[f"Q3{a}{o[1]}"], NODE[f"H3{a}"], W_OR,
                 f"Q3{a}{o[1]} → H3{a} {W_OR:g}"),
                (NODE[f"H3{a}"], NODE[f"N3{a}"], W_OR,
                 f"H3{a} → N3{a} {W_OR:g}（稀疏源 OR 第二级）"),
                (NODE[f"Q3{a}{o[2]}"], NODE[f"N3{a}"], W_OR,
                 f"Q3{a}{o[2]} → N3{a} {W_OR:g}"),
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

    LAYERS = [("cmp", CMP_NAMES), ("M1", M1_NAMES), ("N1", N1_NAMES),
              ("P2", P2_NAMES), ("Q2", Q2_NAMES), ("H2", H2_NAMES), ("N2", N2_NAMES),
              ("P3", P3_NAMES), ("Q3", Q3_NAMES), ("H3", H3_NAMES), ("N3", N3_NAMES),
              ("M4", M4_NAMES), ("N4", N4_NAMES)]
    LAYER_DESC = {"cmp": "比较器（前提层）", "M1": "rank1 一级 AND", "N1": "rank1 输出（二级 AND）",
                  "P2": "rank2 分支一级 AND", "Q2": "rank2 分支二级 AND", "H2": "rank2 一级 OR",
                  "N2": "rank2 输出（二级 OR）", "P3": "rank3 分支一级 AND",
                  "Q3": "rank3 分支二级 AND", "H3": "rank3 一级 OR", "N3": "rank3 输出（二级 OR）",
                  "M4": "rank4 一级 AND", "N4": "rank4 输出（二级 AND）"}

    # ═══════════════════════════════ [G] 空白对照 + 主实验
    log("\n" + "═" * 104)
    log("[G] 空白对照（不刺激）+ 24 组全排列逐组运行")
    log("═" * 104)
    res = {}
    g0 = GROUPS[0]
    blank = execute("空白对照（不刺激）", build_spec(g0), [],
                    [(nm, NODE[nm]) for nm in NAMES],
                    f"接线为组 g01 同款但无刺激 ⇒ 全脑放电应 0；期望真值序={''.join(g0['exp']['order'])}")
    blank_ok = (blank["total"] == 0 and blank["resid"] == 0
                and all(blank[nm]["late"] == 0 for nm in NAMES))
    log(f"     ⇒ 空白对照：全脑 {blank['total']}  读出末窗全 0 "
        f"{'✓' if blank_ok else '✗'}")

    for g in GROUPS:
        x = g["exp"]
        p = g["pos"]
        note = (f"W=E{p['W']} X=E{p['X']} Y=E{p['Y']} Z=E{p['Z']}  "
                f"期望真值序 {''.join(x['order'])}（第1名=最远）  期望 16 指示见 [E]")
        r = execute(f"组{g['idx']:02d}", build_spec(g), [E[0]],
                    [(nm, NODE[nm]) for nm in NAMES], note)
        m_on = {nm: r[nm]["on"] for nm in NAMES}
        # 判据1：16 指示逐个比对
        ind_bad = [k for k in IND_NAMES if m_on[k] != x["ind"][k]]
        # 判据2：每 rank one-hot
        rank_on = {rr: [a for a in LABELS if m_on[f"N{rr}{a}"]] for rr in RANKS}
        rank_oh = all(len(v) == 1 for v in rank_on.values())
        # 判据3：每元素跨 rank 恰一次
        elem_on = {a: [rr for rr in RANKS if m_on[f"N{rr}{a}"]] for a in LABELS}
        elem_once = all(len(v) == 1 for v in elem_on.values())
        # 判据4：比较器
        cmp_bad6 = [f"C{a}{b}" for a, b in PAIRS6
                    if m_on[f"C{a}{b}"] != x["cmp"][f"C{a}{b}"]]
        cmp_bad = [k for k in CMP_NAMES if m_on[k] != x["cmp"][k]]
        # 由指示重建的预测排序
        pred_order = []
        for rr in RANKS:
            on = rank_on[rr]
            pred_order.append(on[0] if len(on) == 1 else "?")
        ok_sort = ("".join(pred_order) == "".join(x["order"]))
        # 分层失配
        layer_bad = {}
        for key, nms in LAYERS:
            layer_bad[key] = [nm for nm in nms if m_on[nm] != x[key][nm]]
        r.update(ind_bad=ind_bad, rank_on=rank_on, rank_oh=rank_oh,
                 elem_on=elem_on, elem_once=elem_once, cmp_bad6=cmp_bad6,
                 cmp_bad=cmp_bad, pred_order=pred_order, ok_sort=ok_sort,
                 layer_bad=layer_bad, meas=m_on, exp=x)
        n_layer_bad = sum(len(v) for v in layer_bad.values())
        log(f"     ⇒ 指示失配 {len(ind_bad)}/16 {ind_bad if ind_bad else ''}  "
            f"{'✓' if not ind_bad else '✗'}   rank one-hot "
            f"{'✓' if rank_oh else '✗ ' + str({rr: v for rr, v in rank_on.items() if len(v) != 1})}   "
            f"元素 once {'✓' if elem_once else '✗ ' + str({a: v for a, v in elem_on.items() if len(v) != 1})}")
        log(f"     ⇒ 预测序 {''.join(pred_order)}  真值序 {''.join(x['order'])}  "
            f"{'✓' if ok_sort else '✗'}   比较器失配 {cmp_bad if cmp_bad else '无'}  "
            f"中间层失配 {' '.join(f'{k}={len(v)}' for k, v in layer_bad.items() if v) or '无'}"
            f"（共 {n_layer_bad}）")
        res[g["idx"]] = r

    # ═══════════════════════════════ [H] 结果表
    log("\n" + "═" * 104)
    log("[H] 结果表（24 组：6 比较器[任务书子集] + 16 指示 N[r,e] + 预测序/真值序）")
    log("═" * 104)
    hdr6 = "".join(f"{f'C{a}{b}':>5s}" for a, b in PAIRS6)
    hdrI = "".join(f"{n:>4s}" for n in IND_NAMES)
    log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrI} │"
        f"{'真值序':>6s} {'预测序':>6s} {'✓':>2s} {'失配':>4s}")
    hit_ind = 0
    hit_rank = 0
    hit_elem = 0
    hit_cmp_all = 0
    hit_cmp6 = 0
    hit_sort = 0
    for g in GROUPS:
        r = res[g["idx"]]
        x, p, m = r["exp"], g["pos"], r["meas"]
        row6 = "".join(f"{onoff(m[f'C{a}{b}']):>5s}" for a, b in PAIRS6)
        rowI = "".join(f"{on4(m[n]):>4s}" for n in IND_NAMES)
        hit_ind += 16 - len(r["ind_bad"])
        hit_rank += sum(1 for rr in RANKS if len(r["rank_on"][rr]) == 1)
        hit_elem += sum(1 for a in LABELS if len(r["elem_on"][a]) == 1)
        hit_cmp_all += 12 - len(r["cmp_bad"])
        hit_cmp6 += 6 - len(r["cmp_bad6"])
        hit_sort += 1 if r["ok_sort"] else 0
        log(f"  g{g['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowI} │"
            f"{''.join(x['order']):>6s} {''.join(r['pred_order']):>6s} "
            f"{'✓' if not r['ind_bad'] else '✗':>2s} {len(r['ind_bad']):>4d}")

    # ═══════════════════════════════ [I] 失败组详查（分层诊断 + 16 指示末窗/末电位）
    log("\n" + "═" * 104)
    log("[I] 失败组详查（指示失配或非 one-hot 的组；分层判定 + 16 指示末窗/末电位；无失败则本节只有一行）")
    log("═" * 104)
    failed = [g for g in GROUPS
              if res[g["idx"]]["ind_bad"] or not res[g["idx"]]["rank_oh"]
              or not res[g["idx"]]["elem_once"]]
    if not failed:
        log("    无失败：24 组 × 16 指示全部与真值一致且全 one-hot，无需详查。")

    def dsc(nm, r):
        e = r[nm]
        return (f"{nm}={onoff(e['on'])} 末窗{e['late']} 占空{e['duty']:.2f} "
                f"末电位{e['v_end']:.6f} 间隔{e['gaps']}")

    for g in failed:
        r = res[g["idx"]]
        x, p, m = r["exp"], g["pos"], r["meas"]
        log(f"\n    ⚠ 组 g{g['idx']:02d}  W=E{p['W']} X=E{p['X']} Y=E{p['Y']} Z=E{p['Z']}  "
            f"真值序 {''.join(x['order'])}  预测序 {''.join(r['pred_order'])}  "
            f"指示失配 {r['ind_bad']}")
        # 层1 比较器（前提层）
        if r["cmp_bad"]:
            log(f"      层1 比较器失配（前提层）：{r['cmp_bad']} —— 期望 "
                + " ".join(f"{k}={onoff(x['cmp'][k])}" for k in r["cmp_bad"]))
            log(f"           实测 " + " ".join(f"{k}={onoff(m[k])}" for k in r["cmp_bad"])
                + "  ⇒ 失配优先查接线（set/rst 是否接反）")
        else:
            log("      层1 比较器 12/12 全对 ⇒ 前提层无问题")
        # 层2..：中间层逐个诊断
        for key, nms in LAYERS:
            if key == "cmp":
                continue
            bad = r["layer_bad"][key]
            if not bad:
                log(f"      {key} 层 {len(nms)}/{len(nms)} 全对 ⇒ {LAYER_DESC[key]} 无问题")
                continue
            for nm in bad:
                ins = inputs_of(nm)
                i_states = [m.get(i) for i in ins]
                n_on = sum(1 for s in i_states if s)
                log(f"      {key} {nm}#{NODE[nm]}：期望 {onoff(x[key][nm])} 实测 {onoff(m[nm])}  "
                    f"输入 {' '.join(f'{i}={onoff(m[i])}' for i in ins)}  "
                    f"末电位 {r[nm]['v_end']:.6f}  末窗 {r[nm]['late']}  间隔 {r[nm]['gaps']}")
                if m[nm] and not x[key][nm]:
                    log("           判断：输入未全 ON 却点亮 ⇒ 接线错或期望错（不调参搜索）")
                elif n_on == len(ins) and not m[nm]:
                    log(f"           判断：输入全 ON 但静默 ⇒ 权重窗口问题（末电位 {r[nm]['v_end']:.4f}，"
                        f"查 {W_AND:g}/{W_SPARSE:g}/{W_OR:g} 档）")
                elif n_on == 0 and not m[nm]:
                    log("           判断：0 路输入 ⇒ 上游层问题（回看更早层）")
                else:
                    log(f"           判断：只有 {n_on}/{len(ins)} 路输入 ON ⇒ 上游层只到部分输入（回看更早层）")
        # rank 归属诊断
        if r["layer_bad"]["cmp"] or any(r["layer_bad"][k] for k, _ in LAYERS if k != "cmp") \
                and not r["ind_bad"]:
            pass
        bad_layers = [k for k, _ in LAYERS if r["layer_bad"][k]]
        if not bad_layers and r["ind_bad"]:
            log("      层6 全部节点与期望一致但指示失配 ⇒ 逻辑推演错（期望表本身），如实报")
        if any(len(v) != 1 for v in r["rank_on"].values()):
            log(f"      rank one-hot 破坏：{ {rr: v for rr, v in r['rank_on'].items() if len(v) != 1} }"
                " —— 互斥性被破坏（[D] 推演1 成立 ⇒ 物理单路静默被打破）")
        if any(len(v) != 1 for v in r["elem_on"].values()):
            log(f"      元素 once 破坏：{ {a: v for a, v in r['elem_on'].items() if len(v) != 1} }")
        trace_names = sorted(set(r["ind_bad"] + [n for k, nms in LAYERS for n in r["layer_bad"][k]]
                                 + IND_NAMES))
        trace_block(r, f"组 g{g['idx']:02d} 逐拍（16 指示 + 失配中间层，共 {len(trace_names)} 个）头 30 / 末 30",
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
    log(f"\n  判据1【核心】16 指示 N[r,e] 与真值一致（24 组 × 16）：{hit_ind}/384  "
        f"{'✓' if hit_ind == 384 else '✗'}")
    for g in GROUPS:
        r = res[g["idx"]]
        p = g["pos"]
        log(f"    g{g['idx']:<3d} W={p['W']:<3d} X={p['X']:<3d} Y={p['Y']:<3d} Z={p['Z']:<3d}  "
            f"真值序 {''.join(r['exp']['order'])}  预测序 {''.join(r['pred_order'])}  "
            f"失配 {r['ind_bad'] if r['ind_bad'] else '无'}  "
            f"{'✓' if not r['ind_bad'] else '✗'}")
    non_oh = [g["idx"] for g in GROUPS if not res[g["idx"]]["rank_oh"]]
    non_once = [g["idx"] for g in GROUPS if not res[g["idx"]]["elem_once"]]
    log(f"\n  判据2  每 rank one-hot（24 组 × 4 rank）：{hit_rank}/96  "
        f"{'✓' if hit_rank == 96 else '✗'}"
        + (f"   非 one-hot 组：{non_oh}" if non_oh else "   （无 0/≥2 ON 的 rank）"))
    log(f"  判据3  每元素跨 rank 恰出现一次（24 组 × 4 元素）：{hit_elem}/96  "
        f"{'✓' if hit_elem == 96 else '✗'}"
        + (f"   破坏组：{non_once}" if non_once else "   （无破坏）"))
    log(f"  判据4  比较器与真值一致：全 12 方向 {hit_cmp_all}/288  "
        f"{'✓' if hit_cmp_all == 288 else '✗'}   ；任务书 6 对 {hit_cmp6}/144  "
        f"{'✓' if hit_cmp6 == 144 else '✗'}")
    for g in GROUPS:
        r = res[g["idx"]]
        log(f"    g{g['idx']:<3d}  6对失配 {r['cmp_bad6'] if r['cmp_bad6'] else '无'}  "
            f"全12失配 {r['cmp_bad'] if r['cmp_bad'] else '无'}  "
            f"中间层失配 {' '.join(f'{k}={len(v)}' for k, v in r['layer_bad'].items() if v) or '无'}  "
            f"{'✓' if not r['cmp_bad'] else '✗'}")
    log(f"\n  判据5  链外残余 0：空白 {blank['resid']} + 24 组 "
        f"{sum(1 for g in GROUPS if res[g['idx']]['resid'] == 0)}/24  "
        f"{'✓' if resid_ok else '✗'}   ；nnz 自检（每组 +{n_new_all}，期望 +{N_EDGE_EXPECT}）全通过："
        f"{'✓' if nnz_ok_all else '✗'}   ；CSC 回读逐条一致：{'✓' if csc_ok_all else '✗'}")
    log(f"\n  判据6  空白对照（不刺激）全 0：全脑 {blank['total']}  "
        f"{'✓' if blank_ok else '✗'}")
    log(f"\n  附A  完整排序（由 16 指示重建的预测序 = 真值序）：{hit_sort}/24  "
        f"{'✓' if hit_sort == 24 else '✗'}")
    log("\n  附B  16 指示末窗占空比（ON 指示预期稀疏 ~8%，占空小是机理而非缺陷）")
    log(f"    {'组':<5s}" + "".join(f"{n:>20s}" for n in IND_NAMES))
    for g in GROUPS:
        r = res[g["idx"]]
        cells = []
        for nm in IND_NAMES:
            e = r[nm]
            cells.append(f"{e['late']:>3d}/{STEPS - LATE_T} d={e['duty']:.2f} "
                         f"G={str(e['G']):<4s}")
        log(f"    g{g['idx']:<3d}" + "".join(f"{c:>20s}" for c in cells))

    # ═══════════════════════════════ [K] 判定
    ok = (hit_ind == 384) and (hit_rank == 96) and (hit_elem == 96) and (hit_sort == 24) \
        and (hit_cmp_all == 288) and (hit_cmp6 == 144) \
        and resid_ok and nnz_ok_all and csc_ok_all and blank_ok
    log("\n" + "═" * 104)
    log(f"[K] 判定：四元素完整排序网络（full sorting network）{'成立' if ok else '有未通过项'}")
    log(f"    指示【核心】{hit_ind}/384   每 rank one-hot {hit_rank}/96   每元素 once {hit_elem}/96   "
        f"完整排序 {hit_sort}/24   比较器 {hit_cmp_all}/288（6对 {hit_cmp6}/144）")
    log(f"    残余 {'全 0' if resid_ok else '非 0'}   nnz {'全过' if nnz_ok_all else '有失败'}"
        f"（+{N_EDGE_EXPECT}/组）   CSC {'全过' if csc_ok_all else '有失败'}   "
        f"空白 {'全 0' if blank_ok else '非 0'}")
    log("    机制读数：")
    log(f"      - 12 比较器（6 对×2 方向，四块共享；W_SET/W_RST/W_SELF 已验证）—— 反向用「另建节点」实现，不用 NOT")
    log(f"      - rank1/rank4 = 两级 AND：一级双连续源每路 {W_AND:g}（周期 {n_fire(2 * W_AND)} 稀疏）；"
        f"二级混合源 连续 {W_AND:g} + 稀疏 {W_SPARSE:g}（P43 同构）")
    log(f"      - rank2/rank3 = 三分支 × 两级 AND（同上）+ 两级 OR（输入周期12 稀疏 ⇒ 每路 {W_OR:g}，P45 同构）")
    log(f"      - 节点 {N_NEED}（类型 {cell_used}）/ 新增边 {N_EDGE_EXPECT}/组；STEPS={STEPS}，末窗 t≥{LATE_T}")
    log("      - 互异全序 ⇒ 期望 one-hot 结构保证（[D] 推演1/推演2、[E] 逐组公式≡真值）")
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
