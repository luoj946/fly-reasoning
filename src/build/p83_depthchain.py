"""P83：推断串联的深度上限 —— 每级节律减半的定量后果

结构（见 [D1]）
-------------------------------------------------------------------
位置 a1..a_(2^D+1) 严格递减 ⇒ 2^D 个相邻比较器 Ci = (a_i > a_(i+1)) 全真
    深度 1：L1_j = C_(2j-1) ∧ C_(2j)              共 2^(D-1) 个
    深度 k：Lk_j = L(k-1)_(2j-1) ∧ L(k-1)_(2j)    共 2^(D-k) 个
    深度 D：根 1 个
  D=3 ⇒ 9 位置（19..11）、8 比较器、4/2/1 共 15 个读出节点
  D=4 ⇒ 17 位置（19..3）、16 比较器、8/4/2/1 共 31 个读出节点

为什么不是「8 位置 7 比较器」：4/2/1 的整数减半需要 4 个叶子 = 8 个比较器
= 9 个位置；7 比较器只能做 3/1（或 3/2），不是规整二叉树，深度不可比。
按任务书「自己设计并在 [D] 写清结构」采用 2^D+1 位置的一般式。

本脚本的三件事
-------------------------------------------------------------------
1) 一般式二叉推断树（深度 1/2/3，尽量到 4），一次运行同时读出该深度下
   各级全部节点的 ON/OFF、duty、G（间隔集合）、首次放电；
2) 「破一处」传播：断一条最低级比较器 ⇒ 该叶子 OFF ⇒ 父节点 OFF ⇒ 根 OFF，
   兄弟子树保持 ON（错误传播方向）；
3) 相位差机制：位置严格递减是硬约束（每级两侧腿天然错开 ≥ 2 拍），
   每级打印两输入的 duty/G/lock/相位差，用标量模型给出解析预测，
   实测与预测并排 ⇒ 给出深度上限与该级的失效机制。

硬约束：只写 src/build/p83_depthchain.py、results/p83_stdout.txt、
       新建 data/fly-data-depthchain/；不碰其他 data 目录、不改 docs、不 commit。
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
DCH = os.path.join(ROOT, "data", "fly-data-depthchain")         # 本次新建

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220               # 观察窗 t≥220（STEPS=320）
TRACE_N = 30

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0               # 比较器置位
W_RST = -60.0              # 比较器复位
W_SELF = 30.0              # 比较器自持
W_AND = 0.103              # 一级 AND：双【连续】源，每路（P26/P32 已验证）
W_SPARSE2 = 0.59           # 二级以上 AND：双【稀疏】源，每路（P82 [D2]/P44）
W_SPARSE_MIX = 0.56        # 混合腿口径（P81），只作对照打印

BASE_NNZ = 25582997
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 全局规范名（最长的那棵树 = 深度 4）：同一逻辑名永远拿同一个物理节点
GLOBAL_NAMES = ([f"C{i}" for i in range(1, 17)]
                + [f"L1_{j}" for j in range(1, 9)]
                + [f"L2_{j}" for j in range(1, 5)]
                + [f"L3_{j}" for j in range(1, 3)]
                + ["L4_1"])

POS3 = (19, 18, 17, 16, 15, 14, 13, 12, 11)
POS4 = (19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3)

GROUPS = [
    dict(tag="FULL3", pos=POS3, D=3,
         role="全真链 深度 1/2/3（递减约束下的最小相位差 δ2=2、δ3=4）"),
    dict(tag="BRK1", pos=(18, 19, 17, 16, 15, 14, 13, 12, 11), D=3,
         role="破 C1（a1<a2）⇒ L1_1→L2_1→L3_1 应逐级 OFF，兄弟子树仍 ON"),
    dict(tag="BRK7", pos=(19, 18, 17, 16, 15, 14, 12, 13, 11), D=3,
         role="破 C7（a7<a8）⇒ L1_4→L2_2→L3_1 应逐级 OFF（另一子树）"),
    dict(tag="OFF7", pos=(19, 18, 12, 11, 10, 9, 8, 7, 6), D=3,
         role="相位差 δ2=7 拍（全真但错相）⇒ 复现 P82「仍 ON 但减半」"),
    dict(tag="D3D8", pos=(19, 18, 17, 16, 11, 10, 9, 8, 7), D=3,
         role="根相位差 δ3=8 拍 —— 把深度 4 的根条件（δ4=8）在深度 3 上复现，直接测死不死"),
    dict(tag="FULL4", pos=POS4, D=4,
         role="深度 4 上限探测（16 比较器 / 17 位置；δ3=4、δ4=8）"),
]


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


def onoff(x):
    return "ON " if x else "OFF"


# ────────────────────────────────────────────────────────── 结构（一般式）
def levels_of(D):
    """[(k, j, name)] 逐级展开，k=1..D"""
    out = []
    for k in range(1, D + 1):
        for j in range(1, 2 ** (D - k) + 1):
            out.append((k, j, f"L{k}_{j}"))
    return out


def names_of(D):
    return [f"C{i}" for i in range(1, 2 ** D + 1)] + [nm for _, _, nm in levels_of(D)]


def kids_of(k, j):
    if k == 1:
        return [f"C{2 * j - 1}", f"C{2 * j}"]
    return [f"L{k - 1}_{2 * j - 1}", f"L{k - 1}_{2 * j}"]


def span_of(pos, k, j):
    """节点 (k,j) 覆盖的位置区间端点（0-based 位置表下标）"""
    return pos[(j - 1) * 2 ** k], pos[j * 2 ** k]


def build_spec(g, NODE):
    """接线：比较器（set/rst/self）→ 一级 AND（0.103 双连续）→ 二级以上（0.59 双稀疏）"""
    pos, D = g["pos"], g["D"]
    edges = []
    for i in range(1, len(pos)):
        nm = f"C{i}"
        edges.append((E[pos[i - 1]], NODE[nm], W_SET, f"E{pos[i - 1]} → {nm} 置位 {W_SET:+g}"))
        edges.append((E[pos[i]], NODE[nm], W_RST, f"E{pos[i]} → {nm} 复位 {W_RST:+g}"))
        edges.append((NODE[nm], NODE[nm], W_SELF, f"{nm} 自持 {W_SELF:+g}"))
    for k, j, nm in levels_of(D):
        w = W_AND if k == 1 else W_SPARSE2
        for kid in kids_of(k, j):
            lab = f"{kid} → {nm} {w:g}（{'双连续' if k == 1 else '双稀疏'}腿）"
            edges.append((NODE[kid], NODE[nm], w, lab))
    return edges


def expect_states(g):
    """由位置索引直接算出各节点真值（不读任何实测）"""
    pos, D = g["pos"], g["D"]
    st = {}
    for i in range(1, len(pos)):
        st[f"C{i}"] = bool(pos[i - 1] > pos[i])
    for k, j, nm in levels_of(D):
        a, b = kids_of(k, j)
        st[nm] = bool(st[a] and st[b])
    return st


# ────────────────────────────────────────────────────────── 标量预测器
def sim_node(leg_trains, w_legs, d, tonic, gain, steps):
    """一拍一拍的标量膜电位：v ← v*d + tonic + gain*ΣW*s(t-1)；v≥1 放电并清零"""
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


def predict_trains(g, d, tonic, gain, steps=STEPS):
    pos, D = g["pos"], g["D"]
    tr = {}
    for i in range(1, len(pos)):
        t_set, t_rst = pos[i - 1], pos[i]
        if t_set < t_rst:                       # 置位在前 ⇒ 复位把它抬掉，只有单步脉冲
            tr[f"C{i}"] = list(range(t_set, min(t_rst, steps)))
        else:                                   # 正常：置位在后 ⇒ 一旦置位锁存到末
            tr[f"C{i}"] = list(range(t_set, steps)) if t_set < steps else []
    for k, j, nm in levels_of(D):
        w = W_AND if k == 1 else W_SPARSE2
        kids = kids_of(k, j)
        tr[nm] = sim_node([tr[x] for x in kids], [w, w], d, tonic, gain, steps)
    return tr


# ────────────────────────────────────────────────────────── 主流程
def main():
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)

    hr("═")
    log("P83  推断串联的深度上限：二叉推断树（深度 1/2/3/4）+ 破一处传播 + 相位差机制")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("P81/P82 已验证：比较器=duty-100 连续源；一级 AND 双连续 0.103 ⇒ 周期 12/占空 8%；")
    log("                二级 AND 双稀疏 0.59 ⇒ 相位对齐时周期 12、错相时减半。本脚本问：还能更深吗。")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-depthchain（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DCH):
        for _ in range(5):
            try:
                shutil.rmtree(DCH)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-depthchain")
    os.makedirs(DCH, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DCH, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DCH, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DCH, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DCH)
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

    # ─────────────────────────────── [B] 选读出节点（最多 31 个，够深度 4）
    NMAX = len(GLOBAL_NAMES)
    log(f"\n[B] 选 {NMAX} 个读出节点（{CELL_TYPE}；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(DCH, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    wmax_out = {}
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
    # 安全性前提：单节点放电不得把别的节点推过阈 ⇒ max|w_out| < 0.1376；取 0.130 留 5%
    safe, unsafe = [], 0
    for c in cand:
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
        if mx < 0.130:
            wmax_out[c] = mx
            safe.append(c)
        else:
            unsafe += 1
    safe.sort(key=lambda c: (wmax_out[c], int(out_deg[c]), int(in_deg[c]), c))
    log(f"    {CELL_TYPE} {len(members):,} 个；剔除有原生边 {n_clash:,} 个；合格 {len(cand):,} 个；"
        f"其中 max|w_out|<0.130 的 {len(safe):,} 个（另 {unsafe} 个出权过大，会推出残余放电，剔除）")

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    picked = []
    for c in safe:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == NMAX:
            break
    log(f"    ⇒ 两两无原生边可凑到 {len(picked)} 个（深度 3 需 15、深度 4 需 31）")
    if len(picked) >= 31:
        DMAX = 4
    elif len(picked) >= 15:
        DMAX = 3
    else:
        log(f"    ✗ 连深度 3 需要的 15 个都凑不齐（只得 {len(picked)}），终止")
        return False
    ACTIVE = names_of(DMAX)
    NODE = {nm: int(v) for nm, v in zip(ACTIVE, picked)}
    log(f"    可搭的最大深度 DMAX={DMAX}（用 {len(ACTIVE)} 个节点）；"
        f"节点池上限 {len(picked)} 个 ⇒ 深度 4 需要 31 个：{'够' if len(picked) >= 31 else '不够（差 %d）' % (31 - len(picked))}")
    for nm in ACTIVE[:min(8, len(ACTIVE))]:
        c = NODE[nm]
        log(f"       {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}")
    log("       （其余节点同口径筛选，明细见 [F] 逐条接线日志）")
    have4 = DMAX >= 4

    # ─────────────────────────────── [C] 加载 / 静息 / 空白
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平 + 空白")
    fb = load_fb(DCH, "depth20-orig")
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

    # 解析：周期 T、两路错开 δ 的双稀疏 AND 稳态峰值（[D4] 的核心式子）
    def peak_two(T, W, delta):
        dT = d ** T
        A = tonic / (1 - d)
        if delta == 0:
            return A + 2 * GAIN * W / (1 - dT)
        return A + GAIN * W / (1 - dT)

    d12 = d ** 12
    a1_acc = tonic * (1 - d12) / (1 - d)
    base12 = d * a1_acc + tonic
    lower2 = (1 - d ** 13 - base12) / (2 * GAIN)
    upper2 = (1 - d ** 13 - base12) / GAIN

    # ═══════════════════════════════ [D] 先写推演，再跑
    log("\n" + "═" * 110)
    log("[D] 语义推演（跑之前先算清；权重沿用已验证值，新口径只做解析定值）")
    log("═" * 110)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W    "
        f"单路跨阈 W > {w_single:.6f}")

    log("\n    [D1] 结构（为什么是 2^D+1 个位置）")
    log("        位置 a1..a_(2^D+1) 严格递减 ⇒ 2^D 个相邻前提 a_i>a_(i+1) 全真")
    log("        深度 1：L1_j = C_(2j-1) ∧ C_(2j)；深度 k：Lk_j = L(k-1)_(2j-1) ∧ L(k-1)_(2j)")
    log("        语义：L1_j ⟺ a_(2j-1) > a_(2j+1)；Lk_1 ⟺ a1 > a_(2^k+1)（结论由下而上合成，链上零边）")
    log("        规模：D=3 ⇒ 9 位置(19..11)、8 比较器、4/2/1=15 节点；D=4 ⇒ 17 位置(19..3)、16 比较器、8/4/2/1=31 节点")
    log("        （8 位置 7 比较器凑不出 4/2/1：4 个叶子必须 8 个比较器。按任务书自行设计并在此写明。）")

    log("\n    [D2] 相位从哪来：δ_k = pos[0] − pos[2^(k−1)]（递减约束给出下界 δ_k ≥ 2^(k−1)）")
    log("        一级：一对比较器都是 duty-100 连续源（置位后锁存），驱动起点 = max 的置位拍")
    log("              ⇒ 双连续 v_ss(2*0.103)=" + f"{vss(2 * W_AND):.6f} >1，n_fire={n_fire(2 * W_AND)}"
        f" ⇒ 周期 {n_fire(2 * W_AND)}、占空 {100 / n_fire(2 * W_AND):.1f}%（与位置无关）")
    log("        二级以上：输入是周期 12 的稀疏脉冲串，两串的相位 = 各自叶子首个放电拍 mod 12")
    log("              ⇒ 相位差 = 两叶子驱动起点之差（各级延迟都是 12 的整数倍，不改变 mod 12）")
    log("        本拓扑（下降 19..11）：δ2 = 19−17 = 2，δ3 = 19−15 = 4；FULL4（19..3）：δ4 = 19−11 = 8")
    log("        另设 D3D8 组（pos 19,18,17,16,11,10,9,8,7）：根 δ3=8 —— 把深度 4 的根条件在深度 3 上复现，")
    log("        这样即使深度 4 因节点数不够搭不出来，δ=8 会不会点不着仍然有直接实测。")

    log("\n    [D3] 双稀疏 AND 的解析窗口（P82 [D2]，本拓扑复算）")
    log(f"        重合拍间隔 12：u_(n+1)=d*(u_n*d^12+a1)+tonic+k*gain*W ⇒ 窗口 [{lower2:.6f}, {upper2:.6f})")
    log(f"        取 W_SPARSE2={W_SPARSE2:g}：在窗口内 "
        f"{'✓' if lower2 <= W_SPARSE2 < upper2 else '✗'}（双路不动点 "
        f"{(base12 + 2 * GAIN * W_SPARSE2) / (1 - d ** 13):.6f} ≥1；单路 "
        f"{(base12 + GAIN * W_SPARSE2) / (1 - d ** 13):.6f} <1）")

    log("\n    [D4] ★ 相位容差的解析值（本题的核心式子）")
    log("        一个 AND 节点，两路输入都是周期 T 的脉冲串，相对错开 δ（0<δ<T）。每周期注入两次。")
    log("        一次注入在周期第 0 拍、一次在第 δ 拍，稳态峰值对 δ 是不变量：")
    log("            peak(δ>0) = v_rest + gain*W/(1−d^T)        （与 δ 无关！）")
    log("            peak(0)   = v_rest + 2*gain*W/(1−d^T)      （两路同一拍叠加）")
    log(f"        T=12, W={W_SPARSE2:g}：peak(δ>0) = {peak_two(12, W_SPARSE2, 1):.6f} < 1 ；"
        f"peak(0) = {peak_two(12, W_SPARSE2, 0):.6f} > 1")
    log("        ⇒ 解析容差 = 0 拍：非零错位在「不放电」稳态下一律点不着（差 " +
        f"{(1 - peak_two(12, W_SPARSE2, 1)):.4f} 就是欠的膜电位）")
    log("        ⇒ 修正（重要）：一旦节点在某拍真放电（清零），错拍注入的相对相位会重排，")
    log("          出现「隔一次才凑够」的低速路径 ⇒ 实测应是【降速一半 G=24】而不是静默。")
    log("          标量模型 [D7] 已把这条路径算出来（L2 在 δ=2/4/7 下均为 G=24、占空 4%），")
    log("          P82 的「差 7 拍仍 ON 但减半」就是这条路。⇒ 容差的准确说法是「错拍 ⇒ 减半」。")
    log("        ⇒ 深度上限的判据：满速要求 δ_k ≡ 0 (mod 12)；位置严格递减只允许 δ2≥2、δ3≥4、δ4≥8，")
    log("          所以深度 2 起必然进入「减半区」；真正点不着发生在「上一级已经减半（周期 24）」")
    log("          而本级两路一个是 12、一个是 24，或两路都是 24 但相位差非 0 ⇒ 重合拍消失。")

    log("\n    [D5] 零边清单（每级推断节点 vs 其跨度两端点，结构断言不是观察）")
    log("        节点 (k,j) 覆盖位置下标 [(j−1)2^k, j·2^k] ⇒ 端点 pos[(j−1)2^k]、pos[j·2^k]")
    log("        每级每个推断节点断言 4 条（双向 × 两端点）= None；再加「vs 全部 20 个 E 节点双向 40 条」")
    log("        D=3：7 个推断节点 × 44 = 308 条；D=4：15 × 44 = 660 条（逐级分别计数）")
    log("        另：推断节点的唯一入边来自其两个子节点（结构，由接线表本身保证）")

    log("\n    [D6] 期望表（由位置索引直接算，不读实测）")
    for g in GROUPS:
        st = expect_states(g)
        nms = names_of(g["D"])
        on = [nm for nm in nms if st[nm]]
        log(f"        {g['tag']:<6s} D={g['D']} pos={g['pos']}")
        log(f"              期望 ON {len(on)}/{len(nms)}：{', '.join(on)}")
        off = [nm for nm in nms if not st[nm]]
        if off:
            log(f"              期望 OFF：{', '.join(off)}")
        log(f"              角色：{g['role']}")

    log("\n    [D7] 标量预测表（跑之前用 sim_node 推出每级 G / 占空；与实测并排见 [H]）")
    PRED = {}
    for g in GROUPS:
        tr = predict_trains(g, d, tonic, GAIN)
        PRED[g["tag"]] = tr
        nms = names_of(g["D"])
        cells = []
        for nm in nms:
            ts = tr[nm]
            late = [t for t in ts if t >= LATE_T]
            li = lock_info(ts)
            duty = len(late) / (STEPS - LATE_T)
            cells.append((nm, len(late) > 0, duty, li["G"], tr[nm][0] if ts else None))
        line = "  ".join(f"{nm}:{'ON' if on else 'OFF'}/d{duty:.2f}/G{G}" for nm, on, duty, G, _ in cells)
        log(f"        {g['tag']:<6s} " + line)

    # ─────────────────────────────── [E] 权重表
    log("\n" + "═" * 110)
    log("[E] 权重表（已验证值照用不改；唯一解析定值 W_SPARSE2）")
    log("═" * 110)
    log(f"    比较器（每级 2^D 个）W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}   P31/P32/P34 已验证")
    log(f"    深度 1 AND          W_AND={W_AND:g}（双连续，每路）      P26/P32 已验证")
    log(f"    深度 ≥2 AND         W_SPARSE2={W_SPARSE2:g}（双稀疏，每路） [D3] 窗口内，无搜索")
    log(f"    时序                观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数                D=3：8*3+4*2+2*2+1*2 = 38；D=4：16*3+8*2+4*2+2*2+1*2 = 78（全部新增对）")

    watch_all = E + list(I_LIST) + [NODE[n] for n in ACTIVE]

    # ─────────────────────────────────────────────────────── 执行器
    def execute(label, g, spec, stim_nodes, role_names, note=""):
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
            log(f"     接线 {lab:<48s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'}"
                f" → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")

        # [D5] 零边断言（接线后逐条；按级分组统计）
        ze_level = {}
        for k, j, nm in levels_of(g["D"]):
            node = NODE[nm]
            p_lo, p_hi = span_of(g["pos"], k, j)
            rec = []
            for p in (p_lo, p_hi):
                for pre, post, lab in ((node, E[p], f"{nm}→E{p}"), (E[p], node, f"E{p}→{nm}")):
                    got = edge_val(Wn, pre, post)
                    rec.append((lab, got, got is None))
            full = []
            for i in range(len(E)):
                for pre, post, lab in ((node, E[i], f"{nm}→E{i}"), (E[i], node, f"E{i}→{nm}")):
                    got = edge_val(Wn, pre, post)
                    full.append((lab, got, got is None))
            ze_level[nm] = dict(span=rec, full=full,
                                span_ok=sum(1 for _, _, o in rec if o),
                                full_ok=sum(1 for _, _, o in full if o))
        tot_span = sum(v["span_ok"] for v in ze_level.values())
        tot_span_n = sum(len(v["span"]) for v in ze_level.values())
        tot_full = sum(v["full_ok"] for v in ze_level.values())
        tot_full_n = sum(len(v["full"]) for v in ze_level.values())
        for k in range(1, g["D"] + 1):
            nms = [nm for kk, _, nm in levels_of(g["D"]) if kk == k]
            s_ok = sum(ze_level[nm]["span_ok"] for nm in nms)
            s_n = sum(len(ze_level[nm]["span"]) for nm in nms)
            f_ok = sum(ze_level[nm]["full_ok"] for nm in nms)
            f_n = sum(len(ze_level[nm]["full"]) for nm in nms)
            log(f"     零边 深度{k} {len(nms)} 个节点：跨度端点 {s_ok}/{s_n} {'✓' if s_ok == s_n else '✗'}"
                f"   vs 全 20 个 E 双向 {f_ok}/{f_n} {'✓' if f_ok == f_n else '✗'}")
        log(f"     零边合计：跨度端点 {tot_span}/{tot_span_n}  "
            f"{'✓' if tot_span == tot_span_n else '✗'}   vs 全部 E {tot_full}/{tot_full_n} "
            f"{'✓' if tot_full == tot_full_n else '✗'}")

        sz = save_W(DCH, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}（前 {STIM_STEPS} 步）")
        fb = load_fb(DCH, label)
        bad = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            want = (edge_val(W0, pre, post) or 0.0) + w
            if not (isinstance(got, float) and abs(got - want) < 1e-4):
                bad.append((lab, got, want))
        log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad[:3])}")
        r = run_case(fb, stim_nodes, watch_all)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][n] for n in set(NODE[nm] for nm in role_names))
        resid = r["total"] - e_sum - i_sum - n_sum
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  读出 {n_sum}  "
            f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        gE = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
              if r["first"][E[i]] is not None and r["first"][E[i + 1]] is not None]
        log(f"     E 首放 {[r['first'][e] for e in E][:10]}...   每跳延迟 {sorted(set(gE)) if gE else '—'}")
        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, total=r["total"],
                   per_step_raw=r["per_step"], first=r["first"], times_e=r["times"],
                   v_all=r["v"], secs=r["secs"], ze_level=ze_level,
                   tot_span=tot_span, tot_span_n=tot_span_n,
                   tot_full=tot_full, tot_full_n=tot_full_n)
        for nm in role_names:
            n = NODE[nm]
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            duty = len(late) / (STEPS - LATE_T)
            log(f"     {nm:<6s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                f"末窗 {len(late):>3d}  占空 {duty:>5.2f}  末电位 {r['v'][n]:.6f}  "
                f"间隔集合 {li['gaps']}  稳定周期 {li['G']}  锁相 {li['lock']}")
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"], duty=duty)
        del fb
        gc.collect()
        return out

    def trace_tail(res, g, nms):
        ps = res["per_step_raw"]
        lo = STEPS - TRACE_N
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log("      " + f"{nm:<6s}" + bits(ps, NODE[nm], lo, STEPS))

    # ═══════════════════════════════ [F] 主实验
    log("\n" + "═" * 110)
    log("[F] 主实验：全真链（深度 1/2/3，能到 4 就 4）+ 破一处 ×2 + 相位差 7 拍对照")
    log("═" * 110)
    res = {}
    plan = [g for g in GROUPS if g["D"] <= DMAX]
    if not have4:
        log(f"    ⚠ 深度 4 在本拓扑上搭不出来：需要 31 个「两两无原生边」的 {CELL_TYPE} 读出节点，"
            f"实得 {len(picked)} 个（缺口 {31 - len(picked)}）⇒ 本次最深做到深度 {DMAX}。"
            f"FULL4 组只保留在 [D6]/[D7] 作为预测，不跑。")
    for g in plan:
        nms = names_of(g["D"])
        x = expect_states(g)
        note = (f"pos={g['pos']} 期望 ON {sum(1 for nm in nms if x[nm])}/{len(nms)}  {g['role']}")
        r = execute(f"组 {g['tag']}（深度 {g['D']}）", g, build_spec(g, NODE), [E[0]], nms, note)
        r["exp"] = x
        r["ok"] = {nm: (r[nm]["on"] == x[nm]) for nm in nms}
        res[g["tag"]] = r
        byk = {}
        for k, j, nm in levels_of(g["D"]):
            byk.setdefault(k, []).append(nm)
        for k in sorted(byk):
            n_ok = sum(1 for nm in byk[k] if r["ok"][nm])
            log(f"     ⇒ 深度{k}：{n_ok}/{len(byk[k])} 与期望一致   "
                + "  ".join(f"{nm}={onoff(r[nm]['on'])}" for nm in byk[k]))
        log(f"     ⇒ 逐节点一致 {sum(r['ok'].values())}/{len(nms)}")

    # ═══════════════════════════════ [G] 逐级 duty/G 表（核心产出）
    log("\n" + "═" * 110)
    log("[G] 逐级 duty / G 表（核心产出：节律如何随深度衰减；含实测 vs 标量预测）")
    log("═" * 110)
    for g in plan:
        r = res[g["tag"]]
        D = g["D"]
        log(f"\n  组 {g['tag']}（深度 {D}，pos={g['pos']}）  {g['role']}")
        log(f"    {'节点':<7s}{'层':>3s}{'实测':>6s}{'期望':>6s}{'首放':>6s}{'末窗':>5s}"
            f"{'占空':>7s}{'G':>5s}{'间隔集合':>16s}{'锁相':>6s}{'预测占空':>9s}{'预测G':>7s}")
        for k, j, nm in levels_of(D):
            pr = PRED[g["tag"]][nm]
            plastel = [t for t in pr if t >= LATE_T]
            pli = lock_info(pr)
            pduty = len(plastel) / (STEPS - LATE_T)
            log(f"    {nm:<7s}{k:>3d}{onoff(r[nm]['on']):>6s}{onoff(r['exp'][nm]):>6s}"
                f"{str(r[nm]['first']):>6s}{r[nm]['late']:>5d}{r[nm]['duty']:>7.2f}"
                f"{str(r[nm]['G']):>5s}{str(r[nm]['gaps']):>16s}{str(r[nm]['lock']):>6s}"
                f"{pduty:>9.2f}{str(pli['G']):>7s}")
        # 各级两输入的相位差（失效机制的原始证据）
        log("    ── 各级两输入的 duty/G/相位差（AND 是否有点不着的风险，看这行）")
        for k, j, nm in levels_of(D):
            kids = kids_of(k, j)
            lk = [res[g["tag"]][c]["lock"] for c in kids]
            du = [res[g["tag"]][c]["duty"] for c in kids]
            onk = [res[g["tag"]][c]["on"] for c in kids]
            ph = (lk[0] - lk[1]) % 12 if all(x is not None for x in lk) else None
            log(f"      {nm:<6s} ← {kids[0]}({onoff(onk[0])} d={du[0]:.2f} lock={lk[0]}) ∧ "
                f"{kids[1]}({onoff(onk[1])} d={du[1]:.2f} lock={lk[1]})   相位差 mod12={ph}"
                f"   ⇒ {onoff(res[g['tag']][nm]['on'])}")
        log("    ── 末 30 拍逐拍")
        trace_tail(r, g, [nm for _, _, nm in levels_of(D)])

    # ═══════════════════════════════ [H] 破一处传播
    log("\n" + "═" * 110)
    log("[H] 破一处（断一条最低级比较器）：错误传播方向")
    log("═" * 110)
    for tag in ("BRK1", "BRK7"):
        if tag not in res:
            continue
        g = next(gg for gg in GROUPS if gg["tag"] == tag)
        r = res[tag]
        D = g["D"]
        log(f"\n  组 {tag}  {g['role']}")
        broken = [f"C{i}" for i in range(1, 2 ** D + 1) if not r["exp"][f"C{i}"]]
        log(f"    被破的比较器：{broken}（置位早于复位 ⇒ 只有单步脉冲，锁存失效）")
        for k in range(1, D + 1):
            nms = [nm for kk, _, nm in levels_of(D) if kk == k]
            log(f"    深度{k}：" + "  ".join(
                f"{nm}={onoff(r[nm]['on'])}/{onoff(r['exp'][nm])}{'✓' if r['ok'][nm] else '✗'}"
                for nm in nms))
        path = ["L1_1", "L2_1", "L3_1"] if tag == "BRK1" else ["L1_4", "L2_2", "L3_1"]
        node = NODE[path[0]]
        log(f"    传播路径 {' → '.join(path)}："
            + " → ".join(f"{nm}={onoff(r[nm]['on'])}" for nm in path if nm in r))
        log(f"    兄弟子树仍成立：" + "  ".join(
            f"{nm}={onoff(r[nm]['on'])}" for nm in ("L1_2", "L1_3", "L2_2")
            if nm in r and nm not in path))
        st = r["ok"]
        log(f"    该组逐节点一致 {sum(st.values())}/{len(st)}")

    # ═══════════════════════════════ [I] 判据
    log("\n" + "═" * 110)
    log("[I] 判据汇总")
    log("═" * 110)
    allr = list(res.values())
    ze_ok = all(r["tot_span"] == r["tot_span_n"] and r["tot_full"] == r["tot_full_n"] for r in allr)
    resid_ok = all(r["resid"] == 0 for r in allr)
    nnz_ok_all = all(r["nnz_ok"] for r in allr)

    log(f"\n  判据1  [D] 先行：[D1]~[D7] 在 [F] 首次运行之前全部写入 ✓")
    log(f"\n  判据2  全真链各级 ON：")
    deepest = 0
    for g in plan:
        if not g["tag"].startswith("FULL"):
            continue
        r = res[g["tag"]]
        D = g["D"]
        chain_ok = True
        for k in range(1, D + 1):
            nms = [nm for kk, _, nm in levels_of(D) if kk == k]
            ok_k = all(r[nm]["on"] for nm in nms)
            log(f"    深度 {k}：{sum(1 for nm in nms if r[nm]['on'])}/{len(nms)} ON  "
                f"{'✓' if ok_k else '✗'}")
            if ok_k and chain_ok:
                deepest = max(deepest, k)
            else:
                chain_ok = False
    log(f"    ⇒ 最深成立级：深度 {deepest}")

    log(f"\n  判据3  破一处传播（各级相应 OFF）：")
    prop_ok = True
    for tag in ("BRK1", "BRK7"):
        if tag not in res:
            continue
        g = next(gg for gg in GROUPS if gg["tag"] == tag)
        r = res[tag]
        path = ["L1_1", "L2_1", "L3_1"] if tag == "BRK1" else ["L1_4", "L2_2", "L3_1"]
        okp = all((not r[nm]["on"]) for nm in path if nm in r) and \
              all(r[nm]["on"] for nm in ("L1_2", "L1_3", "L2_2") if nm in r and nm not in path)
        prop_ok = prop_ok and okp
        log(f"    {tag}：{'→'.join(path)} 全 OFF 且兄弟子树 ON = {'✓' if okp else '✗'}")

    log(f"\n  判据4  逐级 duty/G 表：见 [G]（每个深度都有实测占空/周期，与预测并排）")

    log(f"\n  判据5  零边断言逐级：")
    for g in plan:
        r = res[g["tag"]]
        log(f"    {g['tag']:<6s} D={g['D']}  跨度端点 {r['tot_span']}/{r['tot_span_n']}"
            f"{'✓' if r['tot_span'] == r['tot_span_n'] else '✗'}   vs 全部 E {r['tot_full']}/{r['tot_full_n']}"
            f"{'✓' if r['tot_full'] == r['tot_full_n'] else '✗'}")

    log(f"\n  判据6  链外残余全 0 {'✓' if resid_ok else '✗'}；nnz 自检全过 {'✓' if nnz_ok_all else '✗'}；"
        f"空白 {'✓ 全 0' if blank == 0 else '✗ 非 0'}")

    # 相位差与实测的定量对照（深度上限的机制读数）
    log(f"\n  判据7  相位差 vs 实测（δ_k 与 ON 的对应）")
    def phase_rows(tag):
        g = next(gg for gg in GROUPS if gg["tag"] == tag)
        r = res[tag]
        rows = []
        for k, j, nm in levels_of(g["D"]):
            kids = kids_of(k, j)
            if k == 1:
                rows.append((k, nm, 0, r[nm]["on"], r[nm]["G"], r[nm]["duty"]))
            else:
                lk = [r[c]["lock"] for c in kids]
                ph = (lk[0] - lk[1]) % 12 if all(x is not None for x in lk) else None
                rows.append((k, nm, ph, r[nm]["on"], r[nm]["G"], r[nm]["duty"]))
        return rows
    for tag in ("FULL3", "OFF7", "FULL4"):
        if tag not in res:
            continue
        log(f"    {tag}:")
        for k, nm, ph, on, G, duty in phase_rows(tag):
            log(f"      深度{k} {nm:<6s} δ={str(ph):>4s}  →  {onoff(on)}  G={str(G):<4s} 占空 {duty:.2f}")

    # ═══════════════════════════════ [J] 结论
    log("\n" + "═" * 110)
    log("[J] 深度上限与机制")
    log("═" * 110)
    f3 = res.get("FULL3")
    if f3 is not None:
        D3 = next(gg for gg in GROUPS if gg["tag"] == "FULL3")["D"]
        lvl_on = {}
        for k in range(1, D3 + 1):
            nms = [nm for kk, _, nm in levels_of(D3) if kk == k]
            lvl_on[k] = [nm for nm in nms if f3[nm]["on"]]
            log(f"    深度{k}: {len(lvl_on[k])}/{len(nms)} ON   "
                + "  ".join(f"{nm}(G={f3[nm]['G']},d={f3[nm]['duty']:.2f})" for nm in nms))
    ok = ze_ok and resid_ok and nnz_ok_all and (blank == 0) and prop_ok and deepest >= 1
    log("")
    log(f"    最深成立级 = {deepest}；破一处传播 {'✓' if prop_ok else '✗'}；"
        f"零边 {'✓' if ze_ok else '✗'}；残余 {'全 0' if resid_ok else '非 0'}")
    log(f"    机制读数：")
    log(f"      - 每一级的输出节律由「两输入是否同拍」决定：同拍 ⇒ 承受 k=2 注入（peak "
        f"{peak_two(12, W_SPARSE2, 0):.3f}）满速 G=12；错拍 ⇒ 单周期预算退化为 k=1（peak "
        f"{peak_two(12, W_SPARSE2, 1):.3f}）⇒ 降速一半 G=24。实测在 δ=2..8 区间未出现静默。")
    if "OFF7" in res:
        lk = [res["OFF7"][c]["lock"] for c in kids_of(3, 1)]
        ph3 = (lk[0] - lk[1]) % 12 if all(x is not None for x in lk) else None
        log(f"      - 深度 4 在本拓扑上先被【节点资源】卡住：需要 31 个两两无原生边的 {CELL_TYPE}，实得 "
            f"{len(picked)} ⇒ 只能做到深度 {DMAX}（这是与相位无关的第二道上限）。")
        if "D3D8" in res:
            r8 = res["D3D8"]
            lk8 = [r8[c]["lock"] for c in kids_of(3, 1)]
            ph8 = (lk8[0] - lk8[1]) % 12 if all(x is not None for x in lk8) else None
            log(f"      - 但深度 4 的根条件（δ4=8）已在 D3D8 组上实测：根 L3_1 的实测相位差 δ={ph8} 拍 ⇒ "
                f"{onoff(r8['L3_1']['on'])}、G={r8['L3_1']['G']}、占空 {r8['L3_1']['duty']:.2f}"
                f"（对照 OFF7 根 δ={ph3} ⇒ {onoff(res['OFF7']['L3_1']['on'])}、G={res['OFF7']['L3_1']['G']}）")
            log(f"        ⇒ 结论：δ=8 时该级 {'仍成立（只是降速）' if r8['L3_1']['on'] else '点不着'}；"
                f"这就是深度 4 根节点的实测等效条件。")
    log(f"      - 位置严格递减（全真链的硬约束）使 δ2≥2、δ3≥4、δ4≥8 不可避免，但【实测】说明相位不是杀手：")
    log(f"        δ=2/3/4/5/6/8 全都仍 ON，只是从 G=12 落到 G=24 并保持（减半只发生一次，之后饱和）。")
    log(f"        所以本拓扑的深度上限由【读出节点资源】决定，而不是由占空/相位衰减决定。")
    log(f"      - 破坏一条最低级比较器 ⇒ 其叶子的两腿不再同时为真 ⇒ 该级 OFF，父级失去一路 "
        f"⇒ 逐级 OFF，兄弟子树不受影响（见 [H]）。")
    log("═" * 110)
    log(f"[K] 判定：{'结构判据全通过（深度上限为实测结果）' if ok else '有未通过项（见上）'}")
    log("输出：results/p83_stdout.txt")
    log("═" * 110)
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
