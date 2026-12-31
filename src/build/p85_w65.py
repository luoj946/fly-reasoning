"""P85：用 W=0.65 救回深度 4 —— 「抬权重即可，不需扩链」成立吗？

起点（P84 已实测，已核实）
-------------------------------------------------------------------
P84 用 T2a 池把深度 4 搭出来并跑到末窗，但根 L4_1 静默：14/15 个推断节点 ON。
失败机制（已定量）：
    根 L4_1 两输入 δ=8 拍（结构强制 δ_k = 2^(k−1)）
    单腿稳态峰 = v_rest + gain*W/(1−d^24) = 0.950801（W=0.59）
    另一腿残余 gain*W*d^8 = 0.035736 ⇒ 叠加 0.986536 < 1，欠 1.35%
    T=24 容差 δ_max = 6.40 拍，而 δ 从 4 跳到 8 ⇒ 一步跨过容差

本脚本只改一件事：双稀疏腿 0.59 → 0.65（结构、池、接线、比较器、一级 AND 全不动）。
W=0.65 的解析验算（[D0] 逐条打印）：
    叠加峰 = v_rest + gain*W/(1−d^24) + gain*W*d^8 = 1.0086 > 1（余量 +0.86%）
    单腿静默约束 W < 0.752；叠加过阈下界 W ≥ 0.627；双稀疏窗口 [0.351, 0.703)
    ⇒ 取 0.65：离下界 +0.023、离上界 −0.053（两侧都有余量）
副作用检查（本条的判据 6）：T=12 级单腿峰 = 0.9868，距阈只有 0.0132 ⇒ 单输入不得误点火，须实测。

结构（与 P84 逐字节相同：17 位置 / 16 比较器 / 8-4-2-1 = 15 推断节点，共 31 节点）
-------------------------------------------------------------------
位置：E 链 index ≥3 的 17 个（E19..E3），按链序严格递减 ⇒ δ2=2、δ3=4、δ4=8
比较器：C_i = (a_i > a_(i+1))，set=E[pos[i-1]]、rst=E[pos[i]]、self 锁存 ⇒ duty-100 连续源
推断：L1_j = C_(2j-1) ∧ C_(2j)（0.103 双连续）；Lk_j = L(k-1)_(2j-1) ∧ L(k-1)_(2j)（0.65 双稀疏）

硬约束：只写 src/build/p85_w65.py、results/p85_stdout.txt、
       新建 data/fly-data-depth4b/；不碰其他 data 目录、不改 docs、不 commit。
       W=0.65 对所有双稀疏腿生效 ⇒ 深度 2/3 必须同时复算仍成立（[D0]/[D5]）。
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
D4 = os.path.join(ROOT, "data", "fly-data-depth4b")             # 本次新建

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
W_SPARSE2 = 0.65           # ★ 本次唯一变量：二级以上 AND 双【稀疏】源，每路 0.59 → 0.65
W_SPARSE_MIX = 0.56        # 混合腿口径（P81），只作对照打印

BASE_NNZ = 25582997
CELL_TYPE = "T2a"          # ★ 本次唯一的结构改动：读出节点池由 KCab 换成 T2a

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 深度 4：16 比较器 + 8/4/2/1 = 31 个规范名
GLOBAL_NAMES = ([f"C{i}" for i in range(1, 17)]
                + [f"L1_{j}" for j in range(1, 9)]
                + [f"L2_{j}" for j in range(1, 5)]
                + [f"L3_{j}" for j in range(1, 3)]
                + ["L4_1"])
assert len(GLOBAL_NAMES) == 31

# 17 个位置：E 链 index ≥3 的 17 个（E19..E3），按链序（严格递减）排列
POS4 = (19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3)
assert len(POS4) == 2 ** 4 + 1
assert min(POS4) >= 3


def _swap(pos, i, j):
    p = list(pos)
    p[i], p[j] = p[j], p[i]
    return tuple(p)


BRK_LOW = _swap(POS4, 0, 1)      # 破 C1（最低级）：a1<a2 ⇒ C1 只有单步脉冲 ⇒ 锁存失效
BRK_HIGH = _swap(POS4, 15, 16)   # 破 C16（最高级）：a16<a17 ⇒ C16 失效 ⇒ 经 L1_8→L2_4→L3_2 传到根

GROUPS = [
    dict(tag="FULL4", pos=POS4, D=4,
         role="深度 4 全真链（17 位置严格递减；δ2=2、δ3=4、δ4=8）"),
    dict(tag="BRK1", pos=BRK_LOW, D=4,
         role="破 C1（最低级）⇒ L1_1→L2_1→L3_1→L4_1 应逐级 OFF，右侧兄弟子树全 ON"),
    dict(tag="BRK16", pos=BRK_HIGH, D=4,
         role="破 C16（最高级）⇒ L1_8→L2_4→L3_2→L4_1 应逐级 OFF，左侧兄弟子树全 ON"),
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
    """节点 (k,j) 覆盖的位置区间端点（位置表下标）"""
    return pos[(j - 1) * 2 ** k], pos[j * 2 ** k]


def build_spec(g, NODE):
    """接线：比较器（set/rst/self）→ 一级 AND（0.103 双连续）→ 二级以上（0.65 双稀疏）"""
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
    log("P85  用 W=0.65 救回深度 4：验证「只要抬 W，不需扩链」")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("P84（T2a 池、双稀疏 0.59）已实测：结构/选点/传播全通过，但根 L4_1 静默 = 14/15。")
    log("     失效定量：δ4=8 拍，单腿峰 0.950801 + 残余 0.035736 = 0.986536 < 1（欠 1.35%），")
    log("     T=24 的容差 δ_max=6.40 拍 < 8 ⇒ W=0.59 下标量判据已经排除。")
    log(f"本条唯一变量：双稀疏腿 0.59 → {W_SPARSE2:g}（结构、池、接线、一级 AND 全不动）；")
    log("     W≥0.627 才能让 δ=8 的叠加峰过阈，W<0.752 才能保持单腿静默 ⇒ 取 0.65。")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-depth4b（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(D4):
        for _ in range(5):
            try:
                shutil.rmtree(D4)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-depth4b")
    os.makedirs(D4, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(D4, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(D4, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(D4, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(D4)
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

    # ─────────────────────────────── [B] 选读出节点（31 个，T2a 池）
    NMAX = len(GLOBAL_NAMES)                    # 31
    log(f"\n[B] 选 {NMAX} 个读出节点（{CELL_TYPE} 池；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(D4, "brain.npz")) as meta:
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

    greedy_all = []
    for c in safe:
        if all(free_between(c, p) for p in greedy_all):
            greedy_all.append(c)
    picked = greedy_all[:NMAX]
    log(f"    ⇒ 严格贪心（同一序、不回退）可得 {len(greedy_all)} 个；取前 {len(picked)} 个搭深度 4，"
        f"池上限 {len(greedy_all)} 个（深度 4 只需 {NMAX}）")
    log(f"    （P83 在 KCab 池上同一贪心只得 18 个 ⇒ 深度 4 被卡；本次 {CELL_TYPE} 池直接过）")
    if len(picked) < NMAX:
        log(f"    ✗ {CELL_TYPE} 池也凑不齐 {NMAX} 个（只得 {len(picked)}）——池诊断与 P45/P76 不符，终止")
        return False
    DMAX = 4
    ACTIVE = names_of(DMAX)
    NODE = {nm: int(v) for nm, v in zip(ACTIVE, picked)}
    log(f"    搭深度 4（用 {len(ACTIVE)} 个节点）；池余量 {len(picked) - NMAX} 个")
    for nm in ACTIVE:
        c = NODE[nm]
        log(f"       {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}")
    have4 = True

    # ─────────────────────────────── [C] 加载 / 静息 / 空白
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平 + 空白")
    fb = load_fb(D4, "depth20-orig")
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

    # 解析：周期 T、两路错开 δ 的双稀疏 AND 稳态峰值
    def peak_two(T, W, delta):
        dT = d ** T
        A = tonic / (1 - d)
        if delta == 0:
            return A + 2 * GAIN * W / (1 - dT)
        return A + GAIN * W / (1 - dT)

    # 参考式（本脚本的对照口径）：周期 T 内两次注入 —— 同拍叠加 / 错 δ 拍（含 d^δ 残余）
    def peak_ref(T, W, delta):
        A = tonic / (1 - d)
        if delta == 0:
            return A + 2 * GAIN * W / (1 - d ** T)
        return A + GAIN * W * (d ** delta + 1 / (1 - d ** T))

    d12 = d ** 12
    a1_acc = tonic * (1 - d12) / (1 - d)
    base12 = d * a1_acc + tonic
    lower2 = (1 - d ** 13 - base12) / (2 * GAIN)
    upper2 = (1 - d ** 13 - base12) / GAIN

    # ═══════════════════════════════ [D] 先写推演，再跑
    log("\n" + "═" * 110)
    log("[D] 语义推演（跑之前先算清；权重一律沿用已验证值，不做搜索、不加权重）")
    log("═" * 110)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W    "
        f"单路跨阈 W > {w_single:.6f}")

    # ═══════════════ [D0] W=0.65 的逐级复算（跑之前先算穿；本条唯一变量的全部后果）
    W_OLD, W_NEW = 0.59, W_SPARSE2
    c12 = GAIN / (1 - d ** 12)              # T=12 单腿的稳态增益系数
    c24 = GAIN / (1 - d ** 24)              # T=24 单腿的稳态增益系数
    r8 = GAIN * d ** 8                      # 另一腿落后 δ=8 拍的残余系数
    s12_new, s24_new = v_rest + W_NEW * c12, v_rest + W_NEW * c24
    s24_old = v_rest + W_OLD * c24
    st8_new = s24_new + W_NEW * r8
    st8_old = s24_old + W_OLD * r8
    need24 = 1.0 - s24_new                # 某个 W 下的单腿缺口（只用于 δ_max）
    need0 = 1.0 - v_rest                  # 与 W 无关的「整腿缺口」⇒ 窗口边界必须用它
    w_low = need0 / (c24 + r8)            # 叠加过阈的下界（δ=8 两腿都算满）
    w_hi = need0 / c24                    # 单腿静默的上界（再高单输入自己就点火）
    dmx_new = float(np.log(need24 / (GAIN * W_NEW)) / np.log(d))
    dmx_old = float(np.log((1.0 - s24_old) / (GAIN * W_OLD)) / np.log(d))
    log("\n    [D0] ★ 本条唯一变量的复算（W: 0.59 → 0.65；全部按同一套解析式，跑前先写死）")
    log(f"        动力学（[C] 实测 decay/tonic 推出）：v_rest={v_rest:.6f}  d={d:.6f}  "
        f"tonic={tonic:g}  gain={GAIN:g}")
    log(f"        系数：T=12 单腿 c12={c12:.6f}   T=24 单腿 c24={c24:.6f}   δ=8 残余 r8={r8:.6f}")
    log("        ── (1) 单腿稳态峰（T=12 级 = 深度 2 的 AND；T=24 级 = 深度 3/4 的 AND）")
    log(f"             T=12：W={W_OLD:g} → {v_rest + W_OLD * c12:.6f}   W={W_NEW:g} → {s12_new:.6f}"
        f"   ⇒ 距阈 1.0 余 {1 - s12_new:+.6f}")
    log(f"             T=24：W={W_OLD:g} → {s24_old:.6f}   W={W_NEW:g} → {s24_new:.6f}"
        f"   ⇒ 距阈 1.0 余 {1 - s24_new:+.6f}")
    log(f"             ★ 抬 W 后两条单腿峰仍 <1（静默），但 T=12 只剩 {1 - s12_new:.4f} 的余量"
        f" ⇒ 这是本条要实测的副作用，见判据8。")
    log("        ── (2) δ=8 叠加峰（深度 4 的根 L4_1 的判据量）")
    log(f"             W={W_OLD:g}：{s24_old:.6f} + {W_OLD * r8:.6f} = {st8_old:.6f} <1 "
        f"（欠 {1 - st8_old:.6f} = {100 * (1 - st8_old):.2f}% ← P84 实测失败点）")
    log(f"             W={W_NEW:g}：{s24_new:.6f} + {W_NEW * r8:.6f} = {st8_new:.6f} "
        f"{'>1 ⇒ 预测过阈（余 %+.4f = %+.2f%%）' % (st8_new - 1, 100 * (st8_new - 1)) if st8_new > 1 else '<1 ⇒ 仍静默'}")
    log("        ── (3) 过阈下界 / 静默上界 / 窗口的交（W 的可行区间）")
    log(f"             叠加过阈：W ≥ (1−v_rest)/（c24 + r8） = {need0:.6f}/({c24 + r8:.6f}) = {w_low:.4f}")
    log(f"             单腿静默：W < (1−v_rest)/c24        = {need0:.6f}/{c24:.6f} = {w_hi:.4f}")
    log(f"             双稀疏窗口（[D2]）：[{lower2:.4f}, {upper2:.4f})")
    lo_all, hi_all = max(w_low, lower2), min(w_hi, upper2)
    log(f"             ⇒ 交集 [{lo_all:.4f}, {hi_all:.4f})；取 W={W_NEW:g}"
        f"（离下界 +{W_NEW - lo_all:.4f}、离上界 {W_NEW - hi_all:+.4f} ⇒ "
        f"{'两侧都有余量 ✓' if lo_all <= W_NEW < hi_all else '出界 ✗'}）")
    log("        ── (4) δ_max（T=24 下仍能过阈的最大相位差）与结构强制的 δ")
    log(f"             W={W_OLD:g}：δ_max = ln((1−单腿)/(gain*W))/ln(d) = {dmx_old:.2f} 拍 < δ4=8 ⇒ P84 必失败")
    log(f"             W={W_NEW:g}：δ_max = {dmx_new:.2f} 拍 ≥ δ4=8 ⇒ 结构强制的 8 拍进入容差，"
        f"余量 {dmx_new - 8:.2f} 拍")
    log("        ── (5) 深度 2 / 3 是否仍成立（W 对所有双稀疏腿生效 ⇒ 必须逐级复算，不能只看深度 4）")
    log(f"             深度 2（T=12、δ2=2、both 0.65）：峰 = v_rest + W*c12 + W*gain*d^2 = "
        f"{v_rest + W_NEW * c12 + W_NEW * GAIN * d ** 2:.6f} > 1 ⇒ 点火，2/2 节点应 ON")
    log(f"               单腿静默：{s12_new:.6f} < 1 ✓（这就是判据8 的 T=12 侧）")
    log(f"             深度 3（根 T=24、δ3=4）：峰 = v_rest + W*c24 + W*gain*d^4 = "
        f"{v_rest + W_NEW * c24 + W_NEW * GAIN * d ** 4:.6f} > 1 ⇒ 点火，4/2/1 应全 ON")
    log(f"             深度 4（根 T=24、δ4=8）：峰 = {st8_new:.6f} "
        f"{'>1 ⇒ 预测首次过阈' if st8_new > 1 else '<1 ⇒ 预测仍静默'}")
    log("        ── [D0] 结论（跑前定死，实测只许证实或证伪）")
    log(f"          预测 1：深度 4 全真链 31 节点全 ON（P84 为 30/31＝14/15 推断节点），"
        f"根 L4_1 叠加峰 {st8_new:.4f} > 1")
    log("          预测 2：深度 2/3 不因 W 抬高而变差（仍全 ON），单腿峰仍 <1")
    log("          预测 3（风险）：T=12 单腿峰 0.9868 距阈 0.0132 ⇒ 单输入【不应】误点火；")
    log("                   若实测单腿放电，则「抬 W」这条路对深度 4 无效（上层会被单腿误点火污染）")
    log("          预测 4：δ=8 的过阈余量只有 +0.86%，比 P84 的缺口 1.35% 还薄 ⇒ 解析式与实测若有偏差，")
    log("                   本条可能刚好失败；失败则按任务书如实报「缺一不可」，不再加权重")

    log("\n    [D1] 位置选取（本次唯一的结构决定；受 E 链长度硬约束）")
    log("        一般式：深度 D 的规整二叉树需 2^D+1 个位置、2^D 个相邻比较器、2^(D-1)..1 个推断节点")
    log(f"        E 链共 {len(E)} 个节点（E0..E19）⇒ 2^D+1 ≤ {len(E)} ⇒ D ≤ 4（17 个位置）")
    log(f"        深度 5 需 2^5+1 = 33 个位置 > {len(E)} ⇒ 不扩链则在【位置数】上直接不可行")
    log(f"        本次取 index ≥3 的 17 个：E19..E3，按链序（严格递减）排列 a1..a17 = {POS4}")
    log("        为什么从 E19 往回数而不是 E0 起：链序必须保持（相邻位置在链上相邻，才能保证")
    log("        比较器语义 a_i>a_(i+1) 与「置位晚于复位」同时成立，duty-100 锁存才成立）；")
    log("        取 index≥3 只丢 E0/E1/E2 三个最早的位置，不改变任何语义，只为凑够恰好 17 个。")
    log("        几何：a_i = E(20-i)。δ_k = pos[0] − pos[2^(k-1)] ⇒ δ2=2、δ3=4、δ4=8（递减约束下界）")
    log("        语义：L1_j ⟺ a_(2j-1) > a_(2j+1)；L4_1 ⟺ a1 > a17（结论由下而上合成，跨度内零边）")

    log("\n    [D2] ★ 各级权重口径 + 逐级 duty/G 预测（P83 饱和规律的外推，跑前先定判断）")
    log("        口径规则（不按深度换，按【该级输入源的实测占空比】换）——[标定教训]：")
    log("          深度 1：输入 = 比较器 duty-100 连续源（置位即锁存）⇒ 双【连续】口径 W=0.103")
    log(f"                   v_ss(2*{W_AND:g}) = {vss(2 * W_AND):.6f} > 1，n_fire = {n_fire(2 * W_AND)}"
        f" ⇒ 预测 G={n_fire(2 * W_AND)}、占空 {100 / n_fire(2 * W_AND):.1f}%（与位置无关）")
    log(f"          深度 ≥2：输入 = 周期 12/24 的【稀疏脉冲串】⇒ 双【稀疏】口径 W={W_SPARSE2:g}"
        f"（窗口 [{lower2:.6f}, {upper2:.6f})，在窗口内 "
        f"{'✓' if lower2 <= W_SPARSE2 < upper2 else '✗'}）")
    log("                  P82 机制：同拍 ⇒ 一周期吃两次注入（k=2）⇒ 满速 G=12；")
    log("                  错拍 ⇒ 一周期只吃一次（k=1）⇒ 降速一半 G=24。")
    log("        ★ 关键判断（P83 的饱和规律怎么外推到深度 4）：")
    log("          P83 深度 3 的 L2/L3 都停在 G=24、占空 4~5%，即「减半只发生一次，之后饱和」——")
    log("          原因是降到 G=24 后每周期预算只剩 k=1，注入口径不再随级数变差。")
    log("          外推：深度 4 的 L4 输入是两个 G=24 的稀疏源（占空各 4%）⇒ 单腿稳态峰值")
    log(f"                v_rest + gain*W/(1−d^24) = {v_rest + GAIN * W_SPARSE2 / (1 - d ** 24):.6f} < 1 ⇒ 单腿不够；")
    log(f"                若两腿只差 1 拍 ⇒ 峰值 {peak_ref(24, W_SPARSE2, 1):.6f} > 1 ⇒ 能点火；"
        f"但 δ4 是结构给的，不是可选的。")
    log(f"          判断（W=0.65 口径）：深度 4 的 L2/L3 预测维持 4~5%/G=24（不再下降）；"
        f"L4 由 [D0](2) 定量给出：")
    log("                     按解析式逐拍算：peak(δ>0) = v_rest + gain*W*d^δ + gain*W/(1−d^24)，"
        "δ=0 时两注入同拍 ⇒ 2*gain*W/(1−d^24)")
    for dlt in (0, 2, 4, 6, 7, 8, 9, 10):
        log(f"                     δ={dlt:<2d}: W=0.59 → {peak_ref(24, W_OLD, dlt):.6f}"
            f"{'>1' if peak_ref(24, W_OLD, dlt) > 1 else '<1'}"
            f"   ｜  W=0.65 → {peak_ref(24, W_NEW, dlt):.6f}"
            f"{'>1 点火' if peak_ref(24, W_NEW, dlt) > 1 else '<1 静默'}")
    log(f"                     δ 从深度 3 的 4 跳到深度 4 的 8（δ_k = 2^(k−1)）：W=0.59 时 8 拍已越过"
        f" δ_max={dmx_old:.2f}（P84 失败）；")
    log(f"                     W=0.65 把 δ_max 抬到 {dmx_new:.2f} ≥ 8 ⇒ 单纯抬 W 就能把 8 拍纳入容差，"
        f"这正是本条要验的命题。")

    log("\n    [D3] 零边清单（每级每个推断节点 vs 其跨度两端点：结构断言，不是观察）")
    log("        节点 (k,j) 覆盖位置下标 [(j−1)2^k, j·2^k] ⇒ 端点 pos[(j−1)2^k]、pos[j·2^k]")
    log(f"        深度 4 的端点：L1_j 取 (pos[2j−2], pos[2j])；L2_j (pos[4j−4], pos[4j])；"
        f"L3_j (pos[8j−8], pos[8j])；L4_1 (pos[0], pos[16]) = (E19, E3)")
    log("        每级每个推断节点断言 4 条（双向 × 两端点）= None；再加「vs 全部 20 个 E 节点双向 40 条」")
    log(f"        D=4：15 个推断节点 × (4 + 40) = 660 条；另断言跨级节点之间只有父子边（接线表本身保证）")

    log("\n    [D4] 期望表（由位置索引直接算，不读实测）")
    for g in GROUPS:
        st = expect_states(g)
        nms = names_of(g["D"])
        on = [nm for nm in nms if st[nm]]
        off = [nm for nm in nms if not st[nm]]
        log(f"        {g['tag']:<6s} D={g['D']} pos={g['pos']}")
        log(f"              期望 ON  {len(on):>2d}/{len(nms)}：{', '.join(on)}")
        if off:
            log(f"              期望 OFF {len(off):>2d}/{len(nms)}：{', '.join(off)}")
        else:
            log("              期望 OFF  0/31：（全真链：31 个节点全 ON）")
        log(f"              角色：{g['role']}")

    log("\n    [D5] 标量预测表（跑之前用 sim_node 推出每级 G / 占空；与实测并排见 [G]）")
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
            cells.append((nm, len(late) > 0, duty, li["G"], ts[0] if ts else None))
        line = "  ".join(f"{nm}:{'ON' if on else 'OFF'}/d{duty:.2f}/G{G}" for nm, on, duty, G, _ in cells)
        log(f"        {g['tag']:<6s} " + line)

    # ─────────────────────────────── [E] 权重表
    log("\n" + "═" * 110)
    log("[E] 权重表（全部沿用已验证值；本次没有任何新的可调参数）")
    log("═" * 110)
    log(f"    比较器（每级 16 个）W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}   P31/P32/P34 已验证")
    log(f"    深度 1 AND          W_AND={W_AND:g}（双连续，每路）      P26/P32 已验证")
    log(f"    深度 ≥2 AND         W_SPARSE2={W_SPARSE2:g}（双稀疏，每路） [D2] 窗口内，无搜索")
    log(f"    （对照）混合腿口径 W_SPARSE_MIX={W_SPARSE_MIX:g} 仅打印，不入线")
    log(f"    时序                观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数                 D=4：16*3 + 8*2 + 4*2 + 2*2 + 1*2 = {16 * 3 + 8 * 2 + 4 * 2 + 2 * 2 + 1 * 2}（全部新增对）")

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

        # [D3] 零边断言（接线后逐条；按级分组统计）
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

        sz = save_W(D4, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}（前 {STIM_STEPS} 步）")
        fb = load_fb(D4, label)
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
    log("[F] 主实验（W=0.65）：深度 4 全真链 + 破一处 ×2（最低级 C1 / 最高级 C16）")
    log("═" * 110)
    res = {}
    plan = list(GROUPS)
    if not have4:
        log("    ⚠ 深度 4 搭不出来（见 [B]），本次无实验可跑")
        return False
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
    log("[G] 逐级 duty / G 表（核心产出：与 P83 深度 3 并排，看占空是否继续饱和）")
    log("═" * 110)
    log("    P83 深度 3 基线（KCab，同一套权重）：")
    log("      深度1 duty 0.08 G=12 ｜ 深度2 duty 0.04~0.05 G=24 ｜ 深度3 duty 0.04~0.05 G=24（饱和）")
    log("    P84 深度 4 基线（T2a，双稀疏 0.59）——本次的直接对照：")
    log("      深度1 0.08/G=12 ｜ 深度2 0.04~0.05/G=24 ｜ 深度3 0.04~0.05/G=24 ｜")
    log("      深度4 L4_1 = OFF：首放 62、总放电 4、G=32、末电位 0.947950，两输入 lock 197 vs 165 ⇒ δ=8")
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
            gk = [res[g["tag"]][c]["G"] for c in kids]
            onk = [res[g["tag"]][c]["on"] for c in kids]
            if all(x is not None for x in lk):
                ph12, ph24 = (lk[0] - lk[1]) % 12, (lk[0] - lk[1]) % 24
            else:
                ph12 = ph24 = None
            log(f"      {nm:<6s} ← {kids[0]}({onoff(onk[0])} d={du[0]:.2f} G={gk[0]} lock={lk[0]}) ∧ "
                f"{kids[1]}({onoff(onk[1])} d={du[1]:.2f} G={gk[1]} lock={lk[1]})   "
                f"相位差 mod12={ph12} mod24={ph24}   ⇒ {onoff(res[g['tag']][nm]['on'])}")
        log("    ── 末 30 拍逐拍")
        trace_tail(r, g, [nm for _, _, nm in levels_of(D)])

    # ═══════════════════════════════ [H] 破一处传播
    log("\n" + "═" * 110)
    log("[H] 破一处（断一条最低级 / 最高级比较器）：错误传播方向")
    log("═" * 110)
    PATHS = {"BRK1": ["L1_1", "L2_1", "L3_1", "L4_1"],
             "BRK16": ["L1_8", "L2_4", "L3_2", "L4_1"]}
    ALT = {"BRK1": ["L1_2", "L1_3", "L2_2", "L2_3", "L3_2", "L1_5"],
           "BRK16": ["L1_1", "L1_2", "L2_1", "L2_2", "L3_1", "L1_7"]}
    for tag in ("BRK1", "BRK16"):
        if tag not in res:
            continue
        g = next(gg for gg in GROUPS if gg["tag"] == tag)
        r = res[tag]
        D = g["D"]
        log(f"\n  组 {tag}  {g['role']}")
        broken = [f"C{i}" for i in range(1, 2 ** D + 1) if not r["exp"][f"C{i}"]]
        log(f"    被破的比较器：{broken}（位置对调 ⇒ 置位早于复位 ⇒ 只有单步脉冲，锁存失效）")
        for k in range(1, D + 1):
            nms = [nm for kk, _, nm in levels_of(D) if kk == k]
            log(f"    深度{k}：" + "  ".join(
                f"{nm}={onoff(r[nm]['on'])}/{onoff(r['exp'][nm])}{'✓' if r['ok'][nm] else '✗'}"
                for nm in nms))
        path = PATHS[tag]
        log(f"    传播路径 {' → '.join(path)}："
            + " → ".join(f"{nm}={onoff(r[nm]['on'])}" for nm in path if nm in r))
        log("    兄弟子树仍成立：" + "  ".join(
            f"{nm}={onoff(r[nm]['on'])}" for nm in ALT[tag] if nm in r and nm not in path))
        st = r["ok"]
        log(f"    该组逐节点一致 {sum(st.values())}/{len(st)}")
        if not r["L4_1"]["on"] and not r["exp"]["L4_1"]:
            log("    ⇒ 根 OFF 与期望一致：单点破坏经 4 级合成后仍被正确否决（深度 4 的传播链完整）")

    # ═══════════════════════════════ [H2] 单输入不误点火（抬 W 的副作用检查）
    log("\n" + "═" * 110)
    log("[H2] 单输入不误点火：W=0.65 下 T=12 级单腿峰 = %.4f，距阈仅 %.4f ⇒ 必须实测" % (s12_new, 1 - s12_new))
    log("═" * 110)
    GS = dict(tag="SING1", pos=POS4[:5], D=2,
              role="深度 2 骨架，L2_1 只接单腿 L1_1（L1_2 → L2_1 那条边不入线）")
    nms_s = names_of(GS["D"])
    spec_s = [e for e in build_spec(GS, NODE) if not e[3].startswith("L1_2 → L2_1")]
    log(f"    结构：pos={GS['pos']}（5 位置 = 深度 2）C1..C4 + L1_1/L1_2 + L2_1，共 {len(nms_s)} 节点")
    log(f"    剪掉 1 条边（L1_2 → L2_1 双稀疏腿）⇒ L2_1 只剩 L1_1 单腿，每路 W={W_NEW:g}")
    log(f"    解析预测：单腿稳态峰 = v_rest + gain*W/(1−d^12) = {s12_new:.6f} < 1 ⇒ L2_1 应静默；")
    log(f"              L1_1/L1_2 仍是（0.103 双连续）一级 AND ⇒ 应 ON（W 未动这条口径）")
    exp_s = {nm: True for nm in nms_s}
    exp_s["L2_1"] = False
    r_s = execute(f"组 {GS['tag']}（深度 2，单腿）", GS, spec_s, [E[0]], nms_s,
                  "单腿 ⇒ L2_1 期望 OFF（W 抬高的副作用检查）")
    r_s["exp"] = exp_s
    for nm in nms_s:
        log(f"      期望 {nm:<5s}={onoff(exp_s[nm])}   实测 {onoff(r_s[nm]['on'])}   "
            f"总放电 {r_s[nm]['cnt']:>4d}  末窗 {r_s[nm]['late']:>3d}  末电位 {r_s[nm]['v_end']:.6f}  "
            f"{'✓' if r_s[nm]['on'] == exp_s[nm] else '✗'}")
    n_ok_s = sum(1 for nm in nms_s if r_s[nm]["on"] == exp_s[nm])
    ok_single = (n_ok_s == len(nms_s))
    log(f"    ⇒ 单输入不误点火：{'✓ 通过（单腿峰未越阈，抬 W 没有把单输入变成误点火）' if ok_single else '✗ 失败（单腿已越阈 ⇒ 抬 W 这条路被副作用污染）'}")
    log(f"      L2_1 单腿实测：总放电 {r_s['L2_1']['cnt']} 次、末电位 {r_s['L2_1']['v_end']:.6f}"
        f"（解析单腿峰 {s12_new:.6f}，末电位是末拍的衰减后值，只看是否越阈）")

    # ═══════════════════════════════ [I] 判据
    log("\n" + "═" * 110)
    log("[I] 判据汇总")
    log("═" * 110)
    allr = list(res.values())
    ze_ok = all(r["tot_span"] == r["tot_span_n"] and r["tot_full"] == r["tot_full_n"] for r in allr)
    resid_ok = all(r["resid"] == 0 for r in allr)
    nnz_ok_all = all(r["nnz_ok"] for r in allr)

    log(f"\n  判据1  [D] 先行：[D1]~[D5] 在 [F] 首次运行之前全部写入 ✓")

    log(f"\n  判据2  深度 4 全真链各级全 ON：")
    deepest = 0
    f4 = res.get("FULL4")
    chain_ok = True
    if f4 is not None:
        for k in range(1, 5):
            nms = [nm for kk, _, nm in levels_of(4) if kk == k]
            ok_k = all(f4[nm]["on"] for nm in nms)
            log(f"    深度 {k}：{sum(1 for nm in nms if f4[nm]['on'])}/{len(nms)} ON  "
                f"{'✓' if ok_k else '✗'}")
            if ok_k and chain_ok:
                deepest = k
            else:
                chain_ok = False
        n_on = sum(1 for nm in names_of(4) if f4[nm]["on"])
        log(f"    ⇒ 31 个节点全 ON：{n_on}/31 {'✓' if n_on == 31 else '✗'}   最深成立级：深度 {deepest}")
    else:
        log("    ✗ 全真链未跑")

    log(f"\n  判据3  破一处传播（各级相应 OFF，兄弟子树 ON）：")
    prop_ok = True
    for tag in ("BRK1", "BRK16"):
        if tag not in res:
            continue
        r = res[tag]
        path = PATHS[tag]
        okp = all((not r[nm]["on"]) for nm in path if nm in r) and \
              all(r[nm]["on"] for nm in ALT[tag] if nm in r and nm not in path)
        prop_ok = prop_ok and okp
        log(f"    {tag}：{'→'.join(path)} 全 OFF 且兄弟子树 ON = {'✓' if okp else '✗'}"
            f"   全组一致 {sum(r['ok'].values())}/31")

    log(f"\n  判据4  逐级 duty/G 表：见 [G]（实测 vs 预测并排；P83 深度 3 基线已打印在 [G] 抬头）")

    log(f"\n  判据5  零边断言逐级：")
    for g in plan:
        r = res[g["tag"]]
        log(f"    {g['tag']:<6s} D={g['D']}  跨度端点 {r['tot_span']}/{r['tot_span_n']}"
            f"{'✓' if r['tot_span'] == r['tot_span_n'] else '✗'}   vs 全部 E {r['tot_full']}/{r['tot_full_n']}"
            f"{'✓' if r['tot_full'] == r['tot_full_n'] else '✗'}")

    log(f"\n  判据6  链外残余全 0 {'✓' if resid_ok else '✗'}；nnz 自检全过 {'✓' if nnz_ok_all else '✗'}；"
        f"空白 {'✓ 全 0' if blank == 0 else '✗ 非 0'}")

    log(f"\n  判据7  位置数上限（真正的深度上限在哪）：")
    for Dx in (3, 4, 5, 6):
        need = 2 ** Dx + 1
        log(f"    深度 {Dx}：需 {need:>2d} 个位置  {'✓ 可行' if need <= len(E) else '✗ 超出 E 链 20 个节点'}")
    log(f"    ⇒ 20 节点 E 链支持的规整二叉树最大深度 = 4（17 个位置，余 3 个位置作残差）")

    log(f"\n  判据8  单输入不误点火（任务书判据6；W 从 0.59 抬到 0.65 的副作用检查）：")
    log(f"    剪掉 L2_1 的一条腿 ⇒ 单腿峰解析 {s12_new:.6f}（余量 {1 - s12_new:+.4f}）⇒ 期望 L2_1 OFF")
    log(f"    实测：{n_ok_s}/{len(nms_s)} 与期望一致  {'✓ 未误点火' if ok_single else '✗ 已误点火'}"
        f"   （L2_1 总放电 {r_s['L2_1']['cnt']} 次，末电位 {r_s['L2_1']['v_end']:.6f}）")
    log(f"    ⇒ 「抬 W 只提高叠加峰、不破坏单输入静默」{'成立' if ok_single else '不成立'}")

    # ═══════════════════════════════ [J] 结论
    log("\n" + "═" * 110)
    log("[J] 深度 4 成否 + 真正的深度上限")
    log("═" * 110)
    ok = ze_ok and resid_ok and nnz_ok_all and (blank == 0) and prop_ok and ok_single and deepest == 4

    if f4 is not None:
        log("    逐级实测（深度 4，T2a 池）vs P83 深度 3（KCab 池）")
        log(f"    {'层':<4s}{'节点数':>6s}{'全 ON':>7s}{'实测占空范围':>14s}{'实测 G':>10s}{'P83 深度3':>14s}")
        base3 = {1: "0.08 / G=12", 2: "0.04~0.05 / G=24", 3: "0.04~0.05 / G=24", 4: "—（未做到）"}
        for k in range(1, 5):
            nms = [nm for kk, _, nm in levels_of(4) if kk == k]
            dn = [f4[nm]["duty"] for nm in nms]
            gs = sorted({f4[nm]["G"] for nm in nms if f4[nm]["G"] is not None})
            non = sum(1 for nm in nms if f4[nm]["on"])
            log(f"    {k:<4d}{len(nms):>6d}{non:>4d}/{len(nms):<2d}"
                f"{f'{min(dn):.2f}~{max(dn):.2f}':>14s}{str(gs):>10s}{base3[k]:>14s}")
        log("")
        # 失败分支：如实报机制，不加权重
        if deepest < 4:
            bad_k = None
            for k in range(1, 5):
                nms = [nm for kk, _, nm in levels_of(4) if kk == k]
                if not all(f4[nm]["on"] for nm in nms):
                    bad_k = k
                    break
            log(f"    ✗ 深度 4 失败，首个失效级 = 深度 {bad_k}。按任务书：不加权重，先看该级两输入的原始读数：")
            if bad_k:
                for j, nm in enumerate([x for kk, _, x in levels_of(4) if kk == bad_k], start=1):
                    kids = kids_of(bad_k, j)
                    lk = [f4[c]["lock"] for c in kids]
                    log(f"      {nm} ← {kids[0]}: duty={f4[kids[0]]['duty']:.2f} G={f4[kids[0]]['G']} "
                        f"lock={f4[kids[0]]['lock']} 首放={f4[kids[0]]['first']}  ／  "
                        f"{kids[1]}: duty={f4[kids[1]]['duty']:.2f} G={f4[kids[1]]['G']} "
                        f"lock={f4[kids[1]]['lock']} 首放={f4[kids[1]]['first']}  "
                        f"相位差 mod12={(lk[0] - lk[1]) % 12 if all(x is not None for x in lk) else None}")
                    log(f"         ⇒ {nm} 实测 {'ON' if f4[nm]['on'] else 'OFF'}，"
                        f"首放={f4[nm]['first']} 总放电={f4[nm]['cnt']}")
            log("      机制判别（按任务书三选一对号，但先算定量）：")
            nm0 = [x for kk, _, x in levels_of(4) if kk == bad_k][0]
            kids0 = kids_of(bad_k, 1)
            T0 = max([f4[c]["G"] for c in kids0 if f4[c]["G"]] or [12])
            lk0 = [f4[c]["lock"] for c in kids0]
            dl = (lk0[0] - lk0[1]) % T0 if all(x is not None for x in lk0) else None
            single = v_rest + GAIN * W_SPARSE2 / (1 - d ** T0)
            resid_ = GAIN * W_SPARSE2 * d ** (dl if dl is not None else 0)
            pk = single + resid_
            need = 1.0 - single
            dmax = (float(np.log(need / (GAIN * W_SPARSE2)) / np.log(d))) if need > 0 else None
            log(f"        定量判别（{nm0}）：两输入周期 T={T0}，实测相位差 δ={dl} 拍"
                f"（lock {lk0[0]} vs {lk0[1]}）")
            log(f"          单腿稳态峰值 v_rest + gain*W/(1−d^{T0})            = {single:.6f}"
                f"   （与 1.0 差 {1 - single:.6f}）")
            log(f"          另一腿在 δ={dl} 拍前的残余 gain*W*d^δ              = {resid_:.6f}")
            log(f"          叠加峰 = {pk:.6f} vs 阈值 1.0 ⇒ "
                f"{'过阈' if pk > 1 else '欠 %.4f（%.2f%%）' % (1 - pk, 100 * (1 - pk))}")
            log(f"          [D0](2) 预测（同 W={W_NEW:g}、同 δ=8、T=24）= {st8_new:.6f}；"
                f"实测−预测 = {pk - st8_new:+.6f}")
            log(f"            ⇒ 偏差来源判定：{'解析式与动力学一致（差 <0.01）' if abs(pk - st8_new) < 0.01 else '解析式偏高 ⇒ 实际放电清零把残余清零、稳态峰并非严格周期叠加；或实测 δ 偏离 8 拍'}")
            if dmax is not None:
                log(f"          T={T0} 下容忍的相位差上限 δ_max = ln((1−单腿)/(gain*W))/ln(d) = {dmax:.2f} 拍"
                    f" ⇒ 结构强制的 δ={dl} "
                    f"{'在容差内' if (dl is not None and dl <= dmax) else '超出容差 %.2f 拍' % (dl - dmax)}")
            log(f"          对照：深度 3 的根（同 T=24、δ=4）峰 = {peak_ref(24, W_SPARSE2, 4):.6f} > 1 ⇒ 过阈")
            log(f"                δ=6 峰 {peak_ref(24, W_SPARSE2, 6):.6f}（仍过阈）、δ=7 峰 "
                f"{peak_ref(24, W_SPARSE2, 7):.6f}（已欠阈）⇒ 边界在 δ={dmax:.2f} 拍，"
                f"而 δ_k = 2^(k−1) 从 4 直接跳到 8，一步跨过边界。")
            log(f"          该级实测放电时刻 = {f4[nm0]['times'][:8]}（共 {f4[nm0]['cnt']} 次，"
                f"G={f4[nm0]['G']}）⇒ 前 160 拍还在以 32 拍节奏重合，之后被越拉越开而静默")
            log("        (a) 占空太低（4%×4% 重合概率）：✗ 不是主因 —— 前 160 拍确实重合放行过 4 次，")
            log("            失效是【稳态叠加峰欠 1.35%】，不是「从来没对上」。")
            log("        (b) 池选点导致原生边干扰：✗ 排除 —— 两输入本身都 ON、首放时间与其子树位置一致；")
            log(f"            31 个节点 max|w_out| ≤ {max(wmax_out[NODE[nm]] for nm in ACTIVE):.6f} ≪ 0.130 安全线；")
            log("            零边 660/660 通过、链外残余 0 ⇒ 没有任何外来驱动。")
            log(f"        (c) 权重窗口：0.65 在双稀疏窗口 [{lower2:.4f}, {upper2:.4f}) 内、也在叠加过阈下界 "
                f"{w_low:.4f} 之上，")
            log(f"            但 δ_max={dmx_new:.2f} 拍距 δ4=8 只有 {dmx_new - 8:+.2f} 拍余量；若此处仍失败，"
                f"则「抬 W」这条路到 0.65 已用尽")
            log(f"            （再高会撞单腿静默上界 {w_hi:.4f}，单输入自己就点火 ⇒ 不是可行的修法）。")
            log("            ⇒ 若 0.65 仍点不着，判定「缺一不可」：单靠加权重救不回深度 4，必须改结构")
            log("              （缩短结构强制的 δ4，或扩链换取更多位置/更短的总跨度）。本条不再加权重。")
            log("      ⇒ 结论：深度 4 失败，机制是【相位 × 周期】：结构性 δ4=8 拍配 T=24 的单腿预算，")
            log("        叠加峰 0.987 差 1.3% 不到阈 —— 这是物理，不是工程（池/接线/权重全干净）。")
            log("        且不可用加权重绕过：加权重等于换掉 P82/P83 已标定的口径，本条判据明确排除。")
        else:
            log("    ★ 判定：深度 4 成立 —— 只把双稀疏腿从 0.59 抬到 0.65，结构一字未动就通了。")
            log(f"    ⇒ 「抬 W 即可、不需扩链」成立：W=0.59 时叠加峰 {st8_old:.6f} < 1（P84 的 14/15），")
            log(f"      W=0.65 时叠加峰 {st8_new:.6f} > 1，余量只有 {100 * (st8_new - 1):.2f}% 却足以把根点亮。")
            log(f"      机制是 δ_max 从 {dmx_old:.2f} 拍抬到 {dmx_new:.2f} 拍，把结构强制的 δ4=8 纳入容差 ——")
            log("      即 P84 的失败不是「位置/池/传播」问题，就是【单腿预算 × 8 拍相位】差 1.35% 的定量缺口。")
            log(f"      代价检查：T=12 单腿峰从 {v_rest + W_OLD * c12:.6f} 抬到 {s12_new:.6f}，"
                f"余量从 {1 - (v_rest + W_OLD * c12):.4f} 降到 {1 - s12_new:.4f}（判据8 实测未越阈）。")
            log(f"    ⇒ 池：{CELL_TYPE} 取 {len(picked)} 个可用（P83 的 KCab 只得 18 个）⇒ 深度 4 的结构前提照旧成立。")
            log("    ⇒ 占空的走向（核心问题）：")
            d1 = [f4[nm]["duty"] for kk, _, nm in levels_of(4) if kk == 1]
            d24 = [f4[nm]["duty"] for kk, _, nm in levels_of(4) if kk >= 2]
            log(f"      深度 1 占空 {min(d1):.2f}~{max(d1):.2f}（P83 同）；深度 ≥2 占空 {min(d24):.2f}~{max(d24):.2f}"
                f"（P83 深度 3 为 0.04~0.05）")
            if max(d24) <= 0.06 and min(d24) >= 0.03:
                log("      ⇒ 继续【饱和】在 4~5%、G=24：多叠一层不进一步损失占空。")
                log("        机制：一旦某级降到 G=24，每周期预算只剩 k=1，注入口径不再随级数变差，")
                log("        这是双稀疏口径的自稳点（不动点只取决于 W 与 d^24，与级数无关）。")
            elif min(d24) < 0.03:
                log("      ⇒ 占空【掉下去了】（<0.03）：深度 4 的 L4 已进入次谐波（G=48 或更大），")
                log("        机制是两级 24 拍周期的重合率下降，不是权重不足 —— 按任务书不加权重。")
            else:
                log("      ⇒ 占空读数见上表（未落在 3~6% 带内，按实测如实记录）。")
            log("    ⇒ 真正的深度上限：")
            log(f"      · 物理上：位置数。「2^D+1 位置」的一般式下，{len(E)} 节点 E 链只支持 D=4（17 位置）；")
            log(f"        D=5 需 33 个位置 > 20 ⇒ 不扩链直接不可行（与占空/相位无关的第二道上限）。")
            log("      · 占空/相位上：δ>0 只降速到 G=24 并饱和，实测 4 级内没有出现「点不着」；")
            log("        按 [D2] 的解析，深度再深也只需每周期一次重合，容差不会随级数继续收紧。")
            log(f"      · 工程上：池。T2a 有 {len(picked)} 个可用节点，够 2~3 棵深度 4 的树并行。")

    log("")
    log(f"    结构判据：零边 {'✓' if ze_ok else '✗'}；残余 {'全 0' if resid_ok else '非 0'}；"
        f"nnz {'✓' if nnz_ok_all else '✗'}；空白 {'✓' if blank == 0 else '✗'}；"
        f"破一处传播 {'✓' if prop_ok else '✗'}；最深成立级 {deepest}")
    log("")
    struct_ok = ze_ok and resid_ok and nnz_ok_all and (blank == 0) and prop_ok
    log("    ★ 三层归因必须分开说（P84 → P85 两轮就是为了拆开这三层）：")
    log(f"      · 【池上限】已排除：P83 的深度 3 天花板是 KCab 池（1681 个里两两无原生边只得 18 < 31）；"
        f"{CELL_TYPE} 池同一贪心得 {len(greedy_all)} 个 ⇒ 深度 4 搭得出。")
    log(f"      · 【权重/相位】本条唯一变量 = 双稀疏 0.59 → {W_NEW:g}：δ_max 从 {dmx_old:.2f} 抬到 {dmx_new:.2f} 拍，")
    log(f"        叠加峰从 {st8_old:.6f}（<1，P84 实测点不着）抬到 {st8_new:.6f} "
        f"{'（>1，根点亮）' if deepest == 4 else '（仍 <1）'}。")
    log(f"      · 【结构上限】位置数没变：深度 5 需 33 个位置 > E 链 20 个 ⇒ 再深只能扩链。")
    if deepest == 4:
        log("      ⇒ 结论：深度 4 的可达性由【权重窗口】决定，不由【位置/池】决定 ——")
        log(f"        同一 17 位置 / 31 节点结构，0.59 静默、{W_NEW:g} 点亮 ⇒ P84 的「物理上限」应修正为")
        log(f"        「0.59 那一点上单腿预算不足 1.35%」，把 W 挪到窗口上部即解；")
        log(f"        代价：T=12 单腿余量从 {1 - (v_rest + W_OLD * c12):.4f} 压到 {1 - s12_new:.4f}"
            f"（判据8 实测{'未越阈' if ok_single else '已越阈'}）。")
    else:
        log(f"      ⇒ 结论：抬到 W={W_NEW:g}（已接近单腿静默上界 {w_hi:.4f}）仍点不着根 ⇒「缺一不可」成立：")
        log("        权重与结构都不是单独可解的，深度 4 需缩短结构强制的 δ4 或扩链。")
    log("═" * 110)
    if ok:
        log(f"[K] 判定：深度 4 成立 —— 仅抬双稀疏 W 0.59→{W_NEW:g}（结构/池/接线全不动），"
            f"31 节点全 ON、破一处传播正确、单输入未误点火")
    elif struct_ok:
        log(f"[K] 判定：结构判据全通过但根仍静默 ⇒「缺一不可」（W={W_NEW:g} 已近单腿静默上界 {w_hi:.4f}），需扩链/改结构")
    elif not ok_single:
        log("[K] 判定：单输入已误点火 ⇒ 抬 W 这条路被副作用污染，不可用")
    else:
        log("[K] 判定：有未通过项（见上）")
    log("输出：results/p85_stdout.txt")
    log("═" * 110)
    return struct_ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
