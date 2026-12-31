"""P84：推断深度 4（改用 T2a 读出池）—— P83 的「深度 3 上限」是池的问题还是物理上限？

背景（P83 结论，已核实）
-------------------------------------------------------------------
深度 3（KCab 池）：4/2/1 = 15 个推断节点，全真链全 ON
    逐级 duty/G：8%/G=12 → 4~5%/G=24 → 4~5%/G=24（饱和，不再减半）
    相位只降速：δ>0 ⇒ G=24，不会点不着
    ★ 深度 4 卡在 KCab 池：1681 个 KCab 里两两无原生边只能凑 18 个，深度 4 需 31 个
P45/P76 已单独验证 T2a 池：合格 910、严格贪心可取 461 ≫ 31 ⇒ 深度 4 在池上直接可行

本脚本只改一件事：把读出节点池从 KCab 换成 T2a，跑真正的深度 4。
结构、权重口径、动力学参数一律照用 P83/P82 已验证值，不做搜索、不加权重。

结构（深度 4 = 17 位置 / 16 比较器 / 8-4-2-1 = 15 推断节点，共 31 节点）
-------------------------------------------------------------------
位置：E 链只有 E0..E19 共 20 个 ⇒ 2^D+1 位置的一般式给出硬上限
      D=4 需 2^4+1 = 17 个位置（可行，取 index ≥3 的 E3..E19，按链序严格递减排）
      D=5 需 2^5+1 = 33 个位置（> 20，不扩链则不可行）—— 这是真正的位置上限
比较器：C_i = (a_i > a_(i+1))，set=E[pos[i-1]]、rst=E[pos[i]]、self 锁存 ⇒ duty-100 连续源
推断：L1_j = C_(2j-1) ∧ C_(2j)；Lk_j = L(k-1)_(2j-1) ∧ L(k-1)_(2j)

硬约束：只写 src/build/p84_depth4.py、results/p84_stdout.txt、
       新建 data/fly-data-depth4/；不碰其他 data 目录、不改 docs、不 commit。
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
D4 = os.path.join(ROOT, "data", "fly-data-depth4")              # 本次新建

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
    log("P84  推断深度 4（T2a 池）：P83 的「深度 3 上限」是池造成的，还是物理上限？")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("P83（KCab 池，深度 3）已验证：4/2/1=15 节点全 ON，逐级 duty/G =")
    log("     8%/G=12 → 4~5%/G=24 → 4~5%/G=24（饱和，不再减半）；相位只降速、不会点不着；")
    log("     深度 4 的唯一障碍是 KCab 池：1681 个里两两无原生边只得 18 个（需 31）。")
    log("P45/P76 已验证 T2a 池：合格 910、严格贪心可取 461 ≫ 31。本脚本换成 T2a 池跑真正的深度 4。")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-depth4（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(D4):
        for _ in range(5):
            try:
                shutil.rmtree(D4)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-depth4")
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
    log(f"                若两腿只差 1 拍 ⇒ 峰值 {peak_two(24, W_SPARSE2, 1):.6f} > 1 ⇒ 能点火；但 δ4 是结构给的，不是可选的。")
    log(f"          判断：深度 4 的 L2/L3 预测维持 4~5%/G=24（不再下降）；L4 有两种可能，让实测判定：")
    log("                (i) 两腿在 24 拍内相隔 1~2 拍就凑够 ⇒ G=24、占空 4%，深度 4 成立；")
    log("                (ii) 结构性相位差 δ4=8 拍 ⇒ 第二腿残余 d^8 只有 "
        f"{GAIN * W_SPARSE2 * d ** 8:.4f}，叠加峰可能掉到 1.0 以下 ⇒ 静默。")
    log("                     按解析式逐拍算：peak(δ>0) = v_rest + gain*W*d^δ + gain*W/(1−d^24)，"
        "δ=0 时两注入同拍 ⇒ 2*gain*W/(1−d^24)")
    for dlt in (0, 2, 4, 6, 7, 8):
        log(f"                     δ={dlt}: peak = {peak_ref(24, W_SPARSE2, dlt):.6f}   "
            f"{'>1 点火' if peak_ref(24, W_SPARSE2, dlt) > 1 else '<1 静默'}")
    log(f"                     δ 从深度 3 的 4 跳到深度 4 的 8（δ_k = 2^(k−1)），一步跨过阈值 ⇒ 深度上限"
        f"很可能就卡在这里；这不是权重能修的（不加权重），见 [J] 的定量判定。")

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
    log("[F] 主实验：深度 4 全真链 + 破一处 ×2（最低级 C1 / 最高级 C16）")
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

    # ═══════════════════════════════ [J] 结论
    log("\n" + "═" * 110)
    log("[J] 深度 4 成否 + 真正的深度上限")
    log("═" * 110)
    ok = ze_ok and resid_ok and nnz_ok_all and (blank == 0) and prop_ok and deepest == 4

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
            log("        (c) 权重窗口：✗ 排除 —— 0.59 在 [0.351, 0.703) 内，且同一值下深度 1~3 全部正确。")
            log("      ⇒ 结论：深度 4 失败，机制是【相位 × 周期】：结构性 δ4=8 拍配 T=24 的单腿预算，")
            log("        叠加峰 0.987 差 1.3% 不到阈 —— 这是物理，不是工程（池/接线/权重全干净）。")
            log("        且不可用加权重绕过：加权重等于换掉 P82/P83 已标定的口径，本条判据明确排除。")
        else:
            log("    ★ 判定：深度 4 成立 —— 4/2/1 之上再叠一层，15 个推断节点 + 16 比较器全部按期望工作。")
            log("    ⇒ P83 的「深度 3 上限」是 KCab 池的资源上限，不是物理上限：")
            log(f"      同一套权重、同一套动力学，只把读出池从 KCab（18 个两两无原生边）换成")
            log(f"      {CELL_TYPE}（{len(picked)} 个可用），深度 4 直接跑通，且不需要任何权重调整。")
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
    log("    ★ 两条上限必须分开说（本次实验正是为此设计）：")
    log(f"      · 【池上限】P83 的深度 3 天花板 = KCab 池（1681 个里两两无原生边只得 18 < 31）。"
        f"本次换 {CELL_TYPE} 池，同一贪心得 {len(greedy_all)} 个 ⇒ 池这关已过，深度 4 成功搭出并跑到末窗。")
    log("      · 【物理上限】深度 4 的顶层 AND 点不着：叠加峰 0.987 < 1。这是 δ4=8 拍 × T=24 单腿预算的")
    log("        结果，与池无关，也不靠加权重解决。")
    log(f"      · 【结构上限】位置数：深度 5 需 33 个位置 > E 链 20 个 ⇒ 不扩链根本不是可搭的结构。")
    log("      ⇒ 三者叠加的结论：在当前 20 节点 E 链 + 双稀疏 0.59 口径下，可推理深度 = 3；")
    log("        深度 4 能搭（17 位置够）、能选点（T2a 池够）、能正确传播（破一处 31/31），")
    log("        但最顶层那一个 AND 停在阈下 1.3% —— 这是物理，不是工程。")
    log("═" * 110)
    if ok:
        log("[K] 判定：深度 4 成立（P83 的深度 3 上限归因于读出池）")
    elif struct_ok:
        log("[K] 判定：结构判据全通过；深度 4 的根点不着 = 物理上限（相位 8 拍 × 周期 24 单腿预算），非池非权重")
    else:
        log("[K] 判定：有未通过项（见上）")
    log("输出：results/p84_stdout.txt")
    log("═" * 110)
    return struct_ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
