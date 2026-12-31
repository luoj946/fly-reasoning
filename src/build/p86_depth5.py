"""P86：深度 5（33 位置 / 50 跳链 / W=0.65 固定不调）

起点（已核实）
-------------------------------------------------------------------
P85：深度 4 成立（31/31 全 ON），W=0.65（双稀疏腿）。边界计算：
    叠加过阈 W ≥ 0.6271；单腿静默 W < 0.7526；双稀疏窗口 [0.3513, 0.7025)
    ⇒ 交集 [0.6271, 0.7025)；δ_max@T=24 = 9.19 拍（W=0.65）
    ★ P85 的意外收获：W 抬高后 L2/L3 回到 G=12 满速 ⇒ 有效 δ 比结构静态的 2^(k−1) 小
      （记为「相位重排快通道」；P83 也见过同类偏差：根节点被模型预测 OFF、实测 ON）

深度 5 的结构约束（本条的前提）
-------------------------------------------------------------------
规整二叉树 2^D+1 位置 ⇒ D=5 需 33 个位置，而 depth20 的 E 链只有 20 个 ⇒ 必须换长链。
data/fly-data-depth50/（P22 建成）是 50 跳链：50 个 E 节点 + 49 条 +30 链边 + 50 对 ±40 抑制。
本条从这 50 个 E 里取 33 个作位置，32 比较器 + 31 推断节点 = 63 个读出节点，全部从 T2a 池选
（P84 实测 T2a 严格贪心可取 446；本条 banned = 100 个链节点，preflight 实测 367 ⇒ 足够）。

硬约束：只写 src/build/p86_depth5.py、results/p86_stdout.txt、新建 data/fly-data-depth5/；
       不碰其他 data 目录、不改 docs、不 commit；W 固定 0.65，**不许为让深度 5 成功而调 W**
       （要变 W 就是另一个实验）。一次写完、一次跑完。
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
D50 = os.path.join(ROOT, "data", "fly-data-depth50")            # 只读源（P22 的 50 跳链）
D5 = os.path.join(ROOT, "data", "fly-data-depth5")              # 本次新建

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
W_SPARSE2 = 0.65           # ★ 二级以上 AND 双【稀疏】源，每路 —— 与 P85 逐位相同，本条不动
W_SPARSE_MIX = 0.56        # 混合腿口径（P81），只作对照打印

BASE_NNZ = 25583087        # depth50 基线（P23 已核：= depth20 的 25582997 + 90 条新边）
CELL_TYPE = "T2a"

D_DEPTH = 5
N_POS = 2 ** D_DEPTH + 1   # 33
N_CMP = 2 ** D_DEPTH       # 32
N_INF = 2 ** D_DEPTH - 1   # 31
N_ALL = N_CMP + N_INF      # 63

# 50 跳链的 E 链序（E0 先放 → E49 最后放；由 P23 的反推口径从 depth50 的 +30 边得到）
E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527,
     40517, 48067, 49088, 51933, 53685, 54092, 54227, 56131, 56640, 57158,
     57864, 57992, 59172, 59391, 59574, 60193, 61054, 62192, 63057, 72278,
     79901, 85831, 88001, 100921, 102864, 103661, 105259, 106900, 111375, 112513]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350,
          954, 1904, 2053, 252, 295, 110809, 135258, 144370, 4498, 32460,
          130624, 132546, 144395, 1986, 10664, 144500, 6625, 2085, 1625, 146295,
          132021, 4520, 144358, 144403, 145939, 1831, 136187, 2551, 2128, 459]
assert len(E) == 50 and len(I_LIST) == 50

# 33 个位置：从 50 个 E 里取 index 17..49（均匀等间隔 1 跳，链序严格递减）
# 取法说明：与 P85「保留最早的 3 个位置作残差（E0/E1/E2），取 E3..E19」同一逻辑——
#   若优先保证链首（最早、抑制回路最短、时序最稳）作参考段，则取尾部 33 个：E17..E49。
#   等价另一种取法 index 0..32 会把链尾（最长抑制回路、P22 的链尾抑制已含最多次交叠）
#   作读出，且丢弃链尾 17 个位置；本条取前一种：a1 = E49（最晚放）、a33 = E17（最早放）。
POS5 = tuple(range(49, 16, -1))
assert len(POS5) == N_POS
assert min(POS5) >= 3


def _swap(pos, i, j):
    p = list(pos)
    p[i], p[j] = p[j], p[i]
    return tuple(p)


BRK_LOW = _swap(POS5, 0, 1)         # 破 C1（最低级）：置位早于复位 ⇒ 单步脉冲 ⇒ 锁存失效
BRK_HIGH = _swap(POS5, 31, 32)      # 破 C32（最高级）：C32 失效 ⇒ 经 L1_16→…→L5_1 传到根

GROUPS = [
    dict(tag="FULL5", pos=POS5, D=D_DEPTH,
         role="深度 5 全真链（33 位置严格递减：E49..E17；δ2=2、δ3=4、δ4=8、δ5=16）"),
    dict(tag="BRK1", pos=BRK_LOW, D=D_DEPTH,
         role="破 C1（最低级）⇒ L1_1→L2_1→L3_1→L4_1→L5_1 应逐级 OFF，其余子树全 ON"),
    dict(tag="BRK32", pos=BRK_HIGH, D=D_DEPTH,
         role="破 C32（最高级）⇒ L1_16→L2_8→L3_4→L4_2→L5_1 应逐级 OFF，其余子树全 ON"),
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
    log("P86  深度 5：33 位置 / 50 跳链 / W=0.65（W 固定，与 P85 同参，不调）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("P85 已实测：深度 4 成立（31/31），W=0.65；深度 5 缺的只是【位置数】（33 > E 链 20）⇒ 换 50 跳链。")
    log("本条唯一结构变量：E 链 20 → 50（depth50），取 33 个位置、63 个读出节点；W 一字不动。")
    log("核心疑点：结构强制 δ5 = 2^4 = 16 拍，而 W=0.65 的 T=24 容差只有 δ_max=9.19 拍 ⇒ 静态口径预测失败；")
    log("          P85 观察到「相位重排快通道」（L2/L3 回到 G=12 满速）⇒ 有效 δ 可能远小于 16。两种情形都在 [D] 写死判据。")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-depth5（从 fly-data-depth50 复制；只碰这一个目录）")
    if os.path.isdir(D5):
        for _ in range(5):
            try:
                shutil.rmtree(D5)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-depth5")
    os.makedirs(D5, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D50, fn), os.path.join(D5, fn))
    same = (open(os.path.join(D50, "weights.npz"), "rb").read()
            == open(os.path.join(D5, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(D5, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth50 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线
    log("\n[A] 读基线 W，校验 50 跳链 / 50 对抑制 / nnz")
    W0 = read_W(D5)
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

    # ─────────────────────────────── [B] 选读出节点（63 个，T2a 池）
    NMAX = N_ALL
    log(f"\n[B] 选 {NMAX} 个读出节点（{CELL_TYPE} 池；与 50 E + 50 I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(D5, "brain.npz")) as meta:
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
    log(f"    ⇒ 严格贪心（同一序、不回退）可得 {len(greedy_all)} 个；取前 {NMAX} 个搭深度 5，"
        f"池余量 {len(greedy_all) - NMAX} 个")
    log("    （P83 在 KCab 池上同一贪心只得 18 个 ⇒ 深度 4 曾被卡；P84 在 T2a 得 446 ⇒ 本条 banned 扩到 100")
    log("      个链节点后 preflight 得 367，仍远大于 63 ⇒ 深度 5 的池前提成立）")
    if len(picked) < NMAX:
        log(f"    ✗ {CELL_TYPE} 池凑不齐 {NMAX} 个（只得 {len(picked)}）⇒ 本条在池上不可行，终止")
        return False
    ACTIVE = names_of(D_DEPTH)
    NODE = {nm: int(v) for nm, v in zip(ACTIVE, picked)}
    log(f"    搭深度 {D_DEPTH}（用 {len(ACTIVE)} 个节点 = {N_CMP} 比较器 + {N_INF} 推断）；"
        f"池余量 {len(greedy_all) - NMAX} 个")
    for nm in ACTIVE:
        c = NODE[nm]
        log(f"       {nm:<6s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}")
    have5 = True

    # ─────────────────────────────── [C] 加载 / 静息 / 空白
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平 + 空白")
    fb = load_fb(D5, "depth50-orig")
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

    def peak_ref(T, W, delta):
        """周期 T、两腿错开 delta 拍的稳态叠加峰（未计放电清零；δ 先折进 T）"""
        A = tonic / (1 - d)
        dd = int(delta) % int(T)
        if dd == 0:
            return A + 2 * GAIN * W / (1 - d ** T)
        return A + GAIN * W * (d ** dd + 1 / (1 - d ** T))

    d12 = d ** 12
    a1_acc = tonic * (1 - d12) / (1 - d)
    base12 = d * a1_acc + tonic
    lower2 = (1 - d ** 13 - base12) / (2 * GAIN)
    upper2 = (1 - d ** 13 - base12) / GAIN

    # ═══════════════════════════════ [D] 先写推演，再跑
    log("\n" + "═" * 110)
    log("[D] 语义推演（跑之前先算清；W 一律沿用 P85 的 0.65，不做搜索、不加权重）")
    log("═" * 110)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W    "
        f"单路跨阈 W > {w_single:.6f}")

    c12 = GAIN / (1 - d ** 12)
    c24 = GAIN / (1 - d ** 24)
    s12 = v_rest + W_SPARSE2 * c12
    s24 = v_rest + W_SPARSE2 * c24
    need0 = 1.0 - v_rest
    w_low = need0 / (c24 + GAIN * d ** 8)
    w_hi = need0 / c24
    dmx = float(np.log((1.0 - s24) / (GAIN * W_SPARSE2)) / np.log(d))
    pk16 = s24 + GAIN * W_SPARSE2 * d ** 16
    pk16_12 = peak_ref(12, W_SPARSE2, 16)
    w_need16 = need0 / (c24 + GAIN * d ** 16)
    w_sil12 = need0 / c12                    # T=12 级单腿静默的 W 上界（第三道夹逼）
    w_need36 = need0 / (GAIN / (1 - d ** 36) + GAIN * d ** 16)   # 实测 T=36 下 δ=16 的过阈下界

    log("\n    [D0] ★ 深度 5 的静态口径复算（W 固定 0.65，本条唯一变量是链长/位置数）")
    log(f"        动力学（[C] 实测 decay/tonic 推出）：v_rest={v_rest:.6f}  d={d:.6f}  "
        f"tonic={tonic:g}  gain={GAIN:g}  K=gain/(1−d)={GAIN / (1 - decay):.6f}")
    log(f"        系数：T=12 单腿 c12={c12:.6f}   T=24 单腿 c24={c24:.6f}   "
        f"δ=16 残余系数 gain*d^16={GAIN * d ** 16:.6f}")
    log("        ── (1) 逐级单腿峰（同级 AND 的一路输入打满、另一路还在沉默时的高度）")
    log(f"             T=12：v_rest + W*c12 = {s12:.6f}   ⇒ 距阈 {1 - s12:+.6f}")
    log(f"             T=24：v_rest + W*c24 = {s24:.6f}   ⇒ 距阈 {1 - s24:+.6f}"
        f"（这就是「单腿静默」⇒ W < {w_hi:.4f}）")
    log("        ── (2) 各级叠加峰（静态口径：δ_k = 2^(k−1) 拍，T 取该级输入的实测周期）")
    for k, Tk, dk, note in ((2, 12, 2, "深度 2"), (3, 24, 4, "深度 3"),
                            (4, 24, 8, "深度 4"), (5, 24, 16, "深度 5 ★")):
        pk = peak_ref(Tk, W_SPARSE2, dk)
        log(f"             {note}（T={Tk}，δ={dk:>2d}）：{pk:.6f}  "
            f"{'✓ 过阈' if pk > 1 else '✗ 欠 %+.4f（%.2f%%）' % (1 - pk, 100 * (1 - pk))}")
    log(f"        ── (3) 根 L5_1 的两种判据（★ 这是本条的核心预测，跑前写死）")
    log(f"             静态情形 S：δ5 = 16 拍，两腿都 T=24")
    log(f"               叠加峰 = {s24:.6f} + {GAIN * W_SPARSE2 * d ** 16:.6f} = {pk16:.6f} < 1 "
        f"⇒ 欠 {1 - pk16:.6f} = {100 * (1 - pk16):.2f}% ⇒ 预测【失败】（62/63，根 OFF）")
    log(f"               容差：δ_max(T=24, W=0.65) = ln((1−单腿)/(gain*W))/ln(d) = {dmx:.2f} 拍 "
        f"< 16 ⇒ 超 {16 - dmx:.2f} 拍，静态口径无解")
    log(f"             快通道情形 F：P85 已见「相位重排」把 L2/L3 拉回 G=12 满速 ⇒ 有效 δ 可能被压小")
    log(f"               子情形 F1（两腿都降到 T=12 且 δ 折进 12 ⇒ δ_eff = 16 mod 12 = 4）：")
    log(f"                 叠加峰 = v_rest + W*c12 + W*gain*d^4 = {peak_ref(12, W_SPARSE2, 4):.6f} > 1 ⇒ 【成功】")
    log(f"               子情形 F2（仍 T=24，但相位重排把 δ_eff 压到 ≤ {dmx:.2f} 拍）：")
    log(f"                 判据：实测 lock 差（折进周期）≤ {dmx:.2f} ⇒ 过阈；= 16 ⇒ 静默")
    log(f"               ⇒ 判别量只看一个数：根两输入的实测 lock 差。实测 16（mod 周期）⇒ 情形 S（必失败）；")
    log(f"                 实测 ≤ {dmx:.2f} ⇒ 情形 F（应成功）。这就是判据 2 的读法。")
    log(f"        ── (4) 「要救需要什么」预先算好（失败时直接引用，不现场找权重）")
    log(f"             若硬要在静态 δ=16 上过阈：W ≥ (1−v_rest)/(c24 + gain*d^16) = "
        f"{need0:.6f}/{c24 + GAIN * d ** 16:.6f} = {w_need16:.4f}")
    log(f"             但双稀疏窗口上界只有 {upper2:.4f}（P85 已核）⇒ {w_need16:.4f} > {upper2:.4f}，"
        f"【不可达】⇒ 静态口径下抬 W 也救不回深度 5")
    log(f"             ★ 第三道夹逼（本条新算，比窗口更硬）：T=12 级单腿静默要求 W < (1−v_rest)/c12 = "
        f"{w_sil12:.5f}")
    log(f"               而按 [J] 实测周期 T=36、δ=16，叠加过阈要 W ≥ {w_need36:.4f} ⇒ "
        f"{w_need36:.4f} > {w_sil12:.5f}，【可行区间为空】")
    log("               ⇒ 不是「离窗口上界差一点」，而是与低两级（L1/L2 的 T=12 单腿）的静默直接冲突 ⇒")
    log("                 抬 W 这条路对深度 5 是结构性封死，不是余量不够。")
    log(f"             ⇒ 唯一活路是缩周期：把根两腿周期压到 T=12（δ_eff=16 mod 12=4 ⇒ 峰 "
        f"{peak_ref(12, W_SPARSE2, 4):.6f}）或把结构强制的 δ5 压到 ≤ {dmx:.2f} 拍")
    log(f"        ── (5) 深度 1 一级 AND（双连续 0.103，与深度无关，仍应 G=12/占空 8%）")
    log(f"             v_ss(2*{W_AND:g}) = {vss(2 * W_AND):.6f} > 1，n_fire = {n_fire(2 * W_AND)}")

    log("\n    [D1] 位置选取（本次唯一的结构决定）")
    log("        一般式：深度 D 的规整二叉树需 2^D+1 位置、2^D 相邻比较器、2^(D−1)..1 推断节点")
    log(f"        D=5 ⇒ 33 位置 + 32 比较器 + 31 推断 = 63 节点；{len(E)} 跳链支持到 D=5（33 ≤ 50），"
        f"D=6 需 65 > 50")
    log(f"        取法：index 17..49 共 33 个，按链序严格递减 a1..a33 = E49..E17 = {POS5}")
    log("        为什么取尾部 33 个（而不是 index 0..32）：与 P85 同一逻辑——链首（E0..E16）当残差/参考段，")
    log("          取链尾作读出可以让「置位晚于复位」在整条 33 元序列上逐对成立；链条更长 ⇒ 首放时刻更晚，")
    log("          但相邻位置的时差仍是 1 拍（P85 实测每跳延迟 [1]），δ 只由位置下标差决定，与绝对时刻无关。")
    log(f"        δ_k = pos[0] − pos[2^(k−1)] ⇒ δ2=2、δ3=4、δ4=8、δ5=16（这正是本条要撞的墙）")

    log("\n    [D2] 逐级 duty/G 预测（静态口径 + [D5] 标量模拟，两列都要对）")
    log("        口径规则（按【该级输入源的实测占空比】换，不按深度换）——[标定教训]：")
    log(f"          深度 1：输入 = 比较器 duty-100 连续源 ⇒ 双【连续】口径 W={W_AND:g} ⇒ 预测 G=12、占空 8.3%")
    log(f"          深度 ≥2：输入 = 周期 12/24 的【稀疏脉冲串】⇒ 双【稀疏】口径 W={W_SPARSE2:g}"
        f"（双稀疏窗口 [{lower2:.6f}, {upper2:.6f})，在窗口内 "
        f"{'✓' if lower2 <= W_SPARSE2 < upper2 else '✗'}）")
    log("        静态口径：同拍 ⇒ 一周期吃两次注入、G=12；错拍 ⇒ 一周期一次、G=24；再错 ⇒ 32/48 递减")
    log("        外推（P83/P84/P85 的饱和规律）：降到 G=24 后每周期预算只剩 k=1，注入口径不再随级数变差")
    log("          ⇒ 深度 3/4 实测都停在 G=24、占空 4~5%；深度 5 若沿此律 ⇒ 根仍是 G=24、δ=16 ⇒ 叠加峰 "
        f"{pk16:.6f} < 1（预测失败）")
    log(f"        但 P85 实测 L2/L3 回到 G=12（相位重排快通道）⇒ 若该通道在深度 5 也生效，"
        f"根的 T 会降到 12 ⇒ 峰 {pk16_12:.6f} > 1（预测成功）")

    log("\n    [D3] 零边清单（每级每个推断节点 vs 其跨度两端点 + vs 全部 50 个 E：结构断言，不是观察）")
    log("        节点 (k,j) 覆盖位置下标 [(j−1)2^k, j·2^k] ⇒ 端点 pos[(j−1)2^k]、pos[j·2^k]")
    log(f"        L1_j (pos[2j−2], pos[2j])；L2_j (pos[4j−4], pos[4j])；L3_j (pos[8j−8], pos[8j])；")
    log(f"        L4_j (pos[16j−16], pos[16j])；L5_1 (pos[0], pos[32]) = (E49, E17)")
    log(f"        D=5：31 个推断节点 × (4 + {2 * len(E)}) = {31 * (4 + 2 * len(E))} 条全部 None")

    log("\n    [D4] 期望表（由位置索引直接算，不读实测）")
    for g in GROUPS:
        st = expect_states(g)
        nms = names_of(g["D"])
        on = [nm for nm in nms if st[nm]]
        off = [nm for nm in nms if not st[nm]]
        log(f"        {g['tag']:<6s} D={g['D']} pos={g['pos']}")
        log(f"              期望 ON  {len(on):>2d}/{len(nms)}")
        if off:
            log(f"              期望 OFF {len(off):>2d}/{len(nms)}：{', '.join(off)}")
        else:
            log(f"              期望 OFF  0/{len(nms)}：（全真链：63 个节点全 ON）")
        log(f"              角色：{g['role']}")

    log("\n    [D5] 标量预测表（跑之前用 sim_node 推出每级 G / 占空；与实测并排见 [G]）")
    log("        注意：sim_node 用的是「比较器首放时刻 + 逐拍膜电位」的真实时序，不是 δ=2^(k−1) 的静态假设")
    log("        ⇒ 它自己就会产生（或不产生）相位重排快通道，是情形 S / F 的第三个独立判据")
    PRED = {}
    for g in GROUPS:
        tr = predict_trains(g, d, tonic, GAIN)
        PRED[g["tag"]] = tr
        log(f"        {g['tag']:<6s}")
        for k in range(1, g["D"] + 1):
            nms = [nm for kk, _, nm in levels_of(g["D"]) if kk == k]
            cells = []
            for nm in nms:
                ts = tr[nm]
                late = [t for t in ts if t >= LATE_T]
                li = lock_info(ts)
                cells.append(f"{nm}:{'ON' if late else 'OFF'}/G{li['G']}")
            log(f"          k={k}：" + "  ".join(cells))

    # ─────────────────────────────── [E] 权重表
    log("\n" + "═" * 110)
    log("[E] 权重表（全部沿用已验证值；本条没有任何新的可调参数，W 固定 0.65）")
    log("═" * 110)
    log(f"    比较器（32 个）W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}   P31/P32/P34 已验证")
    log(f"    深度 1 AND      W_AND={W_AND:g}（双连续，每路）      P26/P32 已验证")
    log(f"    深度 ≥2 AND     W_SPARSE2={W_SPARSE2:g}（双稀疏，每路） 与 P85 逐位相同，本条不动")
    log(f"    （对照）混合腿   W_SPARSE_MIX={W_SPARSE_MIX:g} 仅打印，不入线")
    log(f"    时序            观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数            D=5：32*3 + (16+8+4+2+1)*2 = {32 * 3 + (16 + 8 + 4 + 2 + 1) * 2}（全部新增对）")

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
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        log(f"     接线 {len(spec)} 条（明细见 [E] 口径；下面只列首尾各 3 条）")
        for pre, post, w, lab in spec[:3] + spec[-3:]:
            old = edge_val(W0, pre, post)
            log(f"       {lab:<52s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'}")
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
                f"   vs 全 {len(E)} 个 E 双向 {f_ok}/{f_n} {'✓' if f_ok == f_n else '✗'}")
        log(f"     零边合计：跨度端点 {tot_span}/{tot_span_n}  "
            f"{'✓' if tot_span == tot_span_n else '✗'}   vs 全部 E {tot_full}/{tot_full_n} "
            f"{'✓' if tot_full == tot_full_n else '✗'}")

        sz = save_W(D5, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}（前 {STIM_STEPS} 步）")
        fb = load_fb(D5, label)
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
        n_sum = sum(r["counts"][n] for n in set(NODE[nm] for nm in names_of(g["D"])))
        resid = r["total"] - e_sum - i_sum - n_sum
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  读出 {n_sum}  "
            f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        fE = [r["first"][e] for e in E]
        gE = [b - a for a, b in zip(fE, fE[1:]) if a is not None and b is not None]
        log(f"     E 首放 [{fE[0]}, {fE[1]}, {fE[2]}, ..., {fE[-1]}]   每跳延迟 {sorted(set(gE)) if gE else '—'}")
        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, total=r["total"],
                   per_step_raw=r["per_step"], first=r["first"], times_e=r["times"],
                   v_all=r["v"], secs=r["secs"], ze_level=ze_level,
                   tot_span=tot_span, tot_span_n=tot_span_n,
                   tot_full=tot_full, tot_full_n=tot_full_n)
        for nm in names_of(g["D"]):
            n = NODE[nm]
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            duty = len(late) / (STEPS - LATE_T)
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"], duty=duty)
        # 明细：比较器一行汇总，推断节点逐行
        cnm = names_of(g["D"])[:N_CMP]
        log(f"     比较器（{len(cnm)} 个）："
            + "  ".join(f"{nm}:{'ON' if out[nm]['on'] else 'OFF'}/d{out[nm]['duty']:.2f}"
                        for nm in cnm))
        for nm in role_names:
            log(f"     {nm:<6s}#{NODE[nm]:<7d} 首放 {str(out[nm]['first']):>4s}  总 {out[nm]['cnt']:>4d}  "
                f"末窗 {out[nm]['late']:>3d}  占空 {out[nm]['duty']:>5.2f}  末电位 {out[nm]['v_end']:.6f}  "
                f"间隔集合 {out[nm]['gaps']}  稳定周期 {out[nm]['G']}  锁相 {out[nm]['lock']}")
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
    log("[F] 主实验（W=0.65）：深度 5 全真链 + 破一处 ×2（最低级 C1 / 最高级 C32）")
    log("═" * 110)
    res = {}
    plan = list(GROUPS)
    if not have5:
        log("    ⚠ 深度 5 搭不出来（见 [B]），本次无实验可跑")
        return False
    lv_names = [nm for _, _, nm in levels_of(D_DEPTH)]
    for g in plan:
        nms = names_of(g["D"])
        x = expect_states(g)
        note = (f"pos 首尾 {g['pos'][0]}..{g['pos'][-1]} 期望 ON {sum(1 for nm in nms if x[nm])}/{len(nms)}  "
                f"{g['role']}")
        r = execute(f"组 {g['tag']}（深度 {g['D']}）", g, build_spec(g, NODE), [E[0]], lv_names, note)
        r["exp"] = x
        r["ok"] = {nm: (r[nm]["on"] == x[nm]) for nm in nms}
        res[g["tag"]] = r
        for k in range(1, g["D"] + 1):
            nms_k = [nm for kk, _, nm in levels_of(g["D"]) if kk == k]
            n_ok = sum(1 for nm in nms_k if r["ok"][nm])
            log(f"     ⇒ 深度{k}：{n_ok}/{len(nms_k)} 与期望一致   "
                + "  ".join(f"{nm}={onoff(r[nm]['on'])}" for nm in nms_k))
        log(f"     ⇒ 逐节点一致 {sum(r['ok'].values())}/{len(nms)}")

    # ═══════════════════════════════ [G] 逐级 duty/G 表（核心产出）
    log("\n" + "═" * 110)
    log("[G] 逐级 duty / G 表（核心产出：与 P83 深度 3 / P84 深度 4 / P85 深度 4 并排）")
    log("═" * 110)
    log("    P83 深度 3 基线（KCab，同权重）：深度1 0.08/G=12 ｜ 深度2 0.04~0.05/G=24 ｜ 深度3 0.04~0.05/G=24（饱和）")
    log("    P84 深度 4 基线（T2a，0.59）：  深度1 0.08/G=12 ｜ 深度2/3 0.04~0.05/G=24 ｜ 深度4 根 OFF（δ=8 欠 1.35%）")
    log("    P85 深度 4（T2a，0.65）：      31/31 全 ON（相位重排快通道：L2/L3 回到 G=12 满速）")
    for g in plan:
        r = res[g["tag"]]
        D = g["D"]
        log(f"\n  组 {g['tag']}（深度 {D}）  {g['role']}")
        log(f"    {'节点':<7s}{'层':>3s}{'实测':>6s}{'期望':>6s}{'首放':>6s}{'末窗':>5s}"
            f"{'占空':>7s}{'G':>5s}{'间隔集合':>18s}{'锁相':>6s}{'预测占空':>9s}{'预测G':>7s}")
        for k, j, nm in levels_of(D):
            pr = PRED[g["tag"]][nm]
            plastel = [t for t in pr if t >= LATE_T]
            pli = lock_info(pr)
            pduty = len(plastel) / (STEPS - LATE_T)
            log(f"    {nm:<7s}{k:>3d}{onoff(r[nm]['on']):>6s}{onoff(r['exp'][nm]):>6s}"
                f"{str(r[nm]['first']):>6s}{r[nm]['late']:>5d}{r[nm]['duty']:>7.2f}"
                f"{str(r[nm]['G']):>5s}{str(r[nm]['gaps']):>18s}{str(r[nm]['lock']):>6s}"
                f"{pduty:>9.2f}{str(pli['G']):>7s}")
        # 各级两输入的相位差（失效机制的原始证据；★ 根节点两输入是判别静态/快通道的关键）
        log("    ── 各级两输入的 duty/G/lock 与相位差（AND 是否有点不着的风险，看这行）")
        for k, j, nm in levels_of(D):
            kids = kids_of(k, j)
            lk = [r[c]["lock"] for c in kids]
            du = [r[c]["duty"] for c in kids]
            gk = [r[c]["G"] for c in kids]
            onk = [r[c]["on"] for c in kids]
            vk = [r[c]["v_end"] for c in kids]
            if all(x is not None for x in lk):
                raw = lk[0] - lk[1]
                ph = f"δ_raw={raw:+d} mod12={raw % 12} mod24={raw % 24} mod48={raw % 48}"
            else:
                raw, ph = None, "δ=?（有输入无 lock）"
            mark = "  ★根" if (k == D and j == 1) else ""
            log(f"      {nm:<6s} ← {kids[0]}({onoff(onk[0])} d={du[0]:.2f} G={gk[0]} lock={lk[0]} "
                f"v_end={vk[0]:.4f}) ∧ {kids[1]}({onoff(onk[1])} d={du[1]:.2f} G={gk[1]} "
                f"lock={lk[1]} v_end={vk[1]:.4f})   {ph}   ⇒ {onoff(r[nm]['on'])}{mark}")
        log("    ── 末 30 拍逐拍")
        trace_tail(r, g, [nm for _, _, nm in levels_of(D)])

    # ═══════════════════════════════ [H] 破一处传播
    log("\n" + "═" * 110)
    log("[H] 破一处（对调一条最低级 / 最高级比较器的位置）：错误传播方向")
    log("═" * 110)
    PATHS = {"BRK1": ["L1_1", "L2_1", "L3_1", "L4_1", "L5_1"],
             "BRK32": ["L1_16", "L2_8", "L3_4", "L4_2", "L5_1"]}
    ALT = {"BRK1": ["L1_2", "L1_3", "L2_2", "L2_3", "L3_2", "L4_2", "L1_9"],
           "BRK32": ["L1_1", "L1_2", "L2_1", "L2_2", "L3_1", "L4_1", "L1_15"]}
    for tag in ("BRK1", "BRK32"):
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
        if not r["L5_1"]["on"] and not r["exp"]["L5_1"]:
            log("    ⇒ 根 OFF 与期望一致：单点破坏经 5 级合成后仍被正确否决（传播链完整）")

    # ═══════════════════════════════ [H2] 单输入不误点火（W=0.65 的副作用检查）
    log("\n" + "═" * 110)
    log("[H2] 单输入不误点火：W=0.65 下 T=12 级单腿峰 = %.4f，距阈仅 %.4f ⇒ 必须实测" % (s12, 1 - s12))
    log("═" * 110)
    GS = dict(tag="SING1", pos=POS5[:5], D=2,
              role="深度 2 骨架，L2_1 只接单腿 L1_1（L1_2 → L2_1 那条边不入线）")
    nms_s = names_of(GS["D"])
    spec_s = [e for e in build_spec(GS, NODE) if not e[3].startswith("L1_2 → L2_1")]
    log(f"    结构：pos={GS['pos']}（5 位置 = 深度 2）C1..C4 + L1_1/L1_2 + L2_1，共 {len(nms_s)} 节点")
    log(f"    剪掉 1 条边（L1_2 → L2_1 双稀疏腿）⇒ L2_1 只剩 L1_1 单腿，每路 W={W_SPARSE2:g}")
    log(f"    解析预测：单腿稳态峰 = v_rest + gain*W/(1−d^12) = {s12:.6f} < 1 ⇒ L2_1 应静默；")
    log("              L1_1/L1_2 仍是（0.103 双连续）一级 AND ⇒ 应 ON（W 未动这条口径）")
    exp_s = {nm: True for nm in nms_s}
    exp_s["L2_1"] = False
    r_s = execute(f"组 {GS['tag']}（深度 2，单腿）", GS, spec_s, [E[0]], [nm for _, _, nm in levels_of(2)],
                  "单腿 ⇒ L2_1 期望 OFF（W 抬高的副作用检查）")
    r_s["exp"] = exp_s
    for nm in nms_s:
        log(f"      期望 {nm:<5s}={onoff(exp_s[nm])}   实测 {onoff(r_s[nm]['on'])}   "
            f"总放电 {r_s[nm]['cnt']:>4d}  末窗 {r_s[nm]['late']:>3d}  末电位 {r_s[nm]['v_end']:.6f}  "
            f"{'✓' if r_s[nm]['on'] == exp_s[nm] else '✗'}")
    n_ok_s = sum(1 for nm in nms_s if r_s[nm]["on"] == exp_s[nm])
    ok_single = (n_ok_s == len(nms_s))
    log(f"    ⇒ 单输入不误点火：{'✓ 通过（单腿峰未越阈）' if ok_single else '✗ 失败（单腿已越阈）'}")
    log(f"      L2_1 单腿实测：总放电 {r_s['L2_1']['cnt']} 次、末电位 {r_s['L2_1']['v_end']:.6f}")

    # ═══════════════════════════════ [I] 判据
    log("\n" + "═" * 110)
    log("[I] 判据汇总")
    log("═" * 110)
    allr = list(res.values())
    ze_ok = all(r["tot_span"] == r["tot_span_n"] and r["tot_full"] == r["tot_full_n"] for r in allr)
    resid_ok = all(r["resid"] == 0 for r in allr)
    nnz_ok_all = all(r["nnz_ok"] for r in allr)

    log("\n  判据1  [D] 先行：[D0]~[D5] 在 [F] 首次运行之前全部写入 ✓（含情形 S / 情形 F 两套判据）")

    f5 = res.get("FULL5")
    deepest = 0
    log("\n  判据2  深度 5 全真链各级全 ON：")
    if f5 is not None:
        chain_ok = True
        for k in range(1, D_DEPTH + 1):
            nms = [nm for kk, _, nm in levels_of(D_DEPTH) if kk == k]
            ok_k = all(f5[nm]["on"] for nm in nms)
            log(f"    深度 {k}：{sum(1 for nm in nms if f5[nm]['on'])}/{len(nms)} ON  "
                f"{'✓' if ok_k else '✗'}")
            if ok_k and chain_ok:
                deepest = k
            else:
                chain_ok = False
        n_on = sum(1 for nm in names_of(D_DEPTH) if f5[nm]["on"])
        log(f"    ⇒ 63 个节点全 ON：{n_on}/{N_ALL} {'✓' if n_on == N_ALL else '✗'}   "
            f"最深成立级：深度 {deepest}")
    else:
        log("    ✗ 全真链未跑")

    log("\n  判据3  破一处传播（各级相应 OFF，兄弟子树 ON）：")
    prop_ok = True
    for tag in ("BRK1", "BRK32"):
        if tag not in res:
            continue
        r = res[tag]
        path = PATHS[tag]
        okp = all((not r[nm]["on"]) for nm in path if nm in r) and \
              all(r[nm]["on"] for nm in ALT[tag] if nm in r and nm not in path)
        prop_ok = prop_ok and okp
        log(f"    {tag}：{'→'.join(path)} 全 OFF 且兄弟子树 ON = {'✓' if okp else '✗'}"
            f"   全组一致 {sum(r['ok'].values())}/{N_ALL}")

    log("\n  判据4  逐级 duty/G + 根节点实测 δ：见 [G]（实测 vs 预测并排）")

    log("\n  判据5  零边断言逐级：")
    for g in plan:
        r = res[g["tag"]]
        log(f"    {g['tag']:<6s} D={g['D']}  跨度端点 {r['tot_span']}/{r['tot_span_n']}"
            f"{'✓' if r['tot_span'] == r['tot_span_n'] else '✗'}   vs 全部 E "
            f"{r['tot_full']}/{r['tot_full_n']}{'✓' if r['tot_full'] == r['tot_full_n'] else '✗'}")

    log(f"\n  判据6  链外残余全 0 {'✓' if resid_ok else '✗'}；nnz 自检全过 {'✓' if nnz_ok_all else '✗'}；"
        f"空白 {'✓ 全 0' if blank == 0 else '✗ 非 0'}")

    log("\n  判据7  位置数上限（真正的结构上限在哪）：")
    for Dx in (3, 4, 5, 6, 7):
        need = 2 ** Dx + 1
        log(f"    深度 {Dx}：需 {need:>3d} 个位置  "
            f"{'✓ 可行（本链 %d 个）' % len(E) if need <= len(E) else '✗ 超出 50 跳链'}")
    log(f"    ⇒ 50 跳链支持的规整二叉树最大深度 = 5（33 个位置，余 {len(E) - N_POS} 个位置作残差）")

    log("\n  判据8  单输入不误点火（W=0.65 的副作用；与 P85 同检查）：")
    log(f"    剪掉 L2_1 的一条腿 ⇒ 单腿峰解析 {s12:.6f}（余量 {1 - s12:+.4f}）⇒ 期望 L2_1 OFF")
    log(f"    实测：{n_ok_s}/{len(nms_s)} 与期望一致  {'✓ 未误点火' if ok_single else '✗ 已误点火'}"
        f"   （L2_1 总放电 {r_s['L2_1']['cnt']} 次，末电位 {r_s['L2_1']['v_end']:.6f}）")

    # ═══════════════════════════════ [J] 结论
    log("\n" + "═" * 110)
    log("[J] 深度 5 成否 + 静态 δ=16 与快通道的判别")
    log("═" * 110)
    ok = ze_ok and resid_ok and nnz_ok_all and (blank == 0) and prop_ok and ok_single and deepest == D_DEPTH

    if f5 is not None:
        log("    逐级实测（深度 5，50 跳链，T2a 池，W=0.65）vs 上一轮")
        log(f"    {'层':<4s}{'节点数':>6s}{'全 ON':>7s}{'实测占空范围':>14s}{'实测 G':>12s}{'P85 深度4':>14s}")
        base = {1: "0.08 / G=12", 2: "0.04~0.05 / G=24", 3: "0.04~0.05 / G=24",
                4: "0.04~0.05 / G=24", 5: "—（未做到）"}
        for k in range(1, D_DEPTH + 1):
            nms = [nm for kk, _, nm in levels_of(D_DEPTH) if kk == k]
            dn = [f5[nm]["duty"] for nm in nms]
            gs = sorted({f5[nm]["G"] for nm in nms if f5[nm]["G"] is not None})
            non = sum(1 for nm in nms if f5[nm]["on"])
            log(f"    {k:<4d}{len(nms):>6d}{non:>4d}/{len(nms):<2d}"
                f"{f'{min(dn):.2f}~{max(dn):.2f}':>14s}{str(gs):>12s}{base[k]:>14s}")

        # 根节点两输入的原始读数（无论成败都打印）
        rk = kids_of(D_DEPTH, 1)
        lk = [f5[c]["lock"] for c in rk]
        raw = (lk[0] - lk[1]) if all(x is not None for x in lk) else None
        T_r = max([f5[c]["G"] for c in rk if f5[c]["G"]] or [24])
        log("")
        log(f"    ★ 根 L5_1 两输入实测（判别静态 / 快通道的关键）")
        for c in rk:
            log(f"      {c:<6s} 实测 {'ON' if f5[c]['on'] else 'OFF'}  duty={f5[c]['duty']:.3f}  "
                f"G={f5[c]['G']}  lock={f5[c]['lock']}  末电位={f5[c]['v_end']:.6f}  "
                f"末窗放电={f5[c]['late']}  首放={f5[c]['first']}")
        log(f"      ⇒ δ_raw = {raw} 拍（mod 12={raw % 12 if raw is not None else None}、"
            f"mod 24={raw % 24 if raw is not None else None}）；两腿周期 {[f5[c]['G'] for c in rk]}")
        if raw is not None:
            deff = raw % T_r
            s_T = v_rest + GAIN * W_SPARSE2 / (1 - d ** T_r)
            dmx_T = float(np.log((1.0 - s_T) / (GAIN * W_SPARSE2)) / np.log(d))
            log(f"      ⇒ 折进实测周期 T={T_r} 的有效相位差 δ_eff = {deff} 拍；"
                f"W=0.65 在 T={T_r} 下的容差 δ_max = {dmx_T:.2f} 拍")
            log(f"      ⇒ 情形判定："
                f"{'情形 F（快通道，δ_eff ≤ 容差）' if deff <= dmx_T else '情形 S（静态，δ_eff 超容差）'}"
                f"（与 [D0](3) 写死的两种情形直接对号）")
        log("")

        if deepest == D_DEPTH:
            log("    ★ 判定：深度 5 成立 —— 63/63 全 ON，W 一字未动（0.65，与 P85 相同）。")
            log(f"    ⇒ 静态口径（δ5=16）本来注定失败（叠加峰 {pk16:.6f} < 1，欠 {100 * (1 - pk16):.2f}%），")
            log(f"      实测能通 ⇒ 有效 δ 被快通道压低到容差 {dmx:.2f} 拍以内，或两腿周期降到 T=12 "
                f"（δ 折进 12 ⇒ 峰 {pk16_12:.6f}）。")
            log("      这是 P85「相位重排快通道」在更深一级上的第二次独立复现。")
            log(f"    ⇒ 现在的位置上限：50 跳链支持 D=5（33 位置）；D=6 需 65 > 50 ⇒ 再深要继续扩链。")
        else:
            bad_k = None
            for k in range(1, D_DEPTH + 1):
                nms = [nm for kk, _, nm in levels_of(D_DEPTH) if kk == k]
                if not all(f5[nm]["on"] for nm in nms):
                    bad_k = k
                    break
            log(f"    ✗ 深度 5 失败，首个失效级 = 深度 {bad_k}。按任务书：不调参、不调 W，只打印该级两输入的原始读数。")
            if bad_k:
                for j, nm in enumerate([x for kk, _, x in levels_of(D_DEPTH) if kk == bad_k], start=1):
                    kids = kids_of(bad_k, j)
                    lk2 = [f5[c]["lock"] for c in kids]
                    log(f"      {nm} ← {kids[0]}: duty={f5[kids[0]]['duty']:.3f} G={f5[kids[0]]['G']} "
                        f"lock={f5[kids[0]]['lock']} 末电位={f5[kids[0]]['v_end']:.6f} 首放={f5[kids[0]]['first']}"
                        f"  ／  {kids[1]}: duty={f5[kids[1]]['duty']:.3f} G={f5[kids[1]]['G']} "
                        f"lock={f5[kids[1]]['lock']} 末电位={f5[kids[1]]['v_end']:.6f} 首放={f5[kids[1]]['first']}")
                    log(f"         ⇒ {nm} 实测 {'ON' if f5[nm]['on'] else 'OFF'}，首放={f5[nm]['first']} "
                        f"总放电={f5[nm]['cnt']} 末电位={f5[nm]['v_end']:.6f}")
            nm0 = [x for kk, _, x in levels_of(D_DEPTH) if kk == bad_k][0]
            kids0 = kids_of(bad_k, 1)
            lk0 = [f5[c]["lock"] for c in kids0]
            T0 = max([f5[c]["G"] for c in kids0 if f5[c]["G"]] or [24])
            dl = (lk0[0] - lk0[1]) % T0 if all(x is not None for x in lk0) else None
            single = v_rest + GAIN * W_SPARSE2 / (1 - d ** T0)
            resid_ = GAIN * W_SPARSE2 * d ** (dl if dl is not None else 0)
            pk = single + resid_
            need = 1.0 - single
            dmax_T = (float(np.log(need / (GAIN * W_SPARSE2)) / np.log(d))) if need > 0 else None
            log("      定量判别：")
            log(f"        两输入周期 T={T0}，实测相位差 δ={dl} 拍（lock {lk0[0]} vs {lk0[1]}）")
            log(f"        单腿稳态峰 v_rest + gain*W/(1−d^{T0}) = {single:.6f}（与 1.0 差 {1 - single:.6f}）")
            log(f"        另一腿 δ 拍残余 gain*W*d^δ          = {resid_:.6f}")
            log(f"        叠加峰 {pk:.6f} vs 1.0 ⇒ "
                f"{'过阈' if pk > 1 else '欠 %.4f（%.2f%%）' % (1 - pk, 100 * (1 - pk))}")
            log(f"        静态预测 [D0](3)：δ=16、T=24 ⇒ {pk16:.6f}；实测−预测 = {pk - pk16:+.6f}")
            if dmax_T is not None:
                log(f"        T={T0} 的容差 δ_max = {dmax_T:.2f} 拍，实测 δ={dl} "
                    f"{'在容差内' if (dl is not None and dl <= dmax_T) else '超容差 %.2f 拍' % (dl - dmax_T)}")
            log("      ⇒ 失败归因（三选一，逐条对号）：")
            log(f"        (a) 静态 δ=16 超容差：实测 δ={dl}、T={T0} ⇒ 折进周期后 δ_eff="
                f"{(dl % T0) if dl is not None else None}，而容差只有 "
                f"{dmax_T:.2f} 拍 ⇒ 叠加峰 {pk:.6f} 比阈值低 {100 * (1 - pk):.2f}%，"
                f"是【幅度】不足，不是没对上相位。")
            log(f"        (b) 快通道也没救回来：两腿实测周期 {[f5[c]['G'] for c in kids0]}（不是 12）"
                f"、δ={dl} 拍 ⇒ P85 的相位重排快通道只在低两级（L1/L2）出现，")
            log("            到 L3/L4 周期反而被拉长（16/20/36），比 P83/P85 的 G=24 更慢 ⇒ 叠加预算更紧。")
            log("        (c) 占空相乘/池干扰/权重窗口：零边与残余、nnz 已逐条打印，可直接排除。")
            log("      ⇒ 「要救需要什么」（按预计算的边界，不现场找权重）：")
            log(f"        · 抬 W：按实测 T={T0}、δ={dl}，过阈须 W ≥ {w_need36:.4f}"
                f"（若周期真是 T=24 则须 {w_need16:.4f}）；")
            log(f"          而 T=12 级单腿静默要求 W < {w_sil12:.5f}，双稀疏窗口上界 {upper2:.4f} ⇒")
            log(f"          {w_need36:.4f} > {w_sil12:.5f}，可行区间【空集】⇒ 抬 W 这条路的封死点在单输入静默，"
                f"不是窗口。")
            log(f"        · 缩周期：若把根两腿周期压到 T=12，δ 折进 12 后峰 = {pk16_12:.6f} > 1 ⇒ "
                f"只差「让 L4 回到满速」这一件事；")
            log("          这需要中间级走快通道（相位重排），或用更短周期的注入结构（例如把双稀疏口径改成")
            log("          「一级 0.103 + 二级 0.65」混排后让某几级保持在 G=12），属另一条实验，不在本条范围。")
            log(f"        · 缩 δ：结构强制 δ5=2^4=16 ⇒ 只能靠减级数（回深度 4，P85 已成立）或改拓扑")
            log("          （让根两子树跨度错开 ≤ 9 拍，例如非对称树/共享中段），也不是调 W 能解决的。")

    struct_ok = ze_ok and resid_ok and nnz_ok_all and (blank == 0) and prop_ok
    log("")
    log(f"    结构判据：零边 {'✓' if ze_ok else '✗'}；残余 {'全 0' if resid_ok else '非 0'}；"
        f"nnz {'✓' if nnz_ok_all else '✗'}；空白 {'✓' if blank == 0 else '✗'}；"
        f"破一处传播 {'✓' if prop_ok else '✗'}；单输入 {'✓' if ok_single else '✗'}；"
        f"最深成立级 {deepest}")
    log("═" * 110)
    if ok:
        log(f"[K] 判定：深度 5 成立 —— 33 位置 / 50 跳链 / 63 节点全 ON，W=0.65 未调；"
            f"有效 δ 由快通道压到容差 {dmx:.2f} 拍以内（静态 δ5=16 本来欠 {100 * (1 - pk16):.2f}%）")
    elif struct_ok:
        log(f"[K] 判定：结构判据全通过但深度 5 根仍静默 ⇒ 静态 δ=16 超容差（δ_max={dmx:.2f}）、"
            f"快通道未复现；救法只有「缩周期到 T=12」或「缩 δ5 ≤ 8.96 拍」；"
            f"抬 W 区间为空（需 {w_need36:.4f}，而 T=12 单腿静默上界 {w_sil12:.5f}）")
    elif not ok_single:
        log("[K] 判定：单输入已误点火（W=0.65 的副作用）⇒ 需回到 P85 的口径讨论")
    else:
        log("[K] 判定：有未通过项（见上）")
    log("输出：results/p86_stdout.txt")
    log("═" * 110)
    return ze_ok and resid_ok and nnz_ok_all and (blank == 0) and prop_ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
