"""P63：选择网络的噪声基线 —— P43 四选一 argmax 网络在 amp ∈ {0, 0.05, 0.1} 下的准确率边界

本实验是**基线测量**：现存的 argmax 网络（两级 AND，M 层双连续 0.103 / A 层连续 0.103 +
稀疏 0.56，**无否决腿**）在噪声下 24 组还剩几组对？失真先从哪个子层开始？不改任何机制、
不加任何新参数、不做参数搜索。

网络：P43 原样重建（20 节点 = 12 比较器 + 4 M + 4 A；52 边 = 12×3 + 4×2 + 4×2）
    读出节点一律取 P43 日志中实测的那 20 个（results/p43_argmax.log），保证逐边同构；
    脚本内仍重跑 P43 的确定性贪心选点做交叉校验（同一 W0 ⇒ 应完全一致）。
    接线：build_spec 逐行照抄 P43。
    C_ab = 比较器(set E[pos(a)] +60, reset E[pos(b)] −60, 自持 +30)  ⇒ ON ⟺ pos(a)>pos(b)
    M_a  = C_a{o0} ∧ C_a{o1}   每路 0.103（双连续源）
    A_a  = M_a(0.56 稀疏路) ∧ C_a{o2}(0.103 连续路)

噪声语义（brain.py step() 实读，P42 已确认）：
    v ← v*decay + gain*ΣW*s + tonic  之后
    v += (rng.random(n) < noise_hz*dt) * noise_amp   dt=0.020
    ⇒ 单次事件恰加 +amp（在判阈 v≥1 之前）；noise_hz=1.2 ⇒ p=0.024/拍/神经元
    ⇒ reset(seed=11) 重启噪声流 ⇒ 同一 seed 下三档的噪声事件位置完全相同、只差幅值（可比）

设计（24 组 × 3 档 = 72 次仿真 + 3 次空白）：
    每档先跑一次空白对照（同一 g01 接线、无刺激）；再跑 24 组（刺激 E0 前 150 步，STEPS=320）
    每条接线的 W 只写一次盘，同一 fb 上依次跑三档（噪声幅值每次 run 前设，run_case 内 reset(seed=11)）

判据
  1 amp=0：预测 argmax 24/24 + one-hot 24/24（回归；不过 ⇒ 先查接线）
  2 三档 × 24 组准确率表（核心：现状的噪声边界）
  3 失真分层：比较器层（前提）/ M 层 AND / A 层混合 AND —— 每档首先翻的是哪层
  4 one-hot 破坏：≥2 个 A 块同时 ON 的情形单独统计（比 argmax 错更严重）；0 ON 也统计
  5 空白对照三档：全脑放电、判定层 20 节点是否被点着
  6 nnz 自检（base+52）、CSC 回读

硬约束：只写 src/build/p63_argnoise.py、results/p63_argnoise.log、data/fly-data-argnoise/；
        不碰其他 data 目录；不改 docs；不 commit；一次跑完。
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
DARGN = os.path.join(ROOT, "data", "fly-data-argnoise")         # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p63_argnoise.log")
P43_LOG = os.path.join(ROOT, "results", "p43_argmax.log")

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220               # 观察窗 t≥220（STEPS=320）
TRACE_N = 30

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0               # 比较器置位（P31/P32/P34/P37 已验证，照用）
W_RST = -60.0              # 比较器复位
W_SELF = 30.0              # 比较器自持
W_AND = 0.103              # 双连续源 AND 每路 / A 层连续源路
W_SPARSE = 0.56            # 稀疏源(周期 12) → AND（P37 解析窗口 [0.4241,0.7025) 中值）

BASE_NNZ = 25582997
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

LABELS = ["W", "X", "Y", "Z"]
PAIRS6 = [("W", "X"), ("W", "Y"), ("W", "Z"), ("X", "Y"), ("X", "Z"), ("Y", "Z")]
CMP_NAMES = [f"C{a}{b}" for a in LABELS for b in LABELS if a != b]
M_NAMES = [f"M{a}" for a in LABELS]
A_NAMES = [f"A{a}" for a in LABELS]
NAMES = CMP_NAMES + M_NAMES + A_NAMES

POS_SET = [4, 8, 12, 16]
GROUPS = [dict(idx=i, pos=dict(zip(LABELS, p)))
          for i, p in enumerate(permutations(POS_SET, 4), 1)]

# P43 实测的 20 个读出节点（results/p43_argmax.log）—— 接线以这份为准，保证与 P43 逐边同构
REF_NODES = {
    "CWX": 57992, "CWY": 59172, "CWZ": 107838, "CXW": 120897,
    "CXY": 113652, "CXZ": 84132, "CYW": 86268, "CYX": 119039,
    "CYZ": 106900, "CZW": 108827, "CZX": 84650, "CZY": 53633,
    "MW": 59574, "MX": 112513, "MY": 113482, "MZ": 116773,
    "AW": 59391, "AX": 63057, "AY": 72278, "AZ": 111375,
}

# 三档噪声（P52/P55/P57/P60/P61/P62 同口径：hz=1.2 ⇒ p=0.024/拍/神经元）
NOISE = [
    (0.00, 0.0, "零噪声基线（回归档）"),
    (0.05, 1.2, "P57 层1/层3 首失真档"),
    (0.10, 1.2, "P39 空白点火档 / P55 训练噪声档"),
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


def onoff(x):
    return "ON " if x else "OFF"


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
    log(f"        加载 {tag} 用时 {time.time() - t0:.1f}s  n={fb.n:,}  nnz={fb.weights.size:,}  "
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
        return dict(G=None, lock=None, stable_n=0, gaps=[])
    G = g[-1]
    j = len(g) - 1
    while j >= 0 and g[j] == G:
        j -= 1
    return dict(G=int(G), lock=int(ts[j + 1]), stable_n=len(g) - 1 - j,
                gaps=sorted(set(g)))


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


def run_case(fb, stim_nodes, watch, vw_names, vw_ids):
    """跑 STEPS 步。噪声档必须在调用前设 fb.noise_amp/noise_hz；reset(seed=11) 固定噪声流。
    vmax 在 step() 之后取（放电节点已被归零）⇒ 记录的是「末窗静默峰值」。"""
    fb.gain = float(GAIN)
    fb.reset(seed=11)
    stim = np.asarray(stim_nodes, dtype=np.int64) if stim_nodes else None
    watch = list(watch)
    wset = set(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    per_step = []
    total = 0
    vb = fb.v
    vw = np.asarray(vw_ids, dtype=np.int64)
    vmax = np.full(len(vw), -1e9, dtype=np.float64)
    t0 = time.time()
    for t in range(STEPS):
        if stim is not None and t < STIM_STEPS:
            fb.stimulate(stim, DRIVE)
        fired = np.asarray(fb.step()).ravel()
        total += int(fired.size)
        if t >= LATE_T:
            np.maximum(vmax, np.asarray(vb.ravel()[vw], dtype=np.float64), out=vmax)
        if fired.size:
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
    v_end = {n: float(np.asarray(vb[n]).ravel()[0]) for n in watch}
    return dict(total=total, counts=counts, first=first, times=times, per_step=per_step,
                v=v_end, vmax={nm: float(vmax[i]) for i, nm in enumerate(vw_names)},
                secs=time.time() - t0)


# ────────────────────────────────────────────────────────── 语义推演
def block_inputs(a):
    """M 层吃前两个其余标签，直连第三个：W→(X,Y)|(Z)  X→(W,Y)|(Z)  Y→(W,X)|(Z)  Z→(W,X)|(Y)。"""
    others = [b for b in LABELS if b != a]
    return others[0], others[1], others[2]


def expect_row(g):
    pos = g["pos"]
    cmp_exp = {f"C{a}{b}": pos[a] > pos[b] for a in LABELS for b in LABELS if a != b}
    m_exp, a_exp = {}, {}
    for a in LABELS:
        o0, o1, o2 = block_inputs(a)
        m_exp[f"M{a}"] = cmp_exp[f"C{a}{o0}"] and cmp_exp[f"C{a}{o1}"]
        a_exp[f"A{a}"] = m_exp[f"M{a}"] and cmp_exp[f"C{a}{o2}"]
    truth = max(LABELS, key=lambda a: pos[a])
    return dict(cmp=cmp_exp, M=m_exp, A=a_exp, truth=truth)


def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P63  选择网络的噪声基线：P43 四选一 argmax（20 节点 / 52 边，无否决腿）在 amp ∈ {0,0.05,0.1}")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("测现状、不改机制、零新参数：24 组 × 3 档 + 每档一次空白对照")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-argnoise（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DARGN):
        for _ in range(5):
            try:
                shutil.rmtree(DARGN)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-argnoise")
    os.makedirs(DARGN, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DARGN, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DARGN, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DARGN, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DARGN)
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

    # ─────────────────────────────── [B] 选读出节点（P43 同款确定性贪心）+ 与 P43 日志交叉校验
    n_need = len(NAMES)
    log(f"\n[B] 读 {n_need} 个读出节点：重跑 P43 的确定性贪心，与 P43 日志（REF_NODES）交叉校验")
    with np.load(os.path.join(DARGN, "brain.npz")) as meta:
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
    safe, unsafe = [], 0
    for c in cand:
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
        if mx < 0.130:                       # (1-v_rest)/K = 0.137564 的安全上界留 5% 余量
            wmax_out[c] = mx
            safe.append(c)
        else:
            unsafe += 1
    safe.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
    log(f"    {CELL_TYPE} {len(members):,} 个；剔除有原生边 {n_clash:,} 个；合格 {len(cand):,} 个；"
        f"其中 max|w_out|<0.130 的 {len(safe):,} 个（另 {unsafe} 个出权过大）")

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    def greedy(order):
        picked = []
        for c in order:
            if all(free_between(c, p) for p in picked):
                picked.append(c)
                if len(picked) == n_need:
                    break
        return picked

    picked = greedy(safe)
    how = "确定性贪心（P43 选法）"
    if len(picked) < n_need:
        rng = np.random.default_rng(7)
        for k in range(300):
            order = list(safe)
            rng.shuffle(order)
            gp = greedy(order)
            if len(gp) == n_need:
                picked = gp
                how = f"随机重启第 {k + 1} 次（选法不变）"
                break
    recomputed = {nm: int(v) for nm, v in zip(NAMES, picked)} if len(picked) == n_need else {}
    diff = [nm for nm in NAMES if recomputed.get(nm) != REF_NODES[nm]]
    log(f"    重算凑齐方式：{how}  与 P43 日志节点表一致：{len(diff) == 0}  "
        f"{'✓' if not diff else '✗ 差异 ' + str(diff)}")
    NODE = dict(REF_NODES)                   # 接线一律用 P43 日志中的 20 个节点（逐边同构）
    log("    ⇒ 接线使用 P43 日志中的 20 个节点（与 P43 逐边同构；重算仅作校验）")
    for nm in NAMES:
        c = NODE[nm]
        log(f"    ⇒ {nm:<4s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}（单步注入 {GAIN * wmax_out.get(c, 0.0):.6f}）")
    pair_free = all(free_between(NODE[NAMES[i]], NODE[NAMES[j]])
                    for i in range(n_need) for j in range(i + 1, n_need))
    log(f"    {n_need} 节点两两无原生边：{'✓' if pair_free else '✗'}")

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DARGN, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank0 = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步（噪声 0）：全脑放电 {blank0:,}  "
        f"{'✓ 基线静默' if blank0 == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[NODE["MW"]]).ravel()[0])
    log(f"        静息：解析 v_rest=tonic/(1-decay) = {v_rest:.6f}  实测 v[MW] {v_meas:.6f}")
    del fb
    gc.collect()

    d = decay
    K = GAIN / (1 - decay)

    def vss(W):
        return v_rest + K * W

    w_single = (1 - decay - tonic) / GAIN

    def n_fire(w_sum):
        ss = vss(w_sum)
        if ss <= 1.0:
            return None
        return int(np.ceil(np.log(1 - 1.0 / ss) / np.log(d) - 1e-9))

    # ─────────────────────────────── [D] 噪声下的解析边界（先写日志，再跑）
    log("\n" + "═" * 104)
    log("[D] 噪声下的解析边界（写在任何一次仿真之前；全部由已验证的 v_rest / K / 权重算出，零新参数）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic   decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest={v_rest:.6f}   K=gain/(1-decay)={K:.6f}   单路跨阈 w>{w_single:.6f}")
    log("")
    peak_sparse = None
    e_coef = GAIN * d ** 12 / (1 - d ** 13)
    v_peak_sparse = v_rest + (GAIN + d * e_coef) * W_SPARSE
    log(f"    稀疏单路（A 层：M 在跑、连续路 OFF）周期轨道峰值 = v_rest + (gain+decay*e)*W_SPARSE")
    log(f"        e = gain*decay^12/(1-decay^13) = {e_coef:.6f} ⇒ 峰值 {v_peak_sparse:.6f}"
        f"   余量 {1 - v_peak_sparse:.6f}")
    log(f"    连续单路（M 层单腿 / A 层连续腿）稳态 v_ss({W_AND:g}) = {vss(W_AND):.6f}"
        f"   余量 {1 - vss(W_AND):.6f}")
    log(f"    双连续（M 双腿，正常机理）v_ss({2 * W_AND:g}) = {vss(2 * W_AND):.6f}"
        f"   周期 {n_fire(2 * W_AND)} 拍 ⇒ 正常 ON 块占空 ~{100 / n_fire(2 * W_AND):.0f}%")
    log(f"    比较器 OFF 静息 v_rest={v_rest:.6f}  余量 {1 - v_rest:.6f}"
        f"（ON 态自持 v_ss({W_SELF:g})={vss(W_SELF):.2f} ⇒ duty≡1）")
    log("")

    def n_cons_plain(amp, v0):
        """无输入节点（比较器 OFF）从 v0 起连续 n 次 +amp 后首次 v≥1。"""
        v, n = v0, 0
        while v < 1.0 and n < 400:
            v = v * d + tonic + amp
            n += 1
        return n if v >= 1.0 else None

    def n_cons_input(W, amp):
        """有连续输入节点（稳态 v_ss(W)）连续 n 次 +amp 后首次 v≥1。"""
        v, n = vss(W), 0
        base = tonic + K * W
        while v < 1.0 and n < 400:
            v = v * d + base + amp
            n += 1
        return n if v >= 1.0 else None

    p_ev = 0.024
    log("    噪声 p = hz*dt = 1.2*0.020 = 0.024/拍/神经元；单次事件恰加 +amp（判阈前）")
    log("    各子层「连续 n 发才跨阈」与跨阈所需连发数（决定性判据：n=1 一次事件即翻）")
    log(f"      {'子层':<40s}{'余量':>10s}" + "".join(f"{f'amp={a:g}':>22s}" for a, _, _ in NOISE[1:]))
    rows = [
        ("A 层 稀疏单路（M 跑、连续路 OFF）", 1 - v_peak_sparse, None),
        ("M 层 单腿 / A 层 连续单腿", 1 - vss(W_AND), "input"),
        ("比较器层 OFF（前提层）", 1 - v_rest, "plain"),
    ]
    lay = {}
    for nm, margin, kind in rows:
        cells = []
        for amp, _, _ in NOISE[1:]:
            if kind == "input":
                n = n_cons_input(W_AND, amp)
            elif kind == "plain":
                n = n_cons_plain(amp, v_rest)
            else:
                n = 1 if v_peak_sparse + amp >= 1.0 else None
            if n is None:
                cells.append(f"{'永不':>22s}")
                lay.setdefault(nm, {})[amp] = None
            else:
                cells.append(f"{n:>3d} 发 (p={p_ev ** n:.1e})".rjust(22))
                lay.setdefault(nm, {})[amp] = n
        log(f"      {nm:<40s}{margin:>10.6f}" + "".join(cells))
    log("")
    log("    ⇒ 失真分层预测（余量越小越先翻）")
    log(f"        ① A 层稀疏单路：余量 {1 - v_peak_sparse:.6f} < 0.05 ⇒ amp=0.05 起**单发即翻**"
        f"（{v_peak_sparse:.4f}+0.05={v_peak_sparse + 0.05:.4f}>1）")
    log(f"        ② M 层单腿 / A 层连续单腿：余量 {1 - vss(W_AND):.6f} ⇒ amp=0.05 需连发 "
        f"{lay['M 层 单腿 / A 层 连续单腿'][0.05]}、amp=0.1 单发即翻")
    log(f"        ③ 比较器层（前提）：余量 {1 - v_rest:.6f} ⇒ amp=0.05 需连发 "
        f"{lay['比较器层 OFF（前提层）'][0.05]}、amp=0.1 需连发 {lay['比较器层 OFF（前提层）'][0.1]}")
    log("        ④ 反向风险（噪声把正常 ON 块打灭）：ON 块 v_ss≫1、比较器自持 v_ss≈50 ⇒ 打不灭；")
    log("           噪声只会造成**假 ON**，不会造成假 OFF ⇒ 失效方向是单向的（one-hot 被撑破）")
    log("        ⑤ 一旦比较器被假点亮，自持 +30 把它永久锁存（v_ss≈50）⇒ 该组此后全线错，不可恢复")
    log("")

    watch_all = E + list(I_LIST) + [NODE[nm] for nm in NAMES]
    vw_ids = [NODE[nm] for nm in NAMES]

    # ─────────────────────────────── [E] 期望表 + 每块输入模式（决定谁是噪声靶）
    log("\n" + "═" * 104)
    log("[E] 24 组期望表（P43 原样：C_ab ON ⟺ pos(a)>pos(b)；A_a ON ⟺ a 最大）+ 每块输入模式与噪声余量")
    log("═" * 104)
    hdr6 = "".join(f"{f'C{a}{b}':>5s}" for a, b in PAIRS6)
    hdrA = "".join(f"{n:>5s}" for n in A_NAMES)
    log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrA} │"
        f"{'真值':>4s} {'噪声靶（余量<0.06 的假块）':<28s}")
    onehot_ok = True
    for g in GROUPS:
        x = expect_row(g)
        g["exp"] = x
        modes = {}
        for a in LABELS:
            o0, o1, o2 = block_inputs(a)
            m_on = x["M"][f"M{a}"]
            c_on = x["cmp"][f"C{a}{o2}"]
            if m_on and c_on:
                modes[f"A{a}"] = ("双路(正常 ON)", 1.0 - vss(2 * W_AND))
            elif m_on:
                modes[f"A{a}"] = ("稀疏单路", 1.0 - v_peak_sparse)
            elif c_on:
                modes[f"A{a}"] = ("连续单腿", 1.0 - vss(W_AND))
            else:
                modes[f"A{a}"] = ("全无", 1.0)
        g["modes"] = modes
        targets = [f"{k}({v[0]},{v[1]:.4f})" for k, v in modes.items()
                   if v[1] < 0.06 and v[0] != "双路(正常 ON)"]
        g["targets"] = targets
        p = g["pos"]
        row6 = "".join(f"{onoff(x['cmp'][f'C{a}{b}']):>5s}" for a, b in PAIRS6)
        rowA = "".join(f"{onoff(x['A'][f'A{a}']):>5s}" for a in LABELS)
        n_on = sum(1 for a in LABELS if x["A"][f"A{a}"])
        if n_on != 1:
            onehot_ok = False
        log(f"  g{g['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowA} │"
            f"{x['truth']:>4s} {' '.join(targets) if targets else '—':<28s}")
    n_sparse = sum(1 for g in GROUPS for k, v in g["modes"].items() if v[0] == "稀疏单路")
    n_cont = sum(1 for g in GROUPS for k, v in g["modes"].items() if v[0] == "连续单腿")
    log(f"\n    期望 one-hot 24/24：{'✓（结构保证）' if onehot_ok else '✗ 推演异常'}")
    log(f"    噪声靶统计：稀疏单路（余量 {1 - v_peak_sparse:.4f}）{n_sparse} 块／"
        f"连续单腿（余量 {1 - vss(W_AND):.4f}）{n_cont} 块／24 组 × 4 块 = 96 块"
        f"（其余为正常 ON 块或全无块）")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（P43 原样，零新参数）")
    log("═" * 104)
    log(f"    L1 比较器 ×12  W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}")
    log(f"    L2 M 层每路 {W_AND:g}（双连续源）")
    log(f"    L3 A 层 连续路 {W_AND:g} + 稀疏路 {W_SPARSE:g}")
    log(f"    L4 噪声      单次事件 +amp（判阈前）；p=0.024/拍/神经元；三档 amp = "
        + " / ".join(f"{a:g}" for a, _, _ in NOISE))
    log(f"    时序        观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 ≥1")
    log("    边数        12×3 + 4×2 + 4×2 = 52（全部为新增对）")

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
            o0, o1, o2 = block_inputs(a)
            spec += [
                (NODE[f"C{a}{o0}"], NODE[f"M{a}"], W_AND, f"C{a}{o0} → M{a} {W_AND:g}（一级双连续源）"),
                (NODE[f"C{a}{o1}"], NODE[f"M{a}"], W_AND, f"C{a}{o1} → M{a} {W_AND:g}"),
                (NODE[f"M{a}"], NODE[f"A{a}"], W_SPARSE, f"M{a} → A{a} {W_SPARSE:g}（稀疏源路）"),
                (NODE[f"C{a}{o2}"], NODE[f"A{a}"], W_AND, f"C{a}{o2} → A{a} {W_AND:g}（连续源路）"),
            ]
        return spec

    # ─────────────────────────────── [G] 空白对照（三档）+ 24 组 × 三档
    log("\n" + "═" * 104)
    log("[G] 空白对照（每档一次，g01 接线、不刺激）+ 24 组 × 三档 {" + ", ".join(f"{a:g}" for a, _, _ in NOISE) + "}")
    log("═" * 104)
    blanks = {}
    stats = {}
    nnz_all_ok = True
    csc_all_ok = True
    g0 = GROUPS[0]

    for g in GROUPS:
        spec_raw = build_spec(g)
        spec, merged = dedupe_spec(spec_raw)
        log(f"\n  ── 组{g['idx']:02d}  W=E{g['pos']['W']} X=E{g['pos']['X']} "
            f"Y=E{g['pos']['Y']} Z=E{g['pos']['Z']}  真值={g['exp']['truth']}  "
            f"期望唯一 ON = A{g['exp']['truth']}")
        for pre, post, w, labs in merged:
            log(f"     ⚠ 合并同 (post,pre) 的边：{labs} ⇒ W[{post}, {pre}] 净 {w:+g}")
        n_dup = len(merged)
        if g["idx"] == 1:
            for pre, post, w, lab in spec:
                old = edge_val(W0, pre, post)
                log(f"     接线 {lab:<58s} W[{post}, {pre}] += {w:+g}"
                    f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        else:
            log(f"     接线 {len(spec)} 条（g01 已逐条打印，其余组同构：仅 E 索引按 pos 换位）"
                f"  同 (post,pre) 合并 {n_dup} 次")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new) and (n_new == 52)
        nnz_all_ok = nnz_all_ok and nnz_ok
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DARGN, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 E0(#{E[0]}) × {DRIVE:g}（前 {STIM_STEPS} 步）")
        fb = load_fb(DARGN, f"组{g['idx']:02d}")
        bad = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            want = (edge_val(W0, pre, post) or 0.0) + w
            if not (isinstance(got, float) and abs(got - want) < 1e-4):
                bad.append((lab, got, want))
        csc_ok = not bad
        csc_all_ok = csc_all_ok and csc_ok
        log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if csc_ok else '✗ ' + str(bad)}")

        for li, (amp, hz, why) in enumerate(NOISE):
            fb.noise_amp = float(amp)
            fb.noise_hz = float(hz)
            if g["idx"] == 1:
                rb = run_case(fb, [], watch_all, NAMES, vw_ids)
                late_all = {nm: sum(1 for t in rb["times"][NODE[nm]] if t >= LATE_T) for nm in NAMES}
                n_touch = sum(1 for nm in NAMES if late_all[nm] > 0)
                blanks[li] = dict(amp=amp, hz=hz, why=why, total=rb["total"],
                                  late=late_all, n_touch=n_touch,
                                  duty_all=sum(late_all.values()), secs=rb["secs"],
                                  vmax=rb["vmax"])
                log(f"     ── 空白对照 amp={amp:g} hz={hz:g}（{why}）：全脑 {rb['total']:,} 发  "
                    f"判定层 20 节点末窗被点着 {n_touch}/20（合计 {sum(late_all.values())} 发）  "
                    f"耗时 {rb['secs']:.1f}s")
                if rb["total"]:
                    log(f"        空白本底详情：20 节点各自末窗发数 "
                        + " ".join(f"{nm}={late_all[nm]}" for nm in NAMES)
                        + f"；全脑其它节点 {rb['total'] - sum(rb['counts'][NODE[nm]] for nm in NAMES):,} 发")
                    log(f"        判定层末窗峰值 " + " ".join(
                        f"{nm}={b_v:.3f}" for nm, b_v in rb["vmax"].items()))
            r = run_case(fb, [E[0]], watch_all, NAMES, vw_ids)
            late = {nm: sum(1 for t in r["times"][NODE[nm]] if t >= LATE_T) for nm in NAMES}
            meas = {nm: late[nm] > 0 for nm in NAMES}
            x = g["exp"]
            on_blocks = [a for a in LABELS if meas[f"A{a}"]]
            pred = on_blocks[0] if len(on_blocks) == 1 else None
            one_hot = (len(on_blocks) == 1)
            cmp_bad = [k for k in CMP_NAMES if meas[k] != x["cmp"][k]]
            m_bad = [k for k in M_NAMES if meas[k] != x["M"][k]]
            a_bad = [k for k in A_NAMES if meas[k] != x["A"][k]]
            m_bad_pre_ok = [k for k in m_bad if not cmp_bad]
            a_bad_m_ok = [k for k in a_bad if not m_bad]
            pure_a = []
            for k in a_bad_m_ok:
                a = k[1]
                o2 = block_inputs(a)[2]
                if meas[f"C{a}{o2}"] == x["cmp"][f"C{a}{o2}"]:
                    pure_a.append(k)
            e_sum = sum(r["counts"][e] for e in E)
            i_sum = sum(r["counts"][i] for i in I_LIST)
            n_sum = sum(r["counts"][n] for n in NODE.values())
            resid = r["total"] - e_sum - i_sum - n_sum
            stats[(g["idx"], li)] = dict(
                g=g, amp=amp, hz=hz, late=late, meas=meas, on_blocks=on_blocks, pred=pred,
                one_hot=one_hot, ok_pred=(pred == x["truth"]), truth=x["truth"],
                cmp_bad=cmp_bad, m_bad=m_bad, a_bad=a_bad, m_bad_pre_ok=m_bad_pre_ok,
                a_bad_m_ok=a_bad_m_ok, pure_a=pure_a, total=r["total"], resid=resid,
                vmax=r["vmax"], v_end=r["v"], secs=r["secs"], per_step=r["per_step"],
                first=r["first"], times=r["times"], counts=r["counts"])
            astr = "".join(f"{'█' if meas[f'A{a}'] else '·'}" for a in LABELS)
            cstr = "".join(f"{'█' if meas[k] else '·'}" for k in CMP_NAMES)
            log(f"     amp={amp:g}  pred={pred if pred else ('多块' if on_blocks else '全灭'):<3s} "
                f"truth={x['truth']}  {'✓' if pred == x['truth'] else '✗'}  "
                f"one-hot {'✓' if one_hot else '✗'}  nON={len(on_blocks)}  "
                f"A[{astr}] 末窗 {[late[f'A{a}'] for a in LABELS]}  M 末窗 {[late[f'M{a}'] for a in LABELS]}")
            log(f"            C[{cstr}]  全脑 {r['total']:,}  链外残余 {resid:,}  耗时 {r['secs']:.1f}s"
                + (f"  失配 C{cmp_bad} M{m_bad} A{a_bad}" if (cmp_bad or m_bad or a_bad) else "  20 节点全对"))
        del fb
        gc.collect()

    # ─────────────────────────────── [H] 结果表
    log("\n" + "═" * 104)
    log("[H] 结果表（三档 × 24 组；6 比较器[任务书子集] + 4 argmax 块 + 预测/真值/one-hot + 各块末窗）")
    log("═" * 104)
    hit_pred = {}
    hit_onehot = {}
    for li, (amp, hz, why) in enumerate(NOISE):
        log(f"\n  ── amp={amp:g} hz={hz:g}（{why}）")
        log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrA} │"
            f"{'nON':>4s} {'真值':>4s} {'预测':>5s} {'✓':>2s} │"
            f"{'AW末窗':>7s}{'AX':>4s}{'AY':>4s}{'AZ':>4s} │{'M末窗':>14s}")
        hp = ho = 0
        for g in GROUPS:
            s = stats[(g["idx"], li)]
            x, p, m = g["exp"], g["pos"], s["meas"]
            row6 = "".join(f"{onoff(m[f'C{a}{b}']):>5s}" for a, b in PAIRS6)
            rowA = "".join(f"{onoff(m[f'A{a}']):>5s}" for a in LABELS)
            hp += 1 if s["ok_pred"] else 0
            ho += 1 if s["one_hot"] else 0
            mw = ",".join(f"{s['late'][f'M{a}']:>2d}" for a in LABELS)
            log(f"  g{g['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowA} │"
                f"{len(s['on_blocks']):>4d} {x['truth']:>4s} "
                f"{s['pred'] if s['pred'] else '—':>5s} {'✓' if s['ok_pred'] else '✗':>2s} │"
                f"{s['late']['AW']:>7d}{s['late']['AX']:>4d}{s['late']['AY']:>4d}{s['late']['AZ']:>4d} │"
                f"{mw:>14s}")
        hit_pred[li] = hp
        hit_onehot[li] = ho
        log(f"  ⇒ amp={amp:g}：argmax {hp}/24   one-hot {ho}/24")

    log("\n  ── 核心：三档 × 24 组 准确率表（✓=argmax 对且 one-hot；✗pred=argmax 错；"
        "✗2=≥2 块 ON；✗0=0 块 ON）")
    hdrl = "".join(f"{f'g{g['idx']:02d}':>5s}" for g in GROUPS)
    log(f"  {'amp':<8s}{hdrl}│{'argmax':>9s}{'one-hot':>9s}")
    for li, (amp, hz, why) in enumerate(NOISE):
        cells = []
        for g in GROUPS:
            s = stats[(g["idx"], li)]
            if s["ok_pred"] and s["one_hot"]:
                cells.append(f"{'✓':>5s}")
            elif len(s["on_blocks"]) >= 2:
                cells.append(f"{'✗2':>5s}")
            elif len(s["on_blocks"]) == 0:
                cells.append(f"{'✗0':>5s}")
            else:
                cells.append(f"{'✗p':>5s}")
        log(f"  {f'{amp:g}':<8s}{''.join(cells)}│{f'{hit_pred[li]}/24':>9s}{f'{hit_onehot[li]}/24':>9s}")

    # ─────────────────────────────── [I] one-hot 破坏统计
    log("\n" + "═" * 104)
    log("[I] one-hot 破坏统计（≥2 块同时 ON 单独统计 —— 比 argmax 错更严重；0 块 ON 也列）")
    log("═" * 104)
    for li, (amp, hz, why) in enumerate(NOISE):
        multi = [g["idx"] for g in GROUPS if len(stats[(g["idx"], li)]["on_blocks"]) >= 2]
        zero = [g["idx"] for g in GROUPS if len(stats[(g["idx"], li)]["on_blocks"]) == 0]
        log(f"  amp={amp:g}：≥2 块 ON {len(multi):>2d}/24 组 {multi if multi else ''}")
        log(f"           0 块 ON   {len(zero):>2d}/24 组 {zero if zero else ''}")
        for gi in multi:
            s = stats[(gi, li)]
            g = GROUPS[gi - 1]
            log(f"      g{gi:02d} amp={amp:g} ON 块 {s['on_blocks']}（真值 {s['truth']}）"
                f"  末窗 {[s['late'][f'A{a}'] for a in LABELS]}  末电位 "
                + " ".join(f"{f'A{a}'}={s['v_end'][f'A{a}']:.4f}" for a in s["on_blocks"]))
    log("\n  假 ON 块的输入模式核对（是不是「靶」块：稀疏单路 / 连续单腿）")
    for li, (amp, hz, why) in enumerate(NOISE):
        for g in GROUPS:
            s = stats[(g["idx"], li)]
            for a in LABELS:
                k = f"A{a}"
                if s["meas"][k] and not g["exp"]["A"][k]:
                    mode, margin = g["modes"][k]
                    o0, o1, o2 = block_inputs(a)
                    log(f"      g{g['idx']:02d} amp={amp:g} {k} 假 ON：模式={mode} 余量={margin:.4f}  "
                        f"M{a}={onoff(s['meas'][f'M{a}'])} C{a}{o2}={onoff(s['meas'][f'C{a}{o2}'])}  "
                        f"末窗 {s['late'][k]}  末窗静默峰值 {s['vmax'][k]:.6f}（解析 "
                        + (f"{v_peak_sparse:.6f}" if mode == "稀疏单路" else
                           f"{vss(W_AND):.6f}" if mode == "连续单腿" else "—") + "）"
                        f"  {'单发越阈' if s['vmax'][k] + amp >= 1.0 else '需连发'}")

    # ─────────────────────────────── [J] 失真分层
    log("\n" + "═" * 104)
    log("[J] 失真分层：比较器层（前提）/ M 层 AND / A 层混合 AND —— 每档首先翻的是哪层")
    log("═" * 104)
    log(f"  {'amp':<7s}{'C 错组':>7s}{'C 错节点':>9s}{'M 错组(前提对)':>15s}{'M 错节点':>9s}"
        f"{'A 错组(M 对)':>13s}{'A 错节点':>9s}{'其中 A 自身':>11s}{'argmax':>8s}{'one-hot':>9s}")
    layer_first = {}
    for li, (amp, hz, why) in enumerate(NOISE):
        cg = sum(1 for g in GROUPS if stats[(g["idx"], li)]["cmp_bad"])
        cn = sum(len(stats[(g["idx"], li)]["cmp_bad"]) for g in GROUPS)
        mg = sum(1 for g in GROUPS if stats[(g["idx"], li)]["m_bad_pre_ok"])
        mn = sum(len(stats[(g["idx"], li)]["m_bad_pre_ok"]) for g in GROUPS)
        ag = sum(1 for g in GROUPS if stats[(g["idx"], li)]["a_bad_m_ok"])
        an = sum(len(stats[(g["idx"], li)]["a_bad_m_ok"]) for g in GROUPS)
        pn = sum(len(stats[(g["idx"], li)]["pure_a"]) for g in GROUPS)
        log(f"  {f'{amp:g}':<7s}{cg:>7d}{cn:>9d}{mg:>15d}{mn:>9d}{ag:>13d}{an:>9d}{pn:>11d}"
            f"{f'{hit_pred[li]}/24':>8s}{f'{hit_onehot[li]}/24':>9s}")
        layer_first[amp] = dict(cg=cg, cn=cn, mg=mg, mn=mn, ag=ag, an=an, pn=pn)
    log("\n  ⇒ 分层判定")
    for li, (amp, hz, why) in enumerate(NOISE):
        L = layer_first[amp]
        if L["cg"] == 0 and L["mg"] == 0 and L["ag"] == 0:
            log(f"     amp={amp:g}：三层全对（20 节点 × 24 组无失配）")
        else:
            parts = []
            if L["ag"]:
                parts.append(f"A 层混合 AND {L['ag']} 组/{L['an']} 节点（其中两输入皆与期望一致的纯 A 层 "
                             f"{L['pn']} 个）")
            if L["mg"]:
                parts.append(f"M 层 AND {L['mg']} 组/{L['mn']} 节点")
            if L["cg"]:
                parts.append(f"比较器层 {L['cg']} 组/{L['cn']} 节点")
            log(f"     amp={amp:g}：{('；'.join(parts))}")
    a05 = layer_first[0.05]
    a10 = layer_first[0.1]
    log("\n  首发层（余量最小者）：")
    if a05["ag"] and not a05["mg"] and not a05["cg"]:
        log("     amp=0.05 ⇒ **A 层混合 AND 是首发（也是唯一）失真层**：比较器层与 M 层此刻全对")
    elif a05["mg"] and a05["ag"]:
        log("     amp=0.05 ⇒ A 层与 M 层同档首发（A 层靠单发即翻，M 层靠连发）")
    if a10["cg"]:
        log("     amp=0.1 ⇒ 比较器层也被点着（前提层失守，且自持锁存 ⇒ 不可恢复）")
    elif a10["mg"] and a10["ag"]:
        log("     amp=0.1 ⇒ 仍无比较器失守：失真止步于 M 层 AND 与 A 层混合 AND")
    elif a10["ag"]:
        log("     amp=0.1 ⇒ 仍无比较器失守：失真止步于 A 层混合 AND")
    log(f"     与 [D] 解析预测对照：靶块（稀疏单路）96 块中 {n_sparse} 块、连续单腿 {n_cont} 块；")
    log(f"        预测 amp=0.05 只在稀疏单路块上出现假 ON（单发即翻），amp=0.1 起连续单腿也翻")

    # ─────────────────────────────── [K] 失败格详查
    log("\n" + "═" * 104)
    log("[K] 失败格详查（argmax 错或非 one-hot；逐层归因 + 逐拍头/末 30）")
    log("═" * 104)
    any_fail = False
    for li, (amp, hz, why) in enumerate(NOISE):
        for g in GROUPS:
            s = stats[(g["idx"], li)]
            if s["ok_pred"] and s["one_hot"]:
                continue
            any_fail = True
            log(f"\n    ⚠ g{g['idx']:02d} amp={amp:g}  W=E{g['pos']['W']} X=E{g['pos']['X']} "
                f"Y=E{g['pos']['Y']} Z=E{g['pos']['Z']}  真值 {s['truth']}  "
                f"预测 {s['pred'] if s['pred'] else '非one-hot'}  ON 块 {s['on_blocks']}")
            if s["cmp_bad"]:
                log(f"      层1 比较器失配（前提层，且自持 +30 永久锁存）：{s['cmp_bad']}")
            else:
                log("      层1 比较器 12/12 全对 ⇒ 前提层无问题")
            for a in LABELS:
                k = f"A{a}"
                if s["meas"][k] == g["exp"]["A"][k]:
                    continue
                o0, o1, o2 = block_inputs(a)
                mode, margin = g["modes"][k]
                log(f"      层2 {k}#{NODE[k]}：期望 {onoff(g['exp']['A'][k])} 实测 {onoff(s['meas'][k])}"
                    f"  模式={mode}（余量 {margin:.4f}）  输入 M{a}={onoff(s['meas'][f'M{a}'])} "
                    f"末窗 {s['late'][f'M{a}']}  C{a}{o2}={onoff(s['meas'][f'C{a}{o2}'])} "
                    f"末窗 {s['late'][f'C{a}{o2}']}")
                log(f"           末窗静默峰值 {s['vmax'][k]:.6f}（同模式解析："
                    f"{v_peak_sparse:.6f} / {vss(W_AND):.6f}）  amp={amp:g} ⇒ "
                    f"峰值+amp={s['vmax'][k] + amp:.6f}  "
                    f"{'单发即越阈' if s['vmax'][k] + amp >= 1.0 else '单发不越阈（需连发）'}"
                    f"  末窗 {s['late'][k]} 发")
                if s["vmax"][k] < 1e-9 and s["late"][k] == 0:
                    log("           ⇒ 该块 0 发且峰值 0：上游完全没喂到（接线/上游锁存问题）")
            log("      逐拍头 30")
            log("        " + "".join(str(t % 10) for t in range(0, TRACE_N)))
            for nm in NAMES:
                if s["meas"][nm] != g["exp"]["cmp"].get(nm, g["exp"]["M"].get(nm, g["exp"]["A"].get(nm))):
                    log("        " + f"{nm:<5s}" + bits(s["per_step"], NODE[nm], 0, TRACE_N))
            log("      逐拍末 30")
            log("        " + "".join(str(t % 10) for t in range(STEPS - TRACE_N, STEPS)))
            for nm in NAMES:
                if s["meas"][nm] != g["exp"]["cmp"].get(nm, g["exp"]["M"].get(nm, g["exp"]["A"].get(nm))):
                    log("        " + f"{nm:<5s}" + bits(s["per_step"], NODE[nm], STEPS - TRACE_N, STEPS))
            log(f"      全脑 {s['total']:,}  链外残余 {s['resid']:,}  "
                f"（amp={amp:g} 的空白本底见 [L]）")
    if not any_fail:
        log("    无失败格：三档 24 组全部 argmax 正确且 one-hot。")

    # ─────────────────────────────── [L] 空白对照汇总
    log("\n" + "═" * 104)
    log("[L] 空白对照三档（同一 g01 接线、不刺激；判定层 = 20 个新节点）")
    log("═" * 104)
    log(f"  {'amp':<7s}{'全脑放电':>10s}{'判定层被点着':>13s}{'判定层末窗发数':>15s}"
        f"{'末窗峰值(max over 20)':>22s}")
    for li, (amp, hz, why) in enumerate(NOISE):
        b = blanks[li]
        vmaxall = max(b["vmax"].values())
        log(f"  {f'{amp:g}':<7s}{b['total']:>10,d}{f'{b['n_touch']}/20':>13s}"
            f"{b['duty_all']:>15d}{vmaxall:>22.6f}")
        if b["total"]:
            log(f"          空白放电节点（判定层内）："
                f"{[nm for nm in NAMES if b['late'][nm]]}")
    log("\n  读法：amp=0/0.05 空白本底 0（噪声单发 0.05 不能独立点亮任何节点）；")
    log("        amp=0.1 全脑自发放电是 P39/P50 已记录的脑内噪声点火，量级 1.9k/320 步；")
    log("        判定层是否被点着 = 该档噪声能否不经刺激就翻转选择网络（基线是否已“自答”）。")

    # ─────────────────────────────── [M] 判据汇总
    log("\n" + "═" * 104)
    log("[M] 判据汇总")
    log("═" * 104)
    c1 = (hit_pred[0] == 24 and hit_onehot[0] == 24)
    log(f"  判据1 amp=0 回归：argmax {hit_pred[0]}/24  one-hot {hit_onehot[0]}/24  "
        f"{'✓' if c1 else '✗（先查接线）'}")
    log(f"  判据2 三档准确率：" + "；".join(
        f"amp={a:g} argmax {hit_pred[i]}/24 one-hot {hit_onehot[i]}/24"
        for i, (a, _, _) in enumerate(NOISE)))
    log(f"  判据3 失真分层：见 [J] —— 首发层 = "
        + ("A 层混合 AND" if a05["ag"] and not a05["mg"] else
           "A 层 + M 层同档" if (a05["ag"] and a05["mg"]) else
           "M 层 AND" if a05["mg"] else "无失真"))
    n_multi = {a: sum(1 for g in GROUPS if len(stats[(g["idx"], i)]["on_blocks"]) >= 2)
               for i, (a, _, _) in enumerate(NOISE)}
    n_zero = {a: sum(1 for g in GROUPS if len(stats[(g["idx"], i)]["on_blocks"]) == 0)
              for i, (a, _, _) in enumerate(NOISE)}
    log(f"  判据4 one-hot：≥2 块 ON " + "；".join(f"amp={a:g} {n_multi[a]}/24" for a, _, _ in NOISE)
        + "  ｜ 0 块 ON " + "；".join(f"amp={a:g} {n_zero[a]}/24" for a, _, _ in NOISE))
    log(f"  判据5 空白对照：" + "；".join(
        f"amp={blanks[i]['amp']:g} 全脑 {blanks[i]['total']:,} 判定层 {blanks[i]['n_touch']}/20"
        for i in range(3)))
    log(f"  判据6 nnz 自检（24 组 × 52 边）{'✓' if nnz_all_ok else '✗'}；"
        f"CSC 回读 {'✓' if csc_all_ok else '✗'}")
    blank0_ok = (blanks[0]["total"] == 0 and blanks[0]["n_touch"] == 0)
    log(f"  附加 零噪声空白全 0：{'✓' if blank0_ok else '✗'}   基线真空静默："
        f"{'✓' if blank0 == 0 else '✗'}")

    ok = (c1 and nnz_all_ok and csc_all_ok and blank0_ok and ok_csc)
    log(f"\n  总体：{'✓ 通过（基线测量完成，amp=0 回归成立）' if ok else '✗ 未通过'}")
    hr("═")
    log("P63 结束")
    _fh.close()
    _fh = None
    return ok


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
