"""P43：四选一最大值网络（选择计算）—— 12 比较器（6 对 × 2 方向）+ 4 个两级 argmax 块

结论先行 —— 语义推演（写进日志、再跑）
--------------------------------------------------------------------
L0 结构（对任务书「6 比较器」的字面修正，如实写、不改判据语义）：
    4 个 argmax 块各需 3 个「a>b」正文字：
        A_W = CWX ∧ CWY ∧ CWZ      A_X = CXW ∧ CXY ∧ CXZ
        A_Y = CYW ∧ CYX ∧ CYZ      A_Z = CZW ∧ CZX ∧ CZY
    对每一对无序 {a,b}：A_a 需要 a>b、A_b 需要 b>a —— 两个方向都必须以正文字在场。
    非单调反例（证明 6 个单向位 + 纯 AND 不可实现）：
        取字母序位 c_WX=[W>X]。序 σ1 = X>W>Y>Z：c_WX=0 且 A_X=1；
        序 σ2 = W>X>Y>Z：c_WX=1 且 A_X=0；两序其余 5 位全同（全 =1）。
        任何纯 AND 公式若在 σ1 取 1，所用文字在 σ1 全真 ⇒ 除 c_WX 外在 σ2 也全真 ⇒ f(σ2)=1，矛盾。
    ⇒ 按已验证事实「反向比较（y>x）交换置位/复位、另建比较器节点」⇒ 6 对 × 2 方向 = 12 个比较器，
      全部显式建，不用 NOT。附：全序下 C_ba ≡ ¬C_ab（逻辑冗余），但 AND 只吃正文字 ⇒ 物理上必须另建。
    判据3 规模：全 12 方向 24×12 = 288；任务书列的 6 对（字母序 WX,WY,WZ,XY,XZ,YZ）24×6 = 144 单独统计。

L1 比较器（P31/P32/P34/P37 已验证，不重标定）：W_SET=+60  W_RST=−60  W_SELF=+30
    E[i] 于 t=i 起放电；输入 index>=3 稳态节点（本实验 {4,8,12,16} ✓）
    C_ab = 比较器(set E[pos(a)], reset E[pos(b)]) ⇒ ON ⟺ pos(a) > pos(b)（a 更远 ⇒ 更大）

L2 M 层 = 两个比较器（双连续源 duty-1）→ 每路 W_AND=0.103（P26/P32/P37 已验证）
    单路 v_ss(0.103)=0.9428 <1 静默；双路 v_ss(0.206)=1.1133 >1 点火，周期 12 拍
    M_a = C_{a}{o0} ∧ C_{a}{o1}（o0,o1 = 其余标签前两个，W→XY / X→WY / Y→WX / Z→WX）

L3 A 层 = M（稀疏周期12）∧ C（连续 duty-1）—— 混合源，与 P37 F_all 完全同构
    连续路 C → 0.103；稀疏路 M → W_SPARSE=0.56（P37 解析窗口 [0.4241,0.7025) 中值，本轮复算同值，非搜索）
    四种输入组合全部有界：双 ON 点火 / 单连续 0.9428 静默 / 单稀疏 0.56 峰值 0.9538 静默 / 全无静默

L4 瞬态：比较器瞬态放电 ⊆ [4,16)（set 先于 reset 的 OFF 比较器）；M/A 均无自持不锁存
    ⇒ 末窗 t≥220 读数只由锁存态决定（P37 L3b 同理）

L5 one-hot：位置是 {4,8,12,16} 的严格全序 ⇒ 恰一个元素最大 ⇒ 期望恰 1 个 A 块 ON（结构保证）

24 组 = {W,X,Y,Z} 对 {4,8,12,16} 的全排列；刺激 E0 前 150 步，STEPS=320，末窗 t≥220

判据（任务书 5 条）
  1 预测 argmax（唯一 ON 的 A 块）= 真值（位置最远元素）：24/24【核心】
  2 每组恰好 1 个 A 块 ON（one-hot 互斥）：24/24；记录 0 或 ≥2 ON 的组
  3 比较器判定与真值一致：任务书 6 对 24×6=144 全对；附全 12 方向 288 全对
  4 链外残余 0、nnz 自检（新增边数=接线数 52）、CSC 回读
  5 空白对照（不刺激）全 0
  附加：期望表 [E] 先落日志（结构保证在 [G] 之前）
  失配处理：打印该组全部 20 节点末窗+末电位+逐拍（头30/末30），分层判定
            「比较器错（前提层）/ 第二级混合源 AND 没接住（权重窗口）/ 多块同时 ON（逻辑矛盾）」；
            不调参搜索，如实报。

硬约束：只写 src/build/p43_argmax.py、results/p43_argmax.log、data/fly-data-argmax/；
        不碰 fly-data-learn / fly-data-hard 等其他 data 目录；不改 docs；不 commit；一次跑完。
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
DARG = os.path.join(ROOT, "data", "fly-data-argmax")          # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p43_argmax.log")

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
W_AND = 0.103              # 双连续源 AND 每路 / A 层连续源路（P26/P32/P37 已验证）
W_SPARSE = 0.56            # 稀疏源(周期12) → AND：P37 解析窗口 [0.4241,0.7025) 中值（本轮 [D] 复算）

BASE_NNZ = 25582997
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

LABELS = ["W", "X", "Y", "Z"]
# 任务书列的 6 对（字母序）—— 判据3 的 144 子集
PAIRS6 = [("W", "X"), ("W", "Y"), ("W", "Z"), ("X", "Y"), ("X", "Z"), ("Y", "Z")]
CMP_NAMES = [f"C{a}{b}" for a in LABELS for b in LABELS if a != b]   # 12 个比较器
M_NAMES = [f"M{a}" for a in LABELS]                                   # 4 个一级 AND
A_NAMES = [f"A{a}" for a in LABELS]                                   # 4 个二级 AND（argmax 块）
NAMES = CMP_NAMES + M_NAMES + A_NAMES                                 # 20 个新读出节点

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
def block_inputs(a):
    """M 层吃前两个其余标签，直连第三个：W→(X,Y)|(Z)  X→(W,Y)|(Z)  Y→(W,X)|(Z)  Z→(W,X)|(Y)。"""
    others = [b for b in LABELS if b != a]
    return others[0], others[1], others[2]


def expect_row(g):
    """由语义（pos(a)>pos(b) ⇒ 更大）逐组算出期望；不读任何实测。"""
    pos = g["pos"]
    cmp_exp = {f"C{a}{b}": pos[a] > pos[b] for a in LABELS for b in LABELS if a != b}
    m_exp, a_exp = {}, {}
    for a in LABELS:
        o0, o1, o2 = block_inputs(a)
        m_exp[f"M{a}"] = cmp_exp[f"C{a}{o0}"] and cmp_exp[f"C{a}{o1}"]
        a_exp[f"A{a}"] = m_exp[f"M{a}"] and cmp_exp[f"C{a}{o2}"]     # = a 打赢全部 = a 最大
    truth = max(LABELS, key=lambda a: pos[a])
    return dict(cmp=cmp_exp, M=m_exp, A=a_exp, truth=truth)


def onoff(x):
    return "ON " if x else "OFF"


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P43  四选一最大值网络（选择计算）：12 比较器（6 对×2 方向）+ 4 个两级 argmax 块")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("在 P37（三前提+两级 AND+诊断 8/8）基础上，把比较器与两级 AND 组成四选一选择网络")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-argmax（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DARG):
        for _ in range(5):
            try:
                shutil.rmtree(DARG)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-argmax")
    os.makedirs(DARG, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DARG, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DARG, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DARG, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DARG)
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

    # ─────────────────────────────── [B] 选读出节点（沿用 P37 选法，需 20 个）
    n_need = len(NAMES)
    log(f"\n[B] 选 {n_need} 个读出节点（{CELL_TYPE}；与 E/I 无原生边；无自接边；两两无原生边；max|w_out|<0.130）")
    with np.load(os.path.join(DARG, "brain.npz")) as meta:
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
    # 安全性前提：本节点放电不得把任何其他节点推过阈（否则链外残余 ≠ 0）
    #   v_ss(w) = 0.772332 + 1.655*w < 1  ⇒  max|w_out| < 0.1376；取 0.130 留 5% 余量（P37 同口径）
    safe, unsafe = [], 0
    for c in cand:
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
        if mx < 0.130:
            wmax_out[c] = mx
            safe.append(c)
        else:
            unsafe += 1
    safe.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
    log(f"    {CELL_TYPE} {len(members):,} 个；剔除有原生边 {n_clash:,} 个；合格 {len(cand):,} 个；"
        f"其中 max|w_out|<0.130 的 {len(safe):,} 个（另 {unsafe} 个出权过大，会推出残余放电，剔除）")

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

    picked = greedy(safe)                                   # P37 同款确定性贪心
    how = "确定性贪心（P37 选法）"
    if len(picked) < n_need:                                # 仅在不足时随机重启（选法不变，只换遍历序）
        log(f"    ⚠ 确定性贪心只凑到 {len(picked)}/{n_need}，随机重启换遍历序…")
        rng = np.random.default_rng(7)
        for k in range(300):
            order = list(safe)
            rng.shuffle(order)
            gp = greedy(order)
            if len(gp) == n_need:
                picked = gp
                how = f"随机重启第 {k + 1} 次（选法不变）"
                break
    if len(picked) < n_need:
        log(f"    ✗ 两两无原生边只凑到 {len(picked)} 个（需 {n_need}）—— 无法组成完整网络，终止")
        _fh.close()
        _fh = None
        return False
    NODE = {nm: int(v) for nm, v in zip(NAMES, picked)}
    log(f"    凑齐方式：{how}")
    for nm in NAMES:
        c = NODE[nm]
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}（单步注入 {GAIN * wmax_out.get(c, 0.0):.6f}）")
    pair_free = all(free_between(NODE[NAMES[i]], NODE[NAMES[j]])
                    for i in range(n_need) for j in range(i + 1, n_need))
    log(f"    {n_need} 节点两两无原生边：{'✓' if pair_free else '✗'}")

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DARG, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank0 = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank0:,}  {'✓ 基线静默' if blank0 == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[NODE["MW"]]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[MW] {v_meas:.6f}")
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
    log("    L0 结构：为什么是 12 个比较器（6 对 × 2 方向，对任务书「6 比较器」的字面修正）")
    log("        4 个 argmax 块各需 3 个正文字：")
    log("            A_W = CWX∧CWY∧CWZ    A_X = CXW∧CXY∧CXZ    A_Y = CYW∧CYX∧CYZ    A_Z = CZW∧CZX∧CZY")
    log("        对每一对无序 {a,b}：A_a 需 a>b、A_b 需 b>a ⇒ 两个方向都必须以正文字在场")
    log("        非单调反例（6 单向位 + 纯 AND 不可实现）：")
    log("            取字母序位 c_WX=[W>X]：序 X>W>Y>Z ⇒ c_WX=0 且 A_X=1；序 W>X>Y>Z ⇒ c_WX=1 且 A_X=0")
    log("            两序其余 5 位全同（全 =1）；纯 AND 公式若在前者取 1 则所用文字在后者也全真 ⇒ f=1，矛盾")
    log("        ⇒ 按已验证事实「反向比较交换置位/复位、另建比较器节点」⇒ 12 个比较器，全部显式，不用 NOT")
    log("        附：全序下 C_ba ≡ ¬C_ab（逻辑冗余），但 AND 只吃正文字 ⇒ 物理上必须另建节点")
    log("        判据3 规模：全 12 方向 24×12=288；任务书列的 6 对（字母序）24×6=144 单独统计")
    log("")
    log("    L1 比较器（P31/P32/P34/P37 已验证，本轮不重标定）")
    log(f"        W_SET={W_SET:+g}  W_RST={W_RST:+g}  W_SELF={W_SELF:+g}   自持 v_ss({W_SELF:g})={vss(W_SELF):.2f} ≫1 ⇒ 置位后 duty≡1")
    log("        E 链实测首放 [0,1,2,...,19]、每跳延迟 1 ⇒ E[i] 于 t=i 起放电")
    log("        语义：末窗放电 ⟺ 置位端比复位端更晚（后写者胜 + 锁存）")
    log("        C_ab = 比较器(set E[pos(a)], reset E[pos(b)]) ⇒ ON ⟺ pos(a) > pos(b)（更远 = 更大）")
    log(f"        本实验 pos ∈ {POS_SET} 全部 ≥3（避开 E0–E2 启动过渡段）✓")
    log("")
    log("    L2 M 层 = 双连续源 AND（两个比较器 duty-1 → P26/P32/P37 同口径）")
    log(f"        每路 W_AND={W_AND:g}：单路 v_ss={vss(W_AND):.6f} <1 静默；"
        f"双路 v_ss={vss(2 * W_AND):.6f} >1 点火")
    log(f"        双路点火周期 n_fire={n_fire(2 * W_AND)} 拍 ⇒ 末窗 100 拍 ≈ "
        f"{100 / n_fire(2 * W_AND):.0f} 发（占空 ~{100 / n_fire(2 * W_AND):.0f}%，正常机理）")
    log("        M_W=CWX∧CWY  M_X=CXW∧CXY  M_Y=CYW∧CYX  M_Z=CZW∧CZX（直连路留给第二级）")
    log("")
    log("    L3 A 层 = M（稀疏周期12）∧ C（连续 duty-1）—— 混合源，与 P37 F_all 完全同构")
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
    log(f"        窗口 W_SPARSE ∈ [{lower:.5f}, {upper:.5f})；取 {W_SPARSE:g}（P37 已验证值，复算仍"
        f"{'✓ 在窗口内' if win_ok else '✗ 不在窗口内'}）")
    log(f"            余量：下界侧 v'={v_pre * d + tonic + GAIN * (W_AND + W_SPARSE):.4f}（≥1 需点火）；"
        f"上界侧峰值 {v_rest + (GAIN + d * e_coef) * W_SPARSE:.4f}（<1 需静默）")
    log(f"        四种输入组合：双 ON 点火（周期 {n_fire(2 * W_AND)}，占空 ~8%）/ 仅 C ON → {vss(W_AND):.4f} 静默 /"
        f" 仅 M ON → 峰值 {v_rest + (GAIN + d * e_coef) * W_SPARSE:.4f} 静默 / 全无静默")
    log("        ⇒ A 块 ON = 末窗 ≥1 发（稀疏 ~8% 占空是机理，不是缺陷）")
    log("")
    log("    L4 瞬态：比较器瞬态放电 ⊆ [4,16)（set 先于 reset 的 OFF 比较器在刺激期短暂放电）；")
    log("        M/A 均无自持、不锁存 ⇒ 末窗 t≥220 读数只由锁存态决定（P37 L3b 同理）")
    log("")
    log("    L5 one-hot（结构保证）：pos 是 {4,8,12,16} 的严格全序 ⇒ 恰一个元素最大")
    log("        ⇒ 恰一个 A 块三前提全真；其余块至少一个比较器为假 ⇒ 单路/双路静默 ⇒ 期望 24/24 恰 1 ON")
    log("")
    log("    边数：比较器 12×3=36 + M 层 4×2=8 + A 层 4×2=8 ⇒ 每组新增 52 条（全部为新增对，无原生边）")

    watch_all = E + list(I_LIST) + [NODE[nm] for nm in NAMES]

    # ─────────────────────────────── [E] 期望表（先写，跑之前）
    log("\n" + "═" * 104)
    log("[E] 24 组完整期望表（{W,X,Y,Z} 对 {4,8,12,16} 全排列；由 [D] 推演逐组算出，此表在任何一次运行之前写入日志）")
    log("═" * 104)
    log("    语义：C_ab ON ⟺ pos(a)>pos(b)（更远=更大）；A_a ON ⟺ a 打赢全部 = a 最大；真值 = 位置最远元素")
    log("    反向位（CXW,CYW,CZW,CYX,CZX,CZY）= 字母序位的逻辑补（全序保证），已在判据3 全 12 方向统计")
    log("")
    hdr6 = "".join(f"{f'C{a}{b}':>5s}" for a, b in PAIRS6)
    hdrA = "".join(f"{n:>5s}" for n in A_NAMES)
    log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrA} │{'真值':>4s} {'one-hot':>7s}")
    onehot_ok = True
    for g in GROUPS:
        x = expect_row(g)
        g["exp"] = x
        p = g["pos"]
        row6 = "".join(f"{onoff(x['cmp'][f'C{a}{b}']):>5s}" for a, b in PAIRS6)
        rowA = "".join(f"{onoff(x['A'][f'A{a}']):>5s}" for a in LABELS)
        n_on = sum(1 for a in LABELS if x["A"][f"A{a}"])
        if n_on != 1:
            onehot_ok = False
        log(f"  g{g['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowA} │"
            f"{x['truth']:>4s} {'✓' if n_on == 1 else '✗'}")
    log(f"\n    期望 one-hot 24/24：{'✓（结构保证：严格全序恰一个最大）' if onehot_ok else '✗ 推演异常'}")
    log("    判据规模：argmax 24（核心）+ one-hot 24 + 比较器 144（6 对）/288（全 12）+ 空白 1 + 每组残余/nnz/CSC")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（已验证值照用不改；本轮零新参数）")
    log("═" * 104)
    log(f"    L1 比较器 ×12  W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}   P31/P32/P34/P37 已验证")
    log(f"    L2 M 层每路 {W_AND:g}（双连续源）                P26/P32/P37 已验证（单路 0.9428 静默/双路 1.1133 周期 12）")
    log(f"    L3 A 层 连续路 {W_AND:g} + 稀疏路 {W_SPARSE:g}      P37 F_all 同构（窗口 [{lower:.4f}, {upper:.4f}) 复算在内）")
    log(f"    时序      观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数      比较器 12×3=36 + M 4×2=8 + A 4×2=8 ⇒ 每组新增 36 + 8 + 8 = 52 条（全部为新增对）")
    log("    未使用     NOT / OR / D（本轮不涉及；反向比较用「另建比较器节点」实现，不用 NOT）")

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
            log(f"     接线 {lab:<58s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DARG, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}"
            f"（前 {STIM_STEPS} 步）")
        fb = load_fb(DARG, label)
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
            log(f"     {nm:<5s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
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
            o0, o1, o2 = block_inputs(a)
            spec += [
                (NODE[f"C{a}{o0}"], NODE[f"M{a}"], W_AND, f"C{a}{o0} → M{a} {W_AND:g}（一级双连续源）"),
                (NODE[f"C{a}{o1}"], NODE[f"M{a}"], W_AND, f"C{a}{o1} → M{a} {W_AND:g}"),
                (NODE[f"M{a}"], NODE[f"A{a}"], W_SPARSE, f"M{a} → A{a} {W_SPARSE:g}（稀疏源路）"),
                (NODE[f"C{a}{o2}"], NODE[f"A{a}"], W_AND, f"C{a}{o2} → A{a} {W_AND:g}（连续源路）"),
            ]
        return spec

    def trace_block(res, label, nms):
        ps = res["per_step_raw"]
        log(f"    {label}")
        log("      头 " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log("      " + f"{nm:<5s}" + bits(ps, NODE[nm], 0, TRACE_N))
        lo = STEPS - TRACE_N
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log("      " + f"{nm:<5s}" + bits(ps, NODE[nm], lo, STEPS))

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
                f"期望真值={x['truth']}（位置最远）  期望 A 块唯一 ON = A{x['truth']}")
        r = execute(f"组{g['idx']:02d}", build_spec(g), [E[0]],
                    [(nm, NODE[nm]) for nm in NAMES], note)
        m_on = {nm: r[nm]["on"] for nm in NAMES}
        on_blocks = [a for a in LABELS if m_on[f"A{a}"]]
        pred = on_blocks[0] if len(on_blocks) == 1 else None
        one_hot = (len(on_blocks) == 1)
        cmp_bad6 = [f"C{a}{b}" for a, b in PAIRS6
                    if m_on[f"C{a}{b}"] != x["cmp"][f"C{a}{b}"]]
        cmp_bad_all = [k for k in CMP_NAMES if m_on[k] != x["cmp"][k]]
        ok_pred = (pred == x["truth"])
        r.update(on_blocks=on_blocks, pred=pred, one_hot=one_hot,
                 cmp_bad6=cmp_bad6, cmp_bad_all=cmp_bad_all, ok_pred=ok_pred,
                 meas=m_on, exp=x)
        log(f"     ⇒ argmax 实测 ON 块 {on_blocks if on_blocks else '∅'}（{len(on_blocks)} 个）  "
            f"预测 {pred if pred else '非one-hot'}  真值 {x['truth']}  "
            f"{'✓' if ok_pred else '✗'}   one-hot {'✓' if one_hot else '✗'}")
        log(f"     ⇒ 比较器 实测失配 任务书6对 {cmp_bad6 if cmp_bad6 else '无'}  "
            f"全12 {cmp_bad_all if cmp_bad_all else '无'}  "
            f"{'✓' if not cmp_bad_all else '✗'}")
        res[g["idx"]] = r

    # ═══════════════════════════════ [H] 结果表
    log("\n" + "═" * 104)
    log("[H] 结果表（24 组：6 比较器[任务书子集] + 4 argmax 块 + 预测/真值/one-hot）")
    log("═" * 104)
    hdr6 = "".join(f"{f'C{a}{b}':>5s}" for a, b in PAIRS6)
    hdrA = "".join(f"{n:>5s}" for n in A_NAMES)
    log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrA} │"
        f"{'nON':>4s} {'真值':>4s} {'预测':>4s} {'✓':>2s}")
    hit_pred = 0
    hit_onehot = 0
    hit6 = 0
    hit_all = 0
    for g in GROUPS:
        r = res[g["idx"]]
        x, p, m = r["exp"], g["pos"], r["meas"]
        row6 = "".join(f"{onoff(m[f'C{a}{b}']):>5s}" for a, b in PAIRS6)
        rowA = "".join(f"{onoff(m[f'A{a}']):>5s}" for a in LABELS)
        hit_pred += 1 if r["ok_pred"] else 0
        hit_onehot += 1 if r["one_hot"] else 0
        hit6 += (6 - len(r["cmp_bad6"]))
        hit_all += (12 - len(r["cmp_bad_all"]))
        log(f"  g{g['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowA} │"
            f"{len(r['on_blocks']):>4d} {x['truth']:>4s} "
            f"{str(r['pred']) if r['pred'] else '—':>4s} "
            f"{'✓' if r['ok_pred'] else '✗':>2s}")

    # ═══════════════════════════════ [I] 失败组详查（仅失败组打印逐拍）
    log("\n" + "═" * 104)
    log("[I] 失败组详查（argmax 错或非 one-hot 的组；逐拍头30/末30 + 分层诊断；无失败则本节只有一行）")
    log("═" * 104)
    failed = [g for g in GROUPS if not res[g["idx"]]["ok_pred"]]
    if not failed:
        log("    无失败：24 组预测 argmax 全部等于真值，无需详查。")
    for g in failed:
        r = res[g["idx"]]
        x, p, m = r["exp"], g["pos"], r["meas"]
        log(f"\n    ⚠ 组 g{g['idx']:02d}  W=E{p['W']} X=E{p['X']} Y=E{p['Y']} Z=E{p['Z']}  "
            f"真值 {x['truth']}  预测 {r['pred'] if r['pred'] else '非one-hot'}  "
            f"ON 块 {r['on_blocks']}")
        # 分层判定
        if r["cmp_bad_all"]:
            log(f"      层1 比较器失配（前提层）：{r['cmp_bad_all']} —— 期望 "
                + " ".join(f"{k}={onoff(x['cmp'][k])}" for k in r["cmp_bad_all"]))
            log(f"           实测 " + " ".join(f"{k}={onoff(m[k])}" for k in r["cmp_bad_all"])
                + "  ⇒ 失配优先查接线（set/rst 是否接反）")
        else:
            log("      层1 比较器 12/12 全对 ⇒ 前提层无问题")
        for a in LABELS:
            an, mn = f"A{a}", f"M{a}"
            exp_on = x["A"][an]
            got = m[an]
            if got == exp_on:
                continue
            o0, o1, o2 = block_inputs(a)
            c_name = f"C{a}{o2}"
            i_m, i_c = m[mn], m[c_name]
            n_on = sum((i_m, i_c))
            log(f"      层2 {an}#{NODE[an]}：期望 {onoff(exp_on)} 实测 {onoff(got)}  "
                f"输入 {mn}={onoff(i_m)} 占空{r[mn]['duty']:.2f}  "
                f"{c_name}={onoff(i_c)} 占空{r[c_name]['duty']:.2f}")
            log(f"           末电位 {r[an]['v_end']:.6f}（v_rest={v_rest:.6f}，单路档 {vss(W_AND):.6f}，"
                f"双路档 {vss(2 * W_AND):.6f}，稀疏单路峰值 {v_rest + (GAIN + d * e_coef) * W_SPARSE:.4f}）  "
                f"末窗 {r[an]['late']}  间隔 {r[an]['gaps']}")
            if got and not exp_on:
                if n_on >= 2:
                    verdict = "两路输入都 ON 却点亮 ⇒ 接线错（或期望推演错）"
                elif n_on == 1:
                    verdict = "单路静默被打破（0.9428/0.56 档问题）"
                else:
                    verdict = "0 路输入却点亮 ⇒ 接线错"
            else:
                if n_on < 2:
                    verdict = f"输入只有 {n_on} 路 ON ⇒ 上游层1/层2 问题"
                elif r[an]["v_end"] >= 0.90:
                    verdict = f"双输入 ON 但末电位 {r[an]['v_end']:.4f} ≈ 单路档 ⇒ 只有一路到达 ⇒ 接线错"
                else:
                    verdict = f"双输入 ON 但末电位 {r[an]['v_end']:.4f} 未点火 ⇒ 点火口径问题（权重窗口）"
            log(f"           判断：{verdict}（不调参搜索）")
        if len(r["on_blocks"]) >= 2:
            log(f"      层3 逻辑矛盾：{len(r['on_blocks'])} 个块同时 ON {r['on_blocks']} —— "
                f"互斥性被破坏（单路静默被打破，查 {W_AND:g}/{W_SPARSE:g} 档或接线）")
        if len(r["on_blocks"]) == 0:
            log("      层3 全 OFF：0 个块 ON —— 真值块的双输入没同时到达（回看层1/层2）")
        trace_block(r, f"组 g{g['idx']:02d} 全 20 节点头 30 / 末 30", NAMES)

    # ═══════════════════════════════ [J] 判据汇总
    log("\n" + "═" * 104)
    log("[J] 判据汇总")
    log("═" * 104)
    resid_ok = all(res[g["idx"]]["resid"] == 0 for g in GROUPS) and blank["resid"] == 0
    nnz_ok_all = all(res[g["idx"]]["nnz_ok"] for g in GROUPS) and blank["nnz_ok"]
    csc_ok_all = all(res[g["idx"]]["csc_ok"] for g in GROUPS) and blank["csc_ok"]

    log("\n  附加  期望表 [E] 先落日志：✓（[D][E] 段在 [G] 首次运行之前写入，见文件时间序）")
    log(f"\n  判据1【核心】预测 argmax（唯一 ON 的 A 块）= 真值：{hit_pred}/24  "
        f"{'✓' if hit_pred == 24 else '✗'}")
    for g in GROUPS:
        r = res[g["idx"]]
        p = g["pos"]
        log(f"    g{g['idx']:<3d} W={p['W']:<3d} X={p['X']:<3d} Y={p['Y']:<3d} Z={p['Z']:<3d}  "
            f"真值 {r['exp']['truth']}  预测 {str(r['pred']) if r['pred'] else '非one-hot'}  "
            f"{'✓' if r['ok_pred'] else '✗'}")
    non_oh = [g["idx"] for g in GROUPS if not res[g["idx"]]["one_hot"]]
    log(f"\n  判据2  每组恰好 1 个块 ON（one-hot 互斥）：{hit_onehot}/24  "
        f"{'✓' if hit_onehot == 24 else '✗'}"
        + (f"   非 one-hot 组：{non_oh}（0 或 ≥2 ON 已在 [I] 详查）" if non_oh else "   （无 0/≥2 ON 组）"))
    log(f"\n  判据3  比较器判定与真值一致：任务书 6 对 {hit6}/144  "
        f"{'✓' if hit6 == 144 else '✗'}   ；全 12 方向 {hit_all}/288  "
        f"{'✓' if hit_all == 288 else '✗'}")
    for g in GROUPS:
        r = res[g["idx"]]
        log(f"    g{g['idx']:<3d}  6对失配 {r['cmp_bad6'] if r['cmp_bad6'] else '无'}  "
            f"全12失配 {r['cmp_bad_all'] if r['cmp_bad_all'] else '无'}  "
            f"{'✓' if not r['cmp_bad_all'] else '✗'}")
    log(f"\n  判据4  链外残余 0：空白 {blank['resid']} + 24 组 "
        f"{sum(1 for g in GROUPS if res[g['idx']]['resid'] == 0)}/24  "
        f"{'✓' if resid_ok else '✗'}   ；nnz 自检（每组 +52）全通过：{'✓' if nnz_ok_all else '✗'}   "
        f"；CSC 回读逐条一致：{'✓' if csc_ok_all else '✗'}")
    log(f"\n  判据5  空白对照（不刺激）全 0：全脑 {blank['total']}  "
        f"{'✓' if blank_ok else '✗'}")
    log("\n  附：4 个 A 块末窗占空比（ON 块预期稀疏 ~"
        f"{100 / n_fire(2 * W_AND):.0f}%，弱点火属机理而非缺陷）")
    log(f"    {'组':<5s}" + "".join(f"{n:>26s}" for n in A_NAMES))
    for g in GROUPS:
        r = res[g["idx"]]
        cells = []
        for nm in A_NAMES:
            e = r[nm]
            cells.append(f"{e['late']:>3d}/{STEPS - LATE_T} d={e['duty']:.2f} "
                         f"G={str(e['G']):<4s}")
        log(f"    g{g['idx']:<3d}" + "".join(f"{c:>26s}" for c in cells))

    # ═══════════════════════════════ [K] 判定
    ok = (hit_pred == 24) and (hit_onehot == 24) and (hit6 == 144) and (hit_all == 288) \
        and resid_ok and nnz_ok_all and blank_ok
    log("\n" + "═" * 104)
    log(f"[K] 判定：四选一选择网络 {'成立' if ok else '有未通过项'}")
    log(f"    argmax【核心】{hit_pred}/24   one-hot {hit_onehot}/24   "
        f"比较器 6对 {hit6}/144 全12 {hit_all}/288   残余 {'全 0' if resid_ok else '非 0'}   "
        f"nnz {'全过' if nnz_ok_all else '有失败'}   空白 {'全 0' if blank_ok else '非 0'}")
    log("    机制读数：")
    log(f"      - 12 比较器（6 对×2 方向，W_SET/W_RST/W_SELF 已验证）—— 反向用「另建节点」实现，不用 NOT")
    log(f"      - M 层双连续源 AND 每路 {W_AND:g}（周期 {n_fire(2 * W_AND)} 稀疏）；"
        f"A 层混合源 连续 {W_AND:g} + 稀疏 {W_SPARSE:g}（P37 窗口 [{lower:.4f}, {upper:.4f})）")
    log("      - 严格全序 ⇒ 期望 one-hot 结构保证；实测互斥性即 AND 单路/双路静默的物理检验")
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
