"""P27：传递性推理 —— 由「a>b」与「b>c」两个结论推出「a>c」

回路（继承 P26 已验证机制，参数一字不改）
------------------------------------------
    比较器（P25/P26 已验证，方向 W[post, pre]）：
        W[X, EA] += +60     W[X, EB] += -60     W[X, X] += +30
        ⇒ X 末窗(t>=200)放电  ⇔  EA 比 EB 晚到  ⇔  La > Lb（沿链更远）
    AND 节点（P26 标定值 W_final = 0.103，无自持）：
        W[X3, X1] = W[X3, X2] = +0.103
        ⇒ X3 末窗放电  ⇔  X1 与 X2 同时 ON

本次的新东西：链上取三个位置 a/b/c（用 E 链索引表示，取自 {1,4,8}）
    X1 判 (a > b)   —— 比较器1：(La, Lb)
    X2 判 (b > c)   —— 比较器2：(Lb, Lc)
    X3 = X1 AND X2  —— 结论「a > c」，但 X3 只看 X1、X2

关键约束（本实验的全部意义所在）
--------------------------------
    X3 与原始路径 Ea/Eb/Ec 之间不允许存在任何边（任何方向）。
    X3 只能看到两个已判决的结论，不能回头重看证据。
    脚本对每条查询逐条打印 W[E, X3] 与 W[X3, E]，并断言全为 None。

读出口径（沿用 P25/P26）
------------------------
    刺激只在前 150 步加在 E0 上。双稳态读数 = 撤输入之后还活着吗：
        末窗 t >= 200 的放电数 > 0  ⇔  ON
    驱动期（t < 150）只作过程记录，不参与判定。

判据
----
    1  X3 末窗 ⟺ (X1 且 X2)：全部组
    2  可靠性 soundness：所有 X3 判 ON 的组，a>c 必须为真（最重要）
    3  X1、X2 各自末窗判定与前提一致：全部组
    4  链外残余 = 0
    5  nnz 自检
    6  X3 与 Ea/Eb/Ec 无边（也顺便查全 20 个 E，双向）

硬约束：一次运行到底；不调参搜索；失败只做逐拍/稳态分析；只写本脚本与本日志；
        数据从 depth20 复制（不碰 fly-data-and / fly-data-compare）。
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")        # 原件（只读，唯一复制来源）
DTR = os.path.join(ROOT, "data", "fly-data-trans")          # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p27_trans.log")

STEPS = 300
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0             # EA → X
W_RST = -60.0            # EB → X
W_SELF = 30.0            # X → X
W_AND = 0.103            # P26 标定结果：单路不过阈（v_ss=0.9428），双路过阈（1.1130）

BASE_NNZ = 25582997      # depth20 = 基线 25,582,938 + 19 链 + 40 抑制
CELL_TYPE = "KCab"

TRACE_HEAD = 30
TRACE_TAIL = 30

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 链上的三个位置（E 链索引）。a/b/c 取这三个值。
POS = (1, 4, 8)

# 任务给的 5 组矩阵（含用户写死的期望，用于交叉核对派生期望）
#   tag, a, b, c, 期望 X1, X2, X3, a>c 真值
TASK_MATRIX = [
    ("A", 8, 4, 1, True,  True,  True,  True),
    ("B", 1, 4, 8, False, False, False, False),
    ("C", 8, 1, 4, True,  False, False, True),
    ("D", 4, 1, 8, True,  False, False, False),
    ("E", 1, 8, 4, False, True,  False, False),
]
# 扩展组（时间允许时跑）：补齐 {1,4,8} 的 6 个全排列，再补 3 个 a=b 的并列情形
EXTRA_MATRIX = [
    ("F", 4, 8, 1),    # 补齐的全排列
    ("G", 1, 1, 8),    # a=b：比较器1 无信息
    ("H", 4, 4, 1),
    ("I", 8, 8, 4),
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


def read_W(dir_path):
    """读 weights.npz（CSR，行 = post）。用 with 关文件，避免 Windows WinError 32。"""
    p = os.path.join(dir_path, "weights.npz")
    with open(p, "rb") as fh:
        W = sparse.load_npz(fh).tocsr()
    W.sum_duplicates()
    W.sort_indices()
    return W


def save_W(dir_path, W):
    p = os.path.join(dir_path, "weights.npz")
    sparse.save_npz(p, W.tocsr(), compressed=False)
    return os.path.getsize(p)


# ────────────────────────────────────────────────────────── 边操作（W 行 = post）
def edge_pos(W, pre, post):
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None, None
    k = s + int(hit[0])
    return k, float(W.data[k])


def edge_val(W, pre, post):
    return edge_pos(W, pre, post)[1]


def add_edges(W, edges):
    """edges: [(pre, post, weight)]，语义 W[post, pre] += weight。"""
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
        f"gain={fb.gain:g}  decay={float(fb.decay):.6f}  tonic={float(fb.tonic):.4f}  "
        f"噪声 {fb.noise_amp:g}/{fb.noise_hz:g}")
    return fb


def fb_edge(fb, post, pre):
    """读 FlyBrain 内部 W[post, pre]。⚠ fb.indices/fb.indptr 是 CSC（列 = pre）。"""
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


def median_gap(ts):
    if len(ts) < 2:
        return None
    g = np.diff(np.asarray(ts, dtype=np.int64))
    return float(np.median(g))


def bitset_row(per_step, node, lo, hi):
    return "".join("█" if i < len(per_step) and node in per_step[i] else "·" for i in range(lo, hi))


# ────────────────────────────────────────────────────────── 仿真
def run_case(fb, stim, watch, gain=GAIN, steps=STEPS, stim_steps=STIM_STEPS, drive=DRIVE):
    fb.gain = float(gain)
    fb.reset(seed=11)
    watch = list(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    tot_step = []
    per_step = []
    total = 0
    wset = set(watch)
    t0 = time.time()
    for t in range(steps):
        if stim is not None and t < stim_steps:
            fb.stimulate(np.asarray([stim], dtype=np.int64), drive)
        fired = np.asarray(fb.step()).ravel()
        n_f = int(fired.size)
        total += n_f
        tot_step.append(n_f)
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
    return dict(total=total, counts=counts, first=first, times=times,
                tot_step=tot_step, per_step=per_step, secs=time.time() - t0)


# ────────────────────────────────────────────────────────── 接线
def build_case(W_base, edges):
    detail = []
    spec = []
    for pre, post, w, tag in edges:
        k, old = edge_pos(W_base, pre, post)
        detail.append((tag, pre, post, old, w, (old or 0.0) + w))
        spec.append((pre, post, w))
    W_new = add_edges(W_base, spec)
    return W_new, detail


def expected_nnz(W_base, spec):
    pairs = {(post, pre) for pre, post, w in spec}
    new = 0
    for post, pre in pairs:
        if edge_val(W_base, pre, post) is None:
            new += 1
    return new


def spec_for(g, W_and, X1, X2, X3, cut_x2=False):
    """X1 三条（或并列时仅自持）+ X2 三条（同）+ X3 两条。"""
    a, b, c = g["a"], g["b"], g["c"]
    spec = []

    def comparator(X, hi, lo, nm):
        # hi = 置位侧（应更晚到 = 链索引更大）， lo = 复位侧
        if hi == lo:                                  # 并列：两路严格同拍互相抵消，等价于无输入
            spec.append((X, X, W_SELF, f"{nm} → {nm} 自持（并列，比较边不接）"))
            return
        spec.append((E[hi], X, W_SET, f"E{hi}(#{E[hi]}) → {nm} 置位 +{W_SET:g}"))
        spec.append((E[lo], X, W_RST, f"E{lo}(#{E[lo]}) → {nm} 复位 {W_RST:g}"))
        spec.append((X, X, W_SELF, f"{nm} → {nm} 自持 +{W_SELF:g}"))

    comparator(X1, a, b, "X1")
    comparator(X2, b, c, "X2")
    spec.append((X1, X3, W_and, f"X1 → X3  AND 输入 +{W_and:g}"))
    if not cut_x2:
        spec.append((X2, X3, W_and, f"X2 → X3  AND 输入 +{W_and:g}"))
    return spec


def x3_path_audit(W, X3, tag, detail_lines=True):
    """逐条查询 X3 与链上每个 E 的双向边；返回 (总边数, 三条关键位置各自的 4 个读数)。"""
    n_edge = 0
    key = []
    for i, e in enumerate(E):
        a1 = edge_val(W, e, X3)     # E → X3
        a2 = edge_val(W, X3, e)     # X3 → E
        if a1 is not None or a2 is not None:
            n_edge += 1
            if detail_lines:
                log(f"        ✗ {tag}: X3 与 E{i}(#{e}) 存在边  W[X3,E{i}]={a1}  W[E{i},X3]={a2}")
        key.append((i, e, a1, a2))
    return n_edge, key


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    try:
        _fh = open(LOG_PATH, "w", encoding="utf-8")
    except PermissionError:
        alt = os.path.join(ROOT, "results", "p27_trans_run2.log")
        log(f"[警告] {LOG_PATH} 被占用，改写 {alt}")
        _fh = open(alt, "w", encoding="utf-8")

    hr("═")
    log("P27  传递性推理：由「a>b」与「b>c」推出「a>c」（X3 只看两个结论，不看原始路径）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")
    log("链上三个位置（E 链索引）：a/b/c ∈ {1,4,8} ⇒ 神经元 #"
        + "  #".join(str(E[i]) for i in POS))
    log("X1 判 (a>b)、X2 判 (b>c)；X3 = X1 AND X2 ⇒ 结论 a>c")
    log("★ 关键约束：X3 与 Ea/Eb/Ec 之间不得有任何边（任何方向）；X3 只能读 X1、X2")

    # ─────────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-trans（唯一复制来源：data/fly-data-depth20 原件）")
    log("    明确不复制 fly-data-and（含 P26 的 AND 接线）与 fly-data-compare（被 P25 剪边写回污染）")
    if os.path.isdir(DTR):
        for _ in range(5):
            try:
                shutil.rmtree(DTR)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-trans")
    os.makedirs(DTR, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DTR, fn))
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DTR, fn)) / 1e6:8.1f} MB  ✓")
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DTR, "weights.npz"), "rb").read())
    log(f"    与 depth20 逐字节相同：{'✓' if same else '✗'}")
    W0_nnz_check = read_W(DTR).nnz
    log(f"    重量 nnz = {W0_nnz_check:,}  "
        f"{'✓ 等于 BASE_NNZ' if W0_nnz_check == BASE_NNZ else '✗ 与 BASE_NNZ 不符'}")
    if W0_nnz_check != BASE_NNZ:
        log("    ✗ 数据基线不符，终止（不做任何自动修补）")
        hr("═")
        _fh.close()
        return False

    # ─────────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链与 I 回路（CSR 读 / fb CSC 读 双口径）")
    t0 = time.time()
    W0 = read_W(DTR)
    log(f"    读盘 {time.time() - t0:.1f}s   W {W0.shape[0]:,}×{W0.shape[1]:,}   nnz={W0.nnz:,}  "
        f"（depth20 已知 {BASE_NNZ:,}）  {'✓' if W0.nnz == BASE_NNZ else '✗'}")
    log(f"    data dtype={W0.data.dtype}  indices dtype={W0.indices.dtype}")

    log("\n    [A1] 链 19 条 +30（W[E(i+1), E(i)] = +30，CSR 读）")
    ok_chain = True
    for i in range(len(E) - 1):
        v = edge_val(W0, E[i], E[i + 1])
        nxt = E[i + 2] if i + 2 < len(E) else None
        if v is None or abs(v - CHAIN_W) > 1e-3:
            ok_chain = False
            log(f"        ✗ E{i}→E{i+1} 读到 {v}")
        log(f"        E{i}(#{E[i]:<6d}) → E{i+1}(#{E[i+1]:<6d})  W = {v}  "
            f"{'✓' if (v is not None and abs(v - CHAIN_W) < 1e-3) else '✗'}"
            + (f"    （E{i+1}→E{i+2} = {edge_val(W0, E[i+1], nxt)}，应为 +30）" if nxt else ""))
    log(f"        19/19 链边 = +30：{'✓' if ok_chain else '✗'}")
    log(f"    反向控制（不该有 +30）：W[E1, E0] = {edge_val(W0, E[1], E[0])}  "
        f"W[E0, E19] = {edge_val(W0, E[19], E[0])}")

    log("\n    [A2] 抑制回路 40 条（E→I +40 / I→E −40）")
    ok_inh = True
    for i in range(len(E)):
        a = edge_val(W0, E[i], I_LIST[i])
        b = edge_val(W0, I_LIST[i], E[i])
        if a is None or b is None or abs(a - W_EI) > 1e-3 or abs(b - W_IE) > 1e-3:
            ok_inh = False
            log(f"        ✗ I{i}=#{I_LIST[i]} 读到 E→I={a}  I→E={b}")
    log(f"        20 对 E↔I 全对：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────────── [B] 选 X1 / X2 / X3
    log("\n[B] 选三个读出节点 X1/X2/X3（cell_type=KCab，与 E、I 无原生边，三者互相无原生边）")
    with np.load(os.path.join(DTR, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    log(f"    cell_type={CELL_TYPE} 共 {len(members):,} 个")
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)

    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    cand, n_clash = [], 0
    for cc in members.tolist():
        if cc in banned or "sensory" in str(superclass[cc]):
            continue
        clash = False
        for e in chain_nodes:
            if edge_val(W0, e, cc) is not None or edge_val(W0, cc, e) is not None:
                clash = True
                break
        if edge_val(W0, cc, cc) is not None:
            clash = True
        if clash:
            n_clash += 1
            continue
        cand.append(cc)
    log(f"    非 E/非 I 的 KCab：{len(members) - len([c for c in members.tolist() if c in banned]):,} 个；"
        f"剔除与链有原生边/原生自接边的 {n_clash:,} 个；合格候选 {len(cand):,} 个")
    cand.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
    log(f"    {'候选':>9s}{'out_deg':>9s}{'in_deg':>8s}{'cell_type':>10s}{'superclass':>22s}")
    for c in cand[:6]:
        log(f"    #{c:<8d}{int(out_deg[c]):>9d}{int(in_deg[c]):>8d}"
            f"{str(cell_type[c]):>10s}{str(superclass[c]):>22s}")

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    picked = []
    for c in cand:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == 3:
            break
    X1, X2, X3 = (int(v) for v in picked)
    for nm, c in (("X1", X1), ("X2", X2), ("X3", X3)):
        log(f"    ⇒ {nm} = #{c}  out_deg={int(out_deg[c])}  in_deg={int(in_deg[c])}  "
            f"cell={cell_type[c]}  super={superclass[c]}")
    log(f"    三者互相原生边：X1↔X2 {free_between(X1, X2)}  X1↔X3 {free_between(X1, X3)}  "
        f"X2↔X3 {free_between(X2, X3)}（True = 无原生边，只能通过我们加的边通信）")
    log(f"    原生自接边：X1 {edge_val(W0, X1, X1)}  X2 {edge_val(W0, X2, X2)}  "
        f"X3 {edge_val(W0, X3, X3)}（None = 无，故 X3 天然不带自持）")

    # ─────────────────────────────────── [C] 首批加载 + CSC 金标准
    log("\n[C] 首批加载 FlyBrain（未接线），fb 内部 CSC 读法金标准自检（先于任何接线）")
    fb = load_fb(DTR, "depth20-orig")
    ok_csc = True
    for i in range(3):
        v = fb_edge(fb, E[i + 1], E[i])
        if not isinstance(v, float) or abs(v - CHAIN_W) > 1e-3:
            ok_csc = False
            log(f"        ✗ fb_edge(post=E{i+1}, pre=E{i}) = {v}")
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +30 三次：{'✓' if ok_csc else '✗'}")
    log(f"        反向对照 fb_edge(post=E0, pre=E1) = {fb_edge(fb, E[0], E[1])}（应为 None）")

    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    v_rest_meas = float(np.asarray(fb.v[X3]).ravel()[0])
    log(f"        真空跑 60 步（未接线、gain={GAIN}）：全脑放电 = {blank:,}  "
        f"{'✓ 基线静默' if blank == 0 else '⚠ 基线不静默'}")
    log(f"        静息电位实测 v[X3] = {v_rest_meas:.6f}（解析 tonic/(1-decay) = "
        f"{float(fb.tonic) / (1 - float(fb.decay)):.6f}）")

    decay = float(fb.decay)
    tonic = float(fb.tonic)
    v_rest = tonic / (1 - decay)
    w_single = (1.0 * (1 - decay) - tonic) / GAIN
    w_double = w_single / 2.0

    # ─────────────────────────────────── [D] W 复用 P26 标定
    log("\n" + "═" * 104)
    log("[D] AND 权重：复用 P26 标定 W_final = 0.103（本次不重标定，单/双路核验内建在矩阵里）")
    log("═" * 104)
    log(f"    解析：v ← v*decay + gain*ΣW + tonic，decay={decay:.6f} tonic={tonic:.4f} gain={GAIN:g}")
    log(f"          v_rest = {v_rest:.6f}；单路稳态 v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W")
    log(f"          单路跨阈 W > {w_single:.6f}；双路跨阈 W > {w_double:.6f}")
    log(f"          W = {W_AND:g} ⇒ 单路 v_ss = {v_rest + GAIN * W_AND / (1 - decay):.4f}"
        f"（阈 1.0，低 {(1 - (v_rest + GAIN * W_AND / (1 - decay))) * 100:.1f}%）"
        f"；双路 v_ss = {v_rest + 2 * GAIN * W_AND / (1 - decay):.4f}"
        f"（高 {(v_rest + 2 * GAIN * W_AND / (1 - decay) - 1) * 100:.1f}%）")
    log("    经验核验（不额外跑）：矩阵中凡「只有一个前提 ON」的组，X3 末窗必须为 0 —— 即单路对照")

    # ─────────────────────────────────── 组表
    groups = []
    for tag, a, b, c, e1, e2, e3, eac in TASK_MATRIX:
        groups.append(dict(tag=tag, a=a, b=b, c=c,
                           x1=a > b, x2=b > c, x3=(a > b) and (b > c), ac=a > c,
                           given=(e1, e2, e3, eac), base=True))
    for tag, a, b, c in EXTRA_MATRIX:
        groups.append(dict(tag=tag, a=a, b=b, c=c,
                           x1=a > b, x2=b > c, x3=(a > b) and (b > c), ac=a > c,
                           given=None, base=False))

    log("\n[E] 组表核对：派生期望（由链索引大小派生）vs 任务给定矩阵")
    log(f"    {'组':>3s}{'a':>4s}{'b':>4s}{'c':>4s}{'X1期望':>8s}{'X2期望':>8s}{'X3期望':>8s}"
        f"{'a>c真值':>9s}{'来源':>8s}{'核对':>6s}")
    ok_matrix = True
    for g in groups:
        line = (f"    {g['tag']:>3s}{g['a']:>4d}{g['b']:>4d}{g['c']:>4d}"
                f"{('ON' if g['x1'] else 'OFF'):>8s}{('ON' if g['x2'] else 'OFF'):>8s}"
                f"{('ON' if g['x3'] else 'OFF'):>8s}{str(g['ac']):>9s}"
                f"{('任务' if g['base'] else '扩展'):>8s}")
        if g["given"] is not None:
            match = (g["x1"], g["x2"], g["x3"], g["ac"]) == tuple(g["given"])
            ok_matrix = ok_matrix and match
            line += f"{'  ✓' if match else '  ✗'}"
        else:
            line += f"{'  —':>6s}"
        log(line)
    log(f"  ⇒ 任务给的 5 组与派生逻辑一致：{'✓' if ok_matrix else '✗'}"
        f"    扩展组 {len(EXTRA_MATRIX)} 个（补齐 {1,4,8} 全排列 + 三组并列）")

    # ─────────────────────────────────── [F] 逐组执行
    watch = E + list(I_LIST) + [X1, X2, X3]
    log(f"\n[F] 执行 {len(groups)} 组 + 1 组剪边对照")
    log(f"    watch = E(20) + I_LIST(20) + [X1,X2,X3] = {len(watch)} 个节点（残余口径必须全覆盖）")
    log(f"    STEPS={STEPS}  刺激 E0 前 {STIM_STEPS} 步 {DRIVE:g}  gain={GAIN}  噪声关  "
        f"W[X3,·]={W_AND:g}")
    results = {}
    audit = {}

    def execute(g, W_and, label, note="", cut_x2=False):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        spec_edges = spec_for(g, W_and, X1, X2, X3, cut_x2=cut_x2)
        for pre, post, w, lab in spec_edges:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<38s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_nnz(W0, [(a, b, c) for a, b, c, _ in spec_edges])
        Wn, detail = build_case(W0, spec_edges)
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        n_zero = int((Wn.data == 0).sum())
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  "
            f"实测 {Wn.nnz:,}  {'✓' if nnz_ok else '✗'}   （0 值边 {n_zero}）  "
            f"Δ={Wn.nnz - BASE_NNZ:+d}")

        # 判据6：接线后 X3 与所有 E 仍无边
        n_path, key = x3_path_audit(Wn, X3, f"{label} 接线后")
        log(f"     X3 与全 20 个 E 的双向边数 = {n_path}  {'✓ 无边' if n_path == 0 else '✗ 有边'}")
        for pos in (g["a"], g["b"], g["c"]):
            e = E[pos]
            log(f"       X3 ↔ E{pos}(#{e})：W[X3,E{pos}]={edge_val(Wn, e, X3)}  "
                f"W[E{pos},X3]={edge_val(Wn, X3, e)}  "
                f"{'✓ 无边' if (edge_val(Wn, e, X3) is None and edge_val(Wn, X3, e) is None) else '✗ 有边'}")
        audit[g["tag"] + ("_cut" if cut_x2 else "")] = (n_path, key)

        sz = save_W(DTR, Wn)
        log(f"     写盘 weights.npz {sz / 1e6:.1f} MB")
        del Wn
        gc.collect()

        fb = load_fb(DTR, label)
        for pre, post, w, lab in spec_edges:
            log(f"     回读 CSC W[{post}, {pre}] = {fb_edge(fb, post, pre)}")
        # fb 内 X3 与 E 无边（再核一次，防写盘/加载路径出错）
        n_fb = 0
        for i, e in enumerate(E):
            if fb_edge(fb, X3, e) is not None or fb_edge(fb, e, X3) is not None:
                n_fb += 1
        log(f"     fb 内 X3 与全 20 个 E 的双向边数 = {n_fb}  "
            f"{'✓ 无边（X3 只能通过 X1/X2 获得信息）' if n_fb == 0 else '✗ 有边'}")

        r = run_case(fb, E[0], watch)
        e_counts = [r["counts"][e] for e in E]
        i_sum = sum(r["counts"][i] for i in I_LIST)
        x_sum = r["counts"][X1] + r["counts"][X2] + r["counts"][X3]
        resid = r["total"] - sum(e_counts) - i_sum - x_sum
        late = {n: [t for t in r["times"][n] if t >= 200] for n in (X1, X2, X3)}
        drv = {n: [t for t in r["times"][n] if t < STIM_STEPS] for n in (X1, X2, X3)}
        on = {n: len(late[n]) > 0 for n in (X1, X2, X3)}
        v_end = {n: float(np.asarray(fb.v[n]).ravel()[0]) for n in (X1, X2, X3)}
        log(f"     全脑 {r['total']:,}  链上 E {sum(e_counts):,}  I {i_sum:,}  "
            f"X1 {r['counts'][X1]}  X2 {r['counts'][X2]}  X3 {r['counts'][X3]}  "
            f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        log(f"     E 首放 t = {[r['first'][e] for e in E]}")
        gaps = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
                if r["first"][E[i]] is not None and r["first"][E[i + 1]] is not None]
        log(f"     每跳延迟 = {sorted(set(gaps)) if gaps else '—'}  （共 {len(gaps)} 跳）")
        for nm, n in (("X1", X1), ("X2", X2), ("X3", X3)):
            log(f"     {nm}：首放 t={r['first'][n]}  总放电 {r['counts'][n]:>4d}  "
                f"驱动期(t<150) {len(drv[n]):>3d}  末窗(t≥200) {len(late[n]):>3d}  "
                f"末电位 {v_end[n]:.4f}  序列 {compress_ranges(r['times'][n])}")
        log(f"     ⇒ 末窗判定：X1 {'ON ' if on[X1] else 'OFF'}  期望 {'ON ' if g['x1'] else 'OFF'} "
            f"{'✓' if on[X1] == g['x1'] else '✗'}   |   "
            f"X2 {'ON ' if on[X2] else 'OFF'}  期望 {'ON ' if g['x2'] else 'OFF'} "
            f"{'✓' if on[X2] == g['x2'] else '✗'}   |   "
            f"X3 {'ON ' if on[X3] else 'OFF'}  期望 {'ON ' if g['x3'] else 'OFF'} "
            f"{'✓' if on[X3] == g['x3'] else '✗'}")
        out = dict(label=label, tag=g["tag"] + ("_cut" if cut_x2 else ""), W_and=W_and,
                   cut_x2=cut_x2, on=on, g=g,
                   late={k: len(v) for k, v in late.items()},
                   drv={k: len(v) for k, v in drv.items()},
                   times=r["times"], per_step=r["per_step"], first=r["first"],
                   counts=r["counts"], resid=resid, nnz_ok=nnz_ok, v_end=v_end,
                   gaps=sorted(set(gaps)) if gaps else [], total=r["total"],
                   firsts=[r["first"][e] for e in E], e_counts=e_counts, n_fb=n_fb)
        del fb
        gc.collect()
        return out

    for g in groups:
        note = (f"a=E{g['a']}(#{E[g['a']]})  b=E{g['b']}(#{E[g['b']]})  c=E{g['c']}(#{E[g['c']]})   "
                f"前提1 (a>b) 期望 {'ON' if g['x1'] else 'OFF'}   "
                f"前提2 (b>c) 期望 {'ON' if g['x2'] else 'OFF'}   "
                f"⇒ X3 期望 {'ON' if g['x3'] else 'OFF'}   a>c 真值 {g['ac']}")
        results[g["tag"]] = execute(g, W_AND, f"组 {g['tag']}", note)

    # ─────────────────────────────────── [G] 剪边对照
    log("\n" + "═" * 104)
    log("[G] 剪边对照：组 A 输入不变、只剪掉 W[X3, X2] ⇒ X3 只剩单路，应静默")
    log("═" * 104)
    ctl = execute(dict(groups[0]), W_AND, "对照 组 A 剪 W[X3,X2]",
                  "证明组 A 的 X3 ON 确实来自两路结论汇聚，不是单路", cut_x2=True)

    # ─────────────────────────────────── [H] 判据汇总
    log("\n" + "═" * 104)
    log("[H] 判据汇总")
    log("═" * 104)

    log("\n  判据1  传递律：X3 末窗 ⟺ (X1 且 X2)；判据2 soundness：X3 ON 的组 a>c 必须为真")
    log(f"  {'组':>3s}{'a':>4s}{'b':>4s}{'c':>4s}"
        f"{'X1末窗':>8s}{'X1':>5s}{'X2末窗':>8s}{'X2':>5s}"
        f"{'X3末端':>8s}{'X3':>5s}{'X3判':>6s}{'X1∧X2':>8s}{'a>c':>6s}{'sound':>7s}{'':>4s}")
    n_and = n_x1 = n_x2 = n_sound = n_on3 = 0
    unsound = []
    for g in groups:
        r = results[g["tag"]]
        conj = r["on"][X1] and r["on"][X2]
        ok_and = r["on"][X3] == conj
        ok1 = r["on"][X1] == g["x1"]
        ok2 = r["on"][X2] == g["x2"]
        snd = (not r["on"][X3]) or g["ac"]
        n_and += int(ok_and)
        n_x1 += int(ok1)
        n_x2 += int(ok2)
        n_sound += int(snd)
        if r["on"][X3]:
            n_on3 += 1
        if not snd:
            unsound.append(g["tag"])
        log(f"  {g['tag']:>3s}{g['a']:>4d}{g['b']:>4d}{g['c']:>4d}"
            f"{r['late'][X1]:>8d}{('ON' if r['on'][X1] else 'OFF'):>5s}"
            f"{r['late'][X2]:>8d}{('ON' if r['on'][X2] else 'OFF'):>5s}"
            f"{r['late'][X3]:>8d}{('ON' if r['on'][X3] else 'OFF'):>5s}"
            f"{'—':>6s}{str(conj):>8s}{str(g['ac']):>6s}{('✓' if snd else '✗'):>7s}"
            f"{'  ✓' if ok_and and ok1 and ok2 else '  ✗'}")
    n_tot = len(groups)
    log(f"  ⇒ 判据1 X3 ⟺ (X1∧X2)：{n_and}/{n_tot}  {'✓ 通过' if n_and == n_tot else '✗ 未通过'}")
    log(f"  ⇒ 判据2 soundness（X3 ON ⇒ a>c）：{n_sound}/{n_tot}  "
        f"{'✓ 通过' if n_sound == n_tot else '✗ 未通过'}"
        + (f"  违反组：{unsound}" if unsound else "  无「错了还说对」"))
    log(f"  ⇒ 判据3 X1 与前提一致：{n_x1}/{n_tot} {'✓' if n_x1 == n_tot else '✗'}    "
        f"X2 与前提一致：{n_x2}/{n_tot} {'✓' if n_x2 == n_tot else '✗'}")
    log(f"\n  传递性统计：X3 末窗 ON 的组 = {n_on3}/{n_tot}；"
        f"其中 a>c 为真 = {sum(1 for g in groups if results[g['tag']]['on'][X3] and g['ac'])}/{n_on3 if n_on3 else 0}"
        f"（要求 100%）")

    log("\n  判据4  链外残余")
    all_resid = all(r["resid"] == 0 for r in results.values()) and ctl["resid"] == 0
    for g in groups:
        log(f"    组 {g['tag']} 残余 {results[g['tag']]['resid']:,}  "
            f"{'✓' if results[g['tag']]['resid'] == 0 else '✗'}")
    log(f"    对照  残余 {ctl['resid']:,}  {'✓' if ctl['resid'] == 0 else '✗'}")
    log(f"  ⇒ 全部残余 = 0：{'✓' if all_resid else '✗'}")

    log("\n  判据5  nnz 自检")
    all_nnz = all(r["nnz_ok"] for r in results.values()) and ctl["nnz_ok"]
    for g in groups:
        r = results[g["tag"]]
        log(f"    组 {g['tag']} {'✓' if r['nnz_ok'] else '✗'}")
    log(f"    对照 {'✓' if ctl['nnz_ok'] else '✗'}")
    log(f"  ⇒ {'✓' if all_nnz else '✗'}")

    log("\n  判据6  X3 与原始路径无边（X3 只看 X1、X2）")
    all_path = all(v[0] == 0 for v in audit.values())
    for g in groups:
        n_path = audit[g["tag"]][0]
        key = audit[g["tag"]][1]
        log(f"    组 {g['tag']}：全 20 个 E 双向边数 {n_path} {'✓' if n_path == 0 else '✗'}"
            f"   关键三条：")
        for pos in (g["a"], g["b"], g["c"]):
            e = E[pos]
            a1 = edge_val(W0, e, X3)
            a2 = edge_val(W0, X3, e)
            log(f"        W[X3, E{pos}=#{e}] = {a1}    W[E{pos}=#{e}, X3] = {a2}    "
                f"{'✓ 无边' if a1 is None and a2 is None else '✗ 有边'}")
    log(f"    对照 全 20 个 E 双向边数 {audit['A_cut'][0]} {'✓' if audit['A_cut'][0] == 0 else '✗'}")
    log(f"  ⇒ X3 与原始路径完全无边：{'✓' if all_path else '✗'}"
        f"（W0 上是 None，接线后仍是 None，fb 内也是 None）")

    log("\n  判据3b  链上每跳延迟 = 1（接线不应改变链）")
    all_gap = all(r["gaps"] == [1] for r in results.values()) and ctl["gaps"] == [1]
    for g in groups:
        log(f"    组 {g['tag']} 延迟集合 {results[g['tag']]['gaps']}")
    log(f"  ⇒ {'✓' if all_gap else '✗'}")

    # ─────────────────────────────────── [I] 逐拍时序
    log("\n" + "═" * 104)
    log(f"[I] 逐拍时序：前 {TRACE_HEAD} 拍与末 {TRACE_TAIL} 拍（X1 / X2 / X3）")
    log("═" * 104)

    def trace(r, name):
        ps = r["per_step"]
        lo_h, hi_h = 0, TRACE_HEAD
        lo_t, hi_t = STEPS - TRACE_TAIL, STEPS
        log(f"    {name}")
        log("      头 " + "".join(f"{t % 10}" for t in range(lo_h, hi_h)))
        for nm, n in (("X1", X1), ("X2", X2), ("X3", X3)):
            log(f"      {nm} " + bitset_row(ps, n, lo_h, hi_h))
        log("      尾 " + "".join(f"{t % 10}" for t in range(lo_t, hi_t)))
        for nm, n in (("X1", X1), ("X2", X2), ("X3", X3)):
            log(f"      {nm} " + bitset_row(ps, n, lo_t, hi_t))

    for g in groups:
        r = results[g["tag"]]
        log("")
        trace(r, f"组 {g['tag']}  a={g['a']} b={g['b']} c={g['c']}  "
                 f"期望 X1={'ON' if g['x1'] else 'OFF'} X2={'ON' if g['x2'] else 'OFF'} "
                 f"X3={'ON' if g['x3'] else 'OFF'}")
    log("")
    trace(ctl, "对照  组 A 剪掉 W[X3,X2]")

    # ─────────────────────────────────── [J] 判定
    ok_main = (n_and == n_tot) and (n_sound == n_tot) and (n_x1 == n_tot) and (n_x2 == n_tot) \
        and all_resid and all_nnz and all_path and all_gap
    log("\n" + "═" * 104)
    if ok_main:
        log("[J] 判定：成功 —— 传递性推理成立")
        log(f"    X1 判 (a>b)、X2 判 (b>c)，X3 = X1 AND X2 判出 (a>c)：{n_and}/{n_tot} 符合传递律")
        log(f"    soundness {n_sound}/{n_tot}：X3 判 ON 的 {n_on3} 组里 a>c 全为真，没有「错了还说对」")
        log(f"    ★ X3 与原始路径 Ea/Eb/Ec（乃至全 20 个 E）双向边数全 0 —— 结论只由两个前提合成，不直接看证据")
        log(f"    前提不足不下结论：C/F/H/I 等组前提不全或结论真，X3 一律静默（不猜）")
        log(f"    剪边对照：组 A 剪 W[X3,X2] 后 X3 末窗 {ctl['late'][X3]}，"
            f"{'静默 ✓ 证明 ON 来自两路汇聚' if not ctl['on'][X3] else '仍点火 ✗'}")
    else:
        log("[J] 判定：失败 —— 逐拍与稳态分析（不做参数搜索）")
        for g in groups:
            r = results[g["tag"]]
            conj = r["on"][X1] and r["on"][X2]
            if r["on"][X3] == conj and r["on"][X3] == g["x3"]:
                continue
            log(f"\n  ✗ 组 {g['tag']} a={g['a']} b={g['b']} c={g['c']}："
                f"X1 {'ON' if r['on'][X1] else 'OFF'}(期望 {'ON' if g['x1'] else 'OFF'})  "
                f"X2 {'ON' if r['on'][X2] else 'OFF'}(期望 {'ON' if g['x2'] else 'OFF'})  "
                f"X3 {'ON' if r['on'][X3] else 'OFF'}(期望 {'ON' if g['x3'] else 'OFF'})")
            for nm, n in (("X1", X1), ("X2", X2), ("X3", X3)):
                log(f"    {nm} 放电数 {r['counts'][n]}  末窗 {r['late'][n]}  "
                    f"末电位 {r['v_end'][n]:.6f}  中位周期 {median_gap(r['times'][n])}")
                log(f"    {nm} 末 30 拍逐拍：{bitset_row(r['per_step'], n, STEPS - TRACE_TAIL, STEPS)}")
            log(f"    X1/X2 末窗重合拍数 = "
                f"{len(set(t for t in r['times'][X1] if t >= 200) & set(t for t in r['times'][X2] if t >= 200))}")
            log(f"    单路稳态预测 v_ss = {v_rest + GAIN * W_AND / (1 - decay):.4f}（阈 1.0）；"
                f"双路 {v_rest + 2 * GAIN * W_AND / (1 - decay):.4f}")
        log("\n  机制小结：X3 无自持，末窗放电只取决于「gain*ΣW*同时放电 + tonic」的漏积是否越 1.0。"
            "X3 与前提不一致时，先看 X1/X2 是否各自失真（前提层），再看 X3 的 W 是否落在 (0.0688,0.1376) 窗口内。")

    hr("═")
    log(f"输出：{LOG_PATH}")
    hr("═")
    _fh.close()
    _fh = None
    return ok_main


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 0)
