"""P28：比较器的深度分辨率 Δ_min —— 扫描 Δ，再用可用 Δ 重做传递性

背景（P27 的实测现象）
----------------------
P25/P26 用间隔 Δ=5、6 的比较器全部判对；P27 把三位置 c 放到 12−2Δ 上（Δ=3、4），
X2 卡在 OFF，且失败形态指向「比较器分辨不出 Δ=3 的远近」。

比较器机制（P25 已验证，方向 W[post, pre]）
-------------------------------------------
    W[X, E_set] = +60      E_set = 更靠链末端的节点（应更晚到）
    W[X, E_rst] = −60      E_rst = 更靠链源的节点（应更早到）
    W[X, X]     = +30      自持；一旦点火，每拍 +30*0.3 = +9 ⇒ 单靠自己就够维持
    ⇒ 点火后的命运由「谁的脉冲后到」决定：+60 后到 ⇒ 自持上线 = ON；
      −60 后到 ⇒ 把 v 打进负值，约 6 拍才爬回来 ⇒ OFF

本次要回答的问题
----------------
    [A] 固定远节点 E12、近节点 E(12−Δ)，Δ ∈ {1..8}：X 的 ON/OFF 表 ⇒ Δ_min
        再跑反向（远/近互换、接线跟着换），期望 OFF；双向都对才算 Δ 可用
    [B] 用 Δ_min（≥5 时取 5）重做三位置传递性 a>b, b>c ⇒ a>c，4 组

判据
----
    1  [A] 完整 Δ→ON/OFF 表 + 明确的 Δ_min
    2  [B] X3 末窗 ⟺ (X1 且 X2)，4/4
    3  soundness：所有 X3=ON 的组 a>c 必须为真（最重要）
    4  X1/X2 各自与前提一致
    5  链外残余 = 0
    6  nnz 自检；X3 与 Ea/Eb/Ec 无边（逐条查）
    7  若 [A] 全 ON 或全 OFF ⇒ 如实报告「Δ_min 推测不成立」+ 逐拍证据（Δ=1/3/6）

读出口径（沿用 P25–P27）
------------------------
    刺激只在前 150 步加在 E0；双稳态读数 = 撤输入之后还活着吗：
        末窗 t >= 200 的放电数 > 0  ⇔  ON

硬约束：一次运行到底；不调参搜索；只写本脚本/本日志/新建 data/fly-data-res；
        数据只从 data/fly-data-depth20 复制；不改 docs；不 commit。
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
DRES = os.path.join(ROOT, "data", "fly-data-res")           # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p28_res.log")

STEPS = 300
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0             # E_set → X
W_RST = -60.0            # E_rst → X
W_SELF = 30.0            # X → X
W_AND = 0.103            # P26 标定：单路不过阈（v_ss=0.9428），双路过阈（1.1130）

BASE_NNZ = 25582997      # depth20 = 基线 25,582,938 + 19 链 + 40 抑制
CELL_TYPE = "KCab"

FAR_POS = 12             # [A] 的远节点固定 E12
DELTAS = [1, 2, 3, 4, 5, 6, 7, 8]

TRACE_HEAD = 30
TRACE_TAIL = 30
LATE_LO = 200

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

_fh = None


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)
    if _fh is not None:
        _fh.write(msg + "\n")
        _fh.flush()


def hr(ch="=", n=106):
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


def train_stats(ts, lo=LATE_LO, hi=STEPS):
    """某节点在 [lo, hi) 的放电序列统计：条数 / 占空比 / 中位间隔 / 中位时刻。"""
    w = [t for t in ts if lo <= t < hi]
    n = len(w)
    span = hi - lo
    return dict(n=n, duty=(n / span if span else 0.0), gap=median_gap(w),
                med=(float(np.median(w)) if w else None), ts=w)


def trace(r, name, nodes):
    ps = r["per_step"]
    lo_h, hi_h = 0, TRACE_HEAD
    lo_t, hi_t = STEPS - TRACE_TAIL, STEPS
    log(f"    {name}")
    log("      头 " + "".join(f"{t % 10}" for t in range(lo_h, hi_h)))
    for nm, n in nodes:
        log(f"      {nm:<3s}" + bitset_row(ps, n, lo_h, hi_h))
    log("      尾 " + "".join(f"{t % 10}" for t in range(lo_t, hi_t)))
    for nm, n in nodes:
        log(f"      {nm:<3s}" + bitset_row(ps, n, lo_t, hi_t))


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


def x3_path_audit(W, X3, tag, detail_lines=True):
    """逐条查询 X3 与链上每个 E 的双向边；返回 (总边数, 三条关键位置各自的读数)。"""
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
        alt = os.path.join(ROOT, "results", "p28_res_run2.log")
        log(f"[警告] {LOG_PATH} 被占用，改写 {alt}")
        _fh = open(alt, "w", encoding="utf-8")

    t_start = time.time()
    hr("═")
    log("P28  比较器分辨率扫描：Δ → ON/OFF 表，求 Δ_min；再用可用 Δ 重做传递性")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")
    log("P27 现象：Δ=5、6 的比较器（P25/P26）全对；Δ=3、4 时 X2 卡 OFF，"
        "失败形态指向「比较器分辨不出 Δ=3」")
    log("本次直接量：固定远节点 E12、近节点 E(12−Δ)，Δ=1..8，双向各跑一次")

    # ─────────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-res（唯一复制来源：data/fly-data-depth20 原件）")
    log("    不复制 fly-data-trans / fly-data-and / fly-data-compare（都含已接线或剪边写回）")
    if os.path.isdir(DRES):
        for _ in range(5):
            try:
                shutil.rmtree(DRES)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-res")
    os.makedirs(DRES, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DRES, fn))
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DRES, fn)) / 1e6:8.1f} MB  ✓")
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DRES, "weights.npz"), "rb").read())
    log(f"    与 depth20 逐字节相同：{'✓' if same else '✗'}")
    W0_nnz_check = read_W(DRES).nnz
    log(f"    重量 nnz = {W0_nnz_check:,}  "
        f"{'✓ 等于 BASE_NNZ' if W0_nnz_check == BASE_NNZ else '✗ 与 BASE_NNZ 不符'}")
    if W0_nnz_check != BASE_NNZ:
        log("    ✗ 数据基线不符，终止（不做任何自动修补）")
        hr("═")
        _fh.close()
        return False

    # ─────────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链与 I 回路（CSR 读）")
    t0 = time.time()
    W0 = read_W(DRES)
    log(f"    读盘 {time.time() - t0:.1f}s   W {W0.shape[0]:,}×{W0.shape[1]:,}   nnz={W0.nnz:,}  "
        f"（depth20 已知 {BASE_NNZ:,}）  {'✓' if W0.nnz == BASE_NNZ else '✗'}")
    log(f"    data dtype={W0.data.dtype}  indices dtype={W0.indices.dtype}")

    log("\n    [A1] 链 19 条 +30（W[E(i+1), E(i)] = +30，CSR 读）")
    ok_chain = True
    for i in range(len(E) - 1):
        v = edge_val(W0, E[i], E[i + 1])
        if v is None or abs(v - CHAIN_W) > 1e-3:
            ok_chain = False
            log(f"        ✗ E{i}→E{i+1} 读到 {v}")
    log(f"        19/19 链边 = +30：{'✓' if ok_chain else '✗'}")
    log(f"    反向控制（不该有 +30）：W[E1, E0] = {edge_val(W0, E[1], E[0])}  "
        f"W[E0, E19] = {edge_val(W0, E[19], E[0])}")
    log(f"    本次要用的三个位置（E 链索引）读数：E{FAR_POS}=#{E[FAR_POS]}  "
        f"E12 上游 E11=#{E[11]}  W[E12,E11]={edge_val(W0, E[11], E[12])}")

    log("\n    [A2] 抑制回路 40 条（E→I +40 / I→E −40）")
    ok_inh = True
    for i in range(len(E)):
        a = edge_val(W0, E[i], I_LIST[i])
        b = edge_val(W0, I_LIST[i], E[i])
        if a is None or b is None or abs(a - W_EI) > 1e-3 or abs(b - W_IE) > 1e-3:
            ok_inh = False
            log(f"        ✗ I{i}=#{I_LIST[i]} 读到 E→I={a}  I→E={b}")
    log(f"        20 对 E↔I 全对：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────────── [B] 选读出节点
    log("\n[B] 选读出节点（cell_type=KCab，与 E、I 无原生边，互相无原生边）")
    log("    [A] 用第一个候选节点 X（同一节点跑全部 Δ，保证可比）；[B] 另取三个 X1/X2/X3")
    with np.load(os.path.join(DRES, "brain.npz")) as meta:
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
    log(f"    剔除与链有原生边/原生自接边 {n_clash:,} 个；合格候选 {len(cand):,} 个")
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
    XA = int(picked[0])      # [A] 的比较器节点；同时是 [B] 的 X1，保证可比
    log(f"    ⇒ [A] X = #{XA}  out_deg={int(out_deg[XA])}  in_deg={int(in_deg[XA])}  "
        f"（同一节点也用作 [B] 的 X1）")
    log(f"    ⇒ [B] 三个读出节点 #{picked[0]} / #{picked[1]} / #{picked[2]}")
    log(f"    三者互相原生边：{free_between(picked[0], picked[1])} / "
        f"{free_between(picked[0], picked[2])} / {free_between(picked[1], picked[2])}"
        "（True = 无原生边）")
    log(f"    原生自接边：#{picked[0]} {edge_val(W0, picked[0], picked[0])}  "
        f"#{picked[1]} {edge_val(W0, picked[1], picked[1])}  "
        f"#{picked[2]} {edge_val(W0, picked[2], picked[2])}（None = 无，故 X3 天然不带自持）")

    # ─────────────────────────────────── [C] 首批加载 + CSC 金标准
    log("\n[C] 首批加载 FlyBrain（未接线），fb 内部 CSC 读法金标准自检（先于任何接线）")
    fb = load_fb(DRES, "depth20-orig")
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
    log(f"        真空跑 60 步（未接线、gain={GAIN}）：全脑放电 = {blank:,}  "
        f"{'✓ 基线静默' if blank == 0 else '⚠ 基线不静默'}")

    decay = float(fb.decay)
    tonic = float(fb.tonic)
    v_rest = tonic / (1 - decay)
    rise = GAIN / (1 - decay)                     # 单步单位输入的稳态增益
    log(f"        解析：v ← v*decay + gain*ΣW + tonic；decay={decay:.6f} tonic={tonic:.4f}")
    log(f"              v_rest = {v_rest:.6f}；每单位突触输入贡献 {rise:.4f}")
    log(f"              自持 +{W_SELF:g} ⇒ 每拍 +{GAIN * W_SELF:.2f}（远大于阈 1.0，一旦点火即永久）")
    log(f"              复位 {W_RST:g} ⇒ 每拍 {GAIN * W_RST:.2f}；从 v=0 被踢到 {GAIN * W_RST + tonic:.2f} 后"
        f"，需约 {int(np.ceil(np.log((1 - GAIN * W_RST - tonic) / (-GAIN * W_RST - tonic)) / -np.log(decay)))} 拍"
        f"爬回阈（这就是「谁后到谁赢」的物理量）")
    del fb
    gc.collect()

    # ─────────────────────────────────── 通用执行器
    watch_A = E + list(I_LIST) + [XA]
    results = {}
    seq = {"n": 0}

    def execute(label, edges, watch, nodes, note="", audit_node=None, expect=None):
        """edges: [(pre, post, w, human)]；nodes: [(nm, node)] 读出集合"""
        seq["n"] += 1
        log(f"\n  ── {label}" + (f"    {note}" if note else ""))
        for pre, post, w, lab in edges:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<42s} W[{post}, {pre}] += {w:+g}"
                f"   原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_nnz(W0, [(a, b, c) for a, b, c, _ in edges])
        Wn, _detail = build_case(W0, edges)
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        n_zero = int((Wn.data == 0).sum())
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}   （0 值边 {n_zero}）  Δ={Wn.nnz - BASE_NNZ:+d}")
        n_path = None
        if audit_node is not None:
            n_path, _key = x3_path_audit(Wn, audit_node, f"{label} 接线后")
            log(f"     X3 与全 20 个 E 的双向边数 = {n_path}  {'✓ 无边' if n_path == 0 else '✗ 有边'}")
        sz = save_W(DRES, Wn)
        log(f"     写盘 weights.npz {sz / 1e6:.1f} MB")
        del Wn
        gc.collect()

        fb = load_fb(DRES, label)
        bad = 0
        for pre, post, w, lab in edges:
            v = fb_edge(fb, post, pre)
            if not isinstance(v, float) or abs(v - w) > 1e-3:
                bad += 1
                log(f"     ✗ 回读 CSC W[{post}, {pre}] = {v}（应为 {w:+g}）")
        log(f"     回读 CSC {len(edges)}/{len(edges)} 条边 = {'✓' if bad == 0 else f'✗ {bad} 条不符'}")
        if audit_node is not None:
            n_fb = sum(1 for e in E
                       if fb_edge(fb, audit_node, e) is not None or fb_edge(fb, e, audit_node) is not None)
            log(f"     fb 内 X3 与全 20 个 E 的双向边数 = {n_fb}  "
                f"{'✓ 无边（X3 只能通过 X1/X2 获得信息）' if n_fb == 0 else '✗ 有边'}")

        r = run_case(fb, E[0], watch)
        e_counts = [r["counts"][e] for e in E]
        i_sum = sum(r["counts"][i] for i in I_LIST)
        x_sum = sum(r["counts"][n] for _nm, n in nodes)
        resid = r["total"] - sum(e_counts) - i_sum - x_sum
        on = {n: len([t for t in r["times"][n] if t >= LATE_LO]) > 0 for _nm, n in nodes}
        v_end = {n: float(np.asarray(fb.v[n]).ravel()[0]) for _nm, n in nodes}
        log(f"     全脑 {r['total']:,}  链上 E {sum(e_counts):,}  I {i_sum:,}  "
            f"读出 {x_sum}  ⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        gaps = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
                if r["first"][E[i]] is not None and r["first"][E[i + 1]] is not None]
        log(f"     E 首放 t = {[r['first'][e] for e in E]}")
        log(f"     每跳延迟 = {sorted(set(gaps)) if gaps else '—'}  （共 {len(gaps)} 跳）")
        for nm, n in nodes:
            late = [t for t in r["times"][n] if t >= LATE_LO]
            log(f"     {nm:<4s}：首放 t={r['first'][n]}  总放电 {r['counts'][n]:>4d}  "
                f"末窗(t≥{LATE_LO}) {len(late):>3d}  末电位 {v_end[n]:.6f}  "
                f"中位周期 {median_gap(r['times'][n])}  序列 {compress_ranges(r['times'][n])}")
        if expect is not None:
            ok = all(on[n] == expect[nm] for nm, n in nodes)
            log(f"     ⇒ 末窗判定 " + "  ".join(
                f"{nm} {'ON ' if on[n] else 'OFF'}(期望 {'ON ' if expect[nm] else 'OFF'})"
                f" {'✓' if on[n] == expect[nm] else '✗'}" for nm, n in nodes))
        out = dict(label=label, on=on, v_end=v_end, resid=resid, nnz_ok=nnz_ok, n_path=n_path,
                   times={k: list(v) for k, v in r["times"].items()},
                   per_step=r["per_step"], first=dict(r["first"]), counts=dict(r["counts"]),
                   gaps=sorted(set(gaps)) if gaps else [], total=r["total"],
                   firsts=[r["first"][e] for e in E], n_fb=(None if audit_node is None else n_fb),
                   e_counts=e_counts, nodes=[n for _nm, n in nodes])
        del fb
        gc.collect()
        return out

    # ═══════════════════════════════════ [D] 分辨率扫描
    log("\n" + "═" * 106)
    log("[D] 分辨率扫描：固定远节点 E12，近节点 E(12−Δ)，Δ = 1..8")
    log("    正向（远=置位 +60，近=复位 −60）期望 ON；反向（远/近互换接线）期望 OFF")
    log("════════════════════════════════════════════════════════════════════════════════════════════════════════")
    far = FAR_POS
    scan = {}
    for d in DELTAS:
        near = far - d
        for rev in (False, True):
            s_idx, r_idx = (near, far) if rev else (far, near)
            tag = f"Δ={d}{'R' if rev else 'F'}"
            edges = [
                (E[s_idx], XA, W_SET, f"E{s_idx}(#{E[s_idx]}) → X 置位 +{W_SET:g}"
                                      f"（{'近' if rev else '远'}端）"),
                (E[r_idx], XA, W_RST, f"E{r_idx}(#{E[r_idx]}) → X 复位 {W_RST:g}"
                                      f"（{'远' if rev else '近'}端）"),
                (XA, XA, W_SELF, f"X → X 自持 +{W_SELF:g}"),
            ]
            note = (f"远端 E{far}(#{E[far]})  近端 E{near}(#{E[near]})  "
                    f"建议置位侧 = {'E'+str(near)+'（反向）' if rev else 'E'+str(far)+'（正向）'}")
            res = execute(f"扫描 {tag}", edges, watch_A, [("X", XA)], note=note,
                          expect={"X": not rev})
            res.update(delta=d, rev=rev, far=far, near=near, s_idx=s_idx, r_idx=r_idx)
            scan[(d, rev)] = res

    # ═══════════════════════════════════ [E] Δ 表
    log("\n" + "═" * 106)
    log("[E] Δ → ON/OFF 表")
    log("═" * 106)
    log(f"  {'Δ':>3s}{'方向':>5s}{'置位侧':>8s}{'复位侧':>8s}"
        f"{'X末窗':>7s}{'X末电位':>10s}{'中位周期':>9s}{'X首放':>7s}{'X总放电':>9s}"
        f"{'判定':>6s}{'期望':>6s}{'':>4s}")
    dmin = None
    for d in DELTAS:
        for rev in (False, True):
            r = scan[(d, rev)]
            on = r["on"][XA]
            exp = not rev
            line = (f"  {d:>3d}{('反向' if rev else '正向'):>5s}"
                    f"{'E'+str(r['s_idx']):>8s}{'E'+str(r['r_idx']):>8s}"
                    f"{len([t for t in r['times'][XA] if t >= LATE_LO]):>7d}"
                    f"{r['v_end'][XA]:>10.6f}"
                    f"{(median_gap(r['times'][XA]) if median_gap(r['times'][XA]) is not None else float('nan')):>9.2f}"
                    f"{str(r['first'][XA]):>7s}{r['counts'][XA]:>9d}"
                    f"{('ON' if on else 'OFF'):>6s}{('ON' if exp else 'OFF'):>6s}"
                    f"{'  ✓' if on == exp else '  ✗'}")
            log(line)

    log("")
    log(f"  {'Δ':>3s}{'正向':>8s}{'反向':>8s}{'双向可用':>10s}")
    ok_pairs = []
    for d in DELTAS:
        f_on = scan[(d, False)]["on"][XA]
        r_on = scan[(d, True)]["on"][XA]
        usable = f_on and (not r_on)
        if usable:
            ok_pairs.append(d)
        log(f"  {d:>3d}{('ON' if f_on else 'OFF'):>8s}{('ON' if r_on else 'OFF'):>8s}"
            f"{('✓' if usable else '✗'):>10s}")
    if ok_pairs:
        dmin = min(ok_pairs)
    log("")
    if dmin is not None:
        log(f"  ⇒ Δ_min = {dmin}（最小使「正向 ON 且反向 OFF」同时成立的间隔）")
        bad = [d for d in DELTAS if d < dmin]
        if bad:
            log(f"     不可用区间：Δ ∈ {bad}（正向也判 OFF 或反向也判 ON）")
        if dmin > 1:
            log(f"     即 Δ < {dmin} 时比较器失去分辨力 —— P27 的 Δ=3 失败与「Δ_min 推测」一致"
                if dmin > 3 else "")
    else:
        log("  ⇒ 没有任何 Δ 同时满足「正向 ON + 反向 OFF」")

    # ═══════════════════════════════════ [F] 传递性
    if dmin is None:
        d_b = None
    else:
        d_b = min(dmin, 5)
    log("\n" + "═" * 106)
    if d_b is None:
        log("[F] 传递性：跳过 —— [A] 没有给出可用的 Δ（见 [H] 的逐拍证据与结论）")
    else:
        log(f"[F] 用 Δ = {d_b} 重做传递性（Δ_min={dmin}；"
            f"{'按约定 Δ_min≥5 取 5' if dmin >= 5 else '取测得的 Δ_min'}）")
    log("═" * 106)

    groups = []
    if d_b is not None:
        a0, b0, c0 = FAR_POS, FAR_POS - d_b, FAR_POS - 2 * d_b
        log(f"    三位置：a=E{a0}(#{E[a0]})  b=E{b0}(#{E[b0]})  c=E{c0}(#{E[c0]})   （Δ={d_b}）")
        if c0 < 0:
            log("    ✗ c 位置越界，无法构造；终止传递性部分")
            d_b = None
    if d_b is not None:
        a0, b0, c0 = FAR_POS, FAR_POS - d_b, FAR_POS - 2 * d_b
        # a/b/c 是「E 链索引」，矩阵给出 (a, b, c) 三位置，未必按大小排序
        MTX = [
            ("A", a0, b0, c0, True,  True,  True,  True),
            ("B", c0, b0, a0, False, False, False, False),
            ("C", a0, c0, b0, True,  False, False, True),
            ("D", b0, c0, a0, True,  False, False, True),
        ]
        # 说明：C/D 的 a>c 真值按位置大小实算（a 位置索引 > c 位置索引）
        for tag, a, b, c, e1, e2, e3, eac in MTX:
            g = dict(tag=tag, a=a, b=b, c=c, x1=a > b, x2=b > c,
                     x3=(a > b) and (b > c), ac=a > c)
            groups.append(g)
        log(f"\n  [F1] 组表核对（派生期望 vs 任务给定）")
        log(f"    {'组':>3s}{'a':>4s}{'b':>4s}{'c':>4s}{'X1期望':>8s}{'X2期望':>8s}"
            f"{'X3期望':>8s}{'a>c真值':>9s}{'核对':>6s}")
        ok_matrix = True
        for g, given in zip(groups, [(m[4], m[5], m[6], m[7]) for m in MTX]):
            match = (g["x1"], g["x2"], g["x3"], g["ac"]) == tuple(given)
            ok_matrix = ok_matrix and match
            log(f"    {g['tag']:>3s}{g['a']:>4d}{g['b']:>4d}{g['c']:>4d}"
                f"{('ON' if g['x1'] else 'OFF'):>8s}{('ON' if g['x2'] else 'OFF'):>8s}"
                f"{('ON' if g['x3'] else 'OFF'):>8s}{str(g['ac']):>9s}"
                f"{'  ✓' if match else '  ✗'}")
        log(f"  ⇒ 派生逻辑与任务表一致：{'✓' if ok_matrix else '✗'}")

        def spec_for(g):
            spec = []
            for X, hi, lo, nm in ((XB1, g["a"], g["b"], "X1"), (XB2, g["b"], g["c"], "X2")):
                if hi == lo:
                    spec.append((X, X, W_SELF, f"{nm} → {nm} 自持（并列，比较边不接）"))
                else:
                    spec.append((E[hi], X, W_SET, f"E{hi}(#{E[hi]}) → {nm} 置位 +{W_SET:g}"))
                    spec.append((E[lo], X, W_RST, f"E{lo}(#{E[lo]}) → {nm} 复位 {W_RST:g}"))
                    spec.append((X, X, W_SELF, f"{nm} → {nm} 自持 +{W_SELF:g}"))
            spec.append((XB1, XB3, W_AND, f"X1 → X3  AND 输入 +{W_AND:g}"))
            spec.append((XB2, XB3, W_AND, f"X2 → X3  AND 输入 +{W_AND:g}"))
            return spec

        XB1, XB2, XB3 = picked[0], picked[1], picked[2]
        watch_B = E + list(I_LIST) + [XB1, XB2, XB3]
        log(f"\n    读出节点：X1=#{XB1}(in_deg={int(in_deg[XB1])})  "
            f"X2=#{XB2}(in_deg={int(in_deg[XB2])})  X3=#{XB3}(in_deg={int(in_deg[XB3])})")
        log(f"    watch = E(20) + I_LIST(20) + 3 读出 = {len(watch_B)} 个节点")

        for g in groups:
            note = (f"a=E{g['a']}(#{E[g['a']]})  b=E{g['b']}(#{E[g['b']]})  c=E{g['c']}(#{E[g['c']]})   "
                    f"前提1(a>b) 期望 {'ON' if g['x1'] else 'OFF'}   "
                    f"前提2(b>c) 期望 {'ON' if g['x2'] else 'OFF'}   "
                    f"⇒ X3 期望 {'ON' if g['x3'] else 'OFF'}   a>c 真值 {g['ac']}")
            res = execute(f"组 {g['tag']}", spec_for(g), watch_B,
                          [("X1", XB1), ("X2", XB2), ("X3", XB3)], note=note, audit_node=XB3,
                          expect={"X1": g["x1"], "X2": g["x2"], "X3": g["x3"]})
            res.update(g=g)
            results[g["tag"]] = res
            # 判据：X3 与 Ea/Eb/Ec 逐个查询并打印
            for pos in (g["a"], g["b"], g["c"]):
                e = E[pos]
                log(f"       X3 ↔ E{pos}(#{e})：W[X3,E{pos}]={edge_val(W0, e, XB3)}  "
                    f"W[E{pos},X3]={edge_val(W0, XB3, e)}  "
                    f"{'✓ 无边' if (edge_val(W0, e, XB3) is None and edge_val(W0, XB3, e) is None) else '✗ 有边'}")

    # ═══════════════════════════════════ [G] 判据汇总
    log("\n" + "═" * 106)
    log("[G] 判据汇总")
    log("═" * 106)

    log("\n  判据1  [A] Δ → ON/OFF 表")
    log(f"    正向 ON 的 Δ：{[d for d in DELTAS if scan[(d, False)]['on'][XA]]}")
    log(f"    反向 OFF 的 Δ：{[d for d in DELTAS if not scan[(d, True)]['on'][XA]]}")
    log(f"    Δ_min = {dmin}")

    if not groups:
        log("\n  判据2-5  传递性：未执行（[A] 未给出可用 Δ）")
    else:
        log("\n  判据2  传递律：X3 末窗 ⟺ (X1 且 X2)；判据3 soundness：X3 ON ⇒ a>c 必须真")
        log(f"  {'组':>3s}{'a':>4s}{'b':>4s}{'c':>4s}"
            f"{'X1末窗':>8s}{'X1':>5s}{'X2末窗':>8s}{'X2':>5s}"
            f"{'X3末端':>8s}{'X3':>5s}{'X1∧X2':>8s}{'a>c':>6s}{'sound':>7s}{'':>4s}")
        n_and = n_x1 = n_x2 = n_sound = n_on3 = 0
        unsound = []
        for g in groups:
            r = results[g["tag"]]
            conj = r["on"][XB1] and r["on"][XB2]
            ok_and = r["on"][XB3] == conj
            ok1 = r["on"][XB1] == g["x1"]
            ok2 = r["on"][XB2] == g["x2"]
            snd = (not r["on"][XB3]) or g["ac"]
            n_and += int(ok_and); n_x1 += int(ok1); n_x2 += int(ok2); n_sound += int(snd)
            n_on3 += int(r["on"][XB3])
            if not snd:
                unsound.append(g["tag"])
            log(f"  {g['tag']:>3s}{g['a']:>4d}{g['b']:>4d}{g['c']:>4d}"
                f"{len([t for t in r['times'][XB1] if t >= LATE_LO]):>8d}"
                f"{('ON' if r['on'][XB1] else 'OFF'):>5s}"
                f"{len([t for t in r['times'][XB2] if t >= LATE_LO]):>8d}"
                f"{('ON' if r['on'][XB2] else 'OFF'):>5s}"
                f"{len([t for t in r['times'][XB3] if t >= LATE_LO]):>8d}"
                f"{('ON' if r['on'][XB3] else 'OFF'):>5s}"
                f"{str(conj):>8s}{str(g['ac']):>6s}{('✓' if snd else '✗'):>7s}"
                f"{'  ✓' if ok_and and ok1 and ok2 else '  ✗'}")
        n_tot = len(groups)
        log(f"  ⇒ 判据2 X3 ⟺ (X1∧X2)：{n_and}/{n_tot}  {'✓ 通过' if n_and == n_tot else '✗ 未通过'}")
        log(f"  ⇒ 判据3 soundness（X3 ON ⇒ a>c）：{n_sound}/{n_tot}  "
            f"{'✓ 通过' if n_sound == n_tot else '✗ 未通过'}"
            + (f"  违反组：{unsound}" if unsound else "  无「错了还说对」"))
        log(f"  ⇒ 判据4 X1 与前提一致 {n_x1}/{n_tot} {'✓' if n_x1 == n_tot else '✗'}   "
            f"X2 与前提一致 {n_x2}/{n_tot} {'✓' if n_x2 == n_tot else '✗'}")
        log(f"\n  传递性统计：X3 ON 的组 = {n_on3}/{n_tot}；其中 a>c 为真 = "
            f"{sum(1 for g in groups if results[g['tag']]['on'][XB3] and g['ac'])}/{n_on3 if n_on3 else 0}（要求 100%）")

        log("\n  判据5  链外残余")
        all_resid_B = all(r["resid"] == 0 for r in results.values())
        for g in groups:
            log(f"    组 {g['tag']} 残余 {results[g['tag']]['resid']:,}  "
                f"{'✓' if results[g['tag']]['resid'] == 0 else '✗'}")
        log(f"  ⇒ 传递性部分残余全 0：{'✓' if all_resid_B else '✗'}")
        log("\n  判据6  nnz 自检 / X3 与原始路径无边")
        all_nnz_B = all(r["nnz_ok"] for r in results.values())
        all_path = all(r["n_path"] == 0 and r["n_fb"] == 0 for r in results.values())
        for g in groups:
            r = results[g["tag"]]
            log(f"    组 {g['tag']} nnz {'✓' if r['nnz_ok'] else '✗'}  "
                f"接线后 X3↔E 边数 {r['n_path']}  fb 内 {r['n_fb']}  "
                f"{'✓' if r['n_path'] == 0 and r['n_fb'] == 0 else '✗'}")
        log(f"  ⇒ {'✓' if all_nnz_B and all_path else '✗'}")
        all_gap = all(r["gaps"] == [1] for r in results.values())
        log(f"\n  判据6b  链上每跳延迟 = 1：{'✓' if all_gap else '✗'}  "
            f"{[results[g['tag']]['gaps'] for g in groups]}")

    log("\n  [A] 部分的 nnz / 残余 / fb 边数自检")
    all_nnz_A = all(r["nnz_ok"] for r in scan.values())
    all_resid_A = all(r["resid"] == 0 for r in scan.values())
    log(f"    nnz 全对：{'✓' if all_nnz_A else '✗'}   链外残余全 0：{'✓' if all_resid_A else '✗'}"
        f"   （Δ=1..8 双向共 {len(scan)} 次运行）")

    # ═══════════════════════════════════ [H] 逐拍证据
    log("\n" + "═" * 106)
    log("[H] 逐拍证据：Δ=1 / Δ=3 / Δ=6 的正向与反向（含两个 E 节点与 X）")
    log("    这里回答「脉冲相位差如何决定 X 的命运」")
    log("═" * 106)
    for d in (1, 3, 6):
        for rev in (False, True):
            if (d, rev) not in scan:
                continue
            r = scan[(d, rev)]
            s_idx, r_idx = r["s_idx"], r["r_idx"]
            st_s = train_stats(r["times"][E[s_idx]])
            st_r = train_stats(r["times"][E[r_idx]])
            overlap = len(set(st_s["ts"]) & set(st_r["ts"]))
            log("")
            log(f"  Δ={d} {'反向' if rev else '正向'}：置位 E{s_idx}、复位 E{r_idx}、X 末窗="
                f"{'ON' if r['on'][XA] else 'OFF'}")
            log(f"    E{s_idx}(置位)：首放 {r['first'][E[s_idx]]}  总 {r['counts'][E[s_idx]]}  "
                f"末窗 {st_s['n']}  占空比 {st_s['duty']*100:.1f}%  中位间隔 {st_s['gap']}  "
                f"末窗中位时刻 {st_s['med']}")
            log(f"    E{r_idx}(复位)：首放 {r['first'][E[r_idx]]}  总 {r['counts'][E[r_idx]]}  "
                f"末窗 {st_r['n']}  占空比 {st_r['duty']*100:.1f}%  中位间隔 {st_r['gap']}  "
                f"末窗中位时刻 {st_r['med']}")
            log(f"    末窗同拍命中数（置位与复位同时放电）= {overlap}")
            trace(r, f"    X 末窗 {len([t for t in r['times'][XA] if t >= LATE_LO])}",
                  [(f"E{s_idx}", E[s_idx]), (f"E{r_idx}", E[r_idx]), ("X", XA)])

    if groups:
        log("\n" + "═" * 106)
        log(f"[H2] 传递性逐拍（前 {TRACE_HEAD} / 末 {TRACE_TAIL}）")
        log("═" * 106)
        for g in groups:
            r = results[g["tag"]]
            log("")
            trace(r, f"组 {g['tag']}  a={g['a']} b={g['b']} c={g['c']}  期望 X1="
                     f"{'ON' if g['x1'] else 'OFF'} X2={'ON' if g['x2'] else 'OFF'} "
                     f"X3={'ON' if g['x3'] else 'OFF'}",
                  [("X1", XB1), ("X2", XB2), ("X3", XB3)])

    # ═══════════════════════════════════ [I] 判定
    log("\n" + "═" * 106)
    if not groups:
        log("[I] 判定：传递性未执行 —— [A] 未给出可用 Δ")
        log(f"    Δ_min = {dmin}；正向 ON 的 Δ = {[d for d in DELTAS if scan[(d, False)]['on'][XA]]}")
    else:
        n_tot = len(groups)
        ok_main = (n_and == n_tot) and (n_sound == n_tot) and (n_x1 == n_tot) and (n_x2 == n_tot) \
            and all_resid_B and all_nnz_B and all_path and all_gap and (dmin is not None)
        if ok_main:
            log(f"[I] 判定：成功 —— Δ_min = {dmin}，Δ={d_b} 下传递性成立")
            log(f"    X1 判 (a>b)、X2 判 (b>c)，X3 = X1 AND X2 判出 (a>c)：{n_and}/{n_tot} 符合传递律")
            log(f"    soundness {n_sound}/{n_tot}：X3 判 ON 的 {n_on3} 组里 a>c 全为真")
            log(f"    ★ X3 与原始路径（全 20 个 E）双向边数全 0 —— 结论只由两个前提合成")
        else:
            log("[I] 判定：传递性未全通 —— 逐条列出失败组（不做参数搜索）")
            for g in groups:
                r = results[g["tag"]]
                if r["on"][XB1] == g["x1"] and r["on"][XB2] == g["x2"] and \
                        r["on"][XB3] == ((g["x1"] and g["x2"]) == g["x3"]):
                    continue
                log(f"\n  ✗ 组 {g['tag']} a={g['a']} b={g['b']} c={g['c']}："
                    f"X1 {'ON' if r['on'][XB1] else 'OFF'}(期望 {'ON' if g['x1'] else 'OFF'})  "
                    f"X2 {'ON' if r['on'][XB2] else 'OFF'}(期望 {'ON' if g['x2'] else 'OFF'})  "
                    f"X3 {'ON' if r['on'][XB3] else 'OFF'}(期望 {'ON' if g['x3'] else 'OFF'})")
                for nm, n in (("X1", XB1), ("X2", XB2), ("X3", XB3)):
                    log(f"    {nm} 放电 {r['counts'][n]}  末窗 {len([t for t in r['times'][n] if t >= LATE_LO])}"
                        f"  末电位 {r['v_end'][n]:.6f}  中位周期 {median_gap(r['times'][n])}"
                        f"  序列 {compress_ranges(r['times'][n])}")
            log(f"\n  机制提示：X3 无自持，末窗点火只取决于「gain*ΣW*同时放电 + tonic」的漏积是否越 1.0；"
                f"X3 与前提不一致时先看 X1/X2 是否各自失真（前提层）。")

    hr("═")
    log(f"总耗时 {time.time() - t_start:.1f}s   输出：{LOG_PATH}")
    hr("═")
    _fh.close()
    _fh = None
    return True


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
    sys.exit(0)
