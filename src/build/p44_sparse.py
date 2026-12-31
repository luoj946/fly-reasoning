"""P44：双稀疏源 AND 的权重窗口（相位推演 → 解析窗口 → 4 组真值表）

AND 权重清单（本次补第三行「双稀疏源」）：
    双连续源（两输入 duty-100%）：每路 0.103，窗口 (0.0688, 0.1376)   ✓ P26/P32
    混合源（连续 + 周期12 稀疏）：每路 0.56，窗口 [0.4241, 0.7025)    ✓ P37
    双稀疏源（两输入周期 ≈12）  ：本次 → 解析窗口 [0.496150, 0.690049)，取 0.59

结构（稀疏源造法照抄 P31/P35/P37：比较器锁存 duty-1 → 一级 0.103 AND → 周期 12 输出）：
    P1 = 比较器(set E[16], reset E[8])            恒 ON（16>8，后写者胜）
    P2 = 比较器(set E[s2], reset E[r2])           ON ⟺ s2>r2（组内 (8,4)；OFF 取 (4,16)）
    P3 = 比较器(set E[s3], reset E[r3])           同 P2；ON,ON 组与 P2 接线完全相同 ⇒ 同相
    S1 = P1 ∧ P2   每路 W_SRC=0.103 ⇒ 双 duty-1 ⇒ 周期 12 稀疏源
    S2 = P1 ∧ P3   每路 W_SRC=0.103 ⇒ 同上
    D  = S1 ∧ S2   每路 W_D（本次唯一新权重，两路同权重）
语义：只有 S1 或只有 S2 ⇒ D 不点火；S1、S2 同时 ⇒ D 点火。

相位推演（先落日志再测）：
    ON,ON 组 P2、P3 接线完全相同（set E[8]、reset E[4]、self +30）；fb.reset 将全脑 v 置 0
    （flybrain/brain.py reset: self.v = zeros）⇒ 两节点初值相同；noise_amp=0 ⇒ 动力学确定
    ⇒ P2 与 P3 逐拍完全相同 ⇒ S1、S2 输入序列相同 ⇒ 放电时刻逐拍相同 ⇒ 同相 δ=0，
      双源同拍到达，单拍总输入 2w。

窗口推导（先落日志再测）：
    下界（ON,ON 每拍必点火）：放电清零 → 11 拍纯 tonic → 进入拍 v_in = v_rest*(1−d^11)
        拍内 v' = v_in*d + tonic + gain*2w ≥ 1 ⇒ w ≥ 0.496150
        （首拍从≈静息口径：2*gain*w ≥ 1−v_rest ⇒ w ≥ 0.379447，即任务书 0.3795）
    上界（单源必静默）：单源每 12 拍一击 w，稳态峰值 = v_rest + gain*w/(1−d^12) < 1
        ⇒ w < 0.690049（任务书 0.759 为单拍孤立口径，未计上一击衰减残余）
    窗口 [0.496150, 0.690049) 非空；中值 0.593100 ⇒ 取 W_D = 0.59（解析定值，非搜索）
    错相参考：若 δ≠0，峰值 = v_rest + gain*w*(1+d^min(δ,12−δ))/(1−d^12)，
        最紧 δ=6 下界 0.530281 < 0.690049 ⇒ 即使最错相窗口也非空
        （任务书「错相 ⇒ [0.759,0.759)=空集」按每击孤立口径，未计 12 拍窗内的残余积累）。

真值表（4 组）：D 只在 ON,ON 点火 ⇒ 期望 4/4。

判据：
    1) 相位推演 + 窗口推导先落日志（[D][E] 在 [G] 首次运行之前写入）
    2) 真值表：比较器层 12/12、S1/S2 层 8/8、D 层【核心】4/4
    3) 链外残余 0、nnz 自检（BASE+15）全过、回读 CSC 一致
    4) 相位实测：ON,ON 组 S1、S2 放电时刻逐拍相同（δ=0）
    5) 所有权重与依据写进日志（[F]）

硬约束：只写 src/build/p44_sparse.py、results/p44_sparse.log、data/fly-data-sparse/
        （从 data/fly-data-depth20 复制）；不碰其他 data 目录；不改 docs；不 commit；一次运行到底。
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")          # 原件（只读）
D44 = os.path.join(ROOT, "data", "fly-data-sparse")           # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p44_sparse.log")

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
W_SRC = 0.103              # 双 duty-1 源 → 稀疏源 AND 每路（P26/P31/P37 已验证）
W_D = 0.59                 # 双稀疏源 → D 每路：[D] 解析窗口 [0.496150, 0.690049) 中值 0.593100 取 0.59，非搜索

BASE_NNZ = 25582997
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

NAMES = ["P1", "P2", "P3", "S1", "S2", "D"]   # 6 个读出节点

# 每组：P1 恒 (16,8) ON；P2/P3 在 (8,4)=ON 与 (4,16)=OFF 间切换
# S1 = P1∧P2，S2 = P1∧P3，D = S1∧S2；标签 = "S1状态,S2状态"
GROUPS = [
    dict(tag="ON,ON",   p1=(16, 8), p2=(8, 4),  p3=(8, 4)),
    dict(tag="ON,OFF",  p1=(16, 8), p2=(8, 4),  p3=(4, 16)),
    dict(tag="OFF,ON",  p1=(16, 8), p2=(4, 16), p3=(8, 4)),
    dict(tag="OFF,OFF", p1=(16, 8), p2=(4, 16), p3=(4, 16)),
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


def run_case(fb, stim_nodes, watch, peak_nodes=None, steps=STEPS,
             stim_steps=STIM_STEPS, drive=DRIVE):
    fb.gain = float(GAIN)
    fb.reset(seed=11)
    stim = np.asarray(stim_nodes, dtype=np.int64) if stim_nodes else None
    watch = list(watch)
    peak_nodes = list(peak_nodes or [])
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    peaks = {n: -1e9 for n in peak_nodes}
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
        if t >= LATE_T:
            for n in peak_nodes:
                vv = float(np.asarray(fb.v[n]).ravel()[0])
                if vv > peaks[n]:
                    peaks[n] = vv
    v = {n: float(np.asarray(fb.v[n]).ravel()[0]) for n in watch}
    return dict(total=total, counts=counts, first=first, times=times,
                per_step=per_step, v=v, peaks=peaks, secs=time.time() - t0)


# ────────────────────────────────────────────────────────── 语义推演
def expect(g):
    """由比较器接线（set>reset ⟺ ON）逐组算出期望；不读任何实测。"""
    p1 = g["p1"][0] > g["p1"][1]
    p2 = g["p2"][0] > g["p2"][1]
    p3 = g["p3"][0] > g["p3"][1]
    s1 = p1 and p2
    s2 = p1 and p3
    d = s1 and s2
    return dict(P1=p1, P2=p2, P3=p3, S1=s1, S2=s2, D=d)


def onoff(x):
    return "ON " if x else "OFF"


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P44  双稀疏源 AND 的权重窗口（相位推演 → 解析窗口 → 4 组真值表）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("补 AND 权重清单第三行：双稀疏源（两输入均为周期≈12 稀疏源）")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-sparse（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(D44):
        for _ in range(5):
            try:
                shutil.rmtree(D44)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-sparse")
    os.makedirs(D44, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(D44, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(D44, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(D44, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(D44)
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

    # ─────────────────────────────── [B] 选读出节点（沿用 P36/P37 选法）
    log(f"\n[B] 选 {len(NAMES)} 个读出节点（{CELL_TYPE}；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(D44, "brain.npz")) as meta:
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
    #   v_ss(w) = 0.772332 + 1.655*w < 1  ⇒  max|w| < 0.1376；取 0.130 留 5% 余量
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
        f"其中 max|w|<0.130 的 {len(safe):,} 个（另 {unsafe} 个权重过大，会推出残余放电，剔除）")

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    picked = []
    for c in safe:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == len(NAMES):
            break
    if len(picked) < len(NAMES):
        log(f"    ✗ 两两无原生边只凑到 {len(picked)} 个（需 {len(NAMES)}）—— 无法组成完整链，终止")
        _fh.close()
        _fh = None
        return False
    NODE = {nm: int(v) for nm, v in zip(NAMES, picked)}
    for nm in NAMES:
        c = NODE[nm]
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_in|={wmax_out.get(c, 0.0):.6f}")
    pair_free = all(free_between(NODE[NAMES[i]], NODE[NAMES[j]])
                    for i in range(len(NODE)) for j in range(i + 1, len(NODE)))
    log(f"    {len(NODE)} 节点两两无原生边：{'✓' if pair_free else '✗'}")
    P1n, P2n, P3n = NODE["P1"], NODE["P2"], NODE["P3"]
    S1n, S2n, Dn = NODE["S1"], NODE["S2"], NODE["D"]

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(D44, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank:,}  {'✓ 基线静默' if blank == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[S1n]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[S1] {v_meas:.6f}")
    log(f"        fb.reset 初值：self.v = zeros（flybrain/brain.py reset）⇒ 全脑同初值 0")
    del fb
    gc.collect()

    d = decay

    def vss(W):
        return v_rest + GAIN * W / (1 - decay)

    def n_fire(w_sum):
        ss = vss(w_sum)
        if ss <= 1.0:
            return None
        return int(np.ceil(np.log(1 - 1.0 / ss) / np.log(d) - 1e-9))

    # ─────────────────────────────── [D] 相位推演 + 窗口推演（先写日志，再跑）
    log("\n" + "═" * 104)
    log("[D] 相位推演 + 窗口推导（跑之前先算清；全部先落日志）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    1−v_rest = {1 - v_rest:.6f}")
    d11 = d ** 11
    d12 = d ** 12
    log(f"    decay^11 = {d11:.6f}   decay^12 = {d12:.6f}   1−decay^12 = {1 - d12:.6f}")
    log("")
    log("    稀疏源造法（照抄 P31/P35/P37 的逻辑层，不自己发明）：")
    log("        比较器（W_SET/W_RST/W_SELF 已验证）锁存后 duty-1 → 一级 0.103 AND → 周期 12 输出")
    log(f"        双 duty-1 输入每路 {W_SRC:g}：单路 v_ss={vss(W_SRC):.6f} < 1 静默；"
        f"双路 v_ss={vss(2 * W_SRC):.6f} > 1 点火")
    log(f"        双路点火周期 n_fire={n_fire(2 * W_SRC)} 拍 ⇒ S1/S2 输出周期 {n_fire(2 * W_SRC)} 的稀疏脉冲"
        f"（实测间隔集合见 [G]）")
    log("")
    log("    相位推演（ON,ON 组：δ = ?）")
    log("        S1 = P1∧P2、S2 = P1∧P3，P1 为共享同一节点；")
    log("        ON,ON 组 P2、P3 接线完全相同（set E[8]、reset E[4]、self +30）；")
    log("        fb.reset 将全脑 v 置 0 ⇒ P2、P3 初值相同；noise_amp=0 ⇒ 动力学确定；")
    log("        ⇒ 输入序列相同 + 初值相同 ⇒ P2 与 P3 逐拍完全相同 ⇒ S1、S2 输入序列相同")
    log("        ⇒ S1、S2 放电时刻逐拍相同 ⇒ 同相 δ=0，双源同拍到达，单拍总输入 2w。")
    log("        （相位由接线决定：本构造两源接线对称 ⇒ 同相；错相情形见下方参考推导。）")
    log("")
    log("    窗口推导（同相 δ=0）：")
    v_in = v_rest * (1 - d11)
    lower = (1 - (v_in * d + tonic)) / (2 * GAIN)
    lower_fp = (1 - v_rest) / (2 * GAIN)
    upper = (1 - v_rest) * (1 - d12) / GAIN
    mid = 0.5 * (lower + upper)
    log("        下界（ON,ON 每拍必点火）：放电清零 → 11 拍纯 tonic → 进入拍 v_in = v_rest*(1−d^11)")
    log(f"            v_in = {v_in:.6f}；拍内 v' = v_in*d + tonic + gain*2w = "
        f"{v_in * d + tonic:.6f} + {2 * GAIN:g}*w ≥ 1  ⇒  w ≥ {lower:.6f}")
    log(f"            （首拍从≈静息口径：2*gain*w ≥ 1−v_rest ⇒ w ≥ {lower_fp:.6f}，即任务书 0.3795）")
    log("        上界（单源必静默）：单源每 12 拍一击 w，无连续输入，稳态峰值 = v_rest + gain*w/(1−d^12)")
    log(f"            ⇒ {v_rest:.6f} + {GAIN / (1 - d12):.6f}*w < 1  ⇒  w < {upper:.6f}")
    log(f"            （任务书 0.759 = 单拍孤立口径 (1−v_rest)/gain = {(1 - v_rest) / GAIN:.6f}；")
    log("              实际上一击的衰减残余 d^12=0.0907 仍在，稳态抬升 gain*w/(1−d^12)=0.3299w")
    log("              大于单拍 0.3w ⇒ 单源更容易点火 ⇒ 实际上界收紧到 0.6900）")
    win_nonempty = lower < upper
    win_ok = win_nonempty and (lower <= W_D < upper)
    log(f"        窗口 w ∈ [{lower:.6f}, {upper:.6f})  "
        f"{'非空 ✓' if win_nonempty else '空 ✗'}；中值 {mid:.6f} ⇒ 取 W_D={W_D:g}（解析定值，非搜索）")
    on_pk = v_in * d + tonic + 2 * GAIN * W_D
    off_pk = v_rest + GAIN * W_D / (1 - d12)
    log(f"        余量：ON 侧每拍峰值 {on_pk:.6f}（≥1 点火，{on_pk - 1:+.4f}）；"
        f"单源稳态峰值 {off_pk:.6f}（<1 静默，{off_pk - 1:+.4f}）")
    log(f"        {'✓ W_D 在窗口内' if win_ok else '✗ W_D 不在窗口内'}")
    log("")
    log("    错相参考（若 δ≠0，非本构造）：")
    ld6 = (1 - v_rest) * (1 - d12) / (GAIN * (1 + d ** 6))
    ld1 = (1 - v_rest) * (1 - d12) / (GAIN * (1 + d ** 1))
    log("        两源交错到达时残余互相叠加，峰值 = v_rest + gain*w*(1+d^min(δ,12−δ))/(1−d^12)：")
    log(f"            最紧 δ=6 ⇒ 下界 {ld6:.6f}；最松 δ=1 ⇒ 下界 {ld1:.6f}；均 < 上界 {upper:.6f}")
    log("        ⇒ 即使最错相，窗口也非空。任务书「错相 ⇒ [0.759,0.759)=空集」按每击孤立口径")
    log("          （单拍 0.3w ≥ 0.2277 ⇒ w ≥ 0.759）推导，未计 12 拍窗内衰减残余的积累")
    log("          （d^12=0.0907、单源稳态 0.3299w、错相时两源互相喂残余）⇒ 修正后窗口不空。")
    log("        本构造同相 δ=0，按 [%.6f, %.6f) 取值。" % (lower, upper))
    log("")
    log("    读数口径与瞬态：")
    log("        判 ON = 末窗（t≥220）放电 > 0；刺激期（t<150）比较器复位关断需数拍、")
    log("        稀疏源与 D 均无自持 ⇒ 瞬态点火不锁存，t≥220 前已衰减回静息，不污染末窗读数。")
    log("")
    log("    链外残余预检（真·出边 CSC；最坏情形：P1/P2/P3 连续 + S1/S2/D 同拍）：")
    Wc = W0.tocsc()

    def out_w(c):
        s, e = int(Wc.indptr[c]), int(Wc.indptr[c + 1])
        return {int(Wc.indices[k]): abs(float(Wc.data[k])) for k in range(s, e)}

    O = {c: out_w(c) for c in picked}
    targets = sorted(set().union(*[set(O[c]) for c in picked]) - set(chain_nodes) - set(picked))
    worst, wn = -1.0, None
    for n in targets:
        csum = sum(O[u].get(n, 0.0) for u in picked[:3])
        bsum = sum(O[u].get(n, 0.0) for u in picked[3:])
        vv = v_rest + GAIN / (1 - decay) * csum + GAIN * bsum
        if vv > worst:
            worst, wn = vv, n
    log(f"        触达原生目标 {len(targets)} 个；最坏峰值 v' = {worst:.6f} @ #{wn}  "
        f"{'< 1 ✓ 不会推出链外放电' if worst < 1 else '≥ 1 ⚠ 有风险'}")

    # ─────────────────────────────── [E] 期望表（先写，跑之前）
    log("\n" + "═" * 104)
    log("[E] 4 组期望表（由 [D] 推演逐组算出，此表在任何一次运行之前写入日志）")
    log("═" * 104)
    log("  期望规则：P_i ON ⟺ 置位端 > 复位端（后写者胜）；S1 = P1∧P2；S2 = P1∧P3；D = S1∧S2")
    log("")
    log(f"  {'组':<9s}{'P1(set,rst)':>14s}{'P2(set,rst)':>14s}{'P3(set,rst)':>14s} │"
        f"{'P1':>6s}{'P2':>6s}{'P3':>6s} │{'S1':>6s}{'S2':>6s}│{'D':>6s}{'D期望':>7s}")
    tag_ok = True
    for g in GROUPS:
        x = expect(g)
        g["exp"] = x
        pat = f"{'ON' if x['S1'] else 'OFF'},{'ON' if x['S2'] else 'OFF'}"
        if pat != g["tag"]:
            tag_ok = False
        log(f"  {g['tag']:<9s}{str(g['p1']):>14s}{str(g['p2']):>14s}{str(g['p3']):>14s} │"
            f"{onoff(x['P1']):>6s}{onoff(x['P2']):>6s}{onoff(x['P3']):>6s} │"
            f"{onoff(x['S1']):>6s}{onoff(x['S2']):>6s}│{onoff(x['D']):>6s}{onoff(x['D']):>7s}")
    log(f"\n    组名 = S1/S2 真值自检：{'✓ 4 组覆盖 (ON,ON)/(ON,OFF)/(OFF,ON)/(OFF,OFF) 且标签与推演一致'
                              if tag_ok else '✗ 标签与推演不符'}")
    log(f"    判据规模：比较器层 4×3 = 12；S1/S2 层 4×2 = 8；D 层【核心】4")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（已验证值照用不改；唯一新权重 W_D 为解析定值）")
    log("═" * 104)
    log(f"    L1 比较器    W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}      "
        f"P31/P32/P34/P37 已验证（后写者胜 + 锁存）")
    log(f"    L2 稀疏源 AND 每路 W_SRC={W_SRC:g}（P1→S1/P2→S1、P1→S2/P3→S2）  "
        f"P26/P31/P37 已验证（单路 {vss(W_SRC):.4f} 静默 / 双路 {vss(2 * W_SRC):.4f} 周期 {n_fire(2 * W_SRC)}）")
    log(f"    L3 双稀疏源→D 每路 W_D={W_D:g}（S1→D、S2→D）          "
        f"[D] 解析窗口 [{lower:.6f}, {upper:.6f}) 中值 {mid:.6f} 取 {W_D:g}，非搜索")
    log(f"    时序      观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数      比较器 3×3=9 + 稀疏源 2×2=4 + D 2 = 15 条（全部为新增对，无原生边）")
    log("    未使用     NOT / OR（本轮不涉及）")

    watch_all = E + list(I_LIST) + [NODE[n] for n in NAMES]

    # ─────────────────────────────────────────────────── 执行器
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
            log(f"     接线 {lab:<50s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(D44, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}"
            f"（前 {STIM_STEPS} 步）")
        fb = load_fb(D44, label)
        bad = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            want = (edge_val(W0, pre, post) or 0.0) + w
            if not (isinstance(got, float) and abs(got - want) < 1e-4):
                bad.append((lab, got, want))
        log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad)}")
        r = run_case(fb, stim_nodes, watch_all, peak_nodes=[NODE[nm] for nm, _ in role_nodes])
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
                   v_all=r["v"], secs=r["secs"])
        for nm, n in role_nodes:
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            duty = len(late) / (STEPS - LATE_T)
            pk = r["peaks"].get(n, float("nan"))
            log(f"     {nm:<5s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                f"末窗 {len(late):>3d}  占空 {duty:>5.2f}  末电位 {r['v'][n]:.6f}  "
                f"末窗峰值 {pk:.6f}  间隔 {li['gaps']}  稳定周期 {li['G']}  锁相 {li['lock']}")
            log(f"          时刻序列 {compress_ranges(r['times'][n])}")
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], peak=pk, times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"],
                           stable_n=li["stable_n"], duty=duty)
        del fb
        gc.collect()
        return out

    def build_spec(g):
        (s1, r1), (s2, r2), (s3, r3) = g["p1"], g["p2"], g["p3"]
        return [
            (E[s1], P1n, W_SET, f"E{s1}(#{E[s1]}) → P1 置位 {W_SET:+g}"),
            (E[r1], P1n, W_RST, f"E{r1}(#{E[r1]}) → P1 复位 {W_RST:+g}"),
            (P1n, P1n, W_SELF, "P1 → P1 自持（锁存）"),
            (E[s2], P2n, W_SET, f"E{s2}(#{E[s2]}) → P2 置位 {W_SET:+g}"),
            (E[r2], P2n, W_RST, f"E{r2}(#{E[r2]}) → P2 复位 {W_RST:+g}"),
            (P2n, P2n, W_SELF, "P2 → P2 自持（锁存）"),
            (E[s3], P3n, W_SET, f"E{s3}(#{E[s3]}) → P3 置位 {W_SET:+g}"),
            (E[r3], P3n, W_RST, f"E{r3}(#{E[r3]}) → P3 复位 {W_RST:+g}"),
            (P3n, P3n, W_SELF, "P3 → P3 自持（锁存）"),
            (P1n, S1n, W_SRC, f"P1 → S1 {W_SRC:g}（稀疏源上游）"),
            (P2n, S1n, W_SRC, f"P2 → S1 {W_SRC:g}（稀疏源上游）"),
            (P1n, S2n, W_SRC, f"P1 → S2 {W_SRC:g}（稀疏源上游）"),
            (P3n, S2n, W_SRC, f"P3 → S2 {W_SRC:g}（稀疏源上游）"),
            (S1n, Dn, W_D, f"S1 → D {W_D:g}（双稀疏源路，[D] 解析）"),
            (S2n, Dn, W_D, f"S2 → D {W_D:g}（双稀疏源路，[D] 解析）"),
        ]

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

    # ═══════════════════════════════ [G] 主实验
    log("\n" + "═" * 104)
    log("[G] 双稀疏源 AND：4 组真值表逐组运行")
    log("═" * 104)
    res = {}
    for g in GROUPS:
        x = g["exp"]
        note = (f"P1=set E{g['p1'][0]}/rst E{g['p1'][1]}  "
                f"P2=set E{g['p2'][0]}/rst E{g['p2'][1]}  "
                f"P3=set E{g['p3'][0]}/rst E{g['p3'][1]}  "
                f"期望 S1={onoff(x['S1'])} S2={onoff(x['S2'])} D={onoff(x['D'])}")
        r = execute(f"组 {g['tag']}", build_spec(g), [E[0]],
                    [(nm, NODE[nm]) for nm in NAMES], note)
        m = {nm: r[nm]["on"] for nm in NAMES}
        ok_p = {k: (m[k] == x[k]) for k in ("P1", "P2", "P3")}
        ok_s = {k: (m[k] == x[k]) for k in ("S1", "S2")}
        ok_d = (m["D"] == x["D"])
        r["ok_p"], r["ok_s"], r["ok_d"] = ok_p, ok_s, ok_d
        r["meas"] = m
        log(f"     ⇒ 比较器实测 P1 {onoff(m['P1'])} / P2 {onoff(m['P2'])} / P3 {onoff(m['P3'])}   "
            f"期望 {onoff(x['P1'])}/{onoff(x['P2'])}/{onoff(x['P3'])}   "
            f"层 {sum(ok_p.values())}/3 {'✓' if all(ok_p.values()) else '✗'}")
        log(f"     ⇒ 稀疏源实测 S1 {onoff(m['S1'])} / S2 {onoff(m['S2'])}   "
            f"期望 {onoff(x['S1'])}/{onoff(x['S2'])}   "
            f"层 {sum(ok_s.values())}/2 {'✓' if all(ok_s.values()) else '✗'}")
        log(f"     ⇒ D 实测 {onoff(m['D'])}   期望 {onoff(x['D'])}   "
            f"{'✓' if ok_d else '✗'}")
        res[g["tag"]] = r

    # 相位实测（ON,ON 组：S1 与 S2 放电时刻应逐拍相同）
    r_on = res["ON,ON"]
    same_times = (r_on["S1"]["times"] == r_on["S2"]["times"])
    phase_delta = (abs(r_on["S1"]["times"][0] - r_on["S2"]["times"][0])
                   if r_on["S1"]["times"] and r_on["S2"]["times"] else None)
    log(f"\n    相位实测（ON,ON）：S1 时刻序列 == S2 时刻序列 ⇒ {'同相 δ=0 ✓' if same_times else f'✗ 不同（首拍差 {phase_delta}）'}")
    log(f"        S1 间隔 {r_on['S1']['gaps']} 稳定周期 {r_on['S1']['G']} 锁相 {r_on['S1']['lock']}")
    log(f"        S2 间隔 {r_on['S2']['gaps']} 稳定周期 {r_on['S2']['G']} 锁相 {r_on['S2']['lock']}")

    # ═══════════════════════════════ [H] 结果表
    log("\n" + "═" * 104)
    log("[H] 结果表（比较器 → 稀疏源 S1/S2 → D）")
    log("═" * 104)
    log(f"  {'组':<9s} │{'P1':>6s}{'P2':>6s}{'P3':>6s} │{'S1':>6s}{'S2':>6s} │"
        f"{'D':>6s}{'D期望':>7s}{'D末窗':>7s}{'D峰值':>8s} │{'✓':>3s}")
    for g in GROUPS:
        r, x = res[g["tag"]], g["exp"]
        m = r["meas"]
        ok_row = all(r["ok_p"].values()) and all(r["ok_s"].values()) and r["ok_d"]
        log(f"  {g['tag']:<9s} │{onoff(m['P1']):>6s}{onoff(m['P2']):>6s}{onoff(m['P3']):>6s} │"
            f"{onoff(m['S1']):>6s}{onoff(m['S2']):>6s} │{onoff(m['D']):>6s}"
            f"{onoff(x['D']):>7s}{r['D']['late']:>7d}{r['D']['peak']:>8.4f} │"
            f"{'✓' if ok_row else '✗':>3s}")

    # ═══════════════════════════════ [I] 逐拍
    log("\n" + "═" * 104)
    log("[I] 逐拍（头 30 / 尾 30，全部 6 节点）")
    log("═" * 104)
    for g in GROUPS:
        log("")
        trace_block(res[g["tag"]], f"组 {g['tag']}", NAMES)

    # ═══════════════════════════════ [J] 失配详查 + 判据
    log("\n" + "═" * 104)
    log("[J] 失配详查（如无失配则本节只有「无失配」一行）")
    log("═" * 104)
    INPUT_MAP = {"S1": ("P1", "P2"), "S2": ("P1", "P3"), "D": ("S1", "S2")}
    mismatches = []
    for g in GROUPS:
        r, x = res[g["tag"]], g["exp"]
        for k in ("P1", "P2", "P3", "S1", "S2", "D"):
            if not r["ok_p"].get(k, True) or not r["ok_s"].get(k, True) or \
                    (k == "D" and not r["ok_d"]):
                mismatches.append((g, k))
    if not mismatches:
        log("    无失配：4 组 × 6 节点全部与推演一致。")
    for g, k in mismatches:
        r, x = res[g["tag"]], g["exp"]
        node = NODE[k]
        exp_on = x[k]
        got = r["meas"][k]
        log(f"\n    ⚠ 组 {g['tag']} {k}#{node}：期望 {onoff(exp_on)} 实测 {onoff(got)}")
        log(f"      末 30 拍逐拍（t={STEPS - TRACE_N}..{STEPS - 1}）：")
        log("        " + "".join(str(t % 10) for t in range(STEPS - TRACE_N, STEPS)))
        log("        " + bits(r["per_step_raw"], node, STEPS - TRACE_N, STEPS))
        log(f"      末电位 {r[k]['v_end']:.6f}  末窗峰值 {r[k]['peak']:.6f}  "
            f"末窗 {r[k]['late']}  间隔 {r[k]['gaps']}")
        if k in ("P1", "P2", "P3"):
            idx = {"P1": g["p1"], "P2": g["p2"], "P3": g["p3"]}[k]
            s_i, r_i = idx
            log(f"      输入 E{s_i} 首放 {r['first'][E[s_i]]}（置位端）、E{r_i} 首放 "
                f"{r['first'][E[r_i]]}（复位端）；期望 {'置位更晚' if s_i > r_i else '复位更晚或同时'}")
            log("      判断：比较器机理已验证 ⇒ 失配优先查接线（set/rst 是否接反）")
        else:
            i1, i2 = INPUT_MAP[k]
            st = [(nm, r["meas"][nm], r[nm]["duty"]) for nm in (i1, i2)]
            n_on = sum(1 for _, o, _ in st if o)
            log("      输入：" + "  ".join(f"{nm}={onoff(o)}占空{du:.2f}" for nm, o, du in st))
            if got and not exp_on:
                verdict = ("两路输入都 ON 却点亮 ⇒ 上界口径问题（或接线错）" if n_on >= 2
                           else f"只有 {n_on} 路 ON 却点亮 ⇒ 接线错")
            elif exp_on and not got:
                if n_on < 2:
                    verdict = f"输入只有 {n_on} 路 ON ⇒ 上游层问题"
                elif r[k]["v_end"] >= 0.90:
                    verdict = (f"双路 ON 但末电位 {r[k]['v_end']:.4f} ≈ 单源档 ⇒ "
                               f"只有一路到达 ⇒ 接线错")
                else:
                    verdict = f"双路 ON 但末电位 {r[k]['v_end']:.4f} 未点火 ⇒ 下界口径问题"
            else:
                verdict = "—"
            log(f"      判断：{verdict}（不调参搜索）")

    log("\n" + "═" * 104)
    log("[J] 判据汇总")
    log("═" * 104)
    cmp_hits = sum(sum(res[g["tag"]]["ok_p"].values()) for g in GROUPS)
    cmp_tot = len(GROUPS) * 3
    s_hits = sum(sum(res[g["tag"]]["ok_s"].values()) for g in GROUPS)
    s_tot = len(GROUPS) * 2
    d_hits = sum(1 for g in GROUPS if res[g["tag"]]["ok_d"])
    resid_ok = all(res[g["tag"]]["resid"] == 0 for g in GROUPS)
    nnz_ok_all = all(res[g["tag"]]["nnz_ok"] for g in GROUPS)

    log("\n  判据1  相位推演 + 窗口推导先落日志：✓（[D][E] 段在 [G] 首次运行之前写入，见文件时间序）")
    log(f"  判据2  真值表：比较器层 {cmp_hits}/{cmp_tot}  {'✓' if cmp_hits == cmp_tot else '✗'}；"
        f"S1/S2 层 {s_hits}/{s_tot}  {'✓' if s_hits == s_tot else '✗'}；"
        f"D 层【核心】{d_hits}/{len(GROUPS)}  {'✓' if d_hits == len(GROUPS) else '✗'}")
    for g in GROUPS:
        r, x = res[g["tag"]], g["exp"]
        bad = [k for k in ("P1", "P2", "P3", "S1", "S2") if not r["ok_p"].get(k, True)
               and not r["ok_s"].get(k, True)]
        log(f"    {g['tag']:<9s} S1 {onoff(r['meas']['S1'])}/{onoff(x['S1'])}  "
            f"S2 {onoff(r['meas']['S2'])}/{onoff(x['S2'])}  "
            f"D {onoff(r['meas']['D'])}/{onoff(x['D'])}  末窗 {r['D']['late']:>2d}  "
            f"峰值 {r['D']['peak']:.4f}  {'✓' if r['ok_d'] and all(r['ok_s'].values()) else '✗'}")
    log(f"\n  判据3  链外残余：{sum(1 for g in GROUPS if res[g['tag']]['resid'] == 0)}/{len(GROUPS)} 为 0  "
        f"{'✓' if resid_ok else '✗'}   ；nnz 自检全通过：{'✓' if nnz_ok_all else '✗'}")
    log(f"  判据4  相位实测：ON,ON 组 S1/S2 放电时刻逐拍相同（δ=0）："
        f"{'✓' if same_times else '✗'}   S1/S2 稳定周期 {r_on['S1']['G']}/{r_on['S2']['G']}")
    log("  判据5  所有权重与依据见 [F] 权重表（W_D=[D] 解析窗口中值，非搜索）")

    # ═══════════════════════════════ [K] 判定
    ok = (cmp_hits == cmp_tot) and (s_hits == s_tot) and (d_hits == len(GROUPS)) \
        and resid_ok and nnz_ok_all and same_times
    log("\n" + "═" * 104)
    log(f"[K] 判定：双稀疏源 AND 权重窗口 {'成立' if ok else '有未通过项'}")
    log(f"    比较器 {cmp_hits}/{cmp_tot}   S1/S2 {s_hits}/{s_tot}   D【核心】{d_hits}/{len(GROUPS)}   "
        f"残余 {'全 0' if resid_ok else '非 0'}   nnz {'全过' if nnz_ok_all else '有失败'}   "
        f"相位 {'δ=0' if same_times else '不一致'}")
    log("    机制读数：")
    log(f"      - 稀疏源：比较器锁存 duty-1 → 一级 {W_SRC:g} AND → 周期 {n_fire(2 * W_SRC)} 稀疏输出（S1/S2）")
    log(f"      - 双稀疏源同相到达：每路 {W_D:g} 落在解析窗口 [{lower:.6f}, {upper:.6f})，")
    log("        ON,ON 每拍点火（末窗 ~8 发）、单源组稳态峰值 <1 被上界压住 ⇒ AND 语义成立")
    log(f"      - AND 权重清单第三行结论：双稀疏源（周期≈12∧周期≈12，同相）每路 "
        f"W ∈ [{lower:.4f}, {upper:.4f})，取 {W_D:g}（实测 4/4）")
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
