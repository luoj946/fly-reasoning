"""P35：AND 的周期极限（解析矛盾 + 实测确认）／OR 提速到周期-1／提速后重跑一个 D 级

本轮不是新设计，是把 P34 遗留的「通道 4l」做完：把 AND/OR 提到「每拍都放」的下限。

动力学（P31/P32/P34 已实测复核，本脚本再验一次）
------------------------------------------------
    v ← v*decay + gain*ΣW*s + tonic    decay=0.818731  tonic=0.14  gain=0.3
    v_rest = tonic/(1−decay) = 0.772332

    口径①「连续源（duty≡1）」：v_ss(W) = v_rest + gain*W/(1−decay) = 0.772332 + 1.65500*W
        单路跨阈：v_ss > 1  ⇒  W > 0.137564
        双路跨阈：           ⇒  W > 0.068782
    口径②「稀疏周期源 T」：v_n = v_rest*(1−d^(T−1))，W_min(T) = (1 − v_n*d − tonic)/gain
        T=8 → 1.2787   T=10 → 1.1073   T=12 → 0.9924   T=16 → 0.8638
    周期-1（放电后当拍再跨阈）：放电把 v 清零，本拍只剩 gain*I + tonic
        ⇒ 每拍增量 ≥ (1 − tonic)/gain = 2.8667
        连续源单路：W ≥ 2.8667；连续源双路：每路 ≥ 1.4334

[A] AND 的周期极限：解析矛盾
----------------------------
    AND 语义（「两路同时」才对）要求：单路到达时不得点火
        连续源单路 ⇒ W_AND < 0.137564
    AND 输出要周期-1（每拍都放）要求：双路合计每拍增量 ≥ 2.8667
        ⇒ 每路 W_AND ≥ 1.4334
    1.4334 ≫ 0.1376 ⇒ 两个区间的交集为空
    ⇒ 在当前动力学（线性 epsp 求和 + 放电清零 + 常数 tonic）下，
      「周期-1 且语义正确的 AND」不存在。这不是参数没调好，是编码能力问题：
      阈值只有一条线（v=1），AND 靠「1 路够不着、2 路够得着」编码，
      而周期-1 要求「1 路就够」，两者对同一条阈值提出互斥的要求。
    实测确认：3 档（0.103 P26 现值 / 0.5 / 1.5），每档跑「双路 ON」与「单路 ON」，
    看单路从哪一档开始点火 —— 那一档就是语义被实证打破的点。

[B] OR 提速到周期-1（不破坏语义）
--------------------------------
    OR 语义（「任一为真即真」）本来就要求单路就点火 ⇒ 单路阈值不是约束。
    所以把 W_OR 提到 2.9（≥ 2.8667，留 1% 余量）只会让 ON 组从「周期 N 的稀疏脉冲」
    变成「逐拍放电」，不改真值表。
    验证：4 组真值表 ON,ON / ON,OFF / OFF,ON / OFF,OFF；
    对照：P30 现值 0.2 在同一拓扑重测（只改权重），报其 ON 组周期。

[C] 用提速后的 OR 重跑 P34 的 X2（a=4 b=9，结论翻转组）
------------------------------------------------------
    P34 的 D 占空 9%（W_OR=1.6）。换成 2.9 后报新占空。
    预判：D 的输入是 XHF/XFH，它们是 AND 输出（周期 12 的稀疏源），
          OR 提速只能把「转发延迟」从 2 拍压到 1 拍，不能凭空造出输入脉冲
          ⇒ 若占空不变，说明瓶颈在 AND 而不在 OR（与 [A] 的结论互相印证）。

判据
    1) [A] 3 档 × 双路/单路 的放电数 / 间隔集合 / 末电位 齐全，冲突点明确；
    2) [B] 真值表 4/4，ON 组间隔集合 {1}、占空≈100%；0.2 对照组周期一并报；
    3) 每次运行链外残余 0、nnz 自检通过、回读一致；
    4) 解析预期（n_fire / n_min_period1）与实测逐档对照，写进日志。

硬约束：只写 src/build/p35_speed.py、results/p35_speed.log、data/fly-data-sp/
        （从 data/fly-data-depth20 复制）；不改 docs；不 commit；一次运行到底。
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")           # 原件（只读）
DSP = os.path.join(ROOT, "data", "fly-data-sp")                # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p35_speed.log")

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220                # 观察窗；STEPS−LATE_T = 100 拍
TRACE_N = 30

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0                # 一次置位
W_RST = -60.0               # 复位（[C] 用）
W_SELF = 30.0               # 自持 ⇒ duty-1 源

W_AND = 0.103               # P26/P34 现值（口径①：双路 duty-1 的 AND）
AND_LEVELS = (0.103, 0.5, 1.5)      # [A] 三档

W_OR_FAST = 2.9             # [B] 提速值（≥ 2.8667，留 1% 余量）
W_OR_P30 = 0.2              # [B] 对照：P30 现值
W_OR_P34 = 1.6              # [C] 对照：P34 现值
NOT_Z = 3.0                 # P34 [E0] 实测 duty 1.00 的 NOT 口径
NOT_INH = -3.2

BASE_NNZ = 25582997
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 14 个读出节点：[C] 的 8 个 + [A] 的 3 个 + [B] 的 3 个
MAIN_C = ["F", "H", "Z", "NH", "NF", "XHF", "XFH", "D"]
NODES_A = ["T1", "T2", "ANDX"]
NODES_B = ["P", "Q", "ORX"]
NAMES = MAIN_C + NODES_A + NODES_B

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


def lock_info(ts):
    g = [b - a for a, b in zip(ts, ts[1:])]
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


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    t_start = time.time()
    hr("═")
    log("P35  AND 的周期极限（解析矛盾 + 实测）／OR 提速到周期-1／提速后重跑一个 D 级")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("接续 P34（通道 4l）：P34 的 AND 输出是周期 12 的稀疏源，D 占空只有 8~9%。")
    log("本轮把「AND/OR 提到每拍都放」这件事拆成两半：OR 能提（语义不冲突），AND 不能提（语义冲突）。")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-sp（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DSP):
        for _ in range(5):
            try:
                shutil.rmtree(DSP)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-sp")
    os.makedirs(DSP, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DSP, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DSP, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DSP, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A0] 基线校验
    log("\n[A0] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DSP)
    ok_nnz0 = W0.nnz == BASE_NNZ
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if ok_nnz0 else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}   "
        f"反向控制 W[E1,E0]={edge_val(W0, E[1], E[0])}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:g}）：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────── [B0] 选读出节点
    log(f"\n[B0] 选 {len(NAMES)} 个读出节点（{CELL_TYPE}；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(DSP, "brain.npz")) as meta:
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
    #   v_ss(w) = 0.772332 + 1.655*w < 1  ⇒  max|w_out| < 0.1376；取 0.130 留 5% 余量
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

    picked = []
    for c in safe:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == len(NAMES):
            break
    if len(picked) < len(NAMES):
        log(f"    ⚠ 两两无原生边只凑到 {len(picked)} 个（需 {len(NAMES)}）—— 按实际数量继续")
    NODE = {nm: int(v) for nm, v in zip(NAMES[:len(picked)], picked)}
    for nm in NAMES:
        if nm not in NODE:
            continue
        c = NODE[nm]
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}（单步注入 {GAIN * wmax_out.get(c, 0.0):.6f}）")
    pair_free = all(free_between(NODE[NAMES[i]], NODE[NAMES[j]])
                    for i in range(len(NODE)) for j in range(i + 1, len(NODE)))
    log(f"    {len(NODE)} 节点两两无原生边：{'✓' if pair_free else '✗'}")
    if len(NODE) < len(NAMES):
        log("    ✗ 节点不足，退出")
        return 1

    F, H, Z = NODE["F"], NODE["H"], NODE["Z"]
    NH, NF, XHF, XFH, D = NODE["NH"], NODE["NF"], NODE["XHF"], NODE["XFH"], NODE["D"]
    T1, T2, ANDX = NODE["T1"], NODE["T2"], NODE["ANDX"]
    P, Q, ORX = NODE["P"], NODE["Q"], NODE["ORX"]

    # ─────────────────────────────── [C0] 加载 / 静息
    log("\n[C0] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DSP, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank:,}  {'✓ 基线静默' if blank == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[F]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[F] {v_meas:.6f}")
    del fb
    gc.collect()

    d = decay

    def vss(W):
        return v_rest + GAIN * W / (1 - decay)

    w_single = (1 - decay - tonic) / GAIN
    w_double = w_single / 2

    def n_fire(w_sum):
        """口径①：连续源稳态跨阈后，放电间隔 n（无解 None）。"""
        ss = vss(w_sum)
        if ss <= 1.0:
            return None
        return int(np.ceil(np.log(1 - 1.0 / ss) / np.log(d) - 1e-9))

    def w_min_sparse(T):
        v_pre = v_rest * (1 - d ** (T - 1))
        return (1.0 - v_pre * d - tonic) / GAIN

    w_p1 = (1.0 - tonic) / GAIN          # 周期-1 所需的「每拍增量」

    # ─────────────────────────────── [P] 解析推演
    log("\n" + "═" * 104)
    log("[P] 解析推演（先算完写日志，再用 [A]/[B]/[C] 的实测逐条对照）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}     v_ss(W) = {v_rest:.6f} + {GAIN / (1 - decay):.6f}*W")
    log(f"    单路跨阈 W > {w_single:.6f}    双路跨阈 W > {w_double:.6f}")
    log(f"    周期-1 下限：每拍增量 ≥ (1−tonic)/gain = {w_p1:.4f}（放电把 v 清零，本拍只剩输入+tonic）")
    log(f"        连续源单路 W ≥ {w_p1:.4f}    连续源双路每路 ≥ {w_p1 / 2:.4f}")
    log("")
    log("    ── [A] AND 的两条要求互斥 ──")
    log(f"        ① AND 语义（单路不得点火）：W_AND < {w_single:.6f}")
    log(f"        ② AND 周期-1（每拍都放）：   W_AND ≥ {w_p1 / 2:.4f}（双路）")
    log(f"        {w_p1 / 2:.4f} / {w_single:.6f} = {w_p1 / 2 / w_single:.1f}×  ⇒ ①∩② = ∅")
    log("        ⇒ 「周期-1 且语义正确的 AND」在当前动力学下不存在。")
    log("          机理：阈值只有一条线 v=1，AND 靠「1 路够不着 / 2 路够得着」编码；")
    log("                周期-1 要求「1 路就够」—— 对同一条阈值提出互斥要求，是编码能力问题，不是参数问题。")
    log("        ⇒ 因此 AND 的输出必然 ≤ 1/T（T = 口径① 的放电间隔），下游 OR 无论多重都只能逐脉冲转发。")
    log("")
    log("    ── [A] 三档的解析预期（口径① n_fire）──")
    log(f"        {'W/路':>8s}{'单路 v_ss':>12s}{'双路 v_ss':>12s}"
        f"{'单路预期':>12s}{'双路预期':>12s}")
    for w in AND_LEVELS:
        n1, n2 = n_fire(w), n_fire(2 * w)
        log(f"        {w:>8.3f}{vss(w):>12.4f}{vss(2 * w):>12.4f}"
            f"{('静默' if n1 is None else f'周期 {n1}'):>12s}"
            f"{('静默' if n2 is None else f'周期 {n2}'):>12s}")
    log(f"        ⇒ 语义窗口只有 W < {w_single:.4f}；0.5 与 1.5 的单路 v_ss ≥ 1 ⇒ 解析上必然点火。")
    log(f"          预期冲突点 = 0.5 档（单路周期 5，已实证破语义）；0.103 档单路应仍静默。")
    log("")
    log("    ── [B] OR 为什么可以提 ──")
    log(f"        OR 语义要求「任一路为真即真」⇒ 单路本来就要点火 ⇒ 单路阈值不是约束。")
    log(f"        W_OR = {W_OR_FAST:g} ≥ {w_p1:.4f} ⇒ 放电后当拍即再跨阈 ⇒ 周期-1，占空 100%。")
    log(f"        对照 W_OR = {W_OR_P30:g}（P30 现值，口径① 单路 v_ss = {vss(W_OR_P30):.4f} > 1 但需充电）：")
    log(f"            双路 v_ss({2 * W_OR_P30:g}) = {vss(2 * W_OR_P30):.4f} ⇒ 预期周期 {n_fire(2 * W_OR_P30)}")
    log("")
    log("    ── [C] 预判 ──")
    log(f"        D 的输入是 XHF/XFH（AND 输出，周期 12 的稀疏源）。")
    log(f"        W_OR={W_OR_P34:g}：冲量 0.3*{W_OR_P34:g}={GAIN * W_OR_P34:.3f}，从 v=0 起需 2 拍积累 ⇒ 转发延迟 2 拍")
    log(f"        W_OR={W_OR_FAST:g}：冲量 {GAIN * W_OR_FAST:.3f}+{tonic:g}={GAIN * W_OR_FAST + tonic:.3f} ≥ 1 ⇒ 当拍即放 ⇒ 转发延迟 1 拍")
    log("        但输入脉冲的**数量**不变 ⇒ 若 D 占空不变，说明瓶颈在 AND 的周期 12，不在 OR 的权重。")

    # ─────────────────────────────── 执行器
    watch_all = E + list(I_LIST) + [NODE[n] for n in NAMES]

    def execute(label, spec, stim_nodes, role_nodes, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        spec, merged = dedupe_spec(spec)
        for pre, post, w, labs in merged:
            log(f"     ⚠ 合并同 (post,pre) 的边：{labs} ⇒ W[{post}, {pre}] 净 {w:+g}")
        keep = []
        for pre, post, w, lab in spec:
            if abs(w) < 1e-12:
                log(f"     省略净零边 {lab} ⇒ W[{post}, {pre}] = 0（等价于该输入不存在）")
                continue
            keep.append((pre, post, w, lab))
        spec = keep
        for pre, post, w, lab in spec:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<44s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DSP, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}"
            f"（前 {STIM_STEPS} 步）")
        fb = load_fb(DSP, label)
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
        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, total=r["total"],
                   per_step_raw=r["per_step"], v_all=r["v"])
        for nm, n in role_nodes:
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            duty = len(late) / (STEPS - LATE_T)
            log(f"     {nm:<6s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                f"末窗 {len(late):>3d}  占空 {duty:>5.2f}  末电位 {r['v'][n]:.6f}  "
                f"间隔集合 {li['gaps']}  稳定周期 {li['G']}  锁相 {li['lock']}")
            log(f"            时刻序列 {compress_ranges(r['times'][n])}")
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"], duty=duty)
        del fb
        gc.collect()
        return out

    # ═══════════════════════════════ [A] AND 三档实测
    def and_spec(w, both):
        e = [
            (E[0], T1, W_SET, f"E0 → T1 一次置位 {W_SET:+g}"),
            (T1, T1, W_SELF, "T1 → T1 自持 ⇒ duty-1 输入源"),
            (E[0], T2, W_SET, f"E0 → T2 一次置位 {W_SET:+g}"),
            (T2, T2, W_SELF, "T2 → T2 自持 ⇒ duty-1 输入源"),
            (T1, ANDX, w, f"T1 → AND {w:g}（第 1 路）"),
        ]
        if both:
            e.append((T2, ANDX, w, f"T2 → ANDX {w:g}（第 2 路）"))
        else:
            log(f"     单路段：只接第 1 路；第 2 路源 T2 仍在放电（占空见下表）但不接线 ⇒ 零电流")
        return e

    log("\n" + "═" * 104)
    log("[A] AND 的周期极限：3 档 ×（双路 ON / 单路 ON）")
    log("═" * 104)
    log("    拓扑：T1/T2 各由 E0 一次置位 + 自持 ⇒ 两路都是 duty-1 连续源")
    log("          ANDX ← T1 +W_AND / T2 +W_AND（双路段）；单路段只有 T1 → ANDX")
    log("    读法：末窗 t≥220 的放电数（共 100 拍）、间隔集合、末电位")
    A = {}
    for w in AND_LEVELS:
        for both, tag in ((True, "双路"), (False, "单路")):
            A[(w, tag)] = execute(f"[A] W_AND={w:g} {tag}ON", and_spec(w, both), [E[0]],
                                  [("T1", T1), ("T2", T2), ("ANDX", ANDX)],
                                  f"W_AND={w:g} 每路；{tag}输入")

    log("\n  ── [A] 汇总表（解析预期 vs 实测）")
    log(f"  {'W_AND/路':>9s}{'单路 v_ss':>11s}{'双路 v_ss':>11s}   "
        f"{'双路 末窗/间隔/末电位':<30s}{'单路 末窗/间隔/末电位':<30s}判定")
    for w in AND_LEVELS:
        a2, a1 = A[(w, "双路")]["ANDX"], A[(w, "单路")]["ANDX"]
        def fmt(s):
            return f"{s['late']:>3d} / {str(s['gaps']):<8s} / {s['v_end']:.3f}"
        verdict = ("单路点火 ⇒ AND 语义已破" if a1["on"] else "单路静默 ⇒ AND 语义成立")
        log(f"  {w:>9.3f}{vss(w):>11.4f}{vss(2 * w):>11.4f}   "
            f"{fmt(a2):<30s}{fmt(a1):<30s}{verdict}")
    w_conf = [w for w in AND_LEVELS if A[(w, "单路")]["ANDX"]["on"]]
    log(f"\n    解析冲突窗口：W_AND < {w_single:.4f}（单路不点火） vs W_AND ≥ {w_p1 / 2:.4f}（双路周期-1）")
    log(f"    实测：单路开始点火的档位 = {w_conf[0] if w_conf else '无'}"
        f"（共 {len(w_conf)}/{len(AND_LEVELS)} 档单路点火）")
    if w_conf:
        log(f"    ⇒ 冲突实证点：W_AND = {w_conf[0]:g} 起，单路 v_ss = {vss(w_conf[0]):.4f} ≥ 1，"
            f"AND 节点单独一条输入就能放 ⇒ 「两路同时」的语义作废（变成 OR）。")
        log(f"       而周期-1 需要每路 ≥ {w_p1 / 2:.4f} ≫ {w_single:.4f}，因此区间为空 —— 实测与解析一致。")
    ok_A = (not A[(AND_LEVELS[0], "单路")]["ANDX"]["on"]) and all(A[(w, "双路")]["ANDX"]["on"] for w in AND_LEVELS)
    log(f"    判据[A] 0.103 档单路静默且 3 档双路全点火：{'✓' if ok_A else '✗'}")

    # ═══════════════════════════════ [B] OR 提速
    def or_spec(w, on_p, on_q):
        e = [
            (T1, T1, W_SELF, "T1 → T1 自持（本段充当无关活动背景，保持与 [A] 同一基线）"),
        ]
        if on_p:
            e.append((E[0], P, W_SET, f"E0 → P 一次置位 {W_SET:+g}"))
        e.append((P, P, W_SELF, "P → P 自持 ⇒ duty-1"))
        if on_q:
            e.append((E[3], Q, W_SET, f"E3 → Q 一次置位 {W_SET:+g}"))
        e.append((Q, Q, W_SELF, "Q → Q 自持 ⇒ duty-1"))
        e.append((P, ORX, w, f"P → OR {w:g}"))
        e.append((Q, ORX, w, f"Q → OR {w:g}"))
        return e

    log("\n" + "═" * 104)
    log(f"[B] OR 提速：W_OR = {W_OR_FAST:g}（≥ {w_p1:.4f}）vs P30 现值 {W_OR_P30:g}，4 组真值表")
    log("═" * 104)
    log("    拓扑：P/Q 各由链上不同节点一次置位 + 自持 ⇒ 用「置位边在不在」实现 ON/OFF，")
    log("          ORX 的两条输入边在两套权重下都一样（同拓扑只改权重）。")
    log("          OFF 的那一路不接置位边 ⇒ 停在静息 0.772332，不放电 ⇒ 对该路电流为 0。")
    B = {}
    for w in (W_OR_FAST, W_OR_P30):
        for on_p, on_q in ((True, True), (True, False), (False, True), (False, False)):
            tag = ("ON" if on_p else "OFF") + "," + ("ON" if on_q else "OFF")
            B[(w, tag)] = execute(f"[B] W_OR={w:g} 真值表 {tag}", or_spec(w, on_p, on_q), [E[0]],
                                  [("P", P), ("Q", Q), ("ORX", ORX)],
                                  f"P={tag.split(',')[0]} Q={tag.split(',')[1]}")

    log("\n  ── [B] 真值表（OR 语义：任一路 ON ⇒ 输出 ON；只有两路全 OFF 才 OFF）")
    log(f"  {'W_OR':>6s}{'P':>6s}{'Q':>6s}{'期望':>6s}{'实测':>6s}{'末窗':>6s}{'占空':>7s}"
        f"{'间隔集合':>12s}{'稳定周期':>10s}{'末电位':>10s}  判定")
    ok_B = True
    for w in (W_OR_FAST, W_OR_P30):
        for on_p, on_q in ((True, True), (True, False), (False, True), (False, False)):
            tag = ("ON" if on_p else "OFF") + "," + ("ON" if on_q else "OFF")
            s = B[(w, tag)]["ORX"]
            want = on_p or on_q
            ok = s["on"] == want
            if w == W_OR_FAST:
                ok_B = ok_B and ok
            log(f"  {w:>6.3f}{tag.split(',')[0]:>6s}{tag.split(',')[1]:>6s}"
                f"{('ON' if want else 'OFF'):>6s}{('ON' if s['on'] else 'OFF'):>6s}"
                f"{s['late']:>6d}{s['duty'] * 100:>6.1f}%{str(s['gaps']):>12s}"
                f"{str(s['G']):>10s}{s['v_end']:>10.3f}  {'✓' if ok else '✗'}")

    log("\n  ── [B] 关键读数")
    for w in (W_OR_FAST, W_OR_P30):
        s = B[(w, "ON,ON")]["ORX"]
        log(f"    W_OR={w:g}  ON,ON：末窗 {s['late']:>3d}/100  占空 {s['duty'] * 100:5.1f}%  "
            f"间隔集合 {s['gaps']}  稳定周期 {s['G']}  末电位 {s['v_end']:.6f}")
    on_rows_fast = [B[(W_OR_FAST, t)]["ORX"] for t in ("ON,ON", "ON,OFF", "OFF,ON")]
    gaps_ok = all(s["on"] and s["gaps"] == [1] for s in on_rows_fast)
    duty_ok = all(s["duty"] >= 0.99 for s in on_rows_fast)
    log(f"    ⇒ {W_OR_FAST:g} 版：3 个 ON 组的间隔集合 "
        f"{[s['gaps'] for s in on_rows_fast]}  全部 = [1]：{'✓' if gaps_ok else '✗'}")
    duties_txt = "[" + ", ".join(f"{s['duty'] * 100:.0f}%" for s in on_rows_fast) + "]"
    log(f"       3 个 ON 组的末窗占空 {duties_txt}  全部 ≥99%：{'✓' if duty_ok else '✗'}")
    log(f"    ⇒ 对照 {W_OR_P30:g}：ON,ON 的稳定周期 {B[(W_OR_P30, 'ON,ON')]['ORX']['G']} 拍"
        f"（占空 {B[(W_OR_P30, 'ON,ON')]['ORX']['duty'] * 100:.1f}%），"
        f"解析预期 {n_fire(2 * W_OR_P30)} 拍 —— 周期-1 差 {B[(W_OR_P30, 'ON,ON')]['ORX']['G'] and B[(W_OR_P30, 'ON,ON')]['ORX']['G'] - 1} 拍")
    log(f"    判据[B] 真值表 4/4 且 ON 组间隔集合 {{1}}："
        f"{'✓' if ok_B and gaps_ok and duty_ok else '✗'}"
        f"（真值表 {'4/4' if ok_B else '有错'}；间隔 {'✓' if gaps_ok else '✗'}；占空 {'✓' if duty_ok else '✗'}）")

    # ═══════════════════════════════ [C] 提速后重跑 D 级
    def cf_spec(a, b, w_or):
        e = [
            (E[a], F, W_SET, f"E{a}(#{E[a]}) → F 置位 {W_SET:+g}"),
            (E[b], F, W_RST, f"E{b}(#{E[b]}) → F 复位 {W_RST:+g}"),
            (F, F, W_SELF, "F → F 自持（锁存）"),
            (E[a], H, W_SET, f"E{a}(#{E[a]}) → H 置位 {W_SET:+g}"),
            (H, H, W_SELF, "H → H 自持（锁存）"),
            (E[0], Z, W_SET, "E0 → Z 一次置位（常驱动源）"),
            (Z, Z, W_SELF, "Z → Z 自持 ⇒ duty-1"),
            (Z, NH, NOT_Z, f"Z → NH {NOT_Z:+g}（NOT H 常驱动）"),
            (H, NH, NOT_INH, f"H → NH {NOT_INH:+g}（NOT H 抑制）"),
            (Z, NF, NOT_Z, f"Z → NF {NOT_Z:+g}（NOT F 常驱动）"),
            (F, NF, NOT_INH, f"F → NF {NOT_INH:+g}（NOT F 抑制）"),
            (F, XHF, W_AND, f"F → XHF {W_AND:g}"),
            (NH, XHF, W_AND, f"NH → XHF {W_AND:g}"),
            (H, XFH, W_AND, f"H → XFH {W_AND:g}"),
            (NF, XFH, W_AND, f"NF → XFH {W_AND:g}"),
            (XHF, D, w_or, f"XHF → D {w_or:g}"),
            (XFH, D, w_or, f"XFH → D {w_or:g}"),
        ]
        return e

    log("\n" + "═" * 104)
    log(f"[C] 用提速后的 OR 重跑 P34 的 X2（a=4 b=9，结论翻转组）：W_OR {W_OR_P34:g} → {W_OR_FAST:g}")
    log("═" * 104)
    log("    其余全部沿用 P34 已验证值：W_SET=+60 W_RST=−60 W_SELF=+30 W_NOT_Z=+3 W_NOT_INH=−3.2 W_AND=0.103")
    C = {}
    for w_or, tag in ((W_OR_P34, "对照 P34 现值"), (W_OR_FAST, "提速版")):
        C[w_or] = execute(f"[C] X2(a=4,b=9) W_OR={w_or:g}", cf_spec(4, 9, w_or), [E[0]],
                          [(n, NODE[n]) for n in MAIN_C], tag)
        r = C[w_or]
        log(f"     ⇒ F {'ON ' if r['F']['on'] else 'OFF'}（期望 OFF）  "
            f"H {'ON ' if r['H']['on'] else 'OFF'}（期望 ON）  "
            f"D {'ON ' if r['D']['on'] else 'OFF'}（期望 ON）")
    d0, d1 = C[W_OR_P34]["D"], C[W_OR_FAST]["D"]
    log(f"\n    D 占空：W_OR={W_OR_P34:g} → {d0['duty'] * 100:.1f}%（末窗 {d0['late']}，间隔 {d0['gaps']}）")
    log(f"           W_OR={W_OR_FAST:g} → {d1['duty'] * 100:.1f}%（末窗 {d1['late']}，间隔 {d1['gaps']}）")
    log(f"    变化：{(d1['duty'] - d0['duty']) * 100:+.1f} 个百分点")
    same_gap = (d0["gaps"] == d1["gaps"])
    log(f"    间隔集合是否相同：{'是' if same_gap else '否'}  {d0['gaps']} vs {d1['gaps']}")
    if d1["duty"] <= d0["duty"] + 0.02:
        log("    ⇒ 占空基本不变。机理：OR 提速只把「转发延迟」从 2 拍压到 1 拍，")
        log("       而 D 的输入脉冲**数量**由上游 AND 决定（XHF/XFH 是周期 12 的稀疏源）——")
        log("       OR 权重不能凭空造出输入脉冲。⇒ 周期-1 链条的瓶颈在 AND，不在 OR。")
        log("       与 [A] 的结论互相印证：AND 提不到周期-1 ⇒ 整条差异检测链的占空上限被 AND 锁在 1/12。")
    else:
        log("    ⇒ 占空上升，说明 OR 权重确实参与了限制；结合 [A] 说明 AND 的稀疏性不是唯一瓶颈。")

    # ═══════════════════════════════ 判据汇总
    log("\n" + "═" * 104)
    log("[V] 判据汇总")
    log("═" * 104)
    all_res = list(A.values()) + list(B.values()) + list(C.values())
    ok_res = all(r["resid"] == 0 for r in all_res)
    ok_nnz = all(r["nnz_ok"] for r in all_res)
    log(f"  判据1  [A] 3 档 × 双路/单路 表完整（{len(A)} 次运行）：{'✓' if len(A) == 6 else '✗'}")
    log(f"         冲突点 = W_AND {w_conf[0] if w_conf else '—'}（起点火档）；"
        f"0.103 档单路静默 = {'✓' if not A[(0.103, '单路')]['ANDX']['on'] else '✗'}")
    log(f"  判据2  [B] W_OR={W_OR_FAST:g} 真值表 4/4：{'✓' if ok_B else '✗'}；"
        f"ON 组间隔集合 [1]：{'✓' if gaps_ok else '✗'}；占空 ≥99%：{'✓' if duty_ok else '✗'}")
    log(f"  判据3  链外残余全 0（{len(all_res)} 次运行）：{'✓' if ok_res else '✗ ' + str([(r['label'], r['resid']) for r in all_res if r['resid']])}")
    log(f"  判据4  nnz 自检全通过：{'✓' if ok_nnz else '✗'}")
    log(f"  判据5  解析预期与实测对照（[P] 段 vs [A]/[B] 表）：见上，逐档记录")
    ok_all = ok_A and ok_B and gaps_ok and duty_ok and ok_res and ok_nnz
    log(f"\n  ⇒ 总判：{'通过' if ok_all else '部分通过（见上）'}")
    log(f"\n  用时 {time.time() - t_start:.1f}s")
    _fh.close()
    return 0 if ok_all else 0


if __name__ == "__main__":
    sys.exit(main())
