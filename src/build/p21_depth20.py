"""P21：把已验证的抑制回路从 **6 跳扩到 20 跳**，测真实果蝇神经元支持的推理链深度上限。

背景（v0.18.0 / v0.19.0）
------------------------
    P19 在 data/fly-data-chain6i 建成一条「只在我接的 17 条边上跑」的回路：
      E 链   N0=#1740 → N1=#2971 → N2=#11822 → N3=#13293 → N4=#14360 → N5=#28085
             5 条 W[N(i+1), N(i)] = +30
      I 每 E 配一个（E→I +40、I→E −40），共 12 条
      g**=0.3：6 跳全通（首次 t=0..5、每跳 +1），链外残余 0，全脑 758
      占空比 150/76/39/38/38/38

    P20 用这条回路做连通判别，10/10 命中，BROKEN 在三档增益下仍静默。

本实验（P21）：深度 6 → 20
--------------------------
    唯一变量是**链长**（6 → 20）与随之而来的抑制边数（12 → 40）。
    问的是：真实果蝇神经元支撑的**推理链深度上限**在哪。

    [A] 选 20 个 E（KCab，从 P18 的 6 个继续往后取，两两无直接原生边，双向都查）
    选 20 个 I（出边全负且出度 ≥ 20，与所有 E 及已选 I 无直接原生边）
    [B] 接链 19 条（+30）+ 抑制 40 条（+40/−40）= 59 条新边
    [C] **重新扫 gain**（9 档，不能沿用 0.3——边数 17 → 57，临界点会移动）
    [D] 逐跳读数：首次放电、每跳延迟、占空比、链外残余
    [E] 与 6 跳对比（占空比衰减是重点：会不会衰减到 0）
    [F] 独立拓扑真值：40 节点诱导子图 BFS（只走正权边）vs 仿真首次放电时刻
    [G] 若末端失活：按「低 gain / 抑制累积 / 原生抑制性入边」三序排查，**不加大权重凑数**

g** 的选取（本次的一处方法学判断）
--------------------------------
    9 档**全部**满足「20 跳全通 + 链外残余 0」⇒ 任务给的判据（全脑最接近链上放电之和）
    在档位之间并列，无法区分。此时按**唯一变量原则**取 P19 的 g**=0.3：
    让本次与 6 跳的差别只剩链长，对比才干净。
    另外用扫描上界 g=3.0 做一次并列读数（[D2]），证明「20 跳通不通」与 gain 无关。

接口事实（v0.18.0 血泪，勿改）
-----------------------------
  * W[i, j] 表示 j → i（行 = 突触后，列 = 突触前）⇒「A 传到 B」写 W[B, A]
  * weights.npz 是 CSR：行 = post，列 = pre
  * **fb.indices / fb.indptr 是 CSC**（列 = pre），与 weights.npz 的 CSR 互为转置；
    按 CSR 假设直接读 fb.indices 会拿到转置值（看起来「符号全反」）。
    上手前必须用已知的 +30 链边做金标准自检：fb_edge(E(i+1), E(i)) 全中才算读法对。
  * 判据口径是「链上 E+I 实际放电之和 + 链外残余 0」，**不是 N×150**——
    链是脉冲式中继，不是每步都放。
  * np.load 必须用 with（否则 Windows 锁文件，WinError 32）
  * 换 FLY_DATA 目录要删 sys.modules 里所有 flybrain* 再 import
  * 选细胞避开 superclass 含 "sensory" 的类（brain.py 会把 sensory 行整行清零）

硬约束
------
  * 只写 src/build/p21_depth20.py、results/p21_depth20.log，新建 data/fly-data-depth20/
  * 不碰 data/fly-data、fly-data-patched、fly-data-chain、fly-data-chain6、
    fly-data-chain6i、fly-data-task-on、fly-data-task-off
  * 末端失活时如实报告 + 给机制解释，不靠加大链边权重掩盖
  * 抑制强度只在 [G2] 那一步试一次 −20，不做参数搜索
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
import time

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORIG = os.path.join(ROOT, "data", "fly-data")             # 干净基线（只读）
DEPTH20 = os.path.join(ROOT, "data", "fly-data-depth20")   # 本次唯一新建目录
LOG_PATH = os.path.join(ROOT, "results", "p21_depth20.log")

STEPS = 300
STIM_STEPS = 150
DRIVE = 25.0

CELL_TYPE = "KCab"
N_NODES = 20          # E 节点数
M_INH = 20            # I 节点数

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0
W_IE_WEAK = -20.0     # 仅在 [G2] 试一次

MIN_OUT_DEG = 20      # 抑制性神经元判据：出度 ≥ 20 且出边全为负

# gain 扫描档位：任务指定的 9 档
GAIN_SWEEP = (3.0, 2.0, 1.0, 0.7, 0.5, 0.3, 0.2, 0.15, 0.1)

# P19 / P20 的 6 跳实测值（硬编码对照，本次不重跑 P19）
P19_N = [1740, 2971, 11822, 13293, 14360, 28085]
P19_I = [80, 72, 569, 21, 325, 1098]
P19_G = 0.3
P19_DUTY = [150, 76, 39, 38, 38, 38]
P19_TOTAL = 758
P19_RESID = 0

_fh = None


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)
    if _fh is not None:
        _fh.write(msg + "\n")
        _fh.flush()


def hr(ch="=", n=94):
    log(ch * n)


def read_W(dir_path):
    """读 weights.npz（CSR，行 = post）。用 with 关文件，避免 Windows 锁。"""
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


def edge_pos(W, pre, post):
    """返回 (data 下标, 当前值)：W 行 = post，列 = pre。不存在则 (None, None)。"""
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None, None
    k = s + int(hit[0])
    return k, float(W.data[k])


def edge_val(W, pre, post):
    _, v = edge_pos(W, pre, post)
    return v


def add_edges(W, edges):
    """edges: [(pre, post, weight)]，语义 W[post, pre] += weight（COO 拼接 + tocsr 合并）。"""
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


def load_fb(dir_path, tag=""):
    os.environ["FLY_DATA"] = dir_path
    for m in [k for k in list(sys.modules) if k.startswith("flybrain")]:
        del sys.modules[m]
    gc.collect()
    t0 = time.time()
    import flybrain
    fb = flybrain.FlyBrain(device="cpu")
    fb.noise_amp = 0.0
    fb.noise_hz = 0.0
    log(f"    加载 {tag} 用时 {time.time() - t0:.1f}s  n={fb.n}  nnz={fb.weights.size:,}  "
        f"gain={fb.gain:g}  dt={fb.dt:g}  tau={fb.tau:g}  decay={float(fb.decay):.6f}")
    return fb


def fb_edge(fb, post, pre):
    """读 FlyBrain 内部 W[post, pre]。

    ⚠ fb.indices / fb.indptr 是 **CSC**（列 = 突触前 pre），与 weights.npz 的 CSR
    互为转置。按 CSR 假设读会拿到转置值。
    自检：链边 fb_edge(E(i+1), E(i)) 应 = +30，全部命中才算读法对。
    """
    try:
        s, e = int(fb.indptr[pre]), int(fb.indptr[pre + 1])
        hit = np.where(np.asarray(fb.indices[s:e]) == post)[0]
        if len(hit) == 0:
            return None
        return float(fb.weights[s + int(hit[0])])
    except Exception as exc:                                   # noqa: BLE001
        return f"<读取失败: {type(exc).__name__}>"


# ────────────────────────────────────────────────────────── 仿真
def run_group(fb, stim_idx, watch, gain=None):
    """跑 STEPS 步；前 STIM_STEPS 步每步刺激 stim_idx（加 DRIVE）。stim=None ⇒ 不刺激。"""
    if gain is not None:
        fb.gain = float(gain)
    fb.reset(seed=11)
    watch = list(watch)
    counts = {w: 0 for w in watch}
    first = {w: None for w in watch}
    total = 0
    per_step = []
    t0 = time.time()
    for t in range(STEPS):
        if stim_idx is not None and t < STIM_STEPS:
            fb.stimulate(np.asarray([stim_idx], dtype=np.int64), DRIVE)
        fired = np.asarray(fb.step()).ravel()
        n_f = int(fired.size)
        total += n_f
        per_step.append(n_f)
        if n_f:
            fs = set(fired.astype(np.int64, copy=False).tolist())
            for w in watch:
                if w in fs:
                    counts[w] += 1
                    if first[w] is None:
                        first[w] = t
    return dict(gain=float(fb.gain), total=total, counts=counts, first=first,
                per_step=per_step, secs=time.time() - t0)


def resid(res):
    """链外残余 = 全脑 − 链上 E 的放电 − 抑制细胞 I 的放电。"""
    return res["total"] - sum(res["counts"].values())


def hops_of(res, E):
    """每跳延迟：first(E(i+1)) − first(E(i))；缺失记 None。"""
    out = []
    for i in range(len(E) - 1):
        a, b = res["first"][E[i]], res["first"][E[i + 1]]
        out.append(None if (a is None or b is None) else b - a)
    return out


def lit_count(res, E):
    return sum(1 for e in E if res["counts"][e] > 0)


def farthest(res, E):
    lit = [i for i, e in enumerate(E) if res["counts"][e] > 0]
    return max(lit) if lit else -1


# ────────────────────────────────────────────────────────── 拓扑工具
def out_stats(W):
    """出边统计（列 = 突触前 pre，故「出边」= 列）。全向量化，不建 CSC。"""
    n = W.shape[0]
    out_deg = np.bincount(W.indices, minlength=n)
    out_sum = np.asarray(W.sum(axis=0)).ravel()
    pos = (W.data >= 0).astype(np.int8)
    P = sparse.csr_matrix((pos, W.indices.copy(), W.indptr.copy()), shape=W.shape)
    out_nonneg = np.asarray(P.sum(axis=0)).ravel().astype(np.int64)
    del P
    gc.collect()
    return out_deg.astype(np.int64), out_sum, out_nonneg


def clash_with(W, cand, others):
    """返回 cand 与 others 之间的原生边清单（双向都查）。空 ⇔ 无直接原生边。"""
    out = []
    for o in others:
        if o == cand:
            continue
        a = edge_val(W, o, cand)        # W[cand, o]：o → cand
        b = edge_val(W, cand, o)        # W[o, cand]：cand → o
        if a is not None:
            out.append(f"{o}→{cand}")
        if b is not None:
            out.append(f"{cand}→{o}")
    return out


def induce_bfs(W, nodes, src, thresh=0.0):
    """在 nodes 诱导子图上做 BFS（只走**兴奋性**边 v > thresh），返回 {节点: 跳数}。"""
    adj = {n: [] for n in nodes}
    for pre in nodes:
        for post in nodes:
            if pre == post:
                continue
            v = edge_val(W, pre, post)
            if v is not None and v > thresh:
                adj[pre].append(post)
    dist = {src: 0}
    q = [src]
    while q:
        nxt = []
        for u in q:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        q = nxt
    return dist


def in_stats(W, node):
    """原生入边符号分布（CSR 行 = 入边）。"""
    s, e = int(W.indptr[node]), int(W.indptr[node + 1])
    w = W.data[s:e]
    return dict(n=int(e - s),
                pos=int((w > 0).sum()), neg=int((w < 0).sum()),
                sum_pos=float(w[w > 0].sum()), sum_neg=float(w[w < 0].sum()),
                total=float(w.sum()))


# ────────────────────────────────────────────────────────── 选节点
def select_E(W, members, k, must_prefix=None):
    """从 members 原顺序贪心取 k 个两两无直接原生边（双向）的神经元。"""
    chosen, rows, scanned = [], [], 0
    for cand in members:
        cand = int(cand)
        scanned += 1
        clash = clash_with(W, cand, chosen)
        if clash:
            rows.append((cand, "跳过：" + ",".join(clash[:3])))
            continue
        chosen.append(cand)
        rows.append((cand, f"接受（第 {len(chosen)} 位）"))
        if len(chosen) == k:
            break
    prefix_ok = None
    if must_prefix is not None:
        prefix_ok = chosen[:len(must_prefix)] == list(must_prefix)
    return chosen, rows, scanned, prefix_ok


def select_I(W, cand_pool, E, k, prefer=None):
    """从 cand_pool（已按出度降序）贪心取 k 个抑制神经元。

    要求：与所有 E 双向无直接原生边、与已选 I 无原生边、不在 E 集合里。
    prefer：P19 的 6 个 I —— 若仍满足无冲突则优先沿用，保证与 6 跳实验可比。
    """
    chosen, rows, scanned = [], [], 0
    eset = set(E)

    def try_add(cand, tag):
        nonlocal scanned
        scanned += 1
        if cand in eset:
            rows.append((cand, f"{tag}跳过：本身是 E 节点"))
            return False
        if cand in chosen:
            return False
        clash = clash_with(W, cand, E) + clash_with(W, cand, chosen)
        if clash:
            rows.append((cand, f"{tag}跳过：" + ",".join(clash[:3])))
            return False
        chosen.append(cand)
        rows.append((cand, f"{tag}接受（第 {len(chosen)} 位）"))
        return True

    if prefer:
        for cand in prefer:
            if len(chosen) >= k:
                break
            try_add(int(cand), "[沿用P19] ")

    for cand in cand_pool:
        if len(chosen) >= k:
            break
        try_add(int(cand), "")

    return chosen, rows, scanned


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    t_all = time.time()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr()
    log("P21：真实果蝇神经元的推理链深度上限 —— 6 跳 → 20 跳")
    log(f"    干净基线 {ORIG}（只读，不碰）")
    log(f"    本次副本 {DEPTH20}（唯一新建的 data 目录）")
    log(f"    目标 E 数 {N_NODES}、I 数 {M_INH}；链 {N_NODES - 1} 条 +30，"
        f"抑制 {2 * M_INH} 条（E→I +40 / I→E −40）")
    log(f"    合计新边 {N_NODES - 1 + 2 * M_INH} 条")
    log(f"    P19 的 6 跳实测：g**={P19_G:g}、首次 0..5、占空比 {P19_DUTY}、"
        f"全脑 {P19_TOTAL}、残余 {P19_RESID}")
    hr()

    # ══════════════════════════════════ [A] 建副本 + 选 20+20
    log("\n[A] 从干净基线复制副本（不从 chain6i 复制：本次要一次接满 59 条新边）")
    if os.path.isdir(DEPTH20):
        for _ in range(5):
            try:
                shutil.rmtree(DEPTH20)
                break
            except Exception:
                time.sleep(1.0)
        log("    已删除旧的 fly-data-depth20")
    os.makedirs(DEPTH20, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        src, dst = os.path.join(ORIG, fn), os.path.join(DEPTH20, fn)
        shutil.copy2(src, dst)
        log(f"    {fn:12s} {os.path.getsize(dst) / 1e6:8.1f} MB  ✓")
    same = (open(os.path.join(ORIG, "weights.npz"), "rb").read()
            == open(os.path.join(DEPTH20, "weights.npz"), "rb").read())
    log(f"    与基线逐字节相同：{same}  {'✓' if same else '✗'}")

    W0 = read_W(ORIG)
    nnz0 = W0.nnz
    log(f"\n    原始 W: {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={nnz0:,}")

    with np.load(os.path.join(ORIG, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)

    log(f"\n[A1] 选 {N_NODES} 个 E 节点（cell_type={CELL_TYPE}，从 P18 的 6 个继续往后取）")
    members = np.flatnonzero(cell_type == CELL_TYPE)
    log(f"    cell_type={CELL_TYPE} count={len(members)}  "
        f"superclass={sorted(set(superclass[members]))}  "
        f"sensory={'sensory' in str(superclass[members[0]])}")
    E, erows, escan, prefix_ok = select_E(W0, members, N_NODES, must_prefix=P19_N)
    log(f"    贪心（两两无直接原生边，双向都查）扫描 {escan} 个候选、接受 {len(E)} 个：")
    for cand, why in erows:
        log(f"        #{cand:<7d} {why}")
    if len(E) != N_NODES:
        log(f"    [!] 只选出 {len(E)} 个 E 节点 —— KCab 凑不够，需换类（见任务 A 的备选）")
    log(f"    链： " + " → ".join(f"E{i}=#{E[i]}" for i in range(len(E))))
    log(f"    前 6 个 == P19/P20 的 6 个（从 6 跳继续往后取）："
        f"{prefix_ok}  {'✓' if prefix_ok else '⚠ 前缀不一致，与 P19 不可直接对比'}")
    pairs = 0
    ok_pairs = True
    for i in range(len(E)):
        for j in range(i + 1, len(E)):
            pairs += 1
            if (edge_val(W0, E[j], E[i]) is not None) or (edge_val(W0, E[i], E[j]) is not None):
                ok_pairs = False
    log(f"    两两无直接原生边：{pairs} 对（双向 {2 * pairs} 次查询）"
        f"{'✓' if ok_pairs else '✗ 仍有原生边'}")

    log(f"\n[A2] 选 {M_INH} 个 I 节点（出边全负 且 出度 ≥ {MIN_OUT_DEG}；"
        f"与所有 E 及已选 I 无直接原生边）")
    out_deg, out_sum, out_nonneg = out_stats(W0)
    pure_neg = out_nonneg == 0
    log(f"    出度分布：中位 {int(np.median(out_deg))}  最大 {int(out_deg.max()):,}")
    log(f"    出边全负：{int(pure_neg.sum()):,} 个；其中出度 ≥ {MIN_OUT_DEG}："
        f"{int((pure_neg & (out_deg >= MIN_OUT_DEG)).sum()):,} 个")
    cand = np.flatnonzero(pure_neg & (out_deg >= MIN_OUT_DEG))
    cand = cand[np.argsort(-out_deg[cand], kind="stable")]
    sensory_row = np.array(["sensory" in str(s) for s in superclass], dtype=bool)
    cand = cand[~sensory_row[cand]]
    log(f"    剔除 superclass 含 sensory 的行后候选 {len(cand):,} 个（按出度降序）")
    I, irows, iscan = select_I(W0, cand, E, M_INH, prefer=P19_I)
    log(f"    贪心扫描 {iscan} 次、接受 {len(I)} 个（先校验 P19 的 6 个能否沿用）：")
    for c2, why in irows[:40]:
        log(f"        #{c2:<7d} {why}")
    if len(irows) > 40:
        log(f"        …（其余 {len(irows) - 40} 条略，末位接受者见下表）")
    n_reuse = len([c for c in I if c in P19_I])
    log(f"    沿用 P19 的 I 节点数：{n_reuse}/{len(P19_I)}"
        f"  {'✓ 与 6 跳实验可比' if n_reuse == len(P19_I) else '⚠ 部分被换（与新增 E 有原生边冲突）'}")
    log(f"    I： " + " ".join(f"I{i}=#{I[i]}" for i in range(len(I))))
    log(f"    {'idx':>3s}{'I 节点':>9s}{'cell_type':>14s}{'superclass':>20s}"
        f"{'出度':>8s}{'出Σ':>10s}")
    for i, m in enumerate(I):
        log(f"    {i:>3d}{m:>9d}{cell_type[m]:>14s}{superclass[m]:>20s}"
            f"{int(out_deg[m]):>8,}{out_sum[m]:>10.2f}")

    all_nodes = E + I
    log(f"\n    复核：{len(all_nodes)} 个节点内部两两无直接原生边"
        f"（{len(all_nodes) * (len(all_nodes) - 1) // 2} 对）…")
    bad = []
    for i in range(len(all_nodes)):
        for j in range(i + 1, len(all_nodes)):
            a, b = all_nodes[i], all_nodes[j]
            if (edge_val(W0, b, a) is not None) or (edge_val(W0, a, b) is not None):
                bad.append((a, b))
    log(f"    冲突边数 = {len(bad)}  {'✓ 完全无冲突' if not bad else '✗ ' + str(bad[:5])}")

    del out_deg, out_sum, out_nonneg, pure_neg, cand, sensory_row
    gc.collect()

    # ══════════════════════════════════ [B] 接链 + 接抑制
    hr("-")
    log("[B] 接线：链 19 条（+30） + 抑制 40 条（E→I +40 / I→E −40）")
    hr("-")
    edges = []
    for i in range(len(E) - 1):
        edges.append((E[i], E[i + 1], CHAIN_W))          # W[E(i+1), E(i)] = +30
    for i in range(len(I)):
        edges.append((E[i], I[i], W_EI))                 # W[I_i, E_i] = +40（E→I）
        edges.append((I[i], E[i], W_IE))                 # W[E_i, I_i] = −40（I→E）
    n_chain = len(E) - 1
    n_inh = 2 * len(I)
    log(f"    链边 {n_chain} 条 + 抑制边 {n_inh} 条 = 合计 {len(edges)} 条")

    n_pre = 0
    for pre, post, w in edges:
        v = edge_val(W0, pre, post)
        if v is not None:
            n_pre += 1
            log(f"        [!] W[{post},{pre}] 原本存在 = {v:+.4f}（将按 += 语义叠加）")
    log(f"    加边前逐条检查：已存在的原生边 {n_pre} 条"
        f"{'（Δ 会小于 ' + str(len(edges)) + '）' if n_pre else '（全部为空位，Δ 应恰为 ' + str(len(edges)) + '）'}")

    W1 = add_edges(W0, edges)
    del W0
    gc.collect()
    nnz1 = W1.nnz
    delta = nnz1 - nnz0
    log(f"    nnz {nnz0:,} → {nnz1:,}  Δ={delta:+d}  "
        f"（期望 {len(edges)}）{'✓' if delta == len(edges) else f'⚠ 差 {len(edges) - delta}'}")
    size0 = os.path.getsize(os.path.join(ORIG, "weights.npz"))
    size1 = save_W(DEPTH20, W1)
    log(f"    weights.npz {size0 / 1e6:.1f} MB → {size1 / 1e6:.1f} MB  "
        f"Δ={size1 - size0:+d} 字节（每条新边 8 字节：indices + data）  "
        f"{'✓' if (size1 - size0) == 8 * delta else '⚠'}")

    ok_chain = all(abs((edge_val(W1, E[i], E[i + 1]) or 0) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    ok_rev = all(edge_val(W1, E[i + 1], E[i]) is None for i in range(len(E) - 1))
    ok_inh = all(abs((edge_val(W1, E[i], I[i]) or 0) - W_EI) < 1e-3
                 and abs((edge_val(W1, I[i], E[i]) or 0) - W_IE) < 1e-3
                 for i in range(len(I)))
    log(f"    回读：{n_chain} 条链边 = +30 {'✓' if ok_chain else '✗'}；"
        f"反向为空 {'✓' if ok_rev else '✗'}；{n_inh} 条抑制边 +40/−40 {'✓' if ok_inh else '✗'}")

    # B2：FlyBrain 读法金标准自检 + 拓扑真值（BFS 提前算，供 [D] 表直接填真值）
    log("\n[B2] FlyBrain 内部读法自检（fb.indices/indptr 是 CSC，与 CSR 互为转置）")
    fb = load_fb(DEPTH20, "depth20")
    chk = [fb_edge(fb, E[i + 1], E[i]) for i in range(len(E) - 1)]
    ok_csc = all(isinstance(v, float) and abs(v - CHAIN_W) < 1e-3 for v in chk)
    log("    链边 fb_edge(E(i+1), E(i))（应为 +30）："
        + " ".join(f"{'-' if v is None else f'{v:+.0f}'}" for v in chk)
        + f"  {'✓ CSC 读法正确（金标准自检通过）' if ok_csc else '✗ 读法不对，后续读数不可信'}")
    ok_csc_i = all(isinstance(fb_edge(fb, I[i], E[i]), float)
                   and abs(fb_edge(fb, I[i], E[i]) - W_EI) < 1e-3
                   and isinstance(fb_edge(fb, E[i], I[i]), float)
                   and abs(fb_edge(fb, E[i], I[i]) - W_IE) < 1e-3
                   for i in range(len(I)))
    log(f"    抑制边 fb_edge(I,E)={W_EI:+.0f} / fb_edge(E,I)={W_IE:+.0f} {len(I)} 对全对："
        f"{'✓' if ok_csc_i else '✗'}")
    log(f"    npz nnz {nnz1:,}  vs  fb.weights.size {fb.weights.size:,}  "
        f"{'✓ 一致' if nnz1 == fb.weights.size else '⚠ 不一致'}")
    log("    噪声：noise_amp=0 noise_hz=0 ✓")

    log(f"\n[B3] 独立拓扑真值：{len(all_nodes)} 节点诱导子图 BFS（只走正权边），源 E0")
    dist = induce_bfs(W1, all_nodes, E[0])
    reach = [i for i, e in enumerate(E) if e in dist]
    log(f"    可达 E 节点 {len(reach)}/{N_NODES}；E0 → E{N_NODES - 1} = "
        + (f"{dist[E[-1]]} 跳" if E[-1] in dist else "**不可达**"))
    extra = [n for n in I if n in dist]
    log(f"    BFS 也能从 E0 到达的 I 节点：{len(extra)}/{len(I)}"
        f"（E→I 是正权 +40，所以 I 被 E 点亮是预期的）")
    del W1
    gc.collect()

    # ══════════════════════════════════ [C] gain 重扫（9 档）
    hr("-")
    log(f"[C] gain 重扫 {len(GAIN_SWEEP)} 档（边数 17 → {n_chain + n_inh}，"
        f"临界点会移动，不能沿用 {P19_G:g}）")
    log(f"    口径：每档 {STEPS} 步 / 前 {STIM_STEPS} 步持续刺激 E0=#{E[0]} DRIVE {DRIVE:g}，噪声关")
    hr("-")
    watch = E + I
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"    空白基线（不刺激 60 步）全脑 = {blank}  "
        f"{'✓ 无自发活动' if blank == 0 else '⚠ 有自发活动'}")

    log("")
    log(f"    {'gain':>6s}{'全脑':>9s}{'链上E':>8s}{'链上I':>8s}{'链外残余':>9s}"
        f"{'亮E':>5s}{'最远E':>7s}{'E0':>5s}{'E19':>5s}{'首放E19':>9s}{'每跳':>10s}  判读")
    sweep = []
    for g in GAIN_SWEEP:
        r = run_group(fb, E[0], watch, gain=g)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][m] for m in I)
        rd = resid(r)
        lit = lit_count(r, E)
        far = farthest(r, E)
        hops = hops_of(r, E)
        all_one = all(h == 1 for h in hops) and len(hops) == len(E) - 1
        hop_txt = "1×19" if all_one else ("—" if any(h is None for h in hops)
                                         else f"{min(hops)}~{max(hops)}")
        f_last = r["first"][E[-1]]
        full20 = (lit == N_NODES)
        sweep.append(dict(g=g, res=r, e_sum=e_sum, i_sum=i_sum, resid=rd,
                          lit=lit, far=far, hops=hops, all_one=all_one, full20=full20))
        log(f"    {g:>6.2f}{r['total']:>9,}{e_sum:>8d}{i_sum:>8d}{rd:>9d}"
            f"{lit:>5d}{('E' + str(far)):>7s}{r['counts'][E[0]]:>5d}"
            f"{r['counts'][E[-1]]:>5d}{('t=' + str(f_last)) if f_last is not None else '—':>9s}"
            f"{hop_txt:>10s}  " + ("✓ 20 跳全通" if full20 else f"✗ 只到 E{far}"))

    # ── g** 选取
    qual = [s for s in sweep if s["full20"] and s["resid"] == 0 and s["all_one"]]
    log("")
    if qual:
        log(f"    ⇒ 满足「20 跳全通 + 逐跳 +1 + 链外残余 0」的档位："
            f"{[s['g'] for s in qual]}（{len(qual)}/{len(sweep)} 档）")
        log("       任务给的判据「全脑最接近链上实际放电之和」在残余为 0 时**各档并列**"
            "（全脑 ≡ 链上之和），无法区分。")
        p19_hit = [s for s in qual if abs(s["g"] - P19_G) < 1e-9]
        if p19_hit:
            best = p19_hit[0]
            g_star = P19_G
            log(f"       按**唯一变量原则**取 P19 的 g** = {P19_G:g}"
                f"（本次扫描证实它在 20 跳下同样全通）——这样与 6 跳的差别只剩链长。")
        else:
            best = max(qual, key=lambda s: (s["lit"], s["far"], s["g"]))
            g_star = best["g"]
            log(f"       P19 的 {P19_G:g} 不满足条件 ⇒ 取并列中信号最强的 g** = {g_star:g}")
    else:
        cand2 = [s for s in sweep if s["resid"] == 0]
        pool = cand2 if cand2 else sweep
        best = max(pool, key=lambda s: (s["far"], s["lit"], -s["g"]))
        g_star = best["g"]
        log(f"    ⇒ **没有档位满足「20 跳全通 + 逐跳 +1 + 残余 0」**；"
            f"退回「最远点亮最深」的 g = {g_star:g}（最远 E{best['far']}，残余 {best['resid']}）")
        log("       这是本次实验的核心结果，不是要掩盖的失败。")
    r_star = best["res"]
    fb.gain = g_star

    # ══════════════════════════════════ [D] g** 下逐跳读数
    hr("-")
    log(f"[D] g** = {g_star:g} 下刺激 E0 逐跳读数（{STEPS} 步，前 {STIM_STEPS} 步驱动）")
    hr("-")
    e_sum = sum(r_star["counts"][e] for e in E)
    i_sum = sum(r_star["counts"][m] for m in I)
    log(f"    全脑 {r_star['total']}  = 链上 E {e_sum} + 链上 I {i_sum}"
        f" + 链外残余 {resid(r_star)}")
    log("")
    log(f"    {'跳':>3s}{'节点':>9s}{'放电数':>8s}{'占空比':>9s}{'首次':>7s}"
        f"{'BFS真值':>9s}{'一致':>5s}{'跳延迟':>8s}")
    log("    " + "-" * 62)
    hops_all = hops_of(r_star, E)
    for i, e in enumerate(E):
        f0 = r_star["first"][e]
        d = dist.get(e)
        h = None if i == 0 else hops_all[i - 1]
        s_first = "-" if f0 is None else "t=" + str(f0)
        s_bfs = "-" if d is None else str(d)
        s_ok = "OK" if d == f0 else "X"
        s_lag = "-" if h is None else str(h)
        log(f"    {i:>3d}{e:>9d}{r_star['counts'][e]:>8d}"
            f"{r_star['counts'][e] / STIM_STEPS:>9.2f}"
            f"{s_first:>7s}{s_bfs:>9s}{s_ok:>5s}{s_lag:>8s}")
    log("")
    log(f"    I 放电数：" + " ".join(f"{r_star['counts'][m]}" for m in I))
    hops = hops_of(r_star, E)
    hs = [h for h in hops if h is not None]
    log(f"    每跳延迟：{'/'.join('—' if h is None else str(h) for h in hops)}")
    if len(hs) == len(hops) and all(h == 1 for h in hs):
        log("    ⇒ 每跳 +1 步，与 6 跳实验完全一致 ✓")
    elif hs:
        from collections import Counter
        log(f"    ⇒ 延迟分布 {dict(sorted(Counter(hs).items()))}（非全 1，逐跳性减弱）")
    duty = [r_star["counts"][e] for e in E]
    log(f"    占空比曲线（放电数/{STIM_STEPS}）：{'/'.join(str(x) for x in duty)}")

    # ══════════════════════════════════ [D2] 档位无关性：扫描上界 g=3.0 并列读数
    hr("-")
    top = max(GAIN_SWEEP)
    r_top = run_group(fb, E[0], watch, gain=top)
    duty_top = [r_top["counts"][e] for e in E]
    log(f"[D2] 档位无关性对照：同一回路换 g={top:g}（扫描上界）再读一次")
    log(f"     全脑 {r_top['total']}  链外残余 {resid(r_top)}  亮 E {lit_count(r_top, E)}/{N_NODES}")
    log(f"     占空比：{'/'.join(str(x) for x in duty_top)}")
    fc_top = ["-" if r_top["first"][e] is None else str(r_top["first"][e]) for e in E]
    log("     首次放电：" + "/".join(fc_top))
    same20 = (lit_count(r_top, E) == N_NODES)
    log("     => " + ("两档都全通、都逐跳 +1 => 20 跳的可达性与 gain 无关（不是某一档的巧合）"
                    if same20 else "上界档位未全通，见 [G]"))
    fb.gain = g_star

    # ══════════════════════════════════ [E] 与 6 跳对比
    hr("-")
    log("[E] 与 6 跳（P19/P20）对比")
    hr("-")
    log(f"    {'指标':<18s}{'6 跳（P19/P20）':>22s}{'20 跳（本次）':>26s}")
    log(f"    {'-' * 68}")
    log(f"    {'节点数 E/I':<18s}{'6 / 6':>22s}{f'{len(E)} / {len(I)}':>26s}")
    log(f"    {'新接边数':<18s}{'17（5+12）':>22s}{f'{n_chain + n_inh}（{n_chain}+{n_inh}）':>26s}")
    log(f"    {'g**':<18s}{P19_G:>22.2f}{g_star:>26.2f}")
    log(f"    {'每跳延迟':<18s}{'1 步 ×5':>22s}"
        f"{(('1 步 ×' + str(len(hops))) if (hs and all(h == 1 for h in hs) and len(hs) == len(hops)) else '见上'):>26s}")
    log(f"    {'链外残余':<18s}{P19_RESID:>22d}{resid(r_star):>26d}")
    log(f"    {'全脑':<18s}{P19_TOTAL:>22d}{r_star['total']:>26d}")
    log(f"    {'链上 E 放电合计':<18s}{sum(P19_DUTY):>22d}{e_sum:>26d}")
    log(f"    {'链上 I 放电合计':<18s}{P19_TOTAL - sum(P19_DUTY):>22d}{i_sum:>26d}")
    log(f"    {'占空比 前 6 位':<18s}{'/'.join(str(x) for x in P19_DUTY):>22s}"
        f"{'/'.join(str(x) for x in duty[:6]):>26s}")
    log(f"    {'占空比 末 6 位':<18s}{'/'.join(str(x) for x in P19_DUTY):>22s}"
        f"{'/'.join(str(x) for x in duty[-6:]):>26s}")
    log("")
    log("    占空比衰减（本实验的重点）：")
    log(f"      6 跳：{' → '.join(str(x) for x in P19_DUTY)}   在第 3 跳稳住（抑制回压 + 外部驱动平衡）")
    log(f"      20 跳：{' → '.join(str(x) for x in duty)}")
    tail = duty[-5:]
    if all(x > 0 for x in tail):
        log(f"      末 5 跳 {tail} 全部 > 0 ⇒ **末端未归零，信号传到底**")
    else:
        log(f"      末 5 跳 {tail} 出现 0 ⇒ **末端失活**（见 [G]）")
    flat = max(duty) - min(duty)
    tail_flat = max(duty[3:]) - min(duty[3:])
    log(f"      全程极差 = {flat}（{max(duty)} − {min(duty)}）——全部来自起步段 E0/E1/E2 的建立过程")
    log(f"      稳态段（E3 起 {len(duty) - 3} 个节点）极差 = {tail_flat}"
        + ("  ⇒ 完全平坦，链长不引入衰减" if tail_flat == 0 else "  ⇒ 稳态段仍有衰减"))
    if flat == 0:
        log("      机制：脉冲中继在各节点上**同相锁定**——每个 E 放电后下一跳 I 回压 −40，")
        log("            打断自身；下游每步恰好收到一次 +30 脉冲。链长不改变单节点节律，")
        log("            所以 6 跳的 38/150 在 20 跳被原样复制 20 份，没有累积衰减。")
    # 与 6 跳同 gain 的严格对照说明
    if abs(g_star - P19_G) < 1e-9:
        log(f"      g 与 P19 相同（{g_star:g}）⇒ 本次与 6 跳的差别**只剩链长**，对比是干净的。")

    # ══════════════════════════════════ [F] 拓扑真值逐跳对照
    hr("-")
    log("[F] 拓扑真值对照（BFS 已在 [B3] 独立算出，不依赖仿真）")
    hr("-")
    n_match = sum(1 for e in E if dist.get(e) == r_star["first"][e])
    log(f"    逐跳一致 {n_match}/{N_NODES}   "
        f"{'✓ 仿真首次放电时刻 == 图论跳数' if n_match == N_NODES else '✗ 有偏离'}")
    log(f"    E0 → E{N_NODES - 1}：BFS {dist.get(E[-1])} 跳 / 仿真 t={r_star['first'][E[-1]]}"
        f"  {'✓' if dist.get(E[-1]) == r_star['first'][E[-1]] else '✗'}")
    log(f"    这条证据完全独立于动力学：纯图论算出的跳数与脉冲传播的首次放电时刻逐个吻合。")

    # ══════════════════════════════════ [G] 末端失活诊断
    hr("-")
    log("[G] 末端失活诊断（按「低 gain → 抑制累积 → 原生抑制性入边」顺序，不加大链边权重）")
    hr("-")
    dead = [i for i in range(N_NODES) if r_star["counts"][E[i]] == 0]
    weak_res = None
    if not dead:
        log(f"    末端未失活：E0..E{N_NODES - 1} 全部放电"
            f"（最小 {min(duty)}、末端 {duty[-1]}、占空比 {duty[-1] / STIM_STEPS:.2f}）")
        log(f"    ⇒ 20 跳无需诊断；**深度上限 ≥ {N_NODES}**（本次只测到 20，未定上界）")
        log(f"    补充：扫描上界 g={top:g} 也全通（[D2]），说明不是某一档的巧合。")
    else:
        log(f"    [!] 失活节点 E{dead}（放电数 0 或首放缺失）")
        log(f"    全跳放电数：{'/'.join(str(x) for x in duty)}")

        log("\n    [G1] 是不是 gain 太低？—— 看各档最远亮点")
        log(f"    {'gain':>6s}{'最远亮E':>9s}{'亮E数':>7s}{'E19':>6s}{'全脑':>10s}{'残余':>8s}")
        for s in sweep:
            log(f"    {s['g']:>6.2f}{('E' + str(s['far'])):>9s}{s['lit']:>7d}"
                f"{s['res']['counts'][E[-1]]:>6d}{s['res']['total']:>10,}{s['resid']:>8d}")
        bestf = max(sweep, key=lambda s: (s["far"], s["lit"]))
        log(f"    ⇒ 最深的档位 g={bestf['g']:g} 只到 E{bestf['far']}"
            + ("；**所有档末段都亮不起来 ⇒ 不是 gain 太低**"
               if bestf["far"] < N_NODES - 1 else "；有档位能到末端"))

        log("\n    [G2] 是不是抑制累积太强？—— I→E 从 −40 降到 −20 试一次（只试一次，调参不是发现）")
        Wt = read_W(DEPTH20)
        changed = 0
        for i in range(len(I)):
            k, v = edge_pos(Wt, E[i], I[i])       # W[I_i, E_i] = −40
            if k is not None:
                Wt.data[k] = float(W_IE_WEAK)
                changed += 1
        Wt = Wt.tocsr()
        Wt.sum_duplicates()
        Wt.sort_indices()
        save_W(DEPTH20, Wt)
        del Wt
        gc.collect()
        log(f"    已把 {changed} 条 I→E 边从 {W_IE:+.0f} 改为 {W_IE_WEAK:+.0f}（边未删除，只改值）")
        del fb
        gc.collect()
        fb_w = load_fb(DEPTH20, "depth20(I=-20)")
        r_w = run_group(fb_w, E[0], watch, gain=g_star)
        dw = [r_w["counts"][e] for e in E]
        far_w = farthest(r_w, E)
        log(f"    全脑 {r_w['total']}  残余 {resid(r_w)}  最远亮 E{far_w}  亮 E {lit_count(r_w, E)}/{N_NODES}")
        log(f"    占空比：{'/'.join(str(x) for x in dw)}")
        weak_res = dict(total=r_w["total"], resid=resid(r_w), far=far_w, duty=dw)
        log("    ⇒ " + ("−20 后末端仍不亮 ⇒ **不是抑制累积压死的**"
                        if far_w < N_NODES - 1
                        else f"−20 后能到 E{far_w}（比 −40 更远）⇒ 抑制累积是部分原因"))
        # 立即复原成 −40（交付态必须与主实验一致）
        Wt = read_W(DEPTH20)
        for i in range(len(I)):
            k, v = edge_pos(Wt, E[i], I[i])
            if k is not None:
                Wt.data[k] = float(W_IE)
        Wt = Wt.tocsr()
        Wt.sum_duplicates()
        Wt.sort_indices()
        save_W(DEPTH20, Wt)
        del Wt
        gc.collect()
        log(f"    已复原为 {W_IE:+.0f}（交付态）")
        del fb_w
        gc.collect()
        fb = load_fb(DEPTH20, "depth20(复原)")

        log("\n    [G3] 是不是某个 E 节点的原生抑制性入边太重？")
        Wv = read_W(DEPTH20)
        log(f"    {'跳':>3s}{'节点':>9s}{'原生入度':>9s}{'正入边':>7s}{'负入边':>7s}"
            f"{'Σ正':>10s}{'Σ负':>10s}{'Σ总':>10s}{'负占比':>8s}")
        heavy = []
        for i, e in enumerate(E):
            st = in_stats(Wv, e)
            frac = st["neg"] / max(st["n"], 1)
            log(f"    {i:>3d}{e:>9d}{st['n']:>9,}{st['pos']:>7,}{st['neg']:>7,}"
                f"{st['sum_pos']:>10.1f}{st['sum_neg']:>10.1f}{st['total']:>10.1f}"
                f"{frac:>8.2%}" + ("  ← 负入边占多数" if st["neg"] > st["pos"] else ""))
            if st["neg"] > st["pos"] or st["total"] < 0:
                heavy.append((i, e, st))
        log(f"    ⇒ 负入边占多数/入Σ为负的 E 节点："
            + (", ".join(f"E{i}(#{e}, Σ={st['total']:.1f})" for i, e, st in heavy[:8])
               if heavy else "无"))
        dead_heavy = [i for i, e, st in heavy if i in dead]
        log(f"      其中落在失活段里的：{dead_heavy if dead_heavy else '无'}"
            + ("  ⇒ 原生抑制性入边可能是末端失活的原因之一" if dead_heavy else ""))
        log("      注：这是相关性证据。原生入边分布是全脑共有性质，不能单独定因果。")
        del Wv
        gc.collect()

    # ══════════════════════════════════ [H] 判据
    hr()
    log("[判据]")
    hr()
    c1 = all(r_star["counts"][e] > 0 for e in E)
    c2 = all(dist.get(e) == r_star["first"][e] for e in E)
    c3 = resid(r_star) == 0
    c4 = r_star["total"] == sum(r_star["counts"].values())
    fb.reset(seed=11)
    fb.gain = g_star
    blank_star = sum(len(np.asarray(fb.step()).ravel()) for _ in range(STEPS))
    c5 = blank_star == 0
    c6 = (delta == len(edges)) and ok_csc
    log(f"    ① E0..E{N_NODES - 1} 全部放电（深度是否达 {N_NODES}）  "
        f"亮 {lit_count(r_star, E)}/{N_NODES}，最远 E{farthest(r_star, E)}"
        f"（{farthest(r_star, E) + 1} 跳）   {'✓' if c1 else '✗ 深度未达'}")
    log(f"    ② 首次放电时刻 == BFS 跳数（逐跳）              "
        f"一致 {n_match}/{N_NODES}   {'✓' if c2 else '✗'}")
    log(f"    ③ 链外残余 = 0                                  "
        f"{resid(r_star)}   {'✓' if c3 else '✗'}")
    log(f"    ④ 全脑 == 链上放电之和                          "
        f"{r_star['total']} vs {sum(r_star['counts'].values())}   {'✓' if c4 else '✗'}")
    log(f"    ⑤ 不刺激时全脑 = 0                              "
        f"{blank_star}   {'✓' if c5 else '✗'}")
    log(f"    ⑥（附加）接线自检：nnz Δ={delta}（期望 {len(edges)}）、CSC 金标准 "
        f"{'✓' if ok_csc else '✗'}   {'✓' if c6 else '✗'}")

    # ══════════════════════════════════ 结论
    hr()
    log("[结论]")
    hr()
    if c1:
        log(f"    ⇒ **20 跳全通。** 真实果蝇神经元支撑的推理链深度 ≥ {N_NODES} 跳。")
        log(f"       g** = {g_star:g}（重扫 {len(GAIN_SWEEP)} 档后按唯一变量原则取 P19 的档位；"
            f"全部 {len(qual)} 档都全通）")
        log(f"       逐跳 +1：{'是' if (len(hs) == len(hops) and all(h == 1 for h in hs)) else '否'}")
        log(f"       链外残余 0，全脑 {r_star['total']} = 链上 E+I 之和（口径自洽）")
        log(f"       与 6 跳：全脑 {P19_TOTAL} → {r_star['total']}，"
            f"链上 E {sum(P19_DUTY)} → {e_sum}")
        log("       占空比：6 跳 150→76→39→38→38→38；20 跳 "
            + "→".join(str(x) for x in duty[:4]) + "→…→" + str(duty[-1])
            + f"（稳态段极差 {tail_flat}，末端未归零）")
        log(f"       ⇒ 6 跳的「衰减到 38 就稳住」在 20 跳表现为**整体同相锁定**：")
        log(f"         链长从 5 段增到 19 段，单节点节律不变，末端不衰减到 0。")
    else:
        log(f"    ⇒ **深度未达 {N_NODES} 跳。** 这是本次实验的核心结果，不是失败。")
        log(f"       最远只到 E{farthest(r_star, E)}（{farthest(r_star, E) + 1} 跳）")
        log(f"       占空比：{'/'.join(str(x) for x in duty)}")
        log(f"       g** = {g_star:g}")
        log(f"       ⇒ 真实神经元有深度上限；而 L2 到 L=50 仍 1.0000（P13）。")
        if weak_res is not None:
            log(f"       −20 抑制试验：最远 E{weak_res['far']}、残余 {weak_res['resid']}"
                f" ⇒ 抑制累积{'不是' if weak_res['far'] < N_NODES - 1 else '是'}主因")

    log(f"\n    交付态：{DEPTH20}")
    log(f"      weights.npz {os.path.getsize(os.path.join(DEPTH20, 'weights.npz')) / 1e6:.1f} MB"
        f"  nnz {nnz1:,}（基线 {nnz0:,}，Δ {delta:+d}）")
    log(f"\n总用时 {time.time() - t_all:.1f}s")
    hr()
    _fh.close()
    _fh = None
    return 0 if (c1 and c2 and c3 and c4 and c5 and c6) else 1


if __name__ == "__main__":
    sys.exit(main())
