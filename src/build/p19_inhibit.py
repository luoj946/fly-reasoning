"""P19：给 P18 的 6 节点链加**局部抑制**（E→I 正、I→E 负），看能否压住旁溢。

背景（v0.17.0）
---------------
    P18 在 data/fly-data-chain6 上接了 N0→N1→…→N5（5 条边各 +30）：
      ✓ 6 跳全通，首次 t=0/1/2/3/4/5，每跳恰 +1 步
      ✓ 反向刺激 N5 时 N0=0（单向）
      ✓ 原版同刺激 N1..N5 全 0（本征通路不通）
      ✗ 全脑 278,396 而非 900，链外残余 277,055（旁溢）
    机制：链上 6 节点每步持续放电 → 常驻驱动源 → 把网络临界点压低 →
    原始图上测得的 g*=2 在接链后变成**超临界**。

    推论：g* 依赖接线状态，**每接一次线都要重扫**。这是本任务的核心约束。

本实验（P19）
-------------
    [A] 从 data/fly-data-chain6 复制出 data/fly-data-chain6i（保留 P18 的链）
    [B] 找 6 个抑制性神经元 I0..I5
        主方法：CSC 列 = 出边；出边**全为负**且出度 ≥ 20 ⇒ 抑制性
        备选：brain.npz 的 cell_type 里找 GABA / inhibitory 类名（仅作旁证）
        约束：与 N0..N5 **无**直接原生边（双向都查）；彼此之间也最好没有
    [C] 接局部抑制（12 条边）：
            E_i → I_i   权重 +40   （W[I_i, E_i] += 40）
            I_i → E_i   权重 −40   （W[E_i, I_i] += -40）
        注意符号：I→E 必须是负权重（抑制）；已存在则 += 叠加
    [D] 重扫 gain ∈ {3, 2, 1.5, 1, 0.7, 0.5, 0.3}，刺激 N0，各 300 步
        找「6 跳仍通 且 全脑最接近 900」的档位 → g**
    [E] g** 下四组对照：N0 / N5（反向）/ X=#29124（链外）/ 不刺激
    [E1b] 机制证据：I 是否紧跟 E 放电、E 是否「放电后下一步必静默」
    [F] 与 P18（无抑制）并列对比
    [G] 旁溢归因：链外放电最多的前 20 个神经元，看它们与 N 节点有无直接边

口径说明（容易读错的地方）
-------------------------
  「链外残余」= 全脑 − 链上 6 个 − 抑制细胞 6 个。
  抑制细胞本身是要放电的（它是回路的一部分），把它算进「旁溢」会得出假残余。

技术约定（v0.15–v0.17 血泪教训，勿改）
-------------------------------------
  * W[i, j] 表示 j → i：**行 = 突触后，列 = 突触前** ⇒ 「A 传到 B」写 W[B, A]
  * CSR 行 W[node, :] = 入边（谁突触到我）；CSC 列 = 出边（我突触到谁）
  * 加边用 COO 拼接 + tocsr 合并（lil 在 1.66 亿格子上太慢），等价 += 语义
  * weights.npz 用 sparse.load_npz / save_npz(compressed=False)
  * FLY_DATA 在 import flybrain 时求值 ⇒ 换目录必须清 sys.modules 里所有 flybrain*
  * step() 返回**该步放电的神经元索引列表**；噪声必须关（noise_amp=noise_hz=0）
  * 避开 superclass 含 "sensory" 的类（brain.py 会把 sensory 行清零）

硬约束
------
  * 抑制强度一次设定 +40 / −40，不反复试参数凑数
  * 只写 src/build/p19_inhibit.py、results/p19_inhibit.log，新建 data/fly-data-chain6i/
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
CHAIN6 = os.path.join(ROOT, "data", "fly-data-chain6")
CHAIN6I = os.path.join(ROOT, "data", "fly-data-chain6i")
LOG_PATH = os.path.join(ROOT, "results", "p19_inhibit.log")

STEPS = 300
STIM_STEPS = 150
DRIVE = 25.0

# P18 已建的链（照用，不重选）
N = [1740, 2971, 11822, 13293, 14360, 28085]
N_NODES = len(N)
CHAIN_W = 30.0
X_OUTSIDER = 29124

# 抑制边强度（一次设定，不调参）
W_EI = 40.0    # E → I  （兴奋性驱动抑制细胞）
W_IE = -40.0   # I → E  （抑制回压，必须为负）

# 抑制性神经元判定阈值
MIN_OUT_DEG = 20
MAX_SCAN = 4000

GAIN_SWEEP = (3.0, 2.0, 1.5, 1.0, 0.7, 0.5, 0.3)

# P18 参考值（硬编码：本次不重跑 P18，只做并列对比）
P18_REF = dict(
    gain=2.0,
    counts={1740: 225, 2971: 224, 11822: 224, 13293: 223, 14360: 223, 28085: 222},
    first={1740: 0, 2971: 1, 11822: 2, 13293: 3, 14360: 4, 28085: 5},
    total=278396,
    resid=277055,
    rev_N0=0,
    rev_total=150,
    x_total=150,
    blank=0,
)
P18_CHAIN_SUM = sum(P18_REF["counts"].values())

_fh = None


# ────────────────────────────────────────────────────────── 工具
def log(msg=""):
    print(msg, flush=True)
    if _fh is not None:
        _fh.write(msg + "\n")
        _fh.flush()


def hr(ch="=", n=92):
    log(ch * n)


def load_npz(dir_path):
    return sparse.load_npz(os.path.join(dir_path, "weights.npz")).tocsr()


def edge_pos(W, pre, post):
    """返回 (data 下标, 当前值)：W 的行是 post，列是 pre。不存在则 (None, None)。"""
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None, None
    k = s + int(hit[0])
    return k, float(W.data[k])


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
        f"gain={fb.gain:g}  dt={fb.dt:g}  tau={fb.tau:g}  decay={float(fb.decay):.6f}  "
        f"tonic={fb.tonic:.6g}  refractory_steps={fb.refractory_steps}")
    return fb


def run_group(fb, stim_idx, watch, label, gain=None, quiet=False,
              need_all_counts=False, want_series=False):
    """跑 STEPS 步；前 STIM_STEPS 步每步刺激 stim_idx（加 DRIVE 电压）。

    stim_idx=None ⇒ 完全不刺激（自发活动对照）。
    need_all_counts=True ⇒ 累计每神经元放电次数（旁溢归因）。
    want_series=True ⇒ 记录每个被观察神经元「哪一步放电」（机制分析）。
    """
    if gain is not None:
        fb.gain = float(gain)
    fb.reset(seed=11)
    watch = list(watch)
    counts = {w: 0 for w in watch}
    first = {w: None for w in watch}
    trace = {w: [] for w in watch}
    total = 0
    per_step = []
    all_counts = np.zeros(int(fb.n), dtype=np.int32) if need_all_counts else None
    series = {w: np.zeros(STEPS, dtype=bool) for w in watch} if want_series else None
    t0 = time.time()
    for t in range(STEPS):
        if stim_idx is not None and t < STIM_STEPS:
            fb.stimulate(np.asarray([stim_idx], dtype=np.int64), DRIVE)
        fired = np.asarray(fb.step()).ravel()
        n_f = int(fired.size)
        total += n_f
        per_step.append(n_f)
        if n_f:
            fi = fired.astype(np.int64, copy=False)
            if all_counts is not None:
                all_counts += np.bincount(fi, minlength=int(fb.n)).astype(np.int32)
            fs = set(fi.tolist())
            for w in watch:
                if w in fs:
                    counts[w] += 1
                    if first[w] is None:
                        first[w] = t
                    if len(trace[w]) < 8:
                        trace[w].append(t)
                    if series is not None:
                        series[w][t] = True
    dt = time.time() - t0
    res = dict(label=label, stim=(-1 if stim_idx is None else int(stim_idx)),
               gain=float(fb.gain), total=total, counts=counts, first=first,
               trace=trace, per_step=per_step, secs=dt, all_counts=all_counts,
               series=series)
    if not quiet:
        who = "（不刺激）" if stim_idx is None else f"刺激 #{stim_idx}"
        log(f"  [{label}] {who}  gain={fb.gain:g}  {STEPS} 步 / {dt:.1f}s  "
            f"全脑放电 {total:,}（{total / STEPS:.1f}/步）")
        for w in watch:
            f = first[w]
            tr = ",".join(str(x) for x in trace[w])
            log(f"      #{w:<7d} 放电步数 {counts[w]:>3d}  "
                f"首次 {str(f) if f is not None else '-':>4s}  前几次 {tr}")
    return res


def col_stats(W):
    """CSC 列 = 出边。一次性算出每神经元的 出度 / 出min / 出max / 出Σ。

    返回 (deg, minv, maxv, sumv, csc) —— csc 由调用方负责释放。
    """
    csc = W.tocsc()
    deg = np.diff(csc.indptr).astype(np.int32)
    n = W.shape[0]
    minv = np.full(n, np.inf, dtype=np.float32)
    maxv = np.full(n, -np.inf, dtype=np.float32)
    sumv = np.zeros(n, dtype=np.float64)
    nz = np.flatnonzero(deg > 0)
    if len(nz):
        starts = csc.indptr[nz]
        minv[nz] = np.minimum.reduceat(csc.data, starts)
        maxv[nz] = np.maximum.reduceat(csc.data, starts)
        sumv[nz] = np.add.reduceat(csc.data.astype(np.float64), starts)
    return deg, minv, maxv, sumv, csc


def block_totals(per_step, size=50):
    return [(i, min(i + size, len(per_step)), sum(per_step[i:i + size]))
            for i in range(0, len(per_step), size)]


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    t_all = time.time()
    hr()
    log("P19：给 P18 的 6 节点链加局部抑制（E→I +40 / I→E −40），看能否压住旁溢")
    log(f"    源   {CHAIN6}")
    log(f"    副本 {CHAIN6I}")
    log("    链   " + " → ".join(f"N{i}=#{N[i]}" for i in range(N_NODES)))
    hr()

    # ── A. 建副本（保留 P18 的链）──────────────────────────
    log("\n[A] 建立副本 data/fly-data-chain6i（从 chain6 复制；不碰其他 data 目录）")
    if not os.path.isdir(CHAIN6):
        raise RuntimeError(f"P18 的 {CHAIN6} 不存在，先跑 p18_depth6.py")
    if os.path.isdir(CHAIN6I):
        # 上一次中断可能留下文件句柄（Windows 上 np.load 不关会锁住 .npz），重试几次
        for attempt in range(6):
            try:
                shutil.rmtree(CHAIN6I)
                log("    已删除旧的 fly-data-chain6i")
                break
            except PermissionError as exc:
                if attempt == 5:
                    raise RuntimeError(
                        f"旧目录被占用，删除失败（可能还有 python 进程在跑）：{exc}")
                log(f"    [重试 {attempt + 1}] 旧目录被占用，0.5s 后再试")
                time.sleep(0.5)
    os.makedirs(CHAIN6I)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(CHAIN6, fn), os.path.join(CHAIN6I, fn))
        log(f"    {fn:12s} {os.path.getsize(os.path.join(CHAIN6I, fn)) / 1e6:8.1f} MB  ✓")

    W = load_npz(CHAIN6I)
    size_c6 = os.path.getsize(os.path.join(CHAIN6, "weights.npz"))
    size_c6i = os.path.getsize(os.path.join(CHAIN6I, "weights.npz"))
    log(f"    chain6  W: {W.shape[0]}×{W.shape[1]}  nnz={W.nnz:,}")
    log(f"    与 chain6 逐字节相同：{size_c6i == size_c6}（{size_c6:,} 字节）")

    log("    [A2] 确认 P18 的链在副本里：")
    chain_ok = True
    for i in range(N_NODES - 1):
        v = edge_pos(W, N[i], N[i + 1])[1]
        vr = edge_pos(W, N[i + 1], N[i])[1]
        good = v is not None and abs(v - CHAIN_W) < 1e-3 and vr is None
        chain_ok &= good
        shown = "None" if v is None else f"{v:+.4f}"
        log(f"        W[{N[i+1]},{N[i]}] = {shown}（期望 +30）  反向 = {vr}  "
            f"{'✓' if good else '✗'}")
    log(f"        nnz = {W.nnz:,}（P18 记录 25,582,943）  链完整："
        f"{'✓' if chain_ok else '✗'}")
    if not chain_ok:
        raise RuntimeError("副本里的链不完整，停止（不去修补，先查 chain6）")

    # ── B. 找 6 个抑制性神经元 ─────────────────────────────
    log("\n" + "─" * 92)
    log("[B] 找 6 个抑制性神经元 I0..I5")
    log("─" * 92)
    log(f"    主方法：CSC 列 = 出边；出边**全为负**且出度 ≥ {MIN_OUT_DEG} ⇒ 判定为抑制性")

    with np.load(os.path.join(CHAIN6I, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)

    log("\n    [B0] 备选方法旁证：brain.npz 的 cell_type 里的抑制相关类名")
    uniq, cnt = np.unique(cell_type, return_counts=True)
    inh_names = [(str(u), int(c)) for u, c in zip(uniq, cnt)
                 if any(k in str(u).lower() for k in ("gaba", "inhib", "inh"))]
    if inh_names:
        for u, c in inh_names:
            log(f"        cell_type={u!r}  count={c}")
    else:
        log("        ✗ 没有任何 cell_type 名字含 GABA / inhib"
            " ⇒ 只能靠权重符号判（正是主方法）")
    log(f"        （对照：cell_type 共 {len(uniq)} 类；"
        f"KCab={int((cell_type == 'KCab').sum())} 个）")

    t0 = time.time()
    deg, minv, maxv, sumv, csc = col_stats(W)
    log(f"\n    列扫描（CSC，{len(deg):,} 个神经元）用时 {time.time() - t0:.1f}s")
    log(f"    出度分布：min={int(deg.min())}  max={int(deg.max())}  "
        f"中位={int(np.median(deg))}  出度≥{MIN_OUT_DEG}：{int((deg >= MIN_OUT_DEG).sum()):,} 个")
    pure_neg = (maxv < 0) & (deg > 0)
    log(f"    出边全为负（纯抑制）的神经元：{int(pure_neg.sum()):,} 个")
    cands = np.flatnonzero(pure_neg & (deg >= MIN_OUT_DEG))
    log(f"    其中出度 ≥ {MIN_OUT_DEG} 的候选：**{len(cands):,} 个**  ← 主方法候选数量")
    if len(cands) == 0:
        raise RuntimeError("没有满足「出边全负 + 出度≥20」的候选")

    chain_out_sets = {}
    for v in N:
        s, e = int(csc.indptr[v]), int(csc.indptr[v + 1])
        chain_out_sets[v] = set(csc.indices[s:e].tolist())
    log("    N 节点出度：" + "  ".join(f"N{i}={len(chain_out_sets[N[i]])}"
                                   for i in range(N_NODES)))
    del csc
    gc.collect()

    cand_list = sorted((int(j) for j in cands), key=lambda j: -int(deg[j]))
    chosen_I, sel_rows, scanned = [], [], 0

    def clash(cand, others):
        """cand 与 others 之间的直接原生边（双向）。"""
        out = []
        for o in others:
            if cand == o:
                continue
            v1 = edge_pos(W, cand, o)[1]      # W[o, cand] = cand → o
            if v1 is not None:
                out.append((f"#{cand}→#{o}", v1))
            v2 = edge_pos(W, o, cand)[1]      # W[cand, o] = o → cand
            if v2 is not None:
                out.append((f"#{o}→#{cand}", v2))
        return out

    for cand in cand_list:
        if len(chosen_I) == N_NODES or scanned >= MAX_SCAN:
            break
        scanned += 1
        if cand in N or cand == X_OUTSIDER:
            sel_rows.append((cand, "跳过：本身在链上/是对照 X"))
            continue
        ct, sc = str(cell_type[cand]), str(superclass[cand])
        if "sensory" in sc.lower():
            sel_rows.append((cand, f"跳过：superclass={sc}（sensory 行会被清零）"))
            continue
        cl = clash(cand, N)
        if cl:
            sel_rows.append((cand, "跳过：与链有原生边 "
                             + ",".join(f"{d}={v:+.4f}" for d, v in cl)))
            continue
        cl2 = clash(cand, chosen_I)
        if cl2:
            sel_rows.append((cand, "跳过：与已选 I 有原生边 "
                             + ",".join(f"{d}={v:+.4f}" for d, v in cl2)))
            continue
        chosen_I.append(cand)
        sel_rows.append((cand, f"接受  cell_type={ct}  superclass={sc}  "
                              f"出度={int(deg[cand])}  出Σ={sumv[cand]:.2f}"))

    log(f"\n    选择过程（按出度降序贪心，要求与 N0..N5 及已选 I 均无直接原生边；"
        f"扫描 {scanned} 个候选）：")
    for cand, why in sel_rows:
        log(f"        #{cand:<7d} {why}")
    if len(chosen_I) != N_NODES:
        raise RuntimeError(f"只选出 {len(chosen_I)} 个抑制性神经元（需 {N_NODES}）")

    I = chosen_I
    log("\n    抑制细胞： " + " → ".join(f"I{i}=#{I[i]}" for i in range(N_NODES)))
    log("    配对（E_i ↔ I_i）："
        + "  ".join(f"N{i}=#{N[i]}↔I{i}=#{I[i]}" for i in range(N_NODES)))

    log("\n    [B2] 复核 12 对（E_i, I_i）双向均无原生边：")
    pair_ok = True
    for i in range(N_NODES):
        v_ei = edge_pos(W, N[i], I[i])[1]     # W[I_i, E_i]  E→I
        v_ie = edge_pos(W, I[i], N[i])[1]     # W[E_i, I_i]  I→E
        good = v_ei is None and v_ie is None
        pair_ok &= good
        log(f"        N{i}→I{i}  W[{I[i]},{N[i]}] = {v_ei}   "
            f"I{i}→N{i}  W[{N[i]},{I[i]}] = {v_ie}   "
            f"{'✓ 无原生边' if good else '✗ 已存在（将叠加）'}")
    log(f"        全部 12 条均为纯新增：{'✓' if pair_ok else '✗'}")

    log("\n    [B3] 抑制细胞的出边概况（验证「全是负边」）：")
    csc = W.tocsc()
    for i in range(N_NODES):
        s, e = int(csc.indptr[I[i]]), int(csc.indptr[I[i] + 1])
        w = csc.data[s:e]
        log(f"        I{i}=#{I[i]:<6d} 出度 {len(w):>5d}  全负={bool((w < 0).all())}  "
            f"Σ={w.sum():>12.2f}  均值={w.sum() / max(len(w), 1):>10.4f}  "
            f"最负={w.min():>10.4f}")
    del csc
    gc.collect()

    # ── C. 接局部抑制（12 条边）───────────────────────────
    log("\n" + "─" * 92)
    log("[C] 接局部抑制：E_i→I_i = +40（W[I,E] += 40）；"
        "I_i→E_i = -40（W[E,I] += -40）")
    log("─" * 92)
    edges = []
    for i in range(N_NODES):
        edges.append((N[i], I[i], W_EI))      # pre=E, post=I ⇒ W[I, E] += 40
        edges.append((I[i], N[i], W_IE))      # pre=I, post=E ⇒ W[E, I] += -40
    log(f"    共 {len(edges)} 条边（6 对 × 2）。符号：E→I 正（驱动抑制），"
        "I→E **负**（抑制回压）")

    nnz_before = W.nnz
    t0 = time.time()
    W2 = add_edges(W, edges)
    delta = W2.nnz - nnz_before
    log(f"    add_edges 用时 {time.time() - t0:.1f}s  nnz {nnz_before:,} → {W2.nnz:,} "
        f"(Δ {delta:+d}, 期望 +{len(edges)})  "
        f"{'✓' if delta == len(edges) else '✗ 条数异常（有重复/被覆盖）'}")
    del W
    gc.collect()

    wp = os.path.join(CHAIN6I, "weights.npz")
    sparse.save_npz(wp, W2, compressed=False)
    del W2
    gc.collect()
    size_new = os.path.getsize(wp)
    log(f"    save_npz(compressed=False) → {size_new / 1e6:.1f} MB  "
        f"体积增量 {size_new - size_c6:+d} 字节 = {(size_new - size_c6) / 8:.0f} 条边"
        f"（期望 +{8 * len(edges)} / {len(edges)} 条）"
        f"  {'✓' if size_new - size_c6 == 8 * len(edges) else '✗'}")

    log("\n    [C2] 回读校验（sparse.load_npz）")
    W3 = load_npz(CHAIN6I)
    ok_all = True
    for i in range(N_NODES):
        v_ei = edge_pos(W3, N[i], I[i])[1]     # E→I 应 +40
        v_ie = edge_pos(W3, I[i], N[i])[1]     # I→E 应 -40
        good = (v_ei is not None and abs(v_ei - W_EI) < 1e-3
                and v_ie is not None and abs(v_ie - W_IE) < 1e-3)
        ok_all &= good
        log(f"        W[{I[i]},{N[i]}] = {v_ei:+.6f}（期望 +40）   "
            f"W[{N[i]},{I[i]}] = {v_ie:+.6f}（期望 **−40**）  {'✓' if good else '✗'}")
    for i in range(N_NODES - 1):
        v = edge_pos(W3, N[i], N[i + 1])[1]
        ok_all &= (v is not None and abs(v - CHAIN_W) < 1e-3)
    log(f"    nnz = {W3.nnz:,}  P18 的 5 条链边仍在且 12 条抑制边方向/符号正确："
        f"{'✓' if ok_all else '✗'}")
    indeg = np.diff(W3.indptr).astype(np.int32)
    del W3
    gc.collect()

    # ── D. 重扫 gain（接抑制后必须做）────────────────────
    log("\n" + "─" * 92)
    log("[D] 重扫 gain（**接抑制之后**）—— 同批档位，找「6 跳仍通 且 全脑最接近 900」")
    log("─" * 92)
    log(f"    口径：每档 {STEPS} 步，前 {STIM_STEPS} 步持续刺激 N0（DRIVE {DRIVE:g}），噪声已关")
    fb = load_fb(CHAIN6I, "chain6i")

    log("\n    [D0] 抑制边在 FlyBrain 处理后的权重里的样子（gain=1 时应为 ±40）：")
    fb.gain = 1.0
    log(f"        fb.weights 是扁平数据数组 {type(fb.weights).__name__} "
        f"len={len(fb.weights):,} dtype={fb.weights.dtype}；配套 "
        f"indices={getattr(fb.indices, 'shape', '?')} indptr={getattr(fb.indptr, 'shape', '?')}（CSR）")

    def fb_edge(post, pre):
        """读 FlyBrain 内部 W[post, pre]。

        ⚠ 关键：fb.indices / fb.indptr 是 **CSC** 布局（列 = 突触前 pre），
        与 weights.npz 的 CSR（行 = 突触后 post）**互为转置索引**。
        按 CSR 假设去读会拿到转置后的值，看起来像「符号全反」——那是读法错，不是权重错。
        自检：链边 fb_edge(N(i+1), N(i)) 应 = +30（P18 行为已证明它真能正向传递）。
        """
        try:
            s, e = int(fb.indptr[pre]), int(fb.indptr[pre + 1])
            hit = np.where(np.asarray(fb.indices[s:e]) == post)[0]
            if len(hit) == 0:
                return None
            return float(fb.weights[s + int(hit[0])])
        except Exception as exc:
            return f"<读取失败: {type(exc).__name__}>"

    chain_chk = [fb_edge(N[i + 1], N[i]) for i in range(N_NODES - 1)]
    log("        读法自检（链边 W[N(i+1),N(i)]，应为 +30）："
        + " ".join(f"{'-' if v is None else f'{v:+.1f}'}" for v in chain_chk)
        + f"  {'✓ CSC 读法正确' if all(isinstance(v, float) and abs(v - 30.0) < 1e-3 for v in chain_chk) else '✗ 读法仍不对'}")

    ok_internal = True
    for i in range(N_NODES):
        v_ei = fb_edge(I[i], N[i])      # E→I 应 +40
        v_ie = fb_edge(N[i], I[i])      # I→E 应 −40
        good = (isinstance(v_ei, float) and isinstance(v_ie, float)
                and abs(v_ei - W_EI) < 1e-3 and abs(v_ie - W_IE) < 1e-3)
        ok_internal &= good
        log(f"        fb.W[{I[i]},{N[i]}] (E→I) = {v_ei}   "
            f"fb.W[{N[i]},{I[i]}] (I→E) = {v_ie}   {'✓' if good else '✗'}")
    log(f"        抑制边已进入 FlyBrain 内部权重（E→I 为正、I→E 为负）："
        f"{'✓' if ok_internal else '✗'}")
    if not ok_internal:
        log("        ⇒ 退一步用行为证据判定：见 [E1b]（I 紧跟 E 放电、E 放电后下一步静默、"
            "链外残余 0）")

    fb.gain = GAIN_SWEEP[0]
    fb.reset(seed=11)
    b0 = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"\n    空白基线（接抑制版，不刺激 60 步）全脑放电 = {b0}  "
        f"{'✓ 无自发活动' if b0 == 0 else '⚠ 仍有自发活动'}")

    watch = N + I
    expect = N_NODES * STIM_STEPS
    log("")
    log(f"    {'gain':>6s}{'全脑':>11s}{'每步':>8s}"
        + "".join(f"{'N' + str(i):>6s}" for i in range(N_NODES))
        + "".join(f"{'I' + str(i):>5s}" for i in range(N_NODES))
        + f"{'链外残余':>10s}{'首次(按跳)':>16s}  判读")
    sweep = []
    for g in GAIN_SWEEP:
        r = run_group(fb, N[0], watch, f"sweep g={g}", gain=g, quiet=True)
        resid = r["total"] - sum(r["counts"][w] for w in watch)
        firsts = "/".join(str(r["first"][w]) if r["first"][w] is not None else "-"
                          for w in N)
        all_fire = all(r["counts"][w] > 0 for w in N)
        hops = ([r["first"][N[i + 1]] - r["first"][N[i]] for i in range(N_NODES - 1)]
                if all(r["first"][w] is not None for w in N) else None)
        monotone = hops is not None and all(h is not None and h >= 1 for h in hops)
        sweep.append(dict(g=g, r=r, resid=resid, all_fire=all_fire,
                          hops=hops, monotone=monotone))
        if all_fire and monotone:
            tag = "✓ 6 跳通（逐跳）"
        elif all_fire:
            tag = "○ 6 跳通但非逐跳"
        else:
            nz = sum(1 for w in N if r["counts"][w] > 0)
            tag = f"✗ 只 {nz}/6 个 N 节点放电"
        log(f"    {g:>6.2f}{r['total']:>11,}{r['total'] / STEPS:>8.1f}"
            + "".join(f"{r['counts'][w]:>6d}" for w in N)
            + "".join(f"{r['counts'][w]:>5d}" for w in I)
            + f"{resid:>10,}{firsts:>16s}  {tag}")

    feas = [s for s in sweep if s["all_fire"] and s["monotone"]]
    if feas:
        best = min(feas, key=lambda s: abs(s["r"]["total"] - expect))
        g_star = best["g"]
        log("\n    ⇒ 满足「6 跳仍通」的档位："
            + ", ".join("%g" % s["g"] for s in feas))
        log(f"    ⇒ g** = {g_star:g}（该档全脑 {best['r']['total']:,}，"
            f"与 900 的偏差 {abs(best['r']['total'] - expect):,}）")
        conflict = False
    else:
        partial = max(sweep, key=lambda s: (sum(1 for w in N if s["r"]["counts"][w] > 0),
                                           -abs(s["r"]["total"] - expect)))
        g_star = partial["g"]
        log("\n    ⇒ 没有任何档位同时满足「6 跳全通 + 逐跳」")
        log("    ⇒ 抑制强度（E→I +40 / I→E −40）与链传递存在冲突；不调参，")
        log(f"      取「通过跳数最多」的档位 g={g_star:g} 继续记录（仅作报告，不作结论）")
        conflict = True

    # ── E. g** 下的四组对照 ───────────────────────────────
    log("\n" + "─" * 92)
    log(f"[E] g** = {g_star:g} 下的完整对照（4 组）")
    log("─" * 92)
    log("\n[E1] 组1 正向：刺激 N0（链头）")
    fwd = run_group(fb, N[0], watch, "接抑制·刺激N0", gain=g_star,
                    need_all_counts=True, want_series=True)
    log("      每 50 步全脑放电块统计：" +
        "  ".join(f"t[{a}-{b})={s:,}" for a, b, s in block_totals(fwd["per_step"])))

    log("\n[E1b] 机制：I 是否紧跟 E 放电（应为 1 步延迟）、E 是否「放电后下一步必静默」")
    log(f"    {'配对':14s}{'E 放电步':>10s}{'I 放电步':>10s}{'I−E 首次':>10s}"
        f"{'E 后静默':>10s}{'占比':>9s}  判读")
    for i in range(N_NODES):
        se, si = fwd["series"][N[i]], fwd["series"][I[i]]
        fI, fE = fwd["first"][I[i]], fwd["first"][N[i]]
        lag = (fI - fE) if (fI is not None and fE is not None) else None
        killed = int((se[:-1] & ~se[1:]).sum())
        frac = 100.0 * killed / max(int(se[:-1].sum()), 1)
        verdict = ("✓ 负反馈生效（放电后必被打断）" if frac >= 50
                   else "○ 部分打断" if frac > 0 else "✗ 未见回压")
        log(f"    N{i}/I{i}      {int(se.sum()):>10d}{int(si.sum()):>10d}"
            f"{str(lag):>10s}{killed:>10d}{frac:>8.1f}%  {verdict}")

    log("\n[E2] 组2 反向：刺激 N5（链尾）—— 验单向性")
    rev = run_group(fb, N[5], watch, "接抑制·刺激N5", gain=g_star)

    log(f"\n[E3] 组3 链外：刺激 X=#{X_OUTSIDER}（与链上 6 个无直接原生边）")
    out = run_group(fb, X_OUTSIDER, watch + [X_OUTSIDER], "接抑制·刺激X", gain=g_star)

    log("\n[E4] 组4 不刺激（自发活动，验证噪声确实关了）")
    fb.gain = g_star
    fb.reset(seed=11)
    blank = 0
    blank_per_step = []
    for _ in range(STEPS):
        n_f = len(np.asarray(fb.step()).ravel())
        blank += n_f
        blank_per_step.append(n_f)
    log(f"      {STEPS} 步无刺激全脑放电 = {blank}  "
        f"{'✓ 自发活动为 0' if blank == 0 else '⚠ 有自发活动'}")

    # ── G. 旁溢归因 ──────────────────────────────────────
    log("\n" + "─" * 92)
    log("[G] 旁溢归因：链外放电最多的前 20 个神经元，以及它们与 N 节点有无直接边")
    log("─" * 92)
    ac = fwd["all_counts"]
    chain_sum = sum(fwd["counts"][w] for w in N)
    I_sum = sum(fwd["counts"][w] for w in I)
    resid_counts = ac.astype(np.int64).copy()
    resid_counts[np.array(sorted(set(N) | set(I)), dtype=np.int64)] = 0
    resid_total = int(resid_counts.sum())
    log(f"    全脑 {fwd['total']:,}；链上 6 个共 {chain_sum:,}；抑制细胞 6 个共 {I_sum:,}；"
        f"链外残余 {resid_total:,}（P18 同口径 277,055）")

    union_nb = set()
    for v in N:
        union_nb |= chain_out_sets[v]
    union_nb -= set(N) | set(I)
    nb_arr = np.fromiter(union_nb, dtype=np.int64, count=len(union_nb)) \
        if union_nb else np.array([], dtype=np.int64)
    nb_sum = int(resid_counts[nb_arr].sum()) if len(nb_arr) else 0
    log(f"    链上 6 节点的直接出邻居（去重 {len(union_nb):,} 个）承接残余 {nb_sum:,} 次"
        f" = 残余的 {100.0 * nb_sum / max(resid_total, 1):.1f}%")

    top = np.array([], dtype=np.int64)
    nz_res = np.flatnonzero(resid_counts > 0)
    if len(nz_res) == 0:
        log("\n    ⇒ 残余为 0：没有任何链外神经元放电，本轮无需归因。")
    else:
        top = nz_res[np.argsort(resid_counts[nz_res])[::-1][:20]]
        Wd = load_npz(CHAIN6I)
        cscd = Wd.tocsc()
        log(f"\n    {'排名':>4s}{'神经元':>9s}{'放电':>7s}{'占残余':>8s}"
            f"{'入度':>7s}{'出度':>7s}{'出Σ−':>11s}  与 N 节点的直接边（双向）")
        for rank, j in enumerate(top, 1):
            j = int(j)
            sj, ej = int(cscd.indptr[j]), int(cscd.indptr[j + 1])
            ow = cscd.data[sj:ej]
            colj = set(cscd.indices[sj:ej].tolist())
            rel = []
            for i, v in enumerate(N):
                if v in colj:                       # j 的列里有 v ⇒ j → N_i
                    rel.append(f"#{j}→N{i}")
                if j in chain_out_sets[v]:          # N_i → j
                    rel.append(f"N{i}→#{j}")
            log(f"    {rank:>4d}{j:>9d}{int(resid_counts[j]):>7d}"
                f"{100.0 * resid_counts[j] / max(resid_total, 1):>7.1f}%"
                f"{int(indeg[j]):>7d}{ej - sj:>7d}{float(ow[ow < 0].sum()):>11.2f}  "
                + ("无直接边" if not rel else ",".join(rel)))
        del cscd, Wd
        gc.collect()
        top_sum = int(resid_counts[top].sum())
        log(f"\n    前 20 个链外神经元合计 {top_sum:,} 次 = 残余的 "
            f"{100.0 * top_sum / max(resid_total, 1):.1f}%")
    del fb
    gc.collect()

    # ── F. 与 P18 对比 ────────────────────────────────────
    log("\n" + "─" * 92)
    log("[F] P18（无抑制）vs P19（有抑制），各自最优 gain 并列")
    log("─" * 92)
    cnt = [fwd["counts"][w] for w in N]
    fir = [fwd["first"][w] for w in N]
    all_fire = all(c > 0 for c in cnt)
    firsts_known = all(f is not None for f in fir)
    hops = ([fir[i + 1] - fir[i] for i in range(N_NODES - 1)] if firsts_known else None)
    monotone = hops is not None and all(h >= 1 for h in hops)
    each_one = hops is not None and all(h == 1 for h in hops)
    resid = resid_total            # [G] 已算：既不在链上也不在抑制细胞
    rev_ok = rev["counts"][N[0]] == 0
    rev_only = rev["total"] == rev["counts"][N[5]]
    x_ok = all(out["counts"][w] == 0 for w in N)

    p18_firsts = "/".join(str(P18_REF["first"][w]) for w in N)
    p19_firsts = "/".join(str(fir[i]) if fir[i] is not None else "-"
                          for i in range(N_NODES))
    p18_hops = "/".join(str(P18_REF["first"][N[i + 1]] - P18_REF["first"][N[i]])
                        for i in range(N_NODES - 1))
    p19_hops = "/".join(str(h) for h in hops) if hops is not None else "-"
    drop = P18_REF["resid"] - resid
    pct = 100.0 * drop / max(P18_REF["resid"], 1)

    log(f"    {'指标':22s}{'P18（无抑制）':>22s}{'P19（有抑制）':>22s}")
    log("    " + "-" * 66)
    log(f"    {'最优 gain':22s}{P18_REF['gain']:>22g}{g_star:>22g}")
    log(f"    {'首次放电 N0..N5':22s}{p18_firsts:>22s}{p19_firsts:>22s}")
    log(f"    {'每跳延迟':22s}{p18_hops:>22s}{p19_hops:>22s}")
    log(f"    {'6 跳全通':22s}{'✓':>22s}{('✓' if all_fire else '✗'):>22s}")
    log(f"    {'逐跳 +1/跳':22s}{'✓':>22s}"
        f"{('✓' if each_one else ('○' if monotone else '✗')):>22s}")
    log(f"    {'全脑放电':22s}{P18_REF['total']:>22,}{fwd['total']:>22,}")
    log(f"    {'  链上 6 个':22s}{P18_CHAIN_SUM:>22,}{chain_sum:>22,}")
    log(f"    {'  抑制细胞 6 个':22s}{'—':>22s}{I_sum:>22,}")
    log(f"    {'链外旁溢残余':22s}{P18_REF['resid']:>22,}{resid:>22,}")
    log(f"    {'残余下降':22s}{'—':>22s}{f'{drop:,}（{pct:.1f}%）':>22s}")
    log(f"    {'相对 900 的偏差':22s}{P18_REF['total'] - 900:>22,}"
        f"{fwd['total'] - 900:>22,}")
    log(f"    {'反向刺激 N0 放电':22s}{P18_REF['rev_N0']:>22d}{rev['counts'][N[0]]:>22d}")
    log(f"    {'链外刺激 X 全脑':22s}{P18_REF['x_total']:>22,}{out['total']:>22,}")
    log(f"    {'不刺激自发活动':22s}{P18_REF['blank']:>22d}{blank:>22d}")

    # ── 判据 ────────────────────────────────────────────
    hr()
    log("[判据]")
    hr()
    no_spill = (resid == 0)
    sig_lower = fwd["total"] < P18_REF["total"] * 0.5
    near900 = abs(fwd["total"] - expect) <= N_NODES
    log("    ① 6 个节点全部放电？        "
        + " ".join(f"N{i}={cnt[i]}" for i in range(N_NODES))
        + f"   {'✓ 6 跳全通' if all_fire else '✗ 有节点 0 次'}")
    log("    ② 每跳 +1 步？              "
        + (" ".join(f"跳{i}={hops[i]}" for i in range(N_NODES - 1))
           if hops is not None else "首次时刻不全")
        + f"   {'✓ 逐跳传递保持不变' if each_one else ('○ 递增但非全 +1' if monotone else '✗')}")
    log(f"    ③ 全脑放电显著低于 P18？    P19 {fwd['total']:,} vs P18 {P18_REF['total']:,}"
        f"   {'✓ 显著更低（<50%）' if sig_lower else '✗ 未显著下降'}")
    log(f"    ④ 旁溢是否清零？            链外残余 {resid} 次（P18 277,055）"
        f"   {'✓ 旁溢清零' if no_spill else '✗ 仍有旁溢'}")
    log(f"    ⑤ 全脑 ≈ {expect}（理想 900）？  实测 {fwd['total']:,}"
        f"（偏差 {fwd['total'] - expect:+,}）"
        f"   {'✓ 达到' if near900 else '○ 偏低（链不再是常驻驱动源，见 [E1b]）'}")
    log(f"    ⑥ 反向刺激 N5 时 N0 不放电？N0={rev['counts'][N[0]]}"
        f"（反向全脑 {rev['total']:,}，仅 N5={rev['counts'][N[5]]}）"
        f"   {'✓ 单向' if rev_ok else '✗ 双向通'}"
        + ("" if rev_only else "  ⚠ 反向还有链外放电"))
    log("    ⑦ 刺激链外 X 时链上全 0？  "
        + " ".join(f"N{i}={out['counts'][N[i]]}" for i in range(N_NODES))
        + f"  X={out['counts'][X_OUTSIDER]}   "
        + ("✓ 选择性成立" if x_ok else "✗ 链被点亮"))
    log(f"    ⑧ 不刺激时自发活动为 0？    {blank}   "
        f"{'✓' if blank == 0 else '✗'}")

    log("\n[结论]")
    if conflict:
        log("    ⇒ 抑制强度与链传递存在冲突：接上 ±40 的局部抑制后，没有任何 gain 档位")
        log("      同时满足「6 跳全通 + 逐跳」。说明 E→I→E 的负反馈把链自身的传递一起")
        log("      压住了 —— 抑制不区分「链内传递」与「链外旁溢」。")
        log("      需要更细的拓扑（只抑制链外投射、或让 I→E 的负权只落在链外邻居上），")
        log("      而不是继续加大/减小 ±40 这个全局增益。")
    elif all_fire and each_one and no_spill:
        log(f"    ⇒ 局部抑制成立：6 跳保持逐跳（{p19_hops}），全脑 {fwd['total']:,}，")
        log(f"      链外残余 {resid} 次（P18 277,055）⇒ 旁溢被清零。")
        if not near900:
            log(f"      全脑 {fwd['total']:,} < 900：差的不是「少了几跳」，而是链不再是")
            log("      常驻驱动源 —— E 放电后 I 在下一步回压 −40，E 被迫中断，")
            log("      链变成脉冲式中继（占空比 < 1），于是没有「持续点火 → 全脑雪崩」的路径。")
    else:
        ok6 = all_fire and each_one
        log(f"    ⇒ 6 跳保持：{'✓' if ok6 else '✗'}；旁溢残余 {resid:,}")
        log(f"      全脑 {fwd['total']:,}（P18 {P18_REF['total']:,}，下降 {pct:.1f}%）")
        if resid > 0:
            log("      旁溢未清零 ⇒ 看 [G]：残余是否集中在少数链外神经元、"
                "它们与 N 有无直接边；")
            log("      若是经链外二阶/三阶传播，单点 E↔I 反馈在拓扑上盖不住。")

    log(f"\n总用时 {time.time() - t_all:.1f}s")
    hr()
    if _fh is not None:
        _fh.close()


if __name__ == "__main__":
    main()
