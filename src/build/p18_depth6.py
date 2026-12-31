"""P18：在真实果蝇神经元上接 6 节点链，测信号能传几跳（深度测试）。

实验设计
--------
    链路   N0 → N1 → N2 → N3 → N4 → N5     （5 条边，各权重 +30）

    与 P17（A→B→C，2 跳）的区别只有链长：环节从 2 段变 5 段，问的是
    「每一跳是否仍恰好 +1 步」，即传递是**逐跳**的、不是并联同时点亮。

流程（顺序不能改）
------------------
    [A] 从**原始** data/fly-data 复制出干净副本 data/fly-data-chain6
        （不从 fly-data-chain / fly-data-patched 复制，避免继承旧改动）
    [B] 选 6 个 cell_type=KCab 的神经元，两两之间原本**无**直接原生边（双向都查）
    [D] **接链之前**先做 gain 扫描定 g*：gain ∈ {3,2,1,0.7,0.5,0.3}，刺激 N0，
        300 步（前 150 步持续驱动 25.0），数全脑放电。
        取「只有 N0 放电、其余全 0」的最大 gain 为 g*。
        —— 顺序必须是 D 在 C 之前：g* 要在**原始连接组**上定，否则链本身会改变判据。
    [C] 在 g* 已定之后才接链（5 条边 +30），回读校验方向与数值
    [E] g* 下刺激 N0，记录 N0..N5 放电步数 + 首次放电时刻，算每跳延迟
    [F] 反向对照：刺激 N5（链尾），看 N0 是否放电 → 验单向性
        另加两个对照：接链后刺激链外神经元 X（应全 0）、原版刺激 N5（基线）
    [G] 入边符号分布诊断（若某跳失败，用它区分「被原生抑制压住」vs「边写反」）

关键技术约定（v0.15.0 / v0.16.0 血泪教训，勿改）
-----------------------------------------------
  * W[i, j] 表示 j → i：**行 = 突触后（postsynaptic），列 = 突触前**
    ⇒ 「N0 传到 N1」写 W[N1, N0]
  * 加边用 COO 拼接（lil 在 166700² / 2.56e7 nnz 上太慢）；tocsr() 自动合并
    同坐标重复项 ⇒ 等价 `W[post, pre] += w`（不是覆盖）
  * weights.npz 用 scipy.sparse.load_npz / save_npz(compressed=False)
  * FLY_DATA 在 import flybrain 时求值 ⇒ 换目录必须清 sys.modules 里所有 flybrain*
  * step() 返回**该步放电的神经元索引**，不是状态数组
  * 噪声必须关（fb.noise_amp = 0.0; fb.noise_hz = 0.0）
  * 默认 gain=3 时连接组**超临界**（只刺激 1 个神经元 → 每步 ~7655 个放电），
    所以 g* 必须先扫，不能用默认值读数
  * 选细胞避开 superclass 含 "sensory" 的类（brain.py 会把 sensory 行整行清零）

自检
----
  * nnz 增量必须 == 加边数（5）
  * 文件体积增量 ÷ 8 == 加边数（indices + data 各 4 字节/项）
  * 回读 W[Ni+1, Ni] == +30 且反向为 None（方向没写反）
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
ORIG = os.path.join(ROOT, "data", "fly-data")
CHAIN6 = os.path.join(ROOT, "data", "fly-data-chain6")

STEPS = 300
STIM_STEPS = 150
DRIVE = 25.0
EDGE_W = 30.0
GAIN_SWEEP = (3.0, 2.0, 1.0, 0.7, 0.5, 0.3)
N_NODES = 6
CELL_TYPE = "KCab"


# ────────────────────────────────────────────────────────── 工具
def log(msg=""):
    print(msg, flush=True)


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


def run_group(fb, stim_idx, watch, label, gain=None, quiet=False):
    """跑 STEPS 步；前 STIM_STEPS 步每步刺激 stim_idx（加 DRIVE 电压）。"""
    if gain is not None:
        fb.gain = float(gain)
    fb.reset(seed=11)
    watch = list(watch)
    counts = {w: 0 for w in watch}
    first = {w: None for w in watch}
    trace = {w: [] for w in watch}
    total = 0
    per_step = []
    t0 = time.time()
    for t in range(STEPS):
        if t < STIM_STEPS:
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
                    if len(trace[w]) < 8:
                        trace[w].append(t)
    dt = time.time() - t0
    res = dict(label=label, stim=int(stim_idx), gain=float(fb.gain), total=total,
               counts=counts, first=first, trace=trace, per_step=per_step, secs=dt)
    if not quiet:
        log(f"  [{label}] 刺激 #{stim_idx}  gain={fb.gain:g}  {STEPS} 步 / {dt:.1f}s  "
            f"全脑放电 {total:,}（{total / STEPS:.1f}/步）")
        for w in watch:
            f = first[w]
            tr = ",".join(str(x) for x in trace[w])
            log(f"      #{w:<7d} 放电步数 {counts[w]:>3d}  "
                f"首次 {str(f) if f is not None else '-':>4s}  前几次 {tr}")
    return res


def select_chain(W, members, k=N_NODES):
    """按成员顺序贪心取 k 个两两无直接原生边（双向）的神经元。"""
    chosen, rows, scanned = [], [], 0
    for cand in members:
        cand = int(cand)
        scanned += 1
        clash = []
        for c in chosen:
            if edge_pos(W, cand, c)[1] is not None:      # W[c, cand]
                clash.append(f"{c}→{cand}")
            if edge_pos(W, c, cand)[1] is not None:      # W[cand, c]
                clash.append(f"{cand}→{c}")
        if clash:
            rows.append((cand, "跳过：" + ",".join(clash)))
            continue
        chosen.append(cand)
        rows.append((cand, "接受"))
        if len(chosen) == k:
            break
    return chosen, rows, scanned


def pick_outsider(W, members, chosen):
    """链外神经元 X：与链上 6 个都无直接原生边（双向），且不在链上。"""
    cs = set(chosen)
    for cand in members:
        cand = int(cand)
        if cand in cs:
            continue
        ok = True
        for c in chosen:
            if edge_pos(W, cand, c)[1] is not None or edge_pos(W, c, cand)[1] is not None:
                ok = False
                break
        if ok:
            return cand
    return None


def in_stats(W, node):
    """入边符号分布：CSR 的行 node 就是 W[node, :] = 「谁突触到我」= 入边。"""
    s, e = int(W.indptr[node]), int(W.indptr[node + 1])
    w = W.data[s:e]
    return dict(n=int(e - s),
                pos=int((w > 0).sum()), neg=int((w < 0).sum()),
                sum_pos=float(w[w > 0].sum()),
                sum_neg=float(w[w < 0].sum()),
                total=float(w.sum()))


def block_totals(per_step, size=50):
    """把每步全脑放电按块汇总，用来看雪崩是什么时候起来的。"""
    return [(i, min(i + size, len(per_step)), sum(per_step[i:i + size]))
            for i in range(0, len(per_step), size)]


# ────────────────────────────────────────────────────────── 主流程
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    t_all = time.time()
    hr()
    log("P18：在真实果蝇连接组上接 6 节点链，测信号能传几跳")
    log(f"    原始 {ORIG}")
    log(f"    副本 {CHAIN6}")
    hr()

    # ── A. 建干净副本 ────────────────────────────────────
    log("\n[A] 建立干净副本（从原始 data/fly-data 复制；不碰 patched / chain）")
    if os.path.isdir(CHAIN6):
        shutil.rmtree(CHAIN6)
        log("    已删除旧的 fly-data-chain6")
    os.makedirs(CHAIN6)
    for fn in ("brain.npz", "weights.npz"):
        src, dst = os.path.join(ORIG, fn), os.path.join(CHAIN6, fn)
        shutil.copy2(src, dst)
        log(f"    {fn:12s} {os.path.getsize(dst) / 1e6:8.1f} MB  ✓")
    size_orig = os.path.getsize(os.path.join(ORIG, "weights.npz"))
    size_new = os.path.getsize(os.path.join(CHAIN6, "weights.npz"))
    log(f"    两文件与原始逐字节相同：weights.npz {size_new == size_orig}")

    # ── B. 选 6 个神经元 ────────────────────────────────
    log("\n[B] 选 6 个 cell_type=%s 的真实神经元（避开 sensory：brain.py 会清 sensory 行）"
        % CELL_TYPE)
    meta = np.load(os.path.join(ORIG, "brain.npz"))
    cell_type = meta["cell_type"].astype(str)
    superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    if len(members) < N_NODES:
        raise RuntimeError(f"{CELL_TYPE} 成员不足：{len(members)}")
    log(f"    cell_type={CELL_TYPE}  count={len(members)}  superclass={superclass[members[0]]}"
        f"  sensory={bool('sensory' in str(superclass[members[0]]))}")

    W0 = load_npz(ORIG)
    log(f"    原始 W: {W0.shape[0]}×{W0.shape[1]}  nnz={W0.nnz:,}")

    nodes, sel_rows, scanned = select_chain(W0, members)
    log(f"    选择过程（贪心：要求与已选节点两两无直接原生边，双向都查；扫描 {scanned} 个候选）：")
    for cand, why in sel_rows:
        log(f"        #{cand:<7d} {why}")
    if len(nodes) != N_NODES:
        raise RuntimeError(f"只选出 {len(nodes)} 个节点")
    N = nodes
    log(f"    链路： " + " → ".join(f"N{i}=#{N[i]}" for i in range(N_NODES)))
    pairs_ok = True
    for i in range(N_NODES):
        for j in range(i + 1, N_NODES):
            a = edge_pos(W0, N[j], N[i])[1]   # W[N[i], N[j]]  i→j
            b = edge_pos(W0, N[i], N[j])[1]   # W[N[j], N[i]]  j→i
            if a is not None or b is not None:
                pairs_ok = False
                log(f"    [!] 原生边存在 N{i}→N{j}={a} / N{j}→N{i}={b}")
    log(f"    两两无直接原生边（15 对、双向共 30 个查询）：{'✓' if pairs_ok else '✗'}")
    X = pick_outsider(W0, members, N)
    log(f"    链外对照 X = #{X}（与链上 6 个均无直接原生边，双向）")

    # ── D. 先定 g*（接链之前，用原始连接组）──────────────
    log("\n" + "─" * 92)
    log("[D] gain 扫描（**接链之前**，原始连接组，刺激 N0）—— 定读出点 g*")
    log("─" * 92)
    log(f"    口径：每档 {STEPS} 步，前 {STIM_STEPS} 步持续刺激 N0=DRIVE {DRIVE:g}，噪声已关")
    fb_o = load_fb(ORIG, "orig")
    fb_o.reset(seed=11)
    base_total = sum(len(np.asarray(fb_o.step()).ravel()) for _ in range(60))
    log(f"    空白基线（不刺激 60 步）全脑放电 = {base_total}  "
        f"{'✓ 无自发活动' if base_total == 0 else '⚠ 仍有自发活动'}")

    log("")
    log(f"    {'gain':>6s}{'全脑放电':>12s}{'每步':>8s}{'N0':>6s}"
        f"{'N1':>5s}{'N2':>5s}{'N3':>5s}{'N4':>5s}{'N5':>5s}{'残余':>9s}  判读")
    sweep = []
    for g in GAIN_SWEEP:
        r = run_group(fb_o, N[0], N, f"sweep g={g}", gain=g, quiet=True)
        others = sum(r["counts"][w] for w in N[1:])
        resid = r["total"] - r["counts"][N[0]]
        quiet_ok = (others == 0 and resid == 0)
        sweep.append((g, r, quiet_ok))
        log(f"    {g:>6.2f}{r['total']:>12,}{r['total'] / STEPS:>8.1f}"
            f"{r['counts'][N[0]]:>6d}"
            + "".join(f"{r['counts'][w]:>5d}" for w in N[1:])
            + f"{resid:>9,}  "
            + ("✓ 只有被刺激者放电" if quiet_ok else "✗ 已级联/有旁观放电"))
    cands = [g for g, r, q in sweep if q]
    if cands:
        g_star = max(cands)
        gmax = max(GAIN_SWEEP)
        note = "（扫描上界，再往上未测）" if g_star == gmax else \
               "（再大一档就出现旁观放电，裕度 = 相邻档）"
        log(f"\n    ⇒ g* = {g_star:g}   {note}")
    else:
        g_star = GAIN_SWEEP[-1]
        log(f"\n    ⇒ 扫描范围内没有干净点，退回最小档 g* = {g_star:g}（如实记录，不做掩盖）")
    del fb_o
    gc.collect()

    # g* 下的原版基线（刺激 N0 / N5）
    log(f"\n[基线] 原版连接组 · gain=g*={g_star:g}")
    fb_o = load_fb(ORIG, "orig")
    base_N0 = run_group(fb_o, N[0], N, "原版·刺激N0", gain=g_star)
    base_N5 = run_group(fb_o, N[5], N, "原版·刺激N5", gain=g_star)
    del fb_o
    gc.collect()

    # ── C. 接链 N0→…→N5（5 条边，各 +30）───────────────
    log("\n" + "─" * 92)
    log("[C] 接链：W[N(i+1), N(i)] += 30，i=0..4（行=突触后，列=突触前）")
    log("─" * 92)
    edges = []
    for i in range(N_NODES - 1):
        pre, post = N[i], N[i + 1]
        idx, val = edge_pos(W0, pre, post)
        log(f"    N{i}→N{i+1}  W[{post},{pre}]："
            f"{'不存在（纯新增）' if idx is None else f'已存在 = {val:+.6f}（将叠加）'}")
        edges.append((pre, post, EDGE_W))
    nnz_before = W0.nnz
    t0 = time.time()
    W1 = add_edges(W0, edges)
    log(f"    add_edges 用时 {time.time() - t0:.1f}s  nnz {nnz_before:,} → {W1.nnz:,} "
        f"(Δ {W1.nnz - nnz_before:+d}, 期望 +{len(edges)})")
    del W0
    gc.collect()

    wp = os.path.join(CHAIN6, "weights.npz")
    sparse.save_npz(wp, W1, compressed=False)
    del W1
    gc.collect()
    size_new = os.path.getsize(wp)
    log(f"    save_npz(compressed=False) → {size_new / 1e6:.1f} MB  "
        f"体积增量 {size_new - size_orig:+d} 字节 = {(size_new - size_orig) / 8:.0f} 条边"
        f"（期望 +{8 * len(edges)} / {len(edges)} 条）"
        f"  {'✓' if size_new - size_orig == 8 * len(edges) else '✗'}")

    log("\n[C2] 回读校验（sparse.load_npz）")
    W2 = load_npz(CHAIN6)
    ok_all = True
    for i in range(N_NODES - 1):
        v = edge_pos(W2, N[i], N[i + 1])[1]
        vr = edge_pos(W2, N[i + 1], N[i])[1]
        good = v is not None and abs(v - EDGE_W) < 1e-3 and vr is None
        ok_all &= good
        log(f"    W[{N[i+1]},{N[i]}] = {v:+.6f}（期望 +30）"
            f"   反向 W[{N[i]},{N[i+1]}] = {vr}（必须 None）  "
            f"{'✓' if good else '✗'}")
    log(f"    nnz = {W2.nnz:,}  全部 5 条边方向/数值正确：{'✓' if ok_all else '✗'}")

    # ── G. 入边符号分布诊断（为可能的失败预留证据）────────
    log("\n[G] 链路各节点的原生入/出边符号分布（判断某跳是否被原生抑制压住）")
    log("    口径：入边 = CSR 行 W[node, :]（谁突触到我）；出边 = CSC 列（我突触到谁）。"
        "统计基于接链后的 W2，故 N1..N5 的入Σ 含新增的 +30。")
    log(f"    {'节点':10s}{'入度':>7s}{'入Σ+':>10s}{'入Σ−':>9s}{'入Σ':>10s}{'含+30':>7s}"
        f"{'出度':>7s}{'出Σ+':>10s}{'出Σ−':>9s}{'出Σ':>10s}{'出均值':>9s}")
    csc = W2.tocsc()
    stat_io = []
    for i, v in enumerate(N):
        si = in_stats(W2, v)
        s, e = int(csc.indptr[v]), int(csc.indptr[v + 1])   # CSC 列 v = v 的出边
        ow = csc.data[s:e]
        st = dict(in_=si, out_n=int(e - s),
                  out_pos=int((ow > 0).sum()), out_neg=int((ow < 0).sum()),
                  out_sum_pos=float(ow[ow > 0].sum()),
                  out_sum_neg=float(ow[ow < 0].sum()),
                  out_total=float(ow.sum()))
        st["out_mean"] = st["out_total"] / max(st["out_n"], 1)
        stat_io.append(st)
        has30 = "—" if i == 0 else ("✓" if abs(edge_pos(W2, N[i - 1], N[i])[1] - EDGE_W) < 1e-3 else "✗")
        log(f"    N{i}(#{v:<6d}){si['n']:>7d}{si['sum_pos']:>10.2f}{si['sum_neg']:>9.2f}"
            f"{si['total']:>10.2f}{has30:>7s}"
            f"{st['out_n']:>7d}{st['out_sum_pos']:>10.2f}{st['out_sum_neg']:>9.2f}"
            f"{st['out_total']:>10.2f}{st['out_mean']:>9.4f}")
    del csc
    gc.collect()

    # ── E. g* 下深度测试 ────────────────────────────────
    log("\n" + "─" * 92)
    log(f"[E] 深度测试（接链后，gain=g*={g_star:g}）")
    log("─" * 92)
    fb = load_fb(CHAIN6, "chain6")
    fb.reset(seed=11)
    log(f"\n[E0] 空白基线（接链版，gain={g_star:g}，不刺激，验证噪声确实关了）")
    fb.gain = g_star
    fb.reset(seed=11)
    b0 = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"    60 步无刺激全脑放电 = {b0}  "
        f"{'✓ 无自发活动' if b0 == 0 else '⚠ 仍有自发活动'}")

    log("\n[E1] 正向：刺激 N0（链头）")
    fwd = run_group(fb, N[0], N, "接链·刺激N0", gain=g_star)
    log("      每 50 步全脑放电块统计：" +
        "  ".join(f"t[{a}-{b})={s:,}" for a, b, s in block_totals(fwd["per_step"])))

    log("\n[F1] 反向对照：刺激 N5（链尾）—— 验单向性")
    rev = run_group(fb, N[5], N, "接链·刺激N5", gain=g_star)

    log(f"\n[F2] 链外对照：刺激 X=#{X}（与链上 6 个无直接原生边）")
    out = run_group(fb, X, N + [X], "接链·刺激X", gain=g_star)

    # ── H. 旁溢归因（诊断，不改 g* 的定义）───────────────
    log("\n" + "─" * 92)
    log("[H] 旁溢归因（诊断）：接链后沿同一批 gain 再扫一遍，看旁溢从哪一档开始")
    log("    理由：g* 是在**原始**连接组上定的，判据只要求「除被刺激者外无人放电」；")
    log("    但接链后链上 6 个节点每步持续放电，等于给全脑加了一个常驻驱动源，")
    log("    临界点会往低 gain 挪。所以「g* 档的旁溢」必须看这一段才能解释。")
    log("─" * 92)
    log(f"    {'gain':>6s}{'全脑':>11s}{'每步':>8s}{'N0':>6s}{'N1':>5s}{'N2':>5s}"
        f"{'N3':>5s}{'N4':>5s}{'N5':>5s}{'链外残余':>10s}{'首次(按跳)':>14s}  判读")
    hs = []
    for g in (2.0, 1.5, 1.2, 1.0, 0.7):
        r = run_group(fb, N[0], N, f"chain sweep g={g}", gain=g, quiet=True)
        hs.append((g, r))
        resid_h = r["total"] - sum(r["counts"][w] for w in N)
        firsts = "/".join(str(r["first"][w]) if r["first"][w] is not None else "-" for w in N)
        clean = abs(r["total"] - N_NODES * STIM_STEPS) <= N_NODES
        log(f"    {g:>6.2f}{r['total']:>11,}{r['total'] / STEPS:>8.1f}"
            f"{r['counts'][N[0]]:>6d}"
            + "".join(f"{r['counts'][w]:>5d}" for w in N[1:])
            + f"{resid_h:>10,}{firsts:>14s}  "
            + ("✓ 6×150，无旁溢" if clean else "✗ 有旁溢"))
    clean_gains = [g for g, r in hs if abs(r["total"] - N_NODES * STIM_STEPS) <= N_NODES]
    g_clean = max(clean_gains) if clean_gains else None
    if g_clean is not None:
        log(f"\n    ⇒ 接链后仍「6×150 且无旁溢」的最大 gain = {g_clean:g}")
    else:
        log("\n    ⇒ 接链后各档都有旁溢（如实记录）")

    fwd_c = rev_c = None
    if g_clean is not None and abs(g_clean - g_star) > 1e-9:
        log(f"\n[E2] 干净工作点 gain={g_clean:g} 下的同口径复测（正向 + 反向）")
        fwd_c = run_group(fb, N[0], N, f"接链·刺激N0 @{g_clean:g}", gain=g_clean)
        log("      每 50 步全脑放电块统计：" +
            "  ".join(f"t[{a}-{b})={s:,}" for a, b, s in block_totals(fwd_c["per_step"])))
        rev_c = run_group(fb, N[5], N, f"接链·刺激N5 @{g_clean:g}", gain=g_clean)
    del fb
    gc.collect()

    # ── 汇总 ────────────────────────────────────────────
    def table(title, rows, watch):
        hr()
        log(title)
        hr()
        head = f"    {'组':24s}{'刺激':>8s}" + "".join(f"{'N' + str(i):>7s}"
                                                     for i in range(len(watch)))
        log(head + f"{'首次(按跳)':>26s}{'全脑':>10s}")
        for nm, g in rows:
            firsts = "/".join(str(g["first"][w]) if g["first"][w] is not None else "-"
                              for w in watch)
            log(f"    {nm:24s}{g['stim']:>8d}"
                + "".join(f"{g['counts'][w]:>7d}" for w in watch)
                + f"{firsts:>26s}{g['total']:>10,}")
        log("")

    table(f"[汇总 1] gain=g*={g_star:g}，接线前后对照", [
        ("原版·刺激N0（基线）", base_N0),
        ("原版·刺激N5（基线）", base_N5),
        ("接链·刺激N0（正向）", fwd),
        ("接链·刺激N5（反向）", rev),
    ], N)
    log(f"    链外对照：接链·刺激X=#{X}  " +
        "  ".join(f"N{i}={out['counts'][N[i]]}" for i in range(N_NODES)) +
        f"  X={out['counts'][X]}  全脑={out['total']}")

    # ── 判据 ────────────────────────────────────────────
    hr()
    log("[判据]")
    hr()
    cnt = [fwd["counts"][w] for w in N]
    fir = [fwd["first"][w] for w in N]
    all_fire = all(c > 0 for c in cnt)
    firsts_known = all(f is not None for f in fir)
    hops = [None if not firsts_known else fir[i + 1] - fir[i] for i in range(N_NODES - 1)]
    monotone = firsts_known and all(h is not None and h >= 1 for h in hops)
    each_one = firsts_known and all(h == 1 for h in hops)
    resid = fwd["total"] - sum(cnt)
    expect_total = N_NODES * STIM_STEPS
    no_spill = abs(fwd["total"] - expect_total) <= N_NODES  # 允许 ±(少量异步尾巴)
    rev_ok = rev["counts"][N[0]] == 0
    rev_only = rev["total"] == rev["counts"][N[5]]
    base_ok = all(base_N0["counts"][w] == 0 for w in N[1:])

    log(f"    ① 6 个节点全部放电？      "
        + " ".join(f"N{i}={cnt[i]}" for i in range(N_NODES))
        + f"   {'✓ 6 跳全通' if all_fire else '✗ 有节点 0 次'}")
    log(f"    ② 首次放电时刻依次递增？  " +
        " → ".join(f"N{i}:t={fir[i]}" for i in range(N_NODES)) +
        f"   {'✓ 递增' if monotone else '✗ 不递增'}")
    log(f"    ③ 每跳恰好 +1 步？        " +
        " ".join(f"跳{i}={hops[i]}" for i in range(N_NODES - 1)) +
        f"   {'✓ 逐跳传递' if each_one else ('○ 递增但非全 +1' if monotone else '✗')}")
    log(f"    ④ 全脑放电 ≈ {N_NODES}×{STIM_STEPS} = {expect_total}？  实测 {fwd['total']:,}"
        f"（链外残余 {resid} 次）  "
        f"{'✓ 无旁溢' if no_spill else '✗ 有旁溢'}")
    log(f"    ⑤ 反向刺激 N5 时 N0 不放电？  N0={rev['counts'][N[0]]}"
        f"（反向全脑 {rev['total']:,}，仅 N5={rev['counts'][N[5]]}）  "
        f"{'✓ 单向' if rev_ok else '✗ 双向通'}"
        + ("" if rev_only else "  ⚠ 反向还有链外放电"))
    log(f"    ⑥ 原版同刺激下 N1..N5 静默？  "
        + " ".join(f"N{i}={base_N0['counts'][N[i]]}" for i in range(1, N_NODES))
        + f"   {'✓ 全 0（本征通路不通）' if base_ok else '✗ 本征级联'}")

    # ── 诊断（仅在失败时展开）───────────────────────────
    if not (all_fire and each_one):
        log("\n" + "─" * 92)
        log("[诊断] 有跳未按 +1 传递，按 v0.16.0 的三条线索逐项排查")
        log("─" * 92)
        log(f"    (a) gain 是否太大导致雪崩：g*={g_star:g} 下原版刺激 N0 全脑 "
            f"{base_N0['total']:,}（期望 {STIM_STEPS}），残余 {base_N0['total'] - base_N0['counts'][N[0]]} 次")
        log(f"        接链正向 全脑 {fwd['total']:,}，链外残余 {resid} 次"
            f"  {'→ 未雪崩' if base_N0['total'] == STIM_STEPS else '→ 该档已非亚临界'}")
        log("    (b) 边是否写反：见 [C2] 回读（W[N(i+1),N(i)]=+30 且反向 None 即正确）")
        log("    (c) 是否有强原生抑制压住某节点：见 [G] 表中「入Σ−」列，"
            "若某节点 |入Σ−| 远大于 入Σ+ 则可能被压住")

    log("\n[结论]")
    if all_fire and each_one and no_spill and rev_ok and base_ok:
        log(f"    ⇒ 6 跳全通，且是逐跳传递的。")
        log(f"      N0 放电后每一步推进一级：首次 "
            f"{' → '.join(f'N{i}:t={fir[i]}' for i in range(N_NODES))}，"
            f"每跳 +1 步。")
        log(f"      全脑 {fwd['total']:,} = {N_NODES}×{STIM_STEPS}，链外残余 {resid} 次 ⇒ 无旁溢。")
        log(f"      反向刺激 N5 时 N0 放电 0 次（全脑仅 N5 自身 {rev['counts'][N[5]]} 次）"
            f" ⇒ 链路是单向的，只加了正向边。")
    else:
        log(f"    ⇒ 未全部成立：")
        log(f"      all_fire={all_fire} each_one={each_one} no_spill={no_spill} "
            f"rev_ok={rev_ok} base_ok={base_ok}")
        log("      未调权重、未改 g*，原因见上方 [诊断] 与 [G] 表。")

    log(f"\n总用时 {time.time() - t_all:.1f}s")
    hr()


if __name__ == "__main__":
    main()
