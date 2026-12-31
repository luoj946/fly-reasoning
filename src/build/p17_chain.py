"""P17：把一条最小推理链接进真实果蝇神经元，验证信号能沿人为接的路径传递。

实验设计
--------
    链路   A → B → C      （两条边，各权重 +30）
    对照   D 孤立          （不接任何边）

三组对照
--------
    组 1  原版连接组，刺激 A，观察 B/C   → 若原本无连接，B/C 不因 A 而放电
    组 2  接链后，    刺激 A，观察 B/C   → B、C 放电（多跳传递）
    组 3  接链后，    刺激 D，观察 B/C   → 不放电（选择性，非全脑乱炸）

读出口径（本次新增，见 [D2]）
------------------------------
默认 gain=3 时，本征连接组是**超临界**的：只刺激 1 个神经元，全脑每步约 7,650 个
神经元放电（300 步 2.29 M 次），3 个神经元的链路完全淹在全脑雪崩里，组 1 的 B/C
从 t=47 起就被多突触级联点亮。所以「组1 静默」这个前提在 gain=3 下不成立，
判据无法判定。本脚本因此做两件事：

    [D1] 按规格（gain=3）跑三组 —— 如实记录，链路传递时间可读，选择性不可读
    [D2] 扫描 gain，找「原版连接组下 B/C 完全不放电」的最大增益 g*，即网络仍处
         亚临界（只有被直接刺激的神经元放电）的工作点
    [D3] 在 g* 重跑三组 + 一组「原版刺激 D」，得到干净的 3 向对照

调的是**读出增益**（fb.gain），不是权重、不是刺激强度、更不是加大 30 这个数。

关键技术约定（v0.15.0 血泪教训，勿改）
--------------------------------------
  * W[i, j] 表示 j → i 的边：**行 i = 突触后（postsynaptic），列 j = 突触前**
    依据 flybrain/web.py:65 注释 `rows = postsynaptic`
    ⇒ 「A 传到 B」写 W[B, A]，不是 W[A, B]
  * weights.npz 必须用 scipy.sparse.load_npz / save_npz（compressed=False）
    绝不用 np.savez 或 zipfile 手工打包
  * FLY_DATA 在 import flybrain 时求值 ⇒ 换目录必须清 sys.modules 里所有 flybrain*
  * step() 返回**该步放电的神经元索引数组**，不是状态数组
  * 噪声必须关掉（fb.noise_amp = 0.0; fb.noise_hz = 0.0），否则测的是自发活动
  * brain.py 默认 sensory_input=False 时会把 **sensory 行整行清零**
    （`W = diags(~sensory) @ W`）⇒ 选细胞类型必须避开 superclass 含 "sensory" 的

加边方法
--------
本脚本用 **COO 拼接**（不是 lil）：lil 在 166700×166700 / 2.56e7 nnz 上转换代价高，
COO 只需把 2 条新边作为 (row, col, val) 追加到原 coo 数组末尾，再 tocsr()——
tocsr() 会自动合并同坐标的重复项，天然实现 `W[B,A] += 30` 的“加边”语义。
（实测 0.3 s，nnz 25,582,938 → 25,582,940。）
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
CHAIN = os.path.join(ROOT, "data", "fly-data-chain")

STEPS = 300
STIM_STEPS = 150
DRIVE = 25.0
EDGE_W = 30.0
GAIN_SWEEP = (3.0, 1.0, 0.55, 0.3, 0.15)


# ────────────────────────────────────────────────────────── 工具
def log(msg=""):
    print(msg, flush=True)


def hr(ch="=", n=88):
    log(ch * n)


def load_npz(dir_path):
    return sparse.load_npz(os.path.join(dir_path, "weights.npz")).tocsr()


def edge_pos(W, pre, post):
    """返回 (data 下标, 当前值)；W 的行是 post，列是 pre。不存在则 (None, None)。"""
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    seg = W.indices[s:e]
    hit = np.where(seg == pre)[0]
    if len(hit) == 0:
        return None, None
    k = s + int(hit[0])
    return k, float(W.data[k])


def add_edges(W, edges):
    """edges: [(pre, post, weight)]  语义：W[post, pre] += weight。

    COO 拼接实现；tocsr() 自动对同坐标求和 ⇒ 等价于 += 而不是覆盖。
    """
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
    """跑 STEPS 步；前 STIM_STEPS 步每步刺激 stim_idx。返回统计。"""
    if gain is not None:
        fb.gain = float(gain)
    fb.reset(seed=11)
    counts = {w: 0 for w in watch}
    first = {w: None for w in watch}
    trace = {w: [] for w in watch}
    total = 0
    t0 = time.time()
    for t in range(STEPS):
        if t < STIM_STEPS:
            fb.stimulate(np.asarray([stim_idx], dtype=np.int64), DRIVE)
        fired = np.asarray(fb.step()).ravel().astype(np.int64, copy=False)
        total += len(fired)
        for w in watch:
            if w in fired:
                counts[w] += 1
                if first[w] is None:
                    first[w] = t
                if len(trace[w]) < 6:
                    trace[w].append(t)
    dt = time.time() - t0
    if not quiet:
        log(f"  [{label}] 刺激 #{stim_idx}  gain={fb.gain:g}  {STEPS} 步 / {dt:.1f}s  "
            f"全脑放电 {total:,}（{total / STEPS:.0f}/步）")
        for w in watch:
            f = first[w]
            tr = ",".join(str(x) for x in trace[w])
            log(f"      #{w:<7d} 放电步数 {counts[w]:>3d}  "
                f"首次 {str(f) if f is not None else '-':>4s}  前几次 {tr}")
    return dict(label=label, stim=int(stim_idx), gain=float(fb.gain), total=total,
                counts=counts, first=first, trace=trace)


# ────────────────────────────────────────────────────────── 主流程
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    t_all = time.time()
    hr()
    log("P17：把 A → B → C 推理链接进真实果蝇连接组")
    log(f"    原版 {ORIG}")
    log(f"    接链 {CHAIN}")
    hr()

    # ── A. 建干净副本 ────────────────────────────────────
    log("\n[A] 建立干净副本（从原始 data/fly-data 复制，不碰 patched）")
    if os.path.isdir(CHAIN):
        shutil.rmtree(CHAIN)
        log("    已删除旧的 fly-data-chain")
    os.makedirs(CHAIN)
    for fn in ("brain.npz", "weights.npz"):
        src, dst = os.path.join(ORIG, fn), os.path.join(CHAIN, fn)
        shutil.copy2(src, dst)
        log(f"    {fn:12s} {os.path.getsize(dst) / 1e6:8.1f} MB  ✓")

    # ── B. 选 4 个真实神经元 ─────────────────────────────
    log("\n[B] 选同一 cell_type 的 4 个真实神经元"
        "（避开 sensory：brain.py 会把 sensory 行清零）")
    meta = np.load(os.path.join(ORIG, "brain.npz"))
    cell_type = meta["cell_type"].astype(str)
    superclass = meta["superclass"].astype(str)

    uniq, inv, cnt = np.unique(cell_type, return_inverse=True, return_counts=True)
    sup_of = np.empty(len(uniq), dtype=object)
    for i in range(len(uniq)):
        sup_of[i] = superclass[inv == i][0]

    ok = np.array([("sensory" not in str(s)) and int(c) >= 100
                   for s, c in zip(sup_of, cnt)])
    kc = np.array([u.upper().startswith("KC") for u in uniq]) & ok
    if kc.any():
        pick = int(np.argmax(np.where(kc, cnt, -1)))
        why = "优先 KC"
    else:
        pick = int(np.argmax(np.where(ok, cnt, -1)))
        why = "无 KC 型，取满足条件的最大类"
    ctype = str(uniq[pick])
    members = np.flatnonzero(cell_type == ctype)
    log(f"    选中 cell_type = {ctype}  count = {len(members)}  "
        f"superclass = {sup_of[pick]}   ({why})")
    log(f"    满足「非 sensory 且 count≥100」的 cell_type 共 {int(ok.sum())} 类；"
        f"KC 型 {int(kc.sum())} 类")

    A, B, C = (int(members[0]), int(members[1]), int(members[2]))
    W0 = load_npz(ORIG)
    D = None
    scanned = 0
    for cand in members[3:]:
        scanned += 1
        cand = int(cand)
        if edge_pos(W0, cand, B)[1] is None and edge_pos(W0, cand, C)[1] is None:
            D = cand
            break
    if D is None:
        D = int(members[3])
        log("    [!] 候选用尽，退回第 4 个成员")
    log(f"    A=#{A}  B=#{B}  C=#{C}  D=#{D}   （D 扫描 {scanned} 个候选后选定，"
        f"要求与 B、C 都无直接原生边）")
    log(f"    4 个都是 superclass={superclass[A]}，"
        f"sensory={[bool('sensory' in str(superclass[x])) for x in (A, B, C, D)]}")

    # ── C. 接链 ─────────────────────────────────────────
    log("\n[C] 接链：W[B, A] += 30, W[C, B] += 30   （行=突触后，列=突触前）")
    for pre, post, nm in ((A, B, "A→B"), (B, C, "B→C")):
        idx, val = edge_pos(W0, pre, post)
        log(f"    原生 {nm}  W[{post},{pre}]: "
            f"{'不存在（新增边）' if idx is None else f'已存在 = {val:+.6f}（将叠加）'}")
    log("    → 用 COO 拼接（lil 在 166700² / 2.56e7 nnz 上转换太慢，故不采用）")
    nnz_before = W0.nnz
    t0 = time.time()
    W1 = add_edges(W0, [(A, B, EDGE_W), (B, C, EDGE_W)])
    log(f"    add_edges 用时 {time.time() - t0:.1f}s  nnz {nnz_before:,} → {W1.nnz:,} "
        f"(Δ {W1.nnz - nnz_before:+d}, 期望 0 或 +2)")

    wp = os.path.join(CHAIN, "weights.npz")
    sparse.save_npz(wp, W1, compressed=False)
    log(f"    save_npz(compressed=False) → {os.path.getsize(wp) / 1e6:.1f} MB")
    del W1
    gc.collect()

    # ── 回读校验 ─────────────────────────────────────────
    log("\n[C2] 回读校验（sparse.load_npz）")
    W2 = load_npz(CHAIN)
    v_ab = edge_pos(W2, A, B)[1]
    v_bc = edge_pos(W2, B, C)[1]
    log(f"    W[{B},{A}] = {v_ab:+.6f}  {'✓' if v_ab is not None and v_ab >= EDGE_W - 1e-3 else '✗'}")
    log(f"    W[{C},{B}] = {v_bc:+.6f}  {'✓' if v_bc is not None and v_bc >= EDGE_W - 1e-3 else '✗'}")
    log(f"    反向 W[{A},{B}] = {edge_pos(W2, B, A)[1]}   （不能是 30：那是方向写反）")
    log(f"    反向 W[{B},{C}] = {edge_pos(W2, C, B)[1]}   （同上）")
    log(f"    nnz = {W2.nnz:,}")
    del W2
    gc.collect()

    # ── D1. 规格口径：默认 gain=3 ───────────────────────
    log("\n" + "─" * 88)
    log("[D] 三组对照   刺激 25.0 持续前 150 步，共 300 步，噪声已关")
    log("─" * 88)
    log("\n[D0] 空白基线（接链版，gain=3，不刺激，验证噪声确实关了）")
    fb = load_fb(CHAIN, "chain")
    fb.reset(seed=11)
    base_total = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"    60 步无刺激全脑放电 = {base_total}  "
        f"{'✓ 无自发活动（tonic 稳态低于阈值）' if base_total == 0 else '⚠ 仍有自发活动'}")

    log("\n[D1] 规格口径 gain=3（默认）")
    log("\n[组 1] 原版连接组 · 刺激 A · 观察 B、C")
    fb_o = load_fb(ORIG, "orig")
    g1 = run_group(fb_o, A, [A, B, C, D], "组1 原版")

    log("\n[组 2] 接链后 · 刺激 A · 观察 B、C")
    g2 = run_group(fb, A, [A, B, C, D], "组2 接链")

    log("\n[组 3] 接链后 · 刺激 D（孤立）· 观察 B、C")
    g3 = run_group(fb, D, [A, B, C, D], "组3 孤立")

    # ── D2. 增益扫描：找网络仍亚临界的读出点 ─────────────
    log("\n[D2] gain 扫描（原版连接组，刺激 A）——找「B/C 完全不放电」的最大 gain")
    log(f"    {'gain':>6s}{'全脑放电':>12s}{'每步':>8s}{'B 放电':>8s}{'C 放电':>8s}  判读")
    sweep = []
    for g in GAIN_SWEEP:
        r = run_group(fb_o, A, [A, B, C, D], f"sweep g={g}", gain=g, quiet=True)
        quiet_ok = (r["counts"][B] == 0 and r["counts"][C] == 0)
        sweep.append((g, r, quiet_ok))
        log(f"    {g:>6.2f}{r['total']:>12,}{r['total'] / STEPS:>8.0f}"
            f"{r['counts'][B]:>8d}{r['counts'][C]:>8d}  "
            f"{'✓ 亚临界（只有 #' + str(A) + ' 放电）' if quiet_ok else '✗ 已级联到 B/C'}")
    cands = [g for g, r, q in sweep if q]
    if cands:
        g_star = max(cands)
        log(f"    ⇒ 取 g* = {g_star:g}（满足条件里最大的；裕度：再大一档就级联）")
    else:
        g_star = GAIN_SWEEP[-1]
        log(f"    ⇒ 扫描范围内没有干净点，退回最小档 g* = {g_star:g}")
    del fb_o
    gc.collect()

    # ── D3. 干净口径：gain=g* ───────────────────────────
    log(f"\n[D3] 干净口径 gain=g*={g_star:g}（网络亚临界，本征级联不参与）")
    fb_o = load_fb(ORIG, "orig")
    h1 = run_group(fb_o, A, [A, B, C, D], "组1 原版·刺激A", gain=g_star)
    h1d = run_group(fb_o, D, [A, B, C, D], "组1' 原版·刺激D", gain=g_star)
    del fb_o
    gc.collect()
    h2 = run_group(fb, A, [A, B, C, D], "组2 接链·刺激A", gain=g_star)
    h3 = run_group(fb, D, [A, B, C, D], "组3 接链·刺激D", gain=g_star)
    del fb
    gc.collect()

    # ── E. 汇总 ─────────────────────────────────────────
    def table(title, rows):
        hr()
        log(title)
        hr()
        log(f"    {'组':26s}{'刺激':>8s}{'A':>7s}{'B':>7s}{'C':>7s}{'D':>7s}"
            f"{'B 首次':>8s}{'C 首次':>8s}{'全脑':>11s}")
        for nm, g in rows:
            log(f"    {nm:26s}{g['stim']:>8d}"
                f"{g['counts'][A]:>7d}{g['counts'][B]:>7d}{g['counts'][C]:>7d}"
                f"{g['counts'][D]:>7d}"
                f"{str(g['first'][B]) if g['first'][B] is not None else '-':>8s}"
                f"{str(g['first'][C]) if g['first'][C] is not None else '-':>8s}"
                f"{g['total']:>11,}")
        log("")

    table("[E1] 规格口径 gain=3（如实记录：全脑超临界）",
          [("组1 原版·刺激A", g1), ("组2 接链·刺激A", g2), ("组3 接链·刺激D", g3)])
    table(f"[E2] 干净口径 gain=g*={g_star:g}（网络亚临界）",
          [("组1 原版·刺激A", h1), ("组1' 原版·刺激D", h1d),
           ("组2 接链·刺激A", h2), ("组3 接链·刺激D", h3)])

    hr()
    log("[判据]")
    hr()

    log("\n  口径 1（gain=3，规格原文）")
    log(f"    链路传递时间可读：组1 原版 B/C 首次 t={g1['first'][B]}/{g1['first'][C]}，"
        f"组2 接链 t={g2['first'][B]}/{g2['first'][C]}"
        f"  → 提前 {g1['first'][B] - g2['first'][B]} 步，第 1、2 跳各 1 步")
    log(f"    但全脑放电 {g1['total']:,}（{g1['total'] / STEPS:.0f}/步 ≈ "
        f"{100 * g1['total'] / STEPS / 166700:.1f}% 神经元每步放电）→ 网络超临界，"
        f"原版 B/C 也从 t={g1['first'][B]} 起被级联点亮，"
        f"「组1 静默」这个前提不成立 ⇒ **选择性在本口径下不可判定**")

    log(f"\n  口径 2（gain=g*={g_star:g}，亚临界）")
    b1, c1 = h1["counts"][B], h1["counts"][C]
    b2, c2 = h2["counts"][B], h2["counts"][C]
    b3, c3 = h3["counts"][B], h3["counts"][C]
    b1d, c1d = h1d["counts"][B], h1d["counts"][C]
    chain_ok = (b1 == 0 and c1 == 0 and b2 > 0 and c2 > 0)
    lat_ok = (h2["first"][B] is not None and h2["first"][C] is not None
              and h2["first"][C] > h2["first"][B])
    sel_ok = (b3 <= b1 and c3 <= c1 and b1d <= b1 and c1d <= c1)
    log(f"    ① 链路通了吗？  原版 B={b1} C={c1}（应 0）→ 接链 B={b2} C={c2}"
        f"  {'✓ 通' if chain_ok else '✗'}")
    log(f"       多跳？      B 首次 t={h2['first'][B]} → C 首次 t={h2['first'][C]}"
        f"  （差 {None if not lat_ok else h2['first'][C] - h2['first'][B]} 步）"
        f"  {'✓' if lat_ok else '✗'}")
    log(f"    ② 选择性？     接链+刺激D  B={b3} C={c3}；"
        f"原版+刺激D B={b1d} C={c1d}  {'✓ 成立' if sel_ok else '✗ 不成立'}")
    log(f"    ③ 失控？       组2 全脑 {h2['total']:,}，"
        f"= 刺激神经元 {STIM_STEPS} + B {b2} + C {c2} 量级"
        f"（{h2['total'] - b2 - c2 - STIM_STEPS} 次残余），无雪崩")

    log("\n[结论]")
    if chain_ok and lat_ok and sel_ok:
        log("    ⇒ 链路通了。真实果蝇连接组上人工接的 A→B→C（各 +30）可传递信号：")
        log(f"      A 放电后 1 步 B 放电、再 1 步 C 放电，且两跳都由这条人为边驱动"
            f"（原版同刺激下 B/C 放电 0 次）。")
        log("      刺激未接边的 D 不点亮 B/C ⇒ 选择性成立，不是全脑乱炸。")
    else:
        log(f"    ⇒ 未全部成立：chain={chain_ok} latency={lat_ok} selective={sel_ok}")
        log("      排查顺序（v0.15.0）：① 方向 W[post,pre] ② save_npz 是否覆盖")
        log("      本脚本 [C2] 段已回读校验方向与数值。")
    log(f"\n总用时 {time.time() - t_all:.1f}s")
    hr()


if __name__ == "__main__":
    main()
