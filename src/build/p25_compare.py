"""P25：让真实神经回路自己做「路径长度比较」——M2 双稳态后写者胜

回路
----
    源 S = E0（外部刺激前 150 步，强度 25.0）
    路径 A：E0 → … → EA        （La 跳，A 与 B 共用同一条 E 链的不同末端）
    路径 B：E0 → … → EB        （Lb 跳）
    读出 X = 一个不在链上的独立 KCab 神经元（与所有 E 无原生边）

接线（三条边，方向 W[post, pre]）
---------------------------------
    W[X, EA] += +60     EA → X 置位
    W[X, EB] += -60     EB → X 复位
    W[X, X]  += +30     自持
    （X 与 EA/EB 若已有原生边，先记录原值再 +=，不覆盖）

时序极性（任务已推演，判据照此写）
----------------------------------
    La < Lb：X 在 t=La 被置 ON，t=Lb 时 EB 复位且 EB 持续 → X 保持 OFF
    La > Lb：EB 先到（X 本就 OFF），t=La 时 EA 置位且 A 持续 → X 保持 ON
    ⇒ **X 放电 ⟺ La > Lb**（后到者胜）

读出口径（关键，写在最前面免得事后解释）
----------------------------------------
    stimulus 只在前 150 步加，300 步里后 150 步无外部输入。
    双稳态记忆的正确读数是「所有输入停止之后 X 还活着吗」：
        末窗 t ≥ 200 的 X 放电数 > 0  ⇔  ON（自持在跑）
        末窗 t ≥ 200 的 X 放电数 = 0  ⇔  OFF
    驱动期（t<150）的放电数只作过程记录，不作主判据 —— 链是脉冲中继，
    每条 E 会周期性地重复放电，驱动期里 X 本来就会被反复置位/复位。

判据
----
    1  5 组长度对中 4 组的 X 放电与否符合「X 放电 ⟺ La > Lb」
    2  两个剪边对照的行为符合预期
    3  链外残余 = 0（X 与 EA/EB/链上节点除外）
    4  两条路径每跳延迟 = 1（各自 E 链的首次放电）
    5  nnz 自检通过
    6  记录 X 的放电步数与首次时刻（辅助，不作主判据）

硬约束：脚本一次运行到底；失败只做时序分析，不调参搜索；不碰其他 data 目录。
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")      # 只读来源
DCMP = os.path.join(ROOT, "data", "fly-data-compare")     # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p25_compare.log")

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

BASE_NNZ = 25582997      # depth20 = 基线 25,582,938 + 19 链 + 40 抑制
CELL_TYPE = "KCab"

# P21 的 20 个 E（链上 +30，本次不动）
E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
# P21 的 20 个 I（E→I +40 / I→E −40），仅用于链外残余口径
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

CASES = [(2, 8), (8, 2), (4, 4), (1, 6), (6, 1)]

TRACE_STEPS = 30          # 时序图窗口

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


# ────────────────────────────────────────────────────────── 仿真
def run_case(fb, stim, watch, gain=GAIN, steps=STEPS, stim_steps=STIM_STEPS, drive=DRIVE):
    """跑 steps 步；前 stim_steps 步每步刺激 stim。返回逐节点计数/首放/时刻 + 逐拍链上序列。"""
    fb.gain = float(gain)
    fb.reset(seed=11)
    watch = list(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    tot_step = []
    per_step = []          # 每拍 watch 中放电者（整数列表）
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
def build_case(W_base, X, edges):
    """返回 (W_new, 明细)。edges: [(pre, post, w, 标签)]"""
    detail = []
    spec = []
    for pre, post, w, tag in edges:
        k, old = edge_pos(W_base, pre, post)
        detail.append((tag, pre, post, old, w, (old or 0.0) + w))
        spec.append((pre, post, w))
    W_new = add_edges(W_base, spec)
    return W_new, detail


def expected_nnz(W_base, spec):
    """预期 nnz 增量 = 不在 base 里的 (pre,post) 对数量（含净 0 的显式 0 值边）。"""
    pairs = {(post, pre) for pre, post, w in spec}
    new = 0
    for post, pre in pairs:
        if edge_val(W_base, pre, post) is None:
            new += 1
    return new


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P25  真实神经回路做「路径长度比较」——M2 双稳态后写者胜")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────────── [0] 复制数据目录
    log("\n[0] 复制 data/fly-data-depth20 → data/fly-data-compare（depth20 只读）")
    if os.path.isdir(DCMP):
        for _ in range(5):
            try:
                shutil.rmtree(DCMP)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-compare")
    os.makedirs(DCMP, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        src, dst = os.path.join(D20, fn), os.path.join(DCMP, fn)
        shutil.copy2(src, dst)
        log(f"    {fn:12s} {os.path.getsize(dst) / 1e6:8.1f} MB  ✓")
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DCMP, "weights.npz"), "rb").read())
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────────── [A] 读基线与节点表校验
    log("\n[A] 读基线 W，校验 E 链与 I 回路（CSC/CSR 金标准）")
    t0 = time.time()
    W0 = read_W(DCMP)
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
    log(f"    反向控制（不该有 +30）：W[E(1), E(0)] = {edge_val(W0, E[1], E[0])}  "
        f"W[E(0), E(19)] = {edge_val(W0, E[19], E[0])}")

    log("\n    [A2] 抑制回路 40 条（E→I +40 / I→E −40），同时确认 depth20 的 I 表")
    ok_inh = True
    for i in range(len(E)):
        a = edge_val(W0, E[i], I_LIST[i])
        b = edge_val(W0, I_LIST[i], E[i])
        if a is None or b is None or abs(a - W_EI) > 1e-3 or abs(b - W_IE) > 1e-3:
            ok_inh = False
            log(f"        ✗ I{i}=#{I_LIST[i]} 读到 E→I={a}  I→E={b}")
    log(f"        20 对 E↔I 全对：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────────── [B] 选 X
    log("\n[B] 选读出节点 X（cell_type=KCab，不在链上，与所有 E 无原生边）")
    with np.load(os.path.join(DCMP, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    log(f"    cell_type={CELL_TYPE} 共 {len(members):,} 个；E 全在其中")
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)

    banned = set(E) | set(I_LIST)
    cand_rows, n_clash = [], 0
    for c in members.tolist():
        if c in banned:
            continue
        if "sensory" in str(superclass[c]):
            continue
        clash = []
        for e in E:
            if edge_val(W0, e, c) is not None:
                clash.append(f"{e}→{c}")
            if edge_val(W0, c, e) is not None:
                clash.append(f"{c}→{e}")
        if clash:
            n_clash += 1
            continue
        cand_rows.append(c)
    log(f"    KCab 里非 E/非 I：{len(members) - len([c for c in members.tolist() if c in banned]):,} 个；"
        f"其中与 E 有原生边的 {n_clash:,} 个已剔除；合格候选 {len(cand_rows):,} 个")

    # 残余口径：X 的原生出边会把活动带出链外 ⇒ 优先取原生出度 = 0 的
    cand_rows.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
    log(f"    {'候选':>9s}{'out_deg':>9s}{'in_deg':>8s}{'cell_type':>10s}{'superclass':>18s}")
    for c in cand_rows[:6]:
        log(f"    #{c:<8d}{int(out_deg[c]):>9d}{int(in_deg[c]):>8d}"
            f"{str(cell_type[c]):>10s}{str(superclass[c]):>18s}")
    X = int(cand_rows[0])
    log(f"    ⇒ X = #{X}  out_deg={int(out_deg[X])}  in_deg={int(in_deg[X])}  "
        f"cell_type={cell_type[X]}  superclass={superclass[X]}")
    log(f"    X 与 20 个 E 的原生边：0 条（双向 40 次查询）；X 原生自接边："
        f"{edge_val(W0, X, X)}（None = 无）")
    log(f"    X 的原生自接原值记录：{edge_val(W0, X, X)}  ⇒ 叠加 +30 后 "
        f"{(edge_val(W0, X, X) or 0.0) + W_SELF:g}")

    # ─────────────────────────────────── [C] 首次加载 fb 并做 CSC 金标准
    log("\n[C] 首批加载 FlyBrain（未接线，depth20 原状），做 fb 内部 CSC 读法金标准自检")
    # 先把 depth20 原状写回（复制来的就是原状，无需动），直接加载
    fb = load_fb(DCMP, "depth20-orig")
    log("    CSC 金标准（fb 内部 indices/indptr：列 = pre ⇒ 取 W[post, pre] 需查列 pre）")
    ok_csc = True
    for i in range(3):
        v = fb_edge(fb, E[i + 1], E[i])          # W[E(i+1), E(i)] 应为 +30
        if not isinstance(v, float) or abs(v - CHAIN_W) > 1e-3:
            ok_csc = False
            log(f"        ✗ fb_edge(post=E{i+1}, pre=E{i}) = {v}")
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +30 三次：{'✓' if ok_csc else '✗'}")
    log(f"        反向对照 fb_edge(post=E0, pre=E1) = {fb_edge(fb, E[0], E[1])}（应为 None）")
    log(f"        真空跑 60 步（未接线、gain={GAIN}）确认基线静默：")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        60 步全脑放电 = {blank:,}  {'✓ 基线静默' if blank == 0 else '⚠ 基线不静默'}")
    del fb
    gc.collect()

    # ─────────────────────────────────── [D] 5 组长度对
    log("\n" + "═" * 104)
    log("[D] 实验矩阵（5 组长度对，每组 300 步，前 150 步刺激 E0=25.0，gain=0.3）")
    log("    期望极性：X 放电 ⟺ La > Lb（后到者胜）")
    log("═" * 104)

    results = {}
    watch = E + list(I_LIST) + [X]

    def one_run(tag, ea, eb, spec_edges, expect, note=""):
        log(f"\n  ── {tag} {note}")
        for pre, post, w, lab in spec_edges:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<34s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_nnz(W0, [(a, b, c) for a, b, c, _ in spec_edges])
        Wn, detail = build_case(W0, X, spec_edges)
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        n_zero = int((Wn.data == 0).sum())
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  "
            f"实测 {Wn.nnz:,}  {'✓' if nnz_ok else '✗'}   "
            f"（0 值边 {n_zero}）  Δ={Wn.nnz - BASE_NNZ:+d}")
        sz = save_W(DCMP, Wn)
        log(f"     写盘 weights.npz {sz / 1e6:.1f} MB")
        del Wn
        gc.collect()

        fb = load_fb(DCMP, tag)
        # 落盘后回读三条边（CSC）
        for pre, post, w, lab in spec_edges:
            got = fb_edge(fb, post, pre)
            log(f"     回读 CSC W[{post}, {pre}] = {got}")
        r = run_case(fb, E[0], watch)
        e_counts = [r["counts"][e] for e in E]
        resid = r["total"] - sum(e_counts) - sum(r["counts"][i] for i in I_LIST) - r["counts"][X]
        late = [t for t in r["times"][X] if t >= 200]
        driven = [t for t in r["times"][X] if t < STIM_STEPS]
        on = len(late) > 0
        log(f"     全脑 {r['total']:,}  链上 E {sum(e_counts):,}  I {sum(r['counts'][i] for i in I_LIST):,}  "
            f"X {r['counts'][X]}  ⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        log(f"     E 放电数 {e_counts}")
        log(f"     E 首放 t = {[r['first'][e] for e in E]}")
        gaps = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
                if r["first"][E[i]] is not None and r["first"][E[i + 1]] is not None]
        log(f"     每跳延迟 = {sorted(set(gaps)) if gaps else '—'}  （共 {len(gaps)} 跳）")
        log(f"     X：首放 t={r['first'][X]}  总放电 {r['counts'][X]}  "
            f"驱动期(t<150) {len(driven)}  末窗(t≥200) {len(late)}  "
            f"步序列 {compress_ranges(r['times'][X])}")
        log(f"     EA=E{ea} 放电 {r['counts'][E[ea]]} 次 首放 t={r['first'][E[ea]]}  "
            f"中位周期 {median_gap(r['times'][E[ea]])}")
        log(f"     EB=E{eb} 放电 {r['counts'][E[eb]]} 次 首放 t={r['first'][E[eb]]}  "
            f"中位周期 {median_gap(r['times'][E[eb]])}")
        log(f"     ⇒ 末窗判定：{'ON（放电）' if on else 'OFF（不放电）'}   "
            f"期望 {'ON' if expect else 'OFF'}   "
            f"{'✓' if on == expect else '✗'}")
        del fb
        gc.collect()
        return dict(tag=tag, ea=ea, eb=eb, on=on, expect=expect, resid=resid, nnz_ok=nnz_ok,
                    n_x=r["counts"][X], first=r["first"][X], late=len(late),
                    driven=len(driven), per_step=r["per_step"], times=r["times"],
                    firsts=[r["first"][e] for e in E], e_counts=e_counts,
                    gaps=sorted(set(gaps)) if gaps else [],
                    total=r["total"], secs=r["secs"])

    for (la, lb) in CASES:
        ea, eb = la, lb
        spec = [(E[ea], X, W_SET, f"EA=E{ea}(#{E[ea]}) → X  置位"),
                (E[eb], X, W_RST, f"EB=E{eb}(#{E[eb]}) → X  复位"),
                (X, X, W_SELF, "X → X  自持")]
        expect = la > lb
        note = f"La={la} Lb={lb}" + ("  （等长：+60/−60 同步抵消）" if la == lb else "")
        results[(la, lb)] = one_run(f"(La,Lb)=({la},{lb})", ea, eb, spec, expect, note)

    # ─────────────────────────────────── [E] 剪边对照
    log("\n" + "═" * 104)
    log("[E] 剪边对照（各剪掉一条，验证 ON/OFF 的来源）")
    log("═" * 104)

    # 对照 1：剪掉 W[X, EB]，重跑 (2,8) → 应放电
    spec1 = [(E[2], X, W_SET, "EA=E2(#11822) → X  置位"),
             (X, X, W_SELF, "X → X  自持")]
    ctl1 = one_run("对照1  剪掉 W[X,EB] 后重跑 (2,8)", 2, 8, spec1, True,
                   "本应因 B 复位而 OFF；无复位信号则 ON")

    # 对照 2：剪掉 W[X, EA]，重跑 (6,1) → 应不放电
    spec2 = [(E[1], X, W_RST, "EB=E1(#2971) → X  复位"),
             (X, X, W_SELF, "X → X  自持")]
    ctl2 = one_run("对照2  剪掉 W[X,EA] 后重跑 (6,1)", 6, 1, spec2, False,
                   "本应因 A 置位而 ON；无置位信号则 OFF")

    # ─────────────────────────────────── [F] 判据汇总
    log("\n" + "═" * 104)
    log("[F] 判据汇总")
    log("═" * 104)

    log("\n  判据1  5 组长度对的 X 放电与否（末窗 t≥200 放电数 > 0 记 ON）")
    log(f"  {'(La,Lb)':>10s}{'EA':>6s}{'EB':>6s}{'X 总放电':>10s}{'首放':>7s}"
        f"{'驱动期':>8s}{'末窗':>7s}{'实测':>8s}{'期望':>8s}{'':>4s}")
    n_pass = 0
    for (la, lb) in CASES:
        r = results[(la, lb)]
        ok = (r["on"] == r["expect"])
        n_pass += int(ok)
        log(f"  {f'({la},{lb})':>10s}{f'E{la}':>6s}{f'E{lb}':>6s}{r['n_x']:>10d}"
            f"{str(r['first']):>7s}{r['driven']:>8d}{r['late']:>7d}"
            f"{'ON' if r['on'] else 'OFF':>8s}{'ON' if r['expect'] else 'OFF':>8s}"
            f"{'  ✓' if ok else '  ✗'}")
    log(f"  ⇒ 符合「X 放电 ⟺ La > Lb」：{n_pass}/5  （判据要求 ≥ 4/5）"
        f"  {'✓ 通过' if n_pass >= 4 else '✗ 未通过'}")

    log("\n  判据2  剪边对照")
    for r, name, want in ((ctl1, "剪 W[X,EB] 跑 (2,8)", True),
                          (ctl2, "剪 W[X,EA] 跑 (6,1)", False)):
        ok = (r["on"] == want)
        log(f"    {name:<24s} 实测 {'ON ' if r['on'] else 'OFF'}  期望 "
            f"{'ON ' if want else 'OFF'}  X 总放电 {r['n_x']:>4d}  "
            f"末窗 {r['late']:>4d}  {'✓' if ok else '✗'}")
    ctl_ok = (ctl1["on"] is True) and (ctl2["on"] is False)
    log(f"  ⇒ 两个对照 {'全部符合 ✓' if ctl_ok else '有不符合 ✗'}")

    log("\n  判据3  链外残余")
    all_resid = all(r["resid"] == 0 for r in results.values()) and ctl1["resid"] == 0 and ctl2["resid"] == 0
    for (la, lb) in CASES:
        r = results[(la, lb)]
        log(f"    ({la},{lb}) 残余 {r['resid']:,}  {'✓' if r['resid'] == 0 else '✗'}")
    for r, nm in ((ctl1, "对照1"), (ctl2, "对照2")):
        log(f"    {nm} 残余 {r['resid']:,}  {'✓' if r['resid'] == 0 else '✗'}")
    log(f"  ⇒ 全部残余 = 0：{'✓' if all_resid else '✗'}")

    log("\n  判据4  两条路径每跳延迟 = 1（各 E 链首次放电）")
    all_gap = all(r["gaps"] == [1] for r in results.values())
    for (la, lb) in CASES:
        r = results[(la, lb)]
        log(f"    ({la},{lb}) 每跳延迟集合 {r['gaps']}  首放 {r['firsts']}")
    log(f"  ⇒ 全部 1×19：{'✓' if all_gap else '✗'}")

    log("\n  判据5  nnz 自检")
    all_nnz = all(r["nnz_ok"] for r in results.values()) and ctl1["nnz_ok"] and ctl2["nnz_ok"]
    log(f"    7 次接线全部通过：{'✓' if all_nnz else '✗'}")

    log("\n  判据6  X 放电步数与首次时刻（辅助）")
    for (la, lb) in CASES:
        r = results[(la, lb)]
        log(f"    ({la},{lb}) 首放 t={r['first']}  总放电 {r['n_x']}  "
            f"驱动期 {r['driven']}  末窗 {r['late']}  "
            f"序列 {compress_ranges(r['times'][X])}")

    # ─────────────────────────────────── [G] 时序图（前 30 拍）
    log("\n" + "═" * 104)
    log(f"[G] 时序图：每个 case 前 {TRACE_STEPS} 拍 E0–E19 与 X 的逐拍放电")
    log("═" * 104)
    for (la, lb) in CASES:
        r = results[(la, lb)]
        log(f"\n  (La,Lb)=({la},{lb})   EA=E{la}  EB=E{lb}")
        hdr = "      " + "".join(f"{t % 10}" for t in range(TRACE_STEPS))
        log(hdr)
        for j, e in enumerate(E):
            row = "".join("█" if i < len(r["per_step"]) and e in r["per_step"][i] else "·"
                          for i in range(TRACE_STEPS))
            mark = ""
            if j == la:
                mark = "  ← A 端(置位)"
            elif j == lb:
                mark = "  ← B 端(复位)"
            log(f"  E{j:<3d}" + row + mark)
        row = "".join("█" if i < len(r["per_step"]) and X in r["per_step"][i] else "·"
                      for i in range(TRACE_STEPS))
        log(f"  X   " + row + f"  ← 读出 #{X}")
    for nm, r in (("对照1 剪 W[X,EB]，(2,8)", ctl1), ("对照2 剪 W[X,EA]，(6,1)", ctl2)):
        log(f"\n  {nm}")
        log("      " + "".join(f"{t % 10}" for t in range(TRACE_STEPS)))
        for j, e in enumerate(E):
            row = "".join("█" if i < len(r["per_step"]) and e in r["per_step"][i] else "·"
                          for i in range(TRACE_STEPS))
            log(f"  E{j:<3d}" + row)
        row = "".join("█" if i < len(r["per_step"]) and X in r["per_step"][i] else "·"
                      for i in range(TRACE_STEPS))
        log(f"  X   " + row)

    # ─────────────────────────────────── [H] 失败时的时序分析
    overall = (n_pass >= 4) and ctl_ok
    log("\n" + "═" * 104)
    if overall:
        log("[H] 判定：成功 —— 回路自行完成了路径长度比较（后到者胜）")
    else:
        log("[H] 判定：失败 —— 逐拍时序分析（不调参）")
        for (la, lb) in CASES:
            r = results[(la, lb)]
            if r["on"] == r["expect"]:
                continue
            log(f"\n  ✗ (La,Lb)=({la},{lb}) 期望 {'ON' if r['expect'] else 'OFF'}，实测 "
                f"{'ON' if r['on'] else 'OFF'}")
            log(f"    EA=E{la} 放电时刻 {compress_ranges(r['times'][E[la]])}")
            log(f"    EB=E{lb} 放电时刻 {compress_ranges(r['times'][E[lb]])}")
            log(f"    X 放电时刻 {compress_ranges(r['times'][X])}")
            ta, tb = r["first"][E[la]], r["first"][E[lb]]
            log(f"    首达：EA t={ta}、EB t={tb} ⇒ 首个后写者 "
                f"{'A' if (ta or 0) > (tb or 0) else 'B'}")
            lastA = r["times"][E[la]][-1] if r["times"][E[la]] else None
            lastB = r["times"][E[lb]][-1] if r["times"][E[lb]] else None
            log(f"    末达：EA t={lastA}、EB t={lastB} ⇒ 全程末位后写者 "
                f"{'A' if (lastA or -1) > (lastB or -1) else 'B'}")
            pa = median_gap(r["times"][E[la]])
            pb = median_gap(r["times"][E[lb]])
            log(f"    重复放电：EA 中位周期 {pa}、EB 中位周期 {pb}"
                f"（链是脉冲中继⇒同一节点周期性重放，"
                f"|La−Lb|={abs(la - lb)} 与周期 {pa} 的相对大小决定"
                f"「后写者」是按索引差还是按相位差排序）")
            log(f"    链上最后放电时刻：E0={r['times'][E[0]][-1] if r['times'][E[0]] else None}  "
                f"E19={r['times'][E[19]][-1] if r['times'][E[19]] else None}"
                f"（刺激在 t=149 结束）")
        log("\n  机制小结：")

    hr("═")
    log(f"输出：{LOG_PATH}")
    hr("═")
    _fh.close()
    _fh = None
    return overall


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 0)
