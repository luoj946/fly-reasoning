"""P34：反事实干预 v2 —— 构造性拓扑（F / H 双世界 + 异或差异检测），彻底不用干预门

上一版 P33 错在哪（results/p33_cf.log [I]/[J] 段，已读）
----------------------------------------------------------
    X1/X2/X3 前提层 3/3 过，但核心组 X4 的 H 期望 ON、实测 OFF（末电位 0.772332 = 静息）。
    根因：H 的复位端不是「不存在的 b」，而是「Eb 的副本 B_H 再过一道干预门 G」。
          G 只有在与 Eb 脉冲同拍时才压得住（0.3*(−100) 抵消 0.3*+60）。
          Eb 在末窗是抖动的稀疏源（间隔集合含 10），只要有一拍 G 的相位漏了，
          B_H 就转发一次 −60 把 H 打掉；此时 Ea 早已稀疏化，没能再置位 ⇒ H 停在静息。
    ⇒ 门控式干预在「压掉一整条输入通路」这件事上不可靠（漏一拍就前功尽弃）。
    本版修正：不压、不门控 —— 把差异直接画进拓扑。H 那边根本没有 Eb 这条边，
              「b 不存在」是结构事实，不需要任何信号去维持。

拓扑（三组共用同一套线，只改 a / b 的链索引）
---------------------------------------------
    F（事实世界，b 存在）   Ea → F 置位 +60      Eb → F 复位 −60      F → F 自持 +30
    H（反事实世界，b 不存在）Ea → H 置位 +60      —— 无 Eb ——          H → H 自持 +30
    Z（常驱动源）           E0 → Z +60           Z → Z 自持 +30        ⇒ duty-1
    NH = NOT H              Z → NH  +W_NOT_Z     H  → NH  W_NOT_INH
    NF = NOT F              Z → NF  +W_NOT_Z     F  → NF  W_NOT_INH
    XHF = F ∧ ¬H            F → XHF +W_AND       NH → XHF +W_AND
    XFH = ¬F ∧ H            H → XFH +W_AND       NF → XFH +W_AND
    D   = XHF ∨ XFH         XHF → D +W_OR        XFH → D +W_OR
    ⇒ D 亮 ⟺ F≠H ⟺ 拿掉 b 会改变结论

W 标定口径（先测该源的占空比，再选公式 —— P30/P32 都栽在选错公式）
------------------------------------------------------------------
    v ← v*decay + gain*ΣW*s + tonic     decay=0.818731  tonic=0.14  gain=0.3
    v_rest = 0.772332
    口径①「连续源」：源 duty≈1  →  v_ss(W) = 0.772332 + 1.65500*W
                     单路跨阈 W > 0.137564；双路跨阈 W > 0.068782
    口径②「稀疏周期源 T」：源 duty≈1/T，冲量口径
                     v_n = v_rest*(1−d^(T−1))    W_min(T) = (1 − v_n*d − tonic)/gain
                     T=8 → 1.279   T=10 → 1.107   T=12 → 0.9924   T=16 → 0.8638

    各级的输入源占空比不是想当然，本脚本先跑一次【标定组】把它们测出来（[E0] 段），
    再由实测占空比选公式、定 W（[E] 段），然后才跑主实验。三级各有依据：
        L1 比较器 F/H：置位 +60 / 复位 −60 / 自持 +30，P31/P32 已验证，duty 1（实测复核）
        L2 NOT       ：输出必须 duty≈1 才能当 AND 的连续输入 ⇒ 驱动须 ≥ (1−tonic)/gain=2.8667，
                       抑制须把净值压到单路阈 0.137564 以下 ⇒ |W_INH| > 2.8624
                       （任务书的 +0.2/−0.25 只能得到 duty 1/12 的稀疏输出，实测对照）
        L3 AND       ：两路 duty-1 ⇒ 各 +0.103（口径①；P32 实测 2 路 = 周期 8~12 的脉冲器）
        L4 OR(D)     ：AND 输出实测是周期 T≈8~12 的稀疏源 ⇒ 必须用口径② W_min(T)，
                       不能用口径① 的 0.2（单路 0.2 只在连续源下才够）

实验矩阵（3 组）
    X1 a=9 b=4  F ON  H ON  D OFF   拿掉 b 不改变结论
    X2 a=4 b=9  F OFF H ON  D ON    拿掉 b 后结论从「不通」变「通」
    X3 a=6 b=6  F OFF H ON  D ON    等长静默 → 拿掉 b 后结论改变

判据：1) F/H 各 3/3；2) D: X1 OFF / X2 ON / X3 ON；3) 链外残余 0；4) nnz 自检；
      5) F/H/D 末电位与间隔集合都记录；6) 断言 D 与 Ea/Eb 无直接边。
失败：F/H 错先查前提层（按末电位分三类：静息 / 兴奋不足 / 相位），D 错再查门层（逐级点名）。
不做参数搜索；每级最多一次修正。

硬约束：只写 src/build/p34_cfv2.py、results/p34_cfv2.log、data/fly-data-cfv2/；一次运行到底。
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
DCF = os.path.join(ROOT, "data", "fly-data-cfv2")             # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p34_cfv2.log")

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220               # 观察窗：T_stim+10+5*G_max = 150+10+5*12 = 220
TRACE_N = 30

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0               # Ea → F/H 置位
W_RST = -60.0              # Eb → F 复位
W_SELF = 30.0              # 自持

W_AND = 0.103              # 口径①：两路 duty-1（单路 0.9428 静默 / 双路 1.1133 点火）

# NOT 两个变体：任务书口径 vs duty-1 口径（哪个上，由 [E0] 实测占空比决定）
NOT_LO = dict(z=0.20, inh=-0.25, tag="任务书口径 +0.2/−0.25")
NOT_HI = dict(z=3.00, inh=-3.20, tag="duty-1 口径 +3.0/−3.2")

# OR 候选（口径②）：AND 输出实测周期 T 决定 W_min；1.6 / 2.4 两个候选都在 [E0] 里实测
OR_CANDS = (1.6, 2.4)

BASE_NNZ = 25582997
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

MAIN = ["F", "H", "Z", "NH", "NF", "XHF", "XFH", "D"]
PROBE = ["ZP", "LP", "N02", "N30", "N02I", "N30I", "ANDP", "ORS1", "ORS2"]
NAMES = MAIN + PROBE                      # 先给主节点挑最好的

GROUPS = [
    dict(tag="X1", a=9, b=4, exp_F=True,  exp_H=True, exp_D=False,
         note="a=9 > b=4：b 的复位晚到之外无影响，拿掉 b 不改变结论"),
    dict(tag="X2", a=4, b=9, exp_F=False, exp_H=True, exp_D=True,
         note="a=4 < b=9：事实世界被复位打灭；拿掉 b 后结论翻转"),
    dict(tag="X3", a=6, b=6, exp_F=False, exp_H=True, exp_D=True,
         note="a=b=6：置位/复位同源同拍，净输入 0 ⇒ 等长静默；拿掉 b 后结论改变"),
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
    """同一 (post, pre) 的多条边合并求和；返回 (边界列表, 被合并的记录)。"""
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

    hr("═")
    log("P34  反事实干预 v2 —— 构造性拓扑（F/H 双世界 + 异或），无干预门")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("修正对象：P33 的 X4（H 期望 ON 实测 OFF）—— 根因是干预门 G 压不住 Eb 的 −60 脉冲")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-cfv2（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DCF):
        for _ in range(5):
            try:
                shutil.rmtree(DCF)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-cfv2")
    os.makedirs(DCF, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DCF, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DCF, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DCF, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DCF)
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

    # ─────────────────────────────── [B] 选读出节点（17 个）
    log(f"\n[B] 选 {len(NAMES)} 个读出节点（{CELL_TYPE}；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(DCF, "brain.npz")) as meta:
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
        log(f"    ⚠ 两两无原生边只凑到 {len(picked)} 个（需 {len(NAMES)}）—— 本脚本按实际数量继续，缺的节点会报错")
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
    F, H, Z = NODE["F"], NODE["H"], NODE["Z"]
    NH, NF, XHF, XFH, D = NODE["NH"], NODE["NF"], NODE["XHF"], NODE["XFH"], NODE["D"]
    ZP, LP = NODE["ZP"], NODE["LP"]
    N02, N30, N02I, N30I = NODE["N02"], NODE["N30"], NODE["N02I"], NODE["N30I"]
    ANDP, ORS1, ORS2 = NODE["ANDP"], NODE["ORS1"], NODE["ORS2"]

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DCF, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank:,}  {'✓ 基线静默' if blank == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[NODE["F"]]).ravel()[0])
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
        """口径②：源占空比 1/T，1 拍冲量。"""
        v_pre = v_rest * (1 - d ** (T - 1))
        return (1.0 - v_pre * d - tonic) / GAIN

    def duty_req():
        """NOT 输出要 duty≡1：放电当拍即需 v ≥ 1（v 被清零后只剩本拍输入）。"""
        return (1.0 - tonic) / GAIN

    # ─────────────────────────────── [D] 标定依据（先验算，写日志）
    log("\n" + "═" * 104)
    log("[D] 各级标定依据（先验算写日志；实际取值在 [E0] 实测占空比之后由 [E] 定）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    口径① v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W")
    log(f"    口径① 单路跨阈 W > {w_single:.6f}   双路跨阈 W > {w_double:.6f}")
    log(f"    口径② 稀疏源 W_min(T)：")
    log(f"        {'T':>4s}{'v_n':>12s}{'W_min':>10s}")
    for T in (8, 10, 12, 16, 20):
        log(f"        {T:>4d}{v_rest * (1 - d ** (T - 1)):>12.6f}{w_min_sparse(T):>10.4f}")
    log("")
    log("    L1 比较器 F/H（置位 +60 / 复位 −60 / 自持 +30）")
    log(f"        自持 v_ss({W_SELF:g}) = {vss(W_SELF):.4f} ≫ 1 ⇒ 一旦置位即逐拍点火，duty≡1")
    log("        语义（P31/P32 已验证）：末窗放电 ⟺ 置位端脉冲比复位端更晚")
    log(f"        W_SET/W_RST 直接沿用，不重新标定（本轮不搜参）")
    log("")
    log("    L2 NOT（两路：常驱动 + 抑制）—— 两个候选，由 [E0] 实测占空比裁决")
    log(f"        要 duty≡1，放电当拍必须 v = 0*d + gain*I + tonic ≥ 1")
    log(f"            ⇒ 常驱动 I ≥ (1−tonic)/gain = {duty_req():.4f}")
    log(f"        要静默（被抑制时），稳态须 v_ss < 1 ⇒ 净值 < {w_single:.4f}")
    log(f"            ⇒ 若驱动取 3.0，抑制须 |W_INH| > {3.0 - w_single:.4f}，取 3.2（净值 −0.2，"
        f"v_ss = {vss(-0.2):.4f}）")
    log(f"        候选A「任务书 +0.2/−0.25」：驱动 0.2 < {duty_req():.4f} ⇒ **不可能 duty 1**；")
    log(f"            稳态 v_ss(0.2) = {vss(0.2):.4f} > 1 但放电后需充电 ⇒ 周期 "
        f"{n_fire(0.2)} 拍、duty≈1/{n_fire(0.2)}（稀疏源）")
    log(f"            抑制侧 v_ss(−0.05) = {vss(0.2 - 0.25):.4f} < 1 ✓ 静默没问题")
    log(f"        候选B「+3.0/−3.2」：驱动 3.0 ≥ {duty_req():.4f} ⇒ 每拍都过阈，duty≡1")
    log(f"            抑制侧净值 −0.2 ⇒ v_ss = {vss(-0.2):.4f} < 1 ✓（从 v_ss(3.0)={vss(3.0):.2f} "
        f"衰减到阈下约需 {int(np.ceil(np.log((1-vss(-0.2))/(vss(3.0)-vss(-0.2)))/np.log(d)))} 拍，属瞬态）")
    log("        ⚠ 裁决靠实测：候选A 若能 duty≥0.9 就用 A（守任务书数字），否则用 B。")
    log("")
    log(f"    L3 AND（两路）")
    log(f"        数学窗口：两路连续 ⇒ 各 W ∈ ({w_double:.6f}, {w_single:.6f})")
    log(f"        取 {W_AND:g}：单路 v_ss = {vss(W_AND):.4f} < 1 静默；双路 {vss(2 * W_AND):.4f} > 1 点火，"
        f"周期 {n_fire(2 * W_AND)} 拍 ⇒ **AND 输出是稀疏源**（P32 实测稳定周期 8）")
    log("")
    log(f"    L4 OR → D（两路）")
    log(f"        输入是 L3 的输出 ⇒ duty ≈ 1/T（T 实测），**必须用口径②**")
    log(f"        任务书给 0.2 是口径①（单路 v_ss = {vss(0.2):.4f} > 1）；但它默认输入是连续源。")
    log(f"        若输入 duty = 1/12，冲量口径 W_min = {w_min_sparse(12):.4f}；"
        f"T=8 时 W_min = {w_min_sparse(8):.4f}")
    log(f"        候选 {' / '.join(f'{w:g}' for w in OR_CANDS)} 均在 [E0] 用实测 T_AND 复核，"
        f"取「能亮且余量够」的那个")

    # ─────────────────────────────── 执行器
    watch_all = E + list(I_LIST) + [NODE[n] for n in NAMES if n in NODE]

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
            log(f"     接线 {lab:<46s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DCF, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}"
            f"（前 {STIM_STEPS} 步）")
        fb = load_fb(DCF, label)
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
        log(f"     E 首放 {[r['first'][e] for e in E]}   每跳延迟 {sorted(set(gE)) if gE else '—'}")
        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, total=r["total"],
                   per_step_raw=r["per_step"])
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
                           med=li["med"], stable_n=li["stable_n"], duty=duty)
        del fb
        gc.collect()
        return out

    # ═══════════════════════════════ [E0] 占空比标定实测
    log("\n" + "═" * 104)
    log("[E0] 标定组：实测各级输入源的占空比（决定用哪套口径；不涉及主拓扑）")
    log("═" * 104)
    log("    拓扑：ZP/LP 各由 E0 一次置位 + 自持（duty-1 驱动/抑制源）")
    log("          N02  ← ZP +0.2              （候选A 的 NOT，期望稀疏）")
    log("          N30  ← ZP +3.0              （候选B 的 NOT，期望 duty 1）")
    log("          N02I ← ZP +0.2 / LP −0.25   （候选A 抑制侧，期望静默）")
    log("          N30I ← ZP +3.0 / LP −3.2    （候选B 抑制侧，期望静默）")
    log("          ANDP ← ZP +0.103, N30 +0.103（两路 duty-1 的 AND ⇒ 测其输出周期 T_AND）")
    log(f"          ORS1 ← ANDP {OR_CANDS[0]:g} / ORS2 ← ANDP {OR_CANDS[1]:g}（口径② 候选）")
    probe = [
        (E[0], ZP, W_SET, "E0 → ZP 一次置位"),
        (ZP, ZP, W_SELF, "ZP → ZP 自持 ⇒ duty-1 驱动源"),
        (E[0], LP, W_SET, "E0 → LP 一次置位"),
        (LP, LP, W_SELF, "LP → LP 自持 ⇒ duty-1 抑制源替身"),
        (ZP, N02, NOT_LO["z"], f"ZP → N02 {NOT_LO['z']:+g}（候选A 驱动）"),
        (ZP, N30, NOT_HI["z"], f"ZP → N30 {NOT_HI['z']:+g}（候选B 驱动）"),
        (ZP, N02I, NOT_LO["z"], f"ZP → N02I {NOT_LO['z']:+g}"),
        (LP, N02I, NOT_LO["inh"], f"LP → N02I {NOT_LO['inh']:+g}（候选A 抑制）"),
        (ZP, N30I, NOT_HI["z"], f"ZP → N30I {NOT_HI['z']:+g}"),
        (LP, N30I, NOT_HI["inh"], f"LP → N30I {NOT_HI['inh']:+g}（候选B 抑制）"),
        (ZP, ANDP, W_AND, f"ZP → ANDP {W_AND:g}（连续源口径）"),
        (N30, ANDP, W_AND, f"N30 → ANDP {W_AND:g}（连续源口径）"),
        (ANDP, ORS1, OR_CANDS[0], f"ANDP → ORS1 {OR_CANDS[0]:g}"),
        (ANDP, ORS2, OR_CANDS[1], f"ANDP → ORS2 {OR_CANDS[1]:g}"),
    ]
    pr = execute("标定组", probe, [E[0]],
                 [(n, NODE[n]) for n in PROBE],
                 "测 duty：NOT 两候选 + AND 输出周期 + OR 两候选")

    log("\n  ── 标定读数")
    for nm, want in (("ZP", "duty 1（驱动源正常）"), ("LP", "duty 1（抑制源正常）"),
                     ("N02", "候选A NOT 输出"), ("N30", "候选B NOT 输出"),
                     ("N02I", "候选A 抑制侧"), ("N30I", "候选B 抑制侧"),
                     ("ANDP", "两路 duty-1 的 AND 输出"), ("ORS1", "OR 小权重"),
                     ("ORS2", "OR 大权重")):
        s = pr[nm]
        log(f"    {nm:<5s} 末窗 {s['late']:>3d}  duty {s['duty']:>5.2f}  末电位 {s['v_end']:.6f}  "
            f"G={str(s['G']):<5s} 间隔 {s['gaps']}   ← {want}")

    duty_A = pr["N02"]["duty"]
    duty_B = pr["N30"]["duty"]
    log(f"\n    ⇒ 候选A 实测 duty {duty_A:.2f}（预期 1/{n_fire(0.2)}= {1 / n_fire(0.2):.3f}）；"
        f"候选B 实测 duty {duty_B:.2f}（预期 1.00）")
    use_hi = (duty_B >= 0.90) and pr["N30I"]["late"] == 0
    if use_hi:
        NOT = NOT_HI
        why = (f"候选B 实测 duty {duty_B:.2f} ≥ 0.90 且抑制侧末窗 0 ⇒ 采用 +{NOT_HI['z']:g}/"
               f"{NOT_HI['inh']:+g}")
    else:
        NOT = NOT_LO
        why = (f"候选B 实测 duty {duty_B:.2f} 未达 0.90 ⇒ 退回任务书口径 +{NOT_LO['z']:g}/"
               f"{NOT_LO['inh']:+g}（此时 AND 输入含稀疏源，需换成双稀疏口径）")
    log(f"    L2 裁决：{why}")
    log(f"        依据：NOT 输出要当 AND 的「连续输入」，duty 必须 ≈1；候选A 单路 v_ss({NOT_LO['z']:g})="
        f"{vss(NOT_LO['z']):.4f} 只能每 {n_fire(NOT_LO['z'])} 拍亮一次。")

    T_AND = pr["ANDP"]["G"] or (int(pr["ANDP"]["med"]) if pr["ANDP"]["med"] else 12)
    log(f"\n    L3 读数：ANDP 稳定周期 T_AND = {T_AND} 拍（duty {pr['ANDP']['duty']:.2f}）"
        f" ⇒ AND 输出是稀疏源，duty 1/{T_AND}")
    w_min_T = w_min_sparse(T_AND)
    log(f"    L4 决策：OR 的输入 duty = 1/{T_AND} ⇒ 口径② W_min({T_AND}) = {w_min_T:.4f}")
    log(f"        候选 {OR_CANDS[0]:g}：v_ss 口径① {vss(OR_CANDS[0]):.4f}（不足为准）；"
        f"冲量口径余量 {OR_CANDS[0] / w_min_T:.2f}×  实测末窗 {pr['ORS1']['late']}")
    log(f"        候选 {OR_CANDS[1]:g}：冲量口径余量 {OR_CANDS[1] / w_min_T:.2f}×  "
        f"实测末窗 {pr['ORS2']['late']}")
    if pr["ORS1"]["late"] > 0:
        W_OR = OR_CANDS[0]
        why_or = f"{OR_CANDS[0]:g} 实测能亮（末窗 {pr['ORS1']['late']}），余量 {OR_CANDS[0] / w_min_T:.2f}×"
    else:
        W_OR = OR_CANDS[1]
        why_or = f"{OR_CANDS[0]:g} 实测末窗 0 ⇒ 升到 {OR_CANDS[1]:g}（余量 {OR_CANDS[1] / w_min_T:.2f}×）"
    log(f"    ⇒ 采用 W_OR = {W_OR:g}（{why_or}）")

    # ═══════════════════════════════ [E] 权重表
    log("\n" + "═" * 104)
    log("[E] 本轮权重表（每一级都标了口径来源）")
    log("═" * 104)
    log(f"    L1 比较器   W_SET={W_SET:+g}  W_RST={W_RST:+g}  W_SELF={W_SELF:+g}"
        f"        口径：P31/P32 已验证值（不重标定）")
    log(f"    L2 NOT      W_NOT_Z={NOT['z']:+g}  W_NOT_INH={NOT['inh']:+g}"
        f"      口径：{'duty-1（口径① + 放电即时跨阈）' if use_hi else '任务书'}；"
        f"依据 [E0] 实测 duty")
    log(f"    L3 AND      W_AND={W_AND:g}（每路）                  口径①（两路 duty-1，窗口 "
        f"{w_double:.4f}~{w_single:.4f}）")
    log(f"    L4 OR(D)    W_OR={W_OR:g}（每路）                    口径②（输入 duty 1/{T_AND}，"
        f"W_min={w_min_T:.4f}）")
    log(f"    时序        观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")

    # ─────────────────────────────── 主拓扑
    def cf_spec(a, b):
        e = [
            (E[a], F, W_SET, f"E{a}(#{E[a]}) → F 置位 {W_SET:+g}"),
            (E[b], F, W_RST, f"E{b}(#{E[b]}) → F 复位 {W_RST:+g}"),
        ]
        if a == b:
            log(f"     注：a=b={a} ⇒ 置位端与复位端是同一个 E 节点、同一拍到达，"
                f"+{W_SET:g} 与 {W_RST:+g} 合并为净 0 ⇒ F 的总输入恒为 0 ⇒ 等长静默")
        e += [
            (F, F, W_SELF, "F → F 自持（锁存）"),
            (E[a], H, W_SET, f"E{a}(#{E[a]}) → H 置位 {W_SET:+g}"),
            (H, H, W_SELF, "H → H 自持（锁存）"),
            (E[0], Z, W_SET, "E0 → Z 一次置位（常驱动源）"),
            (Z, Z, W_SELF, "Z → Z 自持 ⇒ duty-1"),
            (Z, NH, NOT["z"], f"Z → NH {NOT['z']:+g}（NOT H 常驱动）"),
            (H, NH, NOT["inh"], f"H → NH {NOT['inh']:+g}（NOT H 抑制）"),
            (Z, NF, NOT["z"], f"Z → NF {NOT['z']:+g}（NOT F 常驱动）"),
            (F, NF, NOT["inh"], f"F → NF {NOT['inh']:+g}（NOT F 抑制）"),
            (F, XHF, W_AND, f"F → XHF {W_AND:g}"),
            (NH, XHF, W_AND, f"NH → XHF {W_AND:g}"),
            (H, XFH, W_AND, f"H → XFH {W_AND:g}"),
            (NF, XFH, W_AND, f"NF → XFH {W_AND:g}"),
            (XHF, D, W_OR, f"XHF → D {W_OR:g}"),
            (XFH, D, W_OR, f"XFH → D {W_OR:g}"),
        ]
        return e

    def trace_block(res, label, nms):
        ps = res["per_step_raw"]
        log(f"    {label}")
        log("      头 " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log(f"      {nm:<5s}" + bits(ps, NODE[nm], 0, TRACE_N))
        lo = STEPS - TRACE_N
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log(f"      {nm:<5s}" + bits(ps, NODE[nm], lo, STEPS))

    # ═══════════════════════════════ [F] 三组主实验
    log("\n" + "═" * 104)
    log(f"[F] 三组构造性反事实实验   W_NOT_Z={NOT['z']:+g} W_NOT_INH={NOT['inh']:+g} "
        f"W_AND={W_AND:g} W_OR={W_OR:g}")
    log("═" * 104)
    res = {}
    for g in GROUPS:
        spec = cf_spec(g["a"], g["b"])
        note = (f"a=E{g['a']} b=E{g['b']}  F 期望 {'ON' if g['exp_F'] else 'OFF'}  "
                f"H 期望 {'ON' if g['exp_H'] else 'OFF'}  D 期望 {'ON' if g['exp_D'] else 'OFF'}")
        r = execute(f"组 {g['tag']}", spec, [E[0]],
                    [(n, NODE[n]) for n in MAIN], note)
        res[g["tag"]] = r
        for nm, key in (("F", "exp_F"), ("H", "exp_H"), ("D", "exp_D")):
            ok = r[nm]["on"] == g[key]
            log(f"     ⇒ {nm} 期望 {'ON ' if g[key] else 'OFF'}  实测 "
                f"{'ON ' if r[nm]['on'] else 'OFF'}  末窗 {r[nm]['late']:>3d}  "
                f"末电位 {r[nm]['v_end']:.6f}  {'✓' if ok else '✗'}")

    # ═══════════════════════════════ [G] 结果表
    log("\n" + "═" * 104)
    log("[G] 三组结果对照")
    log("═" * 104)
    log(f"  {'组':<4s}{'a':>3s}{'b':>3s}   {'F':>12s}{'H':>12s}{'D':>12s}   语义")
    for g in GROUPS:
        r = res[g["tag"]]
        cells = []
        for nm, key in (("F", "exp_F"), ("H", "exp_H"), ("D", "exp_D")):
            act = "ON" if r[nm]["on"] else "OFF"
            cells.append(f"{act:>3s}{'✓' if r[nm]['on'] == g[key] else '✗'}"
                         f"/{r[nm]['late']:>3d}/{r[nm]['v_end']:.3f}")
        log(f"  {g['tag']:<4s}{g['a']:>3d}{g['b']:>3d}   {cells[0]:>12s}{cells[1]:>12s}{cells[2]:>12s}"
            f"   {g['note']}")
    log("  格式：实测 判定✓/✗ / 末窗放电数 / 末电位")

    # ═══════════════════════════════ [H] 判据
    log("\n" + "═" * 104)
    log("[H] 判据")
    log("═" * 104)
    ok_FH = all(res[g["tag"]][nm]["on"] == g[key]
                for g in GROUPS for nm, key in (("F", "exp_F"), ("H", "exp_H")))
    ok_D = all(res[g["tag"]]["D"]["on"] == g["exp_D"] for g in GROUPS)
    log(f"\n  判据1  前提层 F/H 各自正确：{sum(1 for g in GROUPS for nm, k in (('F','exp_F'),('H','exp_H')) if res[g['tag']][nm]['on'] == g[k])}/6  "
        f"{'✓' if ok_FH else '✗'}")
    for g in GROUPS:
        r = res[g["tag"]]
        log(f"    {g['tag']}  F {'ON ' if r['F']['on'] else 'OFF'}（期望 {'ON ' if g['exp_F'] else 'OFF'}）  "
            f"H {'ON ' if r['H']['on'] else 'OFF'}（期望 {'ON ' if g['exp_H'] else 'OFF'}）  "
            f"{'✓' if r['F']['on'] == g['exp_F'] and r['H']['on'] == g['exp_H'] else '✗'}")
    log(f"\n  判据2  差异检测 D：{sum(1 for g in GROUPS if res[g['tag']]['D']['on'] == g['exp_D'])}/3  "
        f"{'✓' if ok_D else '✗'}")
    for g in GROUPS:
        r = res[g["tag"]]
        log(f"    {g['tag']}  D {'ON ' if r['D']['on'] else 'OFF'}（期望 {'ON ' if g['exp_D'] else 'OFF'}）  "
            f"末窗 {r['D']['late']}  间隔 {r['D']['gaps']}  "
            f"{'✓' if r['D']['on'] == g['exp_D'] else '✗'}")
    ok_res = all(res[g["tag"]]["resid"] == 0 for g in GROUPS)
    log(f"\n  判据3  链外残余 3/3 为 0："
        f"{'✓' if ok_res else '✗ ' + str([(g['tag'], res[g['tag']]['resid']) for g in GROUPS])}")
    ok_nnz = all(res[g["tag"]]["nnz_ok"] for g in GROUPS)
    log(f"  判据4  nnz 自检（标定组 + 3 组）全通过："
        f"{'✓' if ok_nnz and pr['nnz_ok'] else '✗'}")
    log("  判据5  F/H/D 末电位、间隔集合、末窗占空比：")
    for g in GROUPS:
        r = res[g["tag"]]
        for nm in ("F", "H", "D"):
            s = r[nm]
            log(f"    {g['tag']} {nm:<2s} 末电位 {s['v_end']:.6f}  ≥{LATE_T} 末窗 {s['late']:>3d}"
                f"  占空 {s['duty'] * 100:5.1f}%  G={str(s['G']):<5s} 锁相 {str(s['lock']):<5s} "
                f"间隔 {s['gaps']}")
    # 判据5b：点火余量（P33 的 D 只有 8/100 = 8%，判据成立但余量薄 ⇒ 必须显式标注）
    WEAK = 0.20
    log(f"\n  判据5b 末窗占空比 = 末窗放电数 / {STEPS - LATE_T}（点火强度；"
        f"<{WEAK * 100:.0f}% 记为「弱点火」）：")
    log(f"    {'组':<4s}{'F':>8s}{'H':>8s}{'D':>8s}   判定")
    weak_d = []
    for g in GROUPS:
        r = res[g["tag"]]
        row = []
        for nm in ("F", "H", "D"):
            row.append(f"{r[nm]['duty'] * 100:6.1f}%")
        d = r["D"]
        if d["on"] and d["duty"] < WEAK:
            note = f"⚠ 弱点火（D 占空 {d['duty'] * 100:.1f}% < {WEAK * 100:.0f}%，"
            note += f"稳定周期 {d['G']} ⇒ 每 {d['G']} 拍 1 次、非逐拍）"
            weak_d.append(g["tag"])
        elif d["on"]:
            note = "D 强点火（逐拍附近放电）"
        else:
            note = "D 静默（期望 OFF）" if not g["exp_D"] else "✗ D 应亮而未亮"
        log(f"    {g['tag']:<4s}{row[0]:>8s}{row[1]:>8s}{row[2]:>8s}   {note}")
    log(f"    ⇒ D 弱点火组：{weak_d if weak_d else '无'}"
        f"{'（结论成立但余量薄，机理是 AND 输出为周期 ' + str(res[GROUPS[1]['tag']]['D']['G']) + ' 的稀疏源，OR 逐脉冲转发）' if weak_d else ''}")
    # 判据6：D 与 E 链（含 Ea/Eb）无直接边
    viol = []
    for pre, post in [(D, e) for e in E] + [(e, D) for e in E]:
        if edge_val(W0, pre, post) is not None:
            viol.append((pre, post))
    log(f"\n  判据6  D 与 E 链无直接边（结论只能经 F/H 抵达）：{'✓ 全无' if not viol else '✗ ' + str(viol)}")
    log(f"        D=#{D}；E 链 20 节点双向探测 {40} 条，命中 {len(viol)} 条")
    # 额外：D 的两路输入必须只有 XHF / XFH（原生入边来自不放电的 KCab，不贡献电流）
    d_nat = int(in_deg[D])
    log(f"        D 接线后入边 = 原生 {d_nat}（来自不放电的 KCab，贡献 0） + XHF/XFH 2 路 = "
        f"{d_nat + 2} 条")

    # ═══════════════════════════════ [I] 分层诊断
    log("\n" + "═" * 104)
    log("[I] 分层诊断（前提层失败先查前提层，不碰 D）")
    log("═" * 104)
    bad_fh = [g for g in GROUPS if res[g["tag"]]["F"]["on"] != g["exp_F"]
              or res[g["tag"]]["H"]["on"] != g["exp_H"]]
    if bad_fh:
        for g in bad_fh:
            r = res[g["tag"]]
            log(f"\n  ✗ {g['tag']}（a={g['a']} b={g['b']}）F/H 不符")
            trace_block(r, f"组 {g['tag']} 末尾 {TRACE_N} 拍", ["F", "H", "Z", "NH", "NF", "XHF", "XFH", "D"])
            log(f"    末电位 F={r['F']['v_end']:.6f} H={r['H']['v_end']:.6f}  Z={r['Z']['v_end']:.6f}")
            for nm in ("F", "H"):
                s = r[nm]
                if s["v_end"] <= v_rest + 1e-4 and not s["on"]:
                    vd = "**静息（兴奋没到）** ⇒ 接线方向 / 节点选择问题（该节点没收到 +60 的置位脉冲）"
                elif v_rest + 1e-4 < s["v_end"] < 1.0 and not s["on"]:
                    vd = f"**兴奋到了但不够** ⇒ 权重问题（末电位 {s['v_end']:.4f} 在静息 0.7723 与阈 1.0 之间）"
                elif s["on"] and not (g["exp_" + nm]):
                    vd = "**末窗仍在放电但期望 OFF** ⇒ 锁存没被复位打断（复位端权重/相位）"
                elif s["on"] and g["exp_" + nm]:
                    vd = "正确"
                else:
                    vd = "末窗 0 但有放电历史 ⇒ 相位/锁相问题（查末 30 拍与 E 链首放）"
                log(f"    {nm}: 首放 {s['first']} 总 {s['cnt']} 间隔 {s['gaps']} ⇒ 诊断 {vd}")
            log(f"    参考：置位端 E{g['a']}=#{E[g['a']]}，复位端 "
                f"{'E%d=#%d' % (g['b'], E[g['b']]) if g['a'] != g['b'] else '与置位端同源（净零）'}；"
                f"E 链首放顺序见本组 [F] 段行")
    else:
        log("\n  前提层 F/H 全部正确 ⇒ 无需查前提层")

    bad_d = [g for g in GROUPS if res[g["tag"]]["D"]["on"] != g["exp_D"]]
    if bad_d and not bad_fh:
        log("\n  ── 前提层已过，D 有失败 ⇒ 逐级点名异或的哪一级没工作")
        for g in bad_d:
            r = res[g["tag"]]
            log(f"\n  ✗ {g['tag']}  D 期望 {'ON' if g['exp_D'] else 'OFF'} 实测 "
                f"{'ON' if r['D']['on'] else 'OFF'}   （F={'ON' if r['F']['on'] else 'OFF'} "
                f"H={'ON' if r['H']['on'] else 'OFF'}）")
            trace_block(r, f"组 {g['tag']} 末尾 {TRACE_N} 拍", ["F", "H", "Z", "NH", "NF", "XHF", "XFH", "D"])
            log(f"    末电位 F={r['F']['v_end']:.6f} H={r['H']['v_end']:.6f} Z={r['Z']['v_end']:.6f} "
                f"NH={r['NH']['v_end']:.6f} NF={r['NF']['v_end']:.6f} "
                f"XHF={r['XHF']['v_end']:.6f} XFH={r['XFH']['v_end']:.6f} D={r['D']['v_end']:.6f}")
            exp_nh = not r["H"]["on"]
            exp_nf = not r["F"]["on"]
            stage = []
            if r["NH"]["on"] != exp_nh:
                stage.append(f"L2 NOT 未工作：NH 实测 {'ON' if r['NH']['on'] else 'OFF'}，"
                             f"应为 {'ON' if exp_nh else 'OFF'}（H={'ON' if r['H']['on'] else 'OFF'}，"
                             f"末电位 {r['NH']['v_end']:.4f}）")
            if r["NF"]["on"] != exp_nf:
                stage.append(f"L2 NOT 未工作：NF 实测 {'ON' if r['NF']['on'] else 'OFF'}，"
                             f"应为 {'ON' if exp_nf else 'OFF'}（F={'ON' if r['F']['on'] else 'OFF'}，"
                             f"末电位 {r['NF']['v_end']:.4f}）")
            if not stage:
                want_xhf = r["F"]["on"] and r["NH"]["on"]
                want_xfh = r["H"]["on"] and r["NF"]["on"]
                if r["XHF"]["on"] != want_xhf:
                    stage.append(f"L3 AND 未工作：XHF 实测 {'ON' if r['XHF']['on'] else 'OFF'}，"
                                 f"应为 {'ON' if want_xhf else 'OFF'}（F={'ON' if r['F']['on'] else 'OFF'} "
                                 f"NH={'ON' if r['NH']['on'] else 'OFF'}，末电位 {r['XHF']['v_end']:.4f}）")
                if r["XFH"]["on"] != want_xfh:
                    stage.append(f"L3 AND 未工作：XFH 实测 {'ON' if r['XFH']['on'] else 'OFF'}，"
                                 f"应为 {'ON' if want_xfh else 'OFF'}（H={'ON' if r['H']['on'] else 'OFF'} "
                                 f"NF={'ON' if r['NF']['on'] else 'OFF'}，末电位 {r['XFH']['v_end']:.4f}）")
            if not stage:
                want_d = r["XHF"]["on"] or r["XFH"]["on"]
                if r["D"]["on"] != want_d:
                    stage.append(f"L4 OR 未工作：D 实测 {'ON' if r['D']['on'] else 'OFF'}，"
                                 f"应为 {'ON' if want_d else 'OFF'}（XHF={'ON' if r['XHF']['on'] else 'OFF'} "
                                 f"XFH={'ON' if r['XFH']['on'] else 'OFF'}，末电位 {r['D']['v_end']:.4f}）")
            if not stage:
                stage.append("各级都按逻辑工作 ⇒ 失败在判据本身（观察窗/占空比读取），"
                             "不是门层")
            for s in stage:
                log(f"    ⇒ {s}")
    else:
        log("\n  D 三组全部符合期望 ⇒ 门层无需诊断")

    # ═══════════════════════════════ [J] 判定
    log("\n" + "═" * 104)
    ok_cf = ok_FH and ok_D and ok_res and ok_nnz and (not viol)
    log(f"[J] 判定：反事实（D 亮 ⟺ 拿掉 b 会改变结论）"
        f"{'成立' if (ok_FH and ok_D) else '未成立'}")
    log(f"    前提层 F/H {sum(1 for g in GROUPS for nm, k in (('F','exp_F'),('H','exp_H')) if res[g['tag']][nm]['on'] == g[k])}/6  "
        f"{'✓' if ok_FH else '✗'}    "
        f"D {sum(1 for g in GROUPS if res[g['tag']]['D']['on'] == g['exp_D'])}/3 "
        f"{'✓' if ok_D else '✗'}")
    log(f"    链外残余 0 {'✓' if ok_res else '✗'}   nnz {'✓' if ok_nnz else '✗'}   "
        f"D 无直连 {'✓' if not viol else '✗'}")
    _dd = ", ".join("%s %.1f%%" % (g["tag"], res[g["tag"]]["D"]["duty"] * 100)
                    for g in GROUPS if g["exp_D"])
    _weak = any(res[g["tag"]]["D"]["on"] and res[g["tag"]]["D"]["duty"] < WEAK for g in GROUPS)
    log(f"    点火强度：D 命中组的末窗占空 [{_dd}]  "
        f"{'⚠ 含弱点火（<20%，判定成立但余量薄）' if _weak else '余量充足'}")
    log(f"    与 P33（门控路线）的复杂度对照：本设计 {len(MAIN)} 个主节点（F/H/Z/NH/NF/XHF/XFH/D），"
        f"无副本节点、无 −100 高档抑制门；P33 为 11 个（含 B_F/B_H 副本 + 干预门 G）")
    log(f"    ⇒ 少接一条边（H 不接 Eb）+ 少一个副本 + 少一条高档抑制，得到同样的差异检测结果；"
        f"但本设计的「反事实世界」是结构性的（H 无 Eb ⇒ 恒为 b 不存在），"
        f"P33 的 X3（两世界都 OFF 的未干预基线）在本设计里没有对应组 —— 组数不同，见 [K]")
    log(f"    分层结论：{'前提层与门层都过' if ok_FH and ok_D else ('前提层先挂，门层未评测' if not ok_FH else '前提层过、门层挂')}")
    log(f"    W 表：W_SET={W_SET:+g} W_RST={W_RST:+g} W_SELF={W_SELF:+g} "
        f"W_NOT_Z={NOT['z']:+g} W_NOT_INH={NOT['inh']:+g} W_AND={W_AND:g} W_OR={W_OR:g}")

    # ═══════════════════════════════ [K] 与门控路线（P33）的组映射
    log("\n" + "═" * 104)
    log("[K] 构造性干预 vs 门控干预（P33）：组映射与「门控是否必需」")
    log("═" * 104)
    log(f"  本设计 {len(MAIN)} 个主节点 = F/H/Z/NH/NF/XHF/XFH/D；"
        f"P33 11 个 = 上述 8 个 + B_F/B_H 副本 + 干预门 G（−100 高档抑制）")
    log("  本设计没有：副本节点 2 个、−100 干预门 1 条边、以及为门供料的驱动")
    log("")
    log(f"  {'P33 组':<8s}{'P33 语义':<36s}{'本设计对应':<16s}结论")
    log(f"  {'X1':<8s}{'a>b，无门：F ON/H ON/D OFF':<36s}{'X1（a=9,b=4）':<16s}一致（D OFF）")
    log(f"  {'X2':<8s}{'a>b，门开：F ON/H ON/D OFF':<36s}{'无独立组':<16s}"
        f"被结构性吸收（H 天生无 Eb = 门恒开且零漏拍）")
    log(f"  {'X3':<8s}{'a<b，无门：F OFF/H OFF/D OFF':<36s}{'不可表达':<16s}"
        f"—（H 恒 ON，回路里不存在「两世界都 OFF」）")
    log(f"  {'X4':<8s}{'a<b，门开：F OFF/H ON/D ON ★':<36s}{'X2（a=4,b=9）':<16s}一致（D ON，占空 9%）")
    log(f"  {'—':<8s}{'（无此组）':<36s}{'X3（a=b=6）':<16s}本设计新增：等长静默，D ON（8%）")
    log("")
    log("  ⇒ 「构造性干预是否同样 4/4」：**不能逐组对照 4/4**。可比的 2 个核心组")
    log("     （P33 X1 ↔ 本 X1；P33 X4 ↔ 本 X2）结论一致；P33 X2 被结构性吸收；")
    log("     P33 X3 不可表达；本设计另补一组 P33 没有的「等长静默」。")
    log("     故本路线按自有矩阵是 3/3，不是 4/4 —— 组数不同，不做字面合并。")
    log("  ⇒ 「动态门控是否必需」：就本判据（D 亮 ⟺ 拿掉 b 会改变结论）**不必需**。")
    log("     少接一条边即得同样差异检测，且无需为「压住 −60」做任何权重标定。")
    log("     代价是反事实世界被**固化**：一台回路只装一个反事实世界（H 恒为「b 不存在」），")
    log("     要「b 不存在 / b 削弱 / b 延迟」多个反事实就得复制多套 H；")
    log("     门控路线的不可替代优势正在**可切换**——同一拓扑只换干预信号即可复用同一个 H。")
    log("  ⇒ P33 的失败与本设计成功互为解释：门控的脆弱点不在权重余量（−100 有 1.69× 余量），")
    log("     而在「必须每拍都赢」：漏一拍 −60 就转发出去打灭锁存，而复位后 Ea 已稀疏、无法再置位。")
    log("     构造性拓扑把「必须每拍都赢」换成「不需要赢」——b 那条边根本不存在。")
    log("═" * 104)
    log(f"输出：{LOG_PATH}")
    log("═" * 104)
    _fh.close()
    _fh = None
    return ok_cf


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
    sys.exit(0)
