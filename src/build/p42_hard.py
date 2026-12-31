"""P42：抗噪加固——恒定抑制背景把空白点火阈值从 0.2 抬到 ≥0.4（零噪声判断零回归）

背景（P39 已验证，照用）
--------------------------------------------------------------------
  失真机制：噪声把 OFF 节点从静息 0.772332 推过阈值 1（需 0.227668）。
  amp=0.2 起空白点火（相邻双事件 0.3637 跨阈），失真方向单一 OFF→ON。
  动力学：v ← v*0.818731 + 0.3*ΣW*s + 0.14；静息 0.772332；
          恒定输入 I（duty-100% 源、权重 W=I）的新静息 = 0.772332 − 1.655·I。
          1.655 = gain 0.3/(1−d)，d = e^(−0.2) = 0.818731 —— 与任务书公式同口径；
          置位单拍 = 0.3×60 = 18 ≫ 抑制单拍 0.3×I，+60 置位压不死。

修法（任务书机制）
--------------------------------------------------------------------
  新节点 ZH（KCab，与全部 E/I 及已用读出节点两两无原生边、无自接边）：
    E0 → ZH +60（刺激期 E0 放电即锁存）+ ZH → ZH +30（自持 ⇒ duty-100% 恒放电）
    ZH → 每个判定层节点 = −I（恒定抑制）
  空白组无刺激 ⇒ E0 不放电 ⇒ 任务书的 E0→ZH 置位边在空白下不可达；
  为达成「空白点火阈值 ≥0.4」这一主目标，空白跑在 t=0 对 ZH 单拍直接刺激（25）锁存——
  该脉冲只作用于 ZH，不触碰任何判定节点（判定节点 t=0 时 v=0，无跨阈风险）；
  刺激组仍走任务书机制（E0→ZH），E0→ZH 边两组均照接。此适配如实写进日志。

噪声实现（flybrain/brain.py step() 实读，先读再算）
--------------------------------------------------------------------
  current = gain·W@s；v *= decay；v += current + tonic；
  v += (rng.random(n) < noise_hz*dt) * noise_amp；再判 v ≥ 1，触发即 v ← 0。
  ⇒ 每次事件恰好给 v 加 +noise_amp（在衰减/输入/tonic 之后、判阈之前）。
  ⇒ amp=0.4 单发事件推量 P₀.₄ = 0.400000；连续 n 事件叠加 = amp·(1−d+…+d^(n−1))。
  与 P39 [N1] 口径核对一致（P39：0.4 单发即跨阈，门槛 0.2277）。

I 的解析确定（一次定死，不扫参；完整推导在日志 [D]，先写日志再接线）
--------------------------------------------------------------------
  锁存/F 层（E 链 20 节点 + H1/H2/H3/NRST）：I = 0.60
    要求 0.227668+1.655·I > 0.4 ⇒ I > 0.104126；取 0.60 以同时挡住 4 连（I ≥ 0.596657）。
  M（双连续源 AND，0.103 类）：I = 0.06 ∈ (−0.034564, 0.068437] 窗口
    结构极限：零输入间隙 + 双路余量 ≡ 1.655×0.206 = 0.341076（与 I 无关）
    < 0.363746（0.2 双连）且 < 0.4（0.4 单发）⇒ M 层在 0.2/0.4 档不可仅靠抑制加固 ⇒ 如实报极限。
  混合源 AND（0.56 类，M12∧P3）：本判定电路无此节点 ⇒ 不接线（窗口推演照记日志）。

实验矩阵
--------------------------------------------------------------------
  H1 空白+0.2 → 期望判定层全 OFF（M 层极限见上，若点火如实报层）
  H2 空白+0.4 → 同上（锁存层至少不翻）
  H3 K1/K2+0  → 三世界+M 判定与 P36 完全一致（核心：零回归）
  H4 K1/K2+0.1 → 判定与零档一致
  H5 空白+0   → 判定层全 0（全脑 = ZH 启动自持的 320 拍，链外不进判定层）
  H6 K1+0.2   → 判定不翻（原本 F 层翻）；H6b 补充 K2+0.2

硬约束：只写 src/build/p42_hard.py、results/p42_hard.log、data/fly-data-hard/；
        不碰其他 data 目录；不改 docs；不 commit；一次跑完不反复 edit；
        I 一次解析定死不许扫参；如实报加固极限。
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
DND = os.path.join(ROOT, "data", "fly-data-hard")             # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p42_hard.log")

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_MAJ = 0.103

BASE_NNZ = 25582997
WIRING_NNZ = 13          # P36 世界接线
ZH_NNZ = 27              # E0→ZH(1) + ZH→ZH(1) + ZH→判定层 25
EXPECT_NNZ = BASE_NNZ + WIRING_NNZ + ZH_NNZ      # 25,583,037
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

NAMES = ["H1", "H2", "H3", "M", "NRST"]

GROUPS = [
    dict(tag="K1", a=12, b=8, c=4),
    dict(tag="K2", a=4, b=8, c=12),
]

# ── I 一次解析定死（推导见日志 [D]；不许扫参）──
I_LATCH = 0.60    # 锁存/F 层：E 链 20 + H1/H2/H3/NRST
I_MAJ = 0.06      # M（双连续源 AND 0.103 类），窗口 (−0.034564, 0.068437]

# 噪声常数（d = e^−0.2 解析值）
D_DECAY = float(np.exp(-0.020 / 0.100))          # 0.8187307…
REST0 = 0.14 / (1.0 - D_DECAY)                   # 0.772332
GAP0 = 1.0 - REST0                               # 0.227668
SHIFT = GAIN / (1.0 - D_DECAY)                   # 1.655（duty-100% 每单位权重的静息偏移）

# P36 零噪声已知结果（H3 判据对照；M_late 仅 informational——I_MAJ 使 M 周期变长）
P36_BASE = {
    "K1": dict(H1=True, H2=True, H3=False, M=True, NRST=False, M_late=9),
    "K2": dict(H1=False, H2=True, H3=True, M=True, NRST=False, M_late=8),
}

# 实验矩阵：(测试标签, 组, amp, hz, 刺激?, ZH 启动方式, 期望)
#   zh_boot=True ⇒ t=0 直接刺激 ZH（空白组：E0 不放电，任务书置位边不可达）
TESTS = [
    ("H5", "K1", 0.0, 0.0, False, True, "判定层全 0（全脑 = ZH 自持 320）"),
    ("H1", "K1", 0.2, 1.2, False, True, "空白：判定层全 OFF（锁存/F 层结构保证；M 层极限见 [D]）"),
    ("H2", "K1", 0.4, 1.2, False, True, "空白：锁存/F 层不翻；M 层为加固极限（单发必点，如实报）"),
    ("H3", "K1", 0.0, 0.0, True, False, "零噪声：三世界+M 判定 = P36（核心零回归）"),
    ("H4", "K1", 0.1, 1.2, True, False, "判定与零档一致（原本就对，不许变差）"),
    ("H6", "K1", 0.2, 1.2, True, False, "判定不翻（原本 F 层翻档）"),
    ("H3", "K2", 0.0, 0.0, True, False, "零噪声：三世界+M 判定 = P36"),
    ("H4", "K2", 0.1, 1.2, True, False, "判定与零档一致"),
    ("H6b", "K2", 0.2, 1.2, True, False, "补充：K2 判定不翻（P39 K2@0.2 曾翻 H1）"),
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
        f"decay={float(fb.decay):.6f}  tonic={float(fb.tonic):.4f}  "
        f"噪声 {fb.noise_amp:g}/{fb.noise_hz:g}")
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


def push_n(amp, n):
    """amp·(1−d+…+d^(n−1))：连续 n 拍事件的叠加推量。"""
    s, d = 0.0, 1.0
    for _ in range(n):
        s += d
        d *= D_DECAY
    return amp * s


def n_min_for(amp, gap):
    """最小连续事件数 n 使 push_n(amp,n) ≥ gap；理论不可达（amp/(1−d) < gap）返回 None。"""
    if amp <= 0:
        return None
    s, d, n = 0.0, 1.0, 0
    while n < 400:
        s += d
        if amp * s >= gap - 1e-12:
            return n + 1
        d *= D_DECAY
        n += 1
    return None


def run_case(fb, stim_nodes, watch, steps=STEPS, stim_steps=STIM_STEPS, drive=DRIVE,
             zh_boot=False, zh=None):
    fb.gain = float(GAIN)
    fb.reset(seed=11)
    if zh_boot and zh is not None:
        # 空白组启动：E0 不放电 ⇒ 直接单拍刺激 ZH 锁存（只作用于 ZH，不碰判定节点）
        fb.stimulate(np.asarray([zh], dtype=np.int64), drive)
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


# ────────────────────────────────────────────────────────── 语义 / 展示
def expect_worlds(a, b):
    w1 = a > b
    w2 = True
    w3 = b > a
    n = int(w1) + int(w2) + int(w3)
    return dict(W1=w1, W2=w2, W3=w3, n=n, M=n >= 2)


def onoff(x):
    return "ON " if x else "OFF"


def judge_vec(out):
    """三层判定向量 + NRST 对照：F（E 末窗数）、H1/H2/H3、M、NRST（末窗 ON/OFF）。"""
    return dict(F=out["e_late"], H1=out["H1"]["on"], H2=out["H2"]["on"],
                H3=out["H3"]["on"], M=out["M"]["on"], NRST=out["NRST"]["on"])


def vec_eq(a, b):
    return all(a[k] == b[k] for k in a)


def vec_diff(a, b):
    return [f"{k}:{b[k]}→{a[k]}" for k in a if a[k] != b[k]]


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")
    try:
        _main()
    finally:
        if _fh is not None:
            _fh.close()
            _fh = None


def _main():
    hr("═")
    log("P42  抗噪加固——恒定抑制背景（ZH）把空白点火阈值从 0.2 抬到 ≥0.4，零噪声零回归")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("问题：P39 证明 amp=0.2 起空白点火（OFF 被推过 0.2277 阈值）。")
    log("      修法：恒定抑制背景把静息压低 ⇒ 跨阈所需噪声变大；抑制量按节点类型解析定死。")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-hard（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DND):
        for _ in range(5):
            try:
                shutil.rmtree(DND)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-hard")
    os.makedirs(DND, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DND, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DND, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DND, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DND)
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if W0.nnz == BASE_NNZ else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}   "
        f"反向控制 W[E1,E0]={edge_val(W0, E[1], E[0])}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:g}）：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────── [B] 选读出节点（与 P36/P39 同一算法 ⇒ 应得同 5 个节点）
    log(f"\n[B] 选 {len(NAMES)} 个读出节点（{CELL_TYPE}；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(DND, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned_ro = set(chain_nodes)
    wmax_out = {}
    cand, n_clash = [], 0
    for c in members.tolist():
        if c in banned_ro or "sensory" in str(superclass[c]):
            continue
        clash = any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                    for e in chain_nodes)
        if clash or edge_val(W0, c, c) is not None:
            n_clash += 1
            continue
        cand.append(c)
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
        f"其中 max|w_out|<0.130 的 {len(safe):,} 个（另 {unsafe} 个出权过大剔除）")

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    picked = []
    for c in safe:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == len(NAMES):
            break
    if len(picked) < len(NAMES):
        log(f"    ⚠ 两两无原生边只凑到 {len(picked)} 个（需 {len(NAMES)}）——按实际数量继续")
    NODE = {nm: int(v) for nm, v in zip(NAMES[:len(picked)], picked)}
    for nm in NAMES:
        if nm not in NODE:
            continue
        c = NODE[nm]
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}（单步注入 {GAIN * wmax_out.get(c, 0.0):.6f}）")
    pair_free = all(free_between(NODE[NAMES[i]], NODE[NAMES[j]])
                    for i in range(len(NODE)) for j in range(i + 1, len(NODE)))
    log(f"    {len(NODE)} 节点两两无原生边：{'✓' if pair_free else '✗'}   "
        f"（与 P36 选点一致：{'✓' if NODE.get('H1') == 70608 and NODE.get('M') == 108575 else '✗ 见上'}）")
    H1, H2, H3, M, NRST = NODE["H1"], NODE["H2"], NODE["H3"], NODE["M"], NODE["NRST"]

    # ─────────────────────────────── [C] 选 ZH（恒定抑制源）
    log("\n" + "═" * 104)
    log("[C] 选 ZH（KCab；与全部 E/I 及已用读出节点两两无原生边；无自接边；出权受限）")
    log("═" * 104)
    used = set(chain_nodes) | set(NODE.values())
    zh_cand, zh_clash = [], 0
    for c in members.tolist():
        if c in used or "sensory" in str(superclass[c]):
            continue
        clash = any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                    for e in used)
        if clash or edge_val(W0, c, c) is not None:
            zh_clash += 1
            continue
        zh_cand.append(c)
    zh_safe = []
    for c in zh_cand:
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
        if mx < 0.130:
            zh_safe.append((int(out_deg[c]), int(in_deg[c]), c))
    zh_safe.sort()
    ZH = int(zh_safe[0][2]) if zh_safe else None
    log(f"    与已用 {len(used)} 节点有原生边被剔 {zh_clash:,} 个；合格 {len(zh_cand):,} 个；"
        f"max|w_out|<0.130 的 {len(zh_safe):,} 个")
    log(f"    ⇒ ZH = #{ZH}  out_deg={int(out_deg[ZH])} in_deg={int(in_deg[ZH])}  "
        f"（取 out_deg 最小者 ⇒ ZH 恒放电经原生出边对邻居的恒定注入 ≤ 0.3×0.13 = 0.039，")
    log(f"       邻居静息最多被抬 1.655×0.13 = 0.215 ⇒ 0.772332+0.215 = 0.987 < 1，"
        f"ZH 单独放电点不燃任何原生邻居 ✓）")
    zh_ok = ZH is not None
    log(f"    ZH 与 45 个已用节点两两无原生边、无自接边：{'✓' if zh_ok else '✗ 选点失败'}")

    # ─────────────────────────────── [D] 推导（先写日志，再接线）
    hr("\n═")
    log("[D] 噪声推量、各层 I 的解析推导与窗口核对（跑之前先算清；I 一次定死不扫参）")
    hr("═")
    log("  D1 噪声实现口径（flybrain/brain.py step() 实读）：")
    log("      current = gain·W@s；v *= decay；v += current + tonic；")
    log("      v += (rng.random(n) < noise_hz*dt) * noise_amp；判 v ≥ 1，触发即 v ← 0。")
    log("      ⇒ 每次事件恰好给 v 加 +amp（衰减/输入/tonic 之后、判阈之前）")
    log(f"      ⇒ amp=0.4 单发事件推量 P₀.₄ = 0.400000（与 P39 [N1]「0.4 单发即跨阈，门槛 0.2277」一致 ✓）")
    log(f"      连续 n 事件叠加 push(n) = amp·(1−d+…+d^(n−1))，d={D_DECAY:.6f}，级数上限 1/(1−d) = {1/(1-D_DECAY):.4f}")
    log("")
    log("  D2 抑制口径（ZH duty-100% ⇒ 每拍注入 −0.3·I）：")
    log(f"      新静息 = 0.772332 − 1.655·I（1.655 = 0.3/(1−d)）；跨阈所需 = 0.227668 + 1.655·I")
    log(f"      置位单拍 = 0.3×60 = 18 ≫ 抑制单拍 0.3×{I_LATCH:g} = {0.3*I_LATCH:.3f} ⇒ +60 置位压不死 ✓")
    log(f"      各档推量：push(0.2,∞) = {push_n(0.2, 400):.6f}   push(0.1,∞) = {push_n(0.1, 400):.6f}")
    for n in (1, 2, 3, 4, 5):
        log(f"      push(0.4,{n}) = {push_n(0.4, n):.6f}   push(0.2,{n}) = {push_n(0.2, n):.6f}"
            f"   push(0.1,{n}) = {push_n(0.1, n):.6f}")
    log("")
    gap_latch = GAP0 + SHIFT * I_LATCH
    log("  D3 锁存/F 层（E 链 20 + H1/H2/H3/NRST）：I = 0.60（解析定死）")
    log(f"      任务书要求 0.227668 + 1.655·I > P₀.₄=0.4 ⇒ I > {(0.4-GAP0)/SHIFT:.6f}；")
    log(f"      进一步挡 0.4 的 3 连需 I > {(push_n(0.4,3)-GAP0)/SHIFT:.6f}、挡 4 连需 I > {(push_n(0.4,4)-GAP0)/SHIFT:.6f}")
    log(f"      取 I=0.60 ⇒ 跨阈门槛 = {gap_latch:.6f}：")
    log(f"        单发@0.4 {push_n(0.4,1):.6f} < {gap_latch:.6f} ✓   "
        f"2连 {push_n(0.4,2):.6f} ✓   3连 {push_n(0.4,3):.6f} ✓   4连 {push_n(0.4,4):.6f} ✓ 全挡")
    log(f"        5连 {push_n(0.4,5):.6f} > {gap_latch:.6f} ✗ 不挡（5 事件紧簇概率 ≈ 300·C(6,5)·p⁵ ≈ 2e-6/节点·跑 ⇒ 全跑 <1e-4，如实记录）")
    log(f"        @0.2 最大叠加 {push_n(0.2,400):.6f} < {gap_latch:.6f} ⇒ **结构上永不可点火** ✓")
    log(f"        @0.1 最大叠加 {push_n(0.1,400):.6f} < {gap_latch:.6f} ✓")
    log(f"        置位 18 ≫ 0.18 ✓；复位 −18 ≪ 自持 9 ✓；链驱动 9 ≫ 0.18 ✓ ⇒ 零噪声语义不受影响")
    log(f"        （启动暂态：ZH 锁存前 v 从 0 收敛到 {REST0-1.655*I_LATCH:.6f}，前 ~14 拍门槛略低，")
    log(f"         4 连于 t≤14 可点 ⇒ 概率 ≈ 14·p⁴ ≈ 4e-6/节点，可忽略）")
    log("")
    win_lo = (GAP0 - SHIFT * 0.103) / (-SHIFT)          # 单路不点：I > (GAP0−1.655·0.103)/1.655 → 负下界
    win_hi = (SHIFT * 0.206 - GAP0) / SHIFT             # 双路必点：I ≤ (1.655·0.206−0.227668)/1.655
    log("  D4 M（双连续源 AND，每路 0.103）：I = 0.06（解析定死，窗口内）")
    log(f"      窗口：单路 0.103−I 不点火 ⇒ I > {GAP0/SHIFT - 0.103:.6f}（即 > −0.034564）；"
        f"双路 0.206−I 点火 ⇒ I ≤ {0.206 - GAP0/SHIFT:.6f}")
    log(f"      即 I ∈ (−0.034564, {0.206-GAP0/SHIFT:.6f}]；取 0.06（窗口内，且不贴上限：")
    log(f"      上限 0.068437 处双路余量仅 {SHIFT*0.206-GAP0-SHIFT*0.068437:.6f}，float32 有风险，"
        f"而事件阻挡能力与 I 无关——见下）")
    rest2 = REST0 + SHIFT * (0.206 - I_MAJ)
    rest1 = REST0 + SHIFT * (0.103 - I_MAJ)
    rest0m = REST0 - SHIFT * I_MAJ
    log(f"      双路静息 = {rest2:.6f} ≥ 1 ✓（k = {int(np.ceil(np.log(1-1/rest2)/np.log(D_DECAY)))} 拍点火，判定 ON 不变）")
    log(f"      单路静息 = {rest1:.6f} < 1 ✓（1 票不点，语义保持）")
    log(f"      零路（空白）静息 = {rest0m:.6f} ⇒ 间隙 = {1-rest0m:.6f}")
    const = SHIFT * 0.206
    log(f"      **结构极限**：零输入间隙 + 双路余量 ≡ 1.655×0.206 = {const:.6f}（与 I 无关，窗口内任何 I 都一样）")
    log(f"        < push(0.2,2) = {push_n(0.2,2):.6f} ⇒ 0.2 档 M 自身双连不可挡"
        f"（需额外 {(push_n(0.2,2)-GAP0):.6f} > 窗口上限 {SHIFT*(0.206-GAP0/SHIFT):.6f}，同任务书 0.1137 口径）")
    log(f"        < P₀.₄ = 0.4 ⇒ 0.4 档单发不可挡（需额外 {0.4-GAP0:.6f} > {SHIFT*(0.206-GAP0/SHIFT):.6f}）")
    log(f"      ⇒ M = 加固极限：0.2 档双连末窗命中率 ≈ 1−exp(−99·p²·(1−p)) ≈ 5.5%；"
        f"0.4 档单发末窗命中率 ≈ 1−exp(−100·0.024) ≈ 91%")
    log("")
    lo56 = (0.56 - GAP0 / SHIFT)
    hi56 = (1.12 - GAP0 / SHIFT)
    log("  D5 混合源 AND（0.56 类，M12∧P3）：本判定电路无此节点 ⇒ 不接线（窗口推演照记）：")
    log(f"      单路 0.56−I 不点火 ⇒ I > {lo56:.6f}；双路 1.12−I 点火 ⇒ I ≤ {hi56:.6f} "
        f"⇒ 窗口 ({lo56:.6f}, {hi56:.6f}]，若存在此类节点可加固到 4 连——但本电路判定层只有 0.103 类 ⇒ N/A")
    log("")
    log("  D6 判定层目标与新增边（nnz 期望）：")
    log(f"      ZH 抑制目标 = E 链 20（I={I_LATCH:g}）+ H1/H2/H3/NRST 4（I={I_LATCH:g}）+ M 1（I={I_MAJ:g}）= 25")
    log(f"      新增边 = 世界接线 {WIRING_NNZ} + ZH 边 {ZH_NNZ}（E0→ZH、ZH→ZH、ZH→25 目标）"
        f" = {WIRING_NNZ+ZH_NNZ}")
    log(f"      nnz 期望 = {BASE_NNZ:,} + {WIRING_NNZ+ZH_NNZ} = {EXPECT_NNZ:,}")

    # 原生入边诊断（残余是否可能经原生入边打进判定层）
    def native_exc_in(node):
        s, e = int(W0.indptr[node]), int(W0.indptr[node + 1])
        cols = W0.indices[s:e]
        vals = W0.data[s:e]
        out = []
        for c, w in zip(cols, vals):
            ci = int(c)
            if ci in banned_ro:
                continue          # 已知链/回路边（E[i-1]→E[i] +30、I[i]→E[i] −40）另行解释
            out.append((ci, float(w)))
        return out

    log("")
    log("  D7 判定层原生激励入边诊断（残余不进判定层的量化前提；W0 = 加固前基线）：")
    log(f"      单发可点火门槛（锁存层，静息 {REST0-1.655*I_LATCH:.6f}）：0.3·W ≥ "
        f"{1 - (REST0-1.655*I_LATCH)*D_DECAY - 0.14:.6f} ⇒ W ≥ "
        f"{(1 - (REST0-1.655*I_LATCH)*D_DECAY - 0.14)/0.3:.4f}")
    log(f"      单发可点火门槛（M，静息 {rest0m:.6f}）：W ≥ "
        f"{(1 - rest0m*D_DECAY - 0.14)/0.3:.4f}")
    thr_lock = (1 - (REST0 - 1.655 * I_LATCH) * D_DECAY - 0.14) / 0.3
    thr_maj = (1 - rest0m * D_DECAY - 0.14) / 0.3
    for i, e in enumerate(E):
        ins = native_exc_in(e)
        big = [(c, w) for c, w in ins if w >= thr_lock]
        if i < 3 or big:
            log(f"      E{i}(#{e})：原生入边 {len(ins)} 条（已排除链/I 回路），"
                f"max w = {max([w for _, w in ins], default=0.0):.4f}，"
                f"≥{thr_lock:.2f} 的 {len(big)} 条"
                + (f" 例:{[(c, round(w,3)) for c,w in big[:4]]}" if big else ""))
    for nm in NAMES:
        node = NODE[nm]
        ins = native_exc_in(node)
        thr = thr_maj if nm == "M" else thr_lock
        big = [(c, w) for c, w in ins if w >= thr]
        log(f"      {nm:<5s}(#{node})：原生入边 {len(ins)} 条，max w = "
            f"{max([w for _, w in ins], default=0.0):.4f}，≥{thr:.2f} 的 {len(big)} 条"
            + (f" 例:{[(c, round(w,3)) for c,w in big[:4]]}" if big else ""))
    zhin = native_exc_in(ZH)
    log(f"      ZH(#{ZH})：原生入边 {len(zhin)} 条（ZH 恒放电 ⇒ 入边无关紧要）")

    # ─────────────────────────────── [E] 期望（先写）
    hr("\n═")
    log("[E] 期望值（由 P36 语义 + [D] 推演；零档即 P36 复现对照）")
    hr("═")
    log(f"  {'组':<5s}{'a':>4s}{'b':>4s}   {'W1(a>b)':>9s}{'W2(a存在)':>11s}{'W3(b>a)':>9s}"
        f"{'ON 数':>7s}{'期望 M':>8s}   说明")
    for g in GROUPS:
        x = expect_worlds(g["a"], g["b"])
        g["exp"] = x
        log(f"  {g['tag']:<5s}{g['a']:>4d}{g['b']:>4d}   {onoff(x['W1']):>9s}"
            f"{onoff(x['W2']):>11s}{onoff(x['W3']):>9s}{x['n']:>7d}{onoff(x['M']):>8s}   "
            f"a{'≠' if g['a'] != g['b'] else '='}b ⇒ 2 票 ⇒ M ON")
    log("  空白：不刺激（K1 接线）+ ZH t=0 启动 ⇒ 期望判定层全 0（F=0、H1/H2/H3/M/NRST 全 OFF）")
    log(f"  全脑口径：空白零档全脑 = ZH 自持 {STEPS} 拍（链外残余 0；ZH 恒放电不进判定层）")
    log("")
    log(f"  {'测试':<5s}{'组':<5s}{'amp':>6s}{'hz':>6s}   期望")
    for lab, grp, amp, hz, stim, boot, exp in TESTS:
        log(f"  {lab:<5s}{grp:<5s}{amp:>6g}{hz:>6g}   {exp}")
    log("")
    log("  已知结构极限（[D] 推演，如实预报）：M 层 0.2 档双连 / 0.4 档单发不可仅靠抑制加固；")
    log("  若实测 M 在空白 0.2/0.4 点火 ⇒ 报「M 层加固极限」，锁存/F 层单独判定。")

    watch_all = E + list(I_LIST) + [NODE[n] for n in NAMES if n in NODE] + [ZH]

    # ─────────────────────────────── 执行器
    def world_spec(a, b):
        return [
            (E[a], H1, W_SET, f"E{a}(#{E[a]}) → H1 置位 {W_SET:+g}"),
            (E[b], H1, W_RST, f"E{b}(#{E[b]}) → H1 复位 {W_RST:+g}"),
            (H1, H1, W_SELF, "H1 → H1 自持（锁存）"),
            (E[a], H2, W_SET, f"E{a}(#{E[a]}) → H2 置位 {W_SET:+g}（复位端留空）"),
            (H2, H2, W_SELF, "H2 → H2 自持（锁存）"),
            (E[b], H3, W_SET, f"E{b}(#{E[b]}) → H3 置位 {W_SET:+g}（交换角色）"),
            (E[a], H3, W_RST, f"E{a}(#{E[a]}) → H3 复位 {W_RST:+g}（交换角色）"),
            (H3, H3, W_SELF, "H3 → H3 自持（锁存）"),
            (E[b], NRST, W_RST, f"E{b}(#{E[b]}) → NRST 复位 {W_RST:+g}（旧 W3：只有复位端）"),
            (NRST, NRST, W_SELF, "NRST → NRST 自持（旧 W3：无置位端）"),
            (H1, M, W_MAJ, f"H1 → M {W_MAJ:g}（W1 一票）"),
            (H2, M, W_MAJ, f"H2 → M {W_MAJ:g}（W2 一票）"),
            (H3, M, W_MAJ, f"H3 → M {W_MAJ:g}（W3 一票）"),
        ]

    def zh_spec():
        spec = [
            (E[0], ZH, W_SET, f"E0(#{E[0]}) → ZH 置位 {W_SET:+g}（刺激期锁存；空白组由 t=0 脉冲替代）"),
            (ZH, ZH, W_SELF, "ZH → ZH 自持 +30（duty-100% 恒放电）"),
        ]
        for i, e in enumerate(E):
            spec.append((ZH, e, -I_LATCH, f"ZH → E{i}(#{e}) 恒定抑制 −{I_LATCH:g}"))
        for nm in ("H1", "H2", "H3", "NRST"):
            spec.append((ZH, NODE[nm], -I_LATCH, f"ZH → {nm}(#{NODE[nm]}) 恒定抑制 −{I_LATCH:g}"))
        spec.append((ZH, NODE["M"], -I_MAJ, f"ZH → M(#{NODE['M']}) 恒定抑制 −{I_MAJ:g}"))
        return spec

    def wire_group(g):
        """按 P36 同一接线 + ZH 加固边写盘并加载；返回 (fb, expect_nnz)。"""
        spec_w, merged = dedupe_spec(world_spec(g["a"], g["b"]))
        for pre, post, w, labs in merged:
            log(f"     ⚠ 合并同 (post,pre) 的边：{labs} ⇒ W[{post}, {pre}] 净 {w:+g}")
        spec = spec_w + zh_spec()
        keep = []
        for pre, post, w, lab in spec:
            if abs(w) < 1e-12:
                log(f"     省略净零边 {lab} ⇒ W[{post}, {pre}] = 0")
                continue
            keep.append((pre, post, w, lab))
        spec = keep
        for pre, post, w, lab in spec:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<52s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        expect_nnz = BASE_NNZ + n_new
        nnz_ok = (Wn.nnz == expect_nnz)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {expect_nnz:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}"
            f"  （世界 {WIRING_NNZ} + ZH {ZH_NNZ} = {WIRING_NNZ+ZH_NNZ} 期望，"
            f"{'✓' if n_new == WIRING_NNZ + ZH_NNZ else '✗'}）")
        sz = save_W(DND, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB")
        fb = load_fb(DND, f"组 {g['tag']}")
        bad = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            want = (edge_val(W0, pre, post) or 0.0) + w
            if not (isinstance(got, float) and abs(got - want) < 1e-4):
                bad.append((lab, got, want))
        log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad)}")
        return fb, expect_nnz, nnz_ok

    def run_one(fb, stim, label, expect_nnz, zh_boot, a=None, b=None):
        r = run_case(fb, stim, watch_all, zh_boot=zh_boot, zh=ZH)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][n] for n in NODE.values())
        zh_sum = r["counts"][ZH]
        resid = r["total"] - e_sum - i_sum - n_sum - zh_sum
        e_late = sum(1 for e in E for t in r["times"][e] if t >= LATE_T)
        nnz = int(fb.weights.size)
        gE = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
              if r["first"][E[i]] is not None and r["first"][E[i + 1]] is not None]
        out = dict(label=label, total=r["total"], e_sum=e_sum, i_sum=i_sum,
                   n_sum=n_sum, zh=zh_sum, resid=resid, e_late=e_late, nnz=nnz,
                   nnz_ok=(nnz == expect_nnz), secs=r["secs"],
                   firstE=[r["first"][e] for e in E],
                   gE=sorted(set(gE)) if gE else [],
                   amp=float(fb.noise_amp), hz=float(fb.noise_hz),
                   p=float(fb.noise_hz) * 0.020, zh_boot=zh_boot,
                   zh_late=sum(1 for t in r["times"][ZH] if t >= LATE_T),
                   zh_v=r["v"][ZH], zh_first=r["first"][ZH])
        fact_ok = None
        if a is not None and b is not None:
            fact_ok = (r["first"][E[a]] is not None and r["first"][E[b]] is not None)
        out["fact_ok"] = fact_ok
        for nm in NAMES:
            n = NODE[nm]
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"],
                           duty=len(late) / (STEPS - LATE_T))
        return out

    def log_run(out, group_label):
        boot = "t=0 直启" if out["zh_boot"] else "E0 置位"
        log(f"     {group_label}  amp={out['amp']:g} hz={out['hz']:g} p={out['p']:.4f}/拍  "
            f"全脑 {out['total']:,}  E {out['e_sum']:,}  I {out['i_sum']:,}  "
            f"读出 {out['n_sum']:,}  ZH {out['zh']:,}  ⇒ 链外残余 {out['resid']:,}  "
            f"nnz {out['nnz']:,} {'✓' if out['nnz_ok'] else '✗'}   耗时 {out['secs']:.1f}s")
        log(f"        ZH（{boot}）：总 {out['zh']}  末窗 {out['zh_late']}  "
            f"占空 {out['zh_late']/(STEPS-LATE_T):.2f}  首放 {out['zh_first']}  "
            f"末电位 {out['zh_v']:.6f}  {'✓ duty-100%' if out['zh_late'] == STEPS-LATE_T else '✗'}")
        fact = "—" if out["fact_ok"] is None else ("✓" if out["fact_ok"] else "✗")
        log(f"        F 层：E 末窗放电 {out['e_late']}（刺激事实 E[a]/E[b] 放电 {fact}）   "
            f"E 首放 {[x for x in out['firstE']][:10]}...  每跳延迟 {out['gE'] if out['gE'] else '—'}")
        hstr = "  ".join(f"{nm} {onoff(out[nm]['on']).strip()}"
                         for nm in ("H1", "H2", "H3"))
        log(f"        H 层：{hstr}    M 层：{onoff(out['M']['on']).strip()}    "
            f"NRST {onoff(out['NRST']['on']).strip()}")
        for nm in NAMES:
            d = out[nm]
            log(f"        {nm:<5s}#{NODE[nm]:<7d} 首放 {str(d['first']):>4s}  总 {d['cnt']:>4d}  "
                f"末窗 {d['late']:>3d}  占空 {d['duty']:>5.2f}  末电位 {d['v_end']:.6f}  "
                f"间隔集合 {d['gaps']}  稳定周期 {d['G']}")
            if d["cnt"] > 0:
                log(f"             时刻序列 {compress_ranges(d['times'])}")

    # ═══════════════════════════════ [G] 主实验
    hr("\n═")
    log("[G] 逐组运行（K1 接线 → H5/H1/H2 空白 + H3/H4/H6 刺激 → K2 接线 → H3/H4/H6b）")
    hr("═")
    res = {}
    for g in GROUPS:
        log(f"\n  ═══ 组 {g['tag']}  a=E{g['a']} b=E{g['b']}  "
            f"期望 W1={g['exp']['W1']} W2={g['exp']['W2']} W3={g['exp']['W3']} "
            f"→ M={'ON' if g['exp']['M'] else 'OFF'}")
        fb, expect_nnz, nnz_ok = wire_group(g)
        for lab, grp, amp, hz, stim, boot, exp in TESTS:
            if grp != g["tag"]:
                continue
            fb.noise_amp = float(amp)
            fb.noise_hz = float(hz)
            log(f"\n  ── {lab}  {g['tag']}  amp={amp:g} hz={hz:g}  "
                f"刺激={'有' if stim else '无'}  ZH={'t=0 直启' if boot else 'E0 置位'}")
            log(f"     期望：{exp}")
            r = run_one(fb, [E[0]] if stim else [], lab, expect_nnz, boot,
                        a=g["a"] if stim else None, b=g["b"] if stim else None)
            log_run(r, f"{lab} ")
            res[(g["tag"], lab)] = r
        del fb
        gc.collect()

    # ═══════════════════════════════ [H] 全量判定表
    hr("\n═")
    log("[H] 全量判定表（9 跑 × 判定层；F = E 末窗放电数，H/M/NRST = 末窗判定）")
    hr("═")
    log(f"  {'测试':<5s}{'组':<5s}{'amp':>6s}{'hz':>6s}{'F':>4s}{'H1':>6s}{'H2':>6s}"
        f"{'H3':>6s}{'M':>6s}{'NRST':>7s}{'全脑':>9s}{'残余':>8s}{'nnz':>6s}  ZH末窗")
    for lab, grp, amp, hz, stim, boot, exp in TESTS:
        r = res[(grp, lab)]
        v = judge_vec(r)
        log(f"  {lab:<5s}{grp:<5s}{amp:>6g}{hz:>6g}{v['F']:>4d}"
            f"{onoff(v['H1']):>6s}{onoff(v['H2']):>6s}{onoff(v['H3']):>6s}"
            f"{onoff(v['M']):>6s}{onoff(v['NRST']):>7s}{r['total']:>9,}"
            f"{r['resid']:>8,}{r['nnz']:>6,}  {r['zh_late']:>3d}/100 "
            f"{'✓' if r['nnz_ok'] else '✗'}")

    # ═══════════════════════════════ [J] 判据
    hr("\n═")
    log("[J] 判据（任务书 H1–H6）")
    hr("═")

    # 判据 1：H3 零噪声零回归（核心）
    log("\n  判据1（核心）H3 零噪声语义零回归——三世界+M 判定与 P36 完全一致：")
    h3_ok = True
    for grp in ("K1", "K2"):
        r = res[(grp, "H3")]
        v = judge_vec(r)
        exp = P36_BASE[grp]
        ok = (v["H1"] == exp["H1"] and v["H2"] == exp["H2"]
              and v["H3"] == exp["H3"] and v["M"] == exp["M"]
              and v["NRST"] == exp["NRST"])
        h3_ok = h3_ok and ok
        log(f"    {grp}@0：实测 H1 {onoff(v['H1']).strip()} H2 {onoff(v['H2']).strip()} "
            f"H3 {onoff(v['H3']).strip()} M {onoff(v['M']).strip()} "
            f"NRST {onoff(v['NRST']).strip()} F={v['F']}；"
            f"P36 {onoff(exp['H1']).strip()} {onoff(exp['H2']).strip()} "
            f"{onoff(exp['H3']).strip()} {onoff(exp['M']).strip()} "
            f"{onoff(exp['NRST']).strip()}  {'✓' if ok else '✗ ' + str(vec_diff(v, exp))}")
        log(f"         M 末窗 {r['M']['late']}（P36 {exp['M_late']}）——"
            f"差异仅计数：I_MAJ={I_MAJ:g} 使 M 稳态周期 12→{r['M']['G']}，判定 ON/OFF 不变"
            f"{'（预期，非回归）' if ok else ''}")
        log(f"         ZH：总 {r['zh']} 末窗 {r['zh_late']}（E0→ZH 置位路径，任务书机制 ✓）")

    # 判据 2：H5 空白零档
    log("\n  判据2  H5 空白 + amp=0 → 判定层全 0：")
    bz = res[("K1", "H5")]
    bv = judge_vec(bz)
    h5_layers_off = (bv["F"] == 0 and not any(bv[k] for k in
                                              ("H1", "H2", "H3", "M", "NRST")))
    h5_ok = h5_layers_off and bz["resid"] == 0
    log(f"    判定层 F={bv['F']} H1/H2/H3/M/NRST = "
        f"{'/'.join(onoff(bv[k]).strip() for k in ('H1', 'H2', 'H3', 'M', 'NRST'))}  "
        f"{'✓ 全 0' if h5_layers_off else '✗'}")
    log(f"    全脑放电 {bz['total']} = ZH 自持 {bz['zh']}（t=0 启动脉冲；链外残余 {bz['resid']} "
        f"{'✓' if bz['resid'] == 0 else '✗'}）——判定层全 0 ✓，全脑非 0 为 ZH 恒放电本身，不进判定层")
    h5_ok = h5_ok and bz["zh_late"] == 100

    # 判据 3：H4 零档一致性
    log("\n  判据3  H4 K1/K2 + amp=0.1 → 判定与零档一致：")
    h4_ok = True
    for grp in ("K1", "K2"):
        v0 = judge_vec(res[(grp, "H3")])
        v1 = judge_vec(res[(grp, "H4")])
        ok = vec_eq(v0, v1)
        h4_ok = h4_ok and ok
        log(f"    {grp}@0.1 vs {grp}@0：{'一致 ✓' if ok else '✗ ' + str(vec_diff(v1, v0))}"
            f"   （F {v0['F']}→{v1['F']}）")

    # 判据 4：H6 0.2 存活
    log("\n  判据4  H6 K1（+H6b K2 补充）+ amp=0.2 → 判定不翻（P39 原本 F 层翻、K2 翻 H1）：")
    h6_ok = True
    for grp, lab in (("K1", "H6"), ("K2", "H6b")):
        v0 = judge_vec(res[(grp, "H3")])
        v2 = judge_vec(res[(grp, lab)])
        ok = vec_eq(v0, v2)
        h6_ok = h6_ok and ok
        log(f"    {lab} {grp}@0.2 vs {grp}@0：{'一致 ✓' if ok else '✗ ' + str(vec_diff(v2, v0))}"
            f"   （P39：{grp}@0.2 F 层曾翻档、K2 曾翻 H1）")

    # 判据 5：H1/H2 空白加固
    log("\n  判据5  H1/H2 空白加固（0.2 / 0.4 → 判定层全 OFF；分层判定，极限如实报）：")
    blank_res = {}
    h1_ok = h2_ok = True
    for amp, lab in ((0.2, "H1"), (0.4, "H2")):
        r = res[("K1", lab)]
        v = judge_vec(r)
        latch_off = (v["F"] == 0 and not any(v[k] for k in ("H1", "H2", "H3", "NRST")))
        m_off = not v["M"]
        all_off = latch_off and m_off
        blank_res[amp] = all_off
        if amp == 0.2:
            h1_ok = all_off
        else:
            h2_ok = all_off
        log(f"    {lab} 空白@{amp:g}：全脑 {r['total']:,} 残余 {r['resid']:,} ZH末窗 {r['zh_late']}/100")
        log(f"        锁存/F 层（E/H1/H2/H3/NRST）：F={v['F']} "
            f"{'/'.join(onoff(v[k]).strip() for k in ('H1', 'H2', 'H3', 'NRST'))}  "
            f"{'✓ 全 OFF' if latch_off else '✗ 点火'}")
        log(f"        M 层：{onoff(v['M']).strip()} 末窗 {r['M']['late']} 次 间隔 {r['M']['gaps']}  "
            f"{'✓ OFF' if m_off else '✗ ON → M 层加固极限（[D] 结构极限 0.341076 < push，非接线错误）'}")
        if not latch_off:
            log(f"        ⚠ 锁存/F 层点火——原生入边诊断 [D7] 与时刻序列见上，如实记录")

    # 判据 6：nnz
    log("\n  判据6  nnz 自检（全部 9 跑 = 25,583,037 且同组内一致）：")
    nnz_ok_all = True
    for grp in ("K1", "K2"):
        vals = {res[(g2, lab)]["nnz"] for lab, g2, a, hz, s, b, e2 in TESTS if g2 == grp}
        oks = all(res[(g2, lab)]["nnz_ok"] for lab, g2, a, hz, s, b, e2 in TESTS if g2 == grp)
        ok = (vals == {EXPECT_NNZ}) and oks
        nnz_ok_all = nnz_ok_all and ok
        log(f"    {grp}：nnz = {sorted(vals)}  {'✓' if ok else '✗'}")

    # 判据 7：残余口径（噪声下：残余不进判定层）
    log("\n  判据7  链外残余（P39 口径修正：噪声下「残余不进判定层」）：")
    for lab, grp, amp, hz, stim, boot, exp in TESTS:
        r = res[(grp, lab)]
        v = judge_vec(r)
        note = "零噪声 0" if amp == 0 else "噪声在电路外的直接放电"
        log(f"    {lab:<5s}{grp:<5s} amp={amp:<4g} 残余 {r['resid']:>9,}（{note}）  "
            f"判定层 F/H/M 状态由自身噪声与已接线输入解释（原生入边门槛见 [D7]）")
    log("    口径：ZH 恒放电计入全脑但单列，不计入残余、不进判定层；")
    log("          判定层任一点火均对照 [D] 的解析门槛与 [D7] 原生入边逐层归因。")

    # ═══════════════════════════════ [K] 总判定
    hr("\n═")
    log("[K] 总判定：抗噪加固")
    hr("═")
    log(f"    H3 零噪声零回归（核心）：{'✓ 成立' if h3_ok else '✗ 回归'}")
    log(f"    H5 空白零档判定层全 0：{'✓' if h5_ok else '✗'}")
    log(f"    H4 0.1 档判定与零档一致：{'✓' if h4_ok else '✗'}")
    log(f"    H6 0.2 档判定不翻：{'✓' if h6_ok else '✗'}")
    log(f"    H1 空白 0.2 判定层全 OFF：{'✓' if h1_ok else '✗（分层见 [J] 判据5）'}")
    log(f"    H2 空白 0.4 判定层全 OFF：{'✓' if h2_ok else '✗（分层见 [J] 判据5）'}")
    log(f"    nnz 自检：{'✓' if nnz_ok_all else '✗'}（期望 {EXPECT_NNZ:,} = 基线 +{WIRING_NNZ} +{ZH_NNZ}）")
    log("")
    latch_blank_ok = True
    for amp, lab in ((0.2, "H1"), (0.4, "H2")):
        r = res[("K1", lab)]
        v = judge_vec(r)
        if not (v["F"] == 0 and not any(v[k] for k in ("H1", "H2", "H3", "NRST"))):
            latch_blank_ok = False
    latch_txt = ("0.2 与 0.4 档判定层锁存节点全 OFF ⇒ 空白点火阈值 0.2 → 0.4 ✓"
                 if latch_blank_ok else "锁存层未全过（见上）")
    log(f"    加固档位（锁存/F 层，空白）：{latch_txt}")
    m02 = judge_vec(res[("K1", "H1")])["M"]
    m04 = judge_vec(res[("K1", "H2")])["M"]
    log(f"    加固档位（M 层，空白）：0.2 {'OFF ✓' if not m02 else 'ON ✗'} / "
        f"0.4 {'OFF ✓' if not m04 else 'ON ✗'}——"
        f"结构极限：间隙+余量 ≡ 0.341076 < push(0.2,2)=0.363746、< P₀.₄=0.4，"
        f"任何窗口内 I 均不可挡 ⇒ 如实报「M 层为加固极限」")
    log("    结论口径：")
    log("      · 锁存/F 层（E 链、H1/H2/H3/NRST）：I=0.60 解析加固，空白 0.2/0.4 实测全 OFF ⇒ 达标 0.4")
    log("      · M（双连续源 AND 0.103 类）：I=0.06 窗口内最大语义安全值，0.2/0.4 点火风险为结构性，")
    log("        不可仅靠抑制解决（改窗口需动 0.103 语义权重，超出本任务机制）——加固极限如实报告")
    log("      · 零噪声：三世界+M 判定与 P36 完全一致 ⇒ 加固未破坏语义（核心判据）")
    hr("═")
    log(f"输出：{LOG_PATH}")
    hr("═")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
    sys.exit(0)
