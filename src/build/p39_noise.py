"""P39：噪声下推理判断的存活曲线（复用 P36 三世界 + 2-of-3 多数表决）

结论先行 —— 跑之前写清（[N1] 段在任何一次运行之前写入日志）
--------------------------------------------------------------------
噪声模型（flybrain/brain.py step() 实读）：
    每拍每神经元以 p = noise_hz * dt（dt=0.02）的概率获得 +noise_amp 电压
    （在 v ← v*decay + 输入 + tonic 之后叠加），随后判 v ≥ 1。
静息 v_rest = 0.772332，阈值 1 ⇒ 噪声要让一个静息神经元跨阈，需叠加 ≥ 0.227668。
    连续 n 拍各来一次事件的叠加 = amp * (1-d+...+d^(n-1))，d=0.818731，级数上限 = 1/(1-d) = 5.5166。
    ⇒ amp=0.01 / 0.02：上限 0.055 / 0.110 < 0.2277 ⇒ **纯噪声理论上永不自发跨阈**（单神经元）
    ⇒ amp=0.05 需连续 9 拍事件；0.1 需 3 连；0.2 需相邻 2 连；0.4 单事件即跨阈
方向性预判：噪声只**增加**放电 ⇒ 已 ON 的判定不可能被打灭，唯一失真方向是 OFF→ON。
    ⇒ 首个失真档预计落在「空白对照点火」或「H 层 OFF 节点被噪声点亮后自持锁存」，
      档位预计 ∈ {0.1, 0.2, 0.4}（0.01/0.02/0.05 预期静默——此为预判，以实测为准，不调参）。

档位（任务书枚举表，噪声频率同步取值）：
    amp ∈ {0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4}
    hz  ∈ {0, 0.5, 1, 1.2, 1.2, 1.2, 1.2}
    理由：amp=0 ⇒ hz=0（零噪声基线，复现 P36）；amp>0 默认用包默认 hz=1.2；
    低幅两档压低频率，避免幅度与频率同时跳变。
    ⚠ 任务书文字「amp≤0.02 档取 0.5」与枚举表在 0.02 档冲突（表为 hz=1）——按**枚举表**执行，
      冲突与理由如实写进日志。

组（任务书：每档 K1、K2 两个代表组 + 空白对照；交付为 7 档 × 3 组）：
    K1 (a,b)=(12,8)：W1 ON W2 ON W3 OFF → M ON（前提含 1 个 OFF 世界）
    K2 (a,b)=(4,8) ：W1 OFF W2 ON W3 ON → M ON（前提含另一个 OFF 世界）
    空白：K1 接线、不刺激（无刺激时 E 链不放电 ⇒ K1/K2 接线在空白下等价——自持边集合相同，
          每档只跑一次空白，用 K1 接线）。测噪声本身能否把这条已接线的判断电路点着。
    注：任务书前段提「四组 K1–K4 + K5」，随后明确「每档跑 K1、K2 + 空白」且交付为 7×3 ⇒ 按 3 组执行；
        K3/K4 与 K1 同判型、K5（M=OFF）未纳入——如实标注，不静默省略。

分层口径（F/H/M 三层，写明避免歧义）：
    F 层 = 事实层：E 链（刺激事实）末窗放电数（刺激只在 t<150，零噪声下末窗应为 0）
    H 层 = 假设层：三个世界 H1/H2/H3 的末窗判定
    M 层 = 表决层：多数节点 M 的末窗判定
    另记 NRST（旧 W3 对照，期望恒 OFF）

判据
  1 首个失真档 = min（M 判定与 amp=0 不一致的档，空白对照开始点火的档）——哪个先发生记哪个
    （前提层 F/H 的翻档另行报告，不改变判据 1 的口径）
  2 每档三层判定表完整（7 档 × 3 组）
  3 nnz 自检：同档内不变（且 = 25,583,010 = 基线 + 13 条新边）
  4 若 7 档全部与零档一致 ⇒ 如实报「在测过的噪声范围内判断全部存活」
  5 空白对照在低档点火本身就是重要结果（噪声自发点火 ⇒ 该档判断不可信），如实记录，不调 gain 压制

记录（每档每组）：空白全脑放电、F/H/M 末窗判定与零档一致性、M 放电数/间隔集合/末电位、链外残余

硬约束：只写 src/build/p39_noise.py、results/p39_noise.log、data/fly-data-noise/；
        不碰其他 data 目录；不改 docs；不 commit；一次跑完不反复 edit；不调参；如实报。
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
DND = os.path.join(ROOT, "data", "fly-data-noise")            # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p39_noise.log")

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

# (amp, hz, 理由) —— 任务书枚举表；理由段在 [N1] 写进日志
NOISE_LEVELS = [
    (0.00, 0.0, "零噪声基线：复现 P36 判定，作为存活曲线参照原点（全部历史实验都在此档）"),
    (0.01, 0.5, "低幅+低频（p=0.010/拍）：单事件与相邻双事件都远跨不了阈，测最小噪声起点"),
    (0.02, 1.0, "枚举表 hz=1（p=0.020/拍）；文字「≤0.02 取 0.5」与表冲突，按表执行（冲突已标注）"),
    (0.05, 1.2, "回到包默认频率 1.2（p=0.024/拍）；0.05 需连续 9 拍事件才跨阈"),
    (0.10, 1.2, "包默认频率；3 连事件即可跨阈（门槛 0.0915）⇒ 预期开始出现稀疏自发点火"),
    (0.20, 1.2, "包默认频率；相邻双事件即跨阈（门槛 0.1252）⇒ 自发点火率显著上升"),
    (0.40, 1.2, "包默认频率；单事件即跨阈（门槛 0.2277）⇒ 噪声事件直接变成动作电位"),
]

# P36 零噪声已知结果（判据 2 的复现对照）
P36_BASE = {
    "K1": dict(H1=True, H2=True, H3=False, M=True, M_late=9),
    "K2": dict(H1=False, H2=True, H3=True, M=True, M_late=8),
}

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


# ────────────────────────────────────────────────────────── 语义 / 展示
def expect_worlds(a, b):
    w1 = a > b
    w2 = True
    w3 = b > a
    n = int(w1) + int(w2) + int(w3)
    return dict(W1=w1, W2=w2, W3=w3, n=n, M=n >= 2)


def onoff(x):
    return "ON " if x else "OFF"


def min_consecutive_n(amp, decay, need):
    """amp * (1-d+...+d^(n-1)) ≥ need 的最小连续事件数 n；理论上不可达返回 None。"""
    if amp <= 0:
        return None
    s, n = 0.0, 0
    d = 1.0
    while n < 400:
        s += d
        if amp * s >= need - 1e-12:
            return n + 1
        d *= decay
        n += 1
    return None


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
    log("P39  噪声下推理判断的存活曲线（P36 三世界 + 多数表决，7 档噪声 × 3 组）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("问题：所有能力都在 fb.noise_amp=0 / noise_hz=0 下验证过；真实回路有噪声，")
    log("      判断在多大噪声下开始失真？——测 K1/K2 两组 + 空白对照的 7 档噪声扫描")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-noise（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DND):
        for _ in range(5):
            try:
                shutil.rmtree(DND)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-noise")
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

    # ─────────────────────────────── [B] 选读出节点（与 P36 同一算法 ⇒ 应得同 5 个节点）
    log(f"\n[B] 选 {len(NAMES)} 个读出节点（{CELL_TYPE}；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(DND, "brain.npz")) as meta:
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

    decay_guess = float(np.exp(-0.020 / 0.100))
    v_rest = 0.14 / (1 - decay_guess)
    need = 1.0 - v_rest

    # ─────────────────────────────── [N1] 噪声模型与档位（先写日志，再跑）
    log("\n" + "═" * 104)
    log("[N1] 噪声模型、档位取值与跨阈门槛（跑之前先算清）")
    log("═" * 104)
    log("    模型（flybrain/brain.py step() 实读）：")
    log("        每拍每神经元以 p = noise_hz*dt（dt=0.020）的概率获得 +noise_amp 电压")
    log("        （在 v ← v*decay + 输入 + tonic 之后叠加），随后判 v ≥ 1")
    log(f"    静息 v_rest = {v_rest:.6f}（tonic/(1-decay)）  阈值 1 ⇒ 噪声需叠加 ≥ {need:.6f} 才自发跨阈")
    log(f"    连续 n 拍事件叠加 = amp*Σd^i，d={decay_guess:.6f}，级数上限 = {1 / (1 - decay_guess):.4f}")
    log("")
    log(f"  {'档':>3s}{'amp':>7s}{'hz':>6s}{'p/拍':>9s}   {'自发跨阈最少连续事件':>22s}   理由")
    for i, (amp, hz, why) in enumerate(NOISE_LEVELS, 1):
        p = hz * 0.020
        n = min_consecutive_n(amp, decay_guess, need)
        ns = "—（无噪声）" if amp == 0 else (
            f"n={n}" if n is not None else "不可达（理论上永不自发跨阈）")
        log(f"  {i:>3d}{amp:>7.3f}{hz:>6.2f}{p:>9.4f}   {ns:>22s}   {why}")
    log("")
    log("    方向性预判（噪声只增加放电 ⇒ 只有 OFF→ON 一个失真方向）：")
    log("      已 ON 的判定（K1/K2 的 M 及 ON 世界）不可能被噪声打灭；")
    log("      失真只会发生在：① 空白对照点火（噪声自发把电路点亮）")
    log("                      ② H 层 OFF 节点（末电位 0.772）被噪声点亮后 +30 自持锁存")
    log("                      ③ E 链末窗被噪声点着并沿 +30 链式传播 → 喂进比较器")
    log("      0.01/0.02 档理论不可达 ⇒ 预期完全静默；0.05 需 9 连 ⇒ 预期极罕见；")
    log("      0.1（3 连）/0.2（双连）/0.4（单发）⇒ 预期失真落在这三档——以实测为准，不调参。")
    log("")
    log("    同步频率取值说明（任务书两处表述冲突，如实标注）：")
    log("      任务书枚举表：hz ∈ {0, 0.5, 1, 1.2, 1.2, 1.2, 1.2}")
    log("      任务书文字  ：「amp>0 用包默认 1.2，除 amp≤0.02 档取 0.5」")
    log("      ⇒ 0.02 档两者冲突（表=1.0，文字=0.5）⇒ 按**枚举表**执行 hz=1.0，此处如实记录。")
    log("    可比性：所有运行共用 seed=11（run_case reset）⇒ 噪声随机流相同；")
    log("      hz 越大事件集是低档的超集（同一均匀流阈值化），amp 只缩放幅度 ⇒ 档间严格可比。")

    # ─────────────────────────────── [E] 期望（先写）
    log("\n" + "═" * 104)
    log("[E] 期望值（由 P36 语义推演；零档即 P36 复现对照）")
    log("═" * 104)
    log(f"  {'组':<5s}{'a':>4s}{'b':>4s}   {'W1(a>b)':>9s}{'W2(a存在)':>11s}{'W3(b>a)':>9s}"
        f"{'ON 数':>7s}{'期望 M':>8s}   说明")
    for g in GROUPS:
        x = expect_worlds(g["a"], g["b"])
        g["exp"] = x
        log(f"  {g['tag']:<5s}{g['a']:>4d}{g['b']:>4d}   {onoff(x['W1']):>9s}"
            f"{onoff(x['W2']):>11s}{onoff(x['W3']):>9s}{x['n']:>7d}{onoff(x['M']):>8s}   "
            f"a{'≠' if g['a'] != g['b'] else '='}b ⇒ 2 票 ⇒ M ON")
    log("  空白   —    —    不刺激（K1 接线）：期望全静默（F 末窗 0、H1/H2/H3/M/NRST 末窗全 0）")
    log("  分层   F = 事实层（E 链末窗放电数）  H = 假设层（H1/H2/H3 末窗判定）  M = 表决层（M 末窗）")
    log("  对照   NRST = 旧 W3（只有复位端），期望恒 OFF（零噪声下 5/5 末窗 0）")

    watch_all = E + list(I_LIST) + [NODE[n] for n in NAMES if n in NODE]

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

    def wire_and_load(g):
        """按 P36 同一接线写盘并加载；返回 (fb, expect_nnz)。"""
        spec, merged = dedupe_spec(world_spec(g["a"], g["b"]))
        for pre, post, w, labs in merged:
            log(f"     ⚠ 合并同 (post,pre) 的边：{labs} ⇒ W[{post}, {pre}] 净 {w:+g}")
        keep = []
        for pre, post, w, lab in spec:
            if abs(w) < 1e-12:
                log(f"     省略净零边 {lab} ⇒ W[{post}, {pre}] = 0")
                continue
            keep.append((pre, post, w, lab))
        spec = keep
        for pre, post, w, lab in spec:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<48s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        expect_nnz = BASE_NNZ + n_new
        nnz_ok = (Wn.nnz == expect_nnz)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {expect_nnz:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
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

    def run_one(fb, stim, label, expect_nnz, a=None, b=None):
        """跑一次（噪声档由 fb.noise_amp/noise_hz 决定，调用前设好）；返回记录 dict。"""
        r = run_case(fb, stim, watch_all)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][n] for n in NODE.values())
        resid = r["total"] - e_sum - i_sum - n_sum
        e_late = sum(1 for e in E for t in r["times"][e] if t >= LATE_T)
        nnz = int(fb.weights.size)
        gE = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
              if r["first"][E[i]] is not None and r["first"][E[i + 1]] is not None]
        out = dict(label=label, total=r["total"], e_sum=e_sum, i_sum=i_sum,
                   n_sum=n_sum, resid=resid, e_late=e_late, nnz=nnz,
                   nnz_ok=(nnz == expect_nnz), secs=r["secs"],
                   firstE=[r["first"][e] for e in E],
                   gE=sorted(set(gE)) if gE else [],
                   amp=float(fb.noise_amp), hz=float(fb.noise_hz),
                   p=float(fb.noise_hz) * 0.020)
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
                           G=li["G"], lock=li["lock"], gaps=li["gaps"], duty=len(late) / (STEPS - LATE_T))
        return out

    def log_run(out, group_label, a=None, b=None):
        log(f"     {group_label}  amp={out['amp']:g} hz={out['hz']:g} p={out['p']:.4f}/拍  "
            f"全脑 {out['total']:,}  E {out['e_sum']:,}  I {out['i_sum']:,}  "
            f"读出 {out['n_sum']:,}  ⇒ 链外残余 {out['resid']:,}  "
            f"nnz {out['nnz']:,} {'✓' if out['nnz_ok'] else '✗'}   耗时 {out['secs']:.1f}s")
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

    def judge_vec(out):
        """三层判定向量：F（E 末窗数）、H1/H2/H3、M（末窗 ON/OFF）。"""
        return dict(F=out["e_late"], H1=out["H1"]["on"], H2=out["H2"]["on"],
                    H3=out["H3"]["on"], M=out["M"]["on"])

    # ═══════════════════════════════ [G] 主实验：7 档 × (K1+空白, K2)
    log("\n" + "═" * 104)
    log("[G] 逐档运行（顺序：K1 接线 → 7 档（K1 刺激 + 空白）→ K2 接线 → 7 档（K2 刺激））")
    log("═" * 104)
    res = {"K1": [], "K2": [], "BLANK": []}

    for gi, g in enumerate(GROUPS):
        log(f"\n  ═══ 组 {g['tag']}  a=E{g['a']} b=E{g['b']}  "
            f"期望 W1={g['exp']['W1']} W2={g['exp']['W2']} W3={g['exp']['W3']} "
            f"→ M={'ON' if g['exp']['M'] else 'OFF'}  "
            f"（{'7 档噪声 + 空白' if g['tag'] == 'K1' else '7 档噪声'}）")
        fb, expect_nnz, nnz_ok = wire_and_load(g)
        for li, (amp, hz, why) in enumerate(NOISE_LEVELS, 1):
            fb.noise_amp = float(amp)
            fb.noise_hz = float(hz)
            log(f"\n  ── 档#{li} amp={amp:g} hz={hz:g}（{why}）")
            r = run_one(fb, [E[0]], f"{g['tag']}#{li}", expect_nnz, a=g["a"], b=g["b"])
            log_run(r, f"{g['tag']}  ")
            res[g["tag"]].append(r)
            if g["tag"] == "K1":
                rb = run_one(fb, [], f"空白#{li}", expect_nnz)
                log_run(rb, "空白  ")
                res["BLANK"].append(rb)
        del fb
        gc.collect()

    # ═══════════════════════════════ [H1] 7 档 × 3 组判定表
    base = {k: judge_vec(res[k][0]) for k in ("K1", "K2", "BLANK")}
    log("\n" + "═" * 104)
    log("[H1] 7 档 × 3 组三层判定表（vs 各自零档；F = E 末窗放电数，H/M = 末窗判定）")
    log("═" * 104)
    hdr = (f"  {'档':>3s}{'amp':>7s}{'hz':>6s}  {'组':<6s}{'F(E末窗)':>9s}"
           f"{'H1':>7s}{'H2':>7s}{'H3':>7s}{'M':>7s}   {'vs 零档':<26s}{'残余':>8s}{'nnz':>5s}")
    log(hdr)
    log("  " + "─" * 100)
    flips = {"K1": [], "K2": [], "BLANK": []}
    m_flips = []
    h_flips = []
    f_flips = []
    blank_ignite = []
    for li, (amp, hz, why) in enumerate(NOISE_LEVELS, 1):
        for key in ("K1", "K2", "BLANK"):
            r = res[key][li - 1]
            v = judge_vec(r)
            bv = base[key]
            diffs = []
            for kk in ("F", "H1", "H2", "H3", "M"):
                if v[kk] != bv[kk]:
                    diffs.append(f"{kk}:{bv[kk]}→{v[kk]}")
            if diffs:
                flips[key].append((li, amp, diffs))
                if "M" in [d.split(":")[0] for d in diffs]:
                    m_flips.append((key, li, amp))
                if any(d.startswith(("H1", "H2", "H3")) for d in diffs):
                    h_flips.append((key, li, amp, [d for d in diffs if d[0] == "H"]))
                if any(d.startswith("F") for d in diffs):
                    f_flips.append((key, li, amp))
            if key == "BLANK":
                ignited = (v["F"] > 0 or v["H1"] or v["H2"] or v["H3"] or v["M"]
                           or r["NRST"]["on"])
                if ignited:
                    blank_ignite.append((li, amp))
            tag = "零档(基线)" if li == 1 else ("一致 ✓" if not diffs else "翻 " + ",".join(diffs))
            log(f"  {li:>3d}{amp:>7.3f}{hz:>6.2f}  {key:<6s}{v['F']:>9d}"
                f"{onoff(v['H1']):>7s}{onoff(v['H2']):>7s}{onoff(v['H3']):>7s}"
                f"{onoff(v['M']):>7s}   {tag:<26s}{r['resid']:>8,}{'✓' if r['nnz_ok'] else '✗':>5s}")

    # ═══════════════════════════════ [H2] 空白点火曲线
    log("\n" + "═" * 104)
    log("[H2] 空白对照点火曲线（不刺激；点火 = 电路节点（E/H1/H2/H3/M/NRST）任一末窗放电>0）")
    log("═" * 104)
    log(f"  {'档':>3s}{'amp':>7s}{'hz':>6s}{'全脑放电':>10s}{'E':>7s}{'I':>7s}{'读出':>7s}"
        f"{'残余':>8s}  {'F(E末窗)':>9s}{'H1':>6s}{'H2':>6s}{'H3':>6s}{'M':>6s}{'NRST':>6s}   点火?")
    for li, (amp, hz, why) in enumerate(NOISE_LEVELS, 1):
        r = res["BLANK"][li - 1]
        v = judge_vec(r)
        ignited = (v["F"] > 0 or v["H1"] or v["H2"] or v["H3"] or v["M"] or r["NRST"]["on"])
        log(f"  {li:>3d}{amp:>7.3f}{hz:>6.2f}{r['total']:>10,}{r['e_sum']:>7,}{r['i_sum']:>7,}"
            f"{r['n_sum']:>7,}{r['resid']:>8,}  {v['F']:>9d}"
            f"{onoff(v['H1']):>6s}{onoff(v['H2']):>6s}{onoff(v['H3']):>6s}"
            f"{onoff(v['M']):>6s}{onoff(r['NRST']['on']):>6s}   "
            f"{'点火 ✗' if ignited else '静默 ✓'}")
    log("  另：全脑放电>0 ≠ 点火——噪声在电路外神经元上的直接放电计入全脑/残余，不改变判定。")

    # ═══════════════════════════════ [H3] M 细节
    log("\n" + "═" * 104)
    log("[H3] M 细节（放电数 / 末窗 / 间隔集合 / 末电位）+ NRST 对照")
    log("═" * 104)
    log(f"  {'档':>3s}{'amp':>7s} │{'K1 放电':>8s}{'末窗':>5s}{'间隔':>16s}{'末电位':>11s} │"
        f"{'K2 放电':>8s}{'末窗':>5s}{'间隔':>16s}{'末电位':>11s} │{'空白 M 放电':>11s}{'NRST(两组)':>11s}")
    for li, (amp, hz, why) in enumerate(NOISE_LEVELS, 1):
        r1, r2, rb = res["K1"][li - 1], res["K2"][li - 1], res["BLANK"][li - 1]
        log(f"  {li:>3d}{amp:>7.3f} │{r1['M']['cnt']:>8d}{r1['M']['late']:>5d}"
            f"{str(r1['M']['gaps']):>16s}{r1['M']['v_end']:>11.6f} │"
            f"{r2['M']['cnt']:>8d}{r2['M']['late']:>5d}"
            f"{str(r2['M']['gaps']):>16s}{r2['M']['v_end']:>11.6f} │"
            f"{rb['M']['cnt']:>11d}"
            f"K1 {r1['NRST']['late']:>2d} / K2 {r2['NRST']['late']:>2d}")

    # ═══════════════════════════════ [J] 判据
    log("\n" + "═" * 104)
    log("[J] 判据")
    log("═" * 104)

    # 判据 2：零档复现 P36
    log("\n  判据2  零档（amp=0）复现 P36 已知结果：")
    zero_ok = True
    for g in GROUPS:
        v = base[g["tag"]]
        exp = P36_BASE[g["tag"]]
        ok = (v["H1"] == exp["H1"] and v["H2"] == exp["H2"]
              and v["H3"] == exp["H3"] and v["M"] == exp["M"]
              and res[g["tag"]][0]["M"]["late"] == exp["M_late"])
        zero_ok = zero_ok and ok
        log(f"    {g['tag']}: 实测 H1 {onoff(v['H1']).strip()} H2 {onoff(v['H2']).strip()} "
            f"H3 {onoff(v['H3']).strip()} M {onoff(v['M']).strip()} 末窗 {res[g['tag']][0]['M']['late']}；"
            f"P36 {onoff(exp['H1']).strip()} {onoff(exp['H2']).strip()} "
            f"{onoff(exp['H3']).strip()} {onoff(exp['M']).strip()} 末窗 {exp['M_late']}  "
            f"{'✓' if ok else '✗'}")
    bz = res["BLANK"][0]
    bz_ok = (bz["total"] == 0)
    log(f"    空白零档：全脑放电 {bz['total']}  {'✓ 全静默' if bz_ok else '✗ 不静默'}")
    zero_ok = zero_ok and bz_ok

    # 判据 3：nnz 同档内不变
    log("\n  判据3  nnz 自检（同档内不变，且 = 基线+13）：")
    nnz_all_ok = True
    for li, (amp, hz, why) in enumerate(NOISE_LEVELS, 1):
        vals = {res[k][li - 1]["nnz"] for k in ("K1", "K2", "BLANK")}
        oks = {res[k][li - 1]["nnz_ok"] for k in ("K1", "K2", "BLANK")}
        ok = (len(vals) == 1) and all(oks)
        nnz_all_ok = nnz_all_ok and ok
        log(f"    档#{li} amp={amp:g}：nnz = {sorted(vals)}  "
            f"{'✓ 同档一致' if len(vals) == 1 else '✗ 档内不一致'}  "
            f"{'✓ =25,583,010' if all(oks) else '✗ ≠期望'}")

    # 判据 1：首个失真档
    log("\n  判据1  首个失真档 = min（M 判定翻档的档，空白点火的档）：")
    m_first = min(m_flips, key=lambda x: x[1]) if m_flips else None
    b_first = min(blank_ignite, key=lambda x: x[0]) if blank_ignite else None
    log(f"    M 判定与零档不一致的档："
        + ("；".join(f"档#{li} amp={amp:g}（{key}）" for key, li, amp in m_flips)
           if m_flips else "无（7 档全部与零档一致）"))
    log(f"    空白对照点火的档："
        + ("；".join(f"档#{li} amp={amp:g}" for li, amp in blank_ignite)
           if blank_ignite else "无（7 档空白全静默）"))
    cands = []
    if m_first:
        cands.append(("M 判定翻档", m_first[1], m_first[2]))
    if b_first:
        cands.append(("空白点火", b_first[0], b_first[1]))
    if cands:
        first = min(cands, key=lambda x: x[1])
        log(f"    ⇒ 首个失真档：档#{[c[1] for c in cands].index(first[1]) + 1 if False else first[1]}  "
            f"amp={first[2]:g}（{first[0]}，两者取先发生）")
        first_distort = first
    else:
        log("    ⇒ 7 档内未出现失真（M 未翻、空白未点火）")
        first_distort = None

    # 前提层翻档（补充报告，不改变判据 1 口径）
    log("\n  补充  前提层（F/H）翻档明细（判据 1 只按 M 与空白计，此处如实报前提层）：")
    if h_flips or f_flips:
        for key, li, amp, ds in h_flips:
            log(f"    H 层翻档：{key} 档#{li} amp={amp:g}  {','.join(ds)}")
        for key, li, amp in f_flips:
            log(f"    F 层翻档：{key} 档#{li} amp={amp:g}（E 末窗放电 ≠ 零档）")
    else:
        log("    无：7 档 F/H 层判定与各自零档全部一致")

    # 链外残余
    log("\n  判据4  链外残余（零档应为 0；噪声档记录实测——噪声在电路外神经元上的直接放电计入此项）：")
    for key in ("K1", "K2", "BLANK"):
        row = "  ".join(f"{amp:g}:{res[key][i]['resid']:,}"
                        for i, (amp, hz, why) in enumerate(NOISE_LEVELS))
        z0 = res[key][0]["resid"]
        log(f"    {key:<6s} {row}   零档 {'✓ 0' if z0 == 0 else f'✗ {z0}'}")

    # 判据 5：存活范围
    log("\n  判据5  存活范围：")
    if first_distort is None:
        log("    在测过的噪声范围内（amp ≤ 0.4、hz ≤ 1.2，共 7 档）判断全部存活——")
        log("    K1/K2 的 F/H/M 三层判定与零噪声完全一致，空白对照 7 档全静默。")
        survival = "7 档全存活（amp≤0.4）"
    else:
        li, amp = first_distort[1], first_distort[2]
        if li <= 1:
            survival = "零档即失真（异常）"
        else:
            prev_amp = NOISE_LEVELS[li - 2][0]
            survival = f"存活到 amp={prev_amp:g}（档#{li - 1}），档#{li} amp={amp:g} 起失真"
        log(f"    {survival}（首个失真原因：{first_distort[0]}）")

    # ═══════════════════════════════ [K] 判定
    all_consistent = (not m_flips) and (not h_flips) and (not f_flips) and (not blank_ignite)
    log("\n" + "═" * 104)
    log(f"[K] 判定：噪声下推理判断的存活曲线")
    log(f"    零档复现 P36：{'✓' if zero_ok else '✗'}   nnz 同档不变：{'✓' if nnz_all_ok else '✗'}")
    log(f"    7 档 × 3 组三层判定 vs 零档：{'全部一致 ✓' if all_consistent else '有翻档（见 [H1]）'}")
    log(f"    首个失真档："
        + (f"档#{first_distort[1]} amp={first_distort[2]:g}（{first_distort[0]}）"
           if first_distort else "无"))
    log(f"    空白点火曲线："
        + ("；".join(f"amp={amp:g} 点火" for li, amp in blank_ignite)
           if blank_ignite else "7 档全静默"))
    log(f"    存活结论：{survival}")
    if blank_ignite:
        li0 = blank_ignite[0][0]
        r = res["BLANK"][li0 - 1]
        log(f"    空白在档#{li0} amp={blank_ignite[0][1]:g} 首次点火：全脑放电 {r['total']:,}、"
            f"E 末窗 {judge_vec(r)['F']}、H/M 末窗 "
            f"{'/'.join(onoff(judge_vec(r)[k]).strip() for k in ('H1', 'H2', 'H3', 'M'))}"
            f" ⇒ 该档起「无刺激也产出判定信号」，判断不可信（如实记录，未调 gain 压制）")
    log("    说明：噪声只增加放电 ⇒ ON 判定不会被打灭；失真方向单一（OFF→ON），")
    log("          故存活曲线的下界由「空白点火 / OFF 节点被点亮锁存」决定。")
    hr("═")
    log(f"输出：{LOG_PATH}")
    hr("═")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
    sys.exit(0)
