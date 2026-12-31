"""P37：约束诊断 —— 三前提链 + 两级 AND 可行性 + 去前提阻塞诊断

结论先行 —— 语义推演（写进日志、再跑）
--------------------------------------------------------------------
L1 比较器（P31/P32/P34 已验证，不重标定）：W_SET=+60  W_RST=−60  W_SELF=+30
    E[i] 于 t=i 起放电（duty-1 至刺激撤除后衰减）；输入必须 index>=3 稳态节点
    语义：末窗放电 ⟺ 置位端比复位端更晚（后写者胜 + 锁存）
    P1 = 比较器(E[a], E[b]) ⇒ ON ⟺ a>b
    P2 = 比较器(E[b], E[c]) ⇒ ON ⟺ b>c
    P3 = 比较器(E[c], E[d]) ⇒ ON ⟺ c>d     （本实验 a,b,c,d ∈ {4,8,12,16}，全部 ≥3 ✓）

L2 双连续源 AND（P26/P32 已验证，不重标定）：每路 W_AND=0.103
    单路 v_ss(0.103)=0.942796 <1 静默；双路 v_ss(0.206)=1.113261 >1 点火，
    周期 n_fire=12 拍 ⇒ 末窗 100 拍 ≈ 8 发（占空 ~8%，正常机理）
    M12 = P1∧P2（即 F_3，复用不新建）；F_1 = P2∧P3；F_2 = P1∧P3

L3 F_all = M12 ∧ P3 —— 混合源（P3 连续 duty-1 + M12 稀疏 周期12），稀疏源口径单独解析
    （教训：级联权重必须按该级输入源的实测占空比选口径；P30 W_AND2Y、W_min(12) 同此口径）
    P3 → F_all 沿用 0.103（连续源）；M12 → F_all 取 W_SPARSE（解析定值，非搜索）
      下界（P3 ON 且 M12 ON ⇒ 必须点火）：周期稳态下到达拍
        v_pre = v_ss(0.103)*(1-decay^12)；v' = v_pre*decay + tonic + gain*(0.103+W) ≥ 1
        ⇒ W ≥ 0.4241
      上界（P3 OFF 且 M12 ON ⇒ 必须静默；TTF 组即此情形）：无连续输入，
        周期轨道峰值 v_peak = v_rest + (gain + decay*e_coef)*W < 1，e_coef = gain*decay^12/(1-decay^13)
        ⇒ W < 0.7025
      窗口 [0.4241, 0.7025)，取中值 0.56（下界侧余量 +0.041、上界侧 −0.046）
    ⇒ F_all 点火时同样周期 12 稀疏（占空 ~8%），判 ON = 末窗 ≥1 发

L4 诊断规则的可达性推演（如实写）
    F_1=P2∧P3，F_2=P1∧P3，F_3=P1∧P2，F_all=P1∧P2∧P3
    任两个 F_i 同时 ON ⇒ 三前提全真 ⇒ F_all ON
    ⇒ F_all OFF 时「多个 F_i ON」逻辑上不可达；只可能
       单 ON（恰一条前提为假 ⇒ 该 F_i 是唯一不含假前提者 ⇒ 阻塞唯一）
       或 全 OFF（≥2 条前提为假 ⇒ 无单一解）
    任务书括注「只有一条前提为假才可能多 ON」经真值表推演不成立：
       恰一条为假时恰好单 ON；多 ON 只在 0 条为假（F_all ON，三 F_i 全 ON）时出现。
       如实报告，判据不改。

8 组覆盖 P1/P2/P3 全 8 种组合（期望表先落日志再跑）：
    TTT(16,12,8,4)  FTT(4,16,12,8)  TFT(16,4,12,8)  TTF(16,12,4,8)
    FFT(4,8,16,12)  FTF(4,16,8,12)  TFF(16,4,8,12)  FFF(4,8,12,16)

判据
  1 推演期望表先落日志（结构保证：[D][E] 在 [G] 之前写入）
  2 前提层 P1/P2/P3 与推演一致 24/24（8 组 × 3）
  3 F_all 与 P1∧P2∧P3 一致 8/8
  4 诊断输出与推演的阻塞集合一致 8/8 ← 本任务核心
  5 链外残余 0、nnz 自检
  6 各 F_i（M12/F_1/F_2/F_all）末窗占空比记录
  失配处理：打印该组该节点末 30 拍逐拍 + 末电位 + 输入状态，判「0.9428 档问题」
            还是「接线错」；不调参搜索。

硬约束：只写 src/build/p37_diag.py、results/p37_diag.log、data/fly-data-diag/；
        不碰 fly-data-sp 等其他 data 目录；一次跑完。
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
DDIAG = os.path.join(ROOT, "data", "fly-data-diag")           # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p37_diag.log")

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
W_AND = 0.103              # 双连续源 AND 每路（P26/P32 已验证）
W_SPARSE = 0.56            # 稀疏源(周期12) → AND：[D] 解析窗口中值，非搜索

BASE_NNZ = 25582997
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

NAMES = ["P1", "P2", "P3", "M12", "F_all", "F_1", "F_2"]   # 7 个新读出；F_3 = M12 复用

GROUPS = [
    dict(tag="TTT", a=16, b=12, c=8, d=4),
    dict(tag="FTT", a=4, b=16, c=12, d=8),
    dict(tag="TFT", a=16, b=4, c=12, d=8),
    dict(tag="TTF", a=16, b=12, c=4, d=8),
    dict(tag="FFT", a=4, b=8, c=16, d=12),
    dict(tag="FTF", a=4, b=16, c=8, d=12),
    dict(tag="TFF", a=16, b=4, c=8, d=12),
    dict(tag="FFF", a=4, b=8, c=12, d=16),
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


# ────────────────────────────────────────────────────────── 语义推演
def diag_of(f_all, f1, f2, f3):
    """诊断规则（期望与实测共用同一函数）：F_all ON ⇒ 无阻塞；否则看 ON 的 F_i 集合。"""
    if f_all:
        return "无阻塞"
    on = [i for i, x in ((1, f1), (2, f2), (3, f3)) if x]
    if len(on) == 1:
        return f"阻塞=P{on[0]}"
    if len(on) == 0:
        return "无单一解"
    return "多阻塞(" + "+".join(f"P{i}" for i in on) + ")"


def expect_row(g):
    """由语义（a>b 等）逐组算出期望；不读任何实测。"""
    p1 = g["a"] > g["b"]
    p2 = g["b"] > g["c"]
    p3 = g["c"] > g["d"]
    f_all = p1 and p2 and p3
    f1 = p2 and p3
    f2 = p1 and p3
    f3 = p1 and p2
    return dict(P1=p1, P2=p2, P3=p3, F_all=f_all, F_1=f1, F_2=f2, F_3=f3,
                diag=diag_of(f_all, f1, f2, f3))


def onoff(x):
    return "ON " if x else "OFF"


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P37  约束诊断：三前提链 + 两级 AND 可行性 + 去前提阻塞诊断")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("在 P36（三世界+多数表决 4/4）基础上，把比较器与 AND 组合为真正的判断任务")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-diag（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DDIAG):
        for _ in range(5):
            try:
                shutil.rmtree(DDIAG)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-diag")
    os.makedirs(DDIAG, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DDIAG, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DDIAG, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DDIAG, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DDIAG)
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

    # ─────────────────────────────── [B] 选读出节点（沿用 P36 选法）
    log(f"\n[B] 选 {len(NAMES)} 个读出节点（{CELL_TYPE}；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(DDIAG, "brain.npz")) as meta:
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
        log(f"    ✗ 两两无原生边只凑到 {len(picked)} 个（需 {len(NAMES)}）—— 无法组成完整链，终止")
        _fh.close()
        _fh = None
        return False
    NODE = {nm: int(v) for nm, v in zip(NAMES, picked)}
    for nm in NAMES:
        c = NODE[nm]
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}（单步注入 {GAIN * wmax_out.get(c, 0.0):.6f}）")
    pair_free = all(free_between(NODE[NAMES[i]], NODE[NAMES[j]])
                    for i in range(len(NODE)) for j in range(i + 1, len(NODE)))
    log(f"    {len(NODE)} 节点两两无原生边：{'✓' if pair_free else '✗'}")
    P1n, P2n, P3n = NODE["P1"], NODE["P2"], NODE["P3"]
    M12, F_all, F_1, F_2 = NODE["M12"], NODE["F_all"], NODE["F_1"], NODE["F_2"]

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DDIAG, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank:,}  {'✓ 基线静默' if blank == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[M12]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[M12] {v_meas:.6f}")
    del fb
    gc.collect()

    d = decay

    def vss(W):
        return v_rest + GAIN * W / (1 - decay)

    w_single = (1 - decay - tonic) / GAIN

    def n_fire(w_sum):
        ss = vss(w_sum)
        if ss <= 1.0:
            return None
        return int(np.ceil(np.log(1 - 1.0 / ss) / np.log(d) - 1e-9))

    # ─────────────────────────────── [D] 语义推演（先写日志，再跑）
    log("\n" + "═" * 104)
    log("[D] 语义推演（跑之前先算清；全部沿用已验证权重，新口径只做解析定值）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    口径① v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W")
    log(f"    单路跨阈 W > {w_single:.6f}")
    log("")
    log("    L1 比较器（P31/P32/P34 已验证，本轮不重标定）")
    log(f"        W_SET={W_SET:+g}  W_RST={W_RST:+g}  W_SELF={W_SELF:+g}   自持 v_ss({W_SELF:g})={vss(W_SELF):.2f} ≫1 ⇒ 置位后 duty≡1")
    log("        E 链实测首放 [0,1,2,...,19]、每跳延迟 1 ⇒ E[i] 于 t=i 起放电")
    log("        语义：末窗放电 ⟺ 置位端比复位端**更晚**（后写者胜 + 锁存）")
    log("        P1 = 比较器(set E[a], reset E[b]) ⇒ ON ⟺ a>b")
    log("        P2 = 比较器(set E[b], reset E[c]) ⇒ ON ⟺ b>c")
    log("        P3 = 比较器(set E[c], reset E[d]) ⇒ ON ⟺ c>d")
    log("        本实验 a,b,c,d ∈ {4,8,12,16} 全部 ≥3（避开 E0–E2 启动过渡段）✓")
    log("")
    log("    L2 双连续源 AND（P26/P32 已验证，本轮不重标定）")
    log(f"        每路 W_AND={W_AND:g}：单路 v_ss={vss(W_AND):.6f} <1 静默；"
        f"双路 v_ss={vss(2 * W_AND):.6f} >1 点火")
    log(f"        双路点火周期 n_fire={n_fire(2 * W_AND)} 拍 ⇒ 末窗 100 拍 ≈ "
        f"{100 / n_fire(2 * W_AND):.0f} 发（占空 ~{100 / n_fire(2 * W_AND):.0f}%，正常机理）")
    log("        M12 = P1∧P2（即 F_3，复用不新建）；F_1 = P2∧P3；F_2 = P1∧P3 —— 输入全为连续源，同口径")
    log("")
    log("    L3 F_all = M12 ∧ P3 —— 混合源（P3 连续 duty-1 + M12 稀疏 周期12）")
    log("        级联权重必须按该级输入源的实测占空比选口径（P30 W_AND2Y / W_min(12) 教训）")
    log(f"        P3 → F_all 沿用 {W_AND:g}（连续源）；M12 → F_all 取 W_SPARSE（稀疏源，解析定值，非搜索）")
    d12 = d ** 12
    d13 = d ** 13
    v_pre = vss(W_AND) * (1 - d12)
    lower = (1 - (v_pre * d + tonic + GAIN * W_AND)) / GAIN
    e_coef = GAIN * d12 / (1 - d13)
    upper = (1 - v_rest) / (GAIN + d * e_coef)
    log(f"        下界（P3 ON 且 M12 ON ⇒ 必须点火）：")
    log(f"            周期稳态到达拍 v_pre = v_ss({W_AND:g})*(1-decay^12) = {v_pre:.6f}")
    log(f"            拍内 v' = v_pre*decay + tonic + gain*({W_AND:g}+W) = "
        f"{v_pre * d + tonic + GAIN * W_AND:.6f} + {GAIN:g}*W ≥ 1  ⇒  W ≥ {lower:.6f}")
    log(f"        上界（P3 OFF 且 M12 ON ⇒ 必须静默；TTF 组即此情形）：")
    log(f"            无连续输入，周期轨道 e = gain*decay^12/(1-decay^13)*W = {e_coef:.6f}*W")
    log(f"            峰值 v_peak = v_rest + (gain + decay*e_coef)*W = {v_rest:.6f} + "
        f"{GAIN + d * e_coef:.6f}*W < 1  ⇒  W < {upper:.6f}")
    win_ok = (lower <= W_SPARSE < upper)
    log(f"        窗口 W_SPARSE ∈ [{lower:.5f}, {upper:.5f})；取 {W_SPARSE:g}（中值 {0.5 * (lower + upper):.4f} 取整）"
        f"  {'✓ 在窗口内' if win_ok else '✗ 不在窗口内'}")
    log(f"            余量：下界侧 v'={v_pre * d + tonic + GAIN * (W_AND + W_SPARSE):.4f}（≥1 需点火）；"
        f"上界侧峰值 {v_rest + (GAIN + d * e_coef) * W_SPARSE:.4f}（<1 需静默）")
    log(f"        ⇒ F_all 点火时同样周期 {n_fire(2 * W_AND)} 拍稀疏（占空 ~{100 / n_fire(2 * W_AND):.0f}%），判 ON = 末窗 ≥1 发")
    log("")
    log("    L3b 瞬态重叠检查（刺激期 t<150 的短重叠不会污染末窗读数）")
    log("        比较器「先置位后复位」才有瞬态放电；瞬态区间 [set, reset)。P1∩P2、P2∩P3 相邻不重叠，")
    log("        只有 P1∩P3 可能重叠；8 组最大重叠 4 拍（FTF），双输入 4 拍 v ≈ 0.61 < 1 不点火；")
    log("        AND 节点无自持 ⇒ 即使瞬态点火也不锁存，末窗读数不受影响。")
    log("")
    log("    L4 诊断规则的可达性推演（如实写）")
    log("        F_1=P2∧P3，F_2=P1∧P3，F_3=P1∧P2，F_all=P1∧P2∧P3")
    log("        任两个 F_i 同时 ON ⇒ 三前提全真 ⇒ F_all ON")
    log("        ⇒ F_all OFF 时「多个 F_i ON」逻辑上不可达；只可能：")
    log("            单 ON（恰一条前提为假 ⇒ 该 F_i 是唯一不含假前提者 ⇒ 阻塞唯一）")
    log("            全 OFF（≥2 条前提为假 ⇒ 无单一解）")
    log("        任务书括注「只有一条前提为假才可能多 ON」经真值表推演不成立：")
    log("            恰一条为假时恰好单 ON；多 ON 只在 0 条为假（F_all ON，三 F_i 全 ON）时出现。")
    log("            如实报告，判据不改。")

    # ─────────────────────────────── [E] 期望表（先写，跑之前）
    log("\n" + "═" * 104)
    log("[E] 8 组完整期望表（P1/P2/P3 全组合；由 [D] 推演逐组算出，此表在任何一次运行之前写入日志）")
    log("═" * 104)
    log("  诊断规则：F_all ON ⇒ 无阻塞；F_all OFF 时看 ON 的 F_i 集合 ——")
    log("            恰 1 个 ON ⇒ 阻塞=该前提；0 个 ON ⇒ 无单一解（≥2 前提为假）；≥2 个 ON ⇒ 多阻塞（逻辑不可达，若出现即异常，如实报告）")
    log("")
    log(f"  {'组':<5s}{'a':>4s}{'b':>4s}{'c':>4s}{'d':>4s} │{'P1(a>b)':>9s}{'P2(b>c)':>9s}{'P3(c>d)':>9s}"
        f" │{'F_all':>7s}{'F_1':>7s}{'F_2':>7s}{'F_3':>7s} │ 诊断输出")
    tag_ok = True
    for g in GROUPS:
        x = expect_row(g)
        g["exp"] = x
        pat = "".join("T" if x[k] else "F" for k in ("P1", "P2", "P3"))
        if pat != g["tag"]:
            tag_ok = False
        log(f"  {g['tag']:<5s}{g['a']:>4d}{g['b']:>4d}{g['c']:>4d}{g['d']:>4d} │"
            f"{onoff(x['P1']):>9s}{onoff(x['P2']):>9s}{onoff(x['P3']):>9s} │"
            f"{onoff(x['F_all']):>7s}{onoff(x['F_1']):>7s}{onoff(x['F_2']):>7s}{onoff(x['F_3']):>7s} │ {x['diag']}")
    log(f"\n    组名 = 真值模式自检：{'✓ 8 组覆盖全组合且标签与推演一致' if tag_ok else '✗ 标签与推演不符'}")
    log("    说明：F_3 = M12 = P1∧P2 复用不新建；F_all ON 行（TTT）三 F_i 实际全 ON，")
    log("          但诊断只在 F_all OFF 时查询 F_i ⇒ 该行诊断 = 无阻塞。")
    log(f"\n    判据规模：前提层 8×3 = 24；F_all 8；诊断 8（核心）；占空比记录 M12/F_1/F_2/F_all × 8")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（已验证值照用不改；唯一新口径 W_SPARSE 为解析定值）")
    log("═" * 104)
    log(f"    L1 比较器  W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}     P31/P32/P34 已验证")
    log(f"    L2 双连续源 AND 每路 W_AND={W_AND:g}                 P26/P32 已验证（单路 0.9428 静默/双路 1.1133 周期 12）")
    log(f"    L3 稀疏源→AND  W_SPARSE={W_SPARSE:g}（M12→F_all）      [D] 解析窗口 [{lower:.4f}, {upper:.4f}) 中值，无搜索")
    log(f"    时序      观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数      比较器 3×3=9 + AND 4×2=8 ⇒ 每组新增 {9 + 8} 条（全部为新增对，无原生边）")
    log("    未使用     NOT / OR / D（本轮不涉及）")

    watch_all = E + list(I_LIST) + [NODE[n] for n in NAMES]

    # ─────────────────────────────────────────────────────── 执行器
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
            log(f"     接线 {lab:<52s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DDIAG, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}"
            f"（前 {STIM_STEPS} 步）")
        fb = load_fb(DDIAG, label)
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
        log(f"     E 首放 {[r['first'][e] for e in E][:10]}...   每跳延迟 {sorted(set(gE)) if gE else '—'}")
        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, total=r["total"],
                   per_step_raw=r["per_step"], first=r["first"], times_e=r["times"],
                   v_all=r["v"], secs=r["secs"])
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
                           stable_n=li["stable_n"], duty=duty)
        del fb
        gc.collect()
        return out

    def build_spec(g):
        a, b, c, d = g["a"], g["b"], g["c"], g["d"]
        return [
            (E[a], P1n, W_SET, f"E{a}(#{E[a]}) → P1 置位 {W_SET:+g}"),
            (E[b], P1n, W_RST, f"E{b}(#{E[b]}) → P1 复位 {W_RST:+g}"),
            (P1n, P1n, W_SELF, "P1 → P1 自持（锁存）"),
            (E[b], P2n, W_SET, f"E{b}(#{E[b]}) → P2 置位 {W_SET:+g}"),
            (E[c], P2n, W_RST, f"E{c}(#{E[c]}) → P2 复位 {W_RST:+g}"),
            (P2n, P2n, W_SELF, "P2 → P2 自持（锁存）"),
            (E[c], P3n, W_SET, f"E{c}(#{E[c]}) → P3 置位 {W_SET:+g}"),
            (E[d], P3n, W_RST, f"E{d}(#{E[d]}) → P3 复位 {W_RST:+g}"),
            (P3n, P3n, W_SELF, "P3 → P3 自持（锁存）"),
            (P1n, M12, W_AND, f"P1 → M12 {W_AND:g}（F_3=P1∧P2 复用）"),
            (P2n, M12, W_AND, f"P2 → M12 {W_AND:g}"),
            (P2n, F_1, W_AND, f"P2 → F_1 {W_AND:g}（F_1=P2∧P3）"),
            (P3n, F_1, W_AND, f"P3 → F_1 {W_AND:g}"),
            (P1n, F_2, W_AND, f"P1 → F_2 {W_AND:g}（F_2=P1∧P3）"),
            (P3n, F_2, W_AND, f"P3 → F_2 {W_AND:g}"),
            (P3n, F_all, W_AND, f"P3 → F_all {W_AND:g}（连续源路）"),
            (M12, F_all, W_SPARSE, f"M12 → F_all {W_SPARSE:g}（稀疏源路，[D] 解析）"),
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
    log("[G] 三前提 + 两级 AND + 诊断：逐组运行")
    log("═" * 104)
    res = {}
    for g in GROUPS:
        x = g["exp"]
        note = (f"a=E{g['a']} b=E{g['b']} c=E{g['c']} d=E{g['d']}  "
                f"期望 P1={x['P1']} P2={x['P2']} P3={x['P3']} → F_all={'ON' if x['F_all'] else 'OFF'}"
                f"  诊断期望「{x['diag']}」")
        r = execute(f"组 {g['tag']}", build_spec(g), [E[0]],
                    [(nm, NODE[nm]) for nm in NAMES], note)
        m = {nm: r[nm]["on"] for nm in NAMES}
        ok_p = {k: (m[k] == x[k]) for k in ("P1", "P2", "P3")}
        ok_f = {k: (m[k] == x["F_3" if k == "M12" else k])
                for k in ("M12", "F_1", "F_2", "F_all")}
        f_all_by_meas = m["P1"] and m["P2"] and m["P3"]
        ok_fall_meas = (m["F_all"] == f_all_by_meas)
        diag_m = diag_of(m["F_all"], m["F_1"], m["F_2"], m["M12"])
        ok_diag = (diag_m == x["diag"])
        r["ok_p"], r["ok_f"], r["ok_diag"] = ok_p, ok_f, ok_diag
        r["diag_meas"], r["diag_exp"] = diag_m, x["diag"]
        r["ok_fall_meas"] = ok_fall_meas
        r["meas"] = m
        log(f"     ⇒ 前提实测 P1 {onoff(m['P1'])} / P2 {onoff(m['P2'])} / P3 {onoff(m['P3'])}   "
            f"期望 {onoff(x['P1'])}/{onoff(x['P2'])}/{onoff(x['P3'])}   "
            f"前提层 {sum(ok_p.values())}/3 {'✓' if all(ok_p.values()) else '✗'}")
        log(f"     ⇒ F 层实测 M12(F3) {onoff(m['M12'])} / F_1 {onoff(m['F_1'])} / F_2 {onoff(m['F_2'])} / "
            f"F_all {onoff(m['F_all'])}   期望 {onoff(x['F_3'])}/{onoff(x['F_1'])}/{onoff(x['F_2'])}/"
            f"{onoff(x['F_all'])}   {sum(ok_f.values())}/4 {'✓' if all(ok_f.values()) else '✗'}"
            f"   F_all=实测前提AND {'✓' if ok_fall_meas else '✗'}")
        log(f"     ⇒ 诊断：实测「{diag_m}」 期望「{x['diag']}」  {'✓' if ok_diag else '✗'}")
        res[g["tag"]] = r

    # ═══════════════════════════════ [H] 结果表
    log("\n" + "═" * 104)
    log("[H] 结果表（四层：前提 → F_3/M12 → F_1/F_2 → F_all → 诊断）")
    log("═" * 104)
    log(f"  {'组':<5s}{'a':>3s}{'b':>3s}{'c':>3s}{'d':>3s} │{'P1':>6s}{'P2':>6s}{'P3':>6s}"
        f" │{'M12(F3)':>9s}{'F_1':>6s}{'F_2':>6s}{'F_all':>7s} │{'F_all期望':>9s} │"
        f"{'诊断实测':<14s}{'诊断期望':<14s}{'✓':>3s}")
    for g in GROUPS:
        r, x = res[g["tag"]], g["exp"]
        m = r["meas"]
        log(f"  {g['tag']:<5s}{g['a']:>3d}{g['b']:>3d}{g['c']:>3d}{g['d']:>3d} │"
            f"{onoff(m['P1']):>6s}{onoff(m['P2']):>6s}{onoff(m['P3']):>6s} │"
            f"{onoff(m['M12']):>9s}{onoff(m['F_1']):>6s}{onoff(m['F_2']):>6s}{onoff(m['F_all']):>7s} │"
            f"{onoff(x['F_all']):>9s} │{r['diag_meas']:<14s}{r['diag_exp']:<14s}"
            f"{'✓' if r['ok_diag'] else '✗':>3s}")

    # ═══════════════════════════════ [I] 逐拍
    log("\n" + "═" * 104)
    log("[I] 逐拍（头 30 / 尾 30，全部 7 节点）")
    log("═" * 104)
    for g in GROUPS:
        log("")
        trace_block(res[g["tag"]], f"组 {g['tag']} a=E{g['a']} b=E{g['b']} c=E{g['c']} d=E{g['d']}",
                    NAMES)

    # ═══════════════════════════════ [J] 失配详查 + 判据
    log("\n" + "═" * 104)
    log("[J] 失配详查（如无失配则本节只有「无失配」一行）")
    log("═" * 104)
    INPUT_MAP = {          # AND 节点的输入（用于失配判读）
        "M12": ("P1", "P2"),
        "F_1": ("P2", "P3"),
        "F_2": ("P1", "P3"),
        "F_all": ("P3", "M12"),
    }
    mismatches = []
    for g in GROUPS:
        r, x = res[g["tag"]], g["exp"]
        for k in ("P1", "P2", "P3", "M12", "F_1", "F_2", "F_all"):
            if not r["ok_p"].get(k, True) or not r["ok_f"].get(k, True):
                mismatches.append((g, k))
    if not mismatches:
        log("    无失配：8 组 × 7 节点全部与推演一致。")
    for g, k in mismatches:
        r, x = res[g["tag"]], g["exp"]
        node = NODE[k]
        exp_on = x["F_3" if k == "M12" else k]
        got = r["meas"][k]
        log(f"\n    ⚠ 组 {g['tag']} {k}#{node}：期望 {onoff(exp_on)} 实测 {onoff(got)}")
        log(f"      末 30 拍逐拍（t={STEPS - TRACE_N}..{STEPS - 1}）：")
        log("        " + "".join(str(t % 10) for t in range(STEPS - TRACE_N, STEPS)))
        log("        " + bits(r["per_step_raw"], node, STEPS - TRACE_N, STEPS))
        log(f"      末电位 {r[k]['v_end']:.6f}（v_rest={v_rest:.6f}，单路档 {vss(W_AND):.6f}，"
            f"双路档 {vss(2 * W_AND):.6f}）  末窗 {r[k]['late']}  间隔 {r[k]['gaps']}")
        if k in ("P1", "P2", "P3"):
            idx = {"P1": (g["a"], g["b"]), "P2": (g["b"], g["c"]), "P3": (g["c"], g["d"])}[k]
            s_i, r_i = idx
            log(f"      输入 E{s_i} 首放 {r['first'][E[s_i]]}（置位端）、E{r_i} 首放 "
                f"{r['first'][E[r_i]]}（复位端）；期望 {'置位更晚' if s_i > r_i else '复位更晚或同时'}")
            log("      判断：比较器机理已验证 ⇒ 失配优先查接线（set/rst 是否接反）")
        else:
            i1, i2 = INPUT_MAP[k]
            st = [(nm, r[nm]["on"], r[nm]["duty"]) for nm in (i1, i2)]
            n_on = sum(1 for _, o, _ in st if o)
            log("      输入：" + "  ".join(f"{nm}={onoff(o)}占空{du:.2f}" for nm, o, du in st))
            if got and not exp_on:
                if n_on >= 2:
                    verdict = "两路输入都 ON 却点亮 ⇒ 接线错（或期望推演错）"
                elif n_on == 1:
                    verdict = "单路静默被打破（0.9428 档问题）"
                else:
                    verdict = "0 路输入却点亮 ⇒ 接线错"
            elif exp_on and not got:
                if n_on < 2:
                    verdict = f"输入只有 {n_on} 路 ON ⇒ 上游前提层问题"
                elif r[k]["v_end"] >= 0.90:
                    verdict = (f"双路 ON 但末电位 {r[k]['v_end']:.4f} ≈ 单路 0.9428 档 ⇒ "
                               f"只有一路到达 ⇒ 接线错")
                else:
                    verdict = f"双路 ON 但末电位 {r[k]['v_end']:.4f} 未点火 ⇒ 点火口径问题"
            else:
                verdict = "—"
            log(f"      判断：{verdict}（不调参搜索）")

    log("\n" + "═" * 104)
    log("[J] 判据汇总")
    log("═" * 104)
    cmp_hits = sum(sum(res[g["tag"]]["ok_p"].values()) for g in GROUPS)
    cmp_tot = len(GROUPS) * 3
    fall_hits = sum(1 for g in GROUPS if res[g["tag"]]["ok_f"]["F_all"])
    fall_meas_hits = sum(1 for g in GROUPS if res[g["tag"]]["ok_fall_meas"])
    f_layer_hits = sum(sum(res[g["tag"]]["ok_f"].values()) for g in GROUPS)
    diag_hits = sum(1 for g in GROUPS if res[g["tag"]]["ok_diag"])
    resid_ok = all(res[g["tag"]]["resid"] == 0 for g in GROUPS)
    nnz_ok_all = all(res[g["tag"]]["nnz_ok"] for g in GROUPS)

    log("\n  判据1  推演期望表先落日志：✓（[D][E] 段在 [G] 首次运行之前写入，见文件时间序）")
    log(f"\n  判据2  前提层 P1/P2/P3 与推演一致：{cmp_hits}/{cmp_tot}  "
        f"{'✓' if cmp_hits == cmp_tot else '✗'}")
    for g in GROUPS:
        r, x = res[g["tag"]], g["exp"]
        bad = [k for k in ("P1", "P2", "P3") if not r["ok_p"][k]]
        log(f"    {g['tag']:<4s} a={g['a']:<3d} b={g['b']:<3d} c={g['c']:<3d} d={g['d']:<3d}  "
            f"P1 {onoff(r['meas']['P1'])}/{onoff(x['P1'])}  "
            f"P2 {onoff(r['meas']['P2'])}/{onoff(x['P2'])}  "
            f"P3 {onoff(r['meas']['P3'])}/{onoff(x['P3'])}  "
            f"{'✓' if not bad else '✗ ' + str(bad)}")
    log(f"\n  判据3  F_all 与 P1∧P2∧P3（推演）一致：{fall_hits}/{len(GROUPS)}  "
        f"{'✓' if fall_hits == len(GROUPS) else '✗'}   ；与实测前提一致：{fall_meas_hits}/{len(GROUPS)}  "
        f"{'✓' if fall_meas_hits == len(GROUPS) else '✗'}")
    log(f"          （附：M12/F_1/F_2/F_all 全 F 层 {f_layer_hits}/{len(GROUPS) * 4}）")
    log(f"\n  判据4【核心】诊断输出与推演的阻塞集合一致：{diag_hits}/{len(GROUPS)}  "
        f"{'✓' if diag_hits == len(GROUPS) else '✗'}")
    for g in GROUPS:
        r = res[g["tag"]]
        log(f"    {g['tag']:<4s}  实测「{r['diag_meas']:<12s}」 期望「{r['diag_exp']:<12s}」  "
            f"{'✓' if r['ok_diag'] else '✗'}")
    log(f"\n  判据5  链外残余：{sum(1 for g in GROUPS if res[g['tag']]['resid'] == 0)}/{len(GROUPS)} 为 0  "
        f"{'✓' if resid_ok else '✗'}   ；nnz 自检全通过：{'✓' if nnz_ok_all else '✗'}")
    log("\n  判据6  各 F_i 末窗占空比（预期稀疏 ~"
        f"{100 / n_fire(2 * W_AND):.0f}%，弱点火属机理而非缺陷）：")
    log(f"    {'组':<5s}{'M12(F3)':>26s}{'F_1':>26s}{'F_2':>26s}{'F_all':>26s}")
    for g in GROUPS:
        r = res[g["tag"]]
        cells = []
        for nm in ("M12", "F_1", "F_2", "F_all"):
            e = r[nm]
            cells.append(f"{e['late']:>3d}/{STEPS - LATE_T} d={e['duty']:.2f} "
                         f"G={str(e['G']):<4s}")
        log(f"    {g['tag']:<5s}" + "".join(f"{c:>26s}" for c in cells))
    log("\n    附：AND 输入源（前提节点）末窗占空比（连续源 duty-1 = 0.103 口径依据）")
    for g in GROUPS:
        r = res[g["tag"]]
        log(f"    {g['tag']:<4s} P1 {r['P1']['duty']:.2f}  P2 {r['P2']['duty']:.2f}  "
            f"P3 {r['P3']['duty']:.2f}")

    # ═══════════════════════════════ [K] 判定
    ok = (cmp_hits == cmp_tot) and (fall_hits == len(GROUPS)) and (diag_hits == len(GROUPS)) \
        and resid_ok and nnz_ok_all
    log("\n" + "═" * 104)
    log(f"[K] 判定：约束诊断 {'成立' if ok else '有未通过项'}")
    log(f"    前提层 {cmp_hits}/{cmp_tot}   F_all {fall_hits}/{len(GROUPS)}   "
        f"诊断【核心】{diag_hits}/{len(GROUPS)}   残余 {'全 0' if resid_ok else '非 0'}   "
        f"nnz {'全过' if nnz_ok_all else '有失败'}")
    log("    机制读数：")
    log(f"      - 三比较器（W_SET/W_RST/W_SELF 已验证）+ 双连续源 AND（每路 {W_AND:g}，周期 {n_fire(2 * W_AND)} 稀疏）")
    log(f"      - F_all 混合源：稀疏路 W_SPARSE={W_SPARSE:g} 落在解析窗口 [{lower:.4f}, {upper:.4f})，")
    log("        点火即稀疏（~8% 占空），静默路（TTF：P3 OFF）被上界压住 ⇒ AND 语义成立")
    log("      - 诊断逻辑：F_all OFF 时单 ON ⇔ 恰一条前提为假；全 OFF ⇔ ≥2 条为假；")
    log("        多 ON 分支逻辑不可达（任两 F_i ⇒ F_all），真值表已证")
    log("═" * 104)
    log(f"输出：{LOG_PATH}")
    log("═" * 104)
    _fh.close()
    _fh = None
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
