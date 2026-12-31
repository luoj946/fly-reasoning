"""P81：多步推理链 —— 把「推断出来的事实」当下一步诊断的前提

结构（一句话）
--------------------------------------------------------------------
第一步（推断层）：X1=比较器(a,b)、X2=比较器(b,c) 都是直接比较；X3=X1∧X2 语义是 a>c，
                 但 X3 与 E[a]、E[c] 之间**零边**（结论只由两个前提合成，不直接比较首尾）。
第二步（诊断层）：P1=X3（稀疏周期 12 的事实源）、P2/P3=另两组直接比较器；
                 F_1=P2∧P3、F_2=P1∧P3、F_3=P1∧P2（=M12，复用）、F_all=(P1∧P2)∧P3。
第三步（输出+修复）：诊断指 P1 ⇒ 换位置刺激（不动边）；指 P2/P3 ⇒ 交换该比较器置位/复位（P40 式）。

结论先行 —— 语义推演（先写日志，再跑）
--------------------------------------------------------------------
[D1] 推断层权重（沿用已验证值，不重标定）
     L1 比较器：W_SET=+60 W_RST=-60 W_SELF=+30（P31/P32/P34），E[i] 于 t=i 起放电。
        语义：末窗放电 ⟺ 置位端比复位端更晚（后写者胜 + 锁存）。
        X1 = 比较器(set E[a], reset E[b]) ⇒ ON ⟺ a>b
        X2 = 比较器(set E[b], reset E[c]) ⇒ ON ⟺ b>c
     L2 X3 = X1∧X2 双连续源 AND，每路 W_AND=0.103（P26/P32）
        单路 v_ss(0.103)=0.942797 <1 静默；双路 v_ss(0.206)=1.113262 >1 点火，周期 n_fire=12
        ⇒ X3 末窗 ON ⟺ (a>b 且 b>c)；输出为**周期 12 稀疏源**（占空 ~8%）
     ⇒ 这一步之后，X3 就是一个「已验证的稀疏事实源」；它不知道自己由谁合成，也没有通往 E[a]/E[c] 的边。

[D2] 诊断层权重：两种口径，按该级输入源的实测占空比选（P30/P37 教训，不沿用上一级口径）
     连续源（duty≡1）每路 W_AND = 0.103 —— 适用于
        X1/X2 → X3 ； P2 → F_1 ； P3 → F_1 ； P2 → M12 ； P3 → F_2 ； P3 → F_all
     稀疏源（周期 12）W_SPARSE = 0.56（解析窗口，非搜索）—— 适用于**三条混合腿**
        P1 → M12（F_3=P1∧P2）； P1 → F_2（P1∧P3）； M12 → F_all（(P1∧P2)∧P3）
     三条腿的输入形态完全相同：一路连续 duty-1 且权重 0.103 + 一路周期 12 脉冲，故同一窗口：
        下界（连续 ON 且脉冲 ON ⇒ 必须点火）
          到达拍 v_pre = v_ss(0.103)*(1-d^12) = 0.857165
          拍内 v' = v_pre*d + tonic + gain*(0.103+W) ≥ 1  ⇒  W ≥ 0.424596
        上界（连续 OFF 且脉冲 ON ⇒ 必须静默）
          e_coef = gain*d^12/(1-d^13) = 0.029398
          峰值 v_peak = v_rest + (gain + d*e_coef)*W < 1  ⇒  W < 0.702518
        ⇒ 窗口 [0.4246, 0.7025)，取 0.56（下界侧余量 +0.041、上界侧 −0.046）
     单路连续 0.103 的静默档 0.942797 与双连续点火档 1.113262 不变 ⇒ F_1 仍是「双连续 AND」。

[D3] X3 与 E[a]、E[c] 零边（结构断言，非观察）
     X3 的唯一入边来自 X1、X2；E[a] 只进 X1，E[c] 只进 X2。
     读出节点选取时已强制「与 E/I 链节点无原生边」，接线时也不给 X3 接任何 E 节点
     ⇒ 每次运行对 4 个方向（X3→E[a]、E[a]→X3、X3→E[c]、E[c]→X3）逐条断言 None，
        并在[G]每组对**接线后**的 W 上复验；另对全部 20 个 E 节点做 40 条零边全查。
     逻辑注记（不跑）：X3 ON ⇒ a>c（必要）；但 a>c ⇏ X3 ON —— 例 (a,b,c)=(16,8,12)：
        a>c 为真而 b<c ⇒ X3 OFF。故 X3 ≠ 「直接比较首尾」，它严格强于 a>c。

[D4] 诊断规则可达性（同 P37，已由真值表证明）
     F_all ON ⇒ 无阻塞；F_all OFF 时：恰 1 个 F_i ON ⇒ 阻塞=该前提；0 个 ON ⇒ 无单一解。
     多 ON 在 F_all OFF 时逻辑不可达（任两个 F_i ⇒ 三前提全真 ⇒ F_all ON）。

[E] 期望表（8 次运行：4 组 + 4 次按诊断修复的复验；先落日志再跑）
    组     a   b   c   │ P2(set>rst)  P3(set>rst) │ X1(a>b) X2(b>c) P1=X3 │ P2  P3 │ F_all F_1 F_2 F_3 │ 诊断
    T1    16  12   8   │ 15>11        7>3        │  T       T       ON  │ ON  ON │  ON   ON  ON  ON │ 无阻塞
    T2     8  12  16   │ 15>11        7>3        │  F       F       OFF │ ON  ON │ OFF   ON  OFF OFF│ 阻塞=P1
    T2R   19  13   5   │ 15>11        7>3        │  T       T       ON  │ ON  ON │  ON   ON  ON  ON │ 无阻塞 ← 只换位置刺激，边一条不动
    T3    18  14  10   │ 11>15(F)     7>3        │  T       T       ON  │ OFF ON │ OFF  OFF  ON  OFF│ 阻塞=P2
    T3R   18  14  10   │ 15>11        7>3        │  T       T       ON  │ ON  ON │  ON   ON  ON  ON │ 无阻塞 ← 交换 P2 置位/复位
    T4     4  12  16   │ 11>15(F)     7>3        │  F       F       OFF │ OFF ON │ OFF  OFF OFF OFF │ 无单一解
    T4R1   4  12  16   │ 15>11        7>3        │  F       F       OFF │ ON  ON │ OFF   ON  OFF OFF│ 阻塞=P1 ← 单一修复，F_all 仍 OFF（阴性）
    T4R2  17   9   5   │ 15>11        7>3        │  T       T       ON  │ ON  ON │  ON   ON  ON  ON │ 无阻塞 ← 双修复
    P2/P3 位置对 {15,11}、{7,3} 与所有组的 a/c 均不重复，且全部 index≥3 ✓

判据
  1 [D] 先行（含 P1 混合源权重推导、X3 与 a/c 零边断言、期望表）—— 结构保证：[D][E] 在 [G] 之前写入
  2 X3 判定正确 4/4（推断层，含 X1/X2 16/16）
  3 诊断 4/4（含 T4 无单一解）
  4 修复联动：T2R/T3R/T4R2 F_all 翻 ON（3/3）；T4R1 单一修复后仍 OFF（1/1 阴性）
  5 X3 与 E[a]、E[c] 零边逐条断言（每运行 4 条 × 8 = 32，另 40 条全 E 零边）
  6 链外残余 0、nnz 自检
  7 空白：不刺激时全 0

失配则分层判：X3 错（传递层）/ 含 P1 的 AND 腿错（混合源权重）/ 诊断逻辑错。不调参搜索。

硬约束：只写 src/build/p81_chain.py、results/p81_stdout.txt、data/fly-data-chain/；
        不碰其他 data 目录、不改 docs、不 commit；一次跑完。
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
DCHAIN = os.path.join(ROOT, "data", "fly-data-chain")          # 本次新建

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
W_SPARSE = 0.56            # 稀疏源(周期12) → AND：[D2] 解析窗口中值，非搜索

BASE_NNZ = 25582997
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 9 个新建读出节点：推断层 3 + 诊断层 2 + F 层 4
NAMES = ["X1", "X2", "P1", "P2", "P3", "M12", "F_1", "F_2", "F_all"]

GROUPS = [
    dict(tag="T1",   a=16, b=12, c=8,  p2=(15, 11), p3=(7, 3), role="全真"),
    dict(tag="T2",   a=8,  b=12, c=16, p2=(15, 11), p3=(7, 3), role="P1 假（a<b：X1/X2 全 OFF）"),
    dict(tag="T2R",  a=19, b=13, c=5,  p2=(15, 11), p3=(7, 3), role="T2 修复：只换位置刺激，边一条不动"),
    dict(tag="T3",   a=18, b=14, c=10, p2=(11, 15), p3=(7, 3), role="P2 假（P2 置位 11 / 复位 15）"),
    dict(tag="T3R",  a=18, b=14, c=10, p2=(15, 11), p3=(7, 3), role="T3 修复：交换 P2 置位/复位（P40 式）"),
    dict(tag="T4",   a=4,  b=12, c=16, p2=(11, 15), p3=(7, 3), role="双假 P1+P2"),
    dict(tag="T4R1", a=4,  b=12, c=16, p2=(15, 11), p3=(7, 3), role="T4 单一修复（只修 P2）⇒ 应仍 OFF"),
    dict(tag="T4R2", a=17, b=9,  c=5,  p2=(15, 11), p3=(7, 3), role="T4 全修复（P1 位置 + P2 边）⇒ 应 ON"),
]

SUB_MAIN = ["T1", "T2", "T3", "T4"]                 # 诊断矩阵 4 组
SUB_REPAIR_ON = ["T2R", "T3R", "T4R2"]              # 单阻塞修复 ⇒ F_all 应翻 ON
SUB_REPAIR_NEG = ["T4R1"]                           # 双阻塞只修一个 ⇒ F_all 应仍 OFF


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)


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
        if k not in order:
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
    """由语义逐组算出期望；不读任何实测。
       X1 ON ⟺ a>b ； X2 ON ⟺ b>c ； P1 = X3 = X1∧X2 ⟺ a>b 且 b>c
       P2/P3 直接比较器：ON ⟺ 置位端 index > 复位端 index。"""
    x1 = g["a"] > g["b"]
    x2 = g["b"] > g["c"]
    p1 = bool(x1 and x2)
    p2 = bool(g["p2"][0] > g["p2"][1])
    p3 = bool(g["p3"][0] > g["p3"][1])
    f1 = bool(p2 and p3)
    f2 = bool(p1 and p3)
    f3 = bool(p1 and p2)
    fa = bool(p1 and p2 and p3)
    return dict(X1=x1, X2=x2, P1=p1, P2=p2, P3=p3, F_1=f1, F_2=f2, F_3=f3, F_all=fa,
                diag=diag_of(fa, f1, f2, f3))


def onoff(x):
    return "ON " if x else "OFF"


# ────────────────────────────────────────────────────────── 主流程
def main():
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)

    hr("═")
    log("P81  多步推理链：把「推断出来的事实」（X3=X1∧X2，语义 a>c）当作下一步诊断的前提 P1")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("在 P37（三前提诊断 8/8）与 P40（交换置位/复位修复）基础上，把前提层换成一条推断出来的事实")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-chain（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DCHAIN):
        for _ in range(5):
            try:
                shutil.rmtree(DCHAIN)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-chain")
    os.makedirs(DCHAIN, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DCHAIN, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DCHAIN, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DCHAIN, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DCHAIN)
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

    # ─────────────────────────────── [B] 选读出节点
    log(f"\n[B] 选 {len(NAMES)} 个读出节点（{CELL_TYPE}；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(DCHAIN, "brain.npz")) as meta:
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
    # 本轮有 4 个 duty-1 连续节点（X1/X2/P2/P3）同时放电 ⇒ 按「出权最小优先」挑，压残余风险
    safe.sort(key=lambda c: (wmax_out[c], int(out_deg[c]), int(in_deg[c]), c))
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
        return False
    NODE = {nm: int(v) for nm, v in zip(NAMES, picked)}
    for nm in NAMES:
        c = NODE[nm]
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}（单步注入 {GAIN * wmax_out.get(c, 0.0):.6f}）")
    pair_free = all(free_between(NODE[NAMES[i]], NODE[NAMES[j]])
                    for i in range(len(NODE)) for j in range(i + 1, len(NODE)))
    log(f"    {len(NODE)} 节点两两无原生边：{'✓' if pair_free else '✗'}")
    log(f"    9 节点 native max|w_out| 之和 {sum(wmax_out.get(c, 0.0) for c in NODE.values()):.6f}"
        f"（逐个 firing 的最坏叠加仍由残余实测兜底）")
    X1n, X2n, P1n = NODE["X1"], NODE["X2"], NODE["P1"]
    P2n, P3n = NODE["P2"], NODE["P3"]
    M12, F_all, F_1, F_2 = NODE["M12"], NODE["F_all"], NODE["F_1"], NODE["F_2"]

    # ─────────────────────────────── [C] 加载 / 静息 / 空白
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平 + 空白")
    fb = load_fb(DCHAIN, "depth20-orig")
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
    log("[D] 语义推演（跑之前先算清；沿用已验证权重，新口径只做解析定值）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    口径① v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W")
    log(f"    单路跨阈 W > {w_single:.6f}")
    log("")
    log("    [D1] 推断层：X1、X2 直接比较，X3 = X1∧X2 合成「a>c」")
    log(f"        W_SET={W_SET:+g}  W_RST={W_RST:+g}  W_SELF={W_SELF:+g}（P31/P32/P34 已验证）")
    log("        X1 = 比较器(set E[a], reset E[b]) ⇒ ON ⟺ a>b")
    log("        X2 = 比较器(set E[b], reset E[c]) ⇒ ON ⟺ b>c")
    log(f"        X3 = AND(X1, X2)，每路 W_AND={W_AND:g}（双连续源）：单路 v_ss="
        f"{vss(W_AND):.6f} <1 静默；双路 v_ss={vss(2 * W_AND):.6f} >1 点火")
    log(f"        ⇒ X3 末窗 ON ⟺ (a>b 且 b>c)；输出为周期 n_fire={n_fire(2 * W_AND)} 的稀疏源"
        f"（占空 ~{1.0 / n_fire(2 * W_AND):.3f}）")
    log("        ⇒ X3 从此就是一个「已验证的事实源」：它不知道自己由谁合成，也没有通往 E[a]/E[c] 的边")
    log("")
    log("    [D2] 诊断层权重：两口径，按该级输入源实测占空比选（P30/P37 教训）")
    log(f"        连续源(duty≡1) 每路 {W_AND:g}：X1→X3、X2→X3、P2→F_1、P3→F_1、P2→M12、P3→F_2、P3→F_all")
    log(f"        稀疏源(周期12) {W_SPARSE:g}：P1→M12、P1→F_2、M12→F_all —— 三条混合腿，输入形态完全相同")
    log("            （一路连续 duty-1 @0.103 + 一路周期 12 脉冲）⇒ 共用同一解析窗口：")
    d12 = d ** 12
    d13 = d ** 13
    v_pre = vss(W_AND) * (1 - d12)
    lower = (1 - (v_pre * d + tonic + GAIN * W_AND)) / GAIN
    e_coef = GAIN * d12 / (1 - d13)
    upper = (1 - v_rest) / (GAIN + d * e_coef)
    log(f"        下界（连续 ON 且脉冲 ON ⇒ 必须点火）")
    log(f"            到达拍 v_pre = v_ss({W_AND:g})*(1-decay^12) = {v_pre:.6f}")
    log(f"            拍内 v' = v_pre*decay + tonic + gain*({W_AND:g}+W) = "
        f"{v_pre * d + tonic + GAIN * W_AND:.6f} + {GAIN:g}*W ≥ 1  ⇒  W ≥ {lower:.6f}")
    log(f"        上界（连续 OFF 且脉冲 ON ⇒ 必须静默；T2/T3/T4 的含 P1 腿即此情形）")
    log(f"            无连续输入：e = gain*decay^12/(1-decay^13)*W = {e_coef:.6f}*W")
    log(f"            峰值 v_peak = v_rest + (gain + decay*e_coef)*W = {v_rest:.6f} + "
        f"{GAIN + d * e_coef:.6f}*W < 1  ⇒  W < {upper:.6f}")
    win_ok = (lower <= W_SPARSE < upper)
    log(f"        窗口 W_SPARSE ∈ [{lower:.5f}, {upper:.5f})；取 {W_SPARSE:g}"
        f"（中值 {0.5 * (lower + upper):.4f}）  {'✓ 在窗口内' if win_ok else '✗ 不在窗口内'}")
    log(f"            余量：点火侧 v'={v_pre * d + tonic + GAIN * (W_AND + W_SPARSE):.4f}（≥1，+"
        f"{v_pre * d + tonic + GAIN * (W_AND + W_SPARSE) - 1:.4f}）；"
        f"静默侧峰值 {v_rest + (GAIN + d * e_coef) * W_SPARSE:.4f}（<1，"
        f"{v_rest + (GAIN + d * e_coef) * W_SPARSE - 1:+.4f}）")
    log(f"        ⇒ 含 P1 的 AND 腿：两路齐 ⇒ 周期 {n_fire(2 * W_AND)} 稀疏点火；只有 P1 ⇒ 静默。"
        f"F_1 仍是双连续 AND（{100 / n_fire(2 * W_AND):.0f}% 占空）")
    log("")
    log("    [D3] X3 与 E[a]、E[c] 零边（结构断言，不是观察）")
    log("        X3 的唯一入边来自 X1、X2；E[a] 只进 X1，E[c] 只进 X2；选取读出节点时已强制"
        "「与 E/I 链节点无原生边」")
    log("        ⇒ 每组对接线后的 W 断言 4 条：W[E[a],X3]、W[X3,E[a]]、W[E[c],X3]、W[X3,E[c]] 全为 None")
    log("        ⇒ 另对全部 20 个 E 节点做 40 条零边全查（X3 与整条链无任何边）")
    log("        逻辑注记（不跑）：X3 ON ⇒ a>c（必要）；a>c ⇏ X3 ON —— 例 (a,b,c)=(16,8,12)：")
    log("            a>c 真、b<c 假 ⇒ X3 OFF。故 X3 ≠ 直接比较首尾，它严格强于 a>c。")
    log("")
    log("    [D4] 诊断规则可达性（同 P37，真值表已证）")
    log("        F_1=P2∧P3，F_2=P1∧P3，F_3=P1∧P2，F_all=P1∧P2∧P3")
    log("        任两个 F_i ON ⇒ 三前提全真 ⇒ F_all ON ⇒ F_all OFF 时只可能「单 ON（唯一阻塞）」或")
    log("        「全 OFF（≥2 条为假 ⇒ 无单一解）」；多 ON 分支逻辑不可达。")
    log("")
    log("    [D5] 瞬态检查：比较器「先置位后复位」才有瞬态 [set,reset)。本矩阵中")
    log("        X1/X2/X3 与 P2/P3 的成立时刻互不依赖（各由自己的 E 位置对决定），")
    log("        AND 节点无自持 ⇒ 即使瞬态重叠点火也不锁存，末窗读数不受影响。")

    # ─────────────────────────────── [E] 期望表（先写，跑之前）
    log("\n" + "═" * 104)
    log("[E] 期望表：4 组诊断矩阵 + 4 次按诊断修复的复验（由 [D] 推演逐组算出，在任何一次运行之前写入）")
    log("═" * 104)
    log("  诊断规则：F_all ON ⇒ 无阻塞；F_all OFF 时 ON 的 F_i 恰 1 个 ⇒ 阻塞=该前提；0 个 ⇒ 无单一解")
    log("")
    log("  ── 推断层（X3 由两个前提合成；与 a、c 零边）")
    log(f"  {'组':<6s}{'a':>3s}{'b':>3s}{'c':>3s} │{'X1(a>b)':>9s}{'X2(b>c)':>9s}{'P1=X3':>8s} │ 语义 a>c │ 角色")
    for g in GROUPS:
        x = expect_row(g)
        g["exp"] = x
        log(f"  {g['tag']:<6s}{g['a']:>3d}{g['b']:>3d}{g['c']:>3d} │"
            f"{onoff(x['X1']):>9s}{onoff(x['X2']):>9s}{onoff(x['P1']):>8s} │"
            f"{'真' if g['a'] > g['c'] else '假':>7s} │ {g['role']}")
    log("")
    log("  ── 诊断层（P1=推断出的事实，稀疏；P2/P3 直接比较）")
    log(f"  {'组':<6s}{'P2对':>8s}{'P3对':>8s} │{'P1':>6s}{'P2':>6s}{'P3':>6s}"
        f" │{'F_all':>7s}{'F_1':>6s}{'F_2':>6s}{'F_3':>6s} │ 诊断")
    for g in GROUPS:
        x = g["exp"]
        log(f"  {g['tag']:<6s}{g['p2'][0]:>3d}>{g['p2'][1]:<4d}{g['p3'][0]:>3d}>{g['p3'][1]:<4d} │"
            f"{onoff(x['P1']):>6s}{onoff(x['P2']):>6s}{onoff(x['P3']):>6s} │"
            f"{onoff(x['F_all']):>7s}{onoff(x['F_1']):>6s}{onoff(x['F_2']):>6s}{onoff(x['F_3']):>6s} │"
            f" {x['diag']}")
    exp_main = {g["tag"]: g["exp"] for g in GROUPS}
    log("")
    log("  修复联动期望：T2R/T3R/T4R2 ⇒ F_all ON（阻塞项已修）；T4R1 ⇒ F_all OFF（阴性：P1 仍假，诊断应改指 P1）")
    log(f"  规模：8 次运行 × 9 节点；X1/X2 16 条、P2/P3 16 条、F 层 32 条、X3 4 条、诊断 8 条、"
        f"零边 8×4 + 8×40 条")
    log(f"  位置合法性：P2/P3 位置对 {GROUPS[0]['p2']}、{GROUPS[0]['p3']}；"
        f"各 a/c 集合 {{{', '.join(str(g_[k]) for g_ in GROUPS for k in ('a', 'c'))}}} —— 与 P2/P3 无交集；全部 ≥3 ✓")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（已验证值照用不改；唯一新口径 W_SPARSE 为解析定值）")
    log("═" * 104)
    log(f"    L1 比较器 ×5  W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}      P31/P32/P34 已验证")
    log(f"    L2 双连续 AND 每路 W_AND={W_AND:g}（X1,X2→X3）          P26/P32 已验证（单路 0.9428 静默 / 双路 1.1133 周期 12）")
    log(f"    L3 稀疏源→AND W_SPARSE={W_SPARSE:g}（P1→M12、P1→F_2、M12→F_all）  [D2] 窗口 [{lower:.4f}, {upper:.4f}) 中值，无搜索")
    log(f"    时序      观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数      比较器 4×3=12（X1/X2/P2/P3）+ X3 双连续腿 2 + F 层 8 ⇒ 每组新增 22 条（全部为新增对，无原生边）")
    log("    未使用    NOT / OR / D（本轮不涉及）")

    watch_all = E + list(I_LIST) + [NODE[n] for n in NAMES]

    # ─────────────────────────────────────────────────────── 执行器
    def execute(label, g, spec, stim_nodes, role_nodes, note=""):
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
            log(f"     接线 {lab:<50s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        # [D3] 零边断言（在接线后的 W 上做，逐条）
        ze = []
        for pos in (g["a"], g["c"]):
            for pre, post, lab in ((P1n, E[pos], f"X3→E{pos}"),
                                   (E[pos], P1n, f"E{pos}→X3")):
                got = edge_val(Wn, pre, post)
                ze.append((lab, got, got is None))
        ze_all = []
        for pos in range(len(E)):
            for pre, post, lab in ((P1n, E[pos], f"X3→E{pos}"), (E[pos], P1n, f"E{pos}→X3")):
                got = edge_val(Wn, pre, post)
                ze_all.append((lab, got, got is None))
        n_ze_ok = sum(1 for _, _, ok in ze if ok)
        n_zeall_ok = sum(1 for _, _, ok in ze_all if ok)
        log(f"     零边断言 X3 vs a=E{g['a']} / c=E{g['c']}：{n_ze_ok}/4 "
            f"{'✓' if n_ze_ok == 4 else '✗ ' + str([t for t in ze if not t[2]])}")
        log(f"     零边全查 X3 vs 全部 {len(E)} 个 E 节点（双向 {2 * len(E)} 条）：{n_zeall_ok}/{2 * len(E)} "
            f"{'✓' if n_zeall_ok == 2 * len(E) else '✗'}")
        sz = save_W(DCHAIN, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}"
            f"（前 {STIM_STEPS} 步）")
        fb = load_fb(DCHAIN, label)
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
                   v_all=r["v"], secs=r["secs"], ze=ze, n_ze_ok=n_ze_ok,
                   n_zeall_ok=n_zeall_ok)
        for nm, n in role_nodes:
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            duty = len(late) / (STEPS - LATE_T)
            log(f"     {nm:<5s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                f"末窗 {len(late):>3d}  占空 {duty:>5.2f}  末电位 {r['v'][n]:.6f}  "
                f"间隔集合 {li['gaps']}  稳定周期 {li['G']}  锁相 {li['lock']}")
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"],
                           stable_n=li["stable_n"], duty=duty)
        del fb
        gc.collect()
        return out

    def build_spec(g):
        a, b, c = g["a"], g["b"], g["c"]
        p2s, p2r = g["p2"]
        p3s, p3r = g["p3"]
        return [
            # ── 推断层 L1：X1=比较器(a,b)、X2=比较器(b,c)
            (E[a], X1n, W_SET, f"E{a}(#{E[a]}) → X1 置位 {W_SET:+g}"),
            (E[b], X1n, W_RST, f"E{b}(#{E[b]}) → X1 复位 {W_RST:+g}"),
            (X1n, X1n, W_SELF, "X1 → X1 自持（锁存）"),
            (E[b], X2n, W_SET, f"E{b}(#{E[b]}) → X2 置位 {W_SET:+g}"),
            (E[c], X2n, W_RST, f"E{c}(#{E[c]}) → X2 复位 {W_RST:+g}"),
            (X2n, X2n, W_SELF, "X2 → X2 自持（锁存）"),
            # ── 推断层 L2：X3 = X1 ∧ X2（双连续源，每路 W_AND）—— X3 与 E[a]/E[c] 无任何边
            (X1n, P1n, W_AND, f"X1 → X3(P1) {W_AND:g}（双连续腿 1）"),
            (X2n, P1n, W_AND, f"X2 → X3(P1) {W_AND:g}（双连续腿 2）"),
            # ── 诊断层 L1'：P2、P3 直接比较器
            (E[p2s], P2n, W_SET, f"E{p2s}(#{E[p2s]}) → P2 置位 {W_SET:+g}"),
            (E[p2r], P2n, W_RST, f"E{p2r}(#{E[p2r]}) → P2 复位 {W_RST:+g}"),
            (P2n, P2n, W_SELF, "P2 → P2 自持（锁存）"),
            (E[p3s], P3n, W_SET, f"E{p3s}(#{E[p3s]}) → P3 置位 {W_SET:+g}"),
            (E[p3r], P3n, W_RST, f"E{p3r}(#{E[p3r]}) → P3 复位 {W_RST:+g}"),
            (P3n, P3n, W_SELF, "P3 → P3 自持（锁存）"),
            # ── 诊断层 L2'：F_3=M12=P1∧P2（混合腿）、F_1=P2∧P3（双连续）、F_2=P1∧P3（混合腿）
            (P1n, M12, W_SPARSE, f"P1 → M12(F_3) {W_SPARSE:g}（稀疏腿）"),
            (P2n, M12, W_AND, f"P2 → M12(F_3) {W_AND:g}（连续腿）"),
            (P2n, F_1, W_AND, f"P2 → F_1 {W_AND:g}（F_1=P2∧P3 双连续）"),
            (P3n, F_1, W_AND, f"P3 → F_1 {W_AND:g}（F_1=P2∧P3 双连续）"),
            (P1n, F_2, W_SPARSE, f"P1 → F_2 {W_SPARSE:g}（F_2=P1∧P3 稀疏腿）"),
            (P3n, F_2, W_AND, f"P3 → F_2 {W_AND:g}（F_2=P1∧P3 连续腿）"),
            # ── 诊断层 L3'：F_all = (P1∧P2)∧P3 = M12 ∧ P3（混合腿）
            (M12, F_all, W_SPARSE, f"M12 → F_all {W_SPARSE:g}（稀疏腿）"),
            (P3n, F_all, W_AND, f"P3 → F_all {W_AND:g}（连续腿）"),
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
    log("[G] 推断链 + 诊断链：逐组运行（4 组矩阵 + 4 次修复复验）")
    log("═" * 104)
    res = {}
    for g in GROUPS:
        x = g["exp"]
        note = (f"a=E{g['a']} b=E{g['b']} c=E{g['c']}  P2={g['p2'][0]}>{g['p2'][1]}  P3={g['p3'][0]}>{g['p3'][1]}  "
                f"期望 X3={'ON' if x['P1'] else 'OFF'} P2={'ON' if x['P2'] else 'OFF'} P3={'ON' if x['P3'] else 'OFF'}"
                f" → F_all={'ON' if x['F_all'] else 'OFF'}  诊断期望「{x['diag']}」")
        r = execute(f"组 {g['tag']}", g, build_spec(g), [E[0]],
                    [(nm, NODE[nm]) for nm in NAMES], note)
        m = {nm: r[nm]["on"] for nm in NAMES}
        ok_x = {k: (m[k] == x[k]) for k in ("X1", "X2")}
        ok_p = {k: (m[k] == x[k]) for k in ("P1", "P2", "P3")}
        ok_f = {k: (m[k] == x["F_3" if k == "M12" else k])
                for k in ("M12", "F_1", "F_2", "F_all")}
        f_all_by_meas = m["P1"] and m["P2"] and m["P3"]
        ok_fall_meas = (m["F_all"] == f_all_by_meas)
        diag_m = diag_of(m["F_all"], m["F_1"], m["F_2"], m["M12"])
        ok_diag = (diag_m == x["diag"])
        r["ok_x"], r["ok_p"], r["ok_f"], r["ok_diag"] = ok_x, ok_p, ok_f, ok_diag
        r["diag_meas"], r["diag_exp"] = diag_m, x["diag"]
        r["ok_fall_meas"] = ok_fall_meas
        r["meas"] = m
        log(f"     ⇒ 推断层 X1 {onoff(m['X1'])} / X2 {onoff(m['X2'])} 期望 {onoff(x['X1'])}/{onoff(x['X2'])}  "
            f"{sum(ok_x.values())}/2 {'✓' if all(ok_x.values()) else '✗'}   "
            f"⇒ X3 {onoff(m['P1'])} 期望 {onoff(x['P1'])} {'✓' if ok_p['P1'] else '✗'}"
            f"（a>b 且 b>c = {x['P1']}，a>c = {g['a'] > g['c']}）")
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
    log("[H] 结果表（五层：X1/X2 → X3=P1 → P2/P3 → F_3/F_1/F_2 → F_all → 诊断）")
    log("═" * 104)
    log(f"  {'组':<6s}{'a':>3s}{'b':>3s}{'c':>3s} │{'X1':>5s}{'X2':>5s}{'X3':>5s}"
        f" │{'P2':>5s}{'P3':>5s} │{'M12':>5s}{'F_1':>5s}{'F_2':>5s}{'F_all':>6s} │"
        f"{'诊断实测':<13s}{'诊断期望':<13s}{'✓':>3s}")
    for g in GROUPS:
        r, x = res[g["tag"]], g["exp"]
        m = r["meas"]
        log(f"  {g['tag']:<6s}{g['a']:>3d}{g['b']:>3d}{g['c']:>3d} │"
            f"{onoff(m['X1']):>5s}{onoff(m['X2']):>5s}{onoff(m['P1']):>5s} │"
            f"{onoff(m['P2']):>5s}{onoff(m['P3']):>5s} │"
            f"{onoff(m['M12']):>5s}{onoff(m['F_1']):>5s}{onoff(m['F_2']):>5s}{onoff(m['F_all']):>6s} │"
            f"{r['diag_meas']:<13s}{r['diag_exp']:<13s}{'✓' if r['ok_diag'] else '✗':>3s}")

    # ═══════════════════════════════ [I] 逐拍
    log("\n" + "═" * 104)
    log("[I] 逐拍（头 30 / 尾 30，全部 9 节点）")
    log("═" * 104)
    for g in GROUPS:
        log("")
        trace_block(res[g["tag"]],
                    f"组 {g['tag']} a=E{g['a']} b=E{g['b']} c=E{g['c']} P2={g['p2']} P3={g['p3']}",
                    NAMES)

    # ═══════════════════════════════ [J] 失配详查 + 判据
    log("\n" + "═" * 104)
    log("[J] 失配详查（如无失配则本节只有「无失配」一行）")
    log("═" * 104)
    INPUT_MAP = {          # AND 节点的输入（用于失配判读）
        "P1": ("X1", "X2"),
        "M12": ("P1", "P2"),
        "F_1": ("P2", "P3"),
        "F_2": ("P1", "P3"),
        "F_all": ("M12", "P3"),
    }
    mismatches = []
    for g in GROUPS:
        r = res[g["tag"]]
        for k in ("X1", "X2", "P1", "P2", "P3", "M12", "F_1", "F_2", "F_all"):
            if not r["ok_x"].get(k, True) or not r["ok_p"].get(k, True) or not r["ok_f"].get(k, True):
                mismatches.append((g, k))
    if not mismatches:
        log("    无失配：8 组 × 9 节点全部与推演一致。")
    for g, k in mismatches:
        r, x = res[g["tag"]], g["exp"]
        node = NODE[k]
        exp_on = x["F_3" if k == "M12" else k]
        got = r["meas"][k]
        log(f"\n    ⚠ 组 {g['tag']} {k}#{node}：期望 {onoff(exp_on)} 实测 {onoff(got)}")
        log(f"      末 30 拍逐拍（t={STEPS - TRACE_N}..{STEPS - 1}）：")
        log("        " + "".join(str(t % 10) for t in range(STEPS - TRACE_N, STEPS)))
        log("        " + bits(r["per_step_raw"], node, STEPS - TRACE_N, STEPS))
        log(f"      末电位 {r[k]['v_end']:.6f}（v_rest={v_rest:.6f}，单连续档 {vss(W_AND):.6f}，"
            f"双连续档 {vss(2 * W_AND):.6f}，稀疏静默峰 {v_rest + (GAIN + d * e_coef) * W_SPARSE:.6f}）"
            f"  末窗 {r[k]['late']}  间隔 {r[k]['gaps']}")
        if k in ("P2", "P3"):
            s_i, r_i = g["p2"] if k == "P2" else g["p3"]
            log(f"      输入 E{s_i} 首放 {r['first'][E[s_i]]}（置位端）、E{r_i} 首放 "
                f"{r['first'][E[r_i]]}（复位端）；期望 {'置位更晚' if s_i > r_i else '复位更晚或同时'}")
            log("      判断：比较器机理已验证 ⇒ 失配优先查接线（set/rst 是否接反）")
        elif k in ("X1", "X2"):
            s_i, r_i = (g["a"], g["b"]) if k == "X1" else (g["b"], g["c"])
            log(f"      输入 E{s_i}（置位）/ E{r_i}（复位）；判断：传递层接线问题，不调参")
        else:
            i1, i2 = INPUT_MAP[k]
            st = [(nm, r[nm]["on"], r[nm]["duty"]) for nm in (i1, i2)]
            n_on = sum(1 for _, o, _ in st if o)
            log("      输入：" + "  ".join(f"{nm}={onoff(o)}占空{du:.2f}" for nm, o, du in st))
            sparse_in = any(nm in ("P1", "M12") for nm in (i1, i2))
            if got and not exp_on:
                if n_on >= 2:
                    verdict = "两路输入都 ON 却点亮 ⇒ 接线错（或期望推演错）"
                elif n_on == 1:
                    verdict = ("单路静默被打破（0.9428 档问题）" if not sparse_in
                               else "单路稀疏腿越界（W_SPARSE 上界失效）")
                else:
                    verdict = "0 路输入却点亮 ⇒ 接线错"
            elif exp_on and not got:
                if n_on < 2:
                    verdict = f"输入只有 {n_on} 路 ON ⇒ 上游前提层问题"
                elif sparse_in:
                    verdict = (f"混合腿未点火：末电位 {r[k]['v_end']:.4f} ⇒ 查 W_SPARSE 下界"
                               f"（解析 {lower:.4f}）")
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

    def hits(tags, key):
        return sum(1 for t in tags if res[t][key])

    x12_hits = sum(sum(res[g["tag"]]["ok_x"].values()) for g in GROUPS)
    x3_main = sum(1 for t in SUB_MAIN if res[t]["ok_p"]["P1"])
    diag_main = sum(1 for t in SUB_MAIN if res[t]["ok_diag"])
    f_layer_hits = sum(sum(res[g["tag"]]["ok_f"].values()) for g in GROUPS)
    fall_meas_hits = sum(1 for g in GROUPS if res[g["tag"]]["ok_fall_meas"])
    rep_on = [t for t in SUB_REPAIR_ON if res[t]["meas"]["F_all"]]
    rep_neg = [t for t in SUB_REPAIR_NEG if not res[t]["meas"]["F_all"]]
    ze_hits = sum(res[t]["n_ze_ok"] for t in res)
    ze_tot = 4 * len(GROUPS)
    zeall_hits = sum(res[t]["n_zeall_ok"] for t in res)
    zeall_tot = 2 * len(E) * len(GROUPS)
    resid_ok = all(res[g["tag"]]["resid"] == 0 for g in GROUPS)
    nnz_ok_all = all(res[g["tag"]]["nnz_ok"] for g in GROUPS)

    log("\n  判据1  [D] 先行（含 P1 混合源权重推导 / X3 零边断言 / 期望表）：✓（[D][E] 在 [G] 首次运行前写入）")
    log(f"\n  判据2【推断层】X3 判定正确：{x3_main}/4  {'✓' if x3_main == 4 else '✗'}"
        f"   （X1/X2 直接比较 {x12_hits}/{2 * len(GROUPS)}）")
    for t in SUB_MAIN + SUB_REPAIR_ON + SUB_REPAIR_NEG:
        r, g = res[t], next(gg for gg in GROUPS if gg["tag"] == t)
        log(f"    {t:<5s} a=E{g['a']:<3d} b=E{g['b']:<3d} c=E{g['c']:<3d}  X1 {onoff(r['meas']['X1'])}"
            f" X2 {onoff(r['meas']['X2'])}  ⇒ X3 实测 {onoff(r['meas']['P1'])} / 期望 {onoff(g['exp']['P1'])}"
            f"  {'✓' if r['ok_p']['P1'] else '✗'}")
    log(f"\n  判据3【核心】诊断正确：{diag_main}/4  {'✓' if diag_main == 4 else '✗'}（含 T4 无单一解）")
    for t in SUB_MAIN:
        r = res[t]
        log(f"    {t:<4s} 实测「{r['diag_meas']:<12s}」 期望「{r['diag_exp']:<12s}」  "
            f"{'✓' if r['ok_diag'] else '✗'}")
    log(f"\n  判据4【修复联动】单阻塞修复后 F_all 翻 ON：{len(rep_on)}/{len(SUB_REPAIR_ON)}  "
        f"{'✓' if len(rep_on) == len(SUB_REPAIR_ON) else '✗'}")
    for t in SUB_REPAIR_ON:
        r, g = res[t], next(gg for gg in GROUPS if gg["tag"] == t)
        log(f"    {t:<5s} 修复后 P1 {onoff(r['meas']['P1'])} P2 {onoff(r['meas']['P2'])} "
            f"P3 {onoff(r['meas']['P3'])} ⇒ F_all {onoff(r['meas']['F_all'])}  诊断「{r['diag_meas']}」  "
            f"{'✓' if r['meas']['F_all'] else '✗'}")
    log(f"    双阻塞只修一个（阴性）：{len(rep_neg)}/{len(SUB_REPAIR_NEG)} 仍 OFF  "
        f"{'✓' if len(rep_neg) == len(SUB_REPAIR_NEG) else '✗'}")
    for t in SUB_REPAIR_NEG:
        r = res[t]
        log(f"    {t:<5s} 只修 P2 后 P1 仍 {onoff(r['meas']['P1'])} ⇒ F_all {onoff(r['meas']['F_all'])}"
            f"  诊断「{r['diag_meas']}」（应改指 P1）  {'✓' if not r['meas']['F_all'] else '✗'}")
    log(f"\n  判据5  X3 与 a/c 零边：{ze_hits}/{ze_tot}  {'✓' if ze_hits == ze_tot else '✗'}"
        f"   ；X3 vs 全部 E 节点双向零边：{zeall_hits}/{zeall_tot} "
        f"{'✓' if zeall_hits == zeall_tot else '✗'}")
    for t in res:
        r, g = res[t], next(gg for gg in GROUPS if gg["tag"] == t)
        detail = "  ".join(f"{lab}={got}" for lab, got, ok in r["ze"])
        log(f"    {t:<5s} a=E{g['a']:<3d} c=E{g['c']:<3d}  {detail}   {r['n_ze_ok']}/4")
    log(f"\n  判据6  链外残余：{sum(1 for g in GROUPS if res[g['tag']]['resid'] == 0)}/{len(GROUPS)} 为 0  "
        f"{'✓' if resid_ok else '✗'}   ；nnz 自检全通过：{'✓' if nnz_ok_all else '✗'}")
    log(f"\n  判据7  空白（不刺激 60 步）：{'✓ 全 0' if blank == 0 else '✗ 非 0'}（[C] 段）")
    log("\n  附：各 F_i 与 P1 的末窗占空比（含 P1 的腿预期稀疏 ~"
        f"{100 / n_fire(2 * W_AND):.0f}%，弱点火属机理而非缺陷）")
    log(f"    {'组':<6s}{'P1(X3)':>24s}{'P2':>12s}{'P3':>12s}{'M12(F3)':>24s}{'F_1':>24s}"
        f"{'F_2':>24s}{'F_all':>24s}")
    for g in GROUPS:
        r = res[g["tag"]]
        cell = []
        for nm in ("P1", "P2", "P3", "M12", "F_1", "F_2", "F_all"):
            e = r[nm]
            cell.append(f"{e['late']:>3d}/{STEPS - LATE_T} d={e['duty']:.2f} G={str(e['G']):<4s}")
        log(f"    {g['tag']:<6s}" + "".join(f"{c:>24s}" if i < 2 or i > 2 else f"{c:>12s}"
                                            for i, c in enumerate(cell)))

    # ─────────────────────────────── [K] 判定
    ok = (x3_main == 4) and (diag_main == 4) and (len(rep_on) == len(SUB_REPAIR_ON)) \
        and (len(rep_neg) == len(SUB_REPAIR_NEG)) and (ze_hits == ze_tot) \
        and (zeall_hits == zeall_tot) and resid_ok and nnz_ok_all and (fall_meas_hits == len(GROUPS))
    log("\n" + "═" * 104)
    log(f"[K] 判定：多步推理链（推断事实当前提）{'成立' if ok else '有未通过项'}")
    log(f"    X3 推断 {x3_main}/4   诊断 {diag_main}/4   修复联动 {len(rep_on)}/{len(SUB_REPAIR_ON)}"
        f" + 阴性 {len(rep_neg)}/{len(SUB_REPAIR_NEG)}   零边 {ze_hits}/{ze_tot}   "
        f"残余 {'全 0' if resid_ok else '非 0'}   nnz {'全过' if nnz_ok_all else '有失败'}")
    log("    机制读数：")
    log(f"      - 第一步：X1/X2 直接比较（W_SET/W_RST/W_SELF 已验证）⇒ X3=X1∧X2 每路 {W_AND:g}，"
        f"输出周期 {n_fire(2 * W_AND)} 稀疏 —— 事实是在中间节点上「合成」出来的")
    log(f"      - 第二步：X3 只接 X1、X2，与 E[a]、E[c] 及全部 E 零边（{zeall_hits}/{zeall_tot} 条断言）；"
        f"却仍被判为 P1 参与诊断 ⇒ 推断出的结论确实被当作前提使用")
    log(f"      - 第三步：P1 是稀疏源、P2/P3 是连续源 ⇒ 含 P1 的三条 AND 腿按混合源 {W_SPARSE:g}"
        f"（窗口 [{lower:.4f}, {upper:.4f})），双连续腿仍 {W_AND:g}")
    log("      - 修复分两种口径且都生效：P1 阻塞 ⇒ 换位置刺激（边一条不动）；")
    log("        P2/P3 阻塞 ⇒ 交换该比较器置位/复位（P40 式）；双阻塞只修一个仍 OFF（诊断改指剩余阻塞项）")
    log("═" * 104)
    log("输出：results/p81_stdout.txt")
    log("═" * 104)
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
