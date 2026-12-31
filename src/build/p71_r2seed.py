"""P71：rank-2 全硬化版的跨 seed 检验（P70 接线原样 = 69 节点/198 边；唯一变量 = 噪声 seed ∈ {11,22,33,44}）

实验设计（与 p70_r2veto2.py 完全相同的接线/权重/参数，单变量 = fb.reset(seed) 的噪声流）：
    - P70 (seed=11) 三档全 24/24 + one-hot 24/24（0/0.05/0.1）；nP 深压恢复 k=13 ≥ P 实测周期
      12+0.5 = 12.5 是一条窄缝（同 P66 h=13 口径）—— 本实验检验该窗结构是否跨 seed 稳定。
    - seed ∈ {11, 22, 33, 44}；seed=11 与 P70 同流 ⇒ 一致性复现校验（P70 0.1 档 24/24 ⇒ 预期逐组一致）。
    - 每 seed：amp=0.1 档 × 24 排列（核心档，最严）+ 空白 amp=0/0.1；amp=0.05 省（0.1 是最严档）。
    - amp=0 回归（seed 无关，hz=0 无事件）作接线门，先行于全部噪声档。

[D] 解析（写在任何一次仿真之前；[D] 段在日志中先于全部仿真）
    结构量（seed 无关，四 seed 逐位相同）：
        nC 占空（P69 原样）：比较器 ON ⇒ nC 静默（满打 0.993<1）；OFF ⇒ 每拍放电；恢复 k=1 拍
        nP 占空（P70 原样）：P ON 每发脉冲压 −54 电位，恢复 k=13 拍 ≥ P 实测周期 12+0.5
            ⇒ P ON 期间 nP 恒 0（轨道峰值 0.838<1）；P OFF 后 13 拍内建立否决，晚窗 t≥220 无缺口
        Q 否决深度：稀疏单路 −0.701186（余量 1.701186）/ 连续单腿 −0.712200（余量 1.712200）；
            0.1 满打渐近 0.595797 / −0.160535 均 <1 ⇒ 任何 seed 结构不放电（目标余量 ≥0.09）
        双输入确认：真块双 ON ⇒ nP=nC≡0 ⇒ 否决边贡献恰为 0（不伤真块）
    预测（P67 argmax 跨 seed 先例：四 seed 全 24/24、低余量项 4/4 归因运气、0 结构）：
        四 seed amp=0.1 均 24/24 + one-hot 24/24；seed=11 复现 P70；判据3 容忍每 seed ≤2 组掉档
    seed 敏感量（结构量之外，逐项）：
        a) nP 恢复窗 vs P 周期相位（窄缝 k=13 vs 12，仅 0.5 拍余量）—— 噪声改变 P 脉冲相位；
           trough≈0.35 处连发使 nP 短暂 ≥1 ⇒ 压真 Q ⇒ 假 OFF；概率 ~1e-4/nP/全程（[D2b] 口径）
        b) H/S/比较器 v_rest 晚窗 3 连发 p≈1.4e-5/拍位 —— 纯运气项，逐 seed 独立抽样
        c) E 链重触发复位比较器（假 OFF）：P69/P70 同噪声同细胞实测 0；跨 seed 如实报
        d) 空白 0.1 判定层点火：seed 依赖（P67 s33 先例）⇒ 多记不判死
    失败归因口径：nP 占空失配（真 P ON 而 nP 末窗 >0 等）= 结构（k=13 相位不匹配）；
        占空正常 + 晚窗连发触发 = 运气（窗末叠噪声）；逐组打印触发拍与 nP 占空

判据（任务书 6 条）
  1 [D] 先行（本段 + [D1]–[D7] 在任何一次仿真之前写入日志）
  2 seed=11 复现 24/24（一致性校验：与 P70 同噪声流）
  3 四 seed 全部 ≥22/24 且 one-hot 破坏 ≤2（核心）
  4 每 seed 假块峰值余量（nP/Q 层，最小 ≥0.09）
  5 失败组逐 seed 表（若有：组号 + 触发拍 + 归因 运气 vs 结构）
  6 nnz 自检、回读、空白（0.1 空白判定层按多记不判死，参考 P67 s33 事件）

硬约束：只写 src/build/p71_r2seed.py、results/p71_stdout.txt（stdout 重定向）、
        data/fly-data-r2seed/；不碰其他 data 目录；不改 docs；不 commit；一次写完一次跑完。
"""
from __future__ import annotations

import gc
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from itertools import permutations

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D20 = os.path.join(ROOT, "data", "fly-data-depth20")          # 原件（只读）
DR2V = os.path.join(ROOT, "data", "fly-data-r2seed")          # 本次新建（唯一写的数据目录）

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220               # 观察窗 t≥220（STEPS=320）
TRACE_N = 30

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0               # 比较器置位（P31/P32/P34/P37 已验证照用）
W_RST = -60.0              # 比较器复位
W_SELF = 30.0              # 比较器自持（锁存）
W_AND = 0.103              # 双连续源 AND 每路 / 混合源连续路（P26/P32/P37 已验证）
W_SPARSE = 0.56            # 稀疏源(周期12) → AND（P37 解析窗口 [0.4241,0.7025) 中值）
W_OR = 1.6                 # 稀疏源(周期12) → OR 每路（P35/P36 已验证）

BASE_NNZ = 25582997
N_EDGES = 198              # 每组新增边：150（P69 原样）+ 48（Q 否决：Z→nP 12 + P→nP 12 + nP→Q 12 + nC→Q 12）
W_VETO = -1.00             # n→P/n→Q 否决深度（P66/P69 口径；[D] 反推最浅 −0.074763 ⇒ 13× 保守）
W_NOT_Z = 3.0              # Z→n 常驱动（nC/nP 同款）
W_NOT_C = -3.2             # 比较器→nC 抑制（nC 口径，duty-100 源）
W_NOT_P = -180.0           # 真 P→nP 深压（P62/P66 nM 深压去抖口径；周期-12 稀疏源专用）
W_Z_SET = 60.0             # E0→Z 置位（比较器同款）
W_Z_SELF = 30.0            # Z 自持（锁存）
CELL_PRIORITY = ["KCab", "T2a", "T5a", "T3", "pDm8"]   # 类型白名单（KCab 池不足顺延）

# 噪声档（P52/…/P63 同口径：hz=1.2 ⇒ p=0.024/拍/神经元）—— 解析用 2 档（0.05 已省，0.1 是最严档）
NOISE = [
    (0.00, 0.0, "零噪声基线（回归档；seed 无关）"),
    (0.10, 1.2, "P39 空白点火档 / P55 训练噪声档（P70 seed=11 同档 24/24）"),
]
# 跨 seed 实验（P71 唯一变量）：执行/报表用 COND 扁平化 (seed, amp, hz, why)，
# stats/blanks 按其下标索引：li=0 → amp=0 回归门（seed 无关）；li=1..4 → amp=0.1 × 四 seed
SEEDS = [11, 22, 33, 44]
COND = [(11, 0.00, 0.0, "回归（seed 无关）")]
COND += [(s, 0.10, 1.2, f"核心档 seed={s}") for s in SEEDS]

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

LABELS = ["W", "X", "Y", "Z"]
PAIRS6 = [("W", "X"), ("W", "Y"), ("W", "Z"), ("X", "Y"), ("X", "Z"), ("Y", "Z")]
CMP_NAMES = [f"C{a}{b}" for a in LABELS for b in LABELS if a != b]   # 12 个比较器
P_NAMES = [f"P{a}{b}" for a in LABELS for b in LABELS if a != b]     # 12 个分支一级 AND
Q_NAMES = [f"Q{a}{b}" for a in LABELS for b in LABELS if a != b]     # 12 个分支二级 AND
H_NAMES = [f"H{a}" for a in LABELS]                                  # 4 个块内一级 OR
S_NAMES = [f"S{a}" for a in LABELS]                                  # 4 个 second 块（输出）
NAMES_BASE = CMP_NAMES + P_NAMES + Q_NAMES + H_NAMES + S_NAMES    # P45/P68 的 44 节点（前缀逐位不变）
N_NAMES = [f"nC{a}{b}" for a in LABELS for b in LABELS if a != b]  # 12 个电平 NOT（按比较器建，跨分支共享）
NP_NAMES = [f"nP{a}{b}" for a in LABELS for b in LABELS if a != b]  # 12 个深压 NOT（按真 P 建，P→nP −180）
NAMES = NAMES_BASE + N_NAMES + NP_NAMES + ["Z"]                    # 44 + 12 + 12 + 1 = 69 个新读出节点
N_NEED = len(NAMES)

POS_SET = [4, 8, 12, 16]                      # index 全 ≥3（稳态节点，避开启动过渡段）
GROUPS = [dict(idx=i, pos=dict(zip(LABELS, p)))
          for i, p in enumerate(permutations(POS_SET, 4), 1)]        # 24 组


# ────────────────────────────────────────────────────────── 日志 / IO（只走 stdout）
def log(msg=""):
    print(msg, flush=True)


def hr(ch="=", n=104):
    log(ch * n)


def onoff(x):
    return "ON " if x else "OFF"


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


def run_case(fb, stim_nodes, watch, vw_names, vw_ids, seed=11):
    """跑 STEPS 步。噪声档必须在调用前设 fb.noise_amp/noise_hz；reset(seed) 固定噪声流
    （P71：seed 为唯一实验变量，四 seed ∈ {11,22,33,44}）。
    vmax 在 step() 之后取（放电节点已被归零）⇒ 记录的是「末窗静默峰值」。"""
    fb.gain = float(GAIN)
    fb.reset(seed=int(seed))
    stim = np.asarray(stim_nodes, dtype=np.int64) if stim_nodes else None
    watch = list(watch)
    wset = set(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    per_step = []
    total = 0
    vb = fb.v
    vw = np.asarray(vw_ids, dtype=np.int64)
    vmax = np.full(len(vw), -1e9, dtype=np.float64)
    t0 = time.time()
    for t in range(STEPS):
        if stim is not None and t < STIM_STEPS:
            fb.stimulate(stim, DRIVE)
        fired = np.asarray(fb.step()).ravel()
        total += int(fired.size)
        if t >= LATE_T:
            np.maximum(vmax, np.asarray(vb.ravel()[vw], dtype=np.float64), out=vmax)
        if fired.size:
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
    v_end = {n: float(np.asarray(vb[n]).ravel()[0]) for n in watch}
    return dict(total=total, counts=counts, first=first, times=times, per_step=per_step,
                v=v_end, vmax={nm: float(vmax[i]) for i, nm in enumerate(vw_names)},
                secs=time.time() - t0)


# ────────────────────────────────────────────────────────── 语义推演（P45 原样）
def block_others(a):
    """a 之外的三个对手（按字母序）。"""
    return [b for b in LABELS if b != a]


def branch_pair(a, b):
    """分支「a 输给 b」的两个胜文字标签 (c, d)（按字母序）。"""
    beats = [x for x in block_others(a) if x != b]
    return beats[0], beats[1]


def branch_nodes(a, b):
    """分支 (a 输给 b) 的两级 AND 节点名。"""
    return f"P{a}{b}", f"Q{a}{b}"


def expect_row(g):
    """由语义（pos(a)>pos(b) ⇒ 更大）逐组算出期望；不读任何实测。"""
    pos = g["pos"]
    cmp_exp = {f"C{a}{b}": pos[a] > pos[b] for a in LABELS for b in LABELS if a != b}
    p_exp, q_exp, h_exp, s_exp = {}, {}, {}, {}
    for a in LABELS:
        others = block_others(a)
        for b in others:
            c, d = branch_pair(a, b)
            pn, qn = branch_nodes(a, b)
            p_exp[pn] = cmp_exp[f"C{b}{a}"] and cmp_exp[f"C{a}{c}"]
            q_exp[qn] = p_exp[pn] and cmp_exp[f"C{a}{d}"]      # 三文字全真 = 该分支成立
        h_exp[f"H{a}"] = q_exp[f"Q{a}{others[0]}"] or q_exp[f"Q{a}{others[1]}"]
        s_exp[f"S{a}"] = h_exp[f"H{a}"] or q_exp[f"Q{a}{others[2]}"]
    order = sorted(LABELS, key=lambda a: -pos[a])              # 位置降序：最大、第二大…
    truth = order[1]
    n_on = sum(1 for a in LABELS if s_exp[f"S{a}"])
    consistent = (n_on == 1) and s_exp[f"S{truth}"]
    return dict(cmp=cmp_exp, P=p_exp, Q=q_exp, H=h_exp, S=s_exp,
                truth=truth, n_on=n_on, consistent=consistent)


def p45_node_map():
    """从 results/p45_second.log 抽出 P45 的 44 节点表（用于 amp=0 失败时逐边对比）。"""
    p45log = os.path.join(ROOT, "results", "p45_second.log")
    if not os.path.isfile(p45log):
        return None
    m = {}
    with open(p45log, "r", encoding="utf-8") as fh:
        for line in fh:
            mm = re.search(r"⇒\s+([A-Za-z0-9]+)\s+=\s+#(\d+)", line)
            if mm:
                m[mm.group(1)] = int(mm.group(2))
    return m or None


# ────────────────────────────────────────────────────────── 主流程
def main():
    os.makedirs(os.path.dirname(os.path.join(ROOT, "results", "p71_stdout.txt")),
                exist_ok=True)

    hr("═")
    log("P71  rank-2 全硬化跨 seed 检验：P70 接线原样（69 节点/198 边）× seed ∈ {11,22,33,44} "
        "× amp=0.1 核心档 × 24 排列 + 每 seed 空白 amp=0/0.1（amp=0.05 省；0.1 最严）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("唯一变量 = fb.reset(seed) 噪声流；接线/权重/参数与 p70_r2veto2.py 逐字节同构；"
        "seed=11 复现 P70 0.1 档 24/24 作一致性校验；[D7] 跨 seed 预测先行")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-r2seed（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DR2V):
        for _ in range(5):
            try:
                shutil.rmtree(DR2V)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-r2seed")
    os.makedirs(DR2V, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DR2V, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DR2V, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DR2V, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DR2V)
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

    # ─────────────────────────────── [B] 选读出节点（P45 判据原样：类型白名单顺延，需 69 个）
    log(f"\n[B] 选 {N_NEED} 个读出节点（与 E/I 无原生边；无自接边；两两无原生边；max|w_out|<0.130）")
    log(f"    选法说明：{N_NEED} 节点 > KCab 池两两无原生边上限（≈22）⇒ 判据一条不改，")
    log("    类型按白名单顺序尝试（KCab → T2a → T5a → T3 → pDm8），取第一个凑齐的类型；")
    log("    前 44 个与 P68/P45 同池同序 ⇒ 贪心前缀逐位相同（节点表可与 P45 对比）")
    with np.load(os.path.join(DR2V, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    wmax_out = {}

    picked = None
    cell_used = None
    how = ""
    for ct in CELL_PRIORITY:
        members = np.flatnonzero(cell_type == ct)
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
        safe = []
        for c in cand:
            s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
            mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
            if mx < 0.130:
                wmax_out[c] = mx
                safe.append(c)
        safe.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
        log(f"    类型 {ct}：{len(members):,} 个；剔除有原生边/自接 {n_clash:,} 个；"
            f"合格 {len(cand):,} 个；其中 max|w_out|<0.130 的 {len(safe):,} 个")
        if len(safe) < N_NEED:
            log(f"      ⇒ 合格池 {len(safe)} < {N_NEED}，换下一类型")
            continue
        idx = np.asarray(safe, dtype=np.int64)
        sub = W0[idx][:, idx]
        sub.eliminate_zeros()
        conf = [set() for _ in safe]
        rows_nz, cols_nz = sub.nonzero()
        for i_nz, j_nz in zip(rows_nz, cols_nz):
            i, j = int(i_nz), int(j_nz)
            if i != j:
                conf[i].add(j)
                conf[j].add(i)
        del sub

        def greedy(order, conf=conf):
            ch, forb = [], set()
            for i in order:
                if i in forb:
                    continue
                ch.append(i)
                forb |= conf[i]
            return ch

        order0 = list(range(len(safe)))                     # P37 选法：按 (out_deg, in_deg, id)
        best = greedy(order0)
        how = "确定性贪心（P37 选法）"
        rng = np.random.default_rng(7)
        for k in range(500):                                # 不足才随机重启（选法不变，只换遍历序）
            if len(best) >= N_NEED:
                break
            o = list(range(len(safe)))
            rng.shuffle(o)
            g2 = greedy(o)
            if len(g2) > len(best):
                best = g2
                how = f"随机重启第 {k + 1} 次（选法不变）"
        log(f"      贪心两两无原生边最多 {len(best)} / 需 {N_NEED}"
            + ("  ⇒ 凑齐" if len(best) >= N_NEED else "  ⇒ 不足，换下一类型"))
        if len(best) >= N_NEED:
            picked = [safe[i] for i in best[:N_NEED]]
            cell_used = ct
            break

    if picked is None:
        log(f"    ✗ 白名单内所有类型都凑不齐 {N_NEED} 个两两无原生边节点 —— 无法组成完整网络，终止")
        return False
    NODE = {nm: int(v) for nm, v in zip(NAMES, picked)}
    log(f"    凑齐方式：{how}；使用类型 {cell_used}")
    for nm in NAMES:
        c = NODE[nm]
        log(f"    ⇒ {nm:<6s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}（单步注入 {GAIN * wmax_out.get(c, 0.0):.6f}）")
    pair_free = all((edge_val(W0, NODE[NAMES[i]], NODE[NAMES[j]]) is None
                     and edge_val(W0, NODE[NAMES[j]], NODE[NAMES[i]]) is None)
                    for i in range(N_NEED) for j in range(i + 1, N_NEED))
    log(f"    {N_NEED} 节点两两无原生边：{'✓' if pair_free else '✗'}")

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DR2V, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank0 = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步（噪声 0）：全脑放电 {blank0:,}  "
        f"{'✓ 基线静默' if blank0 == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[NODE["SW"]]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[SW] {v_meas:.6f}")
    del fb
    gc.collect()

    d = decay
    K = GAIN / (1 - decay)

    def vss(W):
        return v_rest + K * W

    w_single = (1 - decay - tonic) / GAIN

    def n_fire(w_sum):
        ss = vss(w_sum)
        if ss <= 1.0:
            return None
        return int(np.ceil(np.log(1 - 1.0 / ss) / np.log(d) - 1e-9))

    # ─────────────────────────────── [D] 预期与解析（先写日志，再跑）
    log("\n" + "═" * 104)
    log("[D] 预期与解析（写在任何一次仿真之前；n 占空 + nP 恢复拍数 + Q 否决深度 + 双输入确认，全部解析先行）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest={v_rest:.6f}   K=gain/(1-decay)={K:.6f}   单路跨阈 W > {w_single:.6f}")
    log("    结构：P68 原样 12 比较器 + 12 P + 12 Q + 4 H + 4 S（44 节点/100 边）")
    log(f"          + P 层否决（P69 原样）：12 个 nC（电平 NOT）+ 常驱动 Z（E0→Z {W_Z_SET:+g}/Z→Z {W_Z_SELF:+g}）")
    log(f"          + Q 层否决（本版新增）：12 个 nP（深压去抖 NOT：Z→nP {W_NOT_Z:+g} / P→nP {W_NOT_P:+g}）")
    log(f"          = {N_NEED} 节点 / {N_EDGES} 边（+{N_EDGES - 100}：Z 2 + NOT 驱动 48 + 否决 48）")
    log("    噪声：v += (rng.random(n) < noise_hz*dt) * noise_amp（dt=0.020，update 后、判阈前）")
    log("          单次事件恰加 +amp；noise_hz=1.2 ⇒ p=0.024/拍/神经元；reset(seed) 固定噪声流 ⇒")
    log(f"          四 seed ∈ {SEEDS} 各自独立噪声流（唯一实验变量）；amp=0 档 hz=0（无事件，与 seed 无关）")
    log("")
    log("    ── [D1] n 节点占空论证（比较器 duty-100；n = 电平 NOT）")
    n_on_const = tonic + GAIN * (W_NOT_Z + W_NOT_C)               # 比较器 ON：Z +3.0 与 C −3.2 并存
    n_on_ss = n_on_const / (1 - d)
    n_off_ss = (tonic + GAIN * W_NOT_Z) / (1 - d)                # 比较器 OFF：只剩 Z +3.0
    n_on_max = (n_on_const + 0.10) / (1 - d)                     # 满打 +0.1 渐近（最坏噪声）
    log(f"        比较器 ON（duty-100 每拍放电）：常数项 = {tonic}+{GAIN:g}×({W_NOT_Z:g}+({W_NOT_C:g})) "
        f"= {n_on_const:.6f}  ⇒  v_ss = {n_on_ss:.6f} < 1 ⇒ n 静默（n=0）")
    log(f"        满打噪声渐近（每拍都 +amp，上界）：(const+amp)/(1-decay)："
        f"0.05 → {(n_on_const + 0.05) / (1 - d):.6f}、0.1 → {n_on_max:.6f} 均 < 1")
    log("        ⇒ n=0 在任何 amp≤0.1 下结构保证（连发也打不穿）：双 ON 时否决边贡献恰为 0，不伤真块")
    log(f"        比较器 OFF（静默）：只剩 Z +{W_NOT_Z:g} ⇒ v_ss = {n_off_ss:.6f} > 1 ⇒ 每拍放电（n=1，duty-100）")
    log("")
    log("    ── [D2] 恢复拍数 k（P66 教训：h 需 ≥ 源周期；duty-100 源无周期，按静默恢复算）")
    k_rec = None
    v_probe = n_on_ss
    while v_probe < 1.0 and (k_rec is None or k_rec < 10):
        v_probe = v_probe * d + (tonic + GAIN * W_NOT_Z)          # 源 OFF 后：C 的 −3.2 消失
        k_rec = 1 if k_rec is None else k_rec + 1
    log(f"        深压稳态 {n_on_ss:.6f} 遇源 OFF：下一拍 {n_on_ss * d + tonic + GAIN * W_NOT_Z:.6f} ≥ 1 "
        f"⇒ k = {k_rec} 拍（从任意 v∈[0,{n_on_ss:.6f}] 出发均 ≤1 拍）")
    log(f"        k={k_rec} < 9（单腿假 P 首发后 9 拍补发窗，见 [D4]）⇒ 否决缺口 {k_rec} 拍内")
    log("        单发 0.9428+0.05=0.9928<1 打不穿 ⇒ 不误伤（源 OFF 的静默期 ~300 拍 ≫ k）")
    log("        方向二（n 滞后误伤真块）：真块双 ON 时 n 恒 0（[D1] 结构保证），无滞后问题；")
    log("        比较器在 t≈16 前完成置/复位，k=1 ⇒ 否决在 t≈17 稳定建立，晚窗 t≥220 判定不受暂态影响")
    log("")
    log("    ── [D2b] nP 恢复拍数（稀疏源深压去抖：Z→nP +3.0 / 真 P→nP −180；P66 h≥源周期 口径）")
    press_np = GAIN * W_NOT_P                                  # −54.0：每发 P 脉冲压 nP 的电位量
    v_np_off = vss(W_NOT_Z)                                    # P OFF：nP 只有 Z 驱动 ⇒ 每拍放电
    k_np = None
    v_np = v_np_off + press_np                                 # 最坏口径：从满电平被压（P OFF 常放电态）
    while v_np < 1.0 and (k_np is None or k_np < 40):
        v_np = v_np * d + (tonic + GAIN * W_NOT_Z)             # 源 OFF：只有 Z +3.0
        k_np = 1 if k_np is None else k_np + 1
    k_p_period = n_fire(2 * W_AND)                             # 真 P 实测周期（P69 [D] 实测：12 拍）
    log(f"        P ON 每发脉冲：P→nP {W_NOT_P:g} ⇒ 电位 {press_np:+g}；从满电平 {v_np_off:.6f} "
        f"被压到 {v_np_off + press_np:.6f}")
    log(f"        恢复：从 trough 逐拍 v ← v×decay + 1.04 递推 ⇒ v_t = {v_np_off:.6f} − "
        f"{abs(press_np):g}×decay^t ≥ 1 ⇔ t ≥ "
        f"{np.log((v_np_off - 1.0) / abs(press_np)) / np.log(d):.3f} ⇒ k = {k_np} 拍")
    log(f"        ⚠ P66 口径：k={k_np} ≥ 实测周期 {k_p_period}+0.5 = {k_p_period + 0.5:g} "
        f"{'✓' if k_np >= k_p_period + 0.5 else '✗'} ⇒ P ON 的 {k_p_period} 拍间隙内 nP 恒 0（不误伤真 Q）")
    v_orb = v_np_off
    orb_max = []
    for _cyc in range(3):
        v_orb = v_orb + press_np
        mx = -1e9
        for _ in range(int(k_p_period)):
            v_orb = v_orb * d + (tonic + GAIN * W_NOT_Z)
            mx = max(mx, v_orb)
        orb_max.append(mx)
    log("        P ON 轨道（3 周期：每周期首拍前压、其后逐拍恢复，间隙内峰值）：" + " / ".join(
        f"{m:.6f}" for m in orb_max) + " 均 < 1 ⇒ nP ≡ 0"
        f"（首周期最坏 {orb_max[0]:.6f}，因首拍从满电平被压；第 2 周期起收敛 trough≈0.35）")
    log(f"        P OFF 后 {k_np} 拍内为否决缺口：假 P 自 t≈17 起被 nC 压死不再放电 ⇒ "
        f"nP 自 t≈{17 + k_np} 满占空，晚窗 t≥{LATE_T} 无缺口")
    log("        噪声方向（nP 误发 = 1 拍压真 Q，只延迟不假 OFF）：P 只会因噪声提前发（间隙 ≤12 拍）；")
    log("        轨道 trough≈0.35 在缺口内需 ≥6 连发才越阈（0.024^6≈2e-10，结构不可能）；")
    log("        首周期（t<30）从满电平口径需缺口末 3 连发 p≈0.024³×~10 ≈1e-4/nP/全程，")
    log("        即使发生也只把真 Q 延迟 1 拍（Q 末窗 100 拍仍 ≥1 发）⇒ 不产生假 OFF")
    log("")
    log("    ── [D3] 否决深度（单腿假 P 峰值 ≤0.91 反推；P66 W_VETO 口径）")
    v_veto = vss(W_AND + W_VETO)
    v_veto_pk05 = v_veto + 0.05 * (1 + d)                        # 稳态出发、0.05 双连发上界
    w_min = (0.91 - 0.05 * (1 + d) - v_rest) / K - W_AND         # 反推最浅否决（峰值恰 0.91）
    v_veto_max05 = (tonic + GAIN * (W_AND + W_VETO) + 0.05) / (1 - d)   # 满打 +0.05 渐近
    v_veto_max10 = (tonic + GAIN * (W_AND + W_VETO) + 0.10) / (1 - d)   # 满打 +0.1 渐近
    log(f"        单腿 + 否决 ΣW = {W_AND:g}+({W_VETO:g}) = {W_AND + W_VETO:g} ⇒ "
        f"v_ss = {v_veto:.6f}（v 不夹零口径；若夹零则恒 0）")
    log(f"        0.05 双连发上界 = v_ss+0.05×(1+decay) = {v_veto_pk05:.6f} ≤ 0.91 ✓（余量 {1 - v_veto_pk05:.6f}）")
    log(f"        反推最浅否决：v_ss+0.05×(1+d) ≤ 0.91 ⇒ W_VETO ≤ {w_min:.6f}；"
        f"取 {W_VETO:g}（P66 已验证口径，深度为最浅值的 {abs(W_VETO / w_min):.1f}×）")
    log(f"        满打渐近：0.05 → {v_veto_max05:.6f}、0.1 → {v_veto_max10:.6f} 均 < 1")
    log("        ⇒ 被否决的 P（任一腿 OFF ⇒ 对应 n=1）在 amp≤0.1 任何噪声序列下结构不放电")
    log("")
    log("    ── [D3b] Q 层否决深度（两腿各自源 OFF ⇒ n=1 常驱动 W_VETO=−1.00；与 P 同深度口径）")
    e_coef = GAIN * d ** 12 / (1 - d ** 13)
    v_peak_sparse = v_rest + (GAIN + d * e_coef) * W_SPARSE      # 无否决的稀疏单路峰值（P69 同式）
    v_q_sparse_veto = v_peak_sparse + K * W_VETO                 # 稀疏单路 + nC 常驱动压 K×(−1.00)
    v_q_cont_veto = vss(W_AND + W_VETO)                          # 连续单腿 + nP 常驱动压（= P 单腿同式）
    v_q_sparse_pk05 = v_q_sparse_veto + 0.05 * (1 + d)
    v_q_cont_pk05 = v_q_cont_veto + 0.05 * (1 + d)
    v_q_sparse_max10 = (tonic + GAIN * (W_SPARSE + W_VETO) + 0.10) / (1 - d)
    v_q_cont_max10 = (tonic + GAIN * (W_AND + W_VETO) + 0.10) / (1 - d)
    log(f"        稀疏单路（P ON 跑、C OFF ⇒ nC=1 常驱动）峰值 = {v_peak_sparse:.6f} + K×({W_VETO:g}) = "
        f"{v_q_sparse_veto:.6f}  余量 {1 - v_q_sparse_veto:.6f}")
    log(f"            0.05 双连发上界 {v_q_sparse_pk05:.6f} ≤ 0.91 ✓（余量 {1 - v_q_sparse_pk05:.6f}）；"
        f"0.1 满打渐近 {v_q_sparse_max10:.6f} < 1（全事件也不可能）")
    log(f"        连续单腿（C ON 跑、P OFF ⇒ nP=1 常驱动）ΣW = {W_AND:g}+({W_VETO:g}) ⇒ v_ss = "
        f"{v_q_cont_veto:.6f}  余量 {1 - v_q_cont_veto:.6f}")
    log(f"            0.05 双连发上界 {v_q_cont_pk05:.6f} ≤ 0.91 ✓（余量 {1 - v_q_cont_pk05:.6f}）；"
        f"0.1 满打渐近 {v_q_cont_max10:.6f} < 1")
    log(f"        ⇒ 两腿单路在 amp≤0.1 任何噪声序列下结构不放电（判据5 目标余量 ≥0.09，实测最紧 "
        f"{min(1 - v_q_sparse_pk05, 1 - v_q_cont_pk05):.6f} ≥ 1.0 理想档）")
    log(f"            e = gain*decay^12/(1-decay^13) = {e_coef:.6f}（周期12 轨道，峰值式用）")
    log("")
    log("    ── [D4] 残余靶与概率口径（P69 压 P + P70 压 Q；无否决口径留作对照）")
    log("        P 单腿靶 192 个（直通 96）⇒ P69 −1.00 压死（含 0.05 双连发、0.1 单发）；"
        "Q 稀疏单路 24 ⇒ 本版 nC 压死；Q 连续单腿 120 ⇒ 本版 nP 压死（[D3b]）")
    log("        无否决口径（P69 [D4] 原样，留作对照）：单腿单发至 0.942797+0.05=0.992797 后，")
    log("        （无否决口径下 Q 单腿在 0.05 单发/pair、0.1 单发即翻 —— 本版两腿均被压死，仅留档）")
    log("        ⚠ 口径修正（P68 [E] 用「严格 2 连发」0.055 低估；P69 已按 pair 窗 0.379 校准）：")
    log("          9 拍内任一拍补发即翻（v(Δ)=v0+0.05·d^Δ，补发越阈 ⇔ 0.05·d^Δ ≥ 0.007203 ⇔ Δ≤9）")
    pair_dmax = int(np.floor(np.log((1.0 - vss(W_AND) - 0.05) / 0.05) / np.log(d) + 1e-9))
    pair_q = 0.024
    pair_p05 = 1 - (1 - pair_q * (1 - (1 - pair_q) ** pair_dmax)) ** (STEPS - LATE_T)
    log(f"          p_pair(0.05) = 1−(1−0.024×(1−0.976^{pair_dmax}))^{STEPS - LATE_T} = {pair_p05:.4f}/靶"
        f"（首发窗 9 拍 ⇒ Δ≤{pair_dmax}）—— 本版 Q 已否决，此值仅作 [E] 对照")
    log("        校准：P68 实测 0.05 档 24/24 组根 P —— 8 靶/组 ×0.379 ⇒ 1−0.621^8 = 98%/组 ✓；")
    log("              「严格 2 连发 0.055」只能预测 36%/组（[E] 当时预测 12/24，实测 24/24）⇒ 取 0.379")
    log("")
    log("    预期1（回归）：amp=0 ⇒ 24/24 + one-hot 24/24（双 ON 时 nP≡0 [D2b]、nC≡0 [D1] 结构保证不伤真块）。")
    log("        若不成立，先查接线（[G2] 含真块 nC/nP 占空与 P/Q 末窗打印），不继续跑噪声档。")
    log("")
    log("    预期2（跨 seed 矩阵，逐组精确预测见 [E]；[D7] 详述 seed 敏感量）：")
    log("        amp=0    ⇒ 24/24 + one-hot 24/24（回归；seed 无关 hz=0；双 ON 时 nP=nC≡0 结构保证）")
    log("        amp=0.1 × 四 seed ⇒ 每 seed 预计 24/24 + one-hot 24/24（P67 argmax 跨 seed 先例：")
    log("                    四 seed 全 24/24、低余量项 4/4 归因运气、0 结构）；")
    log("                    seed=11 = P70 同流 ⇒ 预期与 P70 0.1 档逐组一致（24/24）；")
    log("                    残余路径 = H/S/比较器晚窗 3 连发（p≈1.4e-5/拍位，纯运气逐 seed 独立抽样）")
    log("                    ⇒ 判据3：四 seed 全部 ≥22/24 且 one-hot 破坏 ≤2")
    log("        折损项（如实计）：真值块分支上的假 ON 不可见（块本就 ON）⇒ 按 a≠真值 折算")
    log("")
    log("    预期3（各层假块静默峰值，解析 —— P/Q 均被否决，只余 H/S/比较器的噪声连发）：")
    log(f"        P 单腿 + 否决（{W_AND:g}+{W_VETO:g} 单路）   v_ss={v_veto:.6f}  "
        f"余量 {1 - v_veto:.6f} → 0.05/0.1 永不（[D3] 满打渐近 {v_veto_max05:.3f}/{v_veto_max10:.3f}）")
    log(f"        P 双腿 ON（真块，nP=nC=0 不干预）  v_ss({2 * W_AND:g})={vss(2 * W_AND):.6f} "
        f"周期 {n_fire(2 * W_AND)} 拍  ← 回归关键")
    log(f"        Q 稀疏单路 + nC 否决（真 P 跑、C OFF）  无否决峰值={v_peak_sparse:.6f} → 否决后 "
        f"{v_q_sparse_veto:.6f}  余量 {1 - v_q_sparse_veto:.6f} → 0.05/0.1 永不（[D3b]）")
    log(f"        Q 连续单腿 + nP 否决（C 跑、P OFF）  无否决 v_ss={vss(W_AND):.6f} → 否决后 "
        f"{v_q_cont_veto:.6f}  余量 {1 - v_q_cont_veto:.6f} → 0.05/0.1 永不（[D3b]）")
    log(f"        H / S 无输入 / 比较器 OFF：v_rest={v_rest:.6f}  余量 {1 - v_rest:.6f} "
        "→ 0.05 需 9 连发（结构 0）/ 0.1 晚窗需 3 连发（末两拍相邻）")
    log(f"        正常 ON：Q 双腿（0.56+0.103）由真 P 周期脉冲驱动、nP=nC=0 无否决；比较器自持 "
        f"v_ss({W_SELF:g})={vss(W_SELF):.2f} ⇒ duty≡1")
    log("")
    log("    ── [D5] 双输入活跃确认（真块不被误伤 —— 回归的结构前提）")
    log(f"        真块 Q 双腿 ON：稀疏源 P ON ⇒ nP ≡ 0（[D2b] 轨道峰值 {orb_max[0]:.3f}<1，k={k_np}>周期 {k_p_period}）；")
    log(f"        连续源 C ON ⇒ nC ≡ 0（[D1] 满打渐近：0.05→0.717、0.1→{(tonic + GAIN * (W_NOT_Z + W_NOT_C) + 0.10) / (1 - d):.3f} 均 <1）")
    log("        ⇒ 两条 Q 否决边贡献恰为 0，真 Q 只收 0.56+0.103 驱动（与 P69/P68 完全一致）")
    log("        真块 P 双腿 ON：nC ≡ 0（P69 [D1] 已验证）⇒ P 否决不干预（P69 原样）")
    log("        残余风险（量化，不产生假 OFF）：nP 在 P ON 期间误发需缺口内 ≥6 连发（0.024⁶≈2e-10）")
    log("          或首周期末 3 连发（~1e-4/nP/全程）⇒ 即发也仅延迟真 Q 1 拍，末窗 100 拍仍 ≥1 发")
    log("")

    def n_cons_plain(amp, v0):
        """无输入节点（比较器 OFF / H / S 静默）连续 n 次 +amp 后首次 v≥1。"""
        v, n = v0, 0
        while v < 1.0 and n < 400:
            v = v * d + tonic + amp
            n += 1
        return n if v >= 1.0 else None

    def n_cons_input(W, amp):
        """有连续输入节点（稳态 v_ss(W)）连续 n 次 +amp 后首次 v≥1。
        每步常数 = tonic + gain*W（= v_ss*(1-decay)）；v_ss + amp 首发即跨阈的判定与此一致。"""
        v, n = vss(W), 0
        base = tonic + GAIN * W
        while v < 1.0 and n < 400:
            v = v * d + base + amp
            n += 1
        return n if v >= 1.0 else None

    p_ev = 0.024
    late_p = 1 - (1 - p_ev) ** (STEPS - LATE_T)
    sparse_p = 1 - (1 - p_ev / 12) ** (STEPS - LATE_T)          # Q 稀疏单路峰拍（0.05）
    sparse_p10 = 1 - (1 - 2 * p_ev / 12) ** (STEPS - LATE_T)    # 0.1：峰拍 + 峰后 1 拍两窗

    def run_cross(amp, max_n=12):
        """从 v_rest 出发、事件步全相邻（最紧口径）首次越阈所需连发数；None = 结构不可达。"""
        v = v_rest
        for n in range(1, max_n + 1):
            v = v * d + tonic + amp
            if v >= 1.0:
                return n
        return None

    n05, n10 = run_cross(0.05), run_cross(0.10)                # H/S/比较器：0.05 → 9、0.1 → 3
    log("    连发/命中判据（决定性：n=1 ⇒ 一次事件即翻）；p = hz*dt = 1.2*0.020 = 0.024/拍/神经元")
    log(f"      {'子层':<44s}{'余量':>10s}" + "".join(f"{f'amp={a:g}':>26s}" for a, _, _ in NOISE[1:]))
    rows = [
        ("P 单腿 + nC 否决（0.103−1.00）", 1 - v_veto, "veto", W_AND + W_VETO),
        ("Q 连续单腿 + nP 否决（0.103−1.00）", 1 - v_q_cont_veto, "veto", W_AND + W_VETO),
        ("Q 稀疏单路 + nC 否决（0.56−1.00 峰值）", 1 - v_q_sparse_veto, "veto", W_SPARSE + W_VETO),
        ("H / S / 比较器 OFF（连发路径）", 1 - v_rest, "plain", None),
    ]
    for nm, margin, kind, w_v in rows:
        cells = []
        for amp, _, _ in NOISE[1:]:
            if kind == "veto":
                n = n_cons_input(w_v, amp)
                cells.append("永不（满打渐近<1）".rjust(26) if not n
                             else f"{n} 发 (p={p_ev ** n:.1e})".rjust(26))
            else:
                n = n_cons_plain(amp, v_rest)
                cells.append((f"{n} 连发 (p={p_ev ** n:.1e})" if n else "永不").rjust(26))
        log(f"      {nm:<44s}{margin:>10.6f}" + "".join(cells))
    log("")
    two_p_old = 1 - (1 - p_ev ** 2) ** (STEPS - LATE_T - 1)
    log(f"    晚窗（t≥{LATE_T}，{STEPS - LATE_T} 拍）单靶命中率（本版：P/Q 全否决，只余连发路径）：")
    log(f"        P 单腿 pair 窗 @0.05 p = {pair_p05:.4f}/靶（P69 已压死，留作对照；"
        f"P68 旧口径「严格 2 连发」= {two_p_old:.4f}）")
    log(f"        Q 连续单腿 pair 窗 @0.05 p = {pair_p05:.4f}/靶、单发 @0.1 = {late_p:.4f}（本版 nP 压死）")
    log(f"        Q 稀疏单路峰拍 @0.05 p = {sparse_p:.4f}/靶、@0.1 双窗 = {sparse_p10:.4f}（本版 nC 压死）")
    log(f"        H/S/比较器 OFF 连发：@0.05 需 {n05} 连发 p≈{p_ev ** n05:.1e}/靶（结构 0）；"
        f"@0.1 需 {n10} 连发（末两拍相邻）p≈{(STEPS - LATE_T) * p_ev ** n10:.1e}/靶·晚窗")
    log(f"            （比较器锁存不可恢复；E 链重触发可级联 ⇒ 空白 0.1 偶发污染，多记不判死）")
    log("")
    log("    预期4（首翻层，跨 seed）：P 层（[D3]）与 Q 层（[D3b]）均被否决结构性压死 ⇒ 四 seed 预计无首翻层；")
    log("        若某 seed 中 H/S 晚窗 3 连发 ⇒ 该 seed 首翻层 = H/S（纯运气，逐 seed 独立）——")
    log("        对比 P69 同两档根 Q 23/24、24/24，P68 根 P 24/24，P70 seed=11 三档全对 ⇒ 首翻层 P→Q→H/S 再后移。")
    log("    预期5（失效方向单向）：噪声只加不减 ⇒ ON 块打不灭，只会假 ON（one-hot 被撑破）；")
    log("        否决只压不点 ⇒ 不引入新假 ON；唯一假 OFF 路径 = 比较器被 E 链重触发复位（0.1 罕见，P69 实测 0 次）。")
    log(f"    预期6（空白，逐 seed）：amp=0 ⇒ 全 0（四 seed 全同，hz=0 与 seed 无关）；")
    log("        amp=0.1 ⇒ 全脑噪声点火 ~1.9k（P39/P50 口径），判定层偶发"
        f"（3 连发 {(STEPS - 2) * p_ev ** 3:.1e}/节点 ×{N_NEED} ≈ "
        f"{(1 - (1 - (STEPS - 2) * p_ev ** 3) ** N_NEED) * 100:.0f}% 概率至少一点）")
    log("        —— 多记不判死（参考 P67 s33 事件）；每 seed 空白独立记录、不进准确率统计。")
    log("")
    log("    ── [D7] 跨 seed 预测（P71 核心；写在任何一次仿真之前）")
    log("        结构量与 seed 无关：nC/nP 占空、k=13 恢复窗、Q 否决余量（1.70/1.71）、双输入确认")
    log("        —— 接线/权重逐字节同 P70 ⇒ 四 seed 的 [D1]–[D5] 解析全部原样成立。")
    log("        预测1（一致性）：seed=11 amp=0.1 ⇒ 24/24 + one-hot 24/24（P70 同流复现）")
    log("        预测2（核心）：四 seed amp=0.1 全部 ≥22/24 且 one-hot 破坏 ≤2；点预测 24/24 ×4")
    log("            （P67 argmax 跨 seed 先例：四 seed 全 24/24；P66/P64 跨 seed 亦无结构掉档）")
    log("        预测3（余量）：四 seed nP/Q 假块峰值余量最小 ≥0.09（解析 1.61+，seed 只改噪声采样）")
    log("        seed 敏感量（哪些量可能随 seed 变）：")
    log("          a) nP 恢复窗 vs P 周期的相位关系：k=13 与实测周期 12 仅差 1 拍（窄缝，同 P66 h=13）；")
    log("             噪声可使 P 提前/推迟放电改变实际相位 —— 若某 seed 下 nP 在 P ON 间隙内被连发推 ≥1，")
    log("             则压真 Q ⇒ 假 OFF（结构信号：该组 nP 末窗 >0 + 真 Q 末窗 0）。[D2b] 口径概率 ~1e-4/nP。")
    log("          b) 晚窗 3 连发 p≈1.4e-5/拍位是否命中：纯运气，逐 seed 独立抽样；")
    log("             四 seed × 24 组 × ~9 假节点 × 100 拍 ⇒ 期望命中次数 ~0.6/四seed（泊松），")
    log("             中 0–2 组属预期；判据3 ≥22/24 容忍。失败特征：H/S/比较器根层、触发拍在 t≥220、")
    log("             n 占空正常（归因=运气：窗末叠噪声）。")
    log("          c) E 链重触发复位比较器（假 OFF）：同噪声同细胞 P69/P70 实测 0；若中 ⇒ 根层 C、")
    log("             E 晚窗 >0（归因=运气/级联，非 nP 窗结构）。")
    log("          d) 空白 0.1 判定层点火：seed 依赖（P70 seed=11 实测 1/69 nPZW；P67 s33 先例）⇒ 多记不判死。")
    log("        归因判据（若某 seed 掉档，不调参）：nP 占空失配（真 P ON 而 nP 末窗 ≠0）= 结构")
    log("            （k=13 窗与该 seed 的 P 相位不匹配）；占空正常 + 晚窗连发 = 运气（窗末叠噪声）。")

    watch_all = E + list(I_LIST) + [NODE[nm] for nm in NAMES]
    vw_ids = [NODE[nm] for nm in NAMES]

    # ─────────────────────────────── [E] 期望表 + 噪声靶（先写，跑之前）
    log("\n" + "═" * 104)
    log("[E] 24 组完整期望表 + 噪声靶（{W,X,Y,Z} 对 {4,8,12,16} 全排列；任何一次运行之前写入）")
    log("═" * 104)
    log("    语义：C_ab ON ⟺ pos(a)>pos(b)（更远=更大）；P{a}{b}=C{b}{a}∧C{a}{c}；")
    log("    Q{a}{b}=P{a}{b}∧C{a}{d}；H{a}=Q{o0}∨Q{o1}；S{a}=H{a}∨Q{o2}；真值 = 位置第二远")
    log("    噪声靶 = 期望 OFF 且余量 <0.06 的节点；本版 P 单腿靶（P69 nC）+ Q 稀疏单路/连续单腿靶"
        "（nC/nP −1.00）全部被否决压死（永不），残余 = H/S/比较器 v_rest 连发（0.1 档）")
    hdr6 = "".join(f"{f'C{a}{b}':>5s}" for a, b in PAIRS6)
    hdrS = "".join(f"{n:>5s}" for n in S_NAMES)
    log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrS} │{'真值':>4s} "
        f"│{'P单路(直通)':>12s}{'Q稀疏':>7s}{'Q连续':>7s}")
    onehot_ok = True
    consist_ok = True
    tot_p_single = tot_p_prop = tot_q_sparse = tot_q_cont = 0
    for g in GROUPS:
        x = expect_row(g)
        g["exp"] = x
        p_single, q_sparse, q_cont = [], [], []
        for a in LABELS:
            others = block_others(a)
            for b in others:
                c, d2 = branch_pair(a, b)
                pn, qn = branch_nodes(a, b)
                i1 = x["cmp"][f"C{b}{a}"]
                i2 = x["cmp"][f"C{a}{c}"]
                if (not x["P"][pn]) and sum((i1, i2)) == 1:
                    prop = x["cmp"][f"C{a}{d2}"]        # 假 P → 配对 C ON ⇒ 直通 Q→H→S
                    p_single.append((pn, prop))
                if not x["Q"][qn]:
                    p_on = x["P"][pn]
                    c_on = x["cmp"][f"C{a}{d2}"]
                    if p_on and not c_on:
                        q_sparse.append(qn)
                    elif c_on and not p_on:
                        q_cont.append(qn)
        g["targets"] = dict(p_single=p_single, q_sparse=q_sparse, q_cont=q_cont)
        # P69 可见性：Q{a}{b} 翻转只在 a≠真值块 时破坏 one-hot（真值块本就 ON）
        g["targets"]["q_sparse_vis"] = [q for q in q_sparse if q[1] != x["truth"]]
        g["targets"]["q_cont_vis"] = [q for q in q_cont if q[1] != x["truth"]]
        n_prop = sum(1 for _, pr in p_single if pr)
        tot_p_single += len(p_single)
        tot_p_prop += n_prop
        tot_q_sparse += len(q_sparse)
        tot_q_cont += len(q_cont)
        p = g["pos"]
        row6 = "".join(f"{onoff(x['cmp'][f'C{a}{b}']):>5s}" for a, b in PAIRS6)
        rowS = "".join(f"{onoff(x['S'][f'S{a}']):>5s}" for a in LABELS)
        n_on = x["n_on"]
        if n_on != 1:
            onehot_ok = False
        if not x["consistent"]:
            consist_ok = False
        log(f"  g{g['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowS} │"
            f"{x['truth']:>4s} │{f'{len(p_single)}({n_prop})':>12s}"
            f"{len(q_sparse):>7d}{len(q_cont):>7d}")
    log(f"\n    期望 one-hot 24/24（second 唯一）：{'✓（结构保证：互异全序恰一个第二大）' if onehot_ok and consist_ok else '✗ 推演异常'}")
    log(f"    噪声靶统计（24 组合计，96 块 × 3 分支 = 288 分支）：")
    log(f"        P 单腿 {tot_p_single} 个（其中配对 C ON、假 P 可直通 Q→H→S 的 {tot_p_prop} 个）"
        "—— P69 nC 否决压死（P 自翻预期 0）")
    log(f"        Q 稀疏单路 {tot_q_sparse} 个（真 P 喂；无否决口径命中 {sparse_p:.2f}/{sparse_p10:.2f}"
        f"）—— 本版 nC −1.00 压死／Q 连续单腿 {tot_q_cont} 个（无否决口径 {pair_p05:.2f}/{late_p:.2f}）"
        "—— 本版 nP −1.00 压死")
    log("    预测组失败率（本版：P+Q 靶全灭 ⇒ 结构性通过；残余 = H/S/比较器 v_rest 连发，逐 seed 独立抽样）：")
    for li, (amp, hz, why) in enumerate(NOISE):
        if amp == 0.0:
            log("        amp=0：0 失败（回归档；双 ON 时 nP/nC≡0 结构保证不伤真块）")
            continue
        # H/S/比较器假节点从 v_rest 的连发命中（[D6] run_cross 口径）；每组 ~9 个（H 3 + S 3 + 比较器 ~3）
        n_run = n05 if amp == 0.05 else n10
        p_node = 1 - (1 - p_ev ** n_run) ** (STEPS - LATE_T)
        n_false_hsc = 9
        exp_fail = 24 * (1 - (1 - p_node) ** n_false_hsc)
        log(f"        amp={amp:g} × 4 seed：H/S/比较器假节点 {n_false_hsc}/组、每节点 {n_run} 连发晚窗命中 "
            f"{p_node:.2e} ⇒ 独立口径预计失败 ≈ {exp_fail:.2f}/24 组/seed")
        if amp == 0.1:
            log("                下界论证：P70 seed=11 空白 0.1 判定层 1/69（仅 nPZW，多记不判死）+ "
                "比较器同噪声同细胞 P69 实测 0 失守 ⇒ 四 seed 预计各 24/24（[D7] 点预测）")
        log(f"        ⇒ amp={amp:g} 每 seed 预计 second ≈ {24 - exp_fail:.1f}/24"
            + (" —— 判据3：四 seed 全部 ≥22/24 且 one-hot 破坏 ≤2（结构性 24/24 预期，"
               "残余为晚窗 3 连发运气项 [D7]b）" if amp == 0.1 else
               " —— 判据3 要求 ≥22/24：结构性 24/24 预期（全部单腿靶已压死）"))
    log("    判据规模：回归 24+24 ／ 跨 seed amp=0.1 4×24=96 ／ 分层 96 ／ one-hot 96 ／ "
        "空白 4 seed × 2 档 = 8 ／ nnz 50 接线 ／ CSC 50 回读 ／ n 占空自检 24 组")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（P45/P68/P69 已验证值照用不改；Q 否决 = P69 同深度 + P62/P66 深压口径，零新自由参数）")
    log("═" * 104)
    log(f"    L1 比较器 ×12  W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}   P31/P32/P34/P37 已验证")
    log(f"    L2 P 层每路 {W_AND:g}（双连续源）+ 否决 {W_VETO:g}（nC→P ×24，P69 原样）  "
        f"P26/P32/P37 + P66 已验证（单腿+否决 {v_veto:.4f} 永不 / 双腿 n=0 {vss(2 * W_AND):.4f} 周期 {n_fire(2 * W_AND)}）")
    log(f"    L3 Q 层 连续路 {W_AND:g} + 稀疏路 {W_SPARSE:g} + 否决 {W_VETO:g}（nP/nC→Q ×24，本版新增）  "
        f"单腿+否决 {v_q_cont_veto:.4f}/{v_q_sparse_veto:.6f} 永不")
    log(f"    L4/L5 OR 每路 {W_OR:g}（输入均为周期{12} 稀疏源）   P35/P36 已验证（不动）")
    log(f"    否决层  Z 锁存 E0→Z {W_Z_SET:+g}/Z→Z {W_Z_SELF:+g}；Z→nC/nP {W_NOT_Z:+g} ×24；"
        f"C→nC {W_NOT_C:+g} ×12；P→nP {W_NOT_P:+g} ×12；n→P {W_VETO:+g} ×24 + n→Q {W_VETO:+g} ×24   "
        "P66 nC + P62/P66 nP 口径")
    log(f"    噪声      单次事件 +amp（判阈前）；p=0.024/拍/神经元；amp = "
        + " / ".join(f"{a:g}" for a, _, _ in NOISE)
        + f"；seed ∈ {SEEDS}（唯一变量，每 seed 独立噪声流）")
    log(f"    时序      观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数      比较器 12×3=36 + P/Q 12×4=48 + H/S 4×4=16 = 100 + P 层否决 50（P69）"
        f"+ Q 否决 48（Z→nP 12 + P→nP 12 + nP→Q 12 + nC→Q 12）⇒ 每组新增 {N_EDGES} 条（全部为新增对）")
    log(f"    节点      {N_NEED} 个（44 + 12 nC + 12 nP + 1 Z；类型 {cell_used}，选法 {how}）")

    # ─────────────────────────────── 执行器
    def wire_group(g, full_log=False):
        """按组接线 → nnz 自检 → 写盘。返回 spec/meta。"""
        spec = build_spec(g)
        spec, merged = dedupe_spec(spec)
        for pre, post, w, labs in merged:
            log(f"     ⚠ 合并同 (post,pre) 的边：{labs} ⇒ W[{post}, {pre}] 净 {w:+g}")
        if full_log:
            for pre, post, w, lab in spec:
                old = edge_val(W0, pre, post)
                log(f"     接线 {lab:<64s} W[{post}, {pre}] += {w:+g}"
                    f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        else:
            log(f"     接线 {len(spec)} 条（g01 已逐条打印，其余组同构：仅 E 索引按 pos 换位）"
                f"  同 (post,pre) 合并 {len(merged)} 次")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new) and (n_new == N_EDGES)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DR2V, Wn)
        del Wn
        gc.collect()
        return dict(spec=spec, n_new=n_new, nnz_ok=nnz_ok, sz=sz)

    def load_check(spec, tag):
        fb = load_fb(DR2V, tag)
        bad = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            want = (edge_val(W0, pre, post) or 0.0) + w
            if not (isinstance(got, float) and abs(got - want) < 1e-4):
                bad.append((lab, got, want))
        log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad)}")
        return fb, (not bad), bad

    def stim_run(fb, amp, hz, g, x, seed=11):
        """一格：设噪声 → 跑（reset(seed)）→ 记录预测/真值/one-hot/各层失配/末窗/峰值。"""
        fb.noise_amp = float(amp)
        fb.noise_hz = float(hz)
        r = run_case(fb, [E[0]], watch_all, NAMES, vw_ids, seed=seed)
        late = {nm: sum(1 for t in r["times"][NODE[nm]] if t >= LATE_T) for nm in NAMES}
        meas = {nm: late[nm] > 0 for nm in NAMES}
        on_blocks = [a for a in LABELS if meas[f"S{a}"]]
        pred = on_blocks[0] if len(on_blocks) == 1 else None
        one_hot = (len(on_blocks) == 1)
        cmp_bad6 = [f"C{a}{b}" for a, b in PAIRS6
                    if meas[f"C{a}{b}"] != x["cmp"][f"C{a}{b}"]]
        cmp_bad = [k for k in CMP_NAMES if meas[k] != x["cmp"][k]]
        p_bad = [k for k in P_NAMES if meas[k] != x["P"][k]]
        q_bad = [k for k in Q_NAMES if meas[k] != x["Q"][k]]
        h_bad = [k for k in H_NAMES if meas[k] != x["H"][k]]
        s_bad = [k for k in S_NAMES if meas[k] != x["S"][k]]
        ok_pred = (pred == x["truth"])
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][n] for n in NODE.values())
        resid = r["total"] - e_sum - i_sum - n_sum
        e_late = sum(1 for e in E for t in r["times"][e] if t >= LATE_T)
        i_late = sum(1 for i in I_LIST for t in r["times"][i] if t >= LATE_T)
        if cmp_bad:
            root = "C"
        elif p_bad:
            root = "P"
        elif q_bad:
            root = "Q"
        elif h_bad:
            root = "H"
        elif s_bad:
            root = "S"
        else:
            root = None
        rec = dict(amp=amp, hz=hz, late=late, meas=meas, on_blocks=on_blocks, pred=pred,
                   one_hot=one_hot, ok_pred=ok_pred, truth=x["truth"],
                   cmp_bad6=cmp_bad6, cmp_bad=cmp_bad, p_bad=p_bad, q_bad=q_bad,
                   h_bad=h_bad, s_bad=s_bad, root=root, total=r["total"], resid=resid,
                   e_late=e_late, i_late=i_late, vmax=r["vmax"],
                   v_end={nm: r["v"][NODE[nm]] for nm in NAMES},
                   n_late={nm: late[nm] for nm in N_NAMES + NP_NAMES + ["Z"]},
                   secs=r["secs"], per_step=r["per_step"], times=r["times"],
                   counts=r["counts"], first=r["first"], exp=x)
        cstr = "".join("█" if meas[k] else "·" for k in CMP_NAMES)
        log(f"     amp={amp:g} seed={seed}  pred={pred if pred else ('多块' if on_blocks else '全灭'):<4s} "
            f"truth={x['truth']}  {'✓' if ok_pred else '✗'}  "
            f"one-hot {'✓' if one_hot else '✗'}  nON={len(on_blocks)}  "
            f"S末窗 {[late[f'S{a}'] for a in LABELS]}  根层={root or '—'}")
        log(f"            C[{cstr}]  全脑 {r['total']:,}  链外残余 {resid:,}  "
            f"E晚窗 {e_late}  耗时 {r['secs']:.1f}s"
            + (f"  失配 C{cmp_bad} P{p_bad} Q{q_bad} H{h_bad} S{s_bad}"
               if (cmp_bad or p_bad or q_bad or h_bad or s_bad)
               else f"  {N_NEED} 节点全对"))
        return rec

    def blank_run(fb, amp, hz, tag, seed=11):
        """空白格：同接线、不刺激。判定层 = 69 个新节点。"""
        fb.noise_amp = float(amp)
        fb.noise_hz = float(hz)
        r = run_case(fb, [], watch_all, NAMES, vw_ids, seed=seed)
        late = {nm: sum(1 for t in r["times"][NODE[nm]] if t >= LATE_T) for nm in NAMES}
        n_touch = sum(1 for nm in NAMES if late[nm] > 0)
        s_touch = [a for a in LABELS if late[f"S{a}"] > 0]
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][n] for n in NODE.values())
        resid = r["total"] - e_sum - i_sum - n_sum
        b = dict(amp=amp, hz=hz, tag=tag, total=r["total"], late=late, n_touch=n_touch,
                 s_touch=s_touch, duty_all=sum(late.values()), resid=resid,
                 e_sum=e_sum, i_sum=i_sum, n_sum=n_sum, vmax=r["vmax"],
                 secs=r["secs"], counts=r["counts"], times=r["times"],
                 per_step=r["per_step"])
        log(f"     ── 空白 amp={amp:g} seed={seed} hz={hz:g}（{tag}）：全脑 {r['total']:,} 发  "
            f"判定层末窗被点着 {n_touch}/{N_NEED}（合计 {b['duty_all']} 发）  "
            f"S 层 {s_touch if s_touch else '∅'}  链外残余 {resid:,}  耗时 {r['secs']:.1f}s")
        if n_touch:
            log(f"        被点着节点：{[nm for nm in NAMES if late[nm]]}")
            log(f"        判定层末窗峰值 " + " ".join(
                f"{nm}={b_v:.3f}" for nm, b_v in r["vmax"].items() if b_v > 0.9))
        return b

    def build_spec(g):
        """P68 原样 100 条 + P 层否决 50 条（P69 原样）+ Q 否决 48 条（Z→nP 12 + P→nP 12 + nP→Q 12 + nC→Q 12）。"""
        pos = g["pos"]
        spec = []
        for a in LABELS:
            for b in LABELS:
                if a == b:
                    continue
                pa, pb = pos[a], pos[b]
                cn = f"C{a}{b}"
                spec += [
                    (E[pa], NODE[cn], W_SET, f"E{pa}(#{E[pa]}) → {cn} 置位 {W_SET:+g}"),
                    (E[pb], NODE[cn], W_RST, f"E{pb}(#{E[pb]}) → {cn} 复位 {W_RST:+g}"),
                    (NODE[cn], NODE[cn], W_SELF, f"{cn} → 自持（锁存）"),
                ]
        for a in LABELS:
            others = block_others(a)
            for b in others:
                c, d2 = branch_pair(a, b)
                pn, qn = branch_nodes(a, b)
                spec += [
                    (NODE[f"C{b}{a}"], NODE[pn], W_AND,
                     f"C{b}{a} → {pn} {W_AND:g}（分支前两文字，双连续源）"),
                    (NODE[f"C{a}{c}"], NODE[pn], W_AND,
                     f"C{a}{c} → {pn} {W_AND:g}（双连续源）"),
                    (NODE[pn], NODE[qn], W_SPARSE,
                     f"{pn} → {qn} {W_SPARSE:g}（稀疏路，周期12）"),
                    (NODE[f"C{a}{d2}"], NODE[qn], W_AND,
                     f"C{a}{d2} → {qn} {W_AND:g}（连续路）"),
                    # ── P 层否决（P69 原样）：任一腿 OFF ⇒ 对应 n=1 把 P 压回；双 ON ⇒ n=0 不干预
                    (NODE[f"nC{b}{a}"], NODE[pn], W_VETO,
                     f"nC{b}{a} → {pn} {W_VETO:g}（单腿否决：C{b}{a} OFF ⇒ n=1 压回）"),
                    (NODE[f"nC{a}{c}"], NODE[pn], W_VETO,
                     f"nC{a}{c} → {pn} {W_VETO:g}（单腿否决：C{a}{c} OFF ⇒ n=1 压回）"),
                    # ── Q 层否决（本版新增）：稀疏腿源 P OFF ⇒ nP=1 压；连续腿源 C OFF ⇒ nC=1 压
                    (NODE[f"nP{a}{b}"], NODE[qn], W_VETO,
                     f"nP{a}{b} → {qn} {W_VETO:g}（稀疏腿否决：P{a}{b} OFF ⇒ nP=1 压回）"),
                    (NODE[f"nC{a}{d2}"], NODE[qn], W_VETO,
                     f"nC{a}{d2} → {qn} {W_VETO:g}（连续腿否决：C{a}{d2} OFF ⇒ nC=1 压回）"),
                ]
            for i in (0, 1):
                bi = others[i]
                spec.append((NODE[f"Q{a}{bi}"], NODE[f"H{a}"], W_OR,
                             f"Q{a}{bi} → H{a} {W_OR:g}（稀疏源 OR 第一级）"))
            spec += [
                (NODE[f"H{a}"], NODE[f"S{a}"], W_OR,
                 f"H{a} → S{a} {W_OR:g}（稀疏源 OR 第二级）"),
                (NODE[f"Q{a}{others[2]}"], NODE[f"S{a}"], W_OR,
                 f"Q{a}{others[2]} → S{a} {W_OR:g}（稀疏源 OR 第二级）"),
            ]
        # ── 否决层驱动：常驱动 Z（E0 锁存，与比较器同款）+ 12 个电平 NOT
        spec += [
            (E[0], NODE["Z"], W_Z_SET, f"E0(#{E[0]}) → Z 置位 {W_Z_SET:+g}（常驱动锁存）"),
            (NODE["Z"], NODE["Z"], W_Z_SELF, "Z → 自持（锁存）"),
        ]
        for cn in CMP_NAMES:
            nn = f"n{cn}"
            spec += [
                (NODE["Z"], NODE[nn], W_NOT_Z, f"Z → {nn} {W_NOT_Z:+g}（电平 NOT 常驱动）"),
                (NODE[cn], NODE[nn], W_NOT_C, f"{cn} → {nn} {W_NOT_C:+g}（电平 NOT 抑制）"),
            ]
        # ── Q 否决的稀疏源 NOT：nP{ab} = 深压去抖 NOT(真 P{ab})（Z +3.0 常驱动 / P −180 深压）
        for pn in P_NAMES:
            nn = "nP" + pn[1:]
            spec += [
                (NODE["Z"], NODE[nn], W_NOT_Z, f"Z → {nn} {W_NOT_Z:+g}（深压 NOT 常驱动）"),
                (NODE[pn], NODE[nn], W_NOT_P, f"{pn} → {nn} {W_NOT_P:+g}（深压去抖：每发 −54 电位）"),
            ]
        return spec

    def trace_bits(s, label, nms):
        ps = s["per_step"]
        log(f"    {label}")
        log("      头 " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log("      " + f"{nm:<6s}" + bits(ps, NODE[nm], 0, TRACE_N))
        lo = STEPS - TRACE_N
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log("      " + f"{nm:<6s}" + bits(ps, NODE[nm], lo, STEPS))

    # ═══════════════════════════════ [G] 阶段A：amp=0 回归（先空白后 24 组）
    log("\n" + "═" * 104)
    log("[G] 阶段A：amp=0 回归（每组 接线→写盘→CSC 回读→运行；先空白后 24 组）")
    log("    若 amp=0 不是 24/24：先查接线（与 P45 逐边对比，见 [G2] 诊断），不进入噪声档")
    log("═" * 104)
    stats = {}
    blanks = {}
    nnz_all_ok = True
    csc_all_ok = True

    wmeta = wire_group(GROUPS[0], full_log=True)
    nnz_all_ok = nnz_all_ok and wmeta["nnz_ok"]
    fb, csc_ok, _ = load_check(wmeta["spec"], "空白 amp=0")
    csc_all_ok = csc_all_ok and csc_ok
    blanks[(11, 0.0)] = blank_run(fb, 0.0, 0.0, "g01 接线、不刺激", seed=11)
    del fb
    gc.collect()

    for g in GROUPS:
        x = g["exp"]
        log(f"\n  ── 组{g['idx']:02d} amp=0（回归档）  "
            f"W=E{g['pos']['W']} X=E{g['pos']['X']} Y=E{g['pos']['Y']} Z=E{g['pos']['Z']}  "
            f"期望真值={x['truth']}（位置第二远）  期望唯一 ON = S{x['truth']}")
        wmeta = wire_group(g, full_log=False)
        nnz_all_ok = nnz_all_ok and wmeta["nnz_ok"]
        fb, csc_ok, _ = load_check(wmeta["spec"], f"组{g['idx']:02d} amp=0")
        csc_all_ok = csc_all_ok and csc_ok
        stats[(g["idx"], 0)] = stim_run(fb, 0.0, 0.0, g, x)
        del fb
        gc.collect()

    hp0 = sum(1 for g in GROUPS if stats[(g["idx"], 0)]["ok_pred"])
    ho0 = sum(1 for g in GROUPS if stats[(g["idx"], 0)]["one_hot"])
    resid0_ok = all(stats[(g["idx"], 0)]["resid"] == 0 for g in GROUPS) \
        and blanks[(11, 0.0)]["resid"] == 0
    blank0_ok = (blanks[(11, 0.0)]["total"] == 0 and blanks[(11, 0.0)]["n_touch"] == 0)
    # n 占空自检（回归诊断，判据2 前置）：比较器 ON ⇒ n 末窗 0；OFF ⇒ n 末窗满占空
    nduty_bad = []
    n_late_win = STEPS - LATE_T
    for g in GROUPS:
        x = g["exp"]
        s = stats[(g["idx"], 0)]
        for pn in P_NAMES:
            a, b = pn[1], pn[2]
            c, _ = branch_pair(a, b)
            for cn, nn in ((f"C{b}{a}", f"nC{b}{a}"), (f"C{a}{c}", f"nC{a}{c}")):
                got = s["late"][nn]
                if x["cmp"][cn] and got != 0:
                    nduty_bad.append((g["idx"], pn, nn, "比较器 ON 但 n 未归零", got))
                if (not x["cmp"][cn]) and got < n_late_win - 2:
                    nduty_bad.append((g["idx"], pn, nn, "比较器 OFF 但 n 未满占空", got))
        # nP 占空（本版新增）：真 P ON ⇒ nP 末窗 0（[D2b] k=13 > 周期 12）；假 P OFF ⇒ nP 末窗满占空
        for pn in P_NAMES:
            a, b = pn[1], pn[2]
            nn = f"nP{a}{b}"
            got = s["late"][nn]
            if x["P"][pn] and got != 0:
                nduty_bad.append((g["idx"], pn, nn, "真 P ON 但 nP 未归零", got))
            if (not x["P"][pn]) and got < n_late_win - 2:
                nduty_bad.append((g["idx"], pn, nn, "假 P OFF 但 nP 未满占空", got))
    nduty_ok = not nduty_bad
    log(f"\n  n 占空自检（24 组 × (24 nC 腿 + 12 nP)：源 ON ⇒ n 末窗 0 / 源 OFF ⇒ n 末窗 {n_late_win}）："
        f"{'✓ 全过' if nduty_ok else f'✗ {len(nduty_bad)} 处失配'}")
    for bad in nduty_bad[:12]:
        log(f"      g{bad[0]:02d} {bad[1]} 源 {bad[2]}：{bad[3]}  实测末窗 {bad[4]}")
    gate = (hp0 == 24 and ho0 == 24 and resid0_ok and nnz_all_ok and csc_all_ok
            and blank0_ok and ok_csc and pair_free and nnz_base_ok and nduty_ok)
    log(f"\n  ⇒ amp=0 回归：second {hp0}/24   one-hot {ho0}/24   "
        f"残余 {'全 0' if resid0_ok else '非 0'}   nnz {'全过' if nnz_all_ok else '有失败'}   "
        f"CSC {'全过' if csc_all_ok else '有失败'}   空白 {'全 0' if blank0_ok else '非 0'}   "
        f"n 占空 {'✓' if nduty_ok else '✗'}")

    if not gate:
        # ── 接线诊断（与 P45 逐边对比），不跑噪声档
        log("\n" + "═" * 104)
        log("[G2] amp=0 未达 24/24 ⇒ 接线诊断（与 P45 逐边对比）；不进入噪声档")
        log("═" * 104)
        p45m = p45_node_map()
        if p45m is None:
            log("    results/p45_second.log 不可用（缺失或无节点行）⇒ 无法机器对比节点表；")
            log("    手动对比：本脚本 [B] 的 ⇒ 行 vs p45_second.log 的 ⇒ 行（应完全一致，rng/池同源）")
        else:
            diffs = [(nm, NODE[nm], p45m.get(nm)) for nm in NAMES_BASE
                     if p45m.get(nm) != NODE[nm]]
            missing = [nm for nm in NAMES_BASE if nm not in p45m]
            if missing:
                log(f"    P45 日志缺节点行：{missing}")
            if diffs:
                log(f"    节点表不一致 {len(diffs)} 个（选法/池差异 ⇒ 接线落在不同细胞上）：")
                for nm, ours, theirs in diffs:
                    log(f"      {nm:<6s} 本脚本 #{ours}  P45 #{theirs}")
            else:
                log("    节点表前 44 与 P45 完全一致（44/44）✓ ⇒ 问题不在选点（后 25 个为否决层新增：12 nC + 12 nP + 1 Z）")
        log(f"    边数/nnz：每组新增 {N_EDGES} 条、nnz 自检 "
            f"{'全过' if nnz_all_ok else '有失败'}（期望 {BASE_NNZ + N_EDGES:,}）")
        log(f"    CSC 回读：{'全过' if csc_all_ok else '有失败'}（100 条逐条比对）")
        log(f"    基线：nnz {'✓' if nnz_base_ok else '✗'}  链 {'✓' if ok_chain else '✗'}  "
            f"抑制 {'✓' if ok_inh else '✗'}  CSC {'✓' if ok_csc else '✗'}  两两无原生边 {'✓' if pair_free else '✗'}")
        log("    逐组分层（amp=0）：")
        for g in GROUPS:
            s = stats[(g["idx"], 0)]
            if s["ok_pred"] and s["one_hot"] and not (s["cmp_bad"] or s["p_bad"]
                                                      or s["q_bad"] or s["h_bad"] or s["s_bad"]):
                continue
            log(f"      g{g['idx']:02d} pred={s['pred']} truth={s['truth']} "
                f"ON={s['on_blocks']}  失配 C{s['cmp_bad']} P{s['p_bad']} Q{s['q_bad']} "
                f"H{s['h_bad']} S{s['s_bad']}  末窗 S{[s['late'][f'S{a}'] for a in LABELS]}")
            log("        真块 P/Q 的 n 占空与末窗（nC/nP 应 0 / P、Q 末窗应 >0）：")
            for pn in P_NAMES:
                if not g["exp"]["P"][pn]:
                    continue
                a, b = pn[1], pn[2]
                c, d2 = branch_pair(a, b)
                n1, n2 = f"nC{b}{a}", f"nC{a}{c}"
                nn_p, qn = f"nP{a}{b}", f"Q{a}{b}"
                log(f"          {pn}：{n1}末窗 {s['late'][n1]}  {n2}末窗 {s['late'][n2]}  "
                    f"{nn_p}末窗 {s['late'][nn_p]}  P末窗 {s['late'][pn]}  P末电位 {s['v_end'][pn]:.6f}  "
                    f"P峰值 {s['vmax'][pn]:.6f}")
                log(f"          {qn}：末窗 {s['late'][qn]}  末电位 {s['v_end'][qn]:.6f}  "
                    f"峰值 {s['vmax'][qn]:.6f}  "
                    f"（真 Q 应 ON；nC{a}{d2} 末窗 {s['late'][f'nC{a}{d2}']} 应 0）")
            for pn in s["p_bad"]:
                a, b = pn[1], pn[2]
                c, _ = branch_pair(a, b)
                n1, n2 = f"nC{b}{a}", f"nC{a}{c}"
                log(f"          失配 {pn}：{n1}末窗 {s['late'][n1]}（比较器 "
                    f"C{b}{a}={'ON' if g['exp']['cmp'][f'C{b}{a}'] else 'OFF'}）  "
                    f"{n2}末窗 {s['late'][n2]}（C{a}{c}="
                    f"{'ON' if g['exp']['cmp'][f'C{a}{c}'] else 'OFF'}）  "
                    f"P末窗 {s['late'][pn]}  P末电位 {s['v_end'][pn]:.6f}")
        log("    下一步：与 results/p45_second.log 的 [B] 节点行、[G] 接线行逐边对比；")
        log("    本脚本 build_spec 前 100 条与 p45_second.py/p68_r2noise.py 逐字一致、"
            "后 98 条为双层否决（P 层 50 = Z 2 + nC 驱动 24 + n→P 24；Q 层 48 = nP 驱动 24 + n→Q 24）——")
        log("    若节点表前 44 一致而仍失败，优先查双层否决接线与 nC/nP 占空（上方已打印），"
            "再查 flybrain 版本/数据目录字节一致性（[0] 已验）与 seed。噪声档未跑（按任务书）。")
        hr("═")
        log("P71 终止（amp=0 回归未过，未跑噪声档）")
        return False

    # ═══════════════════════════════ [G3] 阶段B：跨 seed 噪声档 amp=0.1 × 4 seed
    log("\n" + "═" * 104)
    log(f"[G3] 阶段B：amp=0.1 核心档 × seed {SEEDS}（amp=0 回归 24/24 已过；每组接线一次、"
        "同 fb 按 seed 依次跑 4 次；每 seed 前空白 amp=0/0.1）")
    log("═" * 104)

    wmeta = wire_group(GROUPS[0], full_log=False)
    nnz_all_ok = nnz_all_ok and wmeta["nnz_ok"]
    fb, csc_ok, _ = load_check(wmeta["spec"], "跨 seed 空白")
    csc_all_ok = csc_all_ok and csc_ok
    for _sd in SEEDS:
        blanks[(_sd, 0.0)] = blank_run(fb, 0.0, 0.0, f"seed={_sd} g01 接线、不刺激", seed=_sd)
        blanks[(_sd, 0.1)] = blank_run(fb, 0.10, 1.2, f"seed={_sd} g01 接线、不刺激", seed=_sd)
    del fb
    gc.collect()

    for g in GROUPS:
        x = g["exp"]
        log(f"\n  ── 组{g['idx']:02d} amp=0.1 × seed {SEEDS}  "
            f"W=E{g['pos']['W']} X=E{g['pos']['X']} Y=E{g['pos']['Y']} Z=E{g['pos']['Z']}  "
            f"期望真值={x['truth']}  期望唯一 ON = S{x['truth']}  "
            f"靶 P单路 {len(g['targets']['p_single'])} Q稀疏 {len(g['targets']['q_sparse'])} "
            f"Q连续 {len(g['targets']['q_cont'])}")
        wmeta = wire_group(g, full_log=False)
        nnz_all_ok = nnz_all_ok and wmeta["nnz_ok"]
        fb, csc_ok, _ = load_check(wmeta["spec"], f"组{g['idx']:02d} 跨 seed 噪声")
        csc_all_ok = csc_all_ok and csc_ok
        for _si, _sd in enumerate(SEEDS, start=1):        # li=1..4 ↔ seed（li=0 是 amp=0 回归）
            stats[(g["idx"], _si)] = stim_run(fb, 0.10, 1.2, g, x, seed=_sd)
        del fb
        gc.collect()

    # ═══════════════════════════════ [H] 结果表（5 格：amp=0 回归 + amp=0.1 × 4 seed，各 24 组）
    log("\n" + "═" * 104)
    log("[H] 结果表（5 格 × 24 组：6 比较器 + 4 second 块 + 预测/真值/one-hot + 各块末窗）")
    log("═" * 104)
    hit_pred = {}
    hit_onehot = {}
    for li, (seed, amp, hz, why) in enumerate(COND):
        log(f"\n  ── amp={amp:g} seed={seed} hz={hz:g}（{why}）")
        log(f"  {'组':<5s}{'W':>4s}{'X':>4s}{'Y':>4s}{'Z':>4s} │{hdr6} │{hdrS} │"
            f"{'nON':>4s} {'真值':>4s} {'预测':>4s} {'✓':>2s} │"
            f"{'SW':>4s}{'SX':>4s}{'SY':>4s}{'SZ':>4s} │{'根层':>4s}")
        hp = ho = 0
        for g in GROUPS:
            s = stats[(g["idx"], li)]
            x, p, m = g["exp"], g["pos"], s["meas"]
            row6 = "".join(f"{onoff(m[f'C{a}{b}']):>5s}" for a, b in PAIRS6)
            rowS = "".join(f"{onoff(m[f'S{a}']):>5s}" for a in LABELS)
            hp += 1 if s["ok_pred"] else 0
            ho += 1 if s["one_hot"] else 0
            log(f"  g{g['idx']:<3d}{p['W']:>4d}{p['X']:>4d}{p['Y']:>4d}{p['Z']:>4d} │{row6} │{rowS} │"
                f"{len(s['on_blocks']):>4d} {x['truth']:>4s} "
                f"{str(s['pred']) if s['pred'] else '—':>4s} "
                f"{'✓' if s['ok_pred'] else '✗':>2s} │"
                f"{s['late']['SW']:>4d}{s['late']['SX']:>4d}{s['late']['SY']:>4d}{s['late']['SZ']:>4d} │"
                f"{str(s['root'] or '—'):>4s}")
        hit_pred[li] = hp
        hit_onehot[li] = ho
        log(f"  ⇒ amp={amp:g} seed={seed}：second {hp}/24   one-hot {ho}/24   掉档 {24 - hp}/24")

    # ═══════════════════════════════ [I] 准确率表（跨 seed 核心）
    log("\n" + "═" * 104)
    log("[I] 准确率表（核心：5 格 × 24 组；✓=second 对且 one-hot；✗pred=second 错；"
        "✗2=≥2 块 ON；✗0=0 块 ON）")
    log("═" * 104)
    hdrl = "".join(f"{f'g{g['idx']:02d}':>5s}" for g in GROUPS)
    log(f"  {'档/seed':<11s}{hdrl}│{'second':>9s}{'one-hot':>9s}{'掉档':>7s}")
    for li, (seed, amp, hz, why) in enumerate(COND):
        cells = []
        for g in GROUPS:
            s = stats[(g["idx"], li)]
            if s["ok_pred"] and s["one_hot"]:
                cells.append(f"{'✓':>5s}")
            elif len(s["on_blocks"]) >= 2:
                cells.append(f"{'✗2':>5s}")
            elif len(s["on_blocks"]) == 0:
                cells.append(f"{'✗0':>5s}")
            else:
                cells.append(f"{'✗p':>5s}")
        log(f"  {f'{amp:g}/s{seed}':<11s}{''.join(cells)}│{f'{hit_pred[li]}/24':>9s}"
            f"{f'{hit_onehot[li]}/24':>9s}{24 - hit_pred[li]:>7d}")
    log("\n  对照（同网络同噪声口径）：P68 无否决 0.05/0.1 = 0/24、0/24；P69 只压 P = 4/24、0/24；")
    log(f"        P70（压 P+Q，seed=11）0.1 档 24/24 ⇒ 本实验 seed=11 复现 {hit_pred[1]}/24"
        + ("（一致性校验 ✓）" if hit_pred[1] == 24 else "（✗ 与 P70 不一致，回 [L] 查）"))
    for li, (seed, amp, hz, why) in enumerate(COND):
        fails = [g["idx"] for g in GROUPS
                 if not stats[(g["idx"], li)]["ok_pred"] or not stats[(g["idx"], li)]["one_hot"]]
        log(f"  amp={amp:g} seed={seed} 失败组：{fails if fails else '无'}")

    # ═══════════════════════════════ [J] 失败分层（P / Q / OR(H/S) 哪个先翻）
    log("\n" + "═" * 104)
    log("[J] 失败分层：比较器 / P 层 AND / Q 层混合 AND / OR(H/S) —— 每格根层（首个失配层）分布")
    log("    口径：根层 = C→P→Q→H→S 顺序上第一个出现失配的层（上游全对才算该层「自身先翻」）；")
    log("    「未传导」= 有失配但 second 仍对且 one-hot（假 ON 落在真值块分支或未达 S）")
    log("═" * 104)
    log(f"  {'档/seed':<11s}{'second':>9s}{'one-hot':>9s} │{'根C':>5s}{'根P':>5s}{'根Q':>5s}"
        f"{'根H':>5s}{'根S':>5s}{'无失配':>7s}{'未传导':>8s} │"
        f"{'P自翻':>7s}{'Q自翻':>7s}{'H自翻':>7s}{'S自翻':>7s}")
    layer_first = {}
    for li, (seed, amp, hz, why) in enumerate(COND):
        rc = dict(C=0, P=0, Q=0, H=0, S=0, none=0, silent=0)
        p_self = q_self = h_self = s_self = 0
        for g in GROUPS:
            s = stats[(g["idx"], li)]
            if s["root"] is None:
                rc["none"] += 1
            else:
                rc[s["root"]] += 1
                if s["ok_pred"] and s["one_hot"]:
                    rc["silent"] += 1
            if s["p_bad"] and not s["cmp_bad"]:
                p_self += 1
            if s["q_bad"] and not s["cmp_bad"] and not s["p_bad"]:
                q_self += 1
            if s["h_bad"] and not s["cmp_bad"] and not s["p_bad"] and not s["q_bad"]:
                h_self += 1
            if s["s_bad"] and not s["cmp_bad"] and not s["p_bad"] and not s["q_bad"] \
                    and not s["h_bad"]:
                s_self += 1
        log(f"  {f'{amp:g}/s{seed}':<11s}{f'{hit_pred[li]}/24':>9s}{f'{hit_onehot[li]}/24':>9s} │"
            f"{rc['C']:>5d}{rc['P']:>5d}{rc['Q']:>5d}{rc['H']:>5d}{rc['S']:>5d}"
            f"{rc['none']:>7d}{rc['silent']:>8d} │"
            f"{p_self:>7d}{q_self:>7d}{h_self:>7d}{s_self:>7d}")
        layer_first[li] = dict(seed=seed, amp=amp, rc=rc, p_self=p_self, q_self=q_self,
                               h_self=h_self, s_self=s_self)
    log("\n  ⇒ 分层判定（与 P68「根 P 24/24」、P69「根 Q 23/24」对比：双层否决应把首翻层推到 H/S）")
    for li, (seed, amp, hz, why) in enumerate(COND):
        L = layer_first[li]
        rc = L["rc"]
        parts = []
        if rc["C"]:
            parts.append(f"比较器层 {rc['C']} 组（前提层失守；自持 +30 锁存 ⇒ 不可恢复）")
        if rc["P"]:
            parts.append(f"P 层 AND {rc['P']} 组（自身先翻 {L['p_self']}）")
        if rc["Q"]:
            parts.append(f"Q 层混合 AND {rc['Q']} 组（自身先翻 {L['q_self']}）")
        if rc["H"]:
            parts.append(f"H 层 OR {rc['H']} 组（自身先翻 {L['h_self']}）")
        if rc["S"]:
            parts.append(f"S 层 OR {rc['S']} 组（自身先翻 {L['s_self']}）")
        if not parts:
            log(f"     amp={amp:g} seed={seed}：{N_NEED} 节点 × 24 组全对（根层全 none）")
        else:
            log(f"     amp={amp:g} seed={seed}：{'；'.join(parts)}；未传导 {rc['silent']} 组")
    log("\n  首发层（[D7] 预期对照，逐 seed amp=0.1）：")
    for li in range(1, len(COND)):
        L = layer_first[li]
        rc = L["rc"]
        sd = L["seed"]
        if not rc["C"] and not rc["P"] and not rc["Q"] and not rc["H"] and not rc["S"]:
            log(f"     seed={sd} ⇒ 无失真层（根层全 none）—— 与 [D] 预期一致（P/Q 结构性压死，"
                "H/S 晚窗 3 连发未中）")
        elif rc["C"]:
            log(f"     seed={sd} ⇒ 比较器层被点着 {rc['C']} 组（前提层失守，锁存不可恢复；"
                "E 链 3 连发级联是候选路径；P69 同噪声同细胞实测 0 失守 ⇒ 查接线）")
        elif rc["P"] or rc["Q"]:
            log(f"     seed={sd} ⇒ P/Q 层首发 P{rc['P']}/Q{rc['Q']} —— 超出 [D] 预期（双层否决应压死），"
                "回 [L] 看 nP/nC 占空与恢复窗相位（[D7]a 结构信号）")
        else:
            log(f"     seed={sd} ⇒ 首发层分布 C{rc['C']}/P{rc['P']}/Q{rc['Q']}"
                f"/H{rc['H']}/S{rc['S']}（如实报；H/S 首发 = v_rest 晚窗 3 连发路径，[D7]b 运气项）")
    log("     与 P68/P69/P70 基线（同网络同噪声口径）对比：")
    tot_p = sum(layer_first[li]["rc"]["P"] for li in range(1, len(COND)))
    tot_q = sum(layer_first[li]["rc"]["Q"] for li in range(1, len(COND)))
    log(f"        P68 根 P 24/24；P69 根 Q 0.05 档 23 组 / 0.1 档 24 组；P70 (seed=11) 根 P/Q 全 0；"
        f"本实验四 seed 合计 根P {tot_p} / 根Q {tot_q} ⇒ "
        f"{'归零（双层否决跨 seed 生效）' if tot_p == 0 and tot_q == 0 else '仍存在（查 [L] n 占空/深度）'}")
    log("        首翻层 P→Q→H/S 再后移即分层证据；实测 second（amp=0.1 逐 seed）："
        + "、".join(f"seed={layer_first[li]['seed']} {hit_pred[li]}/24"
                    for li in range(1, len(COND))))
    log(f"        残余归因（若仍有失败）：H/S v_rest 晚窗连发（0.1 3 连发 "
        f"p≈{p_ev ** 3:.1e}/拍位，[D7]b 运气项逐 seed 独立）+ 比较器 E 链级联 + "
        f"nP 恢复窗相位（k={k_np} vs 周期 {k_p_period}，[D7]a 结构项，看占空）")

    # ═══════════════════════════════ [K] one-hot 破坏统计
    log("\n" + "═" * 104)
    log("[K] one-hot 破坏统计（≥2 个 S 同 ON 单独统计；0 块 ON 也列；逐 seed）")
    log("═" * 104)
    for li, (seed, amp, hz, why) in enumerate(COND):
        multi = [g["idx"] for g in GROUPS if len(stats[(g["idx"], li)]["on_blocks"]) >= 2]
        zero = [g["idx"] for g in GROUPS if len(stats[(g["idx"], li)]["on_blocks"]) == 0]
        log(f"  amp={amp:g} seed={seed}：≥2 块 ON {len(multi):>2d}/24 组 {multi if multi else ''}"
            f"   0 块 ON {len(zero):>2d}/24 组 {zero if zero else ''}")
        for gi in multi:
            s = stats[(gi, li)]
            g = GROUPS[gi - 1]
            falses = [a for a in LABELS
                      if s["meas"][f"S{a}"] and not g["exp"]["S"][f"S{a}"]]
            log(f"      g{gi:02d} amp={amp:g} seed={seed} ON 块 {s['on_blocks']}（真值 {s['truth']}）"
                f"  假块 {falses}  S末窗 {[s['late'][f'S{a}'] for a in LABELS]}  根层 {s['root']}  "
                f"E晚窗 {s['e_late']}")
    log("\n  假 ON 块的分支归因（假 S 由哪个分支的 Q/H 喂起来）：")
    n_attr = 0
    for li, (seed, amp, hz, why) in enumerate(COND):
        for g in GROUPS:
            s = stats[(g["idx"], li)]
            for a in LABELS:
                k = f"S{a}"
                if s["meas"][k] and not g["exp"]["S"][k]:
                    n_attr += 1
                    o = block_others(a)
                    src = []
                    for tag, nm in (("Q{o2}", f"Q{a}{o[2]}"), ("H", f"H{a}"),
                                    ("Q{o0}", f"Q{a}{o[0]}"), ("Q{o1}", f"Q{a}{o[1]}")):
                        if s["meas"][nm] and not g["exp"].get(
                                "Q" if nm.startswith("Q") else "H", {}).get(nm, True):
                            src.append(f"{tag}={nm}")
                    log(f"      g{g['idx']:02d} amp={amp:g} seed={seed} {k} 假 ON：喂起分支 "
                        f"{src if src else '（上游期望本身 ON？查期望表）'}  "
                        f"末窗 {s['late'][k]}  末窗静默峰值 {s['vmax'][k]:.6f}（v_rest {v_rest:.6f}）"
                        f"  峰值+amp={s['vmax'][k] + amp:.6f}  "
                        f"{'单发越阈' if s['vmax'][k] + amp >= 1.0 else '需连发'}"
                        f"  根层 {s['root']}")
    if not n_attr:
        log("      无假 ON 块。")

    # ═══════════════════════════════ [L] 失败格详查
    log("\n" + "═" * 104)
    log("[L] 失败格详查（second 错或非 one-hot；逐层归因 + 逐拍头/末 30 + [D7] 运气/结构归因）")
    log("═" * 104)
    any_fail = False
    for li, (seed, amp, hz, why) in enumerate(COND):
        for g in GROUPS:
            s = stats[(g["idx"], li)]
            if s["ok_pred"] and s["one_hot"]:
                continue
            any_fail = True
            x = g["exp"]
            log(f"\n    ⚠ g{g['idx']:02d} amp={amp:g} seed={seed}  W=E{g['pos']['W']} X=E{g['pos']['X']} "
                f"Y=E{g['pos']['Y']} Z=E{g['pos']['Z']}  真值 {s['truth']}  "
                f"预测 {s['pred'] if s['pred'] else '非one-hot'}  ON 块 {s['on_blocks']}  "
                f"根层 {s['root']}")
            if s["cmp_bad"]:
                log(f"      层1 比较器失配（前提层，自持 +30 永久锁存）：{s['cmp_bad']}")
                log(f"           E 晚窗放电 {s['e_late']}、I 晚窗 {s['i_late']}"
                    "（>0 ⇒ E 链被噪声重触发、级联复位/置位比较器的候选证据）")
            else:
                log("      层1 比较器 12/12 全对 ⇒ 前提层无问题")
            for nm in s["p_bad"]:
                a, b = nm[1], nm[2]
                c, _ = branch_pair(a, b)
                i1, i2 = s["meas"][f"C{b}{a}"], s["meas"][f"C{a}{c}"]
                n1, n2 = f"nC{b}{a}", f"nC{a}{c}"
                log(f"      层2 {nm}#{NODE[nm]}：期望 {onoff(x['P'][nm])} 实测 {onoff(s['meas'][nm])}  "
                    f"输入 C{b}{a}={onoff(i1)} C{a}{c}={onoff(i2)}  "
                    f"末电位 {s['v_end'][nm]:.6f}  末窗静默峰值 {s['vmax'][nm]:.6f}"
                    f"（否决后单腿 {v_veto:.6f} / 无否决 {vss(W_AND):.6f}）"
                    f"  峰值+amp={s['vmax'][nm] + amp:.6f}  "
                    f"{'单发越阈' if s['vmax'][nm] + amp >= 1.0 else '需连发'}  末窗 {s['late'][nm]}")
                n_ok = (((s["late"][n1] == 0) if i1 else (s["late"][n1] >= n_late_win - 2))
                        and ((s["late"][n2] == 0) if i2 else (s["late"][n2] >= n_late_win - 2)))
                log(f"           否决源占空：{n1} 末窗 {s['late'][n1]}"
                    f"（C{b}{a} {'ON ⇒ 应 0' if i1 else 'OFF ⇒ 应满占空'}）  "
                    f"{n2} 末窗 {s['late'][n2]}"
                    f"（C{a}{c} {'ON ⇒ 应 0' if i2 else 'OFF ⇒ 应满占空'}）"
                    f"  {'✓ 占空正常' if n_ok else '✗ 占空失配'}")
                if s["meas"][nm] and not x["P"][nm]:
                    if not n_ok:
                        log("           判断：n 占空与比较器状态不符 ⇒ n 误伤/恢复滞后/接线错"
                            "（任务书定位优先级 1/3）")
                    else:
                        log("           判断：n 占空正常且 P 仍点亮 ⇒ 否决深度不足或否决边缺失"
                            "（定位优先级 2；对照 [P] 峰值与 [G] 接线逐条）")
                elif i1 and i2 and not s["meas"][nm]:
                    log(f"           判断：双输入 ON 但静默 ⇒ n 误伤真块（双 ON 时 n 应恒 0，"
                        f"见 {n1}/{n2} 末窗）或 0.103 权重窗口问题（末电位 {s['v_end'][nm]:.4f}）")
                else:
                    log("           判断：输入只有单路/全 OFF ⇒ 上游层1 比较器问题")
            if not s["p_bad"]:
                log("      层2 P 层 12/12 全对 ⇒ 分支一级 AND 无问题（0.103 双连续源）")
            for nm in s["q_bad"]:
                a, b = nm[1], nm[2]
                _, d2 = branch_pair(a, b)
                i_p, i_c = s["meas"][f"P{a}{b}"], s["meas"][f"C{a}{d2}"]
                n_on = sum((i_p, i_c))
                log(f"      层3 {nm}#{NODE[nm]}：期望 {onoff(x['Q'][nm])} 实测 {onoff(s['meas'][nm])}  "
                    f"输入 P={onoff(i_p)} 稀疏路 / C={onoff(i_c)} 连续路  "
                    f"末电位 {s['v_end'][nm]:.6f}  末窗静默峰值 {s['vmax'][nm]:.6f}"
                    f"（否决后稀疏单路 {v_q_sparse_veto:.6f} / 连续单腿 {v_q_cont_veto:.6f}；"
                    f"无否决 {v_peak_sparse:.6f}/{vss(W_AND):.6f}）  "
                    f"峰值+amp={s['vmax'][nm] + amp:.6f}  "
                    f"{'单发越阈' if s['vmax'][nm] + amp >= 1.0 else '需连发'}  "
                    f"末窗 {s['late'][nm]}  间隔 {gaps_of(s['times'][NODE[nm]])}")
                # Q 否决源占空（本版）：稀疏腿看 nP{a}{b}，连续腿看 nC{a}{d2}
                nn_p, nn_c = f"nP{a}{b}", f"nC{a}{d2}"
                ok_qp = (s["late"][nn_p] == 0) if i_p else (s["late"][nn_p] >= n_late_win - 2)
                ok_qc = (s["late"][nn_c] == 0) if i_c else (s["late"][nn_c] >= n_late_win - 2)
                if s["meas"][nm] and not x["Q"][nm]:
                    if not (ok_qp and ok_qc):
                        log(f"           判断：Q 否决源占空失配（{nn_p} 末窗 {s['late'][nn_p]}、"
                            f"{nn_c} 末窗 {s['late'][nn_c]}）⇒ n 恢复滞后/接线错（定位优先级 1）")
                    else:
                        log("           判断：否决源占空正常却点亮 ⇒ 否决深度不足或否决边缺失"
                            "（定位优先级 2；对照 [P] Q 峰值与 [G] 接线逐条）")
                elif n_on == 2 and not s["meas"][nm]:
                    log(f"           判断：双输入 ON 但未点火 ⇒ 0.56/0.103 权重窗口问题（末电位 {s['v_end'][nm]:.4f}）")
                elif n_on == 1 and not s["meas"][nm]:
                    log("           判断：期望 ON 但只有单路到达 ⇒ 上游层2/层1 问题（回看 P/比较器）")
                else:
                    log("           判断：0 路输入却点亮 ⇒ 接线错")
            if not s["q_bad"]:
                log("      层3 Q 层 12/12 全对 ⇒ 分支两级 AND 无问题（0.56+0.103 混合源）")
            for nm in s["h_bad"]:
                a = nm[1]
                o = block_others(a)
                i1, i2 = s["meas"][f"Q{a}{o[0]}"], s["meas"][f"Q{a}{o[1]}"]
                n_on = sum((i1, i2))
                log(f"      层4 {nm}#{NODE[nm]}：期望 {onoff(x['H'][nm])} 实测 {onoff(s['meas'][nm])}  "
                    f"输入 Q{a}{o[0]}={onoff(i1)} Q{a}{o[1]}={onoff(i2)}  "
                    f"末电位 {s['v_end'][nm]:.6f}  末窗静默峰值 {s['vmax'][nm]:.6f}（v_rest {v_rest:.6f}）"
                    f"  峰值+amp={s['vmax'][nm] + amp:.6f}  "
                    f"{'单发越阈' if s['vmax'][nm] + amp >= 1.0 else '需连发'}  末窗 {s['late'][nm]}")
                if s["meas"][nm] and not x["H"][nm]:
                    log("           判断：两路 Q 全 OFF 却点亮 ⇒ OR 自身被噪声 3 连发打穿（0.1 罕见）"
                        "或上游假脉冲已到（回看层3）")
                elif n_on >= 1 and not s["meas"][nm]:
                    log(f"           判断：有 Q 输入 ON 但 OR 静默 ⇒ 1.6 权重窗口/相位问题（末电位 {s['v_end'][nm]:.4f}）")
                else:
                    log("           判断：0 路输入 ⇒ 上游层3 Q 层问题")
            if not s["h_bad"]:
                log("      层4 H 层 4/4 全对 ⇒ 第一级 OR 无问题（1.6 稀疏源口径）")
            for nm in s["s_bad"]:
                a = nm[1]
                o = block_others(a)
                i_h, i_q = s["meas"][f"H{a}"], s["meas"][f"Q{a}{o[2]}"]
                n_on = sum((i_h, i_q))
                log(f"      层5 {nm}#{NODE[nm]}：期望 {onoff(x['S'][nm])} 实测 {onoff(s['meas'][nm])}  "
                    f"输入 H{a}={onoff(i_h)} Q{a}{o[2]}={onoff(i_q)}  "
                    f"末电位 {s['v_end'][nm]:.6f}  末窗静默峰值 {s['vmax'][nm]:.6f}  "
                    f"末窗 {s['late'][nm]}")
                if s["meas"][nm] and not x["S"][nm]:
                    log("           判断：两输入全 OFF 却点亮 ⇒ OR 自身 3 连发（0.1 罕见）或接线错")
                elif n_on >= 1 and not s["meas"][nm]:
                    log(f"           判断：有输入 ON 但 OR 静默 ⇒ 1.6 权重窗口/相位问题（末电位 {s['v_end'][nm]:.4f}）")
                else:
                    log("           判断：0 路输入 ⇒ 上游层4 H/层3 Q 问题")
            if not s["s_bad"]:
                log("      层5 S 层 4/4 全对")
            if not (s["cmp_bad"] or s["p_bad"] or s["q_bad"] or s["h_bad"] or s["s_bad"]) \
                    and not s["ok_pred"]:
                log("      层6 全部节点与期望一致但预测错 ⇒ 逻辑推演错（期望表本身），如实报")
            if len(s["on_blocks"]) >= 2:
                log(f"      层6 逻辑矛盾：{len(s['on_blocks'])} 个块同时 ON {s['on_blocks']} —— "
                    "互斥性被破坏（[E] 推演成立 ⇒ 物理单路静默被打破，查 0.103/0.56/1.6 档或噪声）")
            if len(s["on_blocks"]) == 0:
                log("      层6 全 OFF：0 个块 ON —— 真值块的分支没成立（回看层1–层5；"
                    "若根层 C 则为比较器被复位）")
            log(f"      逐拍头 30 / 末 30（失配节点 + H/S）")
            trace_names = sorted(set(s["p_bad"] + s["q_bad"] + s["h_bad"] + s["s_bad"]
                                     + H_NAMES + S_NAMES))
            trace_bits(s, f"g{g['idx']:02d} amp={amp:g} seed={seed}（{len(trace_names)} 节点）",
                       trace_names)
            log(f"      全脑 {s['total']:,}  链外残余 {s['resid']:,}  E 晚窗 {s['e_late']}  "
                f"（amp={amp:g} seed={seed} 空白本底见 [M]）")
            # ── [D7] 归因（判据5）：触发拍 + nP 占空 → 运气 vs 结构
            trig_t = min((t for nm in (s["cmp_bad"] + s["p_bad"] + s["q_bad"]
                                       + s["h_bad"] + s["s_bad"])
                          for t in s["times"].get(NODE[nm], []) if t >= LATE_T),
                         default=None)
            np_duty_bad = []
            for pn in P_NAMES:
                a_, b_ = pn[1], pn[2]
                nn = f"nP{a_}{b_}"
                got = s["late"][nn]
                if x["P"][pn] and got != 0:
                    np_duty_bad.append((nn, "真 P ON 但 nP 末窗非 0", got))
                if (not x["P"][pn]) and got < n_late_win - 2:
                    np_duty_bad.append((nn, "假 P OFF 但 nP 未满占空", got))
            if np_duty_bad:
                log(f"      [归因] 结构：nP 占空失配 {np_duty_bad} —— k={k_np} 恢复窗与该 seed 的 "
                    f"P 相位不匹配（[D7]a）；触发拍 t={trig_t}")
            elif trig_t is not None:
                log(f"      [归因] 运气：nP/nC 占空全正常、触发拍 t={trig_t}（≥{LATE_T} 晚窗）"
                    f"根层 {s['root']} ⇒ 窗末叠噪声连发（[D7]b，p≈{p_ev ** 3:.1e}/拍位）")
            else:
                log("      [归因] 触发拍不在晚窗（或无失配节点）—— 见上方逐层判断")
    if not any_fail:
        log("    无失败格：四 seed amp=0.1 × 24 组全部 second 正确且 one-hot。")

    # ═══════════════════════════════ [M] 空白对照（逐 seed amp=0/0.1）
    log("\n" + "═" * 104)
    log(f"[M] 空白对照（逐 seed amp=0/0.1，同一 g01 接线、不刺激；判定层 = {N_NEED} 个新节点）")
    log("═" * 104)
    log(f"  {'amp':<6s}{'seed':>6s}{'全脑放电':>10s}{'判定层被点着':>13s}{'判定层末窗发数':>15s}"
        f"{'S 层被点着':>12s}{'末窗峰值(max over 69)':>24s}{'链外残余':>10s}")
    for _sd in SEEDS:
        for _amp in (0.0, 0.1):
            b = blanks[(_sd, _amp)]
            vmaxall = max(b["vmax"].values())
            log(f"  {f'{_amp:g}':<6s}{_sd:>6d}{b['total']:>10,d}{f'{b['n_touch']}/{N_NEED}':>13s}"
                f"{b['duty_all']:>15d}{str(b['s_touch'] if b['s_touch'] else '∅'):>12s}"
                f"{vmaxall:>24.6f}{b['resid']:>10,d}")
            if b["n_touch"]:
                log(f"          被点着节点（判定层内）：{[nm for nm in NAMES if b['late'][nm]]}")
                log(f"          E 发 {b['e_sum']}、I 发 {b['i_sum']}（E 晚窗 >0 ⇒ 链被噪声自发重触发的证据）")
    log("\n  读法：amp=0 空白四 seed 必须全 0（hz=0 与 seed 无关，回归的一部分）；")
    log("        amp=0.1 全脑自发放电是 P39/P50 已记录的脑内噪声点火（量级 ~1.9k/320 步）；")
    log("        判定层被点着 = 该 seed 噪声不经刺激就翻转选择网络（参考 P67 s33：0.1 档空白偶发污染，")
    log("        多记不判死 —— 只要 amp=0 空白全 0、0.1 空白不进准确率统计即可）。")

    # ═══════════════════════════════ [P] 否决效果实测（判据4 证据，逐 seed）
    log("\n" + "═" * 104)
    log("[P] 否决效果实测（判据4：逐 seed nP/Q 层假块静默峰值，口径 1−vmax ≥ 0.09 即 vmax ≤ 0.91；"
        "P 层同行复核；判据3 首翻层证据）")
    log("    vmax = 期望 OFF 节点在末窗 t≥220 的静默峰值（放电拍已归零）；"
        "对照：无否决 Q 单腿 0.942797/稀疏峰值 0.953811、否决后解析预期 ≤ −0.61")
    log("═" * 104)
    log(f"  {'档/seed':<11s}{'Q假块峰值 max':>15s}{'位置':>12s}{'余量 1−峰值':>13s}{'判据4':>7s} │"
        f"{'Q自翻节点':>10s}{'Q自翻组':>9s} │{'P假块峰值 max':>15s}{'余量':>10s}{'P自翻节点':>10s}{'P自翻组':>9s}")
    p5_ok_all = True
    q5_ok_all = True
    min_margin_all = 1.0
    for li, (seed, amp, hz, why) in enumerate(COND):
        if amp == 0.0:
            continue
        p_pk, p_pk_at = -1e9, ("—", "—")
        q_pk, q_pk_at = -1e9, ("—", "—")
        p_flip_nodes = p_flip_groups = 0
        q_flip_nodes = q_flip_groups = 0
        for g in GROUPS:
            s = stats[(g["idx"], li)]
            x = g["exp"]
            gp = gq = False
            for nm in P_NAMES:
                if x["P"][nm]:
                    continue
                if s["vmax"][nm] > p_pk:
                    p_pk, p_pk_at = s["vmax"][nm], (g["idx"], nm)
                if s["meas"][nm]:
                    p_flip_nodes += 1
                    gp = True
            for nm in Q_NAMES:
                if x["Q"][nm]:
                    continue
                if s["vmax"][nm] > q_pk:
                    q_pk, q_pk_at = s["vmax"][nm], (g["idx"], nm)
                if s["meas"][nm]:
                    q_flip_nodes += 1
                    gq = True
            p_flip_groups += 1 if gp else 0
            q_flip_groups += 1 if gq else 0
        margin = 1.0 - p_pk
        p5_ok = margin >= 0.09
        p5_ok_all = p5_ok_all and p5_ok
        q_margin = 1.0 - q_pk
        q5_ok = q_margin >= 0.09
        q5_ok_all = q5_ok_all and q5_ok
        min_margin_all = min(min_margin_all, q_margin, margin)
        log(f"  {f'{amp:g}/s{seed}':<11s}{q_pk:>15.6f}{f'g{q_pk_at[0]:02d}/{q_pk_at[1]}':>12s}"
            f"{q_margin:>13.6f}{'✓' if q5_ok else '✗':>7s} │"
            f"{q_flip_nodes:>10d}{q_flip_groups:>9d} │"
            f"{p_pk:>15.6f}{margin:>10.6f}{p_flip_nodes:>10d}{p_flip_groups:>9d}")
        if p_flip_groups:
            log(f"          ⚠ seed={seed} P 自翻 {p_flip_groups} 组 —— P 否决失效，回 [L] 看 n 占空/深度")
        if q_flip_groups or not q5_ok:
            log(f"          ⚠ seed={seed} Q 自翻 {q_flip_groups} 组 / 余量 {q_margin:.6f} —— "
                "Q 否决失效，回 [L] 看 nP/nC 占空与否决边")
        log(f"          Q 假块峰值位置 g{q_pk_at[0]} 组 {q_pk_at[1]}"
            f"（+amp={q_pk + amp:.6f} {'单发越阈' if q_pk + amp >= 1.0 else '需连发'}）；"
            f"P 假块峰值 {p_pk:.6f}（P69 同款复核，余量 {margin:.6f}）")
    log(f"  判据4 汇总（四 seed × nP/Q 层）：最小余量 {min_margin_all:.6f} ≥ 0.09 "
        f"{'✓ 全过' if q5_ok_all and p5_ok_all else '✗ 有未过'}"
        f"（解析预期：Q 否决后稀疏单路 {v_q_sparse_veto:.6f}/连续单腿 {v_q_cont_veto:.6f}，"
        f"上界余量 ≥{min(1 - v_q_sparse_pk05, 1 - v_q_cont_pk05):.3f} ≫ 0.09；"
        "seed 只改噪声采样位置，解析量不变）")

    # ═══════════════════════════════ [N] 判据汇总（跨 seed 六条）
    log("\n" + "═" * 104)
    log("[N] 判据汇总")
    log("═" * 104)
    log("  判据1 [D] 先行：✓（[D] nC/nP 占空 + nP 恢复拍数 k≥周期+0.5 + Q 否决余量 + 双输入确认"
        " + [D7] 跨 seed 预测与 seed 敏感量 + [E] 逐组预测 + [F] 权重表 全部写在 [G] 首次运行之前）")
    log(f"  判据2 seed=11 复现（一致性校验）：amp=0 回归 second {hp0}/24 one-hot {ho0}/24；"
        f"amp=0.1 seed=11 second {hit_pred[1]}/24 one-hot {hit_onehot[1]}/24  "
        f"{'✓ 复现 P70 24/24' if hp0 == 24 and ho0 == 24 and hit_pred[1] == 24 and hit_onehot[1] == 24 else '✗ 未复现'}"
        f"   残余 {'全 0' if resid0_ok else '非 0'}  空白 {'全 0' if blank0_ok else '非 0'}  "
        f"nC/nP 占空 {'✓' if nduty_ok else '✗'}")
    core_ok = True
    seed_lines = []
    for li in range(1, len(COND)):
        sd = COND[li][0]
        hp, ho = hit_pred[li], hit_onehot[li]
        n_break = sum(1 for g in GROUPS if not stats[(g["idx"], li)]["one_hot"])
        s_ok = (hp >= 22 and n_break <= 2)
        core_ok = core_ok and s_ok
        seed_lines.append(f"seed={sd} second {hp}/24 one-hot {ho}/24 破坏 {n_break} "
                          f"{'✓' if s_ok else '✗'}")
    log("  判据3 四 seed 全部 ≥22/24 且 one-hot 破坏 ≤2（核心）：")
    for sl in seed_lines:
        log(f"        {sl}")
    log(f"        ⇒ {'✓ 全过' if core_ok else '✗ 有 seed 未达（回 [L] 看触发拍与 nP 占空归因）'}"
        "（[D7] 预测：四 seed 全 24/24，P67 跨 seed 先例）")
    first_layers = []
    for li in range(1, len(COND)):
        rc = layer_first[li]["rc"]
        seq = [k for k in ("C", "P", "Q", "H", "S") if rc[k]]
        first_layers.append(f"seed={layer_first[li]['seed']} " + ("→".join(seq) if seq else "无失真"))
    log("  判据3 附 首翻层（逐 seed；全表见 [I]/[J]）：" + "；".join(first_layers))
    log("  判据4 nP/Q 层假块静默峰值（[P]，逐 seed，P 同行复核）：" + "；".join(
        f"seed={COND[li][0]} Q 1−vmax="
        f"{1.0 - max(stats[(g['idx'], li)]['vmax'][nm] for g in GROUPS for nm in Q_NAMES if not g['exp']['Q'][nm]):.6f}"
        for li in range(1, len(COND)))
        + f"  （口径 ≥0.09）最小 {min_margin_all:.6f} " + ("✓" if q5_ok_all and p5_ok_all else "✗")
        + "  ｜ P 复核 " + ("✓" if p5_ok_all else "✗"))
    n_multi = {li: sum(1 for g in GROUPS if len(stats[(g["idx"], li)]["on_blocks"]) >= 2)
               for li in range(len(COND))}
    n_zero = {li: sum(1 for g in GROUPS if len(stats[(g["idx"], li)]["on_blocks"]) == 0)
              for li in range(len(COND))}
    log("  one-hot 破坏（附加）：≥2 块 ON " + "；".join(
        f"seed={COND[li][0]} {n_multi[li]}/24" for li in range(len(COND)))
        + "  ｜ 0 块 ON " + "；".join(f"seed={COND[li][0]} {n_zero[li]}/24"
                                     for li in range(len(COND))))
    log("  判据5 失败组逐 seed 表（组号 + 触发拍 + 归因，见 [L] 每失败格末尾 [归因] 行）：")
    any_f5 = False
    for li in range(1, len(COND)):
        sd = COND[li][0]
        rows = []
        for g in GROUPS:
            s = stats[(g["idx"], li)]
            if s["ok_pred"] and s["one_hot"]:
                continue
            any_f5 = True
            trig = min((t for nm in (s["cmp_bad"] + s["p_bad"] + s["q_bad"]
                                     + s["h_bad"] + s["s_bad"])
                        for t in s["times"].get(NODE[nm], []) if t >= LATE_T), default=None)
            rows.append(f"g{g['idx']:02d} 触发拍 t={trig} 根层={s['root']}")
        log(f"        seed={sd}：{rows if rows else '无'}")
    if not any_f5:
        log("        四 seed 全部 0 失败（判据5 空表）")
    log("  判据6 空白（逐 seed amp=0/0.1）：" + "；".join(
        f"seed={_sd} amp=0 全脑 {blanks[(_sd, 0.0)]['total']:,} 判定层 {blanks[(_sd, 0.0)]['n_touch']}/{N_NEED}"
        f" / amp=0.1 全脑 {blanks[(_sd, 0.1)]['total']:,} 判定层 {blanks[(_sd, 0.1)]['n_touch']}/{N_NEED}"
        for _sd in SEEDS) + "（0.1 档偶发多记不判死，参考 P67 s33）")
    log(f"  判据6 nnz 自检（50 次接线 × +{N_EDGES} 边）{'✓' if nnz_all_ok else '✗'}；"
        f"CSC 回读（50 次 × {N_EDGES} 条）{'✓' if csc_all_ok else '✗'}")
    log(f"  附加  基线 nnz {'✓' if nnz_base_ok else '✗'}  链 {'✓' if ok_chain else '✗'}  "
        f"抑制 {'✓' if ok_inh else '✗'}  CSC {'✓' if ok_csc else '✗'}  "
        f"两两无原生边 {'✓' if pair_free else '✗'}  真空静默 {'✓' if blank0 == 0 else '✗'}")

    ok = gate and nnz_all_ok and csc_all_ok and core_ok
    log("\n" + "═" * 104)
    log(f"[O] 判定：rank-2 全硬化跨 seed 检验"
        f"{'完成（amp=0 回归 + seed=11 复现 + 四 seed 核心判据已测）' if ok else '有未通过项'}")
    parts = []
    for i, (sd, a, _, _) in enumerate(COND):
        if a == 0.0:
            mark = "✓(回归)" if hit_pred[i] == 24 else "✗(回归)"
        elif i == 1:
            mark = "✓(复现)" if hit_pred[i] == 24 else "✗(复现)"
        else:
            mark = "✓(≥22)" if hit_pred[i] >= 22 else "✗(<22 判据3)"
        parts.append(f"s{sd} {hit_pred[i]}/24 {mark}")
    log("    second【判据2/3】 " + "  ".join(parts))
    log("    one-hot        " + "  ".join(f"s{COND[i][0]} {hit_onehot[i]}/24"
                                          for i in range(len(COND))))
    log(f"    最小假块余量【判据4】 {min_margin_all:.6f}（口径 ≥0.09）"
        + (" ✓" if q5_ok_all and p5_ok_all else " ✗"))
    log("    对照（同网络同噪声口径）：P68 无否决 0.05/0.1 = 0/24、0/24；P69 只压 P = 4/24、0/24；"
        "P70 压 P+Q (seed=11) 三档全 24/24 ⇒ 本实验四 seed amp=0.1 "
        + "、".join(f"{hit_pred[li]}/24" for li in range(1, len(COND))))
    log("    首翻层（逐 seed）：" + "；".join(
        f"s{layer_first[li]['seed']} "
        + ("→".join(k for k in ('C', 'P', 'Q', 'H', 'S') if layer_first[li]['rc'][k]) or '无')
        for li in range(1, len(COND)))
        + "  ｜ P68 根 P 24/24、P69 根 Q 23/24 与 24/24 ⇒ 首翻层 P→Q→H/S 再后移即分层证据")
    log("    机制读数：")
    log(f"      - P45/P68 网络原样（12 比较器 + P {W_AND:g} 双连续 / Q {W_SPARSE:g}+{W_AND:g} 混合 / "
        f"OR {W_OR:g}）+ 双层否决（12 nC + 12 nP + Z；Z→n {W_NOT_Z:g}、C→nC {W_NOT_C:g}、"
        f"P→nP {W_NOT_P:g}、n→P/n→Q {W_VETO:g}）= {N_NEED} 节点 {N_EDGES} 边")
    log(f"      - nC 占空：ON 恒 0（满打渐近 {((tonic + GAIN * (W_NOT_Z + W_NOT_C)) + 0.10) / (1 - d):.3f} <1，"
        f"结构保证）/ OFF 每拍放电；恢复 k={k_rec} 拍")
    log(f"      - nP 占空：P ON 恒 0（[D2b] 轨道峰值 {orb_max[0]:.3f}<1，k={k_np} ≥ 周期 {k_p_period}+0.5，"
        "窄缝同 P66 h=13）/ P OFF 每拍放电（v_ss "
        f"{v_np_off:.3f}）；恢复 k={k_np} 拍")
    log(f"      - 噪声单发 +amp、p=0.024/拍/神经元、四 seed {SEEDS} 各自独立噪声流（唯一变量）；"
        f"末窗 t≥{LATE_T} 判 ON")
    log("      - 失效方向单向（只加不减 ⇒ 假 ON 撑破 one-hot）；否决只压不点 ⇒ 不引入新假 ON")
    hr("═")
    log("P71 结束")
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
