"""P68：rank-2 选择网络的噪声基线（P45 原样重建 × 三档噪声；先测现状，不改机制）

结论先行 —— 预期与解析（[D] 段，写进日志、再跑）
--------------------------------------------------------------------
结构：P45 原样 —— 12 比较器（6 对×2 方向，+60/−60/+30）+ 12 P（分支第一级，双连续 0.103）
      + 12 Q（分支第二级，稀疏 0.56 + 连续 0.103 混合）+ 4 H + 4 S（两级 OR，每路 1.6）
      = 44 节点 / 100 边（36 + 48 + 16）。节点池 KCab 独立集 ≈22 < 44 ⇒ 按白名单顺延 T2a
      （P45 已验证：合格 910、贪心 461）。零新自由参数，接线与判定逻辑逐字照抄 p45_second.py。

动力学（已核实）：v_rest=0.772332  d=0.818731  tonic=0.14  gain=0.3  K=1.654997
      单路连续阈 0.137564；v ← v*decay + gain*ΣW*s + tonic
噪声（P39/P42/P63 同口径）：v += (rng.random(n) < noise_hz*dt) * noise_amp，dt=0.020，
      在 update 之后、判 v≥1 之前 ⇒ 单次事件恰加 +amp；noise_hz=1.2 ⇒ p=0.024/拍/神经元；
      run_case 内 reset(seed=11) ⇒ 0.05/0.1 两档噪声事件位置完全相同、只差幅值（可比）
三档：{0, 0.05, 0.1} × 24 排列（{4,8,12,16} 全排列，second=位置第二远）+ 每档空白
      = 72 次刺激仿真 + 3 次空白 ≈ 8–11 分钟；读法末窗 t≥220（STEPS=320）

预期（先验，[I] 实测对照）：
  1) amp=0 ⇒ 24/24 + one-hot 24/24（P45 已验证的回归；不过先查接线 —— 与 P45 逐边对比，
     不跑噪声档）。链外残余 0、nnz 25,583,097、CSC 回读全过。
  2) 0.05 / 0.1 掉档**多于 argmax**（P63 基线：0.05 掉 6/24、0.1 掉 20/24，失败全为双块同点）。
     依据：
     (a) AND 层靶点 3×：argmax 每块 M(4)+A(4)=8 个 AND 节点；rank-2 每块 3 分支 ⇒
         P(12)+Q(12)=24 个 AND 节点，静默余量 <0.06 的「单腿/稀疏单路」靶点数约为 3 倍；
     (b) 每块 3 分支经两级 OR（H→S）汇合：任一分支 Q 假 ON 即点亮整块（1−(1−p)³ ≈ 3p），
         argmax 单支 A 直读 ⇒ 同 p 下块级假 ON 概率 ≈3×；
     (c) 0.1 档 P 层单腿单发即翻（0.9428+0.1=1.0428），晚窗命中 1−(1−0.024)^100≈91%/靶，
         且第 3 位元素的假 P 在配对 C{a}{d} ON 时直通 Q→H→S ⇒ 每组必中；
         argmax 的 M 层同理但只有 4 个靶点。
     预测：0.05 掉 ≥12/24（估 12–16）；0.1 掉 ≈24/24（≥20/24）。
  3) 各层假块静默峰值（解析）：
     P 层单腿（0.103 单路）      v_ss=0.942797  余量 0.057203 → 0.05: 2 连发 / 0.1: 单发即翻
     Q 层稀疏单路（P 跑、C OFF） 峰值 0.953821  余量 0.046179 → 0.05: 单发即翻（+0.05=1.0038）
     Q 层连续单腿（C 跑、P OFF） v_ss=0.942797  余量 0.057203 → 同 P 单腿
     Q 全无 / H / S 无输入 / 比较器 OFF：v_rest=0.772332 余量 0.227668
         → 0.05: 9 连发（p⁹≈2.6e-15，不可能）/ 0.1: 3 连发（p³=1.4e-5，320 拍 ≈4.4e-3/节点，罕见
           但比较器自持 +30 锁存 ⇒ 不可恢复；E 链重触发可级联，空白 0.1 亦可能偶发污染）
  4) 首翻层预测：0.05 ⇒ Q 层稀疏单路先翻（单发），P 单腿 2 连发次之，H/S/比较器不自翻；
     0.1 ⇒ P 层与 Q 层单腿同档首发（均单发），比较器 3 连发罕见。与 argmax（P63 [J]：
     首发 = A 层混合 AND）对比：rank-2 同构首发 = Q 层，但暴露面 3× 且 0.1 档 P 加入首发。
  5) 失效方向单向：噪声只加不减 ⇒ ON 块打不灭，只会假 ON（one-hot 被撑破）；
     唯一假 OFF 路径 = 比较器被 E 链重触发复位（0.1 档，罕见）⇒ 真值块灭 / 0 块 ON。

判据（任务书 7 条）
  1 [D] 先行（本段在任何一次仿真之前写入日志）
  2 amp=0：24/24 + one-hot 24/24（回归；不过先查接线 —— 与 P45 逐边对比，不跑噪声档）
  3 三档准确率表（核心基线）
  4 失败分层：P 层 / Q 层 / OR(H/S) 层 —— 哪个先翻（与 argmax「A 层先翻」对比）
  5 one-hot 破坏（≥2 个 S 同 ON）单独统计
  6 空白三档（判定层是否被自发点火；参考 P67 s33：0.1 档空白可能偶发污染，多记不判死）
  7 nnz 自检、CSC 回读

硬约束：只写 src/build/p68_r2noise.py、results/p68_stdout.txt（stdout 重定向）、
        data/fly-data-r2noise/；不碰其他 data 目录；不改 docs；不 commit；一次写完一次跑完。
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
DR2N = os.path.join(ROOT, "data", "fly-data-r2noise")         # 本次新建（唯一写的数据目录）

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
N_EDGES = 100              # 每组新增边：36（比较器）+ 48（P/Q）+ 16（H/S）
CELL_PRIORITY = ["KCab", "T2a", "T5a", "T3", "pDm8"]   # 类型白名单（KCab 池不足顺延）

# 三档噪声（P52/P55/P57/P60/P61/P62/P63 同口径：hz=1.2 ⇒ p=0.024/拍/神经元）
NOISE = [
    (0.00, 0.0, "零噪声基线（回归档）"),
    (0.05, 1.2, "P57 层1/层3 首失真档（argmax 同档掉 6/24）"),
    (0.10, 1.2, "P39 空白点火档 / P55 训练噪声档（argmax 同档掉 20/24）"),
]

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
NAMES = CMP_NAMES + P_NAMES + Q_NAMES + H_NAMES + S_NAMES           # 44 个新读出节点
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


def run_case(fb, stim_nodes, watch, vw_names, vw_ids):
    """跑 STEPS 步。噪声档必须在调用前设 fb.noise_amp/noise_hz；reset(seed=11) 固定噪声流。
    vmax 在 step() 之后取（放电节点已被归零）⇒ 记录的是「末窗静默峰值」。"""
    fb.gain = float(GAIN)
    fb.reset(seed=11)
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
    os.makedirs(os.path.dirname(os.path.join(ROOT, "results", "p68_stdout.txt")),
                exist_ok=True)

    hr("═")
    log("P68  rank-2 选择网络噪声基线：P45 原样（44 节点/100 边）× 三档噪声 {0, 0.05, 0.1} × 24 排列 + 每档空白")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("先测现状，不改机制；接线与判定逻辑逐字照抄 p45_second.py，噪声口径照抄 p63_argnoise.py")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-r2noise（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DR2N):
        for _ in range(5):
            try:
                shutil.rmtree(DR2N)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-r2noise")
    os.makedirs(DR2N, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DR2N, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DR2N, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DR2N, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DR2N)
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

    # ─────────────────────────────── [B] 选读出节点（P45 判据原样：类型白名单顺延，需 44 个）
    log(f"\n[B] 选 {N_NEED} 个读出节点（与 E/I 无原生边；无自接边；两两无原生边；max|w_out|<0.130）")
    log("    选法说明：44 节点 > KCab 池两两无原生边上限（≈22）⇒ 判据一条不改，")
    log("    类型按白名单顺序尝试（KCab → T2a → T5a → T3 → pDm8），取第一个凑齐的类型")
    with np.load(os.path.join(DR2N, "brain.npz")) as meta:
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
    fb = load_fb(DR2N, "depth20-orig")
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
    log("[D] 预期与解析（写在任何一次仿真之前；已验证权重全部照用，零新自由参数，不改机制）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest={v_rest:.6f}   K=gain/(1-decay)={K:.6f}   单路跨阈 W > {w_single:.6f}")
    log("    结构：P45 原样 —— 12 比较器 + 12 P（双连续 0.103）+ 12 Q（稀疏 0.56 + 连续 0.103）")
    log("          + 4 H + 4 S（两级 OR 每路 1.6）= 44 节点 / 100 边；接线与判定逐字照抄 p45_second.py")
    log("    噪声：v += (rng.random(n) < noise_hz*dt) * noise_amp（dt=0.020，update 后、判阈前）")
    log("          单次事件恰加 +amp；noise_hz=1.2 ⇒ p=0.024/拍/神经元；reset(seed=11) ⇒")
    log("          0.05/0.1 两档噪声事件位置完全相同、只差幅值（可比）；amp=0 档 hz=0（无事件）")
    log("")
    log("    预期1（回归）：amp=0 ⇒ 24/24 + one-hot 24/24。不过先查接线：若不成立，")
    log("        与 P45 逐边对比（[B] 节点表 vs results/p45_second.log 的 ⇒ 行；nnz；CSC 回读），")
    log("        不继续跑噪声档。")
    log("")
    log("    预期2（掉档多于 argmax，依据）：P63 基线 argmax 0.05 掉 6/24、0.1 掉 20/24，失败全为双块同点")
    log("        (a) AND 层靶点 3×：argmax 每块 M(4)+A(4)=8 个 AND 节点；rank-2 每块 3 分支 ⇒")
    log("            P(12)+Q(12)=24 个 AND 节点，余量 <0.06 的单腿/稀疏单路靶点约 3 倍")
    log("        (b) 每块 3 分支经两级 OR（H→S）汇合：任一分支 Q 假 ON 即点亮整块（1−(1−p)³≈3p）；")
    log("            argmax 单支 A 直读 ⇒ 同 p 下块级假 ON 概率 ≈3×")
    log("        (c) 0.1 档 P 层单腿单发即翻（0.9428+0.1=1.0428），晚窗命中 1−(1−0.024)^100≈91%/靶；")
    log("            第 3 位元素的假 P 在配对 C{a}{d} ON 时直通 Q→H→S ⇒ 每组必中（argmax M 仅 4 靶）")
    log("        预测：0.05 掉 ≥12/24（估 12–16）；0.1 掉 ≈24/24（≥20/24）")
    log("        折损项（如实计）：落在真值块分支上的假 ON 不可见（块本就 ON）⇒ 按 3/4 块非真值折算")
    log("")
    peak_sparse = None
    e_coef = GAIN * d ** 12 / (1 - d ** 13)
    v_peak_sparse = v_rest + (GAIN + d * e_coef) * W_SPARSE
    log("    预期3（各层假块静默峰值，解析）：")
    log(f"        P 层单腿（0.103 单路）       v_ss={vss(W_AND):.6f}  余量 {1 - vss(W_AND):.6f}")
    log(f"        Q 层稀疏单路（P 跑、C OFF）  峰值={v_peak_sparse:.6f}  余量 {1 - v_peak_sparse:.6f}")
    log(f"            e = gain*decay^12/(1-decay^13) = {e_coef:.6f}（周期12 轨道）")
    log(f"        Q 层连续单腿（C 跑、P OFF）  v_ss={vss(W_AND):.6f}  余量 {1 - vss(W_AND):.6f}")
    log(f"        Q 全无 / H / S 无输入 / 比较器 OFF：v_rest={v_rest:.6f}  余量 {1 - v_rest:.6f}")
    log(f"        正常 ON：P 双腿 v_ss({2 * W_AND:g})={vss(2 * W_AND):.6f} 周期 {n_fire(2 * W_AND)} 拍；"
        f"比较器自持 v_ss({W_SELF:g})={vss(W_SELF):.2f} ⇒ duty≡1")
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
    log("    连发判据（决定性：n=1 ⇒ 一次事件即翻）；p = hz*dt = 1.2*0.020 = 0.024/拍/神经元")
    log(f"      {'子层':<44s}{'余量':>10s}" + "".join(f"{f'amp={a:g}':>24s}" for a, _, _ in NOISE[1:]))
    rows = [
        ("P 层 单腿 / Q 层 连续单腿（0.103 单路）", 1 - vss(W_AND), "input"),
        ("Q 层 稀疏单路（P 跑、C OFF，周期12 峰值）", 1 - v_peak_sparse, "sparse"),
        ("Q 全无 / H / S 无输入 / 比较器 OFF", 1 - v_rest, "plain"),
    ]
    lay = {}
    for nm, margin, kind in rows:
        cells = []
        for amp, _, _ in NOISE[1:]:
            if kind == "input":
                n = n_cons_input(W_AND, amp)
            elif kind == "plain":
                n = n_cons_plain(amp, v_rest)
            else:
                n = 1 if v_peak_sparse + amp >= 1.0 else None
            if n is None:
                cells.append(f"{'永不':>24s}")
                lay.setdefault(nm, {})[amp] = None
            else:
                cells.append(f"{n:>4d} 发 (p={p_ev ** n:.1e})".rjust(24))
                lay.setdefault(nm, {})[amp] = n
        log(f"      {nm:<44s}{margin:>10.6f}" + "".join(cells))
    log("")
    late_p = 1 - (1 - p_ev) ** (STEPS - LATE_T)
    sparse_p = 1 - (1 - p_ev / 12) ** (STEPS - LATE_T)
    two_p = 1 - (1 - p_ev ** 2) ** (STEPS - LATE_T - 1)
    log(f"    晚窗（t≥{LATE_T}，{STEPS - LATE_T} 拍）单靶命中率：")
    log(f"        单发越阈靶（P/Q 单腿 @0.1、Q 稀疏单路 @0.05 峰拍）1-(1-0.024)^100 = {late_p:.4f}")
    log(f"        Q 稀疏单路 @0.05（命中窗≈周期 12 中峰拍 1 拍）1-(1-0.024/12)^100 = {sparse_p:.4f}")
    log(f"        2 连发靶（P/Q 单腿 @0.05）1-(1-0.024²)^99 = {two_p:.4f}")
    log(f"        3 连发（比较器/H/S @0.1）≈ (320-2)*0.024³ = {(STEPS - 2) * p_ev ** 3:.1e}/节点/全程"
        f"（罕见但比较器锁存不可恢复；E 链重触发可级联 ⇒ 空白 0.1 偶发污染，多记不判死）")
    log("")
    log("    预期4（首翻层）：0.05 ⇒ Q 层稀疏单路先翻（单发），P 单腿 2 连发次之，H/S/比较器不自翻；")
    log("        0.1 ⇒ P 层与 Q 层单腿同档首发（均单发），比较器 3 连发罕见。")
    log("        与 argmax 对比（P63 [J]：首发 = A 层混合 AND）：rank-2 同构首发 = Q 层，")
    log("        但暴露面 3× 且 0.1 档 P 层加入首发 ⇒ 预测 P/Q 同档、组数远超 argmax。")
    log("    预期5（失效方向单向）：噪声只加不减 ⇒ ON 块打不灭，只会假 ON（one-hot 被撑破）；")
    log("        唯一假 OFF 路径 = 比较器被 E 链重触发复位（0.1 档罕见）⇒ 真值块灭 / 0 块 ON。")
    log("    预期6（空白）：amp=0 ⇒ 全 0；0.05 ⇒ 全 0（9 连发不可能）；0.1 ⇒ 全脑噪声点火 ~1.9k")
    log("        （P39/P50 口径），判定层偶发（3 连发 4.4e-3/节点 ×44 ≈ 17% 概率至少一点）")
    log("        —— 多记不判死（参考 P67 s33 事件）。")

    watch_all = E + list(I_LIST) + [NODE[nm] for nm in NAMES]
    vw_ids = [NODE[nm] for nm in NAMES]

    # ─────────────────────────────── [E] 期望表 + 噪声靶（先写，跑之前）
    log("\n" + "═" * 104)
    log("[E] 24 组完整期望表 + 噪声靶（{W,X,Y,Z} 对 {4,8,12,16} 全排列；任何一次运行之前写入）")
    log("═" * 104)
    log("    语义：C_ab ON ⟺ pos(a)>pos(b)（更远=更大）；P{a}{b}=C{b}{a}∧C{a}{c}；")
    log("    Q{a}{b}=P{a}{b}∧C{a}{d}；H{a}=Q{o0}∨Q{o1}；S{a}=H{a}∨Q{o2}；真值 = 位置第二远")
    log("    噪声靶 = 期望 OFF 且余量 <0.06 的节点（单腿/稀疏单路 ⇒ 单发或 2 连发可翻）")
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
    log(f"        P 单腿 {tot_p_single} 个（其中配对 C ON、假 P 可直通 Q→H→S 的 {tot_p_prop} 个）")
    log(f"        Q 稀疏单路 {tot_q_sparse} 个（0.05 单发靶，晚窗命中 {sparse_p:.2f}）／"
        f"Q 连续单腿 {tot_q_cont} 个（0.05 2 连发 {two_p:.2f} / 0.1 单发 {late_p:.2f}）")
    log(f"    预测组失败率（按靶点独立估算，仅供 [I] 对照）：")
    for li, (amp, hz, why) in enumerate(NOISE):
        if amp == 0.0:
            log(f"        amp=0：0（回归档）")
            continue
        if amp == 0.05:
            per_g = 1 - (1 - sparse_p) ** max(tot_q_sparse / 24, 1e-9) \
                * (1 - two_p) ** max((tot_q_cont + tot_p_prop) / 24, 1e-9)
        else:
            per_g = 1 - (1 - late_p) ** max((tot_p_prop + tot_q_cont) / 24, 1e-9) \
                * (1 - sparse_p) ** max(tot_q_sparse / 24, 1e-9)
        log(f"        amp={amp:g}：≈{per_g * 24:.1f}/24（{per_g:.2%}/组；真值块折损未计 ⇒ 下界）")
    log("    判据规模：回归 24+24 ／ 三档 72 ／ 分层 72 ／ one-hot 72 ／ 空白 3 ／ nnz 50 接线 ／ CSC 50 回读")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（已验证值照用不改；本轮零新参数、不改机制）")
    log("═" * 104)
    log(f"    L1 比较器 ×12  W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}   P31/P32/P34/P37 已验证")
    log(f"    L2 P 层每路 {W_AND:g}（双连续源）                P26/P32/P37 已验证（单路 {vss(W_AND):.4f} 静默/双路 {vss(2 * W_AND):.4f} 周期 {n_fire(2 * W_AND)}）")
    log(f"    L3 Q 层 连续路 {W_AND:g} + 稀疏路 {W_SPARSE:g}      P37 F_all 同构")
    log(f"    L4/L5 OR 每路 {W_OR:g}（输入均为周期{12} 稀疏源）   P35/P36 已验证")
    log(f"    噪声      单次事件 +amp（判阈前）；p=0.024/拍/神经元；三档 amp = "
        + " / ".join(f"{a:g}" for a, _, _ in NOISE))
    log(f"    时序      观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数      比较器 12×3=36 + P/Q 12×4=48 + H/S 4×4=16 ⇒ 每组新增 {N_EDGES} 条（全部为新增对）")
    log(f"    节点      {N_NEED} 个（类型 {cell_used}，选法 {how}）")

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
        sz = save_W(DR2N, Wn)
        del Wn
        gc.collect()
        return dict(spec=spec, n_new=n_new, nnz_ok=nnz_ok, sz=sz)

    def load_check(spec, tag):
        fb = load_fb(DR2N, tag)
        bad = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            want = (edge_val(W0, pre, post) or 0.0) + w
            if not (isinstance(got, float) and abs(got - want) < 1e-4):
                bad.append((lab, got, want))
        log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad)}")
        return fb, (not bad), bad

    def stim_run(fb, amp, hz, g, x):
        """一格：设噪声 → 跑 → 记录预测/真值/one-hot/各层失配/末窗/峰值。"""
        fb.noise_amp = float(amp)
        fb.noise_hz = float(hz)
        r = run_case(fb, [E[0]], watch_all, NAMES, vw_ids)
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
                   secs=r["secs"], per_step=r["per_step"], times=r["times"],
                   counts=r["counts"], first=r["first"], exp=x)
        cstr = "".join("█" if meas[k] else "·" for k in CMP_NAMES)
        log(f"     amp={amp:g}  pred={pred if pred else ('多块' if on_blocks else '全灭'):<4s} "
            f"truth={x['truth']}  {'✓' if ok_pred else '✗'}  "
            f"one-hot {'✓' if one_hot else '✗'}  nON={len(on_blocks)}  "
            f"S末窗 {[late[f'S{a}'] for a in LABELS]}  根层={root or '—'}")
        log(f"            C[{cstr}]  全脑 {r['total']:,}  链外残余 {resid:,}  "
            f"E晚窗 {e_late}  耗时 {r['secs']:.1f}s"
            + (f"  失配 C{cmp_bad} P{p_bad} Q{q_bad} H{h_bad} S{s_bad}"
               if (cmp_bad or p_bad or q_bad or h_bad or s_bad) else "  44 节点全对"))
        return rec

    def blank_run(fb, amp, hz, tag):
        """空白格：同接线、不刺激。判定层 = 44 个新节点。"""
        fb.noise_amp = float(amp)
        fb.noise_hz = float(hz)
        r = run_case(fb, [], watch_all, NAMES, vw_ids)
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
        log(f"     ── 空白 amp={amp:g} hz={hz:g}（{tag}）：全脑 {r['total']:,} 发  "
            f"判定层末窗被点着 {n_touch}/44（合计 {b['duty_all']} 发）  "
            f"S 层 {s_touch if s_touch else '∅'}  链外残余 {resid:,}  耗时 {r['secs']:.1f}s")
        if n_touch:
            log(f"        被点着节点：{[nm for nm in NAMES if late[nm]]}")
            log(f"        判定层末窗峰值 " + " ".join(
                f"{nm}={b_v:.3f}" for nm, b_v in r["vmax"].items() if b_v > 0.9))
        return b

    def build_spec(g):
        """P45 原样（逐字照抄 p45_second.py）：12 比较器 + 12 分支两级 AND + 两级 OR。"""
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
    blanks[0] = blank_run(fb, 0.0, 0.0, "g01 接线、不刺激")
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
        and blanks[0]["resid"] == 0
    blank0_ok = (blanks[0]["total"] == 0 and blanks[0]["n_touch"] == 0)
    gate = (hp0 == 24 and ho0 == 24 and resid0_ok and nnz_all_ok and csc_all_ok
            and blank0_ok and ok_csc and pair_free and nnz_base_ok)
    log(f"\n  ⇒ amp=0 回归：second {hp0}/24   one-hot {ho0}/24   "
        f"残余 {'全 0' if resid0_ok else '非 0'}   nnz {'全过' if nnz_all_ok else '有失败'}   "
        f"CSC {'全过' if csc_all_ok else '有失败'}   空白 {'全 0' if blank0_ok else '非 0'}")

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
            diffs = [(nm, NODE[nm], p45m.get(nm)) for nm in NAMES if p45m.get(nm) != NODE[nm]]
            missing = [nm for nm in NAMES if nm not in p45m]
            if missing:
                log(f"    P45 日志缺节点行：{missing}")
            if diffs:
                log(f"    节点表不一致 {len(diffs)} 个（选法/池差异 ⇒ 接线落在不同细胞上）：")
                for nm, ours, theirs in diffs:
                    log(f"      {nm:<6s} 本脚本 #{ours}  P45 #{theirs}")
            else:
                log("    节点表与 P45 完全一致（44/44）✓ ⇒ 问题不在选点")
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
        log("    下一步：与 results/p45_second.log 的 [B] 节点行、[G] 接线行逐边对比；")
        log("    本脚本 build_spec 与 p45_second.py 逐字一致 —— 若节点表一致而仍失败，")
        log("    查 flybrain 版本/数据目录字节一致性（[0] 已验）与 seed。噪声档未跑（按任务书）。")
        hr("═")
        log("P68 终止（amp=0 回归未过，未跑噪声档）")
        return False

    # ═══════════════════════════════ [G3] 阶段B：噪声档 0.05 / 0.1
    log("\n" + "═" * 104)
    log("[G3] 阶段B：噪声档 0.05 / 0.1（amp=0 回归 24/24 已过；每组接线一次、同 fb 跑两档）")
    log("═" * 104)

    wmeta = wire_group(GROUPS[0], full_log=False)
    nnz_all_ok = nnz_all_ok and wmeta["nnz_ok"]
    fb, csc_ok, _ = load_check(wmeta["spec"], "空白 0.05/0.1")
    csc_all_ok = csc_all_ok and csc_ok
    blanks[1] = blank_run(fb, 0.05, 1.2, "g01 接线、不刺激")
    blanks[2] = blank_run(fb, 0.10, 1.2, "g01 接线、不刺激")
    del fb
    gc.collect()

    for g in GROUPS:
        x = g["exp"]
        log(f"\n  ── 组{g['idx']:02d} 噪声档 0.05 / 0.1  "
            f"W=E{g['pos']['W']} X=E{g['pos']['X']} Y=E{g['pos']['Y']} Z=E{g['pos']['Z']}  "
            f"期望真值={x['truth']}  期望唯一 ON = S{x['truth']}  "
            f"靶 P单路 {len(g['targets']['p_single'])} Q稀疏 {len(g['targets']['q_sparse'])} "
            f"Q连续 {len(g['targets']['q_cont'])}")
        wmeta = wire_group(g, full_log=False)
        nnz_all_ok = nnz_all_ok and wmeta["nnz_ok"]
        fb, csc_ok, _ = load_check(wmeta["spec"], f"组{g['idx']:02d} 噪声")
        csc_all_ok = csc_all_ok and csc_ok
        stats[(g["idx"], 1)] = stim_run(fb, 0.05, 1.2, g, x)
        stats[(g["idx"], 2)] = stim_run(fb, 0.10, 1.2, g, x)
        del fb
        gc.collect()

    # ═══════════════════════════════ [H] 结果表（三档 × 24 组）
    log("\n" + "═" * 104)
    log("[H] 结果表（三档 × 24 组：6 比较器 + 4 second 块 + 预测/真值/one-hot + 各块末窗）")
    log("═" * 104)
    hit_pred = {}
    hit_onehot = {}
    for li, (amp, hz, why) in enumerate(NOISE):
        log(f"\n  ── amp={amp:g} hz={hz:g}（{why}）")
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
        log(f"  ⇒ amp={amp:g}：second {hp}/24   one-hot {ho}/24   掉档 {24 - hp}/24")

    # ═══════════════════════════════ [I] 三档准确率表（核心基线）
    log("\n" + "═" * 104)
    log("[I] 三档准确率表（核心基线；✓=second 对且 one-hot；✗pred=second 错；"
        "✗2=≥2 块 ON；✗0=0 块 ON）")
    log("═" * 104)
    hdrl = "".join(f"{f'g{g['idx']:02d}':>5s}" for g in GROUPS)
    log(f"  {'amp':<8s}{hdrl}│{'second':>9s}{'one-hot':>9s}{'掉档':>7s}")
    for li, (amp, hz, why) in enumerate(NOISE):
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
        log(f"  {f'{amp:g}':<8s}{''.join(cells)}│{f'{hit_pred[li]}/24':>9s}"
            f"{f'{hit_onehot[li]}/24':>9s}{24 - hit_pred[li]:>7d}")
    log("\n  对照：argmax 基线（P63，同噪声口径）amp=0.05 掉 6/24、amp=0.1 掉 20/24，失败全为双块同点；")
    log(f"        rank-2 本实测 amp=0.05 掉 {24 - hit_pred[1]}/24、amp=0.1 掉 {24 - hit_pred[2]}/24 ⇒ "
        + ("更多（符合 [D] 预期2 a/b/c）" if (24 - hit_pred[1] > 6 or 24 - hit_pred[2] > 20)
           else "未多于 argmax（如实报，见 [J] 归因）"))
    for li, (amp, hz, why) in enumerate(NOISE):
        fails = [g["idx"] for g in GROUPS
                 if not stats[(g["idx"], li)]["ok_pred"] or not stats[(g["idx"], li)]["one_hot"]]
        log(f"  amp={amp:g} 失败组：{fails if fails else '无'}")

    # ═══════════════════════════════ [J] 失败分层（P / Q / OR(H/S) 哪个先翻）
    log("\n" + "═" * 104)
    log("[J] 失败分层：比较器 / P 层 AND / Q 层混合 AND / OR(H/S) —— 每档根层（首个失配层）分布")
    log("    口径：根层 = C→P→Q→H→S 顺序上第一个出现失配的层（上游全对才算该层「自身先翻」）；")
    log("    「未传导」= 有失配但 second 仍对且 one-hot（假 ON 落在真值块分支或未达 S）")
    log("═" * 104)
    log(f"  {'amp':<7s}{'second':>9s}{'one-hot':>9s} │{'根C':>5s}{'根P':>5s}{'根Q':>5s}"
        f"{'根H':>5s}{'根S':>5s}{'无失配':>7s}{'未传导':>8s} │"
        f"{'P自翻':>7s}{'Q自翻':>7s}{'H自翻':>7s}{'S自翻':>7s}")
    layer_first = {}
    for li, (amp, hz, why) in enumerate(NOISE):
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
        log(f"  {f'{amp:g}':<7s}{f'{hit_pred[li]}/24':>9s}{f'{hit_onehot[li]}/24':>9s} │"
            f"{rc['C']:>5d}{rc['P']:>5d}{rc['Q']:>5d}{rc['H']:>5d}{rc['S']:>5d}"
            f"{rc['none']:>7d}{rc['silent']:>8d} │"
            f"{p_self:>7d}{q_self:>7d}{h_self:>7d}{s_self:>7d}")
        layer_first[amp] = dict(rc=rc, p_self=p_self, q_self=q_self,
                                h_self=h_self, s_self=s_self)
    log("\n  ⇒ 分层判定（与 argmax「A 层先翻」对比）")
    for li, (amp, hz, why) in enumerate(NOISE):
        L = layer_first[amp]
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
            log(f"     amp={amp:g}：44 节点 × 24 组全对（根层全 none）")
        else:
            log(f"     amp={amp:g}：{'；'.join(parts)}；未传导 {rc['silent']} 组")
    a05 = layer_first[0.05]
    a10 = layer_first[0.1]
    log("\n  首发层（[D] 预期4 对照）：")
    if a05["rc"]["Q"] and not a05["rc"]["P"] and not a05["rc"]["C"]:
        log("     amp=0.05 ⇒ Q 层混合 AND 是首发（也是唯一）失真层：比较器与 P 层此刻全对"
            " —— 与 [D] 预期4 一致（Q 稀疏单路 0.9538+0.05 单发即翻）")
    elif a05["rc"]["P"] and a05["rc"]["Q"]:
        log("     amp=0.05 ⇒ P 层与 Q 层同档首发（Q 靠单发、P 靠 2 连发）")
    elif a05["rc"]["C"]:
        log("     amp=0.05 ⇒ 比较器层先翻（前提层失守）—— 超出 [D] 预期（0.05 比较器需 9 连发），"
            "查 E 链重触发/接线")
    else:
        log(f"     amp=0.05 ⇒ 首发层分布 C{a05['rc']['C']}/P{a05['rc']['P']}/Q{a05['rc']['Q']}"
            f"/H{a05['rc']['H']}/S{a05['rc']['S']}（如实报）")
    if a10["rc"]["C"]:
        log(f"     amp=0.1 ⇒ 比较器层也被点着 {a10['rc']['C']} 组（前提层失守，锁存不可恢复；"
            "E 链 3 连发级联是候选路径）")
    elif a10["rc"]["P"] and a10["rc"]["Q"]:
        log("     amp=0.1 ⇒ P 层与 Q 层同档首发（均单发即翻），比较器层无失守 —— "
            "与 [D] 预期4 一致")
    else:
        log(f"     amp=0.1 ⇒ 首发层分布 C{a10['rc']['C']}/P{a10['rc']['P']}/Q{a10['rc']['Q']}"
            f"/H{a10['rc']['H']}/S{a10['rc']['S']}（如实报）")
    log(f"     与 argmax（P63 [J]：首发 = A 层混合 AND，0.05 仅 A、0.1 A+M）对比：")
    log(f"        rank-2 同构首发 = Q 层（A 的分支级对应物）；暴露面 P+Q=24 vs M+A=8（3×）；")
    log(f"        0.05 档根 P {a05['rc']['P']} 组、0.1 档根 P {a10['rc']['P']} 组"
        f"（argmax 同档首发仅 A 层，M 层未先翻 —— 见任务书「A 层先翻」）"
        f"—— P 层加入首发即 rank-2 多出的暴露面")
    log(f"        实测掉档：0.05 {24 - hit_pred[1]}/24 vs argmax 6/24；"
        f"0.1 {24 - hit_pred[2]}/24 vs argmax 20/24")

    # ═══════════════════════════════ [K] one-hot 破坏统计
    log("\n" + "═" * 104)
    log("[K] one-hot 破坏统计（≥2 个 S 同 ON 单独统计；0 块 ON 也列）")
    log("═" * 104)
    for li, (amp, hz, why) in enumerate(NOISE):
        multi = [g["idx"] for g in GROUPS if len(stats[(g["idx"], li)]["on_blocks"]) >= 2]
        zero = [g["idx"] for g in GROUPS if len(stats[(g["idx"], li)]["on_blocks"]) == 0]
        log(f"  amp={amp:g}：≥2 块 ON {len(multi):>2d}/24 组 {multi if multi else ''}")
        log(f"           0 块 ON   {len(zero):>2d}/24 组 {zero if zero else ''}")
        for gi in multi:
            s = stats[(gi, li)]
            g = GROUPS[gi - 1]
            falses = [a for a in LABELS
                      if s["meas"][f"S{a}"] and not g["exp"]["S"][f"S{a}"]]
            log(f"      g{gi:02d} amp={amp:g} ON 块 {s['on_blocks']}（真值 {s['truth']}）"
                f"  假块 {falses}  S末窗 {[s['late'][f'S{a}'] for a in LABELS]}  根层 {s['root']}  "
                f"E晚窗 {s['e_late']}")
    log("\n  假 ON 块的分支归因（假 S 由哪个分支的 Q/H 喂起来）：")
    n_attr = 0
    for li, (amp, hz, why) in enumerate(NOISE):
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
                    log(f"      g{g['idx']:02d} amp={amp:g} {k} 假 ON：喂起分支 "
                        f"{src if src else '（上游期望本身 ON？查期望表）'}  "
                        f"末窗 {s['late'][k]}  末窗静默峰值 {s['vmax'][k]:.6f}（v_rest {v_rest:.6f}）"
                        f"  峰值+amp={s['vmax'][k] + amp:.6f}  "
                        f"{'单发越阈' if s['vmax'][k] + amp >= 1.0 else '需连发'}"
                        f"  根层 {s['root']}")
    if not n_attr:
        log("      无假 ON 块。")

    # ═══════════════════════════════ [L] 失败格详查
    log("\n" + "═" * 104)
    log("[L] 失败格详查（second 错或非 one-hot；逐层归因 + 逐拍头/末 30）")
    log("═" * 104)
    any_fail = False
    for li, (amp, hz, why) in enumerate(NOISE):
        for g in GROUPS:
            s = stats[(g["idx"], li)]
            if s["ok_pred"] and s["one_hot"]:
                continue
            any_fail = True
            x = g["exp"]
            log(f"\n    ⚠ g{g['idx']:02d} amp={amp:g}  W=E{g['pos']['W']} X=E{g['pos']['X']} "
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
                log(f"      层2 {nm}#{NODE[nm]}：期望 {onoff(x['P'][nm])} 实测 {onoff(s['meas'][nm])}  "
                    f"输入 C{b}{a}={onoff(i1)} C{a}{c}={onoff(i2)}  "
                    f"末电位 {s['v_end'][nm]:.6f}  末窗静默峰值 {s['vmax'][nm]:.6f}（单腿 {vss(W_AND):.6f}）"
                    f"  峰值+amp={s['vmax'][nm] + amp:.6f}  "
                    f"{'单发越阈' if s['vmax'][nm] + amp >= 1.0 else '需连发'}  末窗 {s['late'][nm]}")
                if s["meas"][nm] and not x["P"][nm]:
                    log("           判断：输入未全 ON 却点亮 ⇒ 噪声单发/连发打穿单腿静默（不调参）")
                elif i1 and i2 and not s["meas"][nm]:
                    log(f"           判断：双输入 ON 但静默 ⇒ 0.103 权重窗口问题（末电位 {s['v_end'][nm]:.4f}）")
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
                    f"（稀疏单路 {v_peak_sparse:.6f} / 连续单腿 {vss(W_AND):.6f}）  "
                    f"峰值+amp={s['vmax'][nm] + amp:.6f}  "
                    f"{'单发越阈' if s['vmax'][nm] + amp >= 1.0 else '需连发'}  "
                    f"末窗 {s['late'][nm]}  间隔 {gaps_of(s['times'][NODE[nm]])}")
                if s["meas"][nm] and not x["Q"][nm]:
                    log("           判断：分支三文字未全真却点亮 ⇒ 噪声打穿单腿静默（稀疏单路 0.9538 "
                        "在 0.05 即单发越阈 / 连续单腿在 0.1 单发越阈）")
                elif n_on == 2 and not s["meas"][nm]:
                    log(f"           判断：双输入 ON 但未点火 ⇒ 0.56/0.103 权重窗口问题（末电位 {s['v_end'][nm]:.4f}）")
                elif n_on == 1 and not s["meas"][nm]:
                    log("           判断：单路静默（0.9428/峰值 0.9538 档）—— 上游只到一路 ⇒ 回看层2")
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
            trace_bits(s, f"g{g['idx']:02d} amp={amp:g}（{len(trace_names)} 节点）", trace_names)
            log(f"      全脑 {s['total']:,}  链外残余 {s['resid']:,}  E 晚窗 {s['e_late']}  "
                f"（amp={amp:g} 空白本底见 [M]）")
    if not any_fail:
        log("    无失败格：三档 24 组全部 second 正确且 one-hot。")

    # ═══════════════════════════════ [M] 空白对照三档
    log("\n" + "═" * 104)
    log("[M] 空白对照三档（同一 g01 接线、不刺激；判定层 = 44 个新节点）")
    log("═" * 104)
    log(f"  {'amp':<7s}{'全脑放电':>10s}{'判定层被点着':>13s}{'判定层末窗发数':>15s}"
        f"{'S 层被点着':>12s}{'末窗峰值(max over 44)':>22s}{'链外残余':>10s}")
    for li, (amp, hz, why) in enumerate(NOISE):
        b = blanks[li]
        vmaxall = max(b["vmax"].values())
        log(f"  {f'{amp:g}':<7s}{b['total']:>10,d}{f'{b['n_touch']}/44':>13s}"
            f"{b['duty_all']:>15d}{str(b['s_touch'] if b['s_touch'] else '∅'):>12s}"
            f"{vmaxall:>22.6f}{b['resid']:>10,d}")
        if b["n_touch"]:
            log(f"          被点着节点（判定层内）：{[nm for nm in NAMES if b['late'][nm]]}")
            log(f"          E 发 {b['e_sum']}、I 发 {b['i_sum']}（E 晚窗 >0 ⇒ 链被噪声自发重触发的证据）")
    log("\n  读法：amp=0 空白必须全 0（回归的一部分）；amp=0.05 空白预期全 0（单发 0.05 从 v_rest "
        "需 9 连发）；")
    log("        amp=0.1 全脑自发放电是 P39/P50 已记录的脑内噪声点火（量级 ~1.9k/320 步）；")
    log("        判定层被点着 = 该档噪声不经刺激就翻转选择网络（参考 P67 s33：0.1 档空白偶发污染，")
    log("        多记不判死 —— 只要 amp=0 空白全 0、噪声档空白不进准确率统计即可）。")

    # ═══════════════════════════════ [N] 判据汇总
    log("\n" + "═" * 104)
    log("[N] 判据汇总")
    log("═" * 104)
    log("  判据1 [D] 先行：✓（[D]/[E]/[F] 全部写在 [G] 首次运行之前，见文件时间序）")
    log(f"  判据2 amp=0 回归：second {hp0}/24  one-hot {ho0}/24  "
        f"{'✓' if hp0 == 24 and ho0 == 24 else '✗（已触发 [G2] 接线诊断）'}"
        f"   残余 {'全 0' if resid0_ok else '非 0'}  空白 {'全 0' if blank0_ok else '非 0'}")
    log("  判据3 三档准确率（核心基线）：" + "；".join(
        f"amp={a:g} second {hit_pred[i]}/24 one-hot {hit_onehot[i]}/24"
        for i, (a, _, _) in enumerate(NOISE)))
    first_layers = []
    for a in (0.05, 0.1):
        rc = layer_first[a]["rc"]
        seq = [k for k in ("C", "P", "Q", "H", "S") if rc[k]]
        first_layers.append(f"amp={a:g} " + ("→".join(seq) if seq else "无失真"))
    log("  判据4 失败分层（根层顺序）：" + "；".join(first_layers)
        + "  ｜ 对比 argmax = A 层先翻（P63 [J]）")
    n_multi = {a: sum(1 for g in GROUPS if len(stats[(g["idx"], i)]["on_blocks"]) >= 2)
               for i, (a, _, _) in enumerate(NOISE)}
    n_zero = {a: sum(1 for g in GROUPS if len(stats[(g["idx"], i)]["on_blocks"]) == 0)
              for i, (a, _, _) in enumerate(NOISE)}
    log("  判据5 one-hot 破坏：≥2 块 ON " + "；".join(
        f"amp={a:g} {n_multi[a]}/24" for a, _, _ in NOISE)
        + "  ｜ 0 块 ON " + "；".join(f"amp={a:g} {n_zero[a]}/24" for a, _, _ in NOISE))
    log("  判据6 空白三档：" + "；".join(
        f"amp={blanks[i]['amp']:g} 全脑 {blanks[i]['total']:,} 判定层 {blanks[i]['n_touch']}/44"
        for i in range(3)) + "（0.1 档偶发多记不判死）")
    log(f"  判据7 nnz 自检（50 次接线 × +{N_EDGES} 边）{'✓' if nnz_all_ok else '✗'}；"
        f"CSC 回读（50 次 × 100 条）{'✓' if csc_all_ok else '✗'}")
    log(f"  附加  基线 nnz {'✓' if nnz_base_ok else '✗'}  链 {'✓' if ok_chain else '✗'}  "
        f"抑制 {'✓' if ok_inh else '✗'}  CSC {'✓' if ok_csc else '✗'}  "
        f"两两无原生边 {'✓' if pair_free else '✗'}  真空静默 {'✓' if blank0 == 0 else '✗'}")

    ok = gate and nnz_all_ok and csc_all_ok
    log("\n" + "═" * 104)
    log(f"[O] 判定：rank-2 噪声基线测量{'完成（amp=0 回归成立，三档基线已测）' if ok else '有未通过项'}")
    log(f"    second【核心】 " + "  ".join(f"amp={a:g} {hit_pred[i]}/24"
                                          for i, (a, _, _) in enumerate(NOISE)))
    log(f"    one-hot       " + "  ".join(f"amp={a:g} {hit_onehot[i]}/24"
                                          for i, (a, _, _) in enumerate(NOISE)))
    log(f"    对照 argmax（P63）：0.05 掉 6/24、0.1 掉 20/24 ⇒ rank-2 掉 "
        f"{24 - hit_pred[1]}/24、{24 - hit_pred[2]}/24")
    log("    机制读数：")
    log(f"      - 12 比较器（+60/−60/+30 已验证）+ 分支两级 AND（P {W_AND:g} 双连续 / "
        f"Q {W_SPARSE:g}+{W_AND:g} 混合）+ 两级 OR（H/S 每路 {W_OR:g}）= 44 节点 {N_EDGES} 边")
    log(f"      - 噪声单发 +amp、p=0.024/拍/神经元、seed=11 同流可比；末窗 t≥{LATE_T} 判 ON")
    log("      - 失效方向单向（只加不减 ⇒ 假 ON 撑破 one-hot）；假 OFF 仅比较器复位路径")
    hr("═")
    log("P68 结束")
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
