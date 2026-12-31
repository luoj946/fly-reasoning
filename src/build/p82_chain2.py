"""P82：两级推断串联 —— 把「推断出来的结论」再当作下一级推断的输入

结构（一句话）
--------------------------------------------------------------------
第一级（两条独立推断链）：
    X1 = 比较器(E[a], E[b])              ⇒ ON ⟺ a>b
    X2 = 比较器(E[b], E[c])              ⇒ ON ⟺ b>c
    X3 = X1 ∧ X2（双连续源，每路 0.103）  ⇒ ON ⟺ a>b ∧ b>c，语义「a>c」
    X4 = 比较器(E[c], E[d])              ⇒ ON ⟺ c>d
    X5 = 比较器(E[d], E[e])              ⇒ ON ⟺ d>e
    X6 = X4 ∧ X5（双连续源，每路 0.103）  ⇒ ON ⟺ c>d ∧ d>e，语义「c>e」
    ★ X3 与 a、c 零边；X6 与 c、e 零边（结论只由前提合成）
第二级（推断喂推断）：
    X7 = X3 ∧ X6（双稀疏源，每路 0.59）   ⇒ 语义「a>c ∧ c>e」⇒ 蕴含 a>e
    ★★ X7 与 a、e 之间零边（本条的核心断言）

结论先行 —— 语义推演（先写日志，再跑）
--------------------------------------------------------------------
[D1] 逻辑推演
     X7 ON ⟺ (a>b ∧ b>c) ∧ (c>d ∧ d>e)  ⇒  a>b>c>d>e  ⇒  a>e          （soundness：传递性）
     但反向不成立：a>e ⇏ X7 ON。反例 T4 (a,b,c,d,e)=(19,5,16,12,3)：
         a>e 为真（19>3），而 b<c（5<16）⇒ X3 OFF ⇒ X7 OFF。
     ⇒ 期望表必须由「四条相邻前提 a>b、b>c、c>d、d>e 是否全真」逐条推出，
       绝不可由 a>e 推出 X7。X7 严格强于 a>e。
     真值链：X3 = P1∧P2，X6 = P3∧P4，X7 = X3∧X6 = X3∧X6（四个前提全真才 ON）。
     可达性（P37 已证）：任一条相邻前提为假 ⇒ 对应的 X3 或 X6 必 OFF ⇒ X7 OFF。

[D2] 双稀疏 AND 权重推导（本拓扑复算；不搜索）
     第二级的两个输入 X3、X6 都是「双连续 AND」的输出，各自为周期 12 的稀疏脉冲
     （v_ss(2*0.103)=1.113262 >1，n_fire=12；占空 1/12≈8.3%）。
     门限口径：两个脉冲都在同一拍到达才算注入；只有一路到达必须静默。
     设 u_n = 第 n 个重合拍「拍内更新后」的膜电位。两次重合之间隔 12 拍：
         a1 = tonic*(1-d^12)/(1-d)            12 拍内 tonic 累积（不含拍内 decay）
         u_{n+1} = d*(u_n*d^12 + a1) + tonic + k*gain*W      k=重合腿数
     不动点 u* = (d*a1 + tonic + k*gain*W)/(1-d^13)
       点火（k=2）：u*(2W) ≥ 1  ⇒  W ≥ (1-d^13 - d*a1 - tonic)/(2*gain) = 下界
       静默（k=1）：u*(W)  < 1  ⇒  W < (1-d^13 - d*a1 - tonic)/gain     = 上界
     本拓扑数值（d=0.818731、tonic=0.14、gain=0.3）：
         d^12=0.090692、d^13=0.074256、a1=0.702310、d*a1+tonic=0.715060
         ⇒ 窗口 [0.351142, 0.702284)，取 0.59
     对照：P44 报的双稀疏窗口 [0.496221, 0.690048)（口径更严，按「冷启动第一个重合拍
     即须点火」处理）。0.59 同时落在两个窗口内，故取 0.59 满足两套口径。
     一级的混合腿窗口（一路连续 + 一路稀疏）为 [0.424596, 0.702518)，那是 P81 的口径，
     与本次双稀疏腿不是同一口径 —— 不沿用（P30/P37 教训）。

[D3] 相位对齐（双稀疏 AND 的隐含前提）
     X3 的脉冲相位由它「两路同时 ON 的时刻」决定：X1 于 t≈a 起恒 ON、X2 于 t≈b 起恒 ON
     ⇒ X3 的驱动起点 = max(a,b) = a（因 a>b）；同理 X6 的驱动起点 = max(c,d) = c。
     两条链动力学完全相同 ⇒ 相位差 = (a−c) 的链上时间差。
     若 X3、X6 的脉冲重合拍不存在，则 X7 恒静默（不是权重问题，是相位问题）。
     ⇒ 组位置选取遵守两条结构约束：
        (i)  a − c = 12（相位差为整周期，任何整数级联延迟下都同相）
        (ii) (a−b) = (c−d)（两链的「单腿预热段」等长 ⇒ 瞬态长度相同）
     T1=(19,16,7,4,3)、T2R=(18,16,6,4,3) 满足；负例组无需求（X7 本就应 OFF），
     但脚本仍打印 (lock(X3)−lock(X6)) mod 12 作为相位证据。

[D4] X7 与 E[a]、E[e] 零边（结构断言，不是观察）
     X7 的唯一入边来自 X3、X6；X3 的唯一入边来自 X1、X2；X6 的唯一入边来自 X4、X5；
     E[a] 只进 X4 前的 X1、E[e] 只进 X5。读出节点选取时强制「与 E/I 链节点无原生边」。
     ⇒ 每组对接线后的 W 断言：W[E[a],X7]、W[X7,E[a]]、W[E[e],X7]、W[X7,E[e]] 全 None
     ⇒ 另对全部 20 个 E 节点做 40 条零边全查（X7 与整条链无任何边）
     ⇒ 再加 8 条：X3↔E[a]、X3↔E[c]、X6↔E[c]、X6↔E[e] 双向（第一级也零边）
     逻辑注记：X7 ON ⇒ a>e（必要且严格强）；a>e ⇏ X7 ON。

[E] 期望表（5 组矩阵 + 1 次 T2 修复；先落日志再跑）
    组    a  b  c  d  e │ a>b b>c c>d d>e │ X1 X2 X3 X4 X5 X6 │ X7 │ a>e │ 角色
    T1   19 16  7  4  3 │  T   T   T   T  │ T  T ON T  T ON  │ ON │  T  │ 四条相邻前提全真
    T2    6 15 18 16  3 │  F   F   T   T  │ F  F OFF T  T ON │ OFF│  T  │ 第一级假 b<c
    T3   18 12  8  4  6 │  T   T   T   F  │ T  T ON T  F OFF│ OFF│  T  │ 第二级假 d<e
    T4   19  5 16 12  3 │  T   F   T   T  │ T  F OFF T  T ON │ OFF│  T  │ 中间断：a>e 真而 X7 OFF ★
    T5    4 10  6 14 12 │  F   T   F   T  │ F  T OFF F  T OFF│ OFF│  F  │ 双链各断一条
    T2R  18 16  6  4  3 │  T   T   T   T  │ T  T ON T  T ON  │ ON │  T  │ T2 修复：换位置
    （T2 的 c=18 已到链尾，无法在其上再取 b>18 ⇒ 修复同时更换第一级位置；
      T2R 满足 [D3] 的两条相位约束，X6 也由四项全真位置给出）

判据
  1 [D] 先行（逻辑推演 / 双稀疏窗口 / 相位约束 / 零边清单 / 期望表）—— [D][E] 在 [G] 之前写入
  2 第一级判定：X3 5/5、X6 5/5（含 X1/X2/X4/X5 各 5/5）
  3 核心：X7 与「四条相邻前提全真」一致 5/5
  4 X7 与 a、e 零边 4/4 × 6 组，且 X7 vs 全部 E 双向零边 40×6
  5 T4 严格性：a>e 为真而 X7 OFF
  6 链外残余 0、nnz 自检、空白不刺激全 0
  7 T2R：换位置后 X7 翻 ON

失配则分层判：第一级错（比较器 / 0.103）/ 第二级错（双稀疏窗口 0.59 / 相位未对齐）/
逻辑推演错。不调参搜索；权重只允许按解析重算一次（写依据）。

硬约束：只写 src/build/p82_chain2.py、results/p82_stdout.txt、data/fly-data-chain2/；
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")            # 原件（只读）
DCH2 = os.path.join(ROOT, "data", "fly-data-chain2")            # 本次新建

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
W_SPARSE_MIX = 0.56        # 一级混合腿口径（P81，只作对照打印，本次不用）
W_SPARSE2 = 0.59           # 二级双稀疏腿：[D2] 解析窗口 + P44 窗口的交集

BASE_NNZ = 25582997
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 7 个新建读出节点：第一级 6 + 第二级 1
NAMES = ["X1", "X2", "X3", "X4", "X5", "X6", "X7"]

GROUPS = [
    dict(tag="T1",  a=19, b=16, c=7,  d=4,  e=3,
         role="四条相邻前提全真（相位：a−c=12、(a−b)=(c−d)=3）"),
    dict(tag="T2",  a=6,  b=15, c=18, d=16, e=3,
         role="第一级假（b<c ⇒ X1/X2 全 OFF ⇒ X3 OFF）"),
    dict(tag="T3",  a=18, b=12, c=8,  d=4,  e=6,
         role="第二级假（d<e ⇒ X5 OFF ⇒ X6 OFF）"),
    dict(tag="T4",  a=19, b=5,  c=16, d=12, e=3,
         role="中间断：a>b 真、b>c 假 ⇒ X3 OFF；c>d、d>e 真 ⇒ X6 ON；a>e 真 ★严格性"),
    dict(tag="T5",  a=4,  b=10, c=6,  d=14, e=12,
         role="双链各断一条（a<b、c<d）⇒ 全 OFF"),
    dict(tag="T2R", a=18, b=16, c=6,  d=4,  e=3,
         role="T2 修复：换位置让第一级成立 ⇒ X7 应翻 ON"),
]

SUB_MAIN = ["T1", "T2", "T3", "T4", "T5"]
SUB_REPAIR_ON = ["T2R"]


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
def expect_row(g):
    """由语义逐组算出期望；不读任何实测。
       四条相邻前提：p1=a>b、p2=b>c、p3=c>d、p4=d>e
       X1=p1、X2=p2、X3=X1∧X2；X4=p3、X5=p4、X6=X4∧X5；X7=X3∧X6
       注意：X7 只由四条相邻前提决定，与 a>e 无直接关系（a>e 只是必要条件）。"""
    p1 = g["a"] > g["b"]
    p2 = g["b"] > g["c"]
    p3 = g["c"] > g["d"]
    p4 = g["d"] > g["e"]
    x3 = bool(p1 and p2)
    x6 = bool(p3 and p4)
    x7 = bool(x3 and x6)
    return dict(X1=p1, X2=p2, X3=x3, X4=p3, X5=p4, X6=x6, X7=x7,
                P=(p1, p2, p3, p4), ae=bool(g["a"] > g["e"]))


def onoff(x):
    return "ON " if x else "OFF"


# ────────────────────────────────────────────────────────── 主流程
def main():
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)

    hr("═")
    log("P82  两级推断串联：X3=(a>c 的推断)、X6=(c>e 的推断) ⇒ X7 = X3∧X6（语义 a>c ∧ c>e ⇒ a>e）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("在 P81（推断事实当前提，X3 与 a/c 零边 320/320）基础上，把第二级也做成推断：推断喂推断")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-chain2（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DCH2):
        for _ in range(5):
            try:
                shutil.rmtree(DCH2)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-chain2")
    os.makedirs(DCH2, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DCH2, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DCH2, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DCH2, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DCH2)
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
    with np.load(os.path.join(DCH2, "brain.npz")) as meta:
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
    # 第一级 6 个节点同时放电（X1..X6 在真组里全是 duty-1 连续）⇒ 按「出权最小优先」挑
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
    log(f"    {len(NODE)} 节点 native max|w_out| 之和 {sum(wmax_out.get(c, 0.0) for c in NODE.values()):.6f}"
        f"（逐个 firing 的最坏叠加仍由残余实测兜底）")
    X1n, X2n, X3n = NODE["X1"], NODE["X2"], NODE["X3"]
    X4n, X5n, X6n = NODE["X4"], NODE["X5"], NODE["X6"]
    X7n = NODE["X7"]

    # ─────────────────────────────── [C] 加载 / 静息 / 空白
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平 + 空白")
    fb = load_fb(DCH2, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank:,}  {'✓ 基线静默' if blank == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[X7n]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[X7] {v_meas:.6f}")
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
    log("    [D1] 逻辑推演（关键：期望表按「四条相邻前提」推，不按 a>e 推）")
    log("        X3 = (a>b) ∧ (b>c)          语义「a>c」，与 a、c 零边")
    log("        X6 = (c>d) ∧ (d>e)          语义「c>e」，与 c、e 零边")
    log("        X7 = X3 ∧ X6     ⟺ (a>b ∧ b>c) ∧ (c>d ∧ d>e)")
    log("        soundness：X7 ON ⇒ a>b>c>d>e ⇒ a>e（传递性）")
    log("        严格性：a>e ⇏ X7 ON。反例（T4 组 a,b,c,d,e = 19,5,16,12,3）：")
    log("             a>e（19>3）为真，但 b<c（5<16）⇒ X3 OFF ⇒ X7 OFF。")
    log("        ⇒ X7 严格强于「直接比较 a 与 e」；期望表逐条由四条相邻前提合成。")
    log("        可达性：任一条相邻前提为假 ⇒ 相应 X3/X6 必 OFF ⇒ X7 必 OFF（无其它路径）")
    log("")
    log("    [D2] 第一级（双连续 AND）：X3 = X1∧X2、X6 = X4∧X5，每路 W_AND")
    log(f"        W_SET={W_SET:+g}  W_RST={W_RST:+g}  W_SELF={W_SELF:+g}（P31/P32/P34 已验证）")
    log(f"        单路 v_ss({W_AND:g})={vss(W_AND):.6f} <1 静默；双路 v_ss({2 * W_AND:g})="
        f"{vss(2 * W_AND):.6f} >1 点火")
    log(f"        ⇒ X3、X6 一旦成立即周期 n_fire={n_fire(2 * W_AND)} 的稀疏脉冲（占空 "
        f"{100 / n_fire(2 * W_AND):.1f}%）—— 这就是第二级要吃的输入")
    log("")
    log("    [D3] 第二级（双稀疏 AND）：X7 = X3 ∧ X6，输入是两个周期 12 脉冲源")
    log("        口径：只有两路脉冲在同一拍到达才注入；单路到达必须静默（否则无法区分 AND）")
    d12 = d ** 12
    d13 = d ** 13
    a1 = tonic * (1 - d12) / (1 - d)
    base = d * a1 + tonic
    lower2 = (1 - d13 - base) / (2 * GAIN)
    upper2 = (1 - d13 - base) / GAIN
    log(f"        重合拍递推（间隔 12 拍）：u_(n+1) = d*(u_n*d^12 + a1) + tonic + k*gain*W，k=重合腿数")
    log(f"            d^12={d12:.6f}  d^13={d13:.6f}  a1=tonic*(1-d^12)/(1-d)={a1:.6f}")
    log(f"            d*a1 + tonic = {base:.6f}   不动点 u* = ({base:.6f} + k*{GAIN:g}*W)/{1 - d13:.6f}")
    log(f"        点火（k=2）：u*≥1  ⇒  W ≥ {lower2:.6f}")
    log(f"        静默（k=1）：u*<1  ⇒  W < {upper2:.6f}")
    log(f"        ⇒ 本拓扑解析窗口 [{lower2:.6f}, {upper2:.6f})；P44 报的双稀疏窗口为 "
        f"[0.496221, 0.690048)")
    win2_ok = (lower2 <= W_SPARSE2 < upper2)
    log(f"        取 W_SPARSE2={W_SPARSE2:g}：在解析窗口内 {'✓' if win2_ok else '✗'}；"
        f"在 P44 窗口内 {'✓' if 0.496221 <= W_SPARSE2 < 0.690048 else '✗'}")
    u2 = (base + 2 * GAIN * W_SPARSE2) / (1 - d13)
    u1 = (base + GAIN * W_SPARSE2) / (1 - d13)
    log(f"        余量：双路不动力点 u*={u2:.6f}（≥1，{u2 - 1:+.6f}）；"
        f"单路不动点 u*={u1:.6f}（<1，{u1 - 1:+.6f}）")
    log(f"        对照（一级混合腿口径，本次不用）："
        f"W_SPARSE_MIX={W_SPARSE_MIX:g} 属窗口 [0.424596, 0.702518)，与双稀疏腿不是同一口径")
    log("")
    log("    [D4] 相位对齐（双稀疏 AND 的隐含前提）")
    log("        X3 的驱动起点 = max(a,b) = a（因 a>b）；X6 的驱动起点 = max(c,d) = c（因 c>d）")
    log("        两链动力学相同 ⇒ 相位差由 (a−c) 决定；重合拍存在 ⟺ (lock(X3)−lock(X6)) ≡ 0 (mod 12)")
    log("        ⇒ 位置选取遵守：(i) a−c = 12（整周期）；(ii) (a−b) = (c−d)（预热段等长）")
    log("           T1=(19,16,7,4,3)、(T2R)=(18,16,6,4,3) 满足；运行后仍打印实测相位差作为证据")
    log("")
    log("    [D5] X7 与 E[a]、E[e] 零边（结构断言，不是观察）")
    log("        X7 入边只有 X3、X6；X3 入边只有 X1、X2；X6 入边只有 X4、X5；")
    log("        E[a] 只进 X1 的置位端，E[e] 只进 X5 的复位端；读出节点与 E/I 链无原生边")
    log("        ⇒ 每组对接线后的 W 逐条断言 4 条：W[E[a],X7]、W[X7,E[a]]、W[E[e],X7]、W[X7,E[e]] = None")
    log("        ⇒ 另对全部 20 个 E 节点做 40 条全查（X7 与整条链无任何边）")
    log("        ⇒ 再加 8 条：X3↔E[a]、X3↔E[c]、X6↔E[c]、X6↔E[e] 双向（第一级也零边）")
    log("        逻辑注记：X7 ON ⇒ a>e；a>e ⇏ X7 ON ⇒ 结论是在两个中间节点上「合成」出来的")

    # ─────────────────────────────── [E] 期望表（先写，跑之前）
    log("\n" + "═" * 104)
    log("[E] 期望表：5 组矩阵 + 1 次 T2 修复（由 [D] 逐组算出，在任何一次运行之前写入）")
    log("═" * 104)
    log("")
    log("  ── 前提层（四条相邻比较，全部由 E 链位置直接决定）")
    log(f"  {'组':<6s}{'a':>3s}{'b':>3s}{'c':>3s}{'d':>3s}{'e':>3s} │"
        f"{'a>b':>5s}{'b>c':>5s}{'c>d':>5s}{'d>e':>5s} │  角色")
    for g in GROUPS:
        x = expect_row(g)
        g["exp"] = x
        p = x["P"]
        log(f"  {g['tag']:<6s}{g['a']:>3d}{g['b']:>3d}{g['c']:>3d}{g['d']:>3d}{g['e']:>3d} │"
            f"{('T' if p[0] else 'F'):>5s}{('T' if p[1] else 'F'):>5s}"
            f"{('T' if p[2] else 'F'):>5s}{('T' if p[3] else 'F'):>5s} │  {g['role']}")
    log("")
    log("  ── 第一级（两条推断链，各自零边到自己的首尾）")
    log(f"  {'组':<6s}{'X1(a>b)':>9s}{'X2(b>c)':>9s}{'X3':>6s}{'语义a>c':>9s} │"
        f"{'X4(c>d)':>9s}{'X5(d>e)':>9s}{'X6':>6s}{'语义c>e':>9s}")
    for g in GROUPS:
        x = g["exp"]
        log(f"  {g['tag']:<6s}{onoff(x['X1']):>9s}{onoff(x['X2']):>9s}{onoff(x['X3']):>6s}"
            f"{('真' if x['X3'] else '假'):>9s} │"
            f"{onoff(x['X4']):>9s}{onoff(x['X5']):>9s}{onoff(x['X6']):>6s}"
            f"{('真' if x['X6'] else '假'):>9s}")
    log("")
    log("  ── 第二级（推断喂推断）")
    log(f"  {'组':<6s}{'X3':>6s}{'X6':>6s} │{'X7=X3∧X6':>10s} │{'a>e':>6s} │ 备注")
    for g in GROUPS:
        x = g["exp"]
        note = ""
        if x["ae"] and not x["X7"]:
            note = "★ a>e 真而 X7 OFF ⇒ X7 严格强于直接比较（核心证据）"
        log(f"  {g['tag']:<6s}{onoff(x['X3']):>6s}{onoff(x['X6']):>6s} │{onoff(x['X7']):>10s} │"
            f"{('真' if x['ae'] else '假'):>6s} │ {note}")
    log("")
    log("  规模：6 次运行 × 7 节点；X1..X6 36 条、X7 6 条、零边 6×(4+40+8) 条")
    log("  位置合法性：全部 index ≥3；组内 a,b,c,d,e 互不相同 "
        f"{all(len({g['a'], g['b'], g['c'], g['d'], g['e']}) == 5 and min(g['a'], g['b'], g['c'], g['d'], g['e']) >= 3 for g in GROUPS)}")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（已验证值照用不改；唯一新口径 W_SPARSE2 为解析定值）")
    log("═" * 104)
    log(f"    L1 比较器 ×4  W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}   P31/P32/P34 已验证")
    log(f"    L2 双连续 AND W_AND={W_AND:g}（X1,X2→X3；X4,X5→X6）   P26/P32 已验证（单路 0.9428 静默 / 双路 1.1133 周期 12）")
    log(f"    L3 双稀疏 AND W_SPARSE2={W_SPARSE2:g}（X3→X7；X6→X7）  [D3] 解析窗口 [{lower2:.6f}, {upper2:.6f}) 内，无搜索")
    log(f"    时序      观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log("    边数      比较器 4×3=12 + L2 腿 4 + L3 腿 2 = 每组新增 18 条（全部为新增对，无原生边）")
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
            log(f"     接线 {lab:<52s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        # [D5] 零边断言（在接线后的 W 上做，逐条）
        ze = []
        for pos in (g["a"], g["e"]):
            for pre, post, lab in ((X7n, E[pos], f"X7→E{pos}"),
                                   (E[pos], X7n, f"E{pos}→X7")):
                got = edge_val(Wn, pre, post)
                ze.append((lab, got, got is None))
        ze_all = []
        for pos in range(len(E)):
            for pre, post, lab in ((X7n, E[pos], f"X7→E{pos}"), (E[pos], X7n, f"E{pos}→X7")):
                got = edge_val(Wn, pre, post)
                ze_all.append((lab, got, got is None))
        ze_l1 = []
        for pre, post, lab in ((X3n, E[g["a"]], f"X3→E{g['a']}"), (E[g["a"]], X3n, f"E{g['a']}→X3"),
                               (X3n, E[g["c"]], f"X3→E{g['c']}"), (E[g["c"]], X3n, f"E{g['c']}→X3"),
                               (X6n, E[g["c"]], f"X6→E{g['c']}"), (E[g["c"]], X6n, f"E{g['c']}→X6"),
                               (X6n, E[g["e"]], f"X6→E{g['e']}"), (E[g["e"]], X6n, f"E{g['e']}→X6")):
            got = edge_val(Wn, pre, post)
            ze_l1.append((lab, got, got is None))
        n_ze_ok = sum(1 for _, _, ok in ze if ok)
        n_zeall_ok = sum(1 for _, _, ok in ze_all if ok)
        n_zel1_ok = sum(1 for _, _, ok in ze_l1 if ok)
        log(f"     零边断言 X7 vs a=E{g['a']} / e=E{g['e']}：{n_ze_ok}/4 "
            f"{'✓' if n_ze_ok == 4 else '✗ ' + str([t for t in ze if not t[2]])}")
        log(f"     零边全查 X7 vs 全部 {len(E)} 个 E 节点（双向 {2 * len(E)} 条）：{n_zeall_ok}/{2 * len(E)} "
            f"{'✓' if n_zeall_ok == 2 * len(E) else '✗'}")
        log(f"     零边第一级 X3↔a/c、X6↔c/e（双向 8 条）：{n_zel1_ok}/8 "
            f"{'✓' if n_zel1_ok == 8 else '✗'}")
        sz = save_W(DCH2, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}"
            f"（前 {STIM_STEPS} 步）")
        fb = load_fb(DCH2, label)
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
                   n_zeall_ok=n_zeall_ok, n_zel1_ok=n_zel1_ok)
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
        a, b, c, dd, e = g["a"], g["b"], g["c"], g["d"], g["e"]
        return [
            # ── 第一级 L1：X1=比较器(a,b)、X2=比较器(b,c)
            (E[a], X1n, W_SET, f"E{a} → X1 置位 {W_SET:+g}"),
            (E[b], X1n, W_RST, f"E{b} → X1 复位 {W_RST:+g}"),
            (X1n, X1n, W_SELF, "X1 → X1 自持（锁存）"),
            (E[b], X2n, W_SET, f"E{b} → X2 置位 {W_SET:+g}"),
            (E[c], X2n, W_RST, f"E{c} → X2 复位 {W_RST:+g}"),
            (X2n, X2n, W_SELF, "X2 → X2 自持（锁存）"),
            (X1n, X3n, W_AND, f"X1 → X3 {W_AND:g}（双连续腿 1）"),
            (X2n, X3n, W_AND, f"X2 → X3 {W_AND:g}（双连续腿 2）"),
            # ── 第一级 L1'：X4=比较器(c,d)、X5=比较器(d,e)
            (E[c], X4n, W_SET, f"E{c} → X4 置位 {W_SET:+g}"),
            (E[dd], X4n, W_RST, f"E{dd} → X4 复位 {W_RST:+g}"),
            (X4n, X4n, W_SELF, "X4 → X4 自持（锁存）"),
            (E[dd], X5n, W_SET, f"E{dd} → X5 置位 {W_SET:+g}"),
            (E[e], X5n, W_RST, f"E{e} → X5 复位 {W_RST:+g}"),
            (X5n, X5n, W_SELF, "X5 → X5 自持（锁存）"),
            (X4n, X6n, W_AND, f"X4 → X6 {W_AND:g}（双连续腿 1）"),
            (X5n, X6n, W_AND, f"X5 → X6 {W_AND:g}（双连续腿 2）"),
            # ── 第二级：X7 = X3 ∧ X6（双稀疏，每路 W_SPARSE2）—— X7 与 E[a]/E[e] 无任何边
            (X3n, X7n, W_SPARSE2, f"X3 → X7 {W_SPARSE2:g}（双稀疏腿 1）"),
            (X6n, X7n, W_SPARSE2, f"X6 → X7 {W_SPARSE2:g}（双稀疏腿 2）"),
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
    log("[G] 两级串联：逐组运行（5 组矩阵 + 1 次 T2 修复复验）")
    log("═" * 104)
    res = {}
    for g in GROUPS:
        x = g["exp"]
        note = (f"a=#{E[g['a']]} b=#{E[g['b']]} c=#{E[g['c']]} d=#{E[g['d']]} e=#{E[g['e']]}  "
                f"期望 X3={'ON' if x['X3'] else 'OFF'} X6={'ON' if x['X6'] else 'OFF'}"
                f" → X7={'ON' if x['X7'] else 'OFF'}（a>e {x['ae']}）")
        r = execute(f"组 {g['tag']}", g, build_spec(g), [E[0]],
                    [(nm, NODE[nm]) for nm in NAMES], note)
        m = {nm: r[nm]["on"] for nm in NAMES}
        ok_all = {k: (m[k] == x[k]) for k in NAMES}
        r["ok_all"] = ok_all
        r["meas"] = m
        log(f"     ⇒ 前提层 a>b {('T' if x['P'][0] else 'F')} b>c {('T' if x['P'][1] else 'F')} "
            f"c>d {('T' if x['P'][2] else 'F')} d>e {('T' if x['P'][3] else 'F')}")
        log(f"     ⇒ 第一级 X1 {onoff(m['X1'])} X2 {onoff(m['X2'])} ⇒ X3 {onoff(m['X3'])} "
            f"期望 {onoff(x['X3'])} {'✓' if ok_all['X3'] else '✗'}  │  "
            f"X4 {onoff(m['X4'])} X5 {onoff(m['X5'])} ⇒ X6 {onoff(m['X6'])} "
            f"期望 {onoff(x['X6'])} {'✓' if ok_all['X6'] else '✗'}")
        log(f"     ⇒ 第二级 X7 = X3∧X6 实测 {onoff(m['X7'])} 期望 {onoff(x['X7'])} "
            f"{'✓' if ok_all['X7'] else '✗'}   （a>e 语义 {x['ae']}）  "
            f"逐节点 {sum(ok_all.values())}/7")
        # 相位证据
        ph = None
        if r["X3"]["lock"] is not None and r["X6"]["lock"] is not None:
            ph = (r["X3"]["lock"] - r["X6"]["lock"]) % 12
        log(f"     ⇒ 相位：lock(X3)={r['X3']['lock']}  lock(X6)={r['X6']['lock']}  "
            f"差 mod 12 = {ph}  （X7 需要 0 才有重合拍）")
        r["phase"] = ph
        res[g["tag"]] = r

    # ═══════════════════════════════ [H] 结果表
    log("\n" + "═" * 104)
    log("[H] 结果表（五层：前提 a>b/b>c/c>d/d>e → X1/X2/X4/X5 → X3/X6 → X7）")
    log("═" * 104)
    log(f"  {'组':<6s}{'a':>3s}{'b':>3s}{'c':>3s}{'d':>3s}{'e':>3s} │"
        f"{'X1':>5s}{'X2':>5s}{'X3':>5s}{'X4':>5s}{'X5':>5s}{'X6':>5s} │{'X7':>5s} │"
        f"{'X7期望':>7s}{'a>e':>5s}{'✓':>3s}")
    for g in GROUPS:
        r, x = res[g["tag"]], g["exp"]
        m = r["meas"]
        log(f"  {g['tag']:<6s}{g['a']:>3d}{g['b']:>3d}{g['c']:>3d}{g['d']:>3d}{g['e']:>3d} │"
            f"{onoff(m['X1']):>5s}{onoff(m['X2']):>5s}{onoff(m['X3']):>5s}"
            f"{onoff(m['X4']):>5s}{onoff(m['X5']):>5s}{onoff(m['X6']):>5s} │{onoff(m['X7']):>5s} │"
            f"{onoff(x['X7']):>7s}{('真' if x['ae'] else '假'):>5s}{'✓' if r['ok_all']['X7'] else '✗':>3s}")

    # ═══════════════════════════════ [I] 逐拍
    log("\n" + "═" * 104)
    log("[I] 逐拍（头 30 / 尾 30，全部 7 节点）")
    log("═" * 104)
    for g in GROUPS:
        log("")
        trace_block(res[g["tag"]],
                    f"组 {g['tag']} a={g['a']} b={g['b']} c={g['c']} d={g['d']} e={g['e']}",
                    NAMES)

    # ═══════════════════════════════ [J] 失配详查
    log("\n" + "═" * 104)
    log("[J] 失配详查（如无失配则本节只有「无失配」一行）")
    log("═" * 104)
    INPUT_MAP = {
        "X3": ("X1", "X2"),
        "X6": ("X4", "X5"),
        "X7": ("X3", "X6"),
    }
    mismatches = []
    for g in GROUPS:
        r = res[g["tag"]]
        for k in NAMES:
            if not r["ok_all"][k]:
                mismatches.append((g, k))
    if not mismatches:
        log("    无失配：6 组 × 7 节点全部与推演一致。")
    for g, k in mismatches:
        r, x = res[g["tag"]], g["exp"]
        node = NODE[k]
        log(f"\n    ⚠ 组 {g['tag']} {k}#{node}：期望 {onoff(x[k])} 实测 {onoff(r['meas'][k])}")
        log("      末 30 拍逐拍（t=%d..%d）：" % (STEPS - TRACE_N, STEPS - 1))
        log("        " + "".join(str(t % 10) for t in range(STEPS - TRACE_N, STEPS)))
        log("        " + bits(r["per_step_raw"], node, STEPS - TRACE_N, STEPS))
        log(f"      末电位 {r[k]['v_end']:.6f}（v_rest={v_rest:.6f}，单连续档 {vss(W_AND):.6f}，"
            f"双连续档 {vss(2 * W_AND):.6f}）  末窗 {r[k]['late']}  间隔 {r[k]['gaps']}")
        if k in ("X1", "X2", "X4", "X5"):
            log("      判断：比较器机理已验证 ⇒ 优先查接线（set/rst 是否接反），不调参")
        elif k in INPUT_MAP:
            i1, i2 = INPUT_MAP[k]
            st = [(nm, r[nm]["on"], r[nm]["duty"]) for nm in (i1, i2)]
            log("      输入：" + "  ".join(f"{nm}={onoff(o)}占空{du:.2f}" for nm, o, du in st))
            if k == "X7" and all(o for _, o, _ in st):
                log(f"      两路 ON 但 X7 静默 ⇒ 先查相位：lock(X3)={r['X3']['lock']} "
                    f"lock(X6)={r['X6']['lock']} 差 mod12={r['phase']}；"
                    f"非 0 则无重合拍（[D4] 约束被破坏），再查 W_SPARSE2 窗口")
            else:
                log("      判断：上游前提层问题或点火口径问题（不调参搜索）")

    log("\n" + "═" * 104)
    log("[J] 判据汇总")
    log("═" * 104)

    def cnt(tags, key):
        return sum(1 for t in tags if res[t]["ok_all"][key])

    x3_main = cnt(SUB_MAIN, "X3")
    x6_main = cnt(SUB_MAIN, "X6")
    x7_main = cnt(SUB_MAIN, "X7")
    l1_all = sum(cnt(SUB_MAIN, k) for k in ("X1", "X2", "X4", "X5"))
    ze_hits = sum(res[t]["n_ze_ok"] for t in res)
    ze_tot = 4 * len(GROUPS)
    zeall_hits = sum(res[t]["n_zeall_ok"] for t in res)
    zeall_tot = 2 * len(E) * len(GROUPS)
    zel1_hits = sum(res[t]["n_zel1_ok"] for t in res)
    zel1_tot = 8 * len(GROUPS)
    resid_ok = all(res[g["tag"]]["resid"] == 0 for g in GROUPS)
    nnz_ok_all = all(res[g["tag"]]["nnz_ok"] for g in GROUPS)
    t4 = res["T4"]
    t4_strict = (res["T4"]["meas"]["X7"] is False) and bool(
        next(gg for gg in GROUPS if gg["tag"] == "T4")["exp"]["ae"])
    rep_on = [t for t in SUB_REPAIR_ON if res[t]["meas"]["X7"]]

    log("\n  判据1  [D] 先行（逻辑推演 / 双稀疏窗口 / 相位约束 / 零边清单 / 期望表）："
        "✓（[D][E] 在 [G] 首次运行前写入）")
    log(f"\n  判据2【第一级】X3 {x3_main}/5  {'✓' if x3_main == 5 else '✗'}   "
        f"X6 {x6_main}/5  {'✓' if x6_main == 5 else '✗'}"
        f"   （比较器 X1/X2/X4/X5 合计 {l1_all}/{4 * len(SUB_MAIN)}）")
    for t in GROUPS:
        r, g = res[t["tag"]], t
        log(f"    {g['tag']:<5s} a={g['a']:<2d} b={g['b']:<2d} c={g['c']:<2d} d={g['d']:<2d} e={g['e']:<2d}  "
            f"X3 {onoff(r['meas']['X3'])}/{onoff(g['exp']['X3'])} {'✓' if r['ok_all']['X3'] else '✗'}"
            f"   X6 {onoff(r['meas']['X6'])}/{onoff(g['exp']['X6'])} "
            f"{'✓' if r['ok_all']['X6'] else '✗'}")
    log(f"\n  判据3【核心】X7 与「四条相邻前提全真」一致：{x7_main}/5  "
        f"{'✓' if x7_main == 5 else '✗'}")
    for t in GROUPS:
        r, g = res[t["tag"]], t
        log(f"    {g['tag']:<5s} X7 实测 {onoff(r['meas']['X7'])} 期望 {onoff(g['exp']['X7'])}  "
            f"（X3 {onoff(r['meas']['X3'])} ∧ X6 {onoff(r['meas']['X6'])}）  "
            f"{'✓' if r['ok_all']['X7'] else '✗'}")
    log(f"\n  判据4  X7 与 a/e 零边：{ze_hits}/{ze_tot}  {'✓' if ze_hits == ze_tot else '✗'}"
        f"   ；X7 vs 全部 E 双向零边 {zeall_hits}/{zeall_tot} "
        f"{'✓' if zeall_hits == zeall_tot else '✗'}"
        f"   ；第一级 X3↔a/c、X6↔c/e 零边 {zel1_hits}/{zel1_tot} "
        f"{'✓' if zel1_hits == zel1_tot else '✗'}")
    for t in res:
        r, g = res[t], next(gg for gg in GROUPS if gg["tag"] == t)
        detail = "  ".join(f"{lab}={got}" for lab, got, ok in r["ze"])
        log(f"    {t:<5s} a=E{g['a']:<2d} e=E{g['e']:<2d}  {detail}   {r['n_ze_ok']}/4")
    log(f"\n  判据5【严格性】T4：a>e = {next(gg for gg in GROUPS if gg['tag'] == 'T4')['exp']['ae']}"
        f"（a={GROUPS[3]['a']}, e={GROUPS[3]['e']}）而 X7 = {onoff(res['T4']['meas']['X7'])}"
        f"  {'✓ X7 严格强于直接比较' if t4_strict else '✗'}")
    log(f"     T4 明细：a>b {('T' if GROUPS[3]['a'] > GROUPS[3]['b'] else 'F')}、"
        f"b>c {('T' if GROUPS[3]['b'] > GROUPS[3]['c'] else 'F')} ⇒ X3 {onoff(res['T4']['meas']['X3'])}；"
        f"c>d {('T' if GROUPS[3]['c'] > GROUPS[3]['d'] else 'F')}、"
        f"d>e {('T' if GROUPS[3]['d'] > GROUPS[3]['e'] else 'F')} ⇒ X6 {onoff(res['T4']['meas']['X6'])}"
        f" ⇒ X7 {onoff(res['T4']['meas']['X7'])}，但 a>e 为真")
    log(f"\n  判据6  链外残余：{sum(1 for g in GROUPS if res[g['tag']]['resid'] == 0)}/{len(GROUPS)} 为 0  "
        f"{'✓' if resid_ok else '✗'}   ；nnz 自检全通过：{'✓' if nnz_ok_all else '✗'}")
    log(f"\n  判据7  空白（不刺激 60 步）：{'✓ 全 0' if blank == 0 else '✗ 非 0'}（[C] 段）")
    log(f"\n  判据8  T2 修复（换位置）：{len(rep_on)}/{len(SUB_REPAIR_ON)} 后 X7 翻 ON  "
        f"{'✓' if len(rep_on) == len(SUB_REPAIR_ON) else '✗'}")
    for t in SUB_REPAIR_ON:
        r, g = res[t], next(gg for gg in GROUPS if gg["tag"] == t)
        log(f"    {t:<5s} 换位置 a={g['a']} b={g['b']} c={g['c']} ⇒ X3 {onoff(r['meas']['X3'])}、"
            f"X6 {onoff(r['meas']['X6'])} ⇒ X7 {onoff(r['meas']['X7'])}  "
            f"（原 T2 的 X3 为 {onoff(res['T2']['meas']['X3'])}、X7 为 {onoff(res['T2']['meas']['X7'])}）  "
            f"{'✓' if r['meas']['X7'] else '✗'}")
    log("\n  附：各节点末窗占空比（X3/X6 预期 ~8%（1/12），X7 预期 ~8%（对齐后 1/12）；"
        "弱点火属机理而非缺陷）")
    log(f"    {'组':<6s}{'X3':>18s}{'X6':>18s}{'X7':>18s}{'相位差':>8s}")
    for g in GROUPS:
        r = res[g["tag"]]
        cells = [f"{r[nm]['late']:>3d}/{STEPS - LATE_T} d={r[nm]['duty']:.2f} G={str(r[nm]['G']):<3s}"
                 for nm in ("X3", "X6", "X7")]
        log(f"    {g['tag']:<6s}" + "".join(f"{c:>18s}" for c in cells) +
            f"{str(r['phase']):>8s}")

    # ─────────────────────────────── [K] 判定
    ok = (x3_main == 5) and (x6_main == 5) and (x7_main == 5) \
        and (ze_hits == ze_tot) and (zeall_hits == zeall_tot) and (zel1_hits == zel1_tot) \
        and resid_ok and nnz_ok_all and (blank == 0) and t4_strict \
        and (len(rep_on) == len(SUB_REPAIR_ON))
    log("\n" + "═" * 104)
    log(f"[K] 判定：两级推断串联（推断的结论再作为推断的输入）{'成立' if ok else '有未通过项'}")
    log(f"    X3 {x3_main}/5   X6 {x6_main}/5   X7 {x7_main}/5   零边 {ze_hits}/{ze_tot}"
        f" + {zeall_hits}/{zeall_tot} + {zel1_hits}/{zel1_tot}   "
        f"残余 {'全 0' if resid_ok else '非 0'}   nnz {'全过' if nnz_ok_all else '有失败'}"
        f"   T4 严格性 {'✓' if t4_strict else '✗'}   修复 {len(rep_on)}/{len(SUB_REPAIR_ON)}")
    log("    机制读数：")
    log(f"      - 第一级两条链结构完全相同：X1/X2 ⇒ X3（a>c）、X4/X5 ⇒ X6（c>e），"
        f"每路 {W_AND:g}，输出周期 {n_fire(2 * W_AND)} 稀疏脉冲")
    log(f"      - 第二级吃的是两个稀疏源：按双稀疏口径 W_SPARSE2={W_SPARSE2:g}"
        f"（解析窗口 [{lower2:.6f}, {upper2:.6f})），双路重合才点火、单路静默")
    log(f"      - X7 与 a、e 及全部 20 个 E 节点零边（{zeall_hits}/{zeall_tot} 条断言），"
        f"却仍与「四条相邻前提全真」一致 ⇒ 第二级用的确实是第一级的推断结论")
    log(f"      - T4：a>e 为真而 X7 OFF ⇒ 两级串联严格强于任何一处直接比较（不可用捷径替代）")
    log("═" * 104)
    log("输出：results/p82_stdout.txt")
    log("═" * 104)
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
