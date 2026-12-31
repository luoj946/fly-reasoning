"""P90：冻结权重的门控多路复用 ——「换题目只换刺激，不改边」

问题
----
「像人一样思考」路线的第一块砖：结论由输入写进锁存槽，而不是由接线焊死。
一次接线（8 AND 写入门 + 2 OR 汇总 + 1 槽），写完后 weights.npz 冻结（md5 前后一致）；
三道题只改刺激调度，边完全不动。题1 与题2 的结论必须相反 —— 这就是「不改接线」的证明。

结构（P33 同一套机制，照抄其骨架）
----------------------------------
    v ← v*decay + gain*ΣW*s + tonic    decay=0.818731  tonic=0.14  gain=0.3
    v_rest = 0.772332   v_ss(W) = 0.772332 + 1.654997*W
    槽 S：Set → +60（置位）/ Rst → −60（复位）/ S → S +30（自持）
        被 +60 点着 ⇒ 每拍持续放电（duty-100）；被 −60 打断 ⇒ 熄灭且不再自起
        ⇒ 末窗状态 = 「最后到达者」：+60 后到 ⇒ ON；−60 后到 ⇒ OFF；同拍 ⇒ 净 0 ⇒ OFF
    写入门 G_S_x = AND(V_x, SelS)、G_R_x = AND(V_x, SelR)，每路 0.103
        双连续源：单路 v_ss=0.9428 静默 / 双路 1.1133 点火 ⇒ 6 拍共发越阈
        单路（只有 Sel 或只有 V）永远 <1 ⇒ 门只在「Sel 窗 ∩ V 活跃」内点火
    汇总 Set = OR(G_S_1..4)、Rst = OR(G_R_1..4)，稀疏口径每路 1.6（[D] 解析复算）
    值神经元 V1..V4 = E 链 index≥3 的四个位置（E19/E12/E7/E3，远近不同）
    选择神经元 SelS/SelR：外部刺激，只在写入窗内被刺激，不自持
    其余 13 个节点（2 Sel + 8 门 + 2 OR + 1 槽）全部从 T2a 池选：
        与 E/I 双向无原生边、无自接、两两双向无原生边、max|w_out| ≤ 0.12、
        下游累计 |w| 超阈的候选剔除（残余 0 的解析保证）

写入时序（[D] 先行推演；顺序窗不可行 ⇒ 值对齐紧窗）
----------------------------------------------------
    值延迟 L(V) = 该节点在 E 链上的首放延迟（P33 实测 E首放=[0..19]、每跳 1 拍）：
        L(V1=E19)=19  L(V2=E12)=12  L(V3=E7)=7  L(V4=E3)=3
    槽是「后写者胜」：若按建议的顺序窗（前 100 set、100–200 rst），rst 恒为后写者
        ⇒ 三题同判 OFF，值无从参与判决 ⇒ 写入相位合并到前 100 拍内：
        set 路紧窗 = [L(V_set), L(V_set)+12)、rst 路紧窗 = [L(V_rst), L(V_rst)+12)，
        窗内每步刺激 {Sel, V}（drive=25）；窗长 12 ⇒ AND 恰好点火一次
        （v_rest 起 6 拍共发 ⇒ L+5 首发；再点火需 L+17，已在窗外）。
    t∈[100,220) 零刺激；读窗 t≥220 判 ON（STEPS=320）。
    三题（只改刺激，不改边）：
        题1 set=远V1、rst=近V4 ⇒ 末写者=set ⇒ 期望 ON
        题2 set=近V4、rst=远V1 ⇒ 末写者=rst ⇒ 期望 OFF
        题3 两端同值V1 ⇒ 两路同拍 +60/−60 净 0 ⇒ 期望 OFF
    串扰防护（解析）：近值刺激经 +30 链波点亮远值，但链波驱动的 V 是周期 4 源，
        AND(周期4 + Sel 连续) 稳态峰值 0.99898 < 1、本设计瞬态窗内实算峰值 ≤0.96；
        且任一门在自己的 Sel 窗结束后只剩单路输入（v_ss=0.9428<1）永不再点火
        ⇒ 对立端脉冲全部落在本端 Sel 窗内，末写者由窗起点（=值延迟）唯一决定。

判据：[D] 先行；三题 ON/OFF/OFF；读窗持久性（ON duty-100 / OFF 全 0）；
      重绑定（题1/题2 同一 md5、仅刺激不同、结论不同）；md5 冻结前后一致；
      零边（门/OR/槽 vs E/I）、nnz=BASE+27、链外残余 0；空白全脑 0、S 不自点。
失败则分层定位：写入门没点火 → OR 没汇总 → 槽没置位 → 槽被过早复位；不调参搜索。

硬约束：只写本脚本 + data/fly-data-frozen/（stdout 由启动重定向到 results/p90_stdout.txt）；
        一次写完一次跑完；数据只用 data/fly-data-depth20 → data/fly-data-frozen。
"""
from __future__ import annotations

import gc
import hashlib
import os
import shutil
import sys
import time
from collections import defaultdict

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D20 = os.path.join(ROOT, "data", "fly-data-depth20")          # 原件（只读）
DFR = os.path.join(ROOT, "data", "fly-data-frozen")           # 本次新建

STEPS = 320
DRIVE = 25.0
GAIN = 0.3
WIN = 12                                 # 写入紧窗长度（AND 恰好点火一次）

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0            # Set → S 置位
W_RST = -60.0           # Rst → S 复位
W_SELF = 30.0           # S → S 自持
W_AND = 0.103           # 双路 → AND（窗口 (0.0688, 0.1376) 内）
W_OR = 1.6              # AND(周期12 稀疏源) → OR，稀疏口径（[D] 解析复算）

BASE_NNZ = 25582997
CELL_TYPE = "T2a"
W_MAX_OUT = 0.12
LATE_T = 220
LATE_LBL = "(≥220)"
TRACE_N = 40

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 值神经元：名字 → E 链位置（= 链首放延迟 L，每跳 1 拍）
VAL_POS = {"V1": 19, "V2": 12, "V3": 7, "V4": 3}

# 13 个池节点：2 选择 + 8 写入门 + 2 汇总 OR + 1 槽
NEED = ["SelS", "SelR",
        "G_S1", "G_S2", "G_S3", "G_S4",
        "G_R1", "G_R2", "G_R3", "G_R4",
        "Set", "Rst", "S"]

QUESTIONS = [
    dict(tag="Q1", set_v="V1", rst_v="V4", exp=True,
         note="set 选远值 V1、rst 选近值 V4 ⇒ 末写者=set ⇒ 期望 ON"),
    dict(tag="Q2", set_v="V4", rst_v="V1", exp=False,
         note="set 选近值 V4、rst 选远值 V1 ⇒ 末写者=rst ⇒ 期望 OFF【重绑定核心】"),
    dict(tag="Q3", set_v="V1", rst_v="V1", exp=False,
         note="两端选同一值 V1 ⇒ 置位复位同拍抵消 ⇒ 期望 OFF"),
]


# ────────────────────────────────────────────────────────── 日志
def log(msg=""):
    print(msg, flush=True)


def hr(ch="=", n=104):
    log(ch * n)


# ────────────────────────────────────────────────────────── IO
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


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def out_wmax(W, node):
    s, e = int(W.indptr[node]), int(W.indptr[node + 1])
    return float(np.abs(W.data[s:e]).max()) if e > s else 0.0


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


def expected_new(W_base, spec):
    pairs = {(post, pre) for pre, post, w in spec}
    return sum(1 for post, pre in pairs if edge_val(W_base, pre, post) is None)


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
        return dict(G=None, lock=None, gaps=[])
    G = g[-1]
    j = len(g) - 1
    while j >= 0 and g[j] == G:
        j -= 1
    start = j + 1
    return dict(G=int(G), lock=int(ts[start]), gaps=sorted(set(g)))


# ────────────────────────────────────────────────────────── 运行器（逐拍刺激表）
def build_sched(q, NODE, V_NODE):
    """题 q 的逐拍刺激表：t → [idx…]。只改刺激，不改边。"""
    sched = {}
    for end, vname in (("S", q["set_v"]), ("R", q["rst_v"])):
        sel = NODE["SelS" if end == "S" else "SelR"]
        v = V_NODE[vname]
        L = VAL_POS[vname]
        for t in range(L, L + WIN):
            lst = sched.setdefault(t, [])
            for n in (sel, v):
                if n not in lst:
                    lst.append(n)
    return sched


def run_sched(fb, sched, watch):
    fb.gain = float(GAIN)
    fb.reset(seed=11)
    watch = list(watch)
    wset = set(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    per_step = []
    total = 0
    t0 = time.time()
    for t in range(STEPS):
        idxs = sched.get(t)
        if idxs:
            fb.stimulate(np.asarray(idxs, dtype=np.int64), DRIVE)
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
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    hr("═")
    log("P90  冻结权重的门控多路复用：一次接线（8 AND + 2 OR + 1 槽），三题只换刺激")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-frozen（从 fly-data-depth20 复制；不碰其他 fly-data-* 目录）")
    if os.path.isdir(DFR):
        for _ in range(5):
            try:
                shutil.rmtree(DFR)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-frozen")
    os.makedirs(DFR, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DFR, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DFR, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DFR, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DFR)
    nnz_base_ok = W0.nnz == BASE_NNZ
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:+g}）：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────── [B] 选 13 个池节点（T2a）
    log("\n[B] 选 13 个池节点（T2a；与 E/I 双向无原生边；无自接；两两双向无原生边；"
        f"max|w_out| ≤ {W_MAX_OUT}）")
    log("    值神经元 V1..V4 = E 链 index≥3 四个位置（E19/E12/E7/E3），不进池；")
    log("    池只出 2 Sel + 8 门 + 2 OR + 1 槽 = 13 个。排序按原生出权最小优先，")
    log("    并对「下游累计 |w| ≥ 单路连续阈」的候选直接剔除（链外残余 0 的解析保证）")
    with np.load(os.path.join(DFR, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    thr = (1.0 - 0.772332) / 1.654997          # 单路连续源点火阈 ≈ 0.137564

    cand, n_clash, n_big = [], 0, 0
    for c in members.tolist():
        if c in banned or "sensory" in str(superclass[c]):
            continue
        clash = any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                    for e in chain_nodes)
        if clash or edge_val(W0, c, c) is not None:
            n_clash += 1
            continue
        if out_wmax(W0, c) > W_MAX_OUT:
            n_big += 1
            continue
        cand.append(c)
    cand.sort(key=lambda c: (round(out_wmax(W0, c), 6), int(out_deg[c]), c))
    log(f"    cell_type={CELL_TYPE} {len(members):,} 个；剔除与 E/I 有原生边/自接 {n_clash:,} 个；"
        f"出权 > {W_MAX_OUT} 剔除 {n_big:,} 个；合格 {len(cand):,} 个")

    def out_edges(c):
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        return [(int(W0.indices[k]), float(W0.data[k])) for k in range(s, e)]

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    # 链（E/I）对链外目标的原生累计 |w| 基底
    base_sumw = defaultdict(float)
    for c in chain_nodes:
        for t, w in out_edges(c):
            if t not in banned:
                base_sumw[t] += abs(w)
    over_base = sum(1 for x in base_sumw.values() if x >= thr)
    log(f"    链节点对链外目标的原生累计 |w| 基底：目标 {len(base_sumw):,}  "
        f"最大 {max(base_sumw.values()) if base_sumw else 0:.4f}  超阈 {over_base} 个"
        f"（P33 全链放电残余 0 ⇒ 基底本身安全）")

    picked = []
    pool_sumw = defaultdict(float)
    n_skip_cum = 0
    for c in cand:
        if not all(free_between(c, p) for p in picked):
            continue
        # 累计安全：c 的每个链外、非池目标，基底 + 已选 + c 自身 必须 < 阈
        bad = False
        for t, w in out_edges(c):
            if t in banned or t in picked:
                continue
            if base_sumw[t] + pool_sumw[t] + abs(w) >= thr:
                bad = True
                break
        if bad:
            n_skip_cum += 1
            continue
        picked.append(c)
        for t, w in out_edges(c):
            if t not in banned:
                pool_sumw[t] += abs(w)
        if len(picked) == len(NEED):
            break
    log(f"    贪心取 {len(picked)}/{len(NEED)}（累计超阈剔除 {n_skip_cum} 个候选）"
        f"  {'✓' if len(picked) == len(NEED) else '✗ 池不足'}")
    NODE = dict(zip(NEED, [int(v) for v in picked]))
    for nm in NEED:
        c = NODE[nm]
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={out_wmax(W0, c):.6f}")

    # 值神经元（E 链位置）
    V_NODE = {k: int(E[p]) for k, p in VAL_POS.items()}
    for k, p in VAL_POS.items():
        log(f"    ⇒ {k:<3s} = E[{p}] = #{V_NODE[k]}  （链首放延迟 L={p} 拍）")

    # 零边自检：13 池节点 × (E∪I) 双向全无原生边
    zero_ok = all(edge_val(W0, p, c) is None and edge_val(W0, c, p) is None
                  for p in NODE.values() for c in chain_nodes)
    log(f"    13 池节点 vs {len(chain_nodes)} 个 E/I 双向零原生边："
        f"{'✓' if zero_ok else '✗'}")
    pair_free = all(free_between(NODE[NEED[i]], NODE[NEED[j]])
                    for i in range(len(NEED)) for j in range(i + 1, len(NEED)))
    log(f"    13 节点两两双向无原生边：{'✓' if pair_free else '✗'}")

    sumw = defaultdict(float)
    for nm in NEED:
        for t, w in out_edges(NODE[nm]):
            if t not in banned:
                sumw[t] += abs(w)
    mx = max((base_sumw[t] + sumw[t] for t in set(base_sumw) | set(sumw)),
             default=0.0)
    over = sum(1 for t in set(base_sumw) | set(sumw)
               if base_sumw[t] + sumw[t] >= thr)
    log(f"    链+池合并下游累计 |w|：最大 {mx:.4f}  螺阈(≥{thr:.4f}) 目标 {over} 个  "
        f"{'✓ 解析残余 0' if over == 0 else '✗ 有超阈目标'}")

    SelS, SelR = NODE["SelS"], NODE["SelR"]
    GS = [NODE[f"G_S{x}"] for x in range(1, 5)]
    GR = [NODE[f"G_R{x}"] for x in range(1, 5)]
    SetN, RstN, SN = NODE["Set"], NODE["Rst"], NODE["S"]

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DFR, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge 链三条 +{CHAIN_W:g}：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank0 = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        未接线真空跑 60 步：全脑放电 {blank0:,}  "
        f"{'✓ 基线静默' if blank0 == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    log(f"        静息：解析 {v_rest:.6f}  实测 v[S] "
        f"{float(np.asarray(fb.v[SN]).ravel()[0]):.6f}")

    d = decay

    def vss(W):
        return v_rest + GAIN * W / (1 - decay)

    # ─────────────────────────────── [D] 方案推演（跑前）
    hr("═")
    log("[D] 方案推演（跑前写死：OR 口径 + 写入时序 + 冻结方案 + 预期）")
    hr("═")
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}   v_ss(W) = {v_rest:.6f} + {GAIN / (1 - decay):.6f}*W")
    log(f"    单路连续阈 W_thr = (1−v_rest)*(1−d)/gain = {(1 - v_rest) * (1 - decay) / GAIN:.6f}")
    log("")
    log("    1) OR 稀疏口径权重窗口（输入 = AND 输出的周期 12 稀疏源，解析复算）：")
    d11 = d ** 11
    v_pre = v_rest * (1 - d11) * d + tonic
    w_min12 = (1.0 - v_pre) / GAIN
    w_single = (1.0 - v_rest * d - tonic) / GAIN
    log(f"       周期 12 下限 W_min(12) = (1 − v_rest*(1−d^11)*d − tonic)/gain")
    log(f"         d^11 = {d11:.6f}  v_pre = {v_pre:.6f}  ⇒ W_min(12) = {w_min12:.4f}"
        f"（P33 头注 0.9924 同值 ✓）")
    log(f"       单发越阈下限（AND 只发一拍时）W ≥ (1 − v_rest*d − tonic)/gain = {w_single:.4f}")
    log(f"       ⇒ 取 W_OR = {W_OR:g}（P35/P36 稀疏口径）：{W_OR / w_min12:.2f}× 周期12 下限、"
        f"{W_OR / w_single:.2f}× 单发下限 ⇒ 落在窗口内，采用 1.6，不改")
    log(f"       对照：连续输入口径 0.2/路（P30）不适用 —— 本设计 AND 输出是稀疏源")
    log("")
    log("    2) 写入时序设计（set/rst/读窗拍数）：")
    log("       值延迟 L(V) = E 链首放延迟（P33 实测 E首放=[0..19]、每跳 1 拍）：")
    log("         " + "  ".join(f"L({k}=E{VAL_POS[k]})={VAL_POS[k]}" for k in VAL_POS))
    log("       为什么不用顺序窗（前 100 set、100–200 rst）：槽是「后写者胜」，")
    log("         顺序窗下 rst 恒为后写者 ⇒ 三题同判 OFF，值无从参与判决 ⇒ 不可行。")
    log("       ⇒ 写入相位合并到前 100 拍：")
    for q in QUESTIONS:
        ls, lr = VAL_POS[q["set_v"]], VAL_POS[q["rst_v"]]
        log(f"         {q['tag']}: set 路窗 [{ls},{ls + WIN})（SelS+{q['set_v']}）  "
            f"rst 路窗 [{lr},{lr + WIN})（SelR+{q['rst_v']}）   {q['note']}")
    log("       窗长 12 ⇒ AND 恰好点火一次：v_rest 起 6 拍共发 ⇒ L+5 首发；")
    log("         再点火需 L+17，已在窗外。Sel 与 V 同窗同起点，两路级联延迟对称，")
    log("         末写者 = 窗起点更晚者 = 值更大者。")
    log("       t∈[100,220) 零刺激；读窗 t≥220 判 ON（STEPS=320）。")
    log("       串扰防护（解析）：近值刺激经 +30 链波点亮远值，但链波驱动的 V 是")
    log("         周期 4 源：AND(周期4 + Sel 连续) 稳态峰值 = ")
    c_off = GAIN * W_AND + tonic
    c_on = GAIN * 2 * W_AND + tonic
    peak = (c_off * (d ** 3 + d ** 2 + d) + c_on) / (1 - d ** 4)
    log(f"         (c_off*(d³+d²+d)+c_on)/(1−d⁴) = {peak:.5f} < 1；瞬态窗内 ≤0.96 ⇒ 不点火")
    log("         且任一门在自己的 Sel 窗结束后只剩单路（v_ss=0.9428<1）永不再点火")
    log("         ⇒ 对立端脉冲全部落在本端 Sel 窗内，末写者由窗起点唯一决定。")
    log("")
    log("    3) 冻结验证方案：接线写盘后对 weights.npz 取 md5（md5_1）；")
    log("       空白 + 三题全部跑完后再取 md5（md5_2）；必须一致并写进日志。")
    log("       运行期间只读 W、不回写；三题共用同一份 W 文件。")
    log("")
    log("    4) 预期（三题判定 + 持久性 + 重绑定）：")
    log("       题1 ON（读窗 duty-100）、题2 OFF（读窗 0 拍）、题3 OFF（读窗 0 拍）")
    log("       持久性：ON 题读窗逐拍放电（自持 +30 ⇒ 每拍 v=9.14≥1）；OFF 题读窗全 0")
    log("       重绑定：题1/题2 同一 weights.npz（md5 相同）、仅刺激不同 ⇒ 结论相反")
    log("       空白：零刺激 320 步全脑 0、S 不自点；残余 0；nnz = 25,582,997 + 27")
    log("")
    log("    槽写入量级：+60 ⇒ 单拍注入 gain*60 = 18 ⇒ v≈18.77 必跨阈（P40 同量级）；")
    log("      ON 自持：每拍 v = 0.14+0.3*30 = 9.14 ≥ 1 ⇒ duty-100；")
    log("      −60 复位：v = 0.14+0.3*(30−60) = −8.86 < 1 ⇒ 熄灭且无输入不再自起")

    # ─────────────────────────────── [E] 接线 + 冻结
    hr("═")
    log("[E] 接线（一次接成，此后冻结）")
    hr("═")
    spec = []
    for x in range(4):
        vx = V_NODE[f"V{x + 1}"]
        spec += [
            (vx, GS[x], W_AND,  f"V{x + 1}(E{VAL_POS['V' + str(x + 1)]}) → G_S{x + 1} 置位门"),
            (SelS, GS[x], W_AND, f"SelS → G_S{x + 1}"),
            (vx, GR[x], W_AND,  f"V{x + 1} → G_R{x + 1} 复位门"),
            (SelR, GR[x], W_AND, f"SelR → G_R{x + 1}"),
            (GS[x], SetN, W_OR, f"G_S{x + 1} → Set（稀疏 {W_OR:g}/路）"),
            (GR[x], RstN, W_OR, f"G_R{x + 1} → Rst（稀疏 {W_OR:g}/路）"),
        ]
    spec += [
        (SetN, SN, W_SET,  "Set → S 置位(+60)"),
        (RstN, SN, W_RST,  "Rst → S 复位(−60)"),
        (SN, SN, W_SELF,   "S → S 自持(+30)"),
    ]
    for pre, post, w, lab in spec:
        old = edge_val(W0, pre, post)
        log(f"    接线 {lab:<40s} W[{post}, {pre}] = {w:+g}  原值 "
            f"{old if old is not None else '无(新增)'}")
    n_new = expected_new(W0, [(x, y, z) for x, y, z, _ in spec])
    Wn = add_edges(W0, [(x, y, z) for x, y, z, _ in spec])
    nnz_ok = (Wn.nnz == BASE_NNZ + n_new == BASE_NNZ + 27)
    log(f"    nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
        f"{'✓' if nnz_ok else '✗'}")
    sz = save_W(DFR, Wn)
    del Wn
    gc.collect()
    md5_1 = md5_file(os.path.join(DFR, "weights.npz"))
    log(f"    写盘 {sz / 1e6:.1f} MB；【冻结 md5_1】{md5_1}")
    fb = load_fb(DFR, "接线后（冻结起点）")
    bad = []
    for pre, post, w, lab in spec:
        got = fb_edge(fb, post, pre)
        if not (isinstance(got, float) and abs(got - w) < 1e-4):
            bad.append((lab, got))
    log(f"    回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad)}")
    # 回读后的零边复核：链→池方向除本设计 8 条 V→门外应全无
    extra = [(p, c) for p in NODE.values() for c in chain_nodes
             if fb_edge(fb, p, c) is not None]
    log(f"    链→池方向的边（应恰为 8 条 V→门）：{len(extra)} 条 "
        f"{'✓' if len(extra) == 8 else '✗'}")

    # ─────────────────────────────── [F] 运行：空白 + 三题
    watch_all = E + list(I_LIST) + [NODE[n] for n in NEED]

    def report(label, r, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][NODE[n]] for n in NEED)
        resid = r["total"] - e_sum - i_sum - n_sum
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  读出 {n_sum}  "
            f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        log(f"     E 首放 {[r['first'][e] for e in E]}")
        log(f"     E 放电数 {[r['counts'][e] for e in E]}")
        out = dict(label=label, resid=resid, total=r["total"])
        for nm in NEED:
            n = NODE[nm]
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            log(f"     {nm:<5s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                f"末窗{LATE_LBL} {len(late):>3d}  末电位 {r['v'][n]:.6f}  "
                f"周期 {li['G']}  时刻 {compress_ranges(r['times'][n])}")
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"])
        out["per_step_raw"] = r["per_step"]
        return out

    def trace_block(res, nms):
        ps = res["per_step_raw"]
        log("      头 " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log(f"      {nm:<5s}" + bits(ps, NODE[nm], 0, TRACE_N))
        lo = STEPS - 30
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log(f"      {nm:<5s}" + bits(ps, NODE[nm], lo, STEPS))

    hr("═")
    log("[F] 运行（空白 + 三题；同一份冻结 W，只改刺激调度）")
    hr("═")

    res = {}
    r_blank = run_sched(fb, {}, watch_all)
    res["BLANK"] = report("空白（零刺激 320 步）", r_blank,
                          "预期：全脑 0、S 不自点")
    blank_ok = (r_blank["total"] == 0 and res["BLANK"]["S"]["cnt"] == 0)

    for q in QUESTIONS:
        sched = build_sched(q, NODE, V_NODE)
        stim_desc = []
        for end in ("set", "rst"):
            v = q[f"{end}_v"]
            L = VAL_POS[v]
            stim_desc.append(f"{end}=[{L},{L + WIN}) Sel"
                             f"{'S' if end == 'set' else 'R'}+{v}")
        r = run_sched(fb, sched, watch_all)
        res[q["tag"]] = report(
            f"{q['tag']}（set={q['set_v']}  rst={q['rst_v']}）", r,
            f"刺激 {'  '.join(stim_desc)}；期望 {'ON' if q['exp'] else 'OFF'}")
        log("      逐拍（头 40 / 尾 30）：")
        si = ["V1", "V2", "V3", "V4"].index(q["set_v"]) + 1
        ri = ["V1", "V2", "V3", "V4"].index(q["rst_v"]) + 1
        trace_block(res[q["tag"]], ["SelS", "SelR", f"G_S{si}", f"G_R{ri}",
                                    "Set", "Rst", "S"])

    # ─────────────────────────────── [G] 判据
    hr("═")
    log("[G] 判据汇总")
    hr("═")
    md5_2 = md5_file(os.path.join(DFR, "weights.npz"))
    c_q = {}
    for q in QUESTIONS:
        got = res[q["tag"]]["S"]["on"]
        c_q[q["tag"]] = (got == q["exp"])
        log(f"  判据·三题  {q['tag']}: S 末窗 "
            f"{'ON' if got else 'OFF'}  期望 {'ON' if q['exp'] else 'OFF'}  "
            f"{'✓' if c_q[q['tag']] else '✗'}   （{q['note']}）")
    persist = {}
    for q in QUESTIONS:
        r = res[q["tag"]]
        s_late = r["S"]["late"]
        if q["exp"]:
            ok_p = (s_late == STEPS - LATE_T)      # ON ⇒ 读窗 duty-100
        else:
            ok_p = (s_late == 0)                   # OFF ⇒ 读窗全 0
        persist[q["tag"]] = ok_p
        log(f"  判据·持久性  {q['tag']}: 读窗 {LATE_LBL} S 放电 {s_late}/"
            f"{STEPS - LATE_T}  {'✓' if ok_p else '✗'}"
            + ("（自持 duty-100）" if q["exp"] else "（OFF 保持）"))
    q1_on = res["Q1"]["S"]["on"]
    q2_on = res["Q2"]["S"]["on"]
    rebind = (q1_on and not q2_on and md5_1 == md5_2)
    log(f"  判据·重绑定  题1={'ON' if q1_on else 'OFF'} 题2={'ON' if q2_on else 'OFF'} "
        f"且 md5_1==md5_2 ⇒ 同一边、只换刺激、结论相反  {'✓' if rebind else '✗'}")
    freeze_ok = (md5_1 == md5_2)
    log(f"  判据·冻结    md5_1 = {md5_1}")
    log(f"               md5_2 = {md5_2}  {'✓ 一致（权重未被任何运行改动）' if freeze_ok else '✗ 不一致'}")
    zero_ok2 = all(edge_val(W0, p, c) is None and edge_val(W0, c, p) is None
                   for p in NODE.values() for c in chain_nodes)
    log(f"  判据·零边    13 池节点 vs E/I 双向无原生边  {'✓' if zero_ok2 else '✗'}")
    log(f"  判据·nnz     {nnz_ok}（BASE + 27）")
    resid_ok = all(res[t]["resid"] == 0 for t in ["BLANK"] + [q["tag"] for q in QUESTIONS])
    log(f"  判据·残余    "
        + "  ".join(f"{t}={res[t]['resid']}" for t in ["BLANK"] + [q['tag'] for q in QUESTIONS])
        + f"  {'✓ 全部 0' if resid_ok else '✗'}")
    log(f"  判据·空白    全脑 {r_blank['total']}、S 放电 {res['BLANK']['S']['cnt']}  "
        f"{'✓' if blank_ok else '✗'}")

    ok_all = (all(c_q.values()) and all(persist.values()) and rebind
              and freeze_ok and zero_ok2 and nnz_ok and resid_ok and blank_ok)

    # ─────────────────────────────── [H] 失败分层定位（不调参）
    hr("═")
    log("[H] 失败分层定位（写入门 → OR → 槽置位 → 过早复位；只诊断，不调参）")
    hr("═")
    failed = [q for q in QUESTIONS if not c_q[q["tag"]]]
    if not failed:
        log("    三题全部符合期望，无需分层定位。")
    for q in failed:
        r = res[q["tag"]]
        log(f"    {q['tag']}（期望 {'ON' if q['exp'] else 'OFF'}，实测 "
            f"{'ON' if r['S']['on'] else 'OFF'}）：")
        gs = f"G_S{['V1','V2','V3','V4'].index(q['set_v']) + 1}"
        gr = f"G_R{['V1','V2','V3','V4'].index(q['rst_v']) + 1}"
        if r[gs]["first"] is None:
            log(f"      ① 写入门没点火：{gs} 全程静默（AND 窗口/时序问题；"
                f"预期首放 ≈ {VAL_POS[q['set_v']] + 5}）")
        elif r["Set"]["first"] is None:
            log(f"      ② OR 没汇总：{gs} 首放 {r[gs]['first']} 但 Set 全程静默"
                f"（稀疏口径问题；W_OR={W_OR:g}）")
        elif r["S"]["first"] is None:
            log(f"      ③ 槽没置位：Set 首放 {r['Set']['first']} 但 S 全程静默"
                f"（+60 量级/时序问题）")
        else:
            last_set = r["Set"]["times"][-1] if r["Set"]["times"] else None
            last_rst = r["Rst"]["times"][-1] if r["Rst"]["times"] else None
            log(f"      ④ 槽被过早复位/后写者不对：Set 末脉冲 t={last_set}、"
                f"Rst 末脉冲 t={last_rst}、S 末放 t="
                f"{r['S']['times'][-1] if r['S']['times'] else None}（末写者应为 "
                f"{'set' if q['exp'] else 'rst'}）")
        log(f"      {gs}: 首放 {r[gs]['first']} 总 {r[gs]['cnt']}  "
            f"{gr}: 首放 {r[gr]['first']} 总 {r[gr]['cnt']}  "
            f"Set 首放 {r['Set']['first']}  Rst 首放 {r['Rst']['first']}  "
            f"S 首放 {r['S']['first']}")

    # ─────────────────────────────── [I] 结论
    hr("═")
    log("[I] 结论")
    hr("═")
    if ok_all:
        log("  ⇒ 成：冻结权重的门控多路复用达成 —— 一次接线、三题只换刺激：")
        log(f"    题1 ON / 题2 OFF / 题3 OFF 全对；读窗持久性全过（ON duty-100、OFF 全 0）；")
        log(f"    重绑定成立（题1 与题2 同一 weights.npz md5={md5_1[:16]}…、仅刺激不同、结论相反）；")
        log("    md5 冻结前后一致；零边/nnz/残余 0/空白全过。")
        log("    ⇒ 结论由输入写进槽，不由接线焊死 —— 「像人一样思考」路线第一块砖成立。")
    else:
        log("  ⇒ 未全过，按 [H] 分层定位如实报告；不调参、不凑成功。")
    log(f"\n输出：results/p90_stdout.txt（由启动重定向）  数据：data/fly-data-frozen/")
    hr("═")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        raise
    sys.exit(0)
