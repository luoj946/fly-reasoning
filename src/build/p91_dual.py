"""P91：冻结权重下的双槽组合 ——「两个念头在脑子里做 AND」

问题
----
P90 用一个锁存槽存一个结论（换题目只换刺激）。本实验问：两个各自写入的
「念头」（槽 A、槽 B 的内容）能不能在冻结的接线上组合出结论 Z = A ∧ B。
这是 P81（推断当前提）的输入驱动版：组合逻辑同样是接线，但两个输入槽的
内容全靠刺激写入。四道题只改刺激，weights.npz 全程冻结（md5 前后一致）。

结构（写入部分照抄 P90：值对齐紧窗 + AND 门 + OR 汇总 + 锁存；组合新增 Z）
--------------------------------------------------------------
    v ← v*decay + gain*ΣW*s + tonic    decay=0.818731  tonic=0.14  gain=0.3
    v_rest = 0.772332   v_ss(W) = 0.772332 + 1.654997*W
    槽 SA / SB：Set → +60 置位 / 复位线 → −60 / 自持 +30（P90 同配方）
        ON ⇒ 每拍持续放电（duty-100，自持 9.14 ≥ 1）；−60 单发 ⇒ 熄灭不自起
    置位线（照抄 P90 多路复用）：G_XS{1,4} = AND(V{1,4}, SelX_S) 每路 0.103
        → SetX = OR(两门) 稀疏口径 1.6 → S_X +60
    复位线（简化：单脉冲 −60 直写，无需汇总）：
        G_XR{1,4} = AND(V{1,4}, SelX_R) 每路 0.103 → S_X −60 直连
        （−60 单发量级 P90 已验证：静息 v=−17.2 / ON 中 v=−8.86 均 < 1）
    组合：Z = AND(SA, SB)，双连续源每路 0.103（槽 ON 是 duty-100 连续放电）
        单源 v_ss = 0.9428 < 1 不点火；双源 v_ss = 1.1133 > 1 ⇒ 点火
        Z 从 0 复位再积累需 12 拍 ⇒ 双输入下 Z 是周期-12 稳态放电
        （非 duty-100 —— [D] 解析复核，[G] 如实记录读窗火数）
    值 V1..V4 = E19/E12/E7/E3（本设计实际用 V1/V4 两值，每路径两值门）
    选择 SelA_S/SelA_R/SelB_S/SelB_R：每条写入路径一个（4 Sel 设计，
        路径完全独立；2 Sel 会迫使极性由值身份承担、同槽两线共用 Sel，
        串扰分析复杂化 ⇒ [D] 里说明不采用）
    池节点 17 = 4 Sel + 8 门 + 2 OR + 2 槽 + 1 Z（T2a，P90 同款筛选）
    P90 的 13 个旧节点从冻结文件按设计边签名反推并禁选（旧 fabric 保持惰性）

四道题（只改刺激，冻结同一份 weights.npz）
------------------------------------------
    Q1 A=ON(V1)  B=ON(V4)  ⇒ Z = ON   （两念头都成立 → 组合成立）
    Q2 A=ON(V4)  B=OFF(V1) ⇒ Z = OFF
    Q3 A=OFF(V1) B=ON(V1)  ⇒ Z = OFF
    Q4 A=OFF(V4) B=OFF(V4) ⇒ Z = OFF
    每题每槽只走一条写入路径（ON 走置位线、OFF 走复位线）⇒ 无同槽双写，
    不依赖「后写者胜」；窗口仍按值首放延迟 L 对齐紧窗 [L, L+12)。
    同窗/分窗由值延迟唯一决定：Q3/Q4 两槽同值 ⇒ 同窗（不同 Sel、不同门，
    互不干扰）；Q1/Q2 两槽异值 ⇒ 自然分窗。

判据：[D] 先行；四题 Z 判定 ON/OFF/OFF/OFF；重绑定（四题同一 md5、仅刺激
      不同、结论不同）；md5 冻结前后一致；Z 持久性（读窗零刺激如实记录，
      含前后半窗）；槽与 Z vs E 链零边、nnz 自检、残余 0、空白 0、
      P90 旧 fabric 惰性 0；Q4 的 Z 末电位打印（漏点火则解释）。
失败分层：槽没写对（先查 SA/SB 各自末窗）→ Z 没组合（AND 窗口/时序）→ 别的；
      不调参搜索（允许按解析复核 Z 权重一次）。

硬约束：只写本脚本 + data/fly-data-dual/（stdout 由启动重定向到
        results/p91_stdout.txt）；一次写完一次跑完；
        数据从 data/fly-data-frozen 复制（含 P90 的 27 条边）。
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
DSRC = os.path.join(ROOT, "data", "fly-data-frozen")          # 源（只读，含 P90 的 27 条边）
DDU = os.path.join(ROOT, "data", "fly-data-dual")             # 本次新建

STEPS = 320
DRIVE = 25.0
GAIN = 0.3
WIN = 12                                 # 写入紧窗长度（AND 恰好点火一次）

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0            # Set → S 置位
W_RST = -60.0           # 复位门 → S 复位（直写）
W_SELF = 30.0           # S → S 自持
W_AND = 0.103           # 双路 → AND（窗口 (0.0688, 0.1376) 内）
W_OR = 1.6              # AND(稀疏单发) → SetX，稀疏口径（P90 [D] 同款）

BASE_NNZ = 25582997
P90_ADD = 27                                # P90 冻结文件里已有的设计边
OUR_ADD = 30                                # 本设计新增边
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

# 17 个池节点：4 选择 + 8 写入门 + 2 汇总 OR + 2 槽 + 1 组合 Z
NEED = ["SelA_S", "SelA_R", "SelB_S", "SelB_R",
        "G_AS1", "G_AS4", "G_AR1", "G_AR4",
        "G_BS1", "G_BS4", "G_BR1", "G_BR4",
        "SetA", "SetB", "SA", "SB", "Z"]

QUESTIONS = [
    dict(tag="Q1", a=("ON", "V1"), b=("ON", "V4"), exp=True,
         note="A 置位(V1) + B 置位(V4) ⇒ 双 ON ⇒ 期望 Z=ON"),
    dict(tag="Q2", a=("ON", "V4"), b=("OFF", "V1"), exp=False,
         note="A 置位(V4) + B 复位(V1) ⇒ 期望 Z=OFF【重绑定核心】"),
    dict(tag="Q3", a=("OFF", "V1"), b=("ON", "V1"), exp=False,
         note="A 复位(V1) + B 置位(V1)（同窗 [19,31)）⇒ 期望 Z=OFF"),
    dict(tag="Q4", a=("OFF", "V4"), b=("OFF", "V4"), exp=False,
         note="A 复位(V4) + B 复位(V4)（同窗 [3,15)）⇒ 双 OFF ⇒ 期望 Z=OFF"),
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


def gate_name(slot, mode, vname):
    """('A', 'ON', 'V1') → 'G_AS1'"""
    return f"G_{slot}{'S' if mode == 'ON' else 'R'}{vname[1:]}"


# ────────────────────────────────────────────────────────── 反推 P90 的 13 个旧节点
def p90_reuse_nodes(W0, chain_set):
    """从冻结文件（含 P90 的 27 条设计边）按结构签名反推 P90 用过的 13 个池节点。

    签名链：S0 = 自环 +30 且入边含 +60 与 −60 → Set0/Rst0 = 该两条入边的 pre
          → 门 = 入 Set0/Rst0 的 1.6 边的 pre（各 4）→ Sel = 门的非链 0.103 入边 pre
    """
    diag = np.asarray(W0.diagonal(), dtype=np.float64)
    cands = np.flatnonzero(np.abs(diag - W_SELF) < 1e-6).tolist()
    hits = []
    for s0 in cands:
        ins = {}
        a, b = int(W0.indptr[s0]), int(W0.indptr[s0 + 1])
        for k in range(a, b):
            ins[int(W0.indices[k])] = float(W0.data[k])
        if any(abs(w - W_SET) < 1e-6 for w in ins.values()) and \
           any(abs(w - W_RST) < 1e-6 for w in ins.values()):
            hits.append((s0, ins))
    if len(hits) != 1:
        raise RuntimeError(f"P90 槽签名反推失败：候选 {len(hits)} 个（应恰 1）")
    S0, ins = hits[0]
    set_pre = [p for p, w in ins.items() if abs(w - W_SET) < 1e-6]
    rst_pre = [p for p, w in ins.items() if abs(w - W_RST) < 1e-6]
    if len(set_pre) != 1 or len(rst_pre) != 1:
        raise RuntimeError("P90 Set/Rst 反推失败")
    Set0, Rst0 = set_pre[0], rst_pre[0]

    def pres_of(post, w_target):
        out = []
        a, b = int(W0.indptr[post]), int(W0.indptr[post + 1])
        for k in range(a, b):
            if abs(float(W0.data[k]) - w_target) < 1e-6:
                out.append(int(W0.indices[k]))
        return out

    gS = pres_of(Set0, W_OR)
    gR = pres_of(Rst0, W_OR)
    if len(gS) != 4 or len(gR) != 4:
        raise RuntimeError(f"P90 门反推失败：Set 门 {len(gS)}、Rst 门 {len(gR)}（应各 4）")

    def sel_of(gates):
        out = set()
        for g in gates:
            a, b = int(W0.indptr[g]), int(W0.indptr[g + 1])
            for k in range(a, b):
                p, w = int(W0.indices[k]), float(W0.data[k])
                if abs(w - W_AND) < 1e-6 and p not in chain_set:
                    out.add(p)
        return out

    selS = sel_of(gS)
    selR = sel_of(gR)
    if len(selS) != 1 or len(selR) != 1:
        raise RuntimeError(f"P90 Sel 反推失败：{selS} / {selR}")
    p90 = [S0, Set0, Rst0] + gS + gR + sorted(selS) + sorted(selR)
    if len(p90) != 13 or len(set(p90)) != 13:
        raise RuntimeError(f"P90 节点数 {len(set(p90))} ≠ 13")
    return p90, dict(S=S0, Set=Set0, Rst=Rst0, gS=sorted(gS), gR=sorted(gR),
                     SelS=sorted(selS)[0], SelR=sorted(selR)[0])


# ────────────────────────────────────────────────────────── 运行器（逐拍刺激表）
def build_sched(q, NODE, V_NODE):
    """题 q 的逐拍刺激表：t → [idx…]。只改刺激，不改边。"""
    sched = {}
    for side in ("a", "b"):
        mode, vname = q[side]
        slot = side.upper()
        sel = NODE[f"Sel{slot}_{'S' if mode == 'ON' else 'R'}"]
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
    log("P91  冻结权重的双槽组合：一次接线（4 Sel + 8 AND + 2 OR + 2 槽 + Z），四题只换刺激")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-dual（从 fly-data-frozen 复制，含 P90 的 27 条边；"
        "不碰其他 fly-data-* 目录）")
    if os.path.isdir(DDU):
        for _ in range(5):
            try:
                shutil.rmtree(DDU)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-dual")
    os.makedirs(DDU, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(DSRC, fn), os.path.join(DDU, fn))
    same = (open(os.path.join(DSRC, "weights.npz"), "rb").read()
            == open(os.path.join(DDU, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DDU, fn)) / 1e6:8.1f} MB")
    log(f"    与 fly-data-frozen 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W（frozen），校验 E 链 / I 回路 / nnz（含 P90 的 27 条）")
    W0 = read_W(DDU)
    nnz_base_ok = W0.nnz == BASE_NNZ + P90_ADD
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ + P90_ADD:,} "
        f"（BASE {BASE_NNZ:,} + P90 {P90_ADD}）  {'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:+g}）：{'✓' if ok_inh else '✗'}")

    chain_nodes = list(E) + list(I_LIST)
    chain_set = set(chain_nodes)

    # ─────────────────────────────── [B] 反推 P90 旧节点 + 选 17 个池节点（T2a）
    log("\n[B] 反推 P90 的 13 个旧节点（设计边签名）→ 禁选；再选本设计 17 个池节点")
    log("    （T2a；与 E/I 双向无原生边；无自接；两两双向无原生边；max|w_out| ≤ "
        f"{W_MAX_OUT}；旧 fabric 保持惰性）")
    p90_nodes, p90_map = p90_reuse_nodes(W0, chain_set)
    log(f"    P90 旧节点反推 {len(p90_nodes)} 个 ✓：S=#{p90_map['S']}  "
        f"Set=#{p90_map['Set']}  Rst=#{p90_map['Rst']}")
    log(f"      门 Set {p90_map['gS']}  门 Rst {p90_map['gR']}")
    log(f"      SelS=#{p90_map['SelS']}  SelR=#{p90_map['SelR']}")
    log("    池只出 4 Sel + 8 门 + 2 OR + 2 槽 + 1 Z = 17 个。排序按原生出权最小优先，")
    log("    并对「下游累计 |w| ≥ 单路连续阈」的候选直接剔除（含对 P90 旧节点的累计，")
    log("    链外残余 0 的解析保证）")
    with np.load(os.path.join(DDU, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    banned = set(chain_nodes) | set(p90_nodes)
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
    log(f"    cell_type={CELL_TYPE} {len(members):,} 个；剔除链/旧节点/自接/原生边 {n_clash:,} 个；"
        f"出权 > {W_MAX_OUT} 剔除 {n_big:,} 个；合格 {len(cand):,} 个")

    def out_edges(c):
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        return [(int(W0.indices[k]), float(W0.data[k])) for k in range(s, e)]

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    # 链（E/I）对链外目标的原生+冻结累计 |w| 基底（含指向 P90 旧节点的设计边）
    base_sumw = defaultdict(float)
    for c in chain_nodes:
        for t, w in out_edges(c):
            if t not in chain_set:
                base_sumw[t] += abs(w)
    over_base = sum(1 for x in base_sumw.values() if x >= thr)
    log(f"    链节点对链外目标的累计 |w| 基底：目标 {len(base_sumw):,}  "
        f"最大 {max(base_sumw.values()) if base_sumw else 0:.4f}  超阈 {over_base} 个"
        f"（P90 全链放电残余 0 ⇒ 基底本身安全）")

    picked = []
    pool_sumw = defaultdict(float)
    n_skip_cum = 0
    for c in cand:
        if not all(free_between(c, p) for p in picked):
            continue
        # 累计安全：c 的每个链外、非池目标（含 P90 旧节点），基底 + 已选 + c 自身 < 阈
        bad = False
        for t, w in out_edges(c):
            if t in chain_set or t in picked:
                continue
            if base_sumw[t] + pool_sumw[t] + abs(w) >= thr:
                bad = True
                break
        if bad:
            n_skip_cum += 1
            continue
        picked.append(c)
        for t, w in out_edges(c):
            if t not in chain_set:
                pool_sumw[t] += abs(w)
        if len(picked) == len(NEED):
            break
    log(f"    贪心取 {len(picked)}/{len(NEED)}（累计超阈剔除 {n_skip_cum} 个候选）"
        f"  {'✓' if len(picked) == len(NEED) else '✗ 池不足'}")
    if len(picked) != len(NEED):
        raise RuntimeError(f"池不足：{len(picked)}/{len(NEED)}")
    NODE = dict(zip(NEED, [int(v) for v in picked]))
    for nm in NEED:
        c = NODE[nm]
        log(f"    ⇒ {nm:<7s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={out_wmax(W0, c):.6f}")

    # 值神经元（E 链位置）
    V_NODE = {k: int(E[p]) for k, p in VAL_POS.items()}
    for k, p in VAL_POS.items():
        log(f"    ⇒ {k:<3s} = E[{p}] = #{V_NODE[k]}  （链首放延迟 L={p} 拍）")

    # 零边自检：17 池节点 × (E∪I) 双向全无原生边
    zero_ok = all(edge_val(W0, p, c) is None and edge_val(W0, c, p) is None
                  for p in NODE.values() for c in chain_nodes)
    log(f"    17 池节点 vs {len(chain_nodes)} 个 E/I 双向零原生边："
        f"{'✓' if zero_ok else '✗'}")
    pair_free = all(free_between(NODE[NEED[i]], NODE[NEED[j]])
                    for i in range(len(NEED)) for j in range(i + 1, len(NEED)))
    log(f"    17 节点两两双向无原生边：{'✓' if pair_free else '✗'}")

    sumw = defaultdict(float)
    for nm in NEED:
        for t, w in out_edges(NODE[nm]):
            if t not in chain_set:
                sumw[t] += abs(w)
    mx = max((base_sumw[t] + sumw[t] for t in set(base_sumw) | set(sumw)),
             default=0.0)
    over = sum(1 for t in set(base_sumw) | set(sumw)
               if base_sumw[t] + sumw[t] >= thr)
    log(f"    链+池合并下游累计 |w|（含 P90 旧节点）：最大 {mx:.4f}  "
        f"螺阈(≥{thr:.4f}) 目标 {over} 个  "
        f"{'✓ 解析残余 0' if over == 0 else '✗ 有超阈目标'}")

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未加本设计接线；含 P90 冻结 fabric），CSC 自检 + 静息电平")
    fb = load_fb(DDU, "frozen-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge 链三条 +{CHAIN_W:g}：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank0 = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        未加线真空跑 60 步：全脑放电 {blank0:,}  "
        f"{'✓ 基线静默' if blank0 == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    log(f"        静息：解析 {v_rest:.6f}  实测 v[SA] "
        f"{float(np.asarray(fb.v[NODE['SA']]).ravel()[0]):.6f}")

    d = decay

    def vss(W):
        return v_rest + GAIN * W / (1 - decay)

    # ─────────────────────────────── [D] 方案推演（跑前）
    hr("═")
    log("[D] 方案推演（跑前写死：Z 权重复核 + 双槽写入时序 + 冻结方案 + 预期）")
    hr("═")
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}   v_ss(W) = {v_rest:.6f} + {GAIN / (1 - decay):.6f}*W")
    log(f"    单路连续阈 W_thr = (1−v_rest)*(1−d)/gain = {(1 - v_rest) * (1 - decay) / GAIN:.6f}")
    log("")
    log("    1) 槽→Z 权重复核（双连续源每路 0.103；槽 ON = duty-100 连续放电）：")
    log(f"       槽自持 +30 ⇒ 每拍 v = tonic+gain*30 = {tonic + GAIN * W_SELF:.2f} ≥ 1 "
        f"⇒ duty-100（P90 实测读窗 100/100 同款；槽无链原生边 ⇒ 无 I 干扰）")
    z1 = vss(W_AND)
    z2 = vss(2 * W_AND)
    log(f"       Z 单源（只有一槽 ON）：v_ss = {z1:.6f} < 1 ⇒ 永不点火（OFF 题保持）")
    log(f"       Z 双源（两槽都 ON）：v_ss = {z2:.6f} > 1 ⇒ 点火")
    c_on = GAIN * 2 * W_AND + tonic
    v_cur, n1 = v_rest, 0
    while v_cur < 1.0 and n1 < 100:
        v_cur = v_cur * d + c_on
        n1 += 1
    v_cur, n2 = 0.0, 0
    while v_cur < 1.0 and n2 < 100:
        v_cur = v_cur * d + c_on
        n2 += 1
    log(f"       时序：从静息 {n1} 拍首发（双输入起点后）；从 0 复位再积累 {n2} 拍 ⇒")
    log(f"         双输入下 Z 为周期-{n2} 稳态放电（非 duty-100：单拍注入仅 "
        f"{c_on:.4f} < 1 ⇒ 复位后需 {n2} 拍重回阈上；读窗 100 拍预期 "
        f"≈{100 // n2}–{100 // n2 + 1} 火 —— [G] 如实记录，不粉饰）")
    log(f"       单源从静息单调逼近 {z1:.4f}（无过冲、无漏点火）")
    log("")
    log("    2) 双槽写入时序（4 Sel 设计 + 同窗/分窗）：")
    log("       每条写入路径一个 Sel（SelA_S/SelA_R/SelB_S/SelB_R）⇒ 四条路径完全独立：")
    log("         门只认自己的 Sel ⇒ 槽 A/B 的写入互不干扰，同窗分窗皆可。")
    log("       若用 2 Sel（每槽一个）：极性只能由值身份承担、同槽置位/复位线共用 Sel，")
    log("         串扰分析复杂化 ⇒ 不采用（本设计 4 Sel）。")
    log("       窗口 = 值首放延迟对齐紧窗 [L, L+12)（P90 同款）："
        + "  ".join(f"L({k}=E{VAL_POS[k]})={VAL_POS[k]}" for k in ("V1", "V4")))
    log("       本设计每题每槽只走一条路径（ON→置位线 / OFF→复位线）⇒ 无同槽双写，")
    log("         不依赖「后写者胜」；P90 的顺序窗问题（rst 恒后写）在本设计不存在。")
    for q in QUESTIONS:
        parts = []
        for side in ("a", "b"):
            mode, v = q[side]
            L = VAL_POS[v]
            parts.append(f"{side.upper()}={mode} 窗 [{L},{L + WIN}) "
                         f"Sel{side.upper()}_{'S' if mode == 'ON' else 'R'}+{v}")
        log(f"         {q['tag']}: " + "   ".join(parts))
    log("       同窗/分窗由值延迟唯一决定：Q3/Q4 两槽同值 ⇒ 同窗（Q3 [19,31)、"
        "Q4 [3,15)，不同 Sel 不同门互不干扰）；Q1/Q2 异值 ⇒ 自然分窗。")
    log("       门单发：v_rest 起 6 拍共发 ⇒ L+5/L+6 首发；再点火需 L+17+ 已在窗外 ⇒")
    log("         每窗恰一发；置位线单发 → OR(1.6) 单发 → +60；复位线单发 → −60 直写。")
    log("       串扰防护（解析 + P90 实证）：单源（只有 Sel 或只有 V）v_ss = "
        f"{vss(W_AND):.4f} < 1 永不点火；波驱 V（周期 4 源）+ Sel 连续稳态峰值")
    c_off = GAIN * W_AND + tonic
    peak4 = (c_off * (d ** 3 + d ** 2 + d) + c_on) / (1 - d ** 4)
    peak4s = c_off * (d ** 3 + d ** 2 + d) / (1 - d ** 4)
    log(f"         0.99898 < 1（P90 同款口径）；波驱 V 单源周期 4 峰值 {peak4s:.4f} < 1；")
    log(f"         复核双源周期4 峰值 {peak4:.5f}（本设计 Z 输入是 duty-100 连续、非周期4，")
    log("         此行仅作对照）⇒ 对立极性门、他槽门、未刺激值门全部安全。")
    log("       t∈[100,220) 零刺激（末窗结束于 31）；读窗 t≥220 判定（STEPS=320）。")
    log("")
    log("    3) 冻结验证方案（同 P90）：接线写盘后对 weights.npz 取 md5（md5_1）；")
    log("       空白 + 四题全部跑完后再取 md5（md5_2）；必须一致并写进日志。")
    log("       运行期间只读 W、不回写；四题共用同一份 W 文件（重绑定）。")
    log("")
    log("    4) 预期（四题 + 槽 + 持久性 + 重绑定）：")
    log("       Q1 Z=ON（读窗 ~8–9 火、周期 12；SA/SB 读窗 duty-100 100/100）")
    log("       Q2/Q3/Q4 Z=OFF（读窗 0 火；Z 末电位 ≈0.9428/0.9428/0.7723 单源或静息）")
    log("       槽：Q1 双 ON 100/100；Q2 A ON 100/100、B OFF 0；Q3 A OFF 0、B ON 100/100；")
    log("           Q4 双 OFF 0")
    log("       重绑定：四题同一 weights.npz（md5 相同）、仅刺激不同 ⇒ Q1 ON vs Q2 OFF")
    log("       空白：零刺激 320 步全脑 0；P90 旧 fabric 全程 0（惰性，只被自己 Sel 激活，")
    log("         本设计从不刺激它）；残余 0；nnz = 25,582,997 + 27 + 30")
    log("")
    log("    槽写入量级：+60 ⇒ 单拍注入 gain*60 = 18 ⇒ v≈18.77 必跨阈（P40 同量级）；")
    log(f"      −60 直写单发：静息 v = {v_rest * d + GAIN * W_RST + tonic:.2f}、"
        f"ON 中 v = {GAIN * (W_SELF + W_RST) + tonic:.2f} 均 < 1 ⇒ 熄灭不自起；")
    log(f"      ON 自持：每拍 v = {tonic + GAIN * W_SELF:.2f} ≥ 1 ⇒ duty-100（P90 同）")

    # ─────────────────────────────── [E] 接线 + 冻结
    hr("═")
    log("[E] 接线（一次接成，此后冻结）")
    hr("═")
    spec = []
    for X in ("A", "B"):
        SS, SR = NODE[f"Sel{X}_S"], NODE[f"Sel{X}_R"]
        SetN, SN = NODE[f"Set{X}"], NODE[f"S{X}"]
        for vs in ("1", "4"):
            vx = V_NODE[f"V{vs}"]
            gs = NODE[f"G_{X}S{vs}"]
            gr = NODE[f"G_{X}R{vs}"]
            spec += [
                (vx, gs, W_AND,  f"V{vs}(E{VAL_POS['V' + vs]}) → G_{X}S{vs} 置位门"),
                (SS, gs, W_AND, f"Sel{X}_S → G_{X}S{vs}"),
                (gs, SetN, W_OR, f"G_{X}S{vs} → Set{X}（稀疏 {W_OR:g}/路）"),
                (vx, gr, W_AND,  f"V{vs} → G_{X}R{vs} 复位门"),
                (SR, gr, W_AND, f"Sel{X}_R → G_{X}R{vs}"),
                (gr, SN, W_RST,  f"G_{X}R{vs} → S{X} 复位(−60 直写)"),
            ]
        spec += [
            (SetN, SN, W_SET, f"Set{X} → S{X} 置位(+60)"),
            (SN, SN, W_SELF,  f"S{X} → S{X} 自持(+30)"),
        ]
    spec += [
        (NODE["SA"], NODE["Z"], W_AND, "SA → Z（双连续源 0.103）"),
        (NODE["SB"], NODE["Z"], W_AND, "SB → Z（双连续源 0.103）"),
    ]
    for pre, post, w, lab in spec:
        old = edge_val(W0, pre, post)
        log(f"    接线 {lab:<40s} W[{post}, {pre}] = {w:+g}  原值 "
            f"{old if old is not None else '无(新增)'}")
    n_new = expected_new(W0, [(x, y, z) for x, y, z, _ in spec])
    Wn = add_edges(W0, [(x, y, z) for x, y, z, _ in spec])
    nnz_ok = (Wn.nnz == BASE_NNZ + P90_ADD + n_new == BASE_NNZ + P90_ADD + OUR_ADD
              and n_new == OUR_ADD)
    log(f"    nnz 自检：{BASE_NNZ:,} + {P90_ADD} + {n_new} = "
        f"{BASE_NNZ + P90_ADD + n_new:,}  实测 {Wn.nnz:,}  {'✓' if nnz_ok else '✗'}")
    sz = save_W(DDU, Wn)
    del Wn
    gc.collect()
    md5_1 = md5_file(os.path.join(DDU, "weights.npz"))
    log(f"    写盘 {sz / 1e6:.1f} MB；【冻结 md5_1】{md5_1}")
    fb = load_fb(DDU, "接线后（冻结起点）")
    bad = []
    for pre, post, w, lab in spec:
        got = fb_edge(fb, post, pre)
        if not (isinstance(got, float) and abs(got - w) < 1e-4):
            bad.append((lab, got))
    log(f"    回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad)}")
    # 回读后的零边复核：链→本设计池方向除 8 条 V→门外应全无；本设计池→链全无
    extra = [(p, c) for p in NODE.values() for c in chain_nodes
             if fb_edge(fb, p, c) is not None]
    pool2chain = [(c, p) for p in NODE.values() for c in chain_nodes
                  if fb_edge(fb, c, p) is not None]
    log(f"    链→本设计池的边（应恰为 8 条 V→门）：{len(extra)} 条 "
        f"{'✓' if len(extra) == 8 else '✗'}  {extra if len(extra) != 8 else ''}")
    log(f"    本设计池→链的边（应 0 条）：{len(pool2chain)} 条 "
        f"{'✓' if not pool2chain else '✗'}")
    # 槽与 Z 的零边（vs E 链）显式复核
    szz = all(fb_edge(fb, nm, c) is None and fb_edge(fb, c, nm) is None
              for nm in (NODE["SA"], NODE["SB"], NODE["Z"]) for c in chain_nodes)
    log(f"    槽 SA/SB 与 Z vs E/I 双向零边：{'✓' if szz else '✗'}")

    # ─────────────────────────────── [F] 运行：空白 + 四题
    watch_all = E + list(I_LIST) + [NODE[n] for n in NEED] + p90_nodes

    def report(label, r, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][NODE[n]] for n in NEED)
        p_sum = sum(r["counts"][n] for n in p90_nodes)
        resid = r["total"] - e_sum - i_sum - n_sum - p_sum
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  本设计 {n_sum}  "
            f"P90旧 {p_sum}  ⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   "
            f"耗时 {r['secs']:.1f}s")
        log(f"     E 首放 {[r['first'][e] for e in E]}")
        log(f"     E 放电数 {[r['counts'][e] for e in E]}")
        out = dict(label=label, resid=resid, total=r["total"], p90=p_sum)
        for nm in NEED:
            n = NODE[nm]
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            log(f"     {nm:<7s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                f"末窗{LATE_LBL} {len(late):>3d}  末电位 {r['v'][n]:.6f}  "
                f"周期 {li['G']}  时刻 {compress_ranges(r['times'][n])}")
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"])
        # Z 读窗前后半（持久性用）
        zt = r["times"][NODE["Z"]]
        out["Z"]["h1"] = sum(1 for t in zt if LATE_T <= t < 270)
        out["Z"]["h2"] = sum(1 for t in zt if t >= 270)
        out["per_step_raw"] = r["per_step"]
        return out

    def trace_block(res, nms):
        ps = res["per_step_raw"]
        log("      头 " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log(f"      {nm:<7s}" + bits(ps, NODE[nm], 0, TRACE_N))
        lo = STEPS - 30
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log(f"      {nm:<7s}" + bits(ps, NODE[nm], lo, STEPS))

    hr("═")
    log("[F] 运行（空白 + 四题；同一份冻结 W，只改刺激调度）")
    hr("═")

    res = {}
    r_blank = run_sched(fb, {}, watch_all)
    res["BLANK"] = report("空白（零刺激 320 步）", r_blank,
                          "预期：全脑 0、两槽与 Z 不自点、P90 旧 fabric 0")
    blank_ok = (r_blank["total"] == 0 and res["BLANK"]["SA"]["cnt"] == 0
                and res["BLANK"]["SB"]["cnt"] == 0 and res["BLANK"]["Z"]["cnt"] == 0
                and res["BLANK"]["p90"] == 0)

    for q in QUESTIONS:
        sched = build_sched(q, NODE, V_NODE)
        stim_desc = []
        for side in ("a", "b"):
            mode, v = q[side]
            L = VAL_POS[v]
            stim_desc.append(f"{side.upper()}={mode} [{L},{L + WIN}) "
                             f"Sel{side.upper()}_{'S' if mode == 'ON' else 'R'}+{v}")
        r = run_sched(fb, sched, watch_all)
        res[q["tag"]] = report(
            f"{q['tag']}（A={q['a'][0]}({q['a'][1]})  B={q['b'][0]}({q['b'][1]})）", r,
            f"刺激 {'  '.join(stim_desc)}；期望 Z {'ON' if q['exp'] else 'OFF'}")
        active = [gate_name(side.upper(), q[side][0], q[side][1]) for side in ("a", "b")]
        log("      逐拍（头 40 / 尾 30）：")
        trace_block(res[q["tag"]],
                    ["SelA_S", "SelA_R", "SelB_S", "SelB_R"] + active
                    + ["SetA", "SetB", "SA", "SB", "Z"])

    # ─────────────────────────────── [G] 判据
    hr("═")
    log("[G] 判据汇总")
    hr("═")
    md5_2 = md5_file(os.path.join(DDU, "weights.npz"))
    c_q, c_slot = {}, {}
    for q in QUESTIONS:
        r = res[q["tag"]]
        zgot = r["Z"]["on"]
        c_q[q["tag"]] = (zgot == q["exp"])
        log(f"  判据·四题  {q['tag']}: Z 末窗 "
            f"{'ON' if zgot else 'OFF'}  期望 {'ON' if q['exp'] else 'OFF'}  "
            f"{'✓' if c_q[q['tag']] else '✗'}   （{q['note']}）")
        a_exp, b_exp = q["a"][0] == "ON", q["b"][0] == "ON"
        a_got, b_got = r["SA"]["on"], r["SB"]["on"]
        c_slot[q["tag"]] = (a_got == a_exp) and (b_got == b_exp)
        log(f"            槽 A {'ON' if a_got else 'OFF'}（期望 "
            f"{'ON' if a_exp else 'OFF'}）  槽 B {'ON' if b_got else 'OFF'}（期望 "
            f"{'ON' if b_exp else 'OFF'}）  {'✓' if c_slot[q['tag']] else '✗'}")
    persist = {}
    for q in QUESTIONS:
        r = res[q["tag"]]
        ok_p = True
        for side, nm in (("a", "SA"), ("b", "SB")):
            exp_on = q[side][0] == "ON"
            want = STEPS - LATE_T if exp_on else 0
            got = r[nm]["late"]
            if got != want:
                ok_p = False
            log(f"  判据·槽持久  {q['tag']} {nm}: 读窗 {LATE_LBL} 放电 {got}/{want}  "
                f"{'✓' if got == want else '✗'}"
                + ("（自持 duty-100）" if exp_on else "（OFF 保持）"))
        if q["exp"]:
            z_ok = (r["Z"]["late"] > 0 and r["Z"]["h1"] > 0 and r["Z"]["h2"] > 0)
            log(f"  判据·Z 持久  {q['tag']}: 读窗 {LATE_LBL} Z 放电 {r['Z']['late']}/100  "
                f"前半 [220,270) {r['Z']['h1']} 火、后半 [270,320) {r['Z']['h2']} 火  "
                f"周期 {r['Z']['G']}  末电位 {r['Z']['v_end']:.6f}  "
                f"{'✓ 双半窗均有火 ⇒ 周期-12 稳态保持（非 duty-100，AND 积累动力学，如实记录）' if z_ok else '✗'}")
        else:
            z_ok = (r["Z"]["late"] == 0)
            log(f"  判据·Z 持久  {q['tag']}: 读窗 {LATE_LBL} Z 放电 {r['Z']['late']}/100  "
                f"末电位 {r['Z']['v_end']:.6f}（单源≈0.9428 / 静息≈0.7723）  "
                f"{'✓ OFF 保持' if z_ok else '✗ 有漏点火'}")
        persist[q["tag"]] = ok_p and z_ok
    log(f"  判据·Q4 Z 末电位 {res['Q4']['Z']['v_end']:.6f}、读窗 {res['Q4']['Z']['late']} 火、"
        f"首放 {res['Q4']['Z']['first']}  "
        f"{'（双 OFF 无漏点火 ✓）' if res['Q4']['Z']['late'] == 0 else '（有漏点火 → [H] 解释）'}")
    q1_on = res["Q1"]["Z"]["on"]
    q2_on = res["Q2"]["Z"]["on"]
    rebind = (q1_on and not q2_on and md5_1 == md5_2)
    log(f"  判据·重绑定  Q1 Z={'ON' if q1_on else 'OFF'} Q2 Z={'ON' if q2_on else 'OFF'} "
        f"且 md5_1==md5_2 ⇒ 同一边、只换刺激、结论相反  {'✓' if rebind else '✗'}")
    freeze_ok = (md5_1 == md5_2)
    log(f"  判据·冻结    md5_1 = {md5_1}")
    log(f"               md5_2 = {md5_2}  "
        f"{'✓ 一致（权重未被任何运行改动）' if freeze_ok else '✗ 不一致'}")
    zero_ok2 = all(edge_val(W0, p, c) is None and edge_val(W0, c, p) is None
                   for p in NODE.values() for c in chain_nodes)
    log(f"  判据·零边    17 池节点 vs E/I 双向无原生边  "
        f"{'✓' if zero_ok2 else '✗'}（槽 SA/SB 与 Z 的零边 [E] 已显式复核）")
    log(f"  判据·nnz     {nnz_ok}（BASE + 27 + 30）")
    run_tags = ["BLANK"] + [q["tag"] for q in QUESTIONS]
    resid_ok = all(res[t]["resid"] == 0 for t in run_tags)
    log(f"  判据·残余    "
        + "  ".join(f"{t}={res[t]['resid']}" for t in run_tags)
        + f"  {'✓ 全部 0' if resid_ok else '✗'}")
    p90_ok = all(res[t]["p90"] == 0 for t in run_tags)
    log(f"  判据·P90 惰性  "
        + "  ".join(f"{t}={res[t]['p90']}" for t in run_tags)
        + f"  {'✓ 旧 fabric 全程 0' if p90_ok else '✗ 被意外激活'}")
    log(f"  判据·空白    全脑 {r_blank['total']}、SA/SB/Z 放电 "
        f"{res['BLANK']['SA']['cnt']}/{res['BLANK']['SB']['cnt']}/"
        f"{res['BLANK']['Z']['cnt']}  {'✓' if blank_ok else '✗'}")

    ok_all = (all(c_q.values()) and all(c_slot.values()) and all(persist.values())
              and rebind and freeze_ok and zero_ok2 and nnz_ok and resid_ok
              and blank_ok and p90_ok)

    # ─────────────────────────────── [H] 失败分层定位（不调参）
    hr("═")
    log("[H] 失败分层定位（槽 → Z 组合 → 别的；只诊断，不调参）")
    hr("═")
    failed = [q for q in QUESTIONS if not c_q[q["tag"]]]
    if not failed:
        log("    四题全部符合期望，无需分层定位。")
    for q in failed:
        r = res[q["tag"]]
        log(f"    {q['tag']}（期望 Z {'ON' if q['exp'] else 'OFF'}，实测 "
            f"{'ON' if r['Z']['on'] else 'OFF'}）：")
        a_exp, b_exp = q["a"][0] == "ON", q["b"][0] == "ON"
        slot_bad = []
        for side, nm, exp_on in (("A", "SA", a_exp), ("B", "SB", b_exp)):
            if r[nm]["on"] != exp_on:
                slot_bad.append(side)
                mode, v = q[side]
                log(f"      槽 {side} 没写对：期望 {'ON' if exp_on else 'OFF'}（{mode} {v}、"
                    f"窗 [{VAL_POS[v]},{VAL_POS[v] + WIN})，实测 "
                    f"{'ON' if r[nm]['on'] else 'OFF'}：首放 {r[nm]['first']} "
                    f"总 {r[nm]['cnt']} 末窗 {r[nm]['late']} 末电位 {r[nm]['v_end']:.6f} "
                    f"时刻 {compress_ranges(r[nm]['times'])}")
                g = gate_name(side, mode, v)
                log(f"        ① 槽层：{g} 首放 {r[g]['first']} 总 {r[g]['cnt']}；"
                    f"Set{side} 首放 {r['Set' + side]['first']}（置位线）/"
                    f"复位门时刻见上（复位线直写）")
        if slot_bad:
            log(f"      ⇒ ① 槽没写对（{'/'.join(slot_bad)}），先修写入时序/门；不调参。")
            continue
        if r["Z"]["on"] == q["exp"]:
            log("      ③ 判定与期望一致却入列 —— 内部不一致，检查 report 逻辑。")
            continue
        log(f"      ② Z 没组合：两槽末窗都正确（SA {'ON' if r['SA']['on'] else 'OFF'} / "
            f"SB {'ON' if r['SB']['on'] else 'OFF'}），但 Z "
            f"{'ON' if r['Z']['on'] else 'OFF'}：首放 {r['Z']['first']} "
            f"总 {r['Z']['cnt']} 末窗 {r['Z']['late']} 末电位 {r['Z']['v_end']:.6f} "
            f"时刻 {compress_ranges(r['Z']['times'])}")
        if q["exp"] and not r["Z"]["on"]:
            both = max(r["SA"]["first"] or 0, r["SB"]["first"] or 0)
            log(f"        双输入起点 ≈ t={both}（两槽中较晚首放）；解析：单源 "
                f"{vss(W_AND):.4f} < 1、双源 {vss(2 * W_AND):.4f} > 1、"
                f"静息首发 6 拍、复位再积累 12 拍 ⇒ Z 首火应在 ≈{both + 6}；")
            log("        若 Z 全程静默 ⇒ 槽→Z 两条 0.103 边/窗口问题（允许按解析复核一次）。")
        if (not q["exp"]) and r["Z"]["on"]:
            log(f"        漏点火：Z 读窗 {r['Z']['late']} 火、末电位 {r['Z']['v_end']:.6f}、"
                f"时刻 {compress_ranges(r['Z']['times'])} —— 单源应卡在 "
                f"{vss(W_AND):.4f} < 1；查是否某槽意外 ON 或 Z 收到设计外输入。")

    # ─────────────────────────────── [I] 结论
    hr("═")
    log("[I] 结论")
    hr("═")
    if ok_all:
        log("  ⇒ 成：冻结权重下的双槽组合达成 —— 一次接线、四题只换刺激：")
        log("    四题 Z 判定 ON/OFF/OFF/OFF 全对；两槽各自写入判定全对；")
        log("    槽读窗持久性全过（ON duty-100 100/100、OFF 全 0）；")
        log(f"    Z 持久性：Q1 读窗双半窗均有火（周期 {res['Q1']['Z']['G']}、"
            f"{res['Q1']['Z']['late']}/100，AND 移位动力学的稳态保持，如实记录非 duty-100）；"
            f"Q2–Q4 全 0；")
        log(f"    重绑定成立（四题同一 weights.npz md5={md5_1[:16]}…、仅刺激不同、"
            f"Q1 ON vs Q2 OFF 结论相反）；md5 冻结前后一致；")
        log("    槽与 Z 的 E 链零边、nnz BASE+27+30、残余 0、空白 0、P90 旧 fabric 惰性 0 全过。")
        log("    ⇒ 两个「念头」写进各自槽后，在冻结接线上组合出结论 —— 双槽 AND 成立。")
    else:
        log("  ⇒ 未全过，按 [H] 分层定位如实报告；不调参、不凑成功。")
    log(f"\n输出：results/p91_stdout.txt（由启动重定向）  数据：data/fly-data-dual/")
    hr("═")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        raise
    sys.exit(0)
