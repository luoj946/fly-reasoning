"""P95：冻结权重下的「惊讶 / 预测误差」——预测与实际不符时惊醒

问题
----
P94 实现了犹豫与回溯（验证失败擦候选换备选）。本实验在同一体系上实现
「预测 → 实际 → 惊讶检测 → 惊醒」（只改刺激、不改边，weights.npz 全程冻结）：
  1. 预测槽 SP 与实际槽 SA（锁存结构同 P94：+60/−60/+30 自持，2 置位门 + OR 汇总 + 2 复位门直写）；
  2. 惊讶检测 SUR = SP XOR SA：
       NotP = NOT(SP)、NotA = NOT(SA)（电平取反：ZD → Not* +3.0，源 → Not* −3.2；
       源 duty-100 持续 ON 时净 −0.2 ⇒ v_ss=0.4413 静默，源 OFF 时 Not* 占空 100%）
       X1 = AND(SP, NotA)（预测了却没发生）、X2 = AND(NotP, SA)（没预测却发生）
       SUR = OR(X1, X2)（两输入为 AND 输出的周期12稀疏源 ⇒ 稀疏口径 1.6/路）
  3. 惊醒节点 W：平时静默，SUR 亮时被置位（SUR → W +60），W 自持 +30（被惊动后持续警觉）。

结构（复用 P94 锁存/NOT/AND/OR 口径；新开 23 个 T2a 池节点，新增 41 条边）
--------------------------------------------------------------------
    v ← v*decay + gain*ΣW*s + tonic    decay=0.818731  tonic=0.14  gain=0.3
    v_rest = 0.772332   v_ss(W) = 0.772332 + 1.654997*W
    单路连续阈 W_thr = 0.137564
    双槽 SP / SA：Set → +60 置位 / 复位门 → −60 直写 / 自持 +30
        置位线（每槽 2 门 + OR 汇总）：G_{X}S{1,4} = AND(V{1,4}, Sel{X}_S) 每路 0.103
            → Set{X} = OR(两门) 稀疏口径 1.6 → S{X} +60
        复位线（每槽 2 门直写 −60）：G_{X}R{1,4} = AND(V{1,4}, Sel{X}_R) 每路 0.103
            → S{X} −60 直连
    常驱动 ZD：自持 +30（刺激期单拍点火后 duty-100；空白运行不刺激 ⇒ 0）
    电平取反 NotP：ZD → NotP +3.0，SP → NotP −3.2；NotA 同构（源为 SA）
    X1 = AND(SP, NotA)、X2 = AND(NotP, SA)：每路 0.103
    SUR = OR(X1, X2)：1.6/路（稀疏输入口径）
    惊醒 W：SUR → W +60，W → W +30
    值 V1..V4 = E19/E12/E7/E3（本设计用 V1/V4，均满足 index ≥ 3）
    池节点 23 = 4 Sel + 8 写入门 + 2 OR + 2 槽 + 7 机制(ZD/NotP/NotA/X1/X2/SUR/W)（T2a）
    从 data/fly-data-hesitate 复制到 data/fly-data-surprise；反推并禁选
    P90(13) + P91(17) + P92(28) + P93(28) + P94(37) 共 123 个旧节点（旧 fabric 全程保持惰性 0）。

三道题（同一份冻结 weights.npz，仅刺激不同）
----------------------------------------------------------------------
    - 一致题 (MATCH)  ：写入 SP=ON(V1[19,31))、SA=ON(V4[3,15))，t=35 点火 ZD
        ⇒ SA=ON 压死 NotA、SP=ON 压死 NotP ⇒ X1/X2 全静默 ⇒ SUR 不亮、W 不亮（安心）。
    - 意外题一 (UNEXP1)：写入 SP=ON(V1)、SA=OFF(V4)，t=35 点火 ZD
        ⇒ NotA 占空 100% ⇒ X1 = SP ∧ NotA 点火 ⇒ SUR 亮 ⇒ W 被置位（预测了却没发生）。
    - 意外题二 (UNEXP2)：写入 SP=OFF(V1)、SA=ON(V4)，t=35 点火 ZD
        ⇒ NotP 占空 100% ⇒ X2 = NotP ∧ SA 点火 ⇒ SUR 亮 ⇒ W 被置位（没预测却发生）。
    记录每一步发生时刻（P 写入、A 写入/缺席、ZD 点火、SUR 触发、W 置位），验证因果序。

判据：三题 SUR/W 判定全对（一致题不亮、两种意外都亮）；因果时序链一致；
      W 读窗持久性；md5 前后一致；重绑定；零边；nnz 自检；残余 0；空白 0；
      旧 P90-P94 fabric 惰性 0。
      日志同时写入 results/p95_stdout.txt。
"""
from __future__ import annotations

import gc
import hashlib
import os
import shutil
import sys
import time
from collections import defaultdict, deque

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DSRC = os.path.join(ROOT, "data", "fly-data-hesitate")           # 源（只读，含 P90–P94 共 223 边）
DHES = os.path.join(ROOT, "data", "fly-data-surprise")           # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p95_stdout.txt")

STEPS = 320
DRIVE = 25.0
GAIN = 0.3
WIN = 12                                 # 写入紧窗长度（AND 恰好点火一次）
T_ZD_IGNITE = 35                         # 常驱动 ZD 点火拍（在 SP 与 SA 均稳定锁存后）
BACKTRACK_DELAY = 20                     # （P94 遗留常量，本设计无回溯，不使用）

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0            # Set → S 置位
W_RST = -60.0           # 复位门 / D → S 复位（直写）
W_SELF = 30.0           # S / ZD → 自身自持
W_AND = 0.103           # 双连续源 → AND（窗口 (0.0688, 0.1376) 内）
W_F3_FALL = 0.58        # 旧 P92/P93 Fall 稀疏边口径（仅用于反推旧节点）
W_OR = 1.6              # AND(稀疏单发) → SetX，稀疏口径
W_NOT_Z = 3.0           # NOT 电平取反：常驱动 ZD → NotE
W_NOT_INH = -3.2        # NOT 电平取反：源 SE → NotE（SE duty-100 时净 −0.2 ⇒ v_ss=0.4413 静默）

BASE_NNZ = 25582997
P90_ADD = 27                                # P90 已有设计边（13 节点）
P91_ADD = 30                                # P91 已有设计边（17 节点）
P92_ADD = 50                                # P92 已有设计边（28 节点）
P93_ADD = 50                                # P93 已有设计边（28 节点）
P94_ADD = 66                                # P94 已有设计边（37 节点）
OUR_ADD = 41                                # 本设计新增边：2*14 写入锁存 + 13 惊讶/惊醒机制
CELL_TYPE = "T2a"
W_MAX_OUT = 0.12
LATE_T = 220
LATE_LBL = "(≥220)"
TRACE_N = 120

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 值神经元：名字 → E 链位置（均满足 index >= 3；首放延迟 L = 位置）
VAL_POS = {"V1": 19, "V2": 12, "V3": 7, "V4": 3}

SLOT_KEYS = ("P", "A")

# 23 个池节点：4 选择 + 8 写入门 + 2 汇总 OR + 2 槽 + 7 惊讶/惊醒机制
NEED = [
    "SelP_S", "SelP_R", "SelA_S", "SelA_R",
    "G_PS1", "G_PS4", "G_PR1", "G_PR4",
    "G_AS1", "G_AS4", "G_AR1", "G_AR4",
    "SetP", "SetA",
    "SP", "SA",
    "ZD", "NotP", "NotA", "X1", "X2", "SUR", "W",
]

SLOTS = ("SP", "SA")
MECH = ("ZD", "NotP", "NotA", "X1", "X2", "SUR", "W")
CORE = SLOTS + MECH


# ────────────────────────────────────────────────────────── 日志
_LOG_FH = None


def init_log(path):
    """同时写 stdout 与 results/p95_stdout.txt；若 stdout 已被重定向到同文件则不重复写。"""
    global _LOG_FH
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                           # noqa: BLE001
        pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        if os.path.exists(path):
            st_out = os.fstat(sys.stdout.fileno())
            st_file = os.stat(path)
            if (st_out.st_ino != 0 and st_out.st_ino == st_file.st_ino
                    and st_out.st_dev == st_file.st_dev):
                _LOG_FH = None
                return
    except Exception:                                           # noqa: BLE001
        pass
    _LOG_FH = open(path, "w", encoding="utf-8")


def close_log():
    global _LOG_FH
    if _LOG_FH is not None:
        _LOG_FH.close()
        _LOG_FH = None


def log(msg=""):
    print(msg, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(msg + "\n")
        _LOG_FH.flush()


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
    """('X', 'ON', 'V1') → 'G_XS1'；('E2', 'ON', 'V1') → 'G_E2S1'"""
    return f"G_{slot}{'S' if mode == 'ON' else 'R'}{vname[1:]}"


def add_slot_write(sched, slot, mode, vname, base_t, NODE, V_NODE):
    """往逐拍刺激表 sched 追加一次槽写入（持续 WIN 拍，起始于 base_t + L）。"""
    sel = NODE[f"Sel{slot}_{'S' if mode == 'ON' else 'R'}"]
    v = V_NODE[vname]
    t0 = base_t + VAL_POS[vname]
    for t in range(t0, min(t0 + WIN, STEPS)):
        lst = sched.setdefault(t, [])
        for n in (sel, v):
            if n not in lst:
                lst.append(n)
    return t0, min(t0 + WIN, STEPS)


def erase_time_of(ts):
    """返回锁存槽被擦除的首拍时刻：先有放电，随后熄灭直至末拍，则擦除时刻 = last + 1；
    若从未放电或一直持续到末拍（STEPS - 1），返回 None。"""
    if not ts:
        return None
    last_t = ts[-1]
    if last_t >= STEPS - 1:
        return None
    return int(last_t + 1)


# ────────────────────────────────────────────────────────── 反推 P90(13)+P91(17)+P92(28)+P93(28)+P94(37) 旧节点
def old_fabric_nodes(W0, chain_set):
    """从 fly-data-hesitate（含 P90 27 + P91 30 + P92 50 + P93 50 + P94 66 共 223 边）按结构签名反推全部 123 个旧节点。

    签名区分：
      - P90 槽（1 个）：自环 +30，入 1 条 +60（Set0，入 4 条 1.6）与 1 条 −60（Rst0，入 4 条 1.6）→ 13 节点
      - P94 的 SX 槽（1 个）：自环 +30，入 1 条 +60（SetX）与 3 条 −60（2 复位门 + 验证失败检测器 D）
        由 D 反推 NotE（D 的另一条 W_AND 入边）、ZD（NotE 的 +3.0 入边）、SE（NotE 的 −3.2 入边）、
        A（SX 与 SE 共同指向的 W_AND 节点）
      - 其余 10 个双复位门槽（入 1 条 +60 与 2 条 −60，已剔除 SE）：
          * 6 个槽各自指向 2 个双槽 AND → P92(28) + P93(28)
          * 4 个槽各自指向 1 个双槽 AND → 拆为 2 组 × 2 槽，分别为 P91(17) 与 P94 的 SY/SE2/A2(17)
            P94 合计 = SX(8) + SE(8) + SY(8) + SE2(8) + {ZD, NotE, D, A, A2}(5) = 37 节点
    """
    def pres_of(post, w_target):
        out = []
        a, b = int(W0.indptr[post]), int(W0.indptr[post + 1])
        for k in range(a, b):
            if abs(float(W0.data[k]) - w_target) < 1e-6:
                out.append(int(W0.indices[k]))
        return out

    def sel_of(gates):
        out = set()
        for g in gates:
            a, b = int(W0.indptr[g]), int(W0.indptr[g + 1])
            for k in range(a, b):
                p, w = int(W0.indices[k]), float(W0.data[k])
                if abs(w - W_AND) < 1e-6 and p not in chain_set:
                    out.add(p)
        return out

    def is_reset_gate(g):
        a, b = int(W0.indptr[g]), int(W0.indptr[g + 1])
        return any(int(W0.indices[k]) in chain_set and abs(float(W0.data[k]) - W_AND) < 1e-6
                   for k in range(a, b))

    diag = np.asarray(W0.diagonal(), dtype=np.float64)
    cands = np.flatnonzero(np.abs(diag - W_SELF) < 1e-6).tolist()
    p90_slots, dual_tri_slots, p94_sx_slots = [], [], []
    for s0 in cands:
        set_pre = pres_of(s0, W_SET)
        rst_pre = pres_of(s0, W_RST)
        if len(set_pre) == 1 and len(rst_pre) == 1:
            p90_slots.append((s0, set_pre[0], rst_pre[0]))
        elif len(set_pre) == 1 and len(rst_pre) == 2:
            dual_tri_slots.append((s0, set_pre[0], sorted(rst_pre)))
        elif len(set_pre) == 1 and len(rst_pre) == 3:
            p94_sx_slots.append((s0, set_pre[0], sorted(rst_pre)))

    if len(p90_slots) != 1:
        raise RuntimeError(f"P90 槽反推失败：候选 {len(p90_slots)} 个（应恰 1）")
    if len(p94_sx_slots) != 1:
        raise RuntimeError(f"P94 SX 槽反推失败：候选 {len(p94_sx_slots)} 个（应恰 1）")
    if len(dual_tri_slots) != 11:
        raise RuntimeError(f"P91+P92+P93+P94 双复位门槽反推失败：候选 {len(dual_tri_slots)} 个（应恰 11）")

    # P90 (13 节点)
    S0, Set0, Rst0 = p90_slots[0]
    gS0 = pres_of(Set0, W_OR)
    gR0 = pres_of(Rst0, W_OR)
    if len(gS0) != 4 or len(gR0) != 4:
        raise RuntimeError(f"P90 门反推失败：Set 门 {len(gS0)}、Rst 门 {len(gR0)}（应各 4）")
    selS0 = sel_of(gS0)
    selR0 = sel_of(gR0)
    if len(selS0) != 1 or len(selR0) != 1:
        raise RuntimeError(f"P90 Sel 反推失败：{selS0} / {selR0}")
    p90 = [S0, Set0, Rst0] + sorted(gS0) + sorted(gR0) + sorted(selS0) + sorted(selR0)
    if len(set(p90)) != 13:
        raise RuntimeError(f"P90 节点数 {len(set(p90))} ≠ 13")

    # P94 核心链：SX → D → NotE → (ZD, SE) → A
    W_csc = W0.tocsc()
    SX94, SetX94, rstX_all = p94_sx_slots[0]
    gRX94 = sorted(g for g in rstX_all if is_reset_gate(g))
    d_cands = [g for g in rstX_all if not is_reset_gate(g)]
    if len(gRX94) != 2 or len(d_cands) != 1:
        raise RuntimeError(f"P94 SX 复位入边拆分失败：gR={gRX94} D={d_cands}")
    D94 = d_cands[0]
    d_pres = pres_of(D94, W_AND)
    note_cands = [p for p in d_pres if p != SX94]
    if len(note_cands) != 1:
        raise RuntimeError(f"P94 NotE 反推失败：D 入边 {d_pres}")
    NotE94 = note_cands[0]
    zd_cands = pres_of(NotE94, W_NOT_Z)
    se_cands = pres_of(NotE94, W_NOT_INH)
    if len(zd_cands) != 1 or len(se_cands) != 1:
        raise RuntimeError(f"P94 ZD/SE 反推失败：ZD={zd_cands} SE={se_cands}")
    ZD94, SE94 = zd_cands[0], se_cands[0]

    # A94 = SX94 与 SE94 共同指向的 W_AND 节点
    def and_outs(pre):
        a, b = int(W_csc.indptr[pre]), int(W_csc.indptr[pre + 1])
        return {int(W_csc.indices[k]) for k in range(a, b) if abs(float(W_csc.data[k]) - W_AND) < 1e-6}

    a_cands = sorted(and_outs(SX94) & and_outs(SE94))
    if len(a_cands) != 1:
        raise RuntimeError(f"P94 A 反推失败：候选 {a_cands}")
    A94 = a_cands[0]

    slot_info = {sx: (setx, grx) for sx, setx, grx in dual_tri_slots}
    slot_info[SX94] = (SetX94, gRX94)
    if SE94 not in slot_info:
        raise RuntimeError(f"P94 SE #{SE94} 未在双复位门槽中")

    # 其余 10 个双复位门槽（P91 2 槽 + P92 3 槽 + P93 3 槽 + P94 SY/SE2 2 槽）
    rem_slot_ids = [sx for sx, _, _ in dual_tri_slots if sx != SE94]
    and_posts = defaultdict(list)          # post -> [来自 10 槽的 pre 列表]
    for sx in rem_slot_ids:
        a, b = int(W_csc.indptr[sx]), int(W_csc.indptr[sx + 1])
        for k in range(a, b):
            if abs(float(W_csc.data[k]) - W_AND) < 1e-6:
                and_posts[int(W_csc.indices[k])].append(sx)

    pair_ands = {p: sorted(pres) for p, pres in and_posts.items() if len(pres) == 2}
    if len(pair_ands) != 8:
        raise RuntimeError(f"P91/P92/P93/P94(A2) 双槽 AND 反推失败：候选 {len(pair_ands)} 个（应恰 8）")

    slot_pair_cnt = defaultdict(int)
    for p, pres in pair_ands.items():
        for sx in pres:
            slot_pair_cnt[sx] += 1

    pair2_s_ids = sorted(sx for sx in rem_slot_ids if slot_pair_cnt[sx] == 1)
    tri_s_ids = sorted(sx for sx in rem_slot_ids if slot_pair_cnt[sx] == 2)
    if len(pair2_s_ids) != 4 or len(tri_s_ids) != 6:
        raise RuntimeError(f"双槽/三槽划分失败：双槽组={len(pair2_s_ids)}(应4) 三槽组={len(tri_s_ids)}(应6)")

    def collect_slot_nodes(s_ids, tag):
        nodes, detail = [], []
        for sx in s_ids:
            setx, grx = slot_info[sx]
            gsx = pres_of(setx, W_OR)
            if len(gsx) != 2:
                raise RuntimeError(f"{tag} Set 门反推失败：{len(gsx)} ≠ 2")
            sels = sel_of(gsx)
            selr = sel_of(grx)
            if len(sels) != 1 or len(selr) != 1:
                raise RuntimeError(f"{tag} Sel 反推失败：{sels} / {selr}")
            nodes += [sx, setx] + sorted(gsx) + sorted(grx) + sorted(sels) + sorted(selr)
            detail.append(dict(S=sx, Set=setx, gS=sorted(gsx), gR=sorted(grx),
                               SelS=sorted(sels)[0], SelR=sorted(selr)[0]))
        return nodes, detail

    # 拆出两组 2 槽分量：P91(17) 与 P94 的 SY/SE2/A2(17)
    pair2_set = set(pair2_s_ids)
    two_groups = []
    for p, pres in pair_ands.items():
        if set(pres) <= pair2_set:
            two_groups.append((sorted(pres), p))
    if len(two_groups) != 2:
        raise RuntimeError(f"P91 / P94(A2) 双槽分组失败：{two_groups}")
    # 按槽节点贪心出权排序区分先后（P91 早于 P94 选点，若出权相等按最小节点号）
    two_groups.sort(key=lambda grp: (min(round(out_wmax(W0, s), 6) for s in grp[0]), min(grp[0])))
    p91_s_ids, Z91 = two_groups[0]
    p94_pair_s_ids, A2_94 = two_groups[1]

    # P91 (17 节点)
    p91, p91_detail = collect_slot_nodes(p91_s_ids, "P91")
    p91.append(Z91)
    if len(set(p91)) != 17:
        raise RuntimeError(f"P91 节点数 {len(set(p91))} ≠ 17")

    # P94 (37 节点)
    p94_slots_all = [SX94, SE94] + p94_pair_s_ids
    p94, p94_detail = collect_slot_nodes(p94_slots_all, "P94")
    p94 += [ZD94, NotE94, D94, A94, A2_94]
    if len(set(p94)) != 37:
        raise RuntimeError(f"P94 节点数 {len(set(p94))} ≠ 37")

    # 按共享双槽 AND 的连通分量拆分 P92 (3 槽) 与 P93 (3 槽)
    tri_set = set(tri_s_ids)
    adj = defaultdict(set)
    for p, pres in pair_ands.items():
        if set(pres) <= tri_set:
            u, v = pres
            adj[u].add(v)
            adj[v].add(u)
    seen, comps = set(), []
    for s in tri_s_ids:
        if s in seen:
            continue
        q, comp = deque([s]), []
        seen.add(s)
        while q:
            u = q.popleft()
            comp.append(u)
            for nb in adj[u]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        comps.append(sorted(comp))
    comps.sort(key=lambda c: c[0])
    if len(comps) != 2 or any(len(c) != 3 for c in comps):
        raise RuntimeError(f"P92/P93 连通分量拆分失败：{comps}（应为 2 组 × 3 槽）")

    def collect_tri_group(s_ids, tag):
        nodes, detail = collect_slot_nodes(s_ids, tag)
        s_set = set(s_ids)
        f_nodes = sorted(p for p, pres in pair_ands.items() if set(pres) < s_set)
        if len(f_nodes) != 3:
            raise RuntimeError(f"{tag} F1/F2/F3 反推失败：候选 {f_nodes}（应恰 3）")
        fall_hits = []
        for fn in f_nodes:
            a, b = int(W_csc.indptr[fn]), int(W_csc.indptr[fn + 1])
            for k in range(a, b):
                if abs(float(W_csc.data[k]) - W_F3_FALL) < 1e-6:
                    cand_fall = int(W_csc.indices[k])
                    sc_pres = [sx for sx in and_posts.get(cand_fall, []) if sx in s_set]
                    if len(sc_pres) == 1:
                        fall_hits.append((cand_fall, fn, sc_pres[0]))
        if len(fall_hits) != 1:
            raise RuntimeError(f"{tag} Fall 反推失败：候选 {fall_hits}（应恰 1）")
        fall_n, f3_n, sc_n = fall_hits[0]
        nodes += f_nodes + [fall_n]
        if len(set(nodes)) != 28:
            raise RuntimeError(f"{tag} 节点数 {len(set(nodes))} ≠ 28")
        return nodes, dict(slots=detail, F=f_nodes, F3=f3_n, SC=sc_n, Fall=fall_n)

    p92, p92_info = collect_tri_group(comps[0], "P92")
    p93, p93_info = collect_tri_group(comps[1], "P93")

    all_old = p90 + p91 + p92 + p93 + p94
    if len(set(all_old)) != 123:
        raise RuntimeError(f"P90+P91+P92+P93+P94 去重节点数 {len(set(all_old))} ≠ 123")
    return p90, p91, p92, p93, p94, dict(
        p90=dict(S=S0, Set=Set0, Rst=Rst0, gS=sorted(gS0), gR=sorted(gR0),
                 SelS=sorted(selS0)[0], SelR=sorted(selR0)[0]),
        p91=dict(slots=p91_detail, Z=Z91),
        p92=p92_info,
        p93=p93_info,
        p94=dict(slots=p94_detail, SX=SX94, SE=SE94, ZD=ZD94, NotE=NotE94,
                 D=D94, A=A94, A2=A2_94),
    )


# ────────────────────────────────────────────────────────── 运行器（支持事件触发回溯刺激调度）
def build_phase1_sched(p_mode, a_mode, NODE, V_NODE):
    """刺激表：写入 SP（ON/OFF，用 V1）与 SA（ON/OFF，用 V4），t=T_ZD_IGNITE 点火 ZD。"""
    sched = {}
    win_p = add_slot_write(sched, "P", p_mode, "V1", 0, NODE, V_NODE)
    win_a = add_slot_write(sched, "A", a_mode, "V4", 0, NODE, V_NODE)
    lst = sched.setdefault(T_ZD_IGNITE, [])
    if NODE["ZD"] not in lst:
        lst.append(NODE["ZD"])
    return sched, dict(win_p=win_p, win_a=win_a, t_zd=T_ZD_IGNITE)


def run_sched(fb, sched, watch, on_d_fire=None, d_node=None):
    """逐拍推进 STEPS 步。

    若提供 on_d_fire(t_d, sched) 与 d_node：当 d_node 首次放电于 t_d 时，
    调用 on_d_fire(t_d, sched) 动态向 sched 排入备选 Y 与 E2 的写入刺激（全程不改权重）。
    """
    fb.gain = float(GAIN)
    fb.reset(seed=11)
    sched = {t: list(v) for t, v in sched.items()}
    watch = list(watch)
    wset = set(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    per_step = []
    total = 0
    bt_info = None
    t0 = time.time()
    for t in range(STEPS):
        idxs = sched.get(t)
        if idxs:
            for idx in idxs:
                fb.stimulate(np.array([idx], dtype=np.int64), DRIVE)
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
            if on_d_fire is not None and d_node is not None and bt_info is None and d_node in fs:
                bt_info = on_d_fire(t, sched)
        else:
            per_step.append([])
    v = {n: float(np.asarray(fb.v[n]).ravel()[0]) for n in watch}
    return dict(total=total, counts=counts, first=first, times=times,
                per_step=per_step, v=v, bt_info=bt_info, secs=time.time() - t0)


# ────────────────────────────────────────────────────────── 主流程
def main():
    init_log(LOG_PATH)
    hr("═")
    log("P95  冻结权重下的「惊讶 / 预测误差」：预测与实际不符时 SUR 触发并惊醒 W")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-surprise（从 fly-data-hesitate 复制，含 P90 27 + P91 30 + P92 50 + P93 50 + P94 66 = 223 边；"
        "不碰其他 fly-data-* 目录）")
    if os.path.isdir(DHES):
        for _ in range(5):
            try:
                shutil.rmtree(DHES)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-surprise")
    os.makedirs(DHES, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(DSRC, fn), os.path.join(DHES, fn))
    same = (open(os.path.join(DSRC, "weights.npz"), "rb").read()
            == open(os.path.join(DHES, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DHES, fn)) / 1e6:8.1f} MB")
    log(f"    与 fly-data-hesitate 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W（hesitate），校验 E 链 / I 回路 / nnz（含 P90 27 + P91 30 + P92 50 + P93 50 + P94 66）")
    W0 = read_W(DHES)
    nnz_base_exp = BASE_NNZ + P90_ADD + P91_ADD + P92_ADD + P93_ADD + P94_ADD
    nnz_base_ok = W0.nnz == nnz_base_exp
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {nnz_base_exp:,} "
        f"（BASE {BASE_NNZ:,} + P90 {P90_ADD} + P91 {P91_ADD} + P92 {P92_ADD} + P93 {P93_ADD} + P94 {P94_ADD}）  "
        f"{'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:+g}）：{'✓' if ok_inh else '✗'}")

    chain_nodes = list(E) + list(I_LIST)
    chain_set = set(chain_nodes)

    # ─────────────────────────────── [B] 反推 P90+P91+P92+P93+P94 旧节点 + 选 23 个池节点（T2a）
    log("\n[B] 反推 P90(13) + P91(17) + P92(28) + P93(28) + P94(37) 共 123 个旧节点 → 禁选；再选本设计 23 个池节点")
    log(f"    （T2a；与 E/I 双向无原生边；无自接；两两双向无原生边；max|w_out| ≤ {W_MAX_OUT}；"
        "旧 fabric 保持惰性）")
    p90_nodes, p91_nodes, p92_nodes, p93_nodes, p94_nodes, old_map = old_fabric_nodes(W0, chain_set)
    old_nodes = p90_nodes + p91_nodes + p92_nodes + p93_nodes + p94_nodes
    log(f"    P90 旧节点反推 {len(p90_nodes)} 个 ✓：S=#{old_map['p90']['S']}  "
        f"Set=#{old_map['p90']['Set']}  Rst=#{old_map['p90']['Rst']}")
    log(f"    P91 旧节点反推 {len(p91_nodes)} 个 ✓：S={[d['S'] for d in old_map['p91']['slots']]}  "
        f"Z=#{old_map['p91']['Z']}")
    log(f"    P92 旧节点反推 {len(p92_nodes)} 个 ✓：S={[d['S'] for d in old_map['p92']['slots']]}  "
        f"F={old_map['p92']['F']}  Fall=#{old_map['p92']['Fall']}")
    log(f"    P93 旧节点反推 {len(p93_nodes)} 个 ✓：S={[d['S'] for d in old_map['p93']['slots']]}  "
        f"F={old_map['p93']['F']}  Fall=#{old_map['p93']['Fall']}")
    log(f"    P94 旧节点反推 {len(p94_nodes)} 个 ✓：SX=#{old_map['p94']['SX']} SE=#{old_map['p94']['SE']} "
        f"ZD=#{old_map['p94']['ZD']} D=#{old_map['p94']['D']} A=#{old_map['p94']['A']} A2=#{old_map['p94']['A2']}")

    with np.load(os.path.join(DHES, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    banned = set(chain_nodes) | set(old_nodes)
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

    base_sumw = defaultdict(float)
    for c in chain_nodes:
        for t, w in out_edges(c):
            if t not in chain_set:
                base_sumw[t] += abs(w)
    over_base = sum(1 for x in base_sumw.values() if x >= thr)
    log(f"    链节点对链外目标的累计 |w| 基底：目标 {len(base_sumw):,}  "
        f"最大 {max(base_sumw.values()) if base_sumw else 0:.4f}  超阈 {over_base} 个")

    picked = []
    pool_sumw = defaultdict(float)
    n_skip_cum = 0
    for c in cand:
        if not all(free_between(c, p) for p in picked):
            continue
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

    V_NODE = {k: int(E[p]) for k, p in VAL_POS.items()}
    for k, p in VAL_POS.items():
        log(f"    ⇒ {k:<3s} = E[{p}] = #{V_NODE[k]}  （链首放延迟 L={p} 拍）")

    zero_ok = all(edge_val(W0, p, c) is None and edge_val(W0, c, p) is None
                  for p in NODE.values() for c in chain_nodes)
    log(f"    {len(NEED)} 池节点 vs {len(chain_nodes)} 个 E/I 双向零原生边："
        f"{'✓' if zero_ok else '✗'}")
    pair_free = all(free_between(NODE[NEED[i]], NODE[NEED[j]])
                    for i in range(len(NEED)) for j in range(i + 1, len(NEED)))
    log(f"    {len(NEED)} 节点两两双向无原生边：{'✓' if pair_free else '✗'}")

    sumw = defaultdict(float)
    for nm in NEED:
        for t, w in out_edges(NODE[nm]):
            if t not in chain_set:
                sumw[t] += abs(w)
    mx = max((base_sumw[t] + sumw[t] for t in set(base_sumw) | set(sumw)),
             default=0.0)
    over = sum(1 for t in set(base_sumw) | set(sumw)
               if base_sumw[t] + sumw[t] >= thr)
    log(f"    链+池合并下游累计 |w|（含旧节点）：最大 {mx:.4f}  "
        f"超阈(≥{thr:.4f}) 目标 {over} 个  "
        f"{'✓ 解析残余 0' if over == 0 else '✗ 有超阈目标'}")

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未加本设计接线；含 P90+P91+P92+P93+P94 冻结 fabric），CSC 自检 + 静息电平")
    fb = load_fb(DHES, "hesitate-orig")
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
    log(f"        静息：解析 {v_rest:.6f}  实测 v[SP] "
        f"{float(np.asarray(fb.v[NODE['SP']]).ravel()[0]):.6f}")

    # ─────────────────────────────── [D] 方案推演（跑前）
    hr("═")
    log("[D] 方案推演（跑前写死：双槽锁存 + 电平 NOT×2 + XOR 惊讶检测 + 惊醒置位）")
    hr("═")
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}   v_ss(W) = {v_rest:.6f} + {GAIN / (1 - decay):.6f}*W")
    log(f"    锁存 +{W_SET:g}/{W_RST:+g}/+{W_SELF:g}；AND 每路 {W_AND:g}；"
        f"NOT 电平取反 ZD→Not* +{W_NOT_Z:g} / 源→Not* {W_NOT_INH:+g}；STEPS={STEPS} 末窗 t≥{LATE_T}")
    v_not_inh = v_rest + (GAIN / (1 - decay)) * (W_NOT_Z + W_NOT_INH)
    v_not_free = tonic + GAIN * W_NOT_Z
    log(f"    NOT 电平解析：源=ON 时净 {W_NOT_Z + W_NOT_INH:+g} ⇒ v_ss={v_not_inh:.4f} < 1 静默；"
        f"源=OFF 时复位后单拍 {v_not_free:.4f} ≥ 1 ⇒ duty-100")
    v_and1 = v_rest + (GAIN / (1 - decay)) * W_AND
    v_and2 = v_rest + (GAIN / (1 - decay)) * 2 * W_AND
    log(f"    AND 解析：单路 v_ss={v_and1:.6f} < 1 静默；双路 {v_and2:.6f} ≥ 1 点火"
        "（X1/X2 输入为锁存电平，duty-100 或全静默，无占空错配）")
    log(f"    SUR 稀疏口径 {W_OR:g}/路（X1/X2 输出为 AND 点火拍，单发即过）；"
        f"W = SUR→+{W_SET:g} 置位 + 自持 +{W_SELF:g}")
    log("")
    log("    三道题（同一份冻结 weights.npz，仅刺激不同；同一刺激模板 build_phase1_sched）：")
    log(f"      1) 一致题 (MATCH)  ：SP=ON(V1[19,31)), SA=ON(V4[3,15)), t={T_ZD_IGNITE} 点火 ZD")
    log("         ⇒ 双源 ON 分别压死 NotP/NotA ⇒ X1=X2 静默 ⇒ SUR 不亮、W 不亮（安心）。")
    log(f"      2) 意外题一 (UNEXP1)：SP=ON(V1), SA=OFF(V4), t={T_ZD_IGNITE} 点火 ZD")
    log("         ⇒ NotA duty-100 ⇒ X1=SP∧NotA 点火 ⇒ SUR 亮 ⇒ W 置位（预测了却没发生）。")
    log(f"      3) 意外题二 (UNEXP2)：SP=OFF(V1), SA=ON(V4), t={T_ZD_IGNITE} 点火 ZD")
    log("         ⇒ NotP duty-100 ⇒ X2=NotP∧SA 点火 ⇒ SUR 亮 ⇒ W 置位（没预测却发生）。")
    log("         观测因果序列：槽写入 < ZD 点火 < SUR 触发 < W 置位。")
    log("")
    nnz_exp = BASE_NNZ + P90_ADD + P91_ADD + P92_ADD + P93_ADD + P94_ADD + OUR_ADD
    log(f"    冻结与 nnz：接线写盘后取 md5_1，全题跑完取 md5_2 必须一致；"
        f"nnz = {BASE_NNZ:,} + {P90_ADD} + {P91_ADD} + {P92_ADD} + {P93_ADD} + {P94_ADD} + {OUR_ADD} = {nnz_exp:,}；"
        "残余 0；空白 0；旧 P90-P94 fabric 惰性 0。")

    # ─────────────────────────────── [E] 接线 + 冻结
    hr("═")
    log("[E] 接线（一次接成，此后全程冻结，三道题绝不改边）")
    hr("═")
    spec = []
    for X in SLOT_KEYS:
        SS, SR = NODE[f"Sel{X}_S"], NODE[f"Sel{X}_R"]
        SetN, SN = NODE[f"Set{X}"], NODE[f"S{X}"]
        for vs in ("1", "4"):
            vx = V_NODE[f"V{vs}"]
            gs = NODE[f"G_{X}S{vs}"]
            gr = NODE[f"G_{X}R{vs}"]
            spec += [
                (vx, gs, W_AND,  f"V{vs}(E{VAL_POS['V' + vs]}) → G_{X}S{vs} 置位门"),
                (SS, gs, W_AND,  f"Sel{X}_S → G_{X}S{vs}"),
                (gs, SetN, W_OR, f"G_{X}S{vs} → Set{X}（稀疏 {W_OR:g}/路）"),
                (vx, gr, W_AND,  f"V{vs} → G_{X}R{vs} 复位门"),
                (SR, gr, W_AND,  f"Sel{X}_R → G_{X}R{vs}"),
                (gr, SN, W_RST,  f"G_{X}R{vs} → S{X} 复位(−60 直写)"),
            ]
        spec += [
            (SetN, SN, W_SET, f"Set{X} → S{X} 置位(+60)"),
            (SN, SN, W_SELF,  f"S{X} → S{X} 自持(+30)"),
        ]
    # 惊讶检测与惊醒层 13 条边
    spec += [
        (NODE["ZD"],   NODE["ZD"],   W_SELF,    "ZD → ZD 常驱动自持(+30)"),
        (NODE["ZD"],   NODE["NotP"], W_NOT_Z,   f"ZD → NotP 电平取反常驱动(+{W_NOT_Z:g})"),
        (NODE["SP"],   NODE["NotP"], W_NOT_INH, f"SP → NotP 电平取反抑制({W_NOT_INH:+g})"),
        (NODE["ZD"],   NODE["NotA"], W_NOT_Z,   f"ZD → NotA 电平取反常驱动(+{W_NOT_Z:g})"),
        (NODE["SA"],   NODE["NotA"], W_NOT_INH, f"SA → NotA 电平取反抑制({W_NOT_INH:+g})"),
        (NODE["SP"],   NODE["X1"],   W_AND,     "SP → X1 预测了却没发生(0.103)"),
        (NODE["NotA"], NODE["X1"],   W_AND,     "NotA → X1"),
        (NODE["NotP"], NODE["X2"],   W_AND,     "NotP → X2 没预测却发生(0.103)"),
        (NODE["SA"],   NODE["X2"],   W_AND,     "SA → X2"),
        (NODE["X1"],   NODE["SUR"],  W_OR,      f"X1 → SUR 惊讶汇总({W_OR:g}/路 稀疏)"),
        (NODE["X2"],   NODE["SUR"],  W_OR,      f"X2 → SUR"),
        (NODE["SUR"],  NODE["W"],    W_SET,     "SUR → W 惊醒置位(+60)"),
        (NODE["W"],    NODE["W"],    W_SELF,    "W → W 惊醒自持(+30)"),
    ]
    for pre, post, w, lab in spec:
        old = edge_val(W0, pre, post)
        log(f"    接线 {lab:<42s} W[{post}, {pre}] = {w:+g}  原值 "
            f"{old if old is not None else '无(新增)'}")
    n_new = expected_new(W0, [(x, y, z) for x, y, z, _ in spec])
    Wn = add_edges(W0, [(x, y, z) for x, y, z, _ in spec])
    nnz_ok = (Wn.nnz == nnz_base_exp + n_new == nnz_exp and n_new == OUR_ADD)
    log(f"    nnz 自检：{BASE_NNZ:,} + {P90_ADD} + {P91_ADD} + {P92_ADD} + {P93_ADD} + {P94_ADD} + {n_new} = "
        f"{nnz_base_exp + n_new:,}  实测 {Wn.nnz:,}  {'✓' if nnz_ok else '✗'}")
    sz = save_W(DHES, Wn)
    del Wn
    gc.collect()
    md5_1 = md5_file(os.path.join(DHES, "weights.npz"))
    log(f"    写盘 {sz / 1e6:.1f} MB；【冻结 md5_1】{md5_1}")

    fb = load_fb(DHES, "接线后（冻结起点）")
    bad = []
    for pre, post, w, lab in spec:
        got = fb_edge(fb, post, pre)
        if not (isinstance(got, float) and abs(got - w) < 1e-4):
            bad.append((lab, got))
    log(f"    回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad)}")

    # 回读后的零边复核：链→本设计池应恰为 8 条 V→门；本设计池→链应 0 条
    extra = [(p, c) for p in NODE.values() for c in chain_nodes
             if fb_edge(fb, p, c) is not None]
    pool2chain = [(c, p) for p in NODE.values() for c in chain_nodes
                  if fb_edge(fb, c, p) is not None]
    log(f"    链→本设计池的边（应恰为 8 条 V→门）：{len(extra)} 条 "
        f"{'✓' if len(extra) == 8 else '✗'}  {extra if len(extra) != 8 else ''}")
    log(f"    本设计池→链的边（应 0 条）：{len(pool2chain)} 条 "
        f"{'✓' if not pool2chain else '✗'}")
    core_zero = all(fb_edge(fb, NODE[nm], c) is None and fb_edge(fb, c, NODE[nm]) is None
                    for nm in CORE for c in chain_nodes)
    log(f"    双槽与机制层（SP/SA/ZD/NotP/NotA/X1/X2/SUR/W）vs E/I 双向零边："
        f"{'✓' if core_zero else '✗'}")

    # ─────────────────────────────── [F] 运行：空白 + 一致题 + 意外题一 + 意外题二
    watch_all = E + list(I_LIST) + [NODE[n] for n in NEED] + old_nodes

    def report(label, r, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][NODE[n]] for n in NEED)
        p90_sum = sum(r["counts"][n] for n in p90_nodes)
        p91_sum = sum(r["counts"][n] for n in p91_nodes)
        p92_sum = sum(r["counts"][n] for n in p92_nodes)
        p93_sum = sum(r["counts"][n] for n in p93_nodes)
        p94_sum = sum(r["counts"][n] for n in p94_nodes)
        old_sum = p90_sum + p91_sum + p92_sum + p93_sum + p94_sum
        resid = r["total"] - e_sum - i_sum - n_sum - old_sum
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  本设计 {n_sum}  "
            f"旧(P90/P91/P92/P93/P94) {p90_sum}/{p91_sum}/{p92_sum}/{p93_sum}/{p94_sum}  "
            f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        log(f"     E 首放 {[r['first'][e] for e in E]}")
        out = dict(label=label, resid=resid, total=r["total"],
                   p90=p90_sum, p91=p91_sum, p92=p92_sum, p93=p93_sum, p94=p94_sum,
                   old=old_sum)
        for nm in NEED:
            n = NODE[nm]
            ts = r["times"][n]
            late = [t for t in ts if t >= LATE_T]
            li = lock_info(ts)
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=ts, first=r["first"][n],
                           last=(ts[-1] if ts else None),
                           G=li["G"],
                           h1=sum(1 for t in ts if LATE_T <= t < 270),
                           h2=sum(1 for t in ts if t >= 270))
            if nm in CORE or r["counts"][n] > 0:
                log(f"     {nm:<7s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                    f"末窗{LATE_LBL} {len(late):>3d}  末电位 {r['v'][n]:.6f}  "
                    f"周期 {li['G']}  时刻 {compress_ranges(ts)}")
        out["per_step_raw"] = r["per_step"]
        return out

    def trace_block(res_item, nms):
        ps = res_item["per_step_raw"]
        log(f"      头(0..{TRACE_N - 1})  " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log(f"      {nm:<7s}     " + bits(ps, NODE[nm], 0, TRACE_N))
        lo = STEPS - 30
        log(f"      尾({lo}..{STEPS - 1}) " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log(f"      {nm:<7s}     " + bits(ps, NODE[nm], lo, STEPS))

    hr("═")
    log("[F] 运行（空白 + 一致题 MATCH + 意外题一 UNEXP1 + 意外题二 UNEXP2；同一份冻结 W，只改输入刺激）")
    hr("═")

    res = {}

    # 1. 空白对照
    r_blank = run_sched(fb, {}, watch_all)
    res["BLANK"] = report("空白（零刺激 320 步）", r_blank,
                          "预期：全脑 0、本设计 23 节点 0、旧 P90-P94 fabric 0")
    blank_ok = (r_blank["total"] == 0
                and all(res["BLANK"][nm]["cnt"] == 0 for nm in NEED)
                and res["BLANK"]["old"] == 0)

    # 2. 一致题 MATCH（SP=ON, SA=ON ⇒ SUR/W 全静默）
    log("\n  ══ 题目一：一致题 MATCH（预测 SP=ON，实际 SA=ON ⇒ 预测吻合，NotP/NotA/X1/X2/SUR/W 全静默）")
    sched_m, info_m = build_phase1_sched("ON", "ON", NODE, V_NODE)
    r_m = run_sched(fb, sched_m, watch_all)
    res["MATCH"] = report(
        "MATCH [一致题：SP=ON(V1), SA=ON(V4)]", r_m,
        f"刺激 P[{info_m['win_p'][0]},{info_m['win_p'][1]}) "
        f"A[{info_m['win_a'][0]},{info_m['win_a'][1]}) ZD@{info_m['t_zd']}；"
        "期望 SP/SA 保持，NotP/NotA/X1/X2/SUR/W=OFF")
    log("      逐拍（头 120 / 尾 30）：")
    trace_block(res["MATCH"],
                ["G_AS4", "G_PS1", "SA", "SP", "ZD", "NotP", "NotA", "X1", "X2", "SUR", "W"])

    # 3. 意外题一 UNEXP1（SP=ON, SA=OFF ⇒ NotA 亮 → X1 亮 → SUR 亮 → W 惊醒自持）
    log("\n  ══ 题目二：意外题一 UNEXP1（预测 SP=ON，实际 SA=OFF ⇒ 预测了却没发生，X1→SUR→W 惊醒）")
    sched_u1, info_u1 = build_phase1_sched("ON", "OFF", NODE, V_NODE)
    r_u1 = run_sched(fb, sched_u1, watch_all)
    res["UNEXP1"] = report(
        "UNEXP1 [意外一：SP=ON(V1), SA=OFF(V4)]", r_u1,
        f"刺激 P[{info_u1['win_p'][0]},{info_u1['win_p'][1]}) "
        f"A_R[{info_u1['win_a'][0]},{info_u1['win_a'][1]}) ZD@{info_u1['t_zd']}；"
        "期望 NotA→X1→SUR→W 惊醒自持")
    ru1 = res["UNEXP1"]
    log("\n     【惊讶因果时刻表（UNEXP1：预测了却没发生）】")
    log(f"       1. 预测 SP 写入首放 (t_P_on)  = {ru1['SP']['first']}   实际 SA 总放 = {ru1['SA']['cnt']}")
    log(f"       2. 常驱动 ZD 点火   (t_ZD)    = {ru1['ZD']['first']}   NotA 首放 = {ru1['NotA']['first']}")
    log(f"       3. 误差门 X1 触发   (t_X1)    = {ru1['X1']['first']}   (X2 总放 = {ru1['X2']['cnt']})")
    log(f"       4. 惊讶汇总 SUR 亮  (t_SUR)   = {ru1['SUR']['first']}")
    log(f"       5. 惊醒节点 W 置位  (t_W)     = {ru1['W']['first']}   末窗 = {ru1['W']['late']}/{STEPS - LATE_T}")
    if ru1["W"]["first"] is not None and ru1["ZD"]["first"] is not None:
        log(f"       ⇒ 惊醒响应延迟 (t_W − t_ZD) = {ru1['W']['first'] - ru1['ZD']['first']} 拍")
    log("      逐拍（头 120 / 尾 30）：")
    trace_block(res["UNEXP1"],
                ["G_AR4", "G_PS1", "SA", "SP", "ZD", "NotP", "NotA", "X1", "X2", "SUR", "W"])

    # 4. 意外题二 UNEXP2（SP=OFF, SA=ON ⇒ NotP 亮 → X2 亮 → SUR 亮 → W 惊醒自持）
    log("\n  ══ 题目三：意外题二 UNEXP2（预测 SP=OFF，实际 SA=ON ⇒ 没预测却发生，X2→SUR→W 惊醒）")
    sched_u2, info_u2 = build_phase1_sched("OFF", "ON", NODE, V_NODE)
    r_u2 = run_sched(fb, sched_u2, watch_all)
    res["UNEXP2"] = report(
        "UNEXP2 [意外二：SP=OFF(V1), SA=ON(V4)]", r_u2,
        f"刺激 P_R[{info_u2['win_p'][0]},{info_u2['win_p'][1]}) "
        f"A[{info_u2['win_a'][0]},{info_u2['win_a'][1]}) ZD@{info_u2['t_zd']}；"
        "期望 NotP→X2→SUR→W 惊醒自持")
    ru2 = res["UNEXP2"]
    log("\n     【惊讶因果时刻表（UNEXP2：没预测却发生）】")
    log(f"       1. 实际 SA 写入首放 (t_A_on)  = {ru2['SA']['first']}   预测 SP 总放 = {ru2['SP']['cnt']}")
    log(f"       2. 常驱动 ZD 点火   (t_ZD)    = {ru2['ZD']['first']}   NotP 首放 = {ru2['NotP']['first']}")
    log(f"       3. 误差门 X2 触发   (t_X2)    = {ru2['X2']['first']}   (X1 总放 = {ru2['X1']['cnt']})")
    log(f"       4. 惊讶汇总 SUR 亮  (t_SUR)   = {ru2['SUR']['first']}")
    log(f"       5. 惊醒节点 W 置位  (t_W)     = {ru2['W']['first']}   末窗 = {ru2['W']['late']}/{STEPS - LATE_T}")
    if ru2["W"]["first"] is not None and ru2["ZD"]["first"] is not None:
        log(f"       ⇒ 惊醒响应延迟 (t_W − t_ZD) = {ru2['W']['first'] - ru2['ZD']['first']} 拍")
    log("      逐拍（头 120 / 尾 30）：")
    trace_block(res["UNEXP2"],
                ["G_AS4", "G_PR1", "SA", "SP", "ZD", "NotP", "NotA", "X1", "X2", "SUR", "W"])

    # ─────────────────────────────── [G] 判据汇总
    hr("═")
    log("[G] 判据汇总")
    hr("═")
    md5_2 = md5_file(os.path.join(DHES, "weights.npz"))
    rm = res["MATCH"]
    late_full = STEPS - LATE_T

    # 判据 1：一致题 MATCH — SP/SA 保持，NotP/NotA/X1/X2/SUR/W 全 0
    match_ok = (
        rm["SP"]["first"] is not None and rm["SP"]["late"] == late_full
        and rm["SA"]["first"] is not None and rm["SA"]["late"] == late_full
        and rm["NotP"]["cnt"] == 0 and rm["NotA"]["cnt"] == 0
        and rm["X1"]["cnt"] == 0 and rm["X2"]["cnt"] == 0
        and rm["SUR"]["cnt"] == 0 and rm["W"]["cnt"] == 0
    )
    log(f"  判据·一致题   SP/SA末窗={rm['SP']['late']}/{rm['SA']['late']}  "
        f"NotP/NotA/X1/X2/SUR/W总={rm['NotP']['cnt']}/{rm['NotA']['cnt']}/"
        f"{rm['X1']['cnt']}/{rm['X2']['cnt']}/{rm['SUR']['cnt']}/{rm['W']['cnt']}  "
        f"{'✓' if match_ok else '✗'}")

    # 判据 2：意外题一 UNEXP1 — SP=ON, SA=OFF ⇒ X1/SUR 亮，X2=0，W 自持 100/100
    u1_ok = (
        ru1["SP"]["first"] is not None and ru1["SP"]["late"] == late_full
        and ru1["SA"]["cnt"] == 0
        and ru1["NotP"]["cnt"] == 0 and ru1["NotA"]["late"] == late_full
        and ru1["X1"]["on"] and ru1["X2"]["cnt"] == 0
        and ru1["SUR"]["on"] and ru1["SUR"]["h1"] > 0 and ru1["SUR"]["h2"] > 0
        and ru1["W"]["first"] is not None and ru1["W"]["late"] == late_full
    )
    log(f"  判据·意外一   SP末窗={ru1['SP']['late']} SA总={ru1['SA']['cnt']}  "
        f"X1末窗={ru1['X1']['late']} X2总={ru1['X2']['cnt']}  "
        f"SUR末窗={ru1['SUR']['late']}({ru1['SUR']['h1']}/{ru1['SUR']['h2']})  "
        f"W末窗={ru1['W']['late']}/{late_full}  {'✓' if u1_ok else '✗'}")

    # 判据 3：意外题二 UNEXP2 — SP=OFF, SA=ON ⇒ X2/SUR 亮，X1=0，W 自持 100/100
    u2_ok = (
        ru2["SP"]["cnt"] == 0
        and ru2["SA"]["first"] is not None and ru2["SA"]["late"] == late_full
        and ru2["NotA"]["cnt"] == 0 and ru2["NotP"]["late"] == late_full
        and ru2["X2"]["on"] and ru2["X1"]["cnt"] == 0
        and ru2["SUR"]["on"] and ru2["SUR"]["h1"] > 0 and ru2["SUR"]["h2"] > 0
        and ru2["W"]["first"] is not None and ru2["W"]["late"] == late_full
    )
    log(f"  判据·意外二   SP总={ru2['SP']['cnt']} SA末窗={ru2['SA']['late']}  "
        f"X1总={ru2['X1']['cnt']} X2末窗={ru2['X2']['late']}  "
        f"SUR末窗={ru2['SUR']['late']}({ru2['SUR']['h1']}/{ru2['SUR']['h2']})  "
        f"W末窗={ru2['W']['late']}/{late_full}  {'✓' if u2_ok else '✗'}")

    # 判据 4：因果时刻顺序（两道意外题均严格成立）
    u1_seq = (ru1["SP"]["first"], ru1["ZD"]["first"], ru1["NotA"]["first"],
              ru1["X1"]["first"], ru1["SUR"]["first"], ru1["W"]["first"])
    u2_seq = (ru2["SA"]["first"], ru2["ZD"]["first"], ru2["NotP"]["first"],
              ru2["X2"]["first"], ru2["SUR"]["first"], ru2["W"]["first"])
    c1_ok = all(x is not None for x in u1_seq) and all(a < b for a, b in zip(u1_seq, u1_seq[1:]))
    c2_ok = all(x is not None for x in u2_seq) and all(a < b for a, b in zip(u2_seq, u2_seq[1:]))
    causal_ok = c1_ok and c2_ok
    log(f"  判据·因果序   UNEXP1: P({u1_seq[0]})<ZD({u1_seq[1]})<NotA({u1_seq[2]})"
        f"<X1({u1_seq[3]})<SUR({u1_seq[4]})<W({u1_seq[5]}) {'✓' if c1_ok else '✗'} | "
        f"UNEXP2: A({u2_seq[0]})<ZD({u2_seq[1]})<NotP({u2_seq[2]})"
        f"<X2({u2_seq[3]})<SUR({u2_seq[4]})<W({u2_seq[5]}) {'✓' if c2_ok else '✗'}")

    # 判据 5-11：冻结、重绑定、零边、nnz、残余、旧惰性、空白
    freeze_ok = (md5_1 == md5_2)
    rebind_ok = (match_ok and u1_ok and u2_ok and freeze_ok)
    log(f"  判据·重绑定   三题同一冻结 weights.npz 仅刺激不同（一致安心 / 两种意外均惊醒 W）  "
        f"{'✓' if rebind_ok else '✗'}")
    log(f"  判据·冻结     md5_1 = {md5_1}")
    log(f"                md5_2 = {md5_2}  "
        f"{'✓ 一致（权重全程未被改动）' if freeze_ok else '✗ 不一致'}")

    zero_ok2 = (zero_ok and core_zero and len(extra) == 8 and not pool2chain)
    log(f"  判据·零边     {len(NEED)} 池节点 vs E/I 双向无原生边 + 核心层双向零边（链→池恰 8 条）  "
        f"{'✓' if zero_ok2 else '✗'}")
    log(f"  判据·nnz      {nnz_ok}（BASE + {P90_ADD} + {P91_ADD} + {P92_ADD} + {P93_ADD} "
        f"+ {P94_ADD} + {OUR_ADD} = {nnz_exp:,}）")

    run_tags = ("BLANK", "MATCH", "UNEXP1", "UNEXP2")
    resid_ok = all(res[t]["resid"] == 0 for t in run_tags)
    log("  判据·残余     "
        + "  ".join(f"{t}={res[t]['resid']}" for t in run_tags)
        + f"  {'✓ 全部 0' if resid_ok else '✗'}")

    old_ok = all(res[t]["old"] == 0 for t in run_tags)
    log("  判据·旧惰性   "
        + "  ".join(f"{t}={res[t]['p90']}/{res[t]['p91']}/{res[t]['p92']}/{res[t]['p93']}/{res[t]['p94']}"
                    for t in run_tags)
        + f"  {'✓ 旧 P90-P94 五套 fabric 全程 0' if old_ok else '✗ 被意外激活'}")

    log(f"  判据·空白     全脑 {r_blank['total']}、本设计 {len(NEED)} 节点总放电 "
        f"{sum(res['BLANK'][nm]['cnt'] for nm in NEED)}  {'✓' if blank_ok else '✗'}")

    ok_all = (match_ok and u1_ok and u2_ok and causal_ok and rebind_ok and freeze_ok
              and zero_ok2 and nnz_ok and resid_ok and blank_ok and old_ok)

    # ─────────────────────────────── [H] 失败分层定位（不调参）
    hr("═")
    log("[H] 失败分层定位（写入槽层 → NOT 电平取反层 → XOR 误差门层 → SUR/W 惊醒层；只诊断，不调参）")
    hr("═")
    if ok_all:
        log("    三道题与全部基础设施判据均通过，无需分层定位。")
    else:
        if not match_ok:
            log(f"    [MATCH 异常] SP/SA末窗={rm['SP']['late']}/{rm['SA']['late']} "
                f"NotP/NotA={rm['NotP']['cnt']}/{rm['NotA']['cnt']} "
                f"X1/X2/SUR/W={rm['X1']['cnt']}/{rm['X2']['cnt']}/{rm['SUR']['cnt']}/{rm['W']['cnt']}")
        if not u1_ok or not c1_ok:
            log(f"    [UNEXP1 异常] seq={u1_seq} SP末窗={ru1['SP']['late']} SA总={ru1['SA']['cnt']} "
                f"X1末窗={ru1['X1']['late']} X2总={ru1['X2']['cnt']} "
                f"SUR末窗={ru1['SUR']['late']} W末窗={ru1['W']['late']}")
        if not u2_ok or not c2_ok:
            log(f"    [UNEXP2 异常] seq={u2_seq} SP总={ru2['SP']['cnt']} SA末窗={ru2['SA']['late']} "
                f"X1总={ru2['X1']['cnt']} X2末窗={ru2['X2']['late']} "
                f"SUR末窗={ru2['SUR']['late']} W末窗={ru2['W']['late']}")

    # ─────────────────────────────── [I] 结论
    hr("═")
    log("[I] 结论")
    hr("═")
    if ok_all:
        log("  ⇒ 成：冻结权重下的「惊讶 / 预测误差」机制达成 —— 同一份权重仅改输入刺激：")
        log("    一致题 MATCH ：SP=ON 与 SA=ON 吻合，NotP/NotA/X1/X2/SUR/W 全程静默（安心）；")
        log(f"    意外一 UNEXP1：SP=ON(t={u1_seq[0]}) 而 SA=OFF ⇒ ZD(t={u1_seq[1]})→NotA(t={u1_seq[2]})"
            f"→X1(t={u1_seq[3]})→SUR(t={u1_seq[4]})→W(t={u1_seq[5]}) 惊醒并自持 100/100；")
        log(f"    意外二 UNEXP2：SP=OFF 而 SA=ON(t={u2_seq[0]}) ⇒ ZD(t={u2_seq[1]})→NotP(t={u2_seq[2]})"
            f"→X2(t={u2_seq[3]})→SUR(t={u2_seq[4]})→W(t={u2_seq[5]}) 惊醒并自持 100/100；")
        log(f"    因果序严格成立；md5 全程冻结一致（{md5_1[:16]}…）；重绑定、零边、nnz={nnz_exp:,}、"
            "残余 0、空白 0、旧 P90-P94 五套 fabric 惰性 0 全部通过。")
    else:
        log("  ⇒ 未全过，按 [H] 分层定位如实报告；不调参、不凑成功。")
    log(f"\n日志：{LOG_PATH}  数据：{DHES}")
    hr("═")
    close_log()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        close_log()
        raise
    sys.exit(0)
