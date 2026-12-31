"""P96：冻结权重下的「惊讶驱动预测更新」——意外惊醒后纯回路内生改写预测槽 SP 并平息惊讶

问题
----
P95 实现了「预测 → 实际 → 惊讶检测 SUR → 惊醒 W」，但预测槽 SP 仍保持旧值导致惊讶持续。
本实验在同一冻结权重体系上闭合「预期 → 意外惊醒 → 更新认知 → 惊讶平息」完整环路
（只改刺激、不改边，weights.npz 全程冻结，且预测更新 100% 由突触回路内生完成，无外部调度器介入）：
  1. 双槽 SP（预测）与 SA（实际）：锁存结构同 P95（+60/−60/+30 自持，2 置位门 + OR 汇总 + 2 复位门直写）；
  2. 惊讶检测 SUR = SP XOR SA：
       NotP = NOT(SP)、NotA = NOT(SA)（ZD → Not* +3.0，源 → Not* −3.2）
       X1 = AND(SP, NotA)（过度预测：预测了却没发生）
       X2 = AND(NotP, SA)（遗漏预测：没预测却发生）
       SUR = OR(X1, X2)（稀疏口径 1.6/路）
  3. 惊醒记录 W：SUR → W +60，W → W +30（记录曾发生意外并触发认知更新）；
  4. 内生预测更新反馈（本实验新增 2 条边）：
       - X1 → SP (−60)：过度预测误差直接擦除旧预测槽 SP（ON → OFF）；
       - X2 → SP (+60)：遗漏预测误差直接置位新预测槽 SP（OFF → ON）；
       更新后 SP 与 SA 一致，对应 Not* 被压死或不再与源重合，X1/X2/SUR 自动平息归 0。

结构（复用 P95 全部口径；新开 23 个 T2a 池节点，新增 43 条边）
--------------------------------------------------------------------
    v ← v*decay + gain*ΣW*s + tonic    decay=0.818731  tonic=0.14  gain=0.3
    v_rest = 0.772332   v_ss(W) = 0.772332 + 1.654997*W
    单路连续阈 W_thr = 0.137564
    池节点 23 = 4 Sel + 8 写入门 + 2 OR + 2 槽(SP/SA) + 7 机制(ZD/NotP/NotA/X1/X2/SUR/W)（T2a）
    边数 43 = 2*14 写入锁存 + 13 惊讶/惊醒机制 + 2 内生更新反馈(X1→SP −60, X2→SP +60)
    从 data/fly-data-surprise 复制到 data/fly-data-update；反推并禁选
    P90(13) + P91(17) + P92(28) + P93(28) + P94(37) + P95(23) 共 146 个旧节点（旧 fabric 全程惰性 0）。

四道题（同一份冻结 weights.npz，仅输入刺激不同）
----------------------------------------------------------------------
    - 一致题 (MATCH)  ：初始 SP=ON(V1)、SA=ON(V4)，t=35 点火 ZD
        ⇒ 不触发惊讶与更新；SP/SA 保持 ON，NotP/NotA/X1/X2/SUR/W 全程 0。
    - 过度预测更新 (UNEXP1)：初始 SP=ON(V1)、SA=OFF(V4)，t=35 点火 ZD
        ⇒ X1 亮 ⇒ SUR 闪亮、W 置位自持、同时 X1→SP(−60) 擦除 SP 为 OFF ⇒ 末窗 SP=0/SA=0、SUR=0（惊讶平息）。
    - 遗漏预测更新 (UNEXP2)：初始 SP=OFF(V1)、SA=ON(V4)，t=35 点火 ZD
        ⇒ X2 亮 ⇒ SUR 闪亮、W 置位自持、同时 X2→SP(+60) 置位 SP 为 ON ⇒ NotP 熄灭、末窗 SP=100/SA=100、SUR=0（惊讶平息）。
    - 双向连续更新 (REUPD) ：阶段一 SP=ON、SA=OFF，t=35 点火 ZD（SP 自动擦除为 OFF，中窗[80,120) SP=0、SUR=0）；
        阶段二 t=120 外部改写环境实际 SA=ON ⇒ 再次触发 X2/SUR ⇒ SP 自动重写为 ON ⇒ 末窗 SP=100/SA=100、SUR=0。

判据：四题状态与因果序全过；末窗惊讶全平息（SUR=0）；md5 前后一致；重绑定；零边；
      nnz 自检；残余 0；空白 0；旧 P90–P95 六套 fabric 惰性 0（七套冻结电路共存）。
      日志同时写入 results/p96_stdout.txt。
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
DSRC = os.path.join(ROOT, "data", "fly-data-surprise")           # 源（只读，含 P90–P95 共 264 边）
DHES = os.path.join(ROOT, "data", "fly-data-update")             # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p96_stdout.txt")

STEPS = 320
DRIVE = 25.0
GAIN = 0.3
WIN = 12                                 # 写入紧窗长度（AND 恰好点火一次）
T_ZD_IGNITE = 35                         # 常驱动 ZD 点火拍（在 SP 与 SA 均稳定锁存后）
T_PHASE2_SA = 120                        # REUPD 阶段二：环境翻转写入 SA=ON 的基拍
MID_LO, MID_HI = 80, 120                 # REUPD 阶段一稳态核查窗（SP 应已擦除为 0，SUR 应已平息为 0）

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0            # Set / X2 → S 置位
W_RST = -60.0           # 复位门 / X1 → S 复位（直写）
W_SELF = 30.0           # S / ZD / W → 自身自持
W_AND = 0.103           # 双连续源 → AND（窗口 (0.0688, 0.1376) 内）
W_F3_FALL = 0.58        # 旧 P92/P93 Fall 稀疏边口径（仅用于反推旧节点）
W_OR = 1.6              # AND(稀疏单发) → SetX / SUR，稀疏口径
W_NOT_Z = 3.0           # NOT 电平取反：常驱动 ZD → Not*
W_NOT_INH = -3.2        # NOT 电平取反：源 S* → Not*

BASE_NNZ = 25582997
P90_ADD = 27                                # P90 已有设计边（13 节点）
P91_ADD = 30                                # P91 已有设计边（17 节点）
P92_ADD = 50                                # P92 已有设计边（28 节点）
P93_ADD = 50                                # P93 已有设计边（28 节点）
P94_ADD = 66                                # P94 已有设计边（37 节点）
P95_ADD = 41                                # P95 已有设计边（23 节点）
OUR_ADD = 43                                # 本设计新增边：2*14 写入锁存 + 13 惊讶/惊醒 + 2 预测更新反馈
CELL_TYPE = "T2a"
W_MAX_OUT = 0.12
LATE_T = 220
LATE_LBL = "(≥220)"
TRACE_N = 160

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 值神经元：名字 → E 链位置（均满足 index >= 3；首放延迟 L = 位置）
VAL_POS = {"V1": 19, "V2": 12, "V3": 7, "V4": 3}

SLOT_KEYS = ("P", "A")

# 23 个池节点：4 选择 + 8 写入门 + 2 汇总 OR + 2 槽 + 7 惊讶/惊醒/更新机制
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
    """同时写 stdout 与 results/p96_stdout.txt；若 stdout 已被重定向到同文件则不重复写。"""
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


def gate_name(slot, mode, vname):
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


def first_gap_after(ts, t_start=0):
    """返回 ts 中 >= t_start 的首个连续段结束后的熄灭时刻（即该段末拍 + 1）。
    若该段一直持续到末拍（STEPS - 1）或无 >= t_start 的放电，返回 None。"""
    sub = [t for t in ts if t >= t_start]
    if not sub:
        return None
    prev = sub[0]
    for t in sub[1:]:
        if t > prev + 1:
            return int(prev + 1)
        prev = t
    if prev >= STEPS - 1:
        return None
    return int(prev + 1)


def first_at_or_after(ts, t_min):
    for t in ts:
        if t >= t_min:
            return int(t)
    return None


# ────────────────────────────────────────────────────────── 反推 P90(13)+P91(17)+P92(28)+P93(28)+P94(37)+P95(23) 旧节点
def old_fabric_nodes(W0, chain_set):
    """从 fly-data-surprise（含 P90–P95 共 264 边）按结构签名反推全部 146 个旧节点。

    先按唯一签名剥离 P95(23)：
      - P95 的 W 节点：自环 +30，入 1 条 +60（SUR）且无 −60 入边（全局唯一）
      - SUR：入 2 条 W_OR(1.6)（X1、X2）
      - X1/X2：各入 2 条 W_AND(0.103)，一条来自槽（SP/SA），一条来自 Not*（入 +3.0 来自 ZD、−3.2 来自另一槽）
    剥离 P95 的 SP/SA 后，其余 123 节点结构与 fly-data-hesitate 完全同构，按 P95 逻辑反推 P90–P94。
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

    p90_slots, dual_tri_slots, p94_sx_slots, p95_w_cands = [], [], [], []
    for s0 in cands:
        set_pre = pres_of(s0, W_SET)
        rst_pre = pres_of(s0, W_RST)
        if len(set_pre) == 1 and len(rst_pre) == 0:
            p95_w_cands.append((s0, set_pre[0]))
        elif len(set_pre) == 1 and len(rst_pre) == 1:
            p90_slots.append((s0, set_pre[0], rst_pre[0]))
        elif len(set_pre) == 1 and len(rst_pre) == 2:
            dual_tri_slots.append((s0, set_pre[0], sorted(rst_pre)))
        elif len(set_pre) == 1 and len(rst_pre) == 3:
            p94_sx_slots.append((s0, set_pre[0], sorted(rst_pre)))

    if len(p95_w_cands) != 1:
        raise RuntimeError(f"P95 W 节点反推失败：候选 {len(p95_w_cands)} 个（应恰 1）")
    if len(p90_slots) != 1:
        raise RuntimeError(f"P90 槽反推失败：候选 {len(p90_slots)} 个（应恰 1）")
    if len(p94_sx_slots) != 1:
        raise RuntimeError(f"P94 SX 槽反推失败：候选 {len(p94_sx_slots)} 个（应恰 1）")
    if len(dual_tri_slots) != 13:
        raise RuntimeError(f"P91–P95 双复位门槽反推失败：候选 {len(dual_tri_slots)} 个（应恰 13）")

    slot_info_all = {sx: (setx, grx) for sx, setx, grx in dual_tri_slots}

    def collect_slot_nodes(s_ids, tag, info_map):
        nodes, detail = [], []
        for sx in s_ids:
            setx, grx = info_map[sx]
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

    # P95 (23 节点)：W → SUR → {X1, X2} → {SP, SA, NotP, NotA} → ZD
    W95, SUR95 = p95_w_cands[0]
    x_cands = sorted(pres_of(SUR95, W_OR))
    if len(x_cands) != 2:
        raise RuntimeError(f"P95 X1/X2 反推失败：候选 {x_cands}（应恰 2）")
    p95_slot_set, p95_not_set, p95_zd_set = set(), set(), set()
    for xn in x_cands:
        x_pres = pres_of(xn, W_AND)
        if len(x_pres) != 2:
            raise RuntimeError(f"P95 X #{xn} 入边数 {len(x_pres)} ≠ 2")
        for p in x_pres:
            if p in slot_info_all:
                p95_slot_set.add(p)
            else:
                zds = pres_of(p, W_NOT_Z)
                inhs = pres_of(p, W_NOT_INH)
                if len(zds) == 1 and len(inhs) == 1:
                    p95_not_set.add(p)
                    p95_zd_set.add(zds[0])
                    p95_slot_set.add(inhs[0])
                else:
                    raise RuntimeError(f"P95 Not* #{p} 签名异常：ZD={zds} INH={inhs}")
    if len(p95_slot_set) != 2 or len(p95_not_set) != 2 or len(p95_zd_set) != 1:
        raise RuntimeError(
            f"P95 核心反推失败：slots={p95_slot_set} nots={p95_not_set} zd={p95_zd_set}"
        )
    p95_s_ids = sorted(p95_slot_set)
    ZD95 = sorted(p95_zd_set)[0]
    p95_not_ids = sorted(p95_not_set)
    p95, p95_detail = collect_slot_nodes(p95_s_ids, "P95", slot_info_all)
    p95 += [ZD95] + p95_not_ids + x_cands + [SUR95, W95]
    if len(set(p95)) != 23:
        raise RuntimeError(f"P95 节点数 {len(set(p95))} ≠ 23")

    # 剔除 P95 两槽后，剩余 11 个双复位门槽与 fly-data-hesitate 完全一致
    dual_tri_rem = [(sx, setx, grx) for sx, setx, grx in dual_tri_slots if sx not in p95_slot_set]
    if len(dual_tri_rem) != 11:
        raise RuntimeError(f"剔除 P95 后剩余双复位门槽 {len(dual_tri_rem)} ≠ 11")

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

    def and_outs(pre):
        a, b = int(W_csc.indptr[pre]), int(W_csc.indptr[pre + 1])
        return {int(W_csc.indices[k]) for k in range(a, b) if abs(float(W_csc.data[k]) - W_AND) < 1e-6}

    a_cands = sorted(and_outs(SX94) & and_outs(SE94))
    if len(a_cands) != 1:
        raise RuntimeError(f"P94 A 反推失败：候选 {a_cands}")
    A94 = a_cands[0]

    slot_info = {sx: (setx, grx) for sx, setx, grx in dual_tri_rem}
    slot_info[SX94] = (SetX94, gRX94)
    if SE94 not in slot_info:
        raise RuntimeError(f"P94 SE #{SE94} 未在双复位门槽中")

    rem_slot_ids = [sx for sx, _, _ in dual_tri_rem if sx != SE94]
    and_posts = defaultdict(list)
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

    pair2_set = set(pair2_s_ids)
    two_groups = []
    for p, pres in pair_ands.items():
        if set(pres) <= pair2_set:
            two_groups.append((sorted(pres), p))
    if len(two_groups) != 2:
        raise RuntimeError(f"P91 / P94(A2) 双槽分组失败：{two_groups}")
    two_groups.sort(key=lambda grp: (min(round(out_wmax(W0, s), 6) for s in grp[0]), min(grp[0])))
    p91_s_ids, Z91 = two_groups[0]
    p94_pair_s_ids, A2_94 = two_groups[1]

    # P91 (17 节点)
    p91, p91_detail = collect_slot_nodes(p91_s_ids, "P91", slot_info)
    p91.append(Z91)
    if len(set(p91)) != 17:
        raise RuntimeError(f"P91 节点数 {len(set(p91))} ≠ 17")

    # P94 (37 节点)
    p94_slots_all = [SX94, SE94] + p94_pair_s_ids
    p94, p94_detail = collect_slot_nodes(p94_slots_all, "P94", slot_info)
    p94 += [ZD94, NotE94, D94, A94, A2_94]
    if len(set(p94)) != 37:
        raise RuntimeError(f"P94 节点数 {len(set(p94))} ≠ 37")

    # P92 / P93 (各 28 节点)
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
        nodes, detail = collect_slot_nodes(s_ids, tag, slot_info)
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

    all_old = p90 + p91 + p92 + p93 + p94 + p95
    if len(set(all_old)) != 146:
        raise RuntimeError(f"P90–P95 去重节点数 {len(set(all_old))} ≠ 146")
    return p90, p91, p92, p93, p94, p95, dict(
        p90=dict(S=S0, Set=Set0, Rst=Rst0),
        p91=dict(slots=p91_detail, Z=Z91),
        p92=p92_info,
        p93=p93_info,
        p94=dict(SX=SX94, SE=SE94, ZD=ZD94, D=D94, A=A94, A2=A2_94),
        p95=dict(slots=p95_s_ids, ZD=ZD95, Not=p95_not_ids, X=x_cands, SUR=SUR95, W=W95),
    )


# ────────────────────────────────────────────────────────── 运行器
def build_sched(p_mode, a_mode, NODE, V_NODE, phase2_a_mode=None):
    """刺激表：写入初始 SP（V1）与 SA（V4），t=T_ZD_IGNITE 点火 ZD；
    可选阶段二（t=T_PHASE2_SA）再次写入 SA（模拟环境反转，检验更新后的 SP 仍可二次惊讶并反向更新）。"""
    sched = {}
    win_p = add_slot_write(sched, "P", p_mode, "V1", 0, NODE, V_NODE)
    win_a = add_slot_write(sched, "A", a_mode, "V4", 0, NODE, V_NODE)
    lst = sched.setdefault(T_ZD_IGNITE, [])
    if NODE["ZD"] not in lst:
        lst.append(NODE["ZD"])
    win_a2 = None
    if phase2_a_mode is not None:
        win_a2 = add_slot_write(sched, "A", phase2_a_mode, "V4", T_PHASE2_SA, NODE, V_NODE)
    return sched, dict(win_p=win_p, win_a=win_a, t_zd=T_ZD_IGNITE, win_a2=win_a2)


def run_sched(fb, sched, watch):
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
        else:
            per_step.append([])
    v = {n: float(np.asarray(fb.v[n]).ravel()[0]) for n in watch}
    return dict(total=total, counts=counts, first=first, times=times,
                per_step=per_step, v=v, secs=time.time() - t0)


# ────────────────────────────────────────────────────────── 主流程
def main():
    init_log(LOG_PATH)
    hr("═")
    log("P96  冻结权重下的「惊讶驱动预测更新」：意外惊醒后回路内生改写 SP 并平息惊讶")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-update（从 fly-data-surprise 复制，含 P90–P95 共 264 边；"
        "不碰其他 fly-data-* 目录）")
    if os.path.isdir(DHES):
        for _ in range(5):
            try:
                shutil.rmtree(DHES)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-update")
    os.makedirs(DHES, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(DSRC, fn), os.path.join(DHES, fn))
    same = (open(os.path.join(DSRC, "weights.npz"), "rb").read()
            == open(os.path.join(DHES, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DHES, fn)) / 1e6:8.1f} MB")
    log(f"    与 fly-data-surprise 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W（surprise），校验 E 链 / I 回路 / nnz（含 P90–P95 共 264 边）")
    W0 = read_W(DHES)
    nnz_base_exp = BASE_NNZ + P90_ADD + P91_ADD + P92_ADD + P93_ADD + P94_ADD + P95_ADD
    nnz_base_ok = W0.nnz == nnz_base_exp
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {nnz_base_exp:,} "
        f"（BASE + 27 + 30 + 50 + 50 + 66 + 41）  {'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:+g}）：{'✓' if ok_inh else '✗'}")

    chain_nodes = list(E) + list(I_LIST)
    chain_set = set(chain_nodes)

    # ─────────────────────────────── [B] 反推 P90–P95 共 146 个旧节点 + 选 23 个池节点（T2a）
    log("\n[B] 反推 P90(13) + P91(17) + P92(28) + P93(28) + P94(37) + P95(23) 共 146 个旧节点 → 禁选；"
        "再选本设计 23 个池节点")
    log(f"    （T2a；与 E/I 双向无原生边；无自接；两两双向无原生边；max|w_out| ≤ {W_MAX_OUT}；"
        "旧 fabric 保持惰性）")
    p90_nodes, p91_nodes, p92_nodes, p93_nodes, p94_nodes, p95_nodes, old_map = old_fabric_nodes(W0, chain_set)
    old_nodes = p90_nodes + p91_nodes + p92_nodes + p93_nodes + p94_nodes + p95_nodes
    log(f"    P90 旧节点 {len(p90_nodes)} ✓：S=#{old_map['p90']['S']}")
    log(f"    P91 旧节点 {len(p91_nodes)} ✓：S={[d['S'] for d in old_map['p91']['slots']]}  Z=#{old_map['p91']['Z']}")
    log(f"    P92 旧节点 {len(p92_nodes)} ✓：S={[d['S'] for d in old_map['p92']['slots']]}  Fall=#{old_map['p92']['Fall']}")
    log(f"    P93 旧节点 {len(p93_nodes)} ✓：S={[d['S'] for d in old_map['p93']['slots']]}  Fall=#{old_map['p93']['Fall']}")
    log(f"    P94 旧节点 {len(p94_nodes)} ✓：SX=#{old_map['p94']['SX']} SE=#{old_map['p94']['SE']} D=#{old_map['p94']['D']}")
    log(f"    P95 旧节点 {len(p95_nodes)} ✓：S={old_map['p95']['slots']} ZD=#{old_map['p95']['ZD']} "
        f"SUR=#{old_map['p95']['SUR']} W=#{old_map['p95']['W']}")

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
            if base_sumw.get(t, 0.0) + pool_sumw.get(t, 0.0) + abs(w) >= thr * 0.90:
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

    if len(picked) < len(NEED):
        raise RuntimeError(f"合格池节点不足：{len(picked)} < {len(NEED)}")

    NODE = dict(zip(NEED, picked))
    V_NODE = {vn: E[pos] for vn, pos in VAL_POS.items()}
    pool_set = set(picked)
    log(f"    选出 {len(picked)} 个池节点（累计出权避险跳过 {n_skip_cum} 个）：")
    for nm in NEED:
        c = NODE[nm]
        log(f"      {nm:7s} = #{c:<7d}  in={int(in_deg[c]):2d}  out={int(out_deg[c]):2d}  "
            f"max|w_out|={out_wmax(W0, c):.4f}")

    # ─────────────────────────────── [C] 构造 43 条边（含 2 条内生更新反馈边）并写入 weights.npz
    log("\n[C] 构造 43 条边（2*14 写入锁存 + 13 惊讶/惊醒 + 2 内生更新反馈 X1→SP −60 / X2→SP +60）")
    spec = []
    for sk in SLOT_KEYS:
        sel_s = NODE[f"Sel{sk}_S"]
        sel_r = NODE[f"Sel{sk}_R"]
        set_n = NODE[f"Set{sk}"]
        slot_n = NODE[f"S{sk}"]
        for vname in ("V1", "V4"):
            vn = V_NODE[vname]
            gs = NODE[gate_name(sk, "ON", vname)]
            gr = NODE[gate_name(sk, "OFF", vname)]
            spec += [(vn, gs, W_AND), (sel_s, gs, W_AND), (gs, set_n, W_OR)]
            spec += [(vn, gr, W_AND), (sel_r, gr, W_AND), (gr, slot_n, W_RST)]
        spec += [(set_n, slot_n, W_SET), (slot_n, slot_n, W_SELF)]

    # 惊讶 / 惊醒机制（13 条，同 P95）
    spec += [
        (NODE["ZD"], NODE["ZD"], W_SELF),
        (NODE["ZD"], NODE["NotP"], W_NOT_Z),
        (NODE["SP"], NODE["NotP"], W_NOT_INH),
        (NODE["ZD"], NODE["NotA"], W_NOT_Z),
        (NODE["SA"], NODE["NotA"], W_NOT_INH),
        (NODE["SP"], NODE["X1"], W_AND),
        (NODE["NotA"], NODE["X1"], W_AND),
        (NODE["NotP"], NODE["X2"], W_AND),
        (NODE["SA"], NODE["X2"], W_AND),
        (NODE["X1"], NODE["SUR"], W_OR),
        (NODE["X2"], NODE["SUR"], W_OR),
        (NODE["SUR"], NODE["W"], W_SET),
        (NODE["W"], NODE["W"], W_SELF),
    ]
    # 内生预测更新反馈（2 条，本实验核心）
    spec += [
        (NODE["X1"], NODE["SP"], W_RST),     # 过度预测误差：直接擦除旧预测 SP (ON → OFF)
        (NODE["X2"], NODE["SP"], W_SET),     # 遗漏预测误差：直接置位新预测 SP (OFF → ON)
    ]

    if len(spec) != OUR_ADD:
        raise RuntimeError(f"设计边数 {len(spec)} ≠ {OUR_ADD}")
    n_new = expected_new(W0, spec)
    W1 = add_edges(W0, spec)
    nnz_exp = nnz_base_exp + OUR_ADD
    nnz_ok = (W1.nnz == nnz_exp)
    fsize = save_W(DHES, W1)
    md5_1 = md5_file(os.path.join(DHES, "weights.npz"))
    log(f"    设计边数 {len(spec)}（全为新增：{n_new == OUR_ADD}）；写盘 {fsize / 1e6:.1f} MB")
    log(f"    nnz = {W1.nnz:,}  期望 {nnz_exp:,}  {'✓' if nnz_ok else '✗'}")
    log(f"    md5_1 = {md5_1}")

    # 零边校验（构造前基线 W0 与构造后 W1）
    zero_ok = all(
        edge_val(W0, e, p) is None and edge_val(W0, p, e) is None
        for e in chain_nodes for p in picked
    )
    core_ids = [NODE[nm] for nm in CORE]
    core_zero = all(
        edge_val(W0, a, b) is None
        for a in core_ids for b in core_ids
    )
    extra = [(e, p) for e in chain_nodes for p in picked if edge_val(W1, e, p) is not None]
    pool2chain = [(p, e) for p in picked for e in chain_nodes if edge_val(W1, p, e) is not None]
    log(f"    零边校验：W0 链↔池无原生边={zero_ok}  核心层无原生边={core_zero}  "
        f"W1 链→池={len(extra)}(应8)  池→链={len(pool2chain)}(应0)")

    del W0, W1
    gc.collect()

    # ─────────────────────────────── [D] 加载 FlyBrain 并核验读回权重
    log("\n[D] 加载 FlyBrain（data/fly-data-update），核验关键边读回")
    fb = load_fb(DHES, "update")
    key_checks = [
        ("X1→SP(擦除)", NODE["X1"], NODE["SP"], W_RST),
        ("X2→SP(置位)", NODE["X2"], NODE["SP"], W_SET),
        ("X1→SUR", NODE["X1"], NODE["SUR"], W_OR),
        ("X2→SUR", NODE["X2"], NODE["SUR"], W_OR),
        ("SUR→W", NODE["SUR"], NODE["W"], W_SET),
        ("W→W", NODE["W"], NODE["W"], W_SELF),
    ]
    for lbl, pre, post, wexp in key_checks:
        got = fb_edge(fb, post, pre)
        ok = isinstance(got, float) and abs(got - wexp) < 1e-4
        log(f"    {lbl:14s} #{pre}→#{post}  got={got}  exp={wexp:+.3f}  {'✓' if ok else '✗'}")

    # ─────────────────────────────── [E] 运行五组测试（BLANK + 4 道题）
    watch = list(picked) + list(chain_nodes) + list(old_nodes)
    p90_set, p91_set, p92_set = set(p90_nodes), set(p91_nodes), set(p92_nodes)
    p93_set, p94_set, p95_set = set(p93_nodes), set(p94_nodes), set(p95_nodes)
    old_set = set(old_nodes)

    cases = [
        ("BLANK",  "空白基线（零刺激）", None, None, None),
        ("MATCH",  "一致题（SP=ON, SA=ON）", "ON", "ON", None),
        ("UNEXP1", "过度预测更新（SP=ON, SA=OFF → SP 擦除为 OFF）", "ON", "OFF", None),
        ("UNEXP2", "遗漏预测更新（SP=OFF, SA=ON → SP 置位为 ON）", "OFF", "ON", None),
        ("REUPD",  "双向连续更新（SP=ON, SA=OFF → SP=OFF；t=120 写入 SA=ON → SP=ON）", "ON", "OFF", "ON"),
    ]

    res = {}
    late_full = STEPS - LATE_T
    log(f"\n[E] 运行五组测试（STEPS={STEPS}，末窗 t≥{LATE_T} 共 {late_full} 拍；全程冻结权重）")
    for tag, desc, pm, am, am2 in cases:
        if pm is None:
            sched, meta = {}, {}
        else:
            sched, meta = build_sched(pm, am, NODE, V_NODE, phase2_a_mode=am2)
        r = run_sched(fb, sched, watch)

        # 统计本设计 23 节点、链外残余、旧 6 套 fabric
        info = dict(total=r["total"], secs=r["secs"], meta=meta, per_step=r["per_step"])
        pool_tot = sum(r["counts"][n] for n in picked)
        chain_tot = sum(r["counts"][n] for n in chain_nodes)
        old_tot = sum(r["counts"][n] for n in old_nodes)
        info["resid"] = r["total"] - pool_tot - chain_tot - old_tot
        info["old"] = old_tot
        info["p90"] = sum(r["counts"][n] for n in p90_set)
        info["p91"] = sum(r["counts"][n] for n in p91_set)
        info["p92"] = sum(r["counts"][n] for n in p92_set)
        info["p93"] = sum(r["counts"][n] for n in p93_set)
        info["p94"] = sum(r["counts"][n] for n in p94_set)
        info["p95"] = sum(r["counts"][n] for n in p95_set)

        for nm in NEED:
            n = NODE[nm]
            ts = r["times"][n]
            late = sum(1 for t in ts if t >= LATE_T)
            mid = sum(1 for t in ts if MID_LO <= t < MID_HI)
            info[nm] = dict(
                cnt=r["counts"][n],
                first=r["first"][n],
                last=(ts[-1] if ts else None),
                late=late,
                mid=mid,
                times=ts,
                v=r["v"][n],
            )
        res[tag] = info

        hr("-")
        log(f"  [{tag}] {desc}  ({r['secs']:.2f}s, total={r['total']}, resid={info['resid']}, old={old_tot})")
        for nm in CORE:
            d = info[nm]
            log(f"    {nm:5s}  cnt={d['cnt']:3d}  first={str(d['first']):>4s}  last={str(d['last']):>4s}  "
                f"mid[{MID_LO},{MID_HI})={d['mid']:2d}  late{LATE_LBL}={d['late']:3d}  "
                f"ts={compress_ranges(d['times'][:12])}{'…' if len(d['times']) > 12 else ''}")

    # ─────────────────────────────── [F] 轨迹波形（0..TRACE_N）
    hr("═")
    log(f"[F] 核心节点脉冲轨迹（t = 0..{TRACE_N - 1}，每格 1 拍）")
    hr("═")
    for tag in ("MATCH", "UNEXP1", "UNEXP2", "REUPD"):
        log(f"  ── {tag} ──")
        ps = res[tag]["per_step"]
        for nm in CORE:
            log(f"    {nm:5s} |{bits(ps, NODE[nm], 0, TRACE_N)}|")

    # ─────────────────────────────── [G] 验收判据汇总
    md5_2 = md5_file(os.path.join(DHES, "weights.npz"))
    hr("═")
    log("[G] 验收判据汇总")
    hr("═")

    rm, ru1, ru2, rre = res["MATCH"], res["UNEXP1"], res["UNEXP2"], res["REUPD"]

    # 判据 1：空白
    blank_ok = (res["BLANK"]["total"] == 0 and sum(res["BLANK"][nm]["cnt"] for nm in NEED) == 0)

    # 判据 2：一致题 MATCH — SP=ON, SA=ON；不惊醒、不更新
    match_ok = (
        rm["SP"]["first"] is not None and rm["SP"]["late"] == late_full
        and rm["SA"]["first"] is not None and rm["SA"]["late"] == late_full
        and all(rm[nm]["cnt"] == 0 for nm in ("NotP", "NotA", "X1", "X2", "SUR", "W"))
    )
    log(f"  判据·一致题   SP末窗={rm['SP']['late']}/{late_full} SA末窗={rm['SA']['late']}/{late_full}  "
        f"NotP/NotA/X1/X2/SUR/W={rm['NotP']['cnt']}/{rm['NotA']['cnt']}/{rm['X1']['cnt']}/"
        f"{rm['X2']['cnt']}/{rm['SUR']['cnt']}/{rm['W']['cnt']}  {'✓' if match_ok else '✗'}")

    # 判据 3：过度预测更新 UNEXP1 — SP 先亮后被擦除为 0；SUR 闪亮后平息为 0；W 持续自持 100/100
    sp_erase_u1 = first_gap_after(ru1["SP"]["times"], 0)
    u1_ok = (
        ru1["SP"]["first"] is not None and sp_erase_u1 is not None and ru1["SP"]["late"] == 0
        and ru1["SA"]["cnt"] == 0
        and ru1["X1"]["cnt"] >= 1 and ru1["X1"]["late"] == 0
        and ru1["X2"]["cnt"] == 0
        and ru1["SUR"]["cnt"] >= 1 and ru1["SUR"]["late"] == 0
        and ru1["W"]["first"] is not None and ru1["W"]["late"] == late_full
    )
    log(f"  判据·更新一   SP首={ru1['SP']['first']} 擦除={sp_erase_u1} 末窗={ru1['SP']['late']}  "
        f"X1总={ru1['X1']['cnt']}(末0={ru1['X1']['late']==0}) X2={ru1['X2']['cnt']}  "
        f"SUR总={ru1['SUR']['cnt']}(末={ru1['SUR']['late']}) W末窗={ru1['W']['late']}/{late_full}  "
        f"{'✓' if u1_ok else '✗'}")

    # 判据 4：遗漏预测更新 UNEXP2 — SP 初始 OFF 被 X2 置位为 ON(100/100)；NotP 随后熄灭；SUR 闪亮后平息；W 自持
    notp_erase_u2 = first_gap_after(ru2["NotP"]["times"], 0)
    u2_ok = (
        ru2["SA"]["first"] is not None and ru2["SA"]["late"] == late_full
        and ru2["SP"]["first"] is not None and ru2["SP"]["late"] == late_full
        and ru2["NotP"]["first"] is not None and notp_erase_u2 is not None and ru2["NotP"]["late"] == 0
        and ru2["NotA"]["cnt"] == 0
        and ru2["X1"]["cnt"] == 0
        and ru2["X2"]["cnt"] >= 1 and ru2["X2"]["late"] == 0
        and ru2["SUR"]["cnt"] >= 1 and ru2["SUR"]["late"] == 0
        and ru2["W"]["first"] is not None and ru2["W"]["late"] == late_full
    )
    log(f"  判据·更新二   SA末窗={ru2['SA']['late']} SP首={ru2['SP']['first']} 末窗={ru2['SP']['late']}  "
        f"NotP首={ru2['NotP']['first']} 熄灭={notp_erase_u2} 末窗={ru2['NotP']['late']}  "
        f"X2总={ru2['X2']['cnt']}(末={ru2['X2']['late']}) SUR总={ru2['SUR']['cnt']}(末={ru2['SUR']['late']})  "
        f"W末窗={ru2['W']['late']}/{late_full}  {'✓' if u2_ok else '✗'}")

    # 判据 5：双向连续更新 REUPD — 阶段一 SP ON→OFF(中窗 0)，阶段二 SA=ON 触发 X2 重写 SP OFF→ON(末窗 100)，SUR 两次闪亮后均平息
    sp_erase_re = first_gap_after(rre["SP"]["times"], 0)
    sp_reignite_re = first_at_or_after(rre["SP"]["times"], T_PHASE2_SA)
    sur_p2 = first_at_or_after(rre["SUR"]["times"], T_PHASE2_SA)
    re_ok = (
        rre["SP"]["first"] is not None and sp_erase_re is not None and rre["SP"]["mid"] == 0
        and sp_reignite_re is not None and rre["SP"]["late"] == late_full
        and rre["SA"]["first"] is not None and rre["SA"]["first"] >= T_PHASE2_SA
        and rre["SA"]["late"] == late_full
        and rre["X1"]["cnt"] >= 1 and rre["X1"]["late"] == 0
        and rre["X2"]["cnt"] >= 1 and rre["X2"]["late"] == 0
        and rre["SUR"]["cnt"] >= 2 and rre["SUR"]["mid"] == 0 and sur_p2 is not None and rre["SUR"]["late"] == 0
        and rre["NotP"]["late"] == 0 and rre["NotA"]["late"] == 0
        and rre["W"]["first"] is not None and rre["W"]["late"] == late_full
    )
    log(f"  判据·连续更新 SP首={rre['SP']['first']} 擦={sp_erase_re} 中窗={rre['SP']['mid']} "
        f"重写={sp_reignite_re} 末窗={rre['SP']['late']}  "
        f"X1={rre['X1']['cnt']} X2={rre['X2']['cnt']} SUR={rre['SUR']['cnt']}(p2={sur_p2},末={rre['SUR']['late']})  "
        f"W末窗={rre['W']['late']}/{late_full}  {'✓' if re_ok else '✗'}")

    # 判据 6：因果时序链
    u1_chain = (ru1["SP"]["first"], ru1["ZD"]["first"], ru1["NotA"]["first"],
                ru1["X1"]["first"], ru1["SUR"]["first"], ru1["W"]["first"])
    c1_ok = (
        all(x is not None for x in u1_chain)
        and all(a < b for a, b in zip(u1_chain, u1_chain[1:]))
        and sp_erase_u1 is not None and ru1["X1"]["first"] < sp_erase_u1 <= ru1["W"]["first"]
    )
    u2_chain = (ru2["SA"]["first"], ru2["ZD"]["first"], ru2["NotP"]["first"],
                ru2["X2"]["first"], ru2["SUR"]["first"], ru2["W"]["first"])
    c2_ok = (
        all(x is not None for x in u2_chain)
        and all(a < b for a, b in zip(u2_chain, u2_chain[1:]))
        and ru2["X2"]["first"] < ru2["SP"]["first"] < notp_erase_u2
    )
    re_chain = (rre["SP"]["first"], rre["X1"]["first"], sp_erase_re,
                rre["SA"]["first"], rre["X2"]["first"], sp_reignite_re)
    cre_ok = (
        all(x is not None for x in re_chain)
        and all(a < b for a, b in zip(re_chain, re_chain[1:]))
        and rre["X2"]["first"] < sur_p2
    )
    causal_ok = c1_ok and c2_ok and cre_ok
    log(f"  判据·因果序   U1: P({u1_chain[0]})<ZD({u1_chain[1]})<NotA({u1_chain[2]})<X1({u1_chain[3]})"
        f"<SUR({u1_chain[4]})<W({u1_chain[5]}) & X1<擦({sp_erase_u1})<=W {'✓' if c1_ok else '✗'}")
    log(f"                U2: A({u2_chain[0]})<ZD({u2_chain[1]})<NotP({u2_chain[2]})<X2({u2_chain[3]})"
        f"<SUR({u2_chain[4]})<W({u2_chain[5]}) & X2<P新({ru2['SP']['first']})<NotP熄({notp_erase_u2}) {'✓' if c2_ok else '✗'}")
    log(f"                RE: P({re_chain[0]})<X1({re_chain[1]})<擦({re_chain[2]})"
        f"<A2({re_chain[3]})<X2({re_chain[4]})<P重写({re_chain[5]}) {'✓' if cre_ok else '✗'}")

    # 判据 7-13：冻结、重绑定、零边、nnz、残余、旧惰性、空白
    freeze_ok = (md5_1 == md5_2)
    rebind_ok = (match_ok and u1_ok and u2_ok and re_ok and freeze_ok)
    log(f"  判据·重绑定   四题同一冻结 weights.npz 仅刺激不同（一致/擦除更新/置位更新/双向连续更新）  "
        f"{'✓' if rebind_ok else '✗'}")
    log(f"  判据·冻结     md5_1 = {md5_1}")
    log(f"                md5_2 = {md5_2}  "
        f"{'✓ 一致（权重全程未被改动）' if freeze_ok else '✗ 不一致'}")

    zero_ok2 = (zero_ok and core_zero and len(extra) == 8 and not pool2chain)
    log(f"  判据·零边     {len(NEED)} 池节点 vs E/I 双向无原生边 + 核心层双向零边（链→池恰 8 条）  "
        f"{'✓' if zero_ok2 else '✗'}")
    log(f"  判据·nnz      {nnz_ok}（BASE + 27 + 30 + 50 + 50 + 66 + 41 + {OUR_ADD} = {nnz_exp:,}）")

    run_tags = ("BLANK", "MATCH", "UNEXP1", "UNEXP2", "REUPD")
    resid_ok = all(res[t]["resid"] == 0 for t in run_tags)
    log("  判据·残余     "
        + "  ".join(f"{t}={res[t]['resid']}" for t in run_tags)
        + f"  {'✓ 全部 0' if resid_ok else '✗'}")

    old_ok = all(res[t]["old"] == 0 for t in run_tags)
    log("  判据·旧惰性   "
        + "  ".join(
            f"{t}={res[t]['p90']}/{res[t]['p91']}/{res[t]['p92']}/{res[t]['p93']}/{res[t]['p94']}/{res[t]['p95']}"
            for t in run_tags
        )
        + f"  {'✓ 旧 P90–P95 六套 fabric 全程 0' if old_ok else '✗ 被意外激活'}")

    log(f"  判据·空白     全脑 {res['BLANK']['total']}、本设计 {len(NEED)} 节点总放电 "
        f"{sum(res['BLANK'][nm]['cnt'] for nm in NEED)}  {'✓' if blank_ok else '✗'}")

    ok_all = (match_ok and u1_ok and u2_ok and re_ok and causal_ok and rebind_ok and freeze_ok
              and zero_ok2 and nnz_ok and resid_ok and blank_ok and old_ok)

    # ─────────────────────────────── [H] 失败分层定位
    hr("═")
    log("[H] 失败分层定位（写入槽层 → NOT 层 → XOR 误差层 → 内生更新反馈层 → 平息稳态层）")
    hr("═")
    if ok_all:
        log("    四道题与全部基础设施判据均通过，无需分层定位。")
    else:
        log(f"    状态汇总：match={match_ok} u1={u1_ok} u2={u2_ok} re={re_ok} causal={causal_ok} "
            f"freeze={freeze_ok} zero={zero_ok2} nnz={nnz_ok} resid={resid_ok} blank={blank_ok} old={old_ok}")

    # ─────────────────────────────── [I] 结论
    hr("═")
    log("[I] 结论")
    hr("═")
    if ok_all:
        log("  ⇒ 成：冻结权重下的「惊讶驱动预测更新」闭环达成 —— 同一份冻结权重、零外部更新调度：")
        log("    一致题 MATCH ：SP=ON 与 SA=ON 吻合，惊讶与更新均不触发（安心）；")
        log(f"    更新一 UNEXP1：SP=ON(t={u1_chain[0]}) 与 SA=OFF 冲突 ⇒ X1(t={u1_chain[3]}) 内生擦除 SP(t={sp_erase_u1})、"
            f"SUR(t={u1_chain[4]}) 闪亮后平息归 0、W(t={u1_chain[5]}) 持久记录；")
        log(f"    更新二 UNEXP2：SP=OFF 与 SA=ON(t={u2_chain[0]}) 冲突 ⇒ X2(t={u2_chain[3]}) 内生置位 SP(t={ru2['SP']['first']})、"
            f"NotP 熄灭(t={notp_erase_u2})、SUR(t={u2_chain[4]}) 闪亮后平息归 0、W(t={u2_chain[5]}) 持久记录；")
        log(f"    连续更新 REUPD：同一运行内完整经历 SP ON(t={re_chain[0]}) → 擦除 OFF(t={re_chain[2]}) → "
            f"环境翻转 SA=ON(t={re_chain[3]}) → 重写 ON(t={re_chain[5]})，两次惊讶均自动平息归 0；")
        log(f"    md5 全程冻结一致（{md5_1[:16]}…）；nnz={nnz_exp:,}；残余 0、空白 0、旧 P90–P95 六套 fabric 惰性 0（七套共存）。")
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
