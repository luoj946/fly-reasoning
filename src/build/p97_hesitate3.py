"""P97：冻结权重下的「多候选竞争（3 选 1 犹豫）」—— 纯突触内生逐层淘汰与 0/1/2 次回溯犹豫时长梯度

问题
----
P94 在冻结权重下验证了 2 候选回溯（借外部事件调度写入备选 Y），P96 实现了纯突触内生预测更新。
本实验将两者融合并扩展为「三候选竞争（C1 → C2 → C3）与内生逐层淘汰」（零外部回溯调度器，
同一冻结 weights.npz 全程不变，仅改变初始前提刺激 SE1/SE2/SE3）：
  1. 四个可写输入槽：初始候选 SC1 + 三个前提条件槽 SE1 / SE2 / SE3（标准 P91–P96 锁存口径：
     +60/−60/+30 自持，2 置位门 + OR 汇总 + 2 复位门直写）；
  2. 两个纯内生备选槽 SC2 / SC3（自持 +30，仅由前一级失败检测器内生激活与本级失败检测器内生擦除）；
  3. 三个电平取反 NotEk = NOT(SEk)（ZD → NotEk +3.0，SEk → NotEk −3.2）；
  4. 三级验证失败检测器 Dk = AND(SCk, NotEk)（每路 0.103），纯突触级联反馈：
       - D1 → SC1 (−60) 擦除 C1，同时 D1 → SC2 (+60) 内生激活 C2；
       - D2 → SC2 (−60) 擦除 C2，同时 D2 → SC3 (+60) 内生激活 C3；
       - D3 → SC3 (−60) 擦除 C3，同时 D3 → FAIL (+60) 内生置位弃权/无解锁存 FAIL（+30 自持）；
  5. 三个采纳门 Ak = AND(SCk, SEk)（每路 0.103），实现「先到先赢、3 选 1 互斥采纳」。

结构（复用 P94/P96 全部口径；新开 45 个 T2a 池节点，新增 84 条边）
--------------------------------------------------------------------
    v ← v*decay + gain*ΣW*s + tonic    decay=0.818731  tonic=0.14  gain=0.3
    v_rest = 0.772332   v_ss(W) = 0.772332 + 1.654997*W
    单路连续阈 W_thr = 0.137564
    池节点 45 = 4*(2 Sel + 4 门 + 1 OR + 1 槽) + 2 内生槽(SC2/SC3) + 11 机制(ZD/NotE1-3/D1-3/A1-3/FAIL)
    边数 84 = 4*14 写入锁存 + 2 内生自持 + 1 ZD 自持 + 6 NOT + 6 D-AND + 6 级联反馈 + 6 A-AND + 1 FAIL 自持
    从 data/fly-data-update 复制到 data/fly-data-hesitate3；反推并禁选
    P90(13)+P91(17)+P92(28)+P93(28)+P94(37)+P95(23)+P96(23) 共 169 个旧节点（七套旧 fabric 惰性 0）。

四道题（同一份冻结 weights.npz，零外部回溯调度，仅初始前提 SE1/SE2/SE3 刺激不同）
----------------------------------------------------------------------
    - 0 次回溯 (BT0)     ：E1=ON,  E2=ON,  E3=ON  ⇒ 优先采纳 A1，D1/D2/D3/SC2/SC3/A2/A3/FAIL 全 0；
    - 1 次回溯 (BT1)     ：E1=OFF, E2=ON,  E3=ON  ⇒ D1 单发擦 SC1、启 SC2 ⇒ 采纳 A2，SC3/A1/A3/D2/D3/FAIL 全 0；
    - 2 次回溯 (BT2)     ：E1=OFF, E2=OFF, E3=ON  ⇒ D1 切 SC2 → D2 切 SC3 ⇒ 采纳 A3，SC1/SC2 均擦除，A1/A2/D3/FAIL 全 0；
    - 三败弃权 (ALL_FAIL)：E1=OFF, E2=OFF, E3=OFF ⇒ D1→D2→D3 逐层淘汰 C1/C2/C3 ⇒ 触发内生弃权锁存 FAIL=ON，A1/A2/A3 全 0。

判据：四题状态与因果时序全过；犹豫时长严格单调递增 H0 < H1 < H2 < H_fail；
      md5 前后一致；零原生边；nnz=25,583,388；五组残余 0；空白全脑 0；
      旧 P90–P96 七套 fabric（169 节点）全程惰性 0（八套冻结电路共存）。
      日志同时写入 results/p97_stdout.txt。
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
DSRC = os.path.join(ROOT, "data", "fly-data-update")            # 源（只读，含 P90–P96 共 307 边）
DHES = os.path.join(ROOT, "data", "fly-data-hesitate3")         # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p97_stdout.txt")

STEPS = 320
DRIVE = 25.0
GAIN = 0.3
WIN = 12                                 # 写入紧窗长度（AND 恰好点火一次）
T_ZD_IGNITE = 35                         # 常驱动 ZD 点火拍（在 SC1 与 SE1/2/3 均稳定锁存后）

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0            # Set / D1→SC2 / D2→SC3 / D3→FAIL 置位
W_RST = -60.0           # 复位门 / Dk→SCk 擦除（直写）
W_SELF = 30.0           # S / ZD / FAIL → 自身自持
W_AND = 0.103           # 双连续源 → AND（窗口 (0.0688, 0.1376) 内）
W_F3_FALL = 0.58        # 旧 P92/P93 Fall 稀疏边口径（仅用于反推旧节点）
W_OR = 1.6              # AND(稀疏单发) → SetX，稀疏口径
W_NOT_Z = 3.0           # NOT 电平取反：常驱动 ZD → NotEk
W_NOT_INH = -3.2        # NOT 电平取反：源 SEk → NotEk

BASE_NNZ = 25582997
P90_ADD = 27                                # P90 (13 节点)
P91_ADD = 30                                # P91 (17 节点)
P92_ADD = 50                                # P92 (28 节点)
P93_ADD = 50                                # P93 (28 节点)
P94_ADD = 66                                # P94 (37 节点)
P95_ADD = 41                                # P95 (23 节点)
P96_ADD = 43                                # P96 (23 节点)
OUR_ADD = 84                                # P97 (45 节点)：4*14 + 2 + 1 + 6 + 6 + 6 + 6 + 1
CELL_TYPE = "T2a"
W_MAX_OUT = 0.12
LATE_T = 220
LATE_LBL = "(≥220)"
TRACE_N = 80

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

VAL_POS = {"V1": 19, "V2": 12, "V3": 7, "V4": 3}

SLOT_KEYS = ("C1", "E1", "E2", "E3")

# 45 个池节点：32 可写槽节点 + 2 内生候选槽 + 11 机制节点
NEED = [
    "SelC1_S", "SelC1_R", "SelE1_S", "SelE1_R",
    "SelE2_S", "SelE2_R", "SelE3_S", "SelE3_R",
    "G_C1S1", "G_C1S4", "G_C1R1", "G_C1R4",
    "G_E1S1", "G_E1S4", "G_E1R1", "G_E1R4",
    "G_E2S1", "G_E2S4", "G_E2R1", "G_E2R4",
    "G_E3S1", "G_E3S4", "G_E3R1", "G_E3R4",
    "SetC1", "SetE1", "SetE2", "SetE3",
    "SC1", "SE1", "SE2", "SE3",
    "SC2", "SC3",
    "ZD", "NotE1", "NotE2", "NotE3",
    "D1", "D2", "D3",
    "A1", "A2", "A3", "FAIL",
]

SLOTS = ("SC1", "SC2", "SC3", "SE1", "SE2", "SE3")
MECH = ("ZD", "NotE1", "NotE2", "NotE3", "D1", "D2", "D3", "A1", "A2", "A3", "FAIL")
CORE = SLOTS + MECH


# ────────────────────────────────────────────────────────── 日志
_LOG_FH = None


def init_log(path):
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


def add_slot_write(sched, slot, mode, vname, base_t, NODE, V_NODE):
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


# ────────────────────────────────────────────────────────── 反推 P90–P96 共 169 个旧节点
def old_fabric_nodes(W0, chain_set):
    """从 fly-data-update（含 P90–P96 共 307 边）按结构签名反推全部 169 个旧节点。

    先按唯一签名剥离 P95(23) 与 P96(23)：
      - P95/P96 的 W 节点：自环 +30，入 1 条 +60（SUR）且无 −60 入边（全局恰 2 个）
      - 区分 P95 与 P96：P96 的 X1/X2 含有 ±60 反馈出边指向 SP96；P95 的 X1/X2 无 ±60 出边
      - P96 的 SP96 恰有 2 条 +60 入边（SetP + X2）与 3 条 −60 入边（2 复位门 + X1）
    剥离 P95/P96 共 46 节点后，剩余 123 节点与 fly-data-hesitate 完全同构，按原签名反推 P90–P94。
    """
    W_csc = W0.tocsc()

    def pres_of(post, w_target):
        out = []
        a, b = int(W0.indptr[post]), int(W0.indptr[post + 1])
        for k in range(a, b):
            if abs(float(W0.data[k]) - w_target) < 1e-6:
                out.append(int(W0.indices[k]))
        return out

    def posts_of(pre, w_target):
        out = []
        a, b = int(W_csc.indptr[pre]), int(W_csc.indptr[pre + 1])
        for k in range(a, b):
            if abs(float(W_csc.data[k]) - w_target) < 1e-6:
                out.append(int(W_csc.indices[k]))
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

    p90_slots, dual_tri_slots, p94_sx_slots, p96_sp_slots, sur_w_cands = [], [], [], [], []
    for s0 in cands:
        set_pre = pres_of(s0, W_SET)
        rst_pre = pres_of(s0, W_RST)
        if len(set_pre) == 1 and len(rst_pre) == 0:
            sur_w_cands.append((s0, set_pre[0]))
        elif len(set_pre) == 1 and len(rst_pre) == 1:
            p90_slots.append((s0, set_pre[0], rst_pre[0]))
        elif len(set_pre) == 1 and len(rst_pre) == 2:
            dual_tri_slots.append((s0, set_pre[0], sorted(rst_pre)))
        elif len(set_pre) == 1 and len(rst_pre) == 3:
            p94_sx_slots.append((s0, set_pre[0], sorted(rst_pre)))
        elif len(set_pre) == 2 and len(rst_pre) == 3:
            p96_sp_slots.append((s0, sorted(set_pre), sorted(rst_pre)))

    if len(sur_w_cands) != 2:
        raise RuntimeError(f"P95/P96 W 节点反推失败：候选 {len(sur_w_cands)} 个（应恰 2）")
    if len(p90_slots) != 1:
        raise RuntimeError(f"P90 槽反推失败：候选 {len(p90_slots)} 个（应恰 1）")
    if len(p94_sx_slots) != 1:
        raise RuntimeError(f"P94 SX 槽反推失败：候选 {len(p94_sx_slots)} 个（应恰 1）")
    if len(p96_sp_slots) != 1:
        raise RuntimeError(f"P96 SP 槽反推失败：候选 {len(p96_sp_slots)} 个（应恰 1）")
    if len(dual_tri_slots) != 14:
        raise RuntimeError(f"P91–P96 双复位门槽反推失败：候选 {len(dual_tri_slots)} 个（应恰 14）")

    # 归一化 P96 SP 槽的 (SetP, gRP) 以便共用 collect_slot_nodes
    SP96, sp96_set_all, sp96_rst_all = p96_sp_slots[0]
    setP96_cands = [p for p in sp96_set_all if len(pres_of(p, W_OR)) == 2]
    gRP96 = sorted(g for g in sp96_rst_all if is_reset_gate(g))
    if len(setP96_cands) != 1 or len(gRP96) != 2:
        raise RuntimeError(f"P96 SP 入边拆分失败：SetP={setP96_cands} gR={gRP96}")

    slot_info_all = {sx: (setx, grx) for sx, setx, grx in dual_tri_slots}
    slot_info_all[SP96] = (setP96_cands[0], gRP96)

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

    def parse_surprise_group(W_n, SUR_n, tag):
        x_cands = sorted(pres_of(SUR_n, W_OR))
        if len(x_cands) != 2:
            raise RuntimeError(f"{tag} X1/X2 反推失败：候选 {x_cands}（应恰 2）")
        s_set, not_set, zd_set = set(), set(), set()
        has_fb = False
        for xn in x_cands:
            if posts_of(xn, W_SET) or posts_of(xn, W_RST):
                has_fb = True
            x_pres = pres_of(xn, W_AND)
            if len(x_pres) != 2:
                raise RuntimeError(f"{tag} X #{xn} 入边数 {len(x_pres)} ≠ 2")
            for p in x_pres:
                if p in slot_info_all:
                    s_set.add(p)
                else:
                    zds = pres_of(p, W_NOT_Z)
                    inhs = pres_of(p, W_NOT_INH)
                    if len(zds) == 1 and len(inhs) == 1:
                        not_set.add(p)
                        zd_set.add(zds[0])
                        s_set.add(inhs[0])
                    else:
                        raise RuntimeError(f"{tag} Not* #{p} 签名异常：ZD={zds} INH={inhs}")
        if len(s_set) != 2 or len(not_set) != 2 or len(zd_set) != 1:
            raise RuntimeError(f"{tag} 核心反推失败：slots={s_set} nots={not_set} zd={zd_set}")
        s_ids = sorted(s_set)
        nodes, _ = collect_slot_nodes(s_ids, tag, slot_info_all)
        ZD_n = sorted(zd_set)[0]
        not_ids = sorted(not_set)
        nodes += [ZD_n] + not_ids + x_cands + [SUR_n, W_n]
        if len(set(nodes)) != 23:
            raise RuntimeError(f"{tag} 节点数 {len(set(nodes))} ≠ 23")
        return nodes, has_fb, dict(slots=s_ids, ZD=ZD_n, Not=not_ids, X=x_cands, SUR=SUR_n, W=W_n)

    p95, p96 = None, None
    p95_info, p96_info = None, None
    for W_n, SUR_n in sur_w_cands:
        nodes, has_fb, info = parse_surprise_group(W_n, SUR_n, "P95/P96")
        if has_fb:
            p96, p96_info = nodes, info
        else:
            p95, p95_info = nodes, info
    if p95 is None or p96 is None:
        raise RuntimeError("P95 与 P96 区分失败（应恰 1 组无反馈 + 1 组有 ±60 反馈）")

    p95_p96_slot_set = set(p95_info["slots"]) | set(p96_info["slots"])
    dual_tri_rem = [(sx, setx, grx) for sx, setx, grx in dual_tri_slots if sx not in p95_p96_slot_set]
    if len(dual_tri_rem) != 11:
        raise RuntimeError(f"剔除 P95/P96 后剩余双复位门槽 {len(dual_tri_rem)} ≠ 11")

    # P90 (13 节点)
    S0, Set0, Rst0 = p90_slots[0]
    gS0 = pres_of(Set0, W_OR)
    gR0 = pres_of(Rst0, W_OR)
    if len(gS0) != 4 or len(gR0) != 4:
        raise RuntimeError(f"P90 门反推失败：Set {len(gS0)} / Rst {len(gR0)}")
    selS0, selR0 = sel_of(gS0), sel_of(gR0)
    if len(selS0) != 1 or len(selR0) != 1:
        raise RuntimeError(f"P90 Sel 反推失败：{selS0} / {selR0}")
    p90 = [S0, Set0, Rst0] + sorted(gS0) + sorted(gR0) + sorted(selS0) + sorted(selR0)
    if len(set(p90)) != 13:
        raise RuntimeError(f"P90 节点数 {len(set(p90))} ≠ 13")

    # P94 核心链
    SX94, SetX94, rstX_all = p94_sx_slots[0]
    gRX94 = sorted(g for g in rstX_all if is_reset_gate(g))
    d_cands = [g for g in rstX_all if not is_reset_gate(g)]
    if len(gRX94) != 2 or len(d_cands) != 1:
        raise RuntimeError(f"P94 SX 复位入边拆分失败：gR={gRX94} D={d_cands}")
    D94 = d_cands[0]
    note_cands = [p for p in pres_of(D94, W_AND) if p != SX94]
    if len(note_cands) != 1:
        raise RuntimeError(f"P94 NotE 反推失败")
    NotE94 = note_cands[0]
    zd_cands, se_cands = pres_of(NotE94, W_NOT_Z), pres_of(NotE94, W_NOT_INH)
    if len(zd_cands) != 1 or len(se_cands) != 1:
        raise RuntimeError(f"P94 ZD/SE 反推失败")
    ZD94, SE94 = zd_cands[0], se_cands[0]

    def and_outs(pre):
        a, b = int(W_csc.indptr[pre]), int(W_csc.indptr[pre + 1])
        return {int(W_csc.indices[k]) for k in range(a, b) if abs(float(W_csc.data[k]) - W_AND) < 1e-6}

    a_cands = sorted(and_outs(SX94) & and_outs(SE94))
    if len(a_cands) != 1:
        raise RuntimeError(f"P94 A 反推失败：{a_cands}")
    A94 = a_cands[0]

    slot_info = {sx: (setx, grx) for sx, setx, grx in dual_tri_rem}
    slot_info[SX94] = (SetX94, gRX94)
    rem_slot_ids = [sx for sx, _, _ in dual_tri_rem if sx != SE94]
    and_posts = defaultdict(list)
    for sx in rem_slot_ids:
        a, b = int(W_csc.indptr[sx]), int(W_csc.indptr[sx + 1])
        for k in range(a, b):
            if abs(float(W_csc.data[k]) - W_AND) < 1e-6:
                and_posts[int(W_csc.indices[k])].append(sx)

    pair_ands = {p: sorted(pres) for p, pres in and_posts.items() if len(pres) == 2}
    if len(pair_ands) != 8:
        raise RuntimeError(f"P91–P94 双槽 AND 反推失败：{len(pair_ands)} ≠ 8")

    slot_pair_cnt = defaultdict(int)
    for p, pres in pair_ands.items():
        for sx in pres:
            slot_pair_cnt[sx] += 1

    pair2_s_ids = sorted(sx for sx in rem_slot_ids if slot_pair_cnt[sx] == 1)
    tri_s_ids = sorted(sx for sx in rem_slot_ids if slot_pair_cnt[sx] == 2)
    if len(pair2_s_ids) != 4 or len(tri_s_ids) != 6:
        raise RuntimeError(f"双槽/三槽划分失败：{len(pair2_s_ids)}/{len(tri_s_ids)}")

    pair2_set = set(pair2_s_ids)
    two_groups = [(sorted(pres), p) for p, pres in pair_ands.items() if set(pres) <= pair2_set]
    if len(two_groups) != 2:
        raise RuntimeError(f"P91/P94(A2) 分组失败：{two_groups}")
    two_groups.sort(key=lambda grp: (min(round(out_wmax(W0, s), 6) for s in grp[0]), min(grp[0])))
    p91_s_ids, Z91 = two_groups[0]
    p94_pair_s_ids, A2_94 = two_groups[1]

    p91, p91_detail = collect_slot_nodes(p91_s_ids, "P91", slot_info)
    p91.append(Z91)
    if len(set(p91)) != 17:
        raise RuntimeError(f"P91 节点数 {len(set(p91))} ≠ 17")

    p94, _ = collect_slot_nodes([SX94, SE94] + p94_pair_s_ids, "P94", slot_info)
    p94 += [ZD94, NotE94, D94, A94, A2_94]
    if len(set(p94)) != 37:
        raise RuntimeError(f"P94 节点数 {len(set(p94))} ≠ 37")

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
        raise RuntimeError(f"P92/P93 连通分量拆分失败：{comps}")

    def collect_tri_group(s_ids, tag):
        nodes, detail = collect_slot_nodes(s_ids, tag, slot_info)
        s_set = set(s_ids)
        f_nodes = sorted(p for p, pres in pair_ands.items() if set(pres) < s_set)
        fall_hits = []
        for fn in f_nodes:
            a, b = int(W_csc.indptr[fn]), int(W_csc.indptr[fn + 1])
            for k in range(a, b):
                if abs(float(W_csc.data[k]) - W_F3_FALL) < 1e-6:
                    cand_fall = int(W_csc.indices[k])
                    sc_pres = [sx for sx in and_posts.get(cand_fall, []) if sx in s_set]
                    if len(sc_pres) == 1:
                        fall_hits.append((cand_fall, fn, sc_pres[0]))
        if len(f_nodes) != 3 or len(fall_hits) != 1:
            raise RuntimeError(f"{tag} F/Fall 反推失败")
        fall_n, f3_n, sc_n = fall_hits[0]
        nodes += f_nodes + [fall_n]
        if len(set(nodes)) != 28:
            raise RuntimeError(f"{tag} 节点数 {len(set(nodes))} ≠ 28")
        return nodes, dict(slots=detail, F=f_nodes, F3=f3_n, SC=sc_n, Fall=fall_n)

    p92, p92_info = collect_tri_group(comps[0], "P92")
    p93, p93_info = collect_tri_group(comps[1], "P93")

    all_old = p90 + p91 + p92 + p93 + p94 + p95 + p96
    if len(set(all_old)) != 169:
        raise RuntimeError(f"P90–P96 去重节点数 {len(set(all_old))} ≠ 169")
    return p90, p91, p92, p93, p94, p95, p96, dict(
        p90=dict(S=S0),
        p91=dict(slots=[d["S"] for d in p91_detail], Z=Z91),
        p92=p92_info,
        p93=p93_info,
        p94=dict(SX=SX94, SE=SE94, D=D94),
        p95=p95_info,
        p96=p96_info,
    )


# ────────────────────────────────────────────────────────── 运行器
def build_sched(e1_mode, e2_mode, e3_mode, NODE, V_NODE):
    """刺激表：t=0 基拍同时写入前提 SE1/SE2/SE3（共用 V4[3,15)）与初始候选 SC1=ON（用 V1[19,31)），
    t=T_ZD_IGNITE(35) 点火 ZD；之后零外部干预，100% 由突触回路内生完成逐层淘汰与切换。"""
    sched = {}
    win_e1 = add_slot_write(sched, "E1", e1_mode, "V4", 0, NODE, V_NODE)
    win_e2 = add_slot_write(sched, "E2", e2_mode, "V4", 0, NODE, V_NODE)
    win_e3 = add_slot_write(sched, "E3", e3_mode, "V4", 0, NODE, V_NODE)
    win_c1 = add_slot_write(sched, "C1", "ON",    "V1", 0, NODE, V_NODE)
    lst = sched.setdefault(T_ZD_IGNITE, [])
    if NODE["ZD"] not in lst:
        lst.append(NODE["ZD"])
    return sched, dict(win_e1=win_e1, win_e2=win_e2, win_e3=win_e3, win_c1=win_c1, t_zd=T_ZD_IGNITE)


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
    log("P97  冻结权重下的「多候选竞争（3 选 1 犹豫）」：纯突触内生逐层淘汰与 0/1/2 次回溯时长梯度")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-hesitate3（从 fly-data-update 复制，含 P90–P96 共 307 边；不碰其他目录）")
    if os.path.isdir(DHES):
        for _ in range(5):
            try:
                shutil.rmtree(DHES)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-hesitate3")
    os.makedirs(DHES, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(DSRC, fn), os.path.join(DHES, fn))
    same = (open(os.path.join(DSRC, "weights.npz"), "rb").read()
            == open(os.path.join(DHES, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DHES, fn)) / 1e6:8.1f} MB")
    log(f"    与 fly-data-update 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W（update），校验 E 链 / I 回路 / nnz（含 P90–P96 共 307 边）")
    W0 = read_W(DHES)
    nnz_base_exp = BASE_NNZ + P90_ADD + P91_ADD + P92_ADD + P93_ADD + P94_ADD + P95_ADD + P96_ADD
    nnz_base_ok = W0.nnz == nnz_base_exp
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {nnz_base_exp:,} "
        f"（BASE + 27 + 30 + 50 + 50 + 66 + 41 + 43）  {'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:+g}）：{'✓' if ok_inh else '✗'}")

    chain_nodes = list(E) + list(I_LIST)
    chain_set = set(chain_nodes)

    # ─────────────────────────────── [B] 反推 P90–P96 共 169 个旧节点 + 选 45 个池节点
    log("\n[B] 反推 P90–P96 共 169 个旧节点 → 禁选；再选本设计 45 个 T2a 池节点")
    p90_n, p91_n, p92_n, p93_n, p94_n, p95_n, p96_n, old_map = old_fabric_nodes(W0, chain_set)
    old_nodes = p90_n + p91_n + p92_n + p93_n + p94_n + p95_n + p96_n
    log(f"    P90(13) ✓ S=#{old_map['p90']['S']} | P91(17) ✓ Z=#{old_map['p91']['Z']} | "
        f"P92(28) ✓ Fall=#{old_map['p92']['Fall']} | P93(28) ✓ Fall=#{old_map['p93']['Fall']}")
    log(f"    P94(37) ✓ SX=#{old_map['p94']['SX']} D=#{old_map['p94']['D']} | "
        f"P95(23) ✓ W=#{old_map['p95']['W']} | P96(23) ✓ W=#{old_map['p96']['W']}")

    with np.load(os.path.join(DHES, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    banned = set(chain_nodes) | set(old_nodes)
    thr = (1.0 - 0.772332) / 1.654997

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
    if len(picked) != len(NEED):
        raise RuntimeError(f"池不足：{len(picked)}/{len(NEED)}")
    NODE = dict(zip(NEED, [int(v) for v in picked]))
    V_NODE = {k: int(E[p]) for k, p in VAL_POS.items()}
    log(f"    选出 {len(NEED)} 个池节点（累计出权避险跳过 {n_skip_cum} 个）：")
    for nm in CORE:
        c = NODE[nm]
        log(f"      {nm:<7s} = #{c:<7d} in={int(in_deg[c]):>3d}  out={int(out_deg[c]):>3d}  max|w_out|={out_wmax(W0, c):.4f}")

    # ─────────────────────────────── [C] 接线 + 写盘冻结
    log("\n[C] 构造 84 条边（4*14 写入锁存 + 2 内生槽自持 + 26 三级逐层淘汰/采纳/弃权机制）")
    spec = []
    for X in SLOT_KEYS:
        SS, SR = NODE[f"Sel{X}_S"], NODE[f"Sel{X}_R"]
        SetN, SN = NODE[f"Set{X}"], NODE[f"S{X}"]
        for vs in ("1", "4"):
            vx = V_NODE[f"V{vs}"]
            gs = NODE[f"G_{X}S{vs}"]
            gr = NODE[f"G_{X}R{vs}"]
            spec += [
                (vx, gs, W_AND,  f"V{vs}→G_{X}S{vs}"),
                (SS, gs, W_AND,  f"Sel{X}_S→G_{X}S{vs}"),
                (gs, SetN, W_OR, f"G_{X}S{vs}→Set{X}"),
                (vx, gr, W_AND,  f"V{vs}→G_{X}R{vs}"),
                (SR, gr, W_AND,  f"Sel{X}_R→G_{X}R{vs}"),
                (gr, SN, W_RST,  f"G_{X}R{vs}→S{X}"),
            ]
        spec += [
            (SetN, SN, W_SET, f"Set{X}→S{X}"),
            (SN, SN, W_SELF,  f"S{X}→S{X}"),
        ]

    # 内生备选槽自持 + ZD 自持 + FAIL 自持
    spec += [
        (NODE["SC2"],  NODE["SC2"],  W_SELF, "SC2→SC2"),
        (NODE["SC3"],  NODE["SC3"],  W_SELF, "SC3→SC3"),
        (NODE["ZD"],   NODE["ZD"],   W_SELF, "ZD→ZD"),
        (NODE["FAIL"], NODE["FAIL"], W_SELF, "FAIL→FAIL"),
    ]
    # 三路 NOT + 三级 Dk + 三路 Ak
    for k in ("1", "2", "3"):
        spec += [
            (NODE["ZD"],         NODE[f"NotE{k}"], W_NOT_Z,   f"ZD→NotE{k}"),
            (NODE[f"SE{k}"],     NODE[f"NotE{k}"], W_NOT_INH, f"SE{k}→NotE{k}"),
            (NODE[f"SC{k}"],     NODE[f"D{k}"],    W_AND,     f"SC{k}→D{k}"),
            (NODE[f"NotE{k}"],   NODE[f"D{k}"],    W_AND,     f"NotE{k}→D{k}"),
            (NODE[f"SC{k}"],     NODE[f"A{k}"],    W_AND,     f"SC{k}→A{k}"),
            (NODE[f"SE{k}"],     NODE[f"A{k}"],    W_AND,     f"SE{k}→A{k}"),
        ]
    # 三级内生级联反馈：擦除当前候选 + 激活下一候选（或 FAIL）
    spec += [
        (NODE["D1"], NODE["SC1"],  W_RST, "D1→SC1(擦除C1)"),
        (NODE["D1"], NODE["SC2"],  W_SET, "D1→SC2(启C2)"),
        (NODE["D2"], NODE["SC2"],  W_RST, "D2→SC2(擦除C2)"),
        (NODE["D2"], NODE["SC3"],  W_SET, "D2→SC3(启C3)"),
        (NODE["D3"], NODE["SC3"],  W_RST, "D3→SC3(擦除C3)"),
        (NODE["D3"], NODE["FAIL"], W_SET, "D3→FAIL(弃权)"),
    ]

    assert len(spec) == OUR_ADD, f"边数 {len(spec)} ≠ {OUR_ADD}"
    n_new = expected_new(W0, [(a, b, w) for a, b, w, _ in spec])
    Wn = add_edges(W0, [(a, b, w) for a, b, w, _ in spec])
    nnz_exp = nnz_base_exp + OUR_ADD
    nnz_ok = (Wn.nnz == nnz_exp and n_new == OUR_ADD)
    sz = save_W(DHES, Wn)
    md5_1 = md5_file(os.path.join(DHES, "weights.npz"))

    zero_w0_ok = all(edge_val(W0, p, c) is None and edge_val(W0, c, p) is None
                     for p in NODE.values() for c in chain_nodes)
    pair_free = all(free_between(NODE[NEED[i]], NODE[NEED[j]])
                    for i in range(len(NEED)) for j in range(i + 1, len(NEED)))
    c2p = sum(1 for p in NODE.values() for c in chain_nodes if edge_val(Wn, c, p) is not None)
    p2c = sum(1 for p in NODE.values() for c in chain_nodes if edge_val(Wn, p, c) is not None)
    del Wn
    gc.collect()
    log(f"    设计边数 {len(spec)}（全为新增：{n_new == OUR_ADD}）；写盘 {sz / 1e6:.1f} MB")
    log(f"    nnz = {nnz_base_exp + n_new:,}  期望 {nnz_exp:,}  {'✓' if nnz_ok else '✗'}")
    log(f"    md5_1 = {md5_1}")
    log(f"    零边校验：W0 链↔池无原生边={zero_w0_ok}  池内两两无原生边={pair_free}  "
        f"W1 链→池={c2p}(应16)  池→链={p2c}(应0)")

    # ─────────────────────────────── [D] 加载 FlyBrain 并核验关键边
    log("\n[D] 加载 FlyBrain（data/fly-data-hesitate3），核验级联反馈边读回")
    fb = load_fb(DHES, "hesitate3")
    key_checks = [
        ("D1→SC1(擦)", NODE["D1"], NODE["SC1"], W_RST),
        ("D1→SC2(启)", NODE["D1"], NODE["SC2"], W_SET),
        ("D2→SC2(擦)", NODE["D2"], NODE["SC2"], W_RST),
        ("D2→SC3(启)", NODE["D2"], NODE["SC3"], W_SET),
        ("D3→SC3(擦)", NODE["D3"], NODE["SC3"], W_RST),
        ("D3→FAIL(弃)", NODE["D3"], NODE["FAIL"], W_SET),
    ]
    edge_rb_ok = True
    for lab, pre, post, exp in key_checks:
        got = fb_edge(fb, post, pre)
        ok = isinstance(got, float) and abs(got - exp) < 1e-4
        edge_rb_ok &= ok
        log(f"    {lab:<12s} #{pre}→#{post}  got={got}  exp={exp:+.3f}  {'✓' if ok else '✗'}")

    # ─────────────────────────────── [E] 运行五组测试
    log(f"\n[E] 运行五组测试（STEPS={STEPS}，末窗 t≥{LATE_T} 共 {STEPS - LATE_T} 拍；全程冻结权重，零外部回溯调度）")
    watch_all = E + list(I_LIST) + [NODE[n] for n in NEED] + old_nodes
    old_groups = [
        ("P90", p90_n), ("P91", p91_n), ("P92", p92_n), ("P93", p93_n),
        ("P94", p94_n), ("P95", p95_n), ("P96", p96_n),
    ]

    cases = [
        ("BLANK",    "空白基线（零刺激）",                             None),
        ("BT0",      "0 次回溯（E1=ON,  E2=ON,  E3=ON  → 优先采纳 A1）", ("ON",  "ON",  "ON")),
        ("BT1",      "1 次回溯（E1=OFF, E2=ON,  E3=ON  → 淘汰 C1 采纳 A2）", ("OFF", "ON",  "ON")),
        ("BT2",      "2 次回溯（E1=OFF, E2=OFF, E3=ON  → 淘汰 C1→C2 采纳 A3）", ("OFF", "OFF", "ON")),
        ("ALL_FAIL", "三败弃权（E1=OFF, E2=OFF, E3=OFF → 淘汰 C1→C2→C3 触发 FAIL）", ("OFF", "OFF", "OFF")),
    ]

    R = {}
    for code, title, modes in cases:
        hr("-")
        if modes is None:
            sched = {}
        else:
            sched, _ = build_sched(*modes, NODE, V_NODE)
        r = run_sched(fb, sched, watch_all)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][NODE[n]] for n in NEED)
        old_sums = {g: sum(r["counts"][n] for n in ns) for g, ns in old_groups}
        old_tot = sum(old_sums.values())
        resid = r["total"] - e_sum - i_sum - n_sum - old_tot
        log(f"  [{code}] {title}  ({r['secs']:.2f}s, total={r['total']}, resid={resid}, old={old_tot})")
        info = dict(total=r["total"], resid=resid, old=old_tot, old_sums=old_sums, per_step=r["per_step"])
        for nm in CORE:
            nd = NODE[nm]
            ts = r["times"][nd]
            late = sum(1 for t in ts if t >= LATE_T)
            info[nm] = dict(
                cnt=r["counts"][nd],
                first=r["first"][nd],
                last=(ts[-1] if ts else None),
                erase=first_gap_after(ts, 0),
                late=late,
                ts=ts,
            )
            if code != "BLANK" or r["counts"][nd] > 0:
                log(f"    {nm:<6s} cnt={r['counts'][nd]:>3d}  first={str(r['first'][nd]):>4s}  "
                    f"erase={str(info[nm]['erase']):>4s}  late(≥220)={late:>3d}  ts={compress_ranges(ts[:12])}"
                    f"{'…' if len(ts) > 12 else ''}")
        if code != "BLANK":
            log(f"    逐拍(0..{TRACE_N - 1}): " + "".join(str(t % 10) for t in range(TRACE_N)))
            for nm in ("SC1", "SC2", "SC3", "ZD", "D1", "D2", "D3", "A1", "A2", "A3", "FAIL"):
                log(f"      {nm:<5s} " + bits(r["per_step"], NODE[nm], 0, TRACE_N))
        R[code] = info

    # ─────────────────────────────── [F] 犹豫时长梯度与全判据汇总
    md5_2 = md5_file(os.path.join(DHES, "weights.npz"))
    md5_ok = (md5_1 == md5_2)

    hr("═")
    log("[F] 犹豫时长梯度量化与全判据验收")
    hr("═")

    def lat(code, target):
        t0 = R[code]["SC1"]["first"]
        t1 = R[code][target]["first"]
        return (t1 - t0) if (t0 is not None and t1 is not None) else None

    h0 = lat("BT0", "A1")
    h1 = lat("BT1", "A2")
    h2 = lat("BT2", "A3")
    hf = lat("ALL_FAIL", "FAIL")
    log(f"  犹豫时长（决策首放 − SC1 写入首放）：")
    log(f"    0 次回溯 BT0      : SC1({R['BT0']['SC1']['first']}) → A1({R['BT0']['A1']['first']})      H0 = {h0} 拍")
    log(f"    1 次回溯 BT1      : SC1({R['BT1']['SC1']['first']}) → A2({R['BT1']['A2']['first']})      H1 = {h1} 拍  (+{h1 - h0 if (h1 is not None and h0 is not None) else None})")
    log(f"    2 次回溯 BT2      : SC1({R['BT2']['SC1']['first']}) → A3({R['BT2']['A3']['first']})      H2 = {h2} 拍  (+{h2 - h1 if (h2 is not None and h1 is not None) else None})")
    log(f"    3 次淘汰 ALL_FAIL : SC1({R['ALL_FAIL']['SC1']['first']}) → FAIL({R['ALL_FAIL']['FAIL']['first']})   Hf = {hf} 拍  (+{hf - h2 if (hf is not None and h2 is not None) else None})")

    grad_ok = (None not in (h0, h1, h2, hf)) and (0 < h0 < h1 < h2 < hf)

    # 逐题状态与因果序判据
    bt0 = R["BT0"]
    bt0_ok = (
        bt0["SC1"]["late"] == 100 and bt0["A1"]["late"] > 0
        and all(bt0[k]["cnt"] == 0 for k in ("SC2", "SC3", "D1", "D2", "D3", "A2", "A3", "FAIL"))
        and bt0["SC1"]["first"] < bt0["A1"]["first"]
    )

    bt1 = R["BT1"]
    bt1_ok = (
        bt1["D1"]["cnt"] == 1 and bt1["SC1"]["late"] == 0
        and bt1["SC2"]["late"] == 100 and bt1["A2"]["late"] > 0
        and all(bt1[k]["cnt"] == 0 for k in ("SC3", "D2", "D3", "A1", "A3", "FAIL"))
        and bt1["SC1"]["first"] < bt1["ZD"]["first"] < bt1["NotE1"]["first"]
        < bt1["D1"]["first"] < bt1["SC1"]["erase"] == bt1["SC2"]["first"] < bt1["A2"]["first"]
    )

    bt2 = R["BT2"]
    bt2_ok = (
        bt2["D1"]["cnt"] == 1 and bt2["D2"]["cnt"] == 1
        and bt2["SC1"]["late"] == 0 and bt2["SC2"]["late"] == 0
        and bt2["SC3"]["late"] == 100 and bt2["A3"]["late"] > 0
        and all(bt2[k]["cnt"] == 0 for k in ("D3", "A1", "A2", "FAIL"))
        and bt2["SC1"]["first"] < bt2["D1"]["first"] < bt2["SC1"]["erase"] == bt2["SC2"]["first"]
        < bt2["D2"]["first"] < bt2["SC2"]["erase"] == bt2["SC3"]["first"] < bt2["A3"]["first"]
    )

    af = R["ALL_FAIL"]
    af_ok = (
        af["D1"]["cnt"] == 1 and af["D2"]["cnt"] == 1 and af["D3"]["cnt"] == 1
        and af["SC1"]["late"] == 0 and af["SC2"]["late"] == 0 and af["SC3"]["late"] == 0
        and af["FAIL"]["late"] == 100
        and all(af[k]["cnt"] == 0 for k in ("A1", "A2", "A3"))
        and af["SC1"]["first"] < af["D1"]["first"] < af["SC2"]["first"]
        < af["D2"]["first"] < af["SC3"]["first"] < af["D3"]["first"]
        < af["SC3"]["erase"] == af["FAIL"]["first"]
    )

    blank_ok = R["BLANK"]["total"] == 0
    resid_ok = all(R[c]["resid"] == 0 for c, _, _ in cases)
    old_ok = all(R[c]["old"] == 0 for c, _, _ in cases)
    zero_ok = zero_w0_ok and pair_free and c2p == 16 and p2c == 0

    checks = [
        ("基线校验 (nnz/链/抑制)", nnz_base_ok and ok_chain and ok_inh),
        ("新增边与 nnz=25,583,388", nnz_ok and edge_rb_ok),
        ("零原生边与链↔池边界", zero_ok),
        ("冻结权重 md5 一致", md5_ok),
        ("空白全脑 0", blank_ok),
        ("五组链外残余全 0", resid_ok),
        ("旧 P90–P96 七套(169节点)全程惰性 0", old_ok),
        ("BT0 0次回溯（优先采纳 A1）", bt0_ok),
        ("BT1 1次回溯（擦 C1 启 C2 采纳 A2）", bt1_ok),
        ("BT2 2次回溯（擦 C1→C2 启 C3 采纳 A3）", bt2_ok),
        ("ALL_FAIL 三败弃权（逐层淘汰触发 FAIL）", af_ok),
        ("犹豫时长梯度严格单调 (H0 < H1 < H2 < Hf)", grad_ok),
    ]
    all_pass = all(v for _, v in checks)
    for name, ok in checks:
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    log(f"\n  md5_1 = {md5_1}")
    log(f"  md5_2 = {md5_2}")
    log(f"\n  >>> P97 总验收：{'ALL PASS ✓（八套冻结电路共存）' if all_pass else 'FAILED ✗'} <<<")
    hr("═")
    close_log()
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
