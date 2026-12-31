"""独立神经原语运行时与声明式工作流引擎（P112 / 8c / v0.111.0，0 改边）。

核心能力
--------
1. 冻结基线只读加载与原语地址解析（PrimitiveISA，109 个符号端口 + 4 个 APL INH 节点）；
2. 声明式工作流程序模型（WorkflowProgram）及 JSON 序列化 / 反序列化；
3. 运行前静态校验器（validate_program）：符号端口、通道/动作合法性、规则名唯一性、
   after_rules 依赖存在性与 DAG 环路检测、看门狗引用与参数校验；
4. 可组合工作流路由器（WorkflowRouter）：复合 AND/NOT 守卫、优先级互斥仲裁、双模式看门狗自愈；
5. 统一仿真执行器与结构化轨迹审计报告（BrainRuntime + ExecutionTrace）。
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_BASELINE_DIR = os.path.join(ROOT, "data", "fly-data-diagloop-h2")

DRIVE = 25.0
GAIN = 0.3
WIN = 12
NOISE_HZ = 1.2
SEEDS_5 = [11, 22, 33, 44, 55]

W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_AND_SET = (0.079, 0.125, 0.050, 0.060)
W_MIX_H2 = 0.520
W_SHUNT_INH = -0.090
W_DEC = 0.145
W_F3_FALL = 0.58
W_OR = 1.6
W_NOT_Z = 3.0
W_NOT_INH = -3.2

EXPECTED_NNZ = 25583459
EXPECTED_MD5 = "d129b3ed4a3dc4be15bbf8b9888616da"

E = [
    1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
    40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527,
]
I_LIST = [
    80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
    1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350,
]
VAL_POS = {"V1": 19, "V2": 12, "V3": 7, "V4": 3}
V_NODE = {k: int(E[p]) for k, p in VAL_POS.items()}


# ────────────────────────────────────────────────────────── 基础工具与只读解析
def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_W(d: str):
    with open(os.path.join(d, "weights.npz"), "rb") as fh:
        return sparse.load_npz(fh).tocsr()


def _out_wmax(W, pre: int) -> float:
    col = W.getcol(pre).data
    return float(col.max()) if col.size else 0.0


def _is_and_weight(w: float) -> bool:
    return any(abs(w - t) < 1e-6 for t in W_AND_SET)


def cnt_win(ts: Sequence[int], lo: int, hi: int) -> int:
    return sum(1 for t in ts if lo <= t < hi)


def first_t(ts: Sequence[int]) -> Optional[int]:
    return ts[0] if ts else None


def add_write(sched: Dict[int, set], t0: int, val_key: str, sels: Sequence[int], steps: int) -> None:
    v_id = V_NODE[val_key]
    for t in range(t0, min(t0 + WIN, steps)):
        if t < 0:
            continue
        s = sched.setdefault(t, set())
        s.add(v_id)
        s.update(sels)


def find_all_9_modules_h2(W0):
    """从冻结的 h2 权重矩阵中只读解析 9 套原语电路（230 节点）与 4 个 APL INH 节点。"""
    W_csc = W0.tocsc()
    chain_set = set(E) | set(I_LIST)

    def pres_of(post: int, w_target: float) -> List[int]:
        a, b = int(W0.indptr[post]), int(W0.indptr[post + 1])
        return [int(W0.indices[k]) for k in range(a, b) if abs(float(W0.data[k]) - w_target) < 1e-6]

    def posts_of(pre: int, w_target: float) -> List[int]:
        a, b = int(W_csc.indptr[pre]), int(W_csc.indptr[pre + 1])
        return [int(W_csc.indices[k]) for k in range(a, b) if abs(float(W_csc.data[k]) - w_target) < 1e-6]

    def posts_and(pre: int) -> List[int]:
        a, b = int(W_csc.indptr[pre]), int(W_csc.indptr[pre + 1])
        return [int(W_csc.indices[k]) for k in range(a, b) if _is_and_weight(float(W_csc.data[k]))]

    def sel_of(gates: Sequence[int]) -> set:
        out = set()
        for g in gates:
            a, b = int(W0.indptr[g]), int(W0.indptr[g + 1])
            for k in range(a, b):
                p, w = int(W0.indices[k]), float(W0.data[k])
                if abs(w - 0.079) < 1e-6 and p not in chain_set:
                    out.add(p)
        return out

    def is_reset_gate(g: int) -> bool:
        a, b = int(W0.indptr[g]), int(W0.indptr[g + 1])
        return any(
            int(W0.indices[k]) in chain_set and abs(float(W0.data[k]) - 0.079) < 1e-6
            for k in range(a, b)
        )

    def is_set_or(n: int) -> bool:
        return len(pres_of(n, W_OR)) >= 2

    def collect_slot(sx: int, setx: int, grx: Sequence[int]):
        gsx = pres_of(setx, W_OR)
        sel_s = sorted(sel_of(gsx))
        sel_r = sorted(sel_of(grx))
        return [sx, setx] + sorted(gsx) + sorted(grx) + sel_s + sel_r, sel_s[0], sel_r[0]

    inh_all = []
    for pre in range(W0.shape[0]):
        a, b = int(W_csc.indptr[pre]), int(W_csc.indptr[pre + 1])
        if any(abs(float(W_csc.data[k]) - W_SHUNT_INH) < 1e-6 for k in range(a, b)):
            if pres_of(pre, W_OR):
                inh_all.append(pre)
    assert len(inh_all) == 4, f"预期 4 个 APL INH 节点，实际 {inh_all}"

    diag = np.asarray(W0.diagonal(), dtype=np.float64)
    cands = np.flatnonzero(np.abs(diag - W_SELF) < 1e-6).tolist()

    # 1. P99
    ltm_cands = []
    for s0 in cands:
        sp, rp = pres_of(s0, W_SET), pres_of(s0, W_RST)
        if len(sp) == 1 and len(rp) == 0 and len(pres_of(sp[0], W_MIX_H2)) == 1:
            ltm_cands.append((s0, sp[0]))
    LTM99, G_LTM99 = ltm_cands[0]
    REV99 = pres_of(G_LTM99, W_MIX_H2)[0]
    P1_99 = [p for p in pres_of(G_LTM99, 0.060)][0]
    G_P1_99 = pres_of(P1_99, W_SET)[0]
    STM99 = [p for p in pres_of(G_P1_99, 0.060)][0]
    T1_99 = posts_of(STM99, W_DEC)[0]
    T2_99 = posts_of(T1_99, W_DEC)[0]
    T3_99 = posts_of(T2_99, W_DEC)[0]
    stm_ns, sel_m_s, sel_m_r = collect_slot(
        STM99, pres_of(STM99, W_SET)[0],
        sorted(g for g in pres_of(STM99, W_RST) if is_reset_gate(g)),
    )
    p99 = sorted(set(stm_ns + [REV99, T1_99, T2_99, T3_99, G_P1_99, P1_99, G_LTM99, LTM99]))
    p99_map = {
        "STM": STM99, "REV": REV99, "T1": T1_99, "T2": T2_99, "T3": T3_99,
        "G_P1": G_P1_99, "P1": P1_99, "G_LTM": G_LTM99, "LTM": LTM99,
        "SelM_S": sel_m_s, "SelM_R": sel_m_r,
    }

    # 2. P97
    fail_cands = []
    for s0 in cands:
        if s0 in p99:
            continue
        sp, rp = pres_of(s0, W_SET), pres_of(s0, W_RST)
        if len(sp) == 1 and len(rp) == 0 and len(pres_of(sp[0], 0.125)) == 2:
            fail_cands.append((s0, sp[0]))
    FAIL97, D3 = fail_cands[0]
    SC3 = posts_of(D3, W_RST)[0]
    D2 = pres_of(SC3, W_SET)[0]
    SC2 = posts_of(D2, W_RST)[0]
    D1 = pres_of(SC2, W_SET)[0]
    SC1 = posts_of(D1, W_RST)[0]
    NotE1 = [p for p in pres_of(D1, 0.125) if p != SC1][0]
    NotE2 = [p for p in pres_of(D2, 0.125) if p != SC2][0]
    NotE3 = [p for p in pres_of(D3, 0.125) if p != SC3][0]
    ZD97 = pres_of(NotE1, W_NOT_Z)[0]
    SE1, SE2, SE3 = pres_of(NotE1, W_NOT_INH)[0], pres_of(NotE2, W_NOT_INH)[0], pres_of(NotE3, W_NOT_INH)[0]
    A1 = sorted(set(posts_of(SC1, 0.125)) & set(posts_of(SE1, 0.125)))[0]
    A2 = sorted(set(posts_of(SC2, 0.125)) & set(posts_of(SE2, 0.125)))[0]
    A3 = sorted(set(posts_of(SC3, 0.125)) & set(posts_of(SE3, 0.125)))[0]
    p97_map = {
        "SC1": SC1, "SC2": SC2, "SC3": SC3,
        "SE1": SE1, "SE2": SE2, "SE3": SE3,
        "ZD": ZD97, "NotE1": NotE1, "NotE2": NotE2, "NotE3": NotE3,
        "D1": D1, "D2": D2, "D3": D3,
        "A1": A1, "A2": A2, "A3": A3, "FAIL": FAIL97,
    }
    p97 = [SC2, SC3, ZD97, NotE1, NotE2, NotE3, D1, D2, D3, A1, A2, A3, FAIL97]
    for nm, sx in (("C1", SC1), ("E1", SE1), ("E2", SE2), ("E3", SE3)):
        setx = [p for p in pres_of(sx, W_SET) if is_set_or(p)][0]
        ns, sel_s, sel_r = collect_slot(sx, setx, sorted(g for g in pres_of(sx, W_RST) if is_reset_gate(g)))
        p97 += ns
        p97_map[f"Sel{nm}_S"] = sel_s
        p97_map[f"Sel{nm}_R"] = sel_r

    # 3. P95 & P96
    sur_w_cands = []
    for s0 in cands:
        if s0 in p99 or s0 == ZD97:
            continue
        sp, rp = pres_of(s0, W_SET), pres_of(s0, W_RST)
        if len(sp) == 1 and len(rp) == 0 and len(pres_of(sp[0], W_OR)) == 2:
            sur_w_cands.append((s0, sp[0]))
    p95, p96, p95_map, p96_map = None, None, None, None
    for W_n, SUR_n in sur_w_cands:
        xs = sorted(pres_of(SUR_n, W_OR))
        has_fb = any(posts_of(x, W_SET) or posts_of(x, W_RST) for x in xs)
        s_set, not_set, zd_set = set(), set(), set()
        for xn in xs:
            for p in pres_of(xn, 0.079):
                zds, inhs = pres_of(p, W_NOT_Z), pres_of(p, W_NOT_INH)
                if len(zds) == 1 and len(inhs) == 1:
                    not_set.add(p)
                    zd_set.add(zds[0])
                    s_set.add(inhs[0])
                else:
                    s_set.add(p)
        zd_n = sorted(zd_set)[0]
        ns = [zd_n] + sorted(not_set) + xs + [SUR_n, W_n]
        slot_sels = {}
        for sx in sorted(s_set):
            setx = [p for p in pres_of(sx, W_SET) if is_set_or(p)][0]
            grx = sorted(g for g in pres_of(sx, W_RST) if is_reset_gate(g))
            s_ns, sel_s, sel_r = collect_slot(sx, setx, grx)
            ns += s_ns
            slot_sels[sx] = (sel_s, sel_r)
        if has_fb:
            p96 = ns
            X1 = [x for x in xs if posts_of(x, W_RST)][0]
            X2 = [x for x in xs if posts_of(x, W_SET)][0]
            SP = posts_of(X1, W_RST)[0]
            SA = [s for s in s_set if s != SP][0]
            p96_map = {
                "SP": SP, "SA": SA, "ZD": zd_n, "X1": X1, "X2": X2, "SUR": SUR_n, "W": W_n,
                "SelP_S": slot_sels[SP][0], "SelP_R": slot_sels[SP][1],
                "SelA_S": slot_sels[SA][0], "SelA_R": slot_sels[SA][1],
            }
        else:
            p95 = ns
            s_sorted = sorted(s_set)
            S1_95, S2_95 = s_sorted[0], s_sorted[1]
            p95_map = {
                "S1": S1_95, "S2": S2_95, "ZD": zd_n, "SUR": SUR_n, "W": W_n,
                "Sel1_S": slot_sels[S1_95][0], "Sel1_R": slot_sels[S1_95][1],
                "Sel2_S": slot_sels[S2_95][0], "Sel2_R": slot_sels[S2_95][1],
            }

    # 4. P90–P94
    used = set(p99) | set(p97) | set(p95) | set(p96)
    p90_slots, dual_tri, p94_sx = [], [], []
    for s0 in cands:
        if s0 in used:
            continue
        sp_or = [p for p in pres_of(s0, W_SET) if is_set_or(p)]
        rp_loc = [p for p in pres_of(s0, W_RST) if p not in used]
        if len(sp_or) != 1:
            continue
        if len(rp_loc) == 1:
            p90_slots.append((s0, sp_or[0], rp_loc[0]))
        elif len(rp_loc) == 2:
            dual_tri.append((s0, sp_or[0], sorted(rp_loc)))
        elif len(rp_loc) == 3:
            p94_sx.append((s0, sp_or[0], sorted(rp_loc)))

    S0, Set0, Rst0 = p90_slots[0]
    gS0, gR0 = pres_of(Set0, W_OR), pres_of(Rst0, W_OR)
    sel_s0, sel_r0 = sorted(sel_of(gS0))[0], sorted(sel_of(gR0))[0]
    p90 = [S0, Set0, Rst0] + sorted(gS0) + sorted(gR0) + [sel_s0, sel_r0]
    p90_map = {"S0": S0, "Sel0_S": sel_s0, "Sel0_R": sel_r0}

    SX94, SetX94, rstX_all = p94_sx[0]
    gRX94 = sorted(g for g in rstX_all if is_reset_gate(g))
    D94 = [g for g in rstX_all if not is_reset_gate(g)][0]
    NotE94 = [p for p in pres_of(D94, 0.079) if p != SX94][0]
    ZD94, SE94 = pres_of(NotE94, W_NOT_Z)[0], pres_of(NotE94, W_NOT_INH)[0]
    A94 = sorted(set(posts_of(SX94, 0.079)) & set(posts_of(SE94, 0.079)))[0]

    slot_info = {sx: (setx, grx) for sx, setx, grx in dual_tri}
    slot_info[SX94] = (SetX94, gRX94)
    rem_ids = [sx for sx, _, _ in dual_tri if sx != SE94]
    and_posts = defaultdict(list)
    for sx in rem_ids:
        for p in posts_and(sx):
            if p not in used:
                and_posts[p].append(sx)
    pair_ands = {p: sorted(pres) for p, pres in and_posts.items() if len(pres) == 2}
    cnt_p = defaultdict(int)
    for p, pres in pair_ands.items():
        for sx in pres:
            cnt_p[sx] += 1
    pair2 = sorted(sx for sx in rem_ids if cnt_p[sx] == 1)
    tri = sorted(sx for sx in rem_ids if cnt_p[sx] == 2)
    two_g = [(sorted(pres), p) for p, pres in pair_ands.items() if set(pres) <= set(pair2)]
    two_g.sort(key=lambda g: (min(round(_out_wmax(W0, s), 6) for s in g[0]), min(g[0])))
    p91_s, Z91 = two_g[0]
    p94_pair, A2_94 = two_g[1]

    p91_sels = {}
    p91 = [Z91]
    for sx in p91_s:
        ns, ss, sr = collect_slot(sx, *slot_info[sx])
        p91 += ns
        p91_sels[sx] = (ss, sr)
    p91_map = {
        "SA": p91_s[0], "SB": p91_s[1], "Z": Z91,
        "SelA_S": p91_sels[p91_s[0]][0], "SelA_R": p91_sels[p91_s[0]][1],
        "SelB_S": p91_sels[p91_s[1]][0], "SelB_R": p91_sels[p91_s[1]][1],
    }

    p94_sels = {}
    p94 = [ZD94, NotE94, D94, A94, A2_94]
    for sx in ([SX94, SE94] + p94_pair):
        ns, ss, sr = collect_slot(sx, *slot_info[sx])
        p94 += ns
        p94_sels[sx] = (ss, sr)
    SY94, SE2_94 = p94_pair[0], p94_pair[1]
    if abs(float(W0[p94_pair[1], D3]) - W_SET) < 1e-6:
        SY94, SE2_94 = p94_pair[1], p94_pair[0]
    p94_map = {
        "SX": SX94, "SE": SE94, "SY": SY94, "SE2": SE2_94,
        "ZD": ZD94, "NotE": NotE94, "D": D94, "A": A94, "A2": A2_94,
        "SelX_S": p94_sels[SX94][0], "SelX_R": p94_sels[SX94][1],
        "SelE_S": p94_sels[SE94][0], "SelE_R": p94_sels[SE94][1],
        "SelY_S": p94_sels[SY94][0], "SelY_R": p94_sels[SY94][1],
        "SelE2_S": p94_sels[SE2_94][0], "SelE2_R": p94_sels[SE2_94][1],
    }

    adj = defaultdict(set)
    for p, pres in pair_ands.items():
        if set(pres) <= set(tri):
            adj[pres[0]].add(pres[1])
            adj[pres[1]].add(pres[0])
    seen, comps = set(), []
    for s in tri:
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

    def build_tri(s_ids: Sequence[int]):
        ns = []
        sels = {}
        for sx in s_ids:
            s_ns, ss, sr = collect_slot(sx, *slot_info[sx])
            ns += s_ns
            sels[sx] = (ss, sr)
        f_ns = sorted(p for p, pres in pair_ands.items() if set(pres) < set(s_ids))
        fall_n = [
            p for fn in f_ns for p in posts_of(fn, W_F3_FALL)
            if any(sx in s_ids for sx in and_posts.get(p, []))
        ][0]
        F3_n = [p for p in pres_of(fall_n, W_F3_FALL) if p in f_ns][0]
        SC_n = [sx for sx in pres_of(fall_n, 0.050) if sx in s_ids][0]
        ab = sorted(sx for sx in s_ids if sx != SC_n)
        SA_n, SB_n = ab[0], ab[1]
        F1_n = [fn for fn in f_ns if set(pair_ands[fn]) == {SB_n, SC_n}][0]
        F2_n = [fn for fn in f_ns if set(pair_ands[fn]) == {SA_n, SC_n}][0]
        tmap = {
            "SA": SA_n, "SB": SB_n, "SC": SC_n,
            "F1": F1_n, "F2": F2_n, "F3": F3_n, "Fall": fall_n,
            "SelA_S": sels[SA_n][0], "SelA_R": sels[SA_n][1],
            "SelB_S": sels[SB_n][0], "SelB_R": sels[SB_n][1],
            "SelC_S": sels[SC_n][0], "SelC_R": sels[SC_n][1],
        }
        return ns + f_ns + [fall_n], tmap

    p92, p92_map = build_tri(comps[0])
    p93, p93_map = build_tri(comps[1])
    groups = {
        "P90": set(p90), "P91": set(p91), "P92": set(p92), "P93": set(p93),
        "P94": set(p94), "P95": set(p95), "P96": set(p96), "P97": set(p97), "P99": set(p99),
    }
    maps = {
        "P90": p90_map, "P91": p91_map, "P92": p92_map, "P93": p93_map,
        "P94": p94_map, "P95": p95_map, "P96": p96_map, "P97": p97_map, "P99": p99_map,
    }
    all_9 = sorted(set().union(*groups.values()))
    assert len(all_9) == 230, f"九套 fabric 节点总数 {len(all_9)} ≠ 230"

    inh_map = {}
    for inh in inh_all:
        tgts = set(posts_of(inh, W_SHUNT_INH))
        for k in ("P92", "P93", "P94", "P97"):
            if tgts <= groups[k]:
                inh_map[k] = inh
                break
    assert set(inh_map.keys()) == {"P92", "P93", "P94", "P97"}, f"INH 映射不全: {inh_map}"
    return groups, maps, inh_map


# ────────────────────────────────────────────────────────── 神经原语 ISA
class PrimitiveISA:
    """将 9 套冻结认知电路封装为标准化符号端口表（109 端口 + 9 模块 + 4 APL INH）。"""

    def __init__(
        self,
        maps: Dict[str, Dict[str, int]],
        groups: Optional[Dict[str, set]] = None,
        inh_map: Optional[Dict[str, int]] = None,
    ):
        self.maps = maps
        self.groups = groups or {}
        self.inh_map = inh_map or {}
        self.sym_to_id: Dict[str, int] = {}
        self.id_to_syms: Dict[int, List[str]] = defaultdict(list)
        for mod, m in maps.items():
            for k, nid in m.items():
                sym = f"{mod}.{k}"
                self.sym_to_id[sym] = int(nid)
                self.id_to_syms[int(nid)].append(sym)

    def has(self, sym: str) -> bool:
        return sym in self.sym_to_id

    def node(self, sym: str) -> int:
        return self.sym_to_id[sym]

    def nodes(self, syms: Sequence[str]) -> List[int]:
        return [self.sym_to_id[s] for s in syms]

    def symbols(self) -> List[str]:
        return sorted(self.sym_to_id.keys())

    def modules(self) -> List[str]:
        return sorted(self.maps.keys())

    def module_nodes(self, mod: str) -> set:
        return set(self.groups[mod])

    def idle_node_set(self, modules: Sequence[str]) -> set:
        out: set = set()
        for mod in modules:
            out.update(self.groups[mod])
        return out

    def port_summary(self) -> Dict[str, int]:
        return {mod: len(m) for mod, m in sorted(self.maps.items())}


# ────────────────────────────────────────────────────────── 声明式程序数据模型
@dataclass(frozen=True)
class Cond:
    """原语放电条件：在最近 window 拍内至少放电 min_spikes 次；可选施密特双阈值迟滞与不应期保持。"""
    sym: str
    min_spikes: int = 2
    window: int = 20
    hyst_off: Optional[int] = None
    refrac_cd: int = 0

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "sym": self.sym,
            "min_spikes": int(self.min_spikes),
            "window": int(self.window),
        }
        if self.hyst_off is not None:
            out["hyst_off"] = int(self.hyst_off)
        if int(self.refrac_cd) > 0:
            out["refrac_cd"] = int(self.refrac_cd)
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Cond":
        hyst_raw = d.get("hyst_off", None)
        return cls(
            sym=str(d["sym"]),
            min_spikes=int(d.get("min_spikes", 2)),
            window=int(d.get("window", 20)),
            hyst_off=int(hyst_raw) if hyst_raw is not None else None,
            refrac_cd=int(d.get("refrac_cd", 0)),
        )


@dataclass(frozen=True)
class Action:
    """原语指令：向一个或多个选择器发送写/擦脉冲窗，或向目标节点发送单拍脉冲。"""
    kind: str                       # "write" 或 "pulse"
    targets: Tuple[str, ...]
    val_key: str = "V2"
    delay: int = 1

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "kind": self.kind,
            "targets": list(self.targets),
            "delay": int(self.delay),
        }
        if self.kind == "write":
            out["val_key"] = self.val_key
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Action":
        return cls(
            kind=str(d["kind"]),
            targets=tuple(str(x) for x in d.get("targets", ())),
            val_key=str(d.get("val_key", "V2")),
            delay=int(d.get("delay", 1)),
        )


@dataclass(frozen=True)
class StimulusOp:
    """外部初始刺激指令（编译为 base_sched）。"""
    kind: str                       # "write" 或 "pulse"
    t0: int
    targets: Tuple[str, ...]
    val_key: str = "V1"

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "kind": self.kind,
            "t0": int(self.t0),
            "targets": list(self.targets),
        }
        if self.kind == "write":
            out["val_key"] = self.val_key
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StimulusOp":
        return cls(
            kind=str(d["kind"]),
            t0=int(d["t0"]),
            targets=tuple(str(x) for x in d.get("targets", ())),
            val_key=str(d.get("val_key", "V1")),
        )


@dataclass
class CompoundRule:
    """支持复合 AND/NOT 守卫、前置依赖、优先级与互斥组的可组合路由规则。"""
    name: str
    all_of: Tuple[Cond, ...]
    actions: Tuple[Action, ...]
    forbid_any: Tuple[Cond, ...] = ()
    after_rules: Tuple[str, ...] = ()
    priority: int = 0
    mutex_group: Optional[str] = None
    mutex_cooldown: int = 30
    max_fires: int = 1
    cooldown: int = 25
    min_t: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "all_of": [c.to_dict() for c in self.all_of],
            "forbid_any": [c.to_dict() for c in self.forbid_any],
            "after_rules": list(self.after_rules),
            "actions": [a.to_dict() for a in self.actions],
            "priority": int(self.priority),
            "mutex_group": self.mutex_group,
            "mutex_cooldown": int(self.mutex_cooldown),
            "max_fires": int(self.max_fires),
            "cooldown": int(self.cooldown),
            "min_t": int(self.min_t),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CompoundRule":
        return cls(
            name=str(d["name"]),
            all_of=tuple(Cond.from_dict(c) for c in d.get("all_of", ())),
            forbid_any=tuple(Cond.from_dict(c) for c in d.get("forbid_any", ())),
            after_rules=tuple(str(x) for x in d.get("after_rules", ())),
            actions=tuple(Action.from_dict(a) for a in d.get("actions", ())),
            priority=int(d.get("priority", 0)),
            mutex_group=d.get("mutex_group", None),
            mutex_cooldown=int(d.get("mutex_cooldown", 30)),
            max_fires=int(d.get("max_fires", 1)),
            cooldown=int(d.get("cooldown", 25)),
            min_t=int(d.get("min_t", 0)),
        )


@dataclass
class WatchdogRule:
    """超时自愈看门狗：监听 watch_rule 触发后的预期状态，未达标时自动兜底重试。"""
    name: str
    watch_rule: str
    timeout: int
    expect_sym: str
    actions: Tuple[Action, ...]
    mode: str = "event"             # "event" 或 "keepalive"
    expect_min_spikes: int = 1
    expect_window: int = 45
    forbid_any: Tuple[Cond, ...] = ()
    max_retries: int = 1
    cooldown: int = 45

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "watch_rule": self.watch_rule,
            "timeout": int(self.timeout),
            "expect_sym": self.expect_sym,
            "mode": self.mode,
            "expect_min_spikes": int(self.expect_min_spikes),
            "expect_window": int(self.expect_window),
            "forbid_any": [c.to_dict() for c in self.forbid_any],
            "actions": [a.to_dict() for a in self.actions],
            "max_retries": int(self.max_retries),
            "cooldown": int(self.cooldown),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WatchdogRule":
        return cls(
            name=str(d["name"]),
            watch_rule=str(d["watch_rule"]),
            timeout=int(d["timeout"]),
            expect_sym=str(d["expect_sym"]),
            mode=str(d.get("mode", "event")),
            expect_min_spikes=int(d.get("expect_min_spikes", 1)),
            expect_window=int(d.get("expect_window", 45)),
            forbid_any=tuple(Cond.from_dict(c) for c in d.get("forbid_any", ())),
            actions=tuple(Action.from_dict(a) for a in d.get("actions", ())),
            max_retries=int(d.get("max_retries", 1)),
            cooldown=int(d.get("cooldown", 45)),
        )


@dataclass
class WorkflowProgram:
    """完整的声明式神经工作流程序（可直接从 JSON 加载与静态校验）。"""
    name: str
    steps: int
    stimuli: Tuple[StimulusOp, ...] = ()
    rules: Tuple[CompoundRule, ...] = ()
    watchdogs: Tuple[WatchdogRule, ...] = ()
    version: str = "1.0"
    description: str = ""
    idle_modules: Tuple[str, ...] = ()
    watch_symbols: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "fly-reasoning.workflow/v1",
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "steps": int(self.steps),
            "idle_modules": list(self.idle_modules),
            "watch_symbols": list(self.watch_symbols),
            "metadata": dict(self.metadata),
            "stimuli": [s.to_dict() for s in self.stimuli],
            "rules": [r.to_dict() for r in self.rules],
            "watchdogs": [w.to_dict() for w in self.watchdogs],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WorkflowProgram":
        return cls(
            name=str(d["name"]),
            steps=int(d["steps"]),
            version=str(d.get("version", "1.0")),
            description=str(d.get("description", "")),
            idle_modules=tuple(str(m) for m in d.get("idle_modules", ())),
            watch_symbols=tuple(str(s) for s in d.get("watch_symbols", ())),
            metadata=dict(d.get("metadata", {})),
            stimuli=tuple(StimulusOp.from_dict(s) for s in d.get("stimuli", ())),
            rules=tuple(CompoundRule.from_dict(r) for r in d.get("rules", ())),
            watchdogs=tuple(WatchdogRule.from_dict(w) for w in d.get("watchdogs", ())),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "WorkflowProgram":
        return cls.from_dict(json.loads(text))


def save_program(program: WorkflowProgram, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(program.to_json(indent=2) + "\n")


def load_program(path: str) -> WorkflowProgram:
    with open(path, "r", encoding="utf-8") as fh:
        return WorkflowProgram.from_json(fh.read())


# ────────────────────────────────────────────────────────── 静态端口与依赖校验器
@dataclass(frozen=True)
class ValidationIssue:
    severity: str       # "error" 或 "warning"
    code: str
    path: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "path": self.path,
            "message": self.message,
        }


@dataclass
class ValidationReport:
    program_name: str
    issues: List[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> List[ValidationIssue]:
        return [x for x in self.issues if x.severity == "error"]

    @property
    def warnings(self) -> List[ValidationIssue]:
        return [x for x in self.issues if x.severity == "warning"]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "program_name": self.program_name,
            "ok": self.ok,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "issues": [x.to_dict() for x in self.issues],
        }


class ProgramValidationError(ValueError):
    def __init__(self, report: ValidationReport):
        self.report = report
        summary = "; ".join(f"[{e.code}] {e.path}: {e.message}" for e in report.errors)
        super().__init__(f"Program '{report.program_name}' validation failed: {summary}")


def validate_program(
    program: WorkflowProgram,
    isa: PrimitiveISA,
    strict: bool = False,
) -> ValidationReport:
    """运行前静态检查：符号端口、通道/动作、规则依赖、DAG 环路与看门狗引用。"""
    issues: List[ValidationIssue] = []

    def err(code: str, path: str, msg: str):
        issues.append(ValidationIssue("error", code, path, msg))

    def warn(code: str, path: str, msg: str):
        issues.append(ValidationIssue("warning", code, path, msg))

    def check_sym(sym: str, path: str):
        if not isa.has(sym):
            err("UNKNOWN_SYMBOL", path, f"符号端口 '{sym}' 不存在于 PrimitiveISA")

    def check_cond(c: Cond, path: str):
        check_sym(c.sym, f"{path}.sym")
        if c.min_spikes < 1:
            err("INVALID_PARAM", f"{path}.min_spikes", f"min_spikes={c.min_spikes} 必须 >= 1")
        if c.window < 1:
            err("INVALID_PARAM", f"{path}.window", f"window={c.window} 必须 >= 1")
        if c.hyst_off is not None and (c.hyst_off < 0 or c.hyst_off > c.min_spikes):
            err(
                "INVALID_PARAM",
                f"{path}.hyst_off",
                f"hyst_off={c.hyst_off} 必须满足 0 <= hyst_off <= min_spikes ({c.min_spikes})",
            )
        if c.refrac_cd < 0:
            err("INVALID_PARAM", f"{path}.refrac_cd", f"refrac_cd={c.refrac_cd} 不能为负")

    def check_action(a: Action, path: str):
        if a.kind not in ("write", "pulse"):
            err("INVALID_ACTION_KIND", f"{path}.kind", f"非法动作类型 '{a.kind}'，仅支持 write / pulse")
        if not a.targets:
            err("EMPTY_TARGETS", f"{path}.targets", "targets 不能为空")
        for i, sym in enumerate(a.targets):
            check_sym(sym, f"{path}.targets[{i}]")
            if a.kind == "write" and isa.has(sym):
                port = sym.split(".", 1)[-1]
                if not port.startswith("Sel"):
                    warn("NON_SELECTOR_WRITE", f"{path}.targets[{i}]", f"write 动作指向非选择器端口 '{sym}'")
        if a.kind == "write" and a.val_key not in V_NODE:
            err("INVALID_VAL_KEY", f"{path}.val_key", f"非法通道 '{a.val_key}'，合法值: {sorted(V_NODE)}")
        if a.delay < 0:
            err("INVALID_PARAM", f"{path}.delay", f"delay={a.delay} 不能为负数")

    # 1. 全局参数
    if program.steps <= 0:
        err("INVALID_STEPS", "steps", f"steps={program.steps} 必须 > 0")
    for mod in program.idle_modules:
        if mod not in isa.groups:
            err("UNKNOWN_MODULE", "idle_modules", f"模块 '{mod}' 不存在于 ISA")
    for sym in program.watch_symbols:
        check_sym(sym, "watch_symbols")

    # 2. 初始刺激
    for i, st in enumerate(program.stimuli):
        p = f"stimuli[{i}]"
        if st.kind not in ("write", "pulse"):
            err("INVALID_STIM_KIND", f"{p}.kind", f"非法刺激类型 '{st.kind}'")
        if st.t0 < 0 or (program.steps > 0 and st.t0 >= program.steps):
            err("STIM_OUT_OF_RANGE", f"{p}.t0", f"t0={st.t0} 超出 [0, {program.steps})")
        if not st.targets:
            err("EMPTY_TARGETS", f"{p}.targets", "stimuli targets 不能为空")
        for j, sym in enumerate(st.targets):
            check_sym(sym, f"{p}.targets[{j}]")
        if st.kind == "write" and st.val_key not in V_NODE:
            err("INVALID_VAL_KEY", f"{p}.val_key", f"非法通道 '{st.val_key}'")

    # 3. 规则检查
    rule_names: set = set()
    rule_deps: Dict[str, Tuple[str, ...]] = {}
    for i, r in enumerate(program.rules):
        p = f"rules[{i}]({r.name})"
        if not r.name:
            err("EMPTY_NAME", p, "规则名不能为空")
        elif r.name in rule_names:
            err("DUPLICATE_RULE", p, f"规则名 '{r.name}' 重复")
        rule_names.add(r.name)
        rule_deps[r.name] = r.after_rules

        if not r.all_of:
            err("EMPTY_ALL_OF", f"{p}.all_of", "all_of 守卫不能为空")
        for j, c in enumerate(r.all_of):
            check_cond(c, f"{p}.all_of[{j}]")
        for j, c in enumerate(r.forbid_any):
            check_cond(c, f"{p}.forbid_any[{j}]")
        if not r.actions:
            err("EMPTY_ACTIONS", f"{p}.actions", "actions 不能为空")
        for j, a in enumerate(r.actions):
            check_action(a, f"{p}.actions[{j}]")
        if r.max_fires < 1:
            err("INVALID_PARAM", f"{p}.max_fires", f"max_fires={r.max_fires} 必须 >= 1")
        if r.cooldown < 0:
            err("INVALID_PARAM", f"{p}.cooldown", f"cooldown={r.cooldown} 不能为负")
        if r.min_t < 0:
            err("INVALID_PARAM", f"{p}.min_t", f"min_t={r.min_t} 不能为负")
        if r.mutex_cooldown < 0:
            err("INVALID_PARAM", f"{p}.mutex_cooldown", f"mutex_cooldown={r.mutex_cooldown} 不能为负")

    # 4. after_rules 引用与 DAG 环路检测
    for r in program.rules:
        for dep in r.after_rules:
            if dep not in rule_names:
                err("MISSING_AFTER_RULE", f"rules({r.name}).after_rules", f"前置规则 '{dep}' 未定义")

    color: Dict[str, int] = {nm: 0 for nm in rule_names}   # 0=未访问, 1=栈中, 2=已完成
    stack: List[str] = []

    def dfs(u: str):
        color[u] = 1
        stack.append(u)
        for v in rule_deps.get(u, ()):
            if v not in color:
                continue
            if color[v] == 1:
                idx = stack.index(v)
                cyc = " -> ".join(stack[idx:] + [v])
                err("DEPENDENCY_CYCLE", f"rules({u}).after_rules", f"检测到前置规则依赖环路: {cyc}")
            elif color[v] == 0:
                dfs(v)
        stack.pop()
        color[u] = 2

    for nm in sorted(rule_names):
        if color[nm] == 0:
            dfs(nm)

    # 5. 看门狗检查
    wd_names: set = set()
    for i, wd in enumerate(program.watchdogs):
        p = f"watchdogs[{i}]({wd.name})"
        if not wd.name:
            err("EMPTY_NAME", p, "看门狗名不能为空")
        elif wd.name in wd_names:
            err("DUPLICATE_WATCHDOG", p, f"看门狗名 '{wd.name}' 重复")
        wd_names.add(wd.name)

        if wd.watch_rule not in rule_names:
            err("MISSING_WATCH_RULE", f"{p}.watch_rule", f"监听规则 '{wd.watch_rule}' 未定义")
        check_sym(wd.expect_sym, f"{p}.expect_sym")
        if wd.mode not in ("event", "keepalive"):
            err("INVALID_WD_MODE", f"{p}.mode", f"非法看门狗模式 '{wd.mode}'，仅支持 event / keepalive")
        if wd.timeout < 0:
            err("INVALID_PARAM", f"{p}.timeout", f"timeout={wd.timeout} 不能为负")
        if wd.expect_min_spikes < 1:
            err("INVALID_PARAM", f"{p}.expect_min_spikes", f"expect_min_spikes={wd.expect_min_spikes} 必须 >= 1")
        if wd.expect_window < 1:
            err("INVALID_PARAM", f"{p}.expect_window", f"expect_window={wd.expect_window} 必须 >= 1")
        if wd.max_retries < 0:
            err("INVALID_PARAM", f"{p}.max_retries", f"max_retries={wd.max_retries} 不能为负")
        if wd.cooldown < 0:
            err("INVALID_PARAM", f"{p}.cooldown", f"cooldown={wd.cooldown} 不能为负")
        for j, c in enumerate(wd.forbid_any):
            check_cond(c, f"{p}.forbid_any[{j}]")
        if not wd.actions:
            err("EMPTY_ACTIONS", f"{p}.actions", "看门狗 actions 不能为空")
        for j, a in enumerate(wd.actions):
            check_action(a, f"{p}.actions[{j}]")

    report = ValidationReport(program_name=program.name, issues=issues)
    if strict and not report.ok:
        raise ProgramValidationError(report)
    return report


# ────────────────────────────────────────────────────────── 工作流路由器
class WorkflowRouter:
    """外围可组合工作流路由器：支持复合逻辑守卫、优先级互斥仲裁与超时自愈重试（0 改边）。"""

    def __init__(
        self,
        isa: PrimitiveISA,
        rules: Sequence[CompoundRule],
        watchdogs: Sequence[WatchdogRule] = (),
    ):
        self.isa = isa
        self.rules = sorted(list(rules), key=lambda r: -r.priority)
        self.watchdogs = list(watchdogs)
        self.watch_ids = set()
        self.schmitt_keys: List[Tuple[int, int, int, int, int]] = []
        seen_sk = set()
        def _reg_cond(c: Cond) -> None:
            nid = isa.node(c.sym)
            self.watch_ids.add(nid)
            if c.hyst_off is not None or c.refrac_cd > 0:
                hoff = c.hyst_off if c.hyst_off is not None else c.min_spikes
                sk = (nid, int(c.min_spikes), int(c.window), int(hoff), int(c.refrac_cd))
                if sk not in seen_sk:
                    seen_sk.add(sk)
                    self.schmitt_keys.append(sk)

        for r in self.rules:
            for c in r.all_of:
                _reg_cond(c)
            for c in r.forbid_any:
                _reg_cond(c)
        for wd in self.watchdogs:
            self.watch_ids.add(isa.node(wd.expect_sym))
            for c in wd.forbid_any:
                _reg_cond(c)
        self.reset()

    def reset(self) -> None:
        self.spike_hist: Dict[int, List[int]] = defaultdict(list)
        self.schmitt_active: Dict[Tuple[int, int, int, int, int], bool] = {sk: False for sk in self.schmitt_keys}
        self.schmitt_hold_until: Dict[Tuple[int, int, int, int, int], int] = {sk: -10**9 for sk in self.schmitt_keys}
        self.fire_counts: Dict[str, int] = {r.name: 0 for r in self.rules}
        self.last_fire_t: Dict[str, int] = {r.name: -10**9 for r in self.rules}
        self.first_fire_t: Dict[str, Optional[int]] = {r.name: None for r in self.rules}
        self.mutex_last_t: Dict[str, int] = defaultdict(lambda: -10**9)
        self.wd_counts: Dict[str, int] = {wd.name: 0 for wd in self.watchdogs}
        self.wd_last_t: Dict[str, int] = {wd.name: -10**9 for wd in self.watchdogs}
        self.fire_log: List[Tuple[int, str]] = []
        self.retry_log: List[Tuple[int, str]] = []
        self.blocked_mutex: List[Tuple[int, str, str]] = []
        self.rule_events: List[Dict[str, Any]] = []
        self.watchdog_events: List[Dict[str, Any]] = []

    def _cnt_recent(self, nid: int, t: int, win: int) -> int:
        ts = self.spike_hist.get(nid)
        if not ts:
            return 0
        lo = t - win + 1
        c = 0
        for x in reversed(ts):
            if x >= lo:
                c += 1
            else:
                break
        return c

    def _cnt_since(self, nid: int, t_start: int) -> int:
        ts = self.spike_hist.get(nid)
        if not ts:
            return 0
        c = 0
        for x in reversed(ts):
            if x >= t_start:
                c += 1
            else:
                break
        return c

    def _dispatch(self, t: int, actions: Sequence[Action], dyn_sched: Dict[int, set], steps: int) -> None:
        for act in actions:
            t0 = t + act.delay
            t_ids = self.isa.nodes(act.targets)
            if act.kind == "write":
                v_id = V_NODE[act.val_key]
                for tt in range(t0, min(t0 + WIN, steps)):
                    if tt < 0:
                        continue
                    s = dyn_sched.setdefault(tt, set())
                    s.add(v_id)
                    s.update(t_ids)
            elif act.kind == "pulse":
                if 0 <= t0 < steps:
                    dyn_sched.setdefault(t0, set()).update(t_ids)

    def _update_schmitt(self, t: int) -> None:
        for sk in self.schmitt_keys:
            nid, min_sp, win, hoff, rcd = sk
            cnt = self._cnt_recent(nid, t, win)
            if not self.schmitt_active[sk]:
                if cnt >= min_sp:
                    self.schmitt_active[sk] = True
                    self.schmitt_hold_until[sk] = -10**9
            else:
                if cnt < hoff:
                    self.schmitt_active[sk] = False
                    if rcd > 0:
                        self.schmitt_hold_until[sk] = t + rcd

    def _eval_cond(self, c: Cond, t: int) -> bool:
        nid = self.isa.node(c.sym)
        if c.hyst_off is None and c.refrac_cd == 0:
            return self._cnt_recent(nid, t, c.window) >= c.min_spikes
        hoff = c.hyst_off if c.hyst_off is not None else c.min_spikes
        sk = (nid, int(c.min_spikes), int(c.window), int(hoff), int(c.refrac_cd))
        return self.schmitt_active[sk] or (c.refrac_cd > 0 and t <= self.schmitt_hold_until[sk])

    def _forbid_hit(self, forbids: Sequence[Cond], t: int) -> bool:
        for fc in forbids:
            if self._eval_cond(fc, t):
                return True
        return False

    def on_step(self, t: int, fired_ids: np.ndarray, dyn_sched: Dict[int, set], steps: int) -> None:
        for n in fired_ids:
            ni = int(n)
            if ni in self.watch_ids:
                self.spike_hist[ni].append(t)

        if self.schmitt_keys:
            self._update_schmitt(t)

        # 1. 复合规则按优先级降序求值
        for r in self.rules:
            if t < r.min_t:
                continue
            if self.fire_counts[r.name] >= r.max_fires:
                continue
            if t - self.last_fire_t[r.name] < r.cooldown:
                continue
            if any(self.fire_counts.get(dep, 0) == 0 for dep in r.after_rules):
                continue
            if not all(self._eval_cond(c, t) for c in r.all_of):
                continue
            if self._forbid_hit(r.forbid_any, t):
                continue
            if r.mutex_group is not None and (t - self.mutex_last_t[r.mutex_group] < r.mutex_cooldown):
                self.blocked_mutex.append((t, r.name, r.mutex_group))
                continue

            self.fire_counts[r.name] += 1
            self.last_fire_t[r.name] = t
            if self.first_fire_t[r.name] is None:
                self.first_fire_t[r.name] = t
            if r.mutex_group is not None:
                self.mutex_last_t[r.mutex_group] = t
            self.fire_log.append((t, r.name))
            self.rule_events.append({
                "t": t,
                "rule": r.name,
                "priority": r.priority,
                "mutex_group": r.mutex_group,
                "fire_index": self.fire_counts[r.name],
                "actions": [a.to_dict() for a in r.actions],
            })
            self._dispatch(t, r.actions, dyn_sched, steps)

        # 2. 超时看门狗巡检与兜底重试
        for wd in self.watchdogs:
            if self.wd_counts[wd.name] >= wd.max_retries:
                continue
            t_watch = self.first_fire_t.get(wd.watch_rule)
            if t_watch is None or t < t_watch + wd.timeout:
                continue
            if t - self.wd_last_t[wd.name] < wd.cooldown:
                continue
            if self._forbid_hit(wd.forbid_any, t):
                continue

            exp_id = self.isa.node(wd.expect_sym)
            if wd.mode == "event":
                ok_now = self._cnt_since(exp_id, t_watch) >= wd.expect_min_spikes
            elif wd.mode == "keepalive":
                ok_now = self._cnt_recent(exp_id, t, wd.expect_window) >= wd.expect_min_spikes
            else:
                raise ValueError(wd.mode)

            if not ok_now:
                self.wd_counts[wd.name] += 1
                self.wd_last_t[wd.name] = t
                self.fire_log.append((t, f"WD:{wd.name}"))
                self.retry_log.append((t, wd.name))
                self.watchdog_events.append({
                    "t": t,
                    "watchdog": wd.name,
                    "watch_rule": wd.watch_rule,
                    "expect_sym": wd.expect_sym,
                    "mode": wd.mode,
                    "retry_index": self.wd_counts[wd.name],
                    "actions": [a.to_dict() for a in wd.actions],
                })
                self._dispatch(t, wd.actions, dyn_sched, steps)


# ────────────────────────────────────────────────────────── 结构化轨迹审计报告
@dataclass
class ExecutionTrace:
    """单次仿真的完整执行轨迹与结构化审计对象。"""
    program_name: str
    steps: int
    noise_amp: float
    noise_hz: float
    seed: int
    dt: float
    total: int
    idle: int
    times: Dict[int, List[int]]
    fire_log: List[Tuple[int, str]]
    fire_counts: Dict[str, int]
    retry_log: List[Tuple[int, str]]
    blocked_mutex: List[Tuple[int, str, str]]
    rule_events: List[Dict[str, Any]]
    watchdog_events: List[Dict[str, Any]]
    isa: PrimitiveISA
    fault_events: List[Dict[str, Any]] = field(default_factory=list)
    env_events: List[Dict[str, Any]] = field(default_factory=list)

    def spikes(self, sym: str) -> List[int]:
        return self.times.get(self.isa.node(sym), [])

    def first_t(self, sym: str) -> Optional[int]:
        ts = self.spikes(sym)
        return ts[0] if ts else None

    def last_t(self, sym: str) -> Optional[int]:
        ts = self.spikes(sym)
        return ts[-1] if ts else None

    def count(self, sym: str) -> int:
        return len(self.spikes(sym))

    def cnt_win(self, sym: str, lo: int, hi: int) -> int:
        return cnt_win(self.spikes(sym), lo, hi)

    def as_legacy_dict(self) -> Dict[str, Any]:
        return {
            "total": self.total,
            "times": self.times,
            "idle": self.idle,
            "dt": self.dt,
            "fire_log": list(self.fire_log),
            "fire_counts": dict(self.fire_counts),
            "retry_log": list(self.retry_log),
            "blocked_mutex": list(self.blocked_mutex),
        }

    def to_audit_dict(self, key_symbols: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """生成结构化 JSON 轨迹审计报告。"""
        syms = list(key_symbols) if key_symbols is not None else self.isa.symbols()
        symbol_stats = {}
        first_timeline = []
        for sym in syms:
            ts = self.spikes(sym)
            if ts:
                symbol_stats[sym] = {
                    "count": len(ts),
                    "first_t": ts[0],
                    "last_t": ts[-1],
                }
                first_timeline.append({"t": ts[0], "sym": sym, "count": len(ts)})
        first_timeline.sort(key=lambda x: (x["t"], x["sym"]))

        blocked_by_rule: Dict[str, int] = defaultdict(int)
        for _, rname, grp in self.blocked_mutex:
            blocked_by_rule[f"{grp}:{rname}"] += 1

        return {
            "program": self.program_name,
            "steps": self.steps,
            "noise": {"amp": self.noise_amp, "hz": self.noise_hz, "seed": self.seed},
            "elapsed_s": round(self.dt, 4),
            "total_spikes": self.total,
            "idle_spikes": self.idle,
            "rule_fires": len(self.rule_events),
            "watchdog_retries": len(self.watchdog_events),
            "mutex_blocked_total": len(self.blocked_mutex),
            "mutex_blocked_by_rule": dict(blocked_by_rule),
            "fire_timeline": [{"t": t, "event": ev} for t, ev in self.fire_log],
            "rule_events": self.rule_events,
            "watchdog_events": self.watchdog_events,
            "fault_events": self.fault_events,
            "env_events": self.env_events,
            "first_spike_timeline": first_timeline,
            "active_symbols": symbol_stats,
        }

    def format_audit_summary(self) -> str:
        ev_str = ", ".join(f"t={t}:{ev}" for t, ev in self.fire_log) or "(none)"
        wd_str = ", ".join(f"t={t}:{nm}" for t, nm in self.retry_log) or "(none)"
        return (
            f"[{self.program_name}] steps={self.steps} amp={self.noise_amp:.2f} seed={self.seed} "
            f"dt={self.dt:.2f}s total={self.total} idle={self.idle} "
            f"fires={len(self.rule_events)} retries={len(self.watchdog_events)} "
            f"blocked={len(self.blocked_mutex)} | events=[{ev_str}] | wd=[{wd_str}]"
        )


# ────────────────────────────────────────────────────────── 独立运行时内核
class BrainRuntime:
    """只读冻结飞脑运行时：基线校验 + 原语 ISA 解析 + 静态验证 + 声明式工作流执行。"""

    def __init__(
        self,
        baseline_dir: str = DEFAULT_BASELINE_DIR,
        expected_md5: str = EXPECTED_MD5,
        expected_nnz: int = EXPECTED_NNZ,
        device: str = "cpu",
    ):
        self.baseline_dir = os.path.abspath(baseline_dir)
        self.expected_md5 = expected_md5
        self.expected_nnz = expected_nnz
        self.device = device

        w_path = os.path.join(self.baseline_dir, "weights.npz")
        md5_val = md5_file(w_path)
        if expected_md5 and md5_val != expected_md5:
            raise RuntimeError(f"基线权重 md5 不匹配: {md5_val} != {expected_md5}")

        W0 = read_W(self.baseline_dir)
        if expected_nnz and W0.nnz != expected_nnz:
            raise RuntimeError(f"基线权重 nnz 不匹配: {W0.nnz} != {expected_nnz}")

        self.n_neurons = int(W0.shape[0])
        self.nnz = int(W0.nnz)
        self.md5_initial = md5_val

        groups, maps, inh_map = find_all_9_modules_h2(W0)
        self.isa = PrimitiveISA(maps=maps, groups=groups, inh_map=inh_map)
        del W0
        gc.collect()

        os.environ["FLY_DATA"] = self.baseline_dir
        t0 = time.time()
        import flybrain
        self.fb = flybrain.FlyBrain(device=device)
        self.fb.noise_amp = 0.0
        self.fb.noise_hz = 0.0
        self.load_dt = time.time() - t0

    def verify_baseline_integrity(self) -> Dict[str, Any]:
        w_path = os.path.join(self.baseline_dir, "weights.npz")
        md5_now = md5_file(w_path)
        ok = (md5_now == self.md5_initial) and (not self.expected_md5 or md5_now == self.expected_md5)
        return {
            "ok": ok,
            "baseline_dir": self.baseline_dir,
            "n_neurons": self.n_neurons,
            "nnz": self.nnz,
            "md5_initial": self.md5_initial,
            "md5_current": md5_now,
        }

    def validate(self, program: WorkflowProgram, strict: bool = True) -> ValidationReport:
        return validate_program(program, self.isa, strict=strict)

    def compile_schedule(self, program: WorkflowProgram) -> Dict[int, set]:
        sched: Dict[int, set] = {}
        for st in program.stimuli:
            t_ids = self.isa.nodes(st.targets)
            if st.kind == "write":
                add_write(sched, st.t0, st.val_key, t_ids, program.steps)
            elif st.kind == "pulse":
                if 0 <= st.t0 < program.steps:
                    sched.setdefault(st.t0, set()).update(t_ids)
            else:
                raise ValueError(f"Unsupported stimulus kind: {st.kind}")
        return sched

    def run(
        self,
        program: Union[WorkflowProgram, str],
        noise_amp: float = 0.0,
        noise_hz: float = 0.0,
        seed: int = 11,
        validate: bool = True,
        fault_injector: Optional[Any] = None,
        env_bridge: Optional[Any] = None,
        plastic_overlay: Optional[Any] = None,
    ) -> ExecutionTrace:
        if isinstance(program, str):
            program = load_program(program)
        if validate:
            self.validate(program, strict=True)

        base_sched = self.compile_schedule(program)
        router = WorkflowRouter(self.isa, program.rules, program.watchdogs) if (program.rules or program.watchdogs) else None
        idle_set = self.isa.idle_node_set(program.idle_modules) if program.idle_modules else set()
        if program.watch_symbols:
            wset = set(self.isa.nodes(program.watch_symbols))
        else:
            wset = set(self.isa.sym_to_id.values())

        self.fb.gain = float(GAIN)
        self.fb.noise_amp = float(noise_amp)
        self.fb.noise_hz = float(noise_hz)
        self.fb.reset(seed=seed)
        if router is not None:
            router.reset()
        if fault_injector is not None:
            fault_injector.reset(self.isa, program.steps)

        dyn_sched: Dict[int, set] = {}
        if env_bridge is not None:
            env_bridge.reset(self.isa, program.steps, dyn_sched)
        if plastic_overlay is not None:
            plastic_overlay.reset(self.isa)

        times: Dict[int, List[int]] = defaultdict(list)
        total = 0
        idle_cnt = 0
        t0 = time.time()

        for t in range(program.steps):
            b = base_sched.get(t)
            d = dyn_sched.get(t)
            if fault_injector is not None:
                stim_ids = fault_injector.apply(t, b, d, self.isa)
            else:
                stim_ids = set()
                if b:
                    stim_ids.update(b)
                if d:
                    stim_ids.update(d)
            if stim_ids:
                for idx in sorted(stim_ids):
                    self.fb.stimulate(np.array([idx], dtype=np.int64), DRIVE)
            if plastic_overlay is not None:
                plastic_overlay.inject_before_step(t, self.fb, float(GAIN))
            fired = np.asarray(self.fb.step()).ravel()
            total += int(fired.size)
            for n in fired:
                ni = int(n)
                if ni in wset:
                    times[ni].append(t)
                if ni in idle_set:
                    idle_cnt += 1
            if router is not None:
                router.on_step(t, fired, dyn_sched, program.steps)
            if env_bridge is not None:
                env_bridge.on_step(t, fired, dyn_sched, program.steps)
            if plastic_overlay is not None:
                plastic_overlay.on_step(t, fired)

        fault_ev = fault_injector.finalize_events() if fault_injector is not None else []
        env_ev = env_bridge.finalize_events() if env_bridge is not None else []

        return ExecutionTrace(
            program_name=program.name,
            steps=program.steps,
            noise_amp=float(noise_amp),
            noise_hz=float(noise_hz),
            seed=int(seed),
            dt=time.time() - t0,
            total=total,
            idle=idle_cnt,
            times=dict(times),
            fire_log=list(router.fire_log) if router is not None else [],
            fire_counts=dict(router.fire_counts) if router is not None else {},
            retry_log=list(router.retry_log) if router is not None else [],
            blocked_mutex=list(router.blocked_mutex) if router is not None else [],
            rule_events=list(router.rule_events) if router is not None else [],
            watchdog_events=list(router.watchdog_events) if router is not None else [],
            isa=self.isa,
            fault_events=fault_ev,
            env_events=env_ev,
        )
