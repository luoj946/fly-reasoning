"""P110（8a / v0.109.0）：零改边可编程规则路由层（Neural Primitive Router）

目标
----
保持 data/fly-data-diagloop-h2/ 权重 100% 只读冻结（0 改边，md5 严格校验），
将九套冻结认知电路（230 设计节点 + 4 APL 孤立抑制节点）封装为标准化神经原语接口
（Primitive ISA），在脉冲仿真循环外围构建事件驱动的声明式规则路由器（RuleRouter）：
  IF <原语输出放电事件（带滑窗去抖 + 状态守卫）> THEN <下发原语脉冲指令>

通过仅切换声明式规则表，在同一冻结大脑上验证 4 类从未硬连线过的未见规则组合：
  1. Prog-1（孤立四模块软连线）：P95(惊讶) → P91(双槽) → P92(三槽全齐) → P90(锁存)
     - 验证 4 个物理孤立模块可按需软连线，且 5 模块物理闭环区全程 0 放电（loop5_idle=0）。
  2. Prog-2A / Prog-2B（条件分支闭环自诊断修复）：P93 → Router[IF F1→修SA / ELIF F2→修SB] → P94.A2
     - 同一套条件分支规则表，分别面对「缺 SA」与「缺 SB」两种未预知故障，自动精准修复缺失槽位。
  3. Prog-3（跨拓扑事件驱动自愈链）：P95(孤立惊讶) → Router → P99(STM/P1/LTM) + P97(重试) + P94(应急/退场)
     - 外部不写死 STM/重试时刻，完全由神经事件链自动推进应急接管 → 双轮巩固 → 硬否决退场 → LTM 免疫。
  4. Prog-4A / Prog-4B（同输入、异规则热切换）：
     - 完全相同的外部刺激下，仅切换保守/激进两套规则表，输出精确分叉（P90.S0 vs P91.Z）。

验收矩阵
--------
  - Clean 基线（amp=0.00, seed=11）：1_BLANK + Prog-1 / 2A / 2B / 3 / 4A / 4B（共 7 runs）
  - 跨 5 seed 抗噪压测（amp=0.04 与 amp=0.06, seeds=[11,22,33,44,55]）：Prog-1 / 2A / 2B / 3（共 40 runs）

日志写入 results/p110_stdout.txt。
"""
from __future__ import annotations

import gc
import hashlib
import os
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DFRZ = os.path.join(ROOT, "data", "fly-data-diagloop-h2")
LOG_PATH = os.path.join(ROOT, "results", "p110_stdout.txt")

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

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]
VAL_POS = {"V1": 19, "V2": 12, "V3": 7, "V4": 3}
V_NODE = {k: int(E[p]) for k, p in VAL_POS.items()}

_LOG_FH = None


def open_log():
    global _LOG_FH
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _LOG_FH = open(LOG_PATH, "w", encoding="utf-8", newline="\n")


def close_log():
    global _LOG_FH
    if _LOG_FH is not None:
        _LOG_FH.close()
        _LOG_FH = None


def log(s=""):
    print(s, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(s + "\n")
        _LOG_FH.flush()


def hr(ch="-", n=114):
    log(ch * n)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_W(d):
    with open(os.path.join(d, "weights.npz"), "rb") as fh:
        return sparse.load_npz(fh).tocsr()


def out_wmax(W, pre):
    col = W.getcol(pre).data
    return float(col.max()) if col.size else 0.0


def is_and_weight(w):
    return any(abs(w - t) < 1e-6 for t in W_AND_SET)


# ────────────────────────────────────────────────────────── h2 原生解析器（只读）
def find_all_9_modules_h2(W0):
    W_csc = W0.tocsc()
    chain_set = set(E) | set(I_LIST)

    def pres_of(post, w_target):
        a, b = int(W0.indptr[post]), int(W0.indptr[post + 1])
        return [int(W0.indices[k]) for k in range(a, b) if abs(float(W0.data[k]) - w_target) < 1e-6]

    def posts_of(pre, w_target):
        a, b = int(W_csc.indptr[pre]), int(W_csc.indptr[pre + 1])
        return [int(W_csc.indices[k]) for k in range(a, b) if abs(float(W_csc.data[k]) - w_target) < 1e-6]

    def posts_and(pre):
        a, b = int(W_csc.indptr[pre]), int(W_csc.indptr[pre + 1])
        return [int(W_csc.indices[k]) for k in range(a, b) if is_and_weight(float(W_csc.data[k]))]

    def sel_of(gates):
        out = set()
        for g in gates:
            a, b = int(W0.indptr[g]), int(W0.indptr[g + 1])
            for k in range(a, b):
                p, w = int(W0.indices[k]), float(W0.data[k])
                if abs(w - 0.079) < 1e-6 and p not in chain_set:
                    out.add(p)
        return out

    def is_reset_gate(g):
        a, b = int(W0.indptr[g]), int(W0.indptr[g + 1])
        return any(int(W0.indices[k]) in chain_set and abs(float(W0.data[k]) - 0.079) < 1e-6
                   for k in range(a, b))

    def is_set_or(n):
        return len(pres_of(n, W_OR)) >= 2

    def collect_slot(sx, setx, grx):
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
    two_g.sort(key=lambda g: (min(round(out_wmax(W0, s), 6) for s in g[0]), min(g[0])))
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

    def build_tri(s_ids):
        ns = []
        sels = {}
        for sx in s_ids:
            s_ns, ss, sr = collect_slot(sx, *slot_info[sx])
            ns += s_ns
            sels[sx] = (ss, sr)
        f_ns = sorted(p for p, pres in pair_ands.items() if set(pres) < set(s_ids))
        fall_n = [p for fn in f_ns for p in posts_of(fn, W_F3_FALL)
                  if any(sx in s_ids for sx in and_posts.get(p, []))][0]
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


# ────────────────────────────────────────────────────────── 神经原语 ISA 与可编程规则路由器
class PrimitiveISA:
    """将 9 套冻结电路的节点映射为统一的符号地址（如 'P95.W', 'P91.SelA_S'）。"""

    def __init__(self, maps: Dict[str, Dict[str, int]]):
        self.maps = maps
        self.sym_to_id: Dict[str, int] = {}
        self.id_to_syms: Dict[int, List[str]] = defaultdict(list)
        for mod, m in maps.items():
            for k, nid in m.items():
                sym = f"{mod}.{k}"
                self.sym_to_id[sym] = int(nid)
                self.id_to_syms[int(nid)].append(sym)

    def node(self, sym: str) -> int:
        return self.sym_to_id[sym]

    def nodes(self, syms: Sequence[str]) -> List[int]:
        return [self.sym_to_id[s] for s in syms]


@dataclass
class Action:
    """原语指令：向一个或多个选择器发送写/擦脉冲窗，或向目标节点发送单拍脉冲。"""
    kind: str                       # "write" 或 "pulse"
    targets: Tuple[str, ...]        # 符号名元组，如 ("P91.SelA_S", "P91.SelB_S")
    val_key: str = "V2"             # 写/擦通道（V1..V4）
    delay: int = 1                  # 相对触发时刻的延迟拍数


@dataclass
class Rule:
    """声明式事件驱动路由规则：IF trigger(带滑窗去抖+守卫) THEN actions。"""
    name: str
    trigger_sym: str                # 监听的原语输出符号，如 "P95.W"
    actions: Tuple[Action, ...]
    min_spikes: int = 2             # 滑动窗口内至少放电次数（抗单拍噪声毛刺）
    window: int = 20                # 滑动统计窗口长度（拍）
    max_fires: int = 1              # 最大触发次数
    cooldown: int = 25              # 两次触发最小间隔
    forbid_sym: Optional[str] = None      # 若该符号在 forbid_window 内已放电，则抑制本规则
    forbid_window: int = 40
    min_t: int = 0                  # 最早允许触发时刻


class RuleRouter:
    """无权重修改的外围事件驱动路由器：仅在步进循环中观察放电并派发标准原语脉冲。"""

    def __init__(self, isa: PrimitiveISA, rules: Sequence[Rule]):
        self.isa = isa
        self.rules = list(rules)
        self.watch_ids = set()
        for r in self.rules:
            self.watch_ids.add(isa.node(r.trigger_sym))
            if r.forbid_sym is not None:
                self.watch_ids.add(isa.node(r.forbid_sym))
        self.reset()

    def reset(self):
        self.spike_hist: Dict[int, List[int]] = defaultdict(list)
        self.fire_counts: Dict[str, int] = {r.name: 0 for r in self.rules}
        self.last_fire_t: Dict[str, int] = {r.name: -10**9 for r in self.rules}
        self.fire_log: List[Tuple[int, str]] = []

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

    def on_step(self, t: int, fired_ids: np.ndarray, dyn_sched: Dict[int, set], steps: int):
        for n in fired_ids:
            ni = int(n)
            if ni in self.watch_ids:
                self.spike_hist[ni].append(t)

        for r in self.rules:
            if t < r.min_t:
                continue
            if self.fire_counts[r.name] >= r.max_fires:
                continue
            if t - self.last_fire_t[r.name] < r.cooldown:
                continue
            trig_id = self.isa.node(r.trigger_sym)
            if self._cnt_recent(trig_id, t, r.window) < r.min_spikes:
                continue
            if r.forbid_sym is not None:
                fb_id = self.isa.node(r.forbid_sym)
                if self._cnt_recent(fb_id, t, r.forbid_window) > 0:
                    continue

            # 规则命中：派发原语指令到 dyn_sched
            self.fire_counts[r.name] += 1
            self.last_fire_t[r.name] = t
            self.fire_log.append((t, r.name))
            for act in r.actions:
                t0 = t + act.delay
                t_ids = self.isa.nodes(act.targets)
                if act.kind == "write":
                    v_id = V_NODE[act.val_key]
                    for tt in range(t0, min(t0 + WIN, steps)):
                        s = dyn_sched.setdefault(tt, set())
                        s.add(v_id)
                        s.update(t_ids)
                elif act.kind == "pulse":
                    if 0 <= t0 < steps:
                        dyn_sched.setdefault(t0, set()).update(t_ids)


# ────────────────────────────────────────────────────────── 调度与仿真内核
def add_write(sched: Dict[int, set], t0: int, val_key: str, sels: Sequence[int], steps: int):
    v_id = V_NODE[val_key]
    for t in range(t0, min(t0 + WIN, steps)):
        s = sched.setdefault(t, set())
        s.add(v_id)
        s.update(sels)


def run_with_router(
    fb,
    base_sched: Dict[int, set],
    router: Optional[RuleRouter],
    steps: int,
    watch: Sequence[int],
    idle_set: set,
    noise_amp: float = 0.0,
    noise_hz: float = 0.0,
    seed: int = 11,
):
    fb.gain = float(GAIN)
    fb.noise_amp = float(noise_amp)
    fb.noise_hz = float(noise_hz)
    fb.reset(seed=seed)
    if router is not None:
        router.reset()

    dyn_sched: Dict[int, set] = {}
    wset = set(watch)
    times = defaultdict(list)
    total = 0
    idle_cnt = 0
    t0 = time.time()

    for t in range(steps):
        stim_ids = set()
        b = base_sched.get(t)
        if b:
            stim_ids.update(b)
        d = dyn_sched.get(t)
        if d:
            stim_ids.update(d)
        if stim_ids:
            for idx in sorted(stim_ids):
                fb.stimulate(np.array([idx], dtype=np.int64), DRIVE)
        fired = np.asarray(fb.step()).ravel()
        total += int(fired.size)
        for n in fired:
            ni = int(n)
            if ni in wset:
                times[ni].append(t)
            if ni in idle_set:
                idle_cnt += 1
        if router is not None:
            router.on_step(t, fired, dyn_sched, steps)

    return {
        "total": total,
        "times": times,
        "idle": idle_cnt,
        "dt": time.time() - t0,
        "fire_log": list(router.fire_log) if router is not None else [],
        "fire_counts": dict(router.fire_counts) if router is not None else {},
    }


def cnt_win(ts, lo, hi):
    return sum(1 for t in ts if lo <= t < hi)


def first_t(ts):
    return ts[0] if ts else None


# ────────────────────────────────────────────────────────── 4 套未见规则组合程序定义
def build_prog1(isa: PrimitiveISA, steps: int = 260):
    """Prog-1：孤立四模块软连线 P95(惊讶) → P91(双槽) → P92(三槽全齐) → P90(锁存)。"""
    sched: Dict[int, set] = {}
    add_write(sched, VAL_POS["V1"], "V1", isa.nodes(["P95.Sel1_S", "P95.Sel2_S"]), steps)
    sched.setdefault(35, set()).add(isa.node("P95.ZD"))
    add_write(sched, 36, "V4", isa.nodes(["P95.Sel2_R"]), steps)

    rules = [
        Rule(
            name="R1_P95W_to_P91",
            trigger_sym="P95.W",
            actions=(Action("write", ("P91.SelA_S", "P91.SelB_S"), val_key="V1", delay=2),),
            min_spikes=3, window=15, max_fires=1,
        ),
        Rule(
            name="R2_P91Z_to_P92",
            trigger_sym="P91.Z",
            actions=(Action("write", ("P92.SelA_S", "P92.SelB_S", "P92.SelC_S"), val_key="V4", delay=2),),
            min_spikes=2, window=35, max_fires=1,
        ),
        Rule(
            name="R3_P92Fall_to_P90",
            trigger_sym="P92.Fall",
            actions=(Action("write", ("P90.Sel0_S",), val_key="V1", delay=2),),
            min_spikes=2, window=40, max_fires=1,
        ),
    ]
    return sched, RuleRouter(isa, rules)


def eval_prog1(res, isa: PrimitiveISA, steps: int = 260, check_idle: bool = True):
    tm = res["times"]
    late_t = steps - 40
    t_w95 = first_t(tm[isa.node("P95.W")])
    t_z91 = first_t(tm[isa.node("P91.Z")])
    t_fall92 = first_t(tm[isa.node("P92.Fall")])
    t_s0 = first_t(tm[isa.node("P90.S0")])
    s0_late = cnt_win(tm[isa.node("P90.S0")], late_t, steps)
    order_ok = (
        t_w95 is not None and t_z91 is not None and t_fall92 is not None and t_s0 is not None
        and t_w95 < t_z91 < t_fall92 < t_s0
    )
    rules_ok = all(res["fire_counts"].get(k, 0) == 1 for k in ("R1_P95W_to_P91", "R2_P91Z_to_P92", "R3_P92Fall_to_P90"))
    idle_ok = (res["idle"] == 0) if check_idle else True
    ok = order_ok and (s0_late == 40) and rules_ok and idle_ok
    info = {
        "W95": t_w95, "Z91": t_z91, "Fall92": t_fall92, "S0": t_s0,
        "S0_late": s0_late, "idle": res["idle"], "rules": res["fire_log"],
    }
    return ok, info


def build_prog2(isa: PrimitiveISA, missing_slot: str, steps: int = 240):
    """Prog-2A/2B：同一套条件分支规则表，监听 P93.F1/F2 自动精准修复缺失槽位并解锁 P94.A2。"""
    sched: Dict[int, set] = {}
    if missing_slot == "SA":
        init_sels = ["P93.SelB_S", "P93.SelC_S", "P94.SelY_S"]
    elif missing_slot == "SB":
        init_sels = ["P93.SelA_S", "P93.SelC_S", "P94.SelY_S"]
    else:
        raise ValueError(missing_slot)
    add_write(sched, VAL_POS["V1"], "V1", isa.nodes(init_sels), steps)

    # 同一套条件分支规则表（IF F1 -> 修 SA; ELIF F2 -> 修 SB）
    rules = [
        Rule(
            name="R_F1_fix_SA",
            trigger_sym="P93.F1",
            actions=(Action("write", ("P93.SelA_S",), val_key="V4", delay=2),),
            min_spikes=2, window=35, max_fires=1, forbid_sym="P93.Fall", forbid_window=40,
        ),
        Rule(
            name="R_F2_fix_SB",
            trigger_sym="P93.F2",
            actions=(Action("write", ("P93.SelB_S",), val_key="V4", delay=2),),
            min_spikes=2, window=35, max_fires=1, forbid_sym="P93.Fall", forbid_window=40,
        ),
    ]
    return sched, RuleRouter(isa, rules)


def eval_prog2(res, isa: PrimitiveISA, missing_slot: str, steps: int = 240):
    tm = res["times"]
    late_t = steps - 80
    t_fall = first_t(tm[isa.node("P93.Fall")])
    t_se2 = first_t(tm[isa.node("P94.SE2")])
    a2_late = cnt_win(tm[isa.node("P94.A2")], late_t, steps)
    fc = res["fire_counts"]
    if missing_slot == "SA":
        branch_ok = (fc.get("R_F1_fix_SA", 0) == 1 and fc.get("R_F2_fix_SB", 0) == 0)
        slot_ok = (cnt_win(tm[isa.node("P93.SA")], late_t, steps) == 80)
    else:
        branch_ok = (fc.get("R_F2_fix_SB", 0) == 1 and fc.get("R_F1_fix_SA", 0) == 0)
        slot_ok = (cnt_win(tm[isa.node("P93.SB")], late_t, steps) == 80)
    phys_ok = (t_fall is not None and t_se2 == t_fall + 1 and a2_late >= 3)
    ok = branch_ok and slot_ok and phys_ok
    info = {
        "Fall93": t_fall, "SE2_94": t_se2, "A2_94_late": a2_late,
        "rules": res["fire_log"], "fc": fc,
    }
    return ok, info


def build_prog3(isa: PrimitiveISA, steps: int = 380):
    """Prog-3：跨拓扑混编——孤立区 P95 惊讶驱动 7 桥自愈闭环（全程事件驱动，无写死重试时刻）。"""
    sched: Dict[int, set] = {}
    # 外部仅做初始唤醒与 t=36 环境突变；STM 写入与 Round 2/3/4 重试全部由路由器动态触发
    init_sels = [
        "P95.Sel1_S", "P95.Sel2_S",
        "P96.SelP_S", "P96.SelA_S",
        "P97.SelC1_S",
        "P93.SelA_S", "P93.SelB_S",
    ]
    add_write(sched, VAL_POS["V1"], "V1", isa.nodes(init_sels), steps)
    sched.setdefault(35, set()).update(isa.nodes(["P95.ZD", "P96.ZD"]))
    add_write(sched, 36, "V4", isa.nodes(["P95.Sel2_R", "P96.SelA_R"]), steps)

    rules = [
        Rule(
            name="R1_P95W_arm_STM_and_R2",
            trigger_sym="P95.W",
            actions=(
                # 延迟 75 拍发起 Round 2 重试，延迟 88 拍写 STM（与 P109 同口径，距 D3#2 约 25 拍，防提前衰减）
                Action("write", ("P97.SelC1_S",), val_key="V1", delay=75),
                Action("write", ("P99.SelM_S",), val_key="V1", delay=88),
            ),
            min_spikes=3, window=15, max_fires=1,
        ),
        Rule(
            name="R2_P1_trigger_R3",
            trigger_sym="P99.P1",
            actions=(
                # 看到 P1 亮起后立即（delay=2）发起 Round 3，确保 D3#3 落在 P1/STM 衰减窗口前
                Action("write", ("P97.SelC1_S",), val_key="V1", delay=2),
            ),
            min_spikes=3, window=15, max_fires=1,
        ),
        Rule(
            name="R3_LTM_verify_R4",
            trigger_sym="P99.LTM",
            actions=(
                Action("write", ("P97.SelC1_S",), val_key="V1", delay=35),
            ),
            min_spikes=3, window=15, max_fires=1,
        ),
    ]
    return sched, RuleRouter(isa, rules)


def eval_prog3(res, isa: PrimitiveISA, steps: int = 380):
    tm = res["times"]
    d3 = tm[isa.node("P97.D3")]
    t_w95 = first_t(tm[isa.node("P95.W")])
    t_fall = first_t(tm[isa.node("P93.Fall")])
    t_p1 = first_t(tm[isa.node("P99.P1")])
    t_ltm = first_t(tm[isa.node("P99.LTM")])
    a2_94_ts = tm[isa.node("P94.A2")]
    a2_97_ts = tm[isa.node("P97.A2")]

    a2_94_pre = cnt_win(a2_94_ts, 0, t_ltm + 1) if t_ltm is not None else 0
    a2_94_post = cnt_win(a2_94_ts, t_ltm + 3, steps) if t_ltm is not None else -1
    d3_post = cnt_win(d3, t_ltm + 1, steps) if t_ltm is not None else -1
    a2_97_post = cnt_win(a2_97_ts, t_ltm + 1, steps) if t_ltm is not None else 0

    rules_ok = all(
        res["fire_counts"].get(k, 0) == 1
        for k in ("R1_P95W_arm_STM_and_R2", "R2_P1_trigger_R3", "R3_LTM_verify_R4")
    )
    chain_ok = (
        t_w95 is not None and t_fall is not None and t_p1 is not None and t_ltm is not None
        and t_w95 < t_fall < t_p1 < t_ltm
        and len(d3) == 3
    )
    func_ok = (a2_94_pre >= 3 and a2_94_post == 0 and d3_post == 0 and a2_97_post >= 3)
    ok = rules_ok and chain_ok and func_ok
    info = {
        "W95": t_w95, "D3": d3, "Fall93": t_fall, "P1": t_p1, "LTM": t_ltm,
        "A2_94": f"{a2_94_pre}/{a2_94_post}", "A2_97": a2_97_post, "d3_post": d3_post,
        "rules": res["fire_log"],
    }
    return ok, info


def build_prog4(isa: PrimitiveISA, policy: str, steps: int = 200):
    """Prog-4A/4B：完全相同外部输入，仅切换规则表（Policy A 保守锁存 P90 vs Policy B 激进激活 P91.Z）。"""
    sched: Dict[int, set] = {}
    add_write(sched, VAL_POS["V1"], "V1", isa.nodes(["P95.Sel1_S", "P95.Sel2_S"]), steps)
    sched.setdefault(35, set()).add(isa.node("P95.ZD"))
    add_write(sched, 36, "V4", isa.nodes(["P95.Sel2_R"]), steps)

    if policy == "A_CONSERVATIVE":
        rules = [
            Rule(
                name="PolicyA_log_P90",
                trigger_sym="P95.W",
                actions=(Action("write", ("P90.Sel0_S",), val_key="V1", delay=2),),
                min_spikes=3, window=15, max_fires=1,
            ),
        ]
    elif policy == "B_AGGRESSIVE":
        rules = [
            Rule(
                name="PolicyB_act_P91",
                trigger_sym="P95.W",
                actions=(Action("write", ("P91.SelA_S", "P91.SelB_S"), val_key="V1", delay=2),),
                min_spikes=3, window=15, max_fires=1,
            ),
        ]
    else:
        raise ValueError(policy)
    return sched, RuleRouter(isa, rules)


def eval_prog4(res, isa: PrimitiveISA, policy: str, steps: int = 200):
    tm = res["times"]
    late_t = steps - 80
    s0_late = cnt_win(tm[isa.node("P90.S0")], late_t, steps)
    s0_all = len(tm[isa.node("P90.S0")])
    z91_late = cnt_win(tm[isa.node("P91.Z")], late_t, steps)
    z91_all = len(tm[isa.node("P91.Z")])
    if policy == "A_CONSERVATIVE":
        ok = (s0_late == 80 and z91_all == 0)
    else:
        ok = (s0_all == 0 and z91_late >= 4)
    return ok, {"S0_all/late": f"{s0_all}/{s0_late}", "Z91_all/late": f"{z91_all}/{z91_late}", "rules": res["fire_log"]}


# ────────────────────────────────────────────────────────── 主验收流程
def main():
    open_log()
    t_all = time.time()
    hr("=")
    log("P110（8a / v0.109.0）：零改边可编程规则路由层（Neural Primitive Router）")
    log(f"只读冻结基线: {DFRZ}")
    hr("=")

    # 1. 只读基线核验与 ISA 解析
    w_path = os.path.join(DFRZ, "weights.npz")
    md5_1 = md5_file(w_path)
    assert md5_1 == EXPECTED_MD5, f"md5 不匹配: {md5_1} ≠ {EXPECTED_MD5}"
    W0 = read_W(DFRZ)
    assert W0.nnz == EXPECTED_NNZ, f"nnz 不匹配: {W0.nnz} ≠ {EXPECTED_NNZ}"
    groups, maps, inh_map = find_all_9_modules_h2(W0)
    isa = PrimitiveISA(maps)
    log(f"[1/3] 只读校验 PASS: n={W0.shape[0]:,}  nnz={W0.nnz:,}  md5={md5_1}")
    log(f"      PrimitiveISA 符号端口总数: {len(isa.sym_to_id)}（覆盖 P90..P99 共 9 套原语 + 4 APL INH）")

    loop5_set = set().union(*(groups[k] for k in ("P93", "P94", "P96", "P97", "P99")))
    watch = sorted(set(isa.sym_to_id.values()))
    del W0
    gc.collect()

    os.environ["FLY_DATA"] = DFRZ
    t0 = time.time()
    import flybrain
    fb = flybrain.FlyBrain(device="cpu")
    fb.noise_amp = 0.0
    fb.noise_hz = 0.0
    log(f"      加载 FlyBrain 用时 {time.time() - t0:.2f}s")

    all_clean_ok = True

    # 2. Clean 基线验收（7 runs）
    hr()
    log("[2/3] Clean 基线验收（amp=0.00，seed=11，共 7 runs）:")

    r_blk = run_with_router(fb, {}, None, 240, watch, set(), 0.0, 0.0, 11)
    ok_blk = (r_blk["total"] == 0)
    all_clean_ok &= ok_blk
    log(f"  - {'1_BLANK':24s} | {'PASS' if ok_blk else 'FAIL':6s} | {r_blk['dt']:.2f}s | total={r_blk['total']}")

    s1, rt1 = build_prog1(isa, 260)
    r1 = run_with_router(fb, s1, rt1, 260, watch, loop5_set, 0.0, 0.0, 11)
    ok1, i1 = eval_prog1(r1, isa, 260, check_idle=True)
    all_clean_ok &= ok1
    log(
        f"  - {'2_PROG1_ISOL4_CHAIN':24s} | {'PASS' if ok1 else 'FAIL':6s} | {r1['dt']:.2f}s | "
        f"W95={i1['W95']} Z91={i1['Z91']} Fall92={i1['Fall92']} S0={i1['S0']}({i1['S0_late']}/40) "
        f"loop5_idle={i1['idle']} rules={i1['rules']}"
    )

    for tag, mslot in [("3_PROG2A_DIAG_FIX_SA", "SA"), ("4_PROG2B_DIAG_FIX_SB", "SB")]:
        s2, rt2 = build_prog2(isa, mslot, 240)
        r2 = run_with_router(fb, s2, rt2, 240, watch, set(), 0.0, 0.0, 11)
        ok2, i2 = eval_prog2(r2, isa, mslot, 240)
        all_clean_ok &= ok2
        log(
            f"  - {tag:24s} | {'PASS' if ok2 else 'FAIL':6s} | {r2['dt']:.2f}s | "
            f"Fall93={i2['Fall93']} SE2_94={i2['SE2_94']} A2_94={i2['A2_94_late']} rules={i2['rules']}"
        )

    s3, rt3 = build_prog3(isa, 380)
    r3 = run_with_router(fb, s3, rt3, 380, watch, set(), 0.0, 0.0, 11)
    ok3, i3 = eval_prog3(r3, isa, 380)
    all_clean_ok &= ok3
    log(
        f"  - {'5_PROG3_CROSS_HEAL':24s} | {'PASS' if ok3 else 'FAIL':6s} | {r3['dt']:.2f}s | "
        f"W95={i3['W95']} D3={i3['D3']} Fall93={i3['Fall93']} P1={i3['P1']} LTM={i3['LTM']} "
        f"A2_94={i3['A2_94']} A2_97={i3['A2_97']} d3_post={i3['d3_post']} rules={i3['rules']}"
    )

    for tag, pol in [("6_PROG4A_POLICY_CONS", "A_CONSERVATIVE"), ("7_PROG4B_POLICY_AGGR", "B_AGGRESSIVE")]:
        s4, rt4 = build_prog4(isa, pol, 200)
        r4 = run_with_router(fb, s4, rt4, 200, watch, set(), 0.0, 0.0, 11)
        ok4, i4 = eval_prog4(r4, isa, pol, 200)
        all_clean_ok &= ok4
        log(
            f"  - {tag:24s} | {'PASS' if ok4 else 'FAIL':6s} | {r4['dt']:.2f}s | "
            f"S0={i4['S0_all/late']} Z91={i4['Z91_all/late']} rules={i4['rules']}"
        )

    # 3. 跨 5 seed 噪声压测（amp=0.04 & amp=0.06）
    hr()
    log("[3/3] 跨 5 seed 噪声鲁棒性压测（noise_hz=1.2，seeds=[11,22,33,44,55]）:")

    noise_summary = {}
    for amp_tag, amp in [("AMP004", 0.04), ("AMP006", 0.06)]:
        log(f"  >> 噪声档位 {amp_tag} (amp={amp:.2f}):")
        for pname in ("PROG1", "PROG2A", "PROG2B", "PROG3"):
            pass_cnt = 0
            fails = []
            for sd in SEEDS_5:
                if pname == "PROG1":
                    sc, rt = build_prog1(isa, 260)
                    rr = run_with_router(fb, sc, rt, 260, watch, loop5_set, amp, NOISE_HZ, sd)
                    ok, inf = eval_prog1(rr, isa, 260, check_idle=False)
                elif pname == "PROG2A":
                    sc, rt = build_prog2(isa, "SA", 240)
                    rr = run_with_router(fb, sc, rt, 240, watch, set(), amp, NOISE_HZ, sd)
                    ok, inf = eval_prog2(rr, isa, "SA", 240)
                elif pname == "PROG2B":
                    sc, rt = build_prog2(isa, "SB", 240)
                    rr = run_with_router(fb, sc, rt, 240, watch, set(), amp, NOISE_HZ, sd)
                    ok, inf = eval_prog2(rr, isa, "SB", 240)
                else:
                    sc, rt = build_prog3(isa, 380)
                    rr = run_with_router(fb, sc, rt, 380, watch, set(), amp, NOISE_HZ, sd)
                    ok, inf = eval_prog3(rr, isa, 380)
                pass_cnt += int(ok)
                if not ok:
                    fails.append((sd, inf))
            noise_summary[(amp_tag, pname)] = pass_cnt
            fail_str = "" if not fails else f"  fails={[(s, d.get('rules')) for s, d in fails]}"
            log(f"     - {amp_tag}_{pname:8s} | PASS {pass_cnt}/5{fail_str}")
            for sd, inf in fails:
                log(f"       * S{sd} detail: {inf}")

    md5_2 = md5_file(w_path)
    md5_ok = (md5_1 == md5_2)

    amp004_ok = all(noise_summary[("AMP004", p)] == 5 for p in ("PROG1", "PROG2A", "PROG2B", "PROG3"))
    amp006_tot = sum(noise_summary[("AMP006", p)] for p in ("PROG1", "PROG2A", "PROG2B", "PROG3"))
    all_ok = all_clean_ok and amp004_ok and md5_ok

    hr("=")
    log(f"只读权重校验: nnz={EXPECTED_NNZ:,}  md5_1={md5_1}  md5_2={md5_2}  {'PASS' if md5_ok else 'FAIL'}")
    log(f"Clean 基线: {'7/7 PASS' if all_clean_ok else 'FAIL'}  |  AMP004: {sum(noise_summary[('AMP004', p)] for p in ('PROG1','PROG2A','PROG2B','PROG3'))}/20  |  AMP006: {amp006_tot}/20")
    log(f"总耗时: {time.time() - t_all:.1f}s")
    log(f"P110（8a）总验收: {'ALL PASS ✓' if all_ok else 'CHECK ✗'}")
    hr("=")
    close_log()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
