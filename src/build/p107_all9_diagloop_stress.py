"""P107（7h）：九模块 + 7 桥全并发压测与跨 5 seed 噪声边界体检（只读审计 data/fly-data-diagloop）

问题
----
P106（7g）在 data/fly-data-diagloop（nnz=25,583,429，全脑累计 7 条跨模块桥边）上打通了五模块诊断门控与
双路径仲裁闭环（P93 × P94 × P96→P97→P99→P97，147 节点），但其余 4 套模块（P90, P91, P92, P95，共 83
节点）处于休眠对照态（idle4=0），且底噪压测仅覆盖 3 seed × amp=0.04。

本实验**不修改任何权重**（只读 data/fly-data-diagloop，md5 严格锁定），在单次 380 拍仿真中将**全脑九套
认知模块（230 个设计节点）与 7 条跨模块桥边同步激活并发运行**，共用同一根 E 链 V1/V4 总线，验证：
  1. 零串扰时序一致性：与仅跑五模块闭环基线相比，九模块全并发下五模块核心时序（D3, SC93, Fall, SE2_94,
     LTM, SE2_97）严格 0 偏移（zero_shift=True），且全部 9 套模块 9/9 STRICT PASS；
  2. 全并发故障拦截与处方解锁：在 P90/P91/P92/P95 同步满载并发时，注入 P93 单槽故障（SA93=OFF），
     验证 P93 精确报 F1 拦截 SE2_94/A2_94，t=150 处方修 SA93 后立即解锁带载上线，且四套并行模块零干扰；
  3. 跨 5 seed 安全底噪验收（amp=0.04, seeds=[11,22,33,44,55]）：验证 5/5 STRICT PASS（严格零毛刺 + 互斥）；
  4. 跨 3 seed 二连击边缘区探针（amp=0.06, seeds=[11,22,33]）：量化 FUNC vs STRICT 通过率与毛刺分布。

体检矩阵（12 runs，只读 data/fly-data-diagloop，STEPS=380，末窗 [300, 380)）
--------------------------------------------------------------------
  1. 1_BLANK                ：amp=0.00, seed=11 → 全脑 0 放电
  2. 2_LOOP5_ONLY_CLEAN     ：amp=0.00, seed=11 → 仅五模块闭环（P90/P91/P92/P95 休眠 idle4=0），时序基线
  3. 3_ALL9_HEALTHY_CLEAN   ：amp=0.00, seed=11 → 九模块全并发健康闭环，9/9 STRICT PASS 且 zero_shift=True
  4. 4_ALL9_FAULT_FIX_CLEAN ：amp=0.00, seed=11 → 九模块全并发下 SA93 故障拦截 → t=150 修复解锁，全模块 PASS
  5. 5_ALL9_AMP004 × 5      ：amp=0.04, noise_hz=1.2, seed ∈ {11,22,33,44,55} → 验收 5/5 STRICT PASS
  6. 6_ALL9_AMP006 × 3      ：amp=0.06, noise_hz=1.2, seed ∈ {11,22,33} → 量化二连击边缘区 FUNC vs STRICT

判据：BLANK=0；LOOP5_ONLY 与 ALL9_HEALTHY 严格零偏移且 9/9 STRICT PASS；ALL9_FAULT_FIX PASS；
      amp=0.04 跨 5 seed 达到 5/5 STRICT PASS；nnz=25,583,429；md5 前后严格一致。
      日志写入 results/p107_stdout.txt。
"""
from __future__ import annotations

import gc
import hashlib
import os
import sys
import time
from collections import defaultdict, deque

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DFRZ = os.path.join(ROOT, "data", "fly-data-diagloop")          # 只读：P106 五模块诊断-仲裁冻结基线
LOG_PATH = os.path.join(ROOT, "results", "p107_stdout.txt")

STEPS = 380
DRIVE = 25.0
GAIN = 0.3
WIN = 12
T_ZD = 35
T_MUT1 = 36                             # Round 1 环境突变（P96 SA96 与 P95 S2_95 同步经 V4 擦除）
T_STM_WRITE = 50                        # 写入 P99 STM
T_RETRY2 = 96                           # P97 Round 2 重试 SC1（P106 噪声时序修正值）
T_FIX_SA = 150                          # 故障用例中处方修复 P93 SA（与重试窗充分错峰）
T_RETRY3 = 230                          # P97 Round 3 重试 SC1（STM 自然遗忘后）
LATE_T = 300                            # 末窗 [300, 380) 共 80 拍
LATE_N = STEPS - LATE_T

NOISE_HZ = 1.2
SEEDS_004 = [11, 22, 33, 44, 55]
SEEDS_006 = [11, 22, 33]

W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_AND = 0.079
W_MIX = 0.45
W_DEC = 0.145
W_F3_FALL = 0.58
W_OR = 1.6
W_NOT_Z = 3.0
W_NOT_INH = -3.2

EXPECTED_NNZ = 25583429
EXPECTED_MD5 = "4eff5b3abaf7ce25f1bef7ceff48e16c"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]
VAL_POS = {"V1": 19, "V2": 12, "V3": 7, "V4": 3}
V_NODE = {k: int(E[p]) for k, p in VAL_POS.items()}

# ────────────────────────────────────────────────────────── 日志
_LOG_FH = None


def open_log():
    global _LOG_FH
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


def hr(ch="-", n=112):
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


# ────────────────────────────────────────────────────────── 解析九套模块（兼容 7 条跨模块桥边）
def find_all_9_modules(W0):
    W_csc = W0.tocsc()
    chain_set = set(E) | set(I_LIST)

    def pres_of(post, w_target):
        a, b = int(W0.indptr[post]), int(W0.indptr[post + 1])
        return [int(W0.indices[k]) for k in range(a, b) if abs(float(W0.data[k]) - w_target) < 1e-6]

    def posts_of(pre, w_target):
        a, b = int(W_csc.indptr[pre]), int(W_csc.indptr[pre + 1])
        return [int(W_csc.indices[k]) for k in range(a, b) if abs(float(W_csc.data[k]) - w_target) < 1e-6]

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

    def is_set_or(p):
        return len(pres_of(p, W_OR)) >= 2

    def collect_slot(sx, setx, grx):
        gsx = pres_of(setx, W_OR)
        sel_s = sorted(sel_of(gsx))
        sel_r = sorted(sel_of(grx))
        return [sx, setx] + sorted(gsx) + sorted(grx) + sel_s + sel_r, sel_s[0], sel_r[0]

    diag = np.asarray(W0.diagonal(), dtype=np.float64)
    cands = np.flatnonzero(np.abs(diag - W_SELF) < 1e-6).tolist()

    # 1. P99
    ltm_cands = []
    for s0 in cands:
        sp, rp = pres_of(s0, W_SET), pres_of(s0, W_RST)
        if len(sp) == 1 and len(rp) == 0 and len(pres_of(sp[0], W_MIX)) == 1:
            ltm_cands.append((s0, sp[0]))
    LTM99, G_LTM99 = ltm_cands[0]
    REV99 = pres_of(G_LTM99, W_MIX)[0]
    P1_99 = pres_of(G_LTM99, W_AND)[0]
    G_P1_99 = pres_of(P1_99, W_SET)[0]
    STM99 = pres_of(G_P1_99, W_AND)[0]
    T1_99 = posts_of(STM99, W_DEC)[0]
    T2_99 = posts_of(T1_99, W_DEC)[0]
    T3_99 = posts_of(T2_99, W_DEC)[0]
    stm_ns, sel_m_s, sel_m_r = collect_slot(
        STM99, [p for p in pres_of(STM99, W_SET) if is_set_or(p)][0],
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
        if len(sp) == 1 and len(rp) == 0 and len(pres_of(sp[0], W_AND)) == 2:
            fail_cands.append((s0, sp[0]))
    FAIL97, D3 = fail_cands[0]
    SC3 = posts_of(D3, W_RST)[0]
    D2 = pres_of(SC3, W_SET)[0]
    SC2 = posts_of(D2, W_RST)[0]
    D1 = pres_of(SC2, W_SET)[0]
    SC1 = posts_of(D1, W_RST)[0]
    NotE1 = [p for p in pres_of(D1, W_AND) if p != SC1][0]
    NotE2 = [p for p in pres_of(D2, W_AND) if p != SC2][0]
    NotE3 = [p for p in pres_of(D3, W_AND) if p != SC3][0]
    ZD97 = pres_of(NotE1, W_NOT_Z)[0]
    SE1, SE2, SE3 = pres_of(NotE1, W_NOT_INH)[0], pres_of(NotE2, W_NOT_INH)[0], pres_of(NotE3, W_NOT_INH)[0]
    A1 = sorted(set(posts_of(SC1, W_AND)) & set(posts_of(SE1, W_AND)))[0]
    A2 = sorted(set(posts_of(SC2, W_AND)) & set(posts_of(SE2, W_AND)))[0]
    A3 = sorted(set(posts_of(SC3, W_AND)) & set(posts_of(SE3, W_AND)))[0]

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
        ns, sel_s, sel_r = collect_slot(sx, setx,
                                        sorted(g for g in pres_of(sx, W_RST) if is_reset_gate(g)))
        p97 += ns
        p97_map[f"Sel{nm}_S"] = sel_s
        p97_map[f"Sel{nm}_R"] = sel_r

    # 3. P95 & P96
    sur_w_cands = []
    for s0 in cands:
        if s0 in p99 or s0 == ZD97:
            continue
        sp, rp = pres_of(s0, W_SET), pres_of(s0, W_RST)
        if len(sp) == 1 and len(rp) == 0 and is_set_or(sp[0]):
            sur_w_cands.append((s0, sp[0]))
    p95, p95_map, p96, p96_map = None, None, None, None
    for W_n, SUR_n in sur_w_cands:
        xs = sorted(pres_of(SUR_n, W_OR))
        has_fb = any(posts_of(x, W_SET) or posts_of(x, W_RST) for x in xs)
        s_set, not_set, zd_set = set(), set(), set()
        for xn in xs:
            for p in pres_of(xn, W_AND):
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

    # 4. P90–P94（过滤跨模块桥边源）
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
    NotE94 = [p for p in pres_of(D94, W_AND) if p != SX94][0]
    ZD94, SE94 = pres_of(NotE94, W_NOT_Z)[0], pres_of(NotE94, W_NOT_INH)[0]
    A94 = sorted(set(posts_of(SX94, W_AND)) & set(posts_of(SE94, W_AND)))[0]

    slot_info = {sx: (setx, grx) for sx, setx, grx in dual_tri}
    slot_info[SX94] = (SetX94, gRX94)
    rem_ids = [sx for sx, _, _ in dual_tri if sx != SE94]
    and_posts = defaultdict(list)
    for sx in rem_ids:
        for p in posts_of(sx, W_AND):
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
        SC_n = [sx for sx in pres_of(fall_n, W_AND) if sx in s_ids][0]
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
    if len(all_9) != 230:
        raise RuntimeError(f"九套 fabric 节点总数 {len(all_9)} ≠ 230")
    return groups, maps


# ────────────────────────────────────────────────────────── 排程与仿真器
def add_write(sched, t0, val_key, sels):
    for t in range(t0, min(t0 + WIN, STEPS)):
        sched.setdefault(t, []).append(V_NODE[val_key])
        sched[t].extend(sels)


def build_loop5_only_sched(maps):
    """仅运行五模块诊断-仲裁闭环（P90/P91/P92/P95 休眠），全程 0 外部写 SC_93/SE2_94/SY94/REV99/SE2_97/ZD97。"""
    p93, p96, p97, p99 = maps["P93"], maps["P96"], maps["P97"], maps["P99"]
    sched = {}
    add_write(sched, VAL_POS["V1"], "V1", [
        p93["SelA_S"], p93["SelB_S"],
        p96["SelP_S"], p96["SelA_S"],
        p97["SelC1_S"],
    ])
    sched.setdefault(T_ZD, []).append(p96["ZD"])
    add_write(sched, T_MUT1, "V4", [p96["SelA_R"]])
    add_write(sched, T_STM_WRITE, "V1", [p99["SelM_S"]])
    add_write(sched, T_RETRY2, "V1", [p97["SelC1_S"]])
    add_write(sched, T_RETRY3, "V1", [p97["SelC1_S"]])
    return sched


def build_all9_diagloop_sched(maps, sa93_init=True, with_stm=True, with_retry2=True, fix_sa_at=None):
    """全脑九模块 230 节点 + 7 桥同步并发排程。"""
    p90, p91, p92, p93 = maps["P90"], maps["P91"], maps["P92"], maps["P93"]
    p95, p96, p97, p99 = maps["P95"], maps["P96"], maps["P97"], maps["P99"]
    sched = {}

    # t=19..30（共享 V1 写窗）：同步激活全部独立模块 + 五模块闭环入口
    sels_v1_init = [
        p90["Sel0_S"],                                          # P90: S0=ON
        p91["SelA_S"], p91["SelB_S"],                           # P91: SA=SB=ON
        p92["SelB_S"], p92["SelC_S"],                           # P92: SB=SC=ON, SA=OFF (局部诊断 F1 独亮)
        p93["SelB_S"],                                          # P93: SB=ON（SA 由 sa93_init 控制，SC 由桥 6 内生置位）
        p95["Sel1_S"], p95["Sel2_S"],                           # P95: S1=S2=ON
        p96["SelP_S"], p96["SelA_S"],                           # P96: SP=SA=ON
        p97["SelC1_S"],                                         # P97: SC1=ON
    ]
    if sa93_init:
        sels_v1_init.append(p93["SelA_S"])
    add_write(sched, VAL_POS["V1"], "V1", sels_v1_init)

    # t=35：同步点火 ZD95 / ZD96（绝不触碰 ZD97）
    sched.setdefault(T_ZD, []).extend([p95["ZD"], p96["ZD"]])

    # t=36..47（共享 V4 擦除窗）：P95 S2 与 P96 SA 同步突变
    add_write(sched, T_MUT1, "V4", [p95["Sel2_R"], p96["SelA_R"]])

    if with_stm:
        add_write(sched, T_STM_WRITE, "V1", [p99["SelM_S"]])
    if with_retry2:
        add_write(sched, T_RETRY2, "V1", [p97["SelC1_S"]])
    if fix_sa_at is not None:
        add_write(sched, fix_sa_at, "V4", [p93["SelA_S"]])
    add_write(sched, T_RETRY3, "V1", [p97["SelC1_S"]])
    return sched


def run_sched(fb, sched, watch, idle_set, noise_amp=0.0, noise_hz=0.0, seed=11):
    fb.gain = float(GAIN)
    fb.noise_amp = float(noise_amp)
    fb.noise_hz = float(noise_hz)
    fb.reset(seed=seed)
    wset = set(watch)
    times = defaultdict(list)
    total = 0
    idle_cnt = 0
    t0 = time.time()
    for t in range(STEPS):
        idxs = sched.get(t)
        if idxs:
            for idx in idxs:
                fb.stimulate(np.array([idx], dtype=np.int64), DRIVE)
        fired = np.asarray(fb.step()).ravel()
        total += int(fired.size)
        for n in fired:
            ni = int(n)
            if ni in wset:
                times[ni].append(t)
            if ni in idle_set:
                idle_cnt += 1
    return {"total": total, "times": times, "idle": idle_cnt, "dt": time.time() - t0}


def cnt_win(ts, lo, hi):
    return sum(1 for t in ts if lo <= t < hi)


def first_t(ts):
    return ts[0] if ts else None


def last_t(ts):
    return ts[-1] if ts else None


# ────────────────────────────────────────────────────────── 评估函数
def eval_indep4(res, maps):
    """评估四套独立并行模块：P90, P91, P92, P95。"""
    tm = res["times"]
    p90, p91, p92, p95 = maps["P90"], maps["P91"], maps["P92"], maps["P95"]
    strict_chk, func_chk = {}, {}

    # P90
    ok90 = (cnt_win(tm[p90["S0"]], LATE_T, STEPS) == LATE_N)
    strict_chk["P90"] = func_chk["P90"] = ok90

    # P91
    ok91 = (
        cnt_win(tm[p91["SA"]], LATE_T, STEPS) == LATE_N
        and cnt_win(tm[p91["SB"]], LATE_T, STEPS) == LATE_N
        and cnt_win(tm[p91["Z"]], LATE_T, STEPS) >= 4
    )
    strict_chk["P91"] = func_chk["P91"] = ok91

    # P92（SB=SC=ON, SA=OFF → F1 独亮）
    p92_glitches = len(tm[p92["F2"]]) + len(tm[p92["F3"]]) + len(tm[p92["Fall"]])
    func_chk["P92"] = (
        len(tm[p92["SA"]]) == 0
        and cnt_win(tm[p92["SB"]], LATE_T, STEPS) == LATE_N
        and cnt_win(tm[p92["SC"]], LATE_T, STEPS) == LATE_N
        and cnt_win(tm[p92["F1"]], LATE_T, STEPS) >= 4
        and cnt_win(tm[p92["F2"]], LATE_T, STEPS) <= 1
        and cnt_win(tm[p92["F3"]], LATE_T, STEPS) <= 1
        and cnt_win(tm[p92["Fall"]], LATE_T, STEPS) <= 1
    )
    strict_chk["P92"] = func_chk["P92"] and (p92_glitches == 0)

    # P95（无反馈惊讶检测）
    w95_f = first_t(tm[p95["W"]])
    ok95 = (
        w95_f is not None and w95_f > T_MUT1
        and cnt_win(tm[p95["S1"]], LATE_T, STEPS) == LATE_N
        and cnt_win(tm[p95["S2"]], LATE_T, STEPS) == 0
        and cnt_win(tm[p95["W"]], LATE_T, STEPS) == LATE_N
    )
    strict_chk["P95"] = func_chk["P95"] = ok95

    return strict_chk, func_chk, p92_glitches


def eval_loop5_healthy(res, maps):
    """评估五模块诊断门控与双路径仲裁闭环（健康态），输出 STRICT 与 FUNC 双判据。"""
    p93, p94, p97, p99 = maps["P93"], maps["P94"], maps["P97"], maps["P99"]
    tm = res["times"]
    d3 = tm[p97["D3"]]
    rev = tm[p99["REV"]]
    sc93_f = first_t(tm[p93["SC"]])
    fall_f = first_t(tm[p93["Fall"]])
    se2_94_f = first_t(tm[p94["SE2"]])
    sy_ts = tm[p94["SY"]]
    sy_f, sy_l = first_t(sy_ts), last_t(sy_ts)
    ltm_f = first_t(tm[p99["LTM"]])
    se2_97_f = first_t(tm[p97["SE2"]])
    stm_l = last_t(tm[p99["STM"]])

    a2_94_ts = tm[p94["A2"]]
    a2_97_ts = tm[p97["A2"]]
    a2_94_mid = cnt_win(a2_94_ts, d3[0] + 1, ltm_f + 1) if (d3 and ltm_f is not None) else 0
    a2_94_post = cnt_win(a2_94_ts, ltm_f + 1, STEPS) if ltm_f is not None else -1
    sy_post = cnt_win(sy_ts, ltm_f + 1, STEPS) if ltm_f is not None else -1
    a2_97_late = cnt_win(a2_97_ts, LATE_T, STEPS)
    d3_r3 = cnt_win(d3, T_RETRY3, STEPS)

    a2_94_last = last_t(a2_94_ts)
    a2_97_first = first_t(a2_97_ts)
    strict_mutex = (
        a2_94_last is not None
        and a2_97_first is not None
        and ltm_f is not None
        and a2_94_last <= ltm_f < a2_97_first
    )

    func_ok = (
        len(d3) >= 2 and len(rev) >= 2
        and sc93_f is not None and fall_f is not None and se2_94_f is not None
        and sy_f is not None and sy_l is not None
        and ltm_f is not None and se2_97_f is not None and stm_l is not None
        and d3[0] < sc93_f < fall_f < se2_94_f < ltm_f < se2_97_f
        and sy_f == d3[0] + 1
        and sy_post == 0
        and a2_94_mid >= 1 and a2_94_post == 0
        and strict_mutex
        and stm_l < T_RETRY3
        and cnt_win(tm[p99["STM"]], LATE_T, STEPS) == 0
        and cnt_win(tm[p99["LTM"]], LATE_T, STEPS) == LATE_N
        and cnt_win(tm[p97["SE2"]], LATE_T, STEPS) == LATE_N
        and a2_97_late >= 4
    )
    d3_extra = max(0, len(d3) - 2)
    strict_ok = func_ok and (len(d3) == 2 and len(rev) == 2 and d3_r3 == 0)

    info = {
        "D3": d3, "SC93": sc93_f, "Fall": fall_f, "SE2_94": se2_94_f,
        "LTM": ltm_f, "SE2_97": se2_97_f,
        "A2_94_mid": a2_94_mid, "A2_94_post": a2_94_post,
        "A2_97_late": a2_97_late, "mutex": strict_mutex,
        "d3_extra": d3_extra,
    }
    return strict_ok, func_ok, info


def eval_all9_healthy(res, maps):
    s4, f4, p92_g = eval_indep4(res, maps)
    s5, f5, info = eval_loop5_healthy(res, maps)
    s4["LOOP5"] = s5
    f4["LOOP5"] = f5
    s_fail = [k for k, v in s4.items() if not v]
    f_fail = [k for k, v in f4.items() if not v]
    glitches = {"p92_off": p92_g, "d3_extra": info["d3_extra"]}
    return len(s_fail) == 0, len(f_fail) == 0, s_fail, f_fail, info, glitches


# ────────────────────────────────────────────────────────── 主流程
def main():
    open_log()
    t_all = time.time()
    hr("=")
    log("P107（7h）：九模块 + 7 桥全并发压测与跨 5 seed 噪声边界体检（只读 data/fly-data-diagloop）")
    hr("=")

    w_path = os.path.join(DFRZ, "weights.npz")
    md5_1 = md5_file(w_path)
    W0 = read_W(DFRZ)
    if W0.nnz != EXPECTED_NNZ or md5_1 != EXPECTED_MD5:
        raise RuntimeError(f"基线不匹配：nnz={W0.nnz} (期望 {EXPECTED_NNZ}), md5={md5_1} (期望 {EXPECTED_MD5})")

    groups, maps = find_all_9_modules(W0)
    idle4 = groups["P90"] | groups["P91"] | groups["P92"] | groups["P95"]
    log(f"[1] 冻结基线核验: nnz={W0.nnz:,}  md5_1={md5_1}  九套 fabric=230 节点（五模块闭环=147，并行四套=83）")

    # 汇总观测节点
    watch = sorted({
        maps["P90"]["S0"],
        maps["P91"]["SA"], maps["P91"]["SB"], maps["P91"]["Z"],
        maps["P92"]["SA"], maps["P92"]["SB"], maps["P92"]["SC"],
        maps["P92"]["F1"], maps["P92"]["F2"], maps["P92"]["F3"], maps["P92"]["Fall"],
        maps["P93"]["SA"], maps["P93"]["SB"], maps["P93"]["SC"],
        maps["P93"]["F1"], maps["P93"]["F2"], maps["P93"]["F3"], maps["P93"]["Fall"],
        maps["P94"]["SY"], maps["P94"]["SE2"], maps["P94"]["A2"],
        maps["P95"]["S1"], maps["P95"]["S2"], maps["P95"]["W"],
        maps["P97"]["D3"], maps["P97"]["SE2"], maps["P97"]["SC2"], maps["P97"]["A2"],
        maps["P99"]["STM"], maps["P99"]["REV"], maps["P99"]["P1"], maps["P99"]["LTM"],
    })

    del W0
    gc.collect()

    os.environ["FLY_DATA"] = DFRZ
    for m in [x for x in list(sys.modules) if x.startswith("flybrain")]:
        del sys.modules[m]
    gc.collect()
    t_ld = time.time()
    import flybrain
    fb = flybrain.FlyBrain(device="cpu")
    fb.noise_amp = 0.0
    fb.noise_hz = 0.0
    log(f"    加载 data/fly-data-diagloop 用时 {time.time() - t_ld:.1f}s  n={fb.n}  nnz={fb.weights.size:,}")
    hr()

    sched_loop5 = build_loop5_only_sched(maps)
    sched_all9 = build_all9_diagloop_sched(maps, sa93_init=True, with_stm=True, with_retry2=True)
    sched_fault = build_all9_diagloop_sched(maps, sa93_init=False, with_stm=False, with_retry2=False, fix_sa_at=T_FIX_SA)

    log("[2] 体检矩阵（12 runs，STEPS=380，末窗 [300, 380)）")
    hr()

    # 1. BLANK
    r_blank = run_sched(fb, {}, [], set(), noise_amp=0.0, noise_hz=0.0, seed=11)
    ok_blank = (r_blank["total"] == 0)
    log(f"    {'1_BLANK':<24s}: total={r_blank['total']} ({r_blank['dt']:.1f}s)  {'PASS' if ok_blank else 'FAIL'}")

    # 2. LOOP5_ONLY_CLEAN
    r_l5 = run_sched(fb, sched_loop5, watch, idle4, noise_amp=0.0, noise_hz=0.0, seed=11)
    l5_s, l5_f, l5_info = eval_loop5_healthy(r_l5, maps)
    ok_l5 = l5_s and (r_l5["idle"] == 0)
    log(
        f"    {'2_LOOP5_ONLY_CLEAN':<24s}: D3={l5_info['D3']} SC93={l5_info['SC93']} Fall={l5_info['Fall']} "
        f"SE2_94={l5_info['SE2_94']} A2_94={l5_info['A2_94_mid']}/{l5_info['A2_94_post']} "
        f"LTM={l5_info['LTM']} SE2_97={l5_info['SE2_97']} A2_97={l5_info['A2_97_late']} "
        f"idle4={r_l5['idle']} ({r_l5['dt']:.1f}s)  {'PASS' if ok_l5 else 'FAIL'}"
    )

    # 3. ALL9_HEALTHY_CLEAN + zero_shift 比对
    r_a9 = run_sched(fb, sched_all9, watch, set(), noise_amp=0.0, noise_hz=0.0, seed=11)
    a9_s, a9_f, a9_sf, a9_ff, a9_info, a9_g = eval_all9_healthy(r_a9, maps)
    key_cols = ("D3", "SC93", "Fall", "SE2_94", "LTM", "SE2_97")
    zero_shift = all(l5_info[k] == a9_info[k] for k in key_cols)
    ok_a9 = a9_s and zero_shift
    log(
        f"    {'3_ALL9_HEALTHY_CLEAN':<24s}: D3={a9_info['D3']} SC93={a9_info['SC93']} Fall={a9_info['Fall']} "
        f"SE2_94={a9_info['SE2_94']} A2_94={a9_info['A2_94_mid']}/{a9_info['A2_94_post']} "
        f"LTM={a9_info['LTM']} SE2_97={a9_info['SE2_97']} A2_97={a9_info['A2_97_late']} "
        f"zero_shift={zero_shift} fail={a9_sf} ({r_a9['dt']:.1f}s)  {'PASS' if ok_a9 else 'FAIL'}"
    )

    # 4. ALL9_FAULT_FIX_CLEAN（九模块全并发下 P93 单槽故障拦截 → t=150 修复解锁）
    r_flt = run_sched(fb, sched_fault, watch, set(), noise_amp=0.0, noise_hz=0.0, seed=11)
    s4_flt, _, g4_flt = eval_indep4(r_flt, maps)
    tm_f = r_flt["times"]
    p93, p94 = maps["P93"], maps["P94"]
    pre_f1 = cnt_win(tm_f[p93["F1"]], 84, T_FIX_SA)
    pre_other = cnt_win(tm_f[p93["F2"]], 0, T_FIX_SA) + cnt_win(tm_f[p93["F3"]], 0, T_FIX_SA) + cnt_win(tm_f[p93["Fall"]], 0, T_FIX_SA)
    pre_se2 = cnt_win(tm_f[p94["SE2"]], 0, T_FIX_SA)
    pre_a2 = cnt_win(tm_f[p94["A2"]], 0, T_FIX_SA)
    post_fall = first_t([t for t in tm_f[p93["Fall"]] if t >= T_FIX_SA])
    post_se2 = first_t([t for t in tm_f[p94["SE2"]] if t >= T_FIX_SA])
    post_a2_late = cnt_win(tm_f[p94["A2"]], LATE_T, STEPS)
    indep4_fail = [k for k, v in s4_flt.items() if not v]
    ok_flt = (
        pre_f1 >= 3 and pre_other == 0 and pre_se2 == 0 and pre_a2 == 0
        and post_fall is not None and post_se2 is not None
        and post_fall < post_se2 and post_a2_late >= 4
        and len(indep4_fail) == 0
    )
    log(
        f"    {'4_ALL9_FAULT_FIX_CLEAN':<24s}: pre(F1={pre_f1},oth={pre_other},SE2/A2={pre_se2}/{pre_a2}) "
        f"post(Fall={post_fall},SE2={post_se2},A2_late={post_a2_late}) indep4_fail={indep4_fail} "
        f"({r_flt['dt']:.1f}s)  {'PASS' if ok_flt else 'FAIL'}"
    )

    # 5. ALL9_AMP004 × 5
    s004_pass, f004_pass = 0, 0
    for sd in SEEDS_004:
        rn = run_sched(fb, sched_all9, watch, set(), noise_amp=0.04, noise_hz=NOISE_HZ, seed=sd)
        sn, fn, sfn, ffn, infn, gln = eval_all9_healthy(rn, maps)
        s004_pass += int(sn)
        f004_pass += int(fn)
        log(
            f"    {f'5_ALL9_AMP004_S{sd}':<24s}: D3={infn['D3']} Fall={infn['Fall']} SE2_94={infn['SE2_94']} "
            f"A2_94={infn['A2_94_mid']}/{infn['A2_94_post']} LTM={infn['LTM']} A2_97={infn['A2_97_late']} "
            f"gl={gln['p92_off']}/{gln['d3_extra']} S={'PASS' if sn else f'FAIL{sfn}'} "
            f"F={'PASS' if fn else f'FAIL{ffn}'} ({rn['dt']:.1f}s)"
        )

    # 6. ALL9_AMP006 × 3（二连击边缘区探针）
    s006_pass, f006_pass = 0, 0
    for sd in SEEDS_006:
        rn = run_sched(fb, sched_all9, watch, set(), noise_amp=0.06, noise_hz=NOISE_HZ, seed=sd)
        sn, fn, sfn, ffn, infn, gln = eval_all9_healthy(rn, maps)
        s006_pass += int(sn)
        f006_pass += int(fn)
        log(
            f"    {f'6_ALL9_AMP006_S{sd}':<24s}: D3={infn['D3']} Fall={infn['Fall']} SE2_94={infn['SE2_94']} "
            f"A2_94={infn['A2_94_mid']}/{infn['A2_94_post']} LTM={infn['LTM']} A2_97={infn['A2_97_late']} "
            f"gl={gln['p92_off']}/{gln['d3_extra']} S={'PASS' if sn else f'FAIL{sfn}'} "
            f"F={'PASS' if fn else f'FAIL{ffn}'} ({rn['dt']:.1f}s)"
        )

    md5_2 = md5_file(w_path)
    md5_ok = (md5_1 == md5_2 == EXPECTED_MD5)
    all_pass = (
        ok_blank and ok_l5 and ok_a9 and ok_flt
        and s004_pass == len(SEEDS_004)
        and md5_ok
    )

    hr()
    log(f"[3] 体检汇总（总耗时 {time.time() - t_all:.1f}s）")
    log(f"    - Clean 4 项（BLANK / LOOP5 / ALL9_HEALTHY+0偏移 / ALL9_FAULT_FIX）: "
        f"{int(ok_blank)+int(ok_l5)+int(ok_a9)+int(ok_flt)}/4 PASS (zero_shift={zero_shift})")
    log(f"    - ALL9 amp=0.04（5 seeds 安全区）   : STRICT {s004_pass}/{len(SEEDS_004)}  FUNC {f004_pass}/{len(SEEDS_004)}")
    log(f"    - ALL9 amp=0.06（3 seeds 边缘探针） : STRICT {s006_pass}/{len(SEEDS_006)}  FUNC {f006_pass}/{len(SEEDS_006)}")
    log(f"    - 只读冻结权重校验                  : nnz={EXPECTED_NNZ:,}, md5_ok={md5_ok} ({md5_2})")
    log(f"    - 最终判定                          : {'ALL PASS' if all_pass else 'FAIL'}")
    hr()
    close_log()
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
