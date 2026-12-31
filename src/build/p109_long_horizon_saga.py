"""P109（7j）：端到端五阶段长时程剧本压测（只读审计 data/fly-data-diagloop-h2/，STEPS=640）

目标
----
在不修改任何权重（0 改边，只读锁定 data/fly-data-diagloop-h2/，md5 严格校验）的前提下，
将九套冻结认知电路（230 设计节点 + 4 APL 孤立抑制节点 = 234 节点）与 7 条跨模块桥边投入
单次 640 拍（约 P107/P108 时长的 1.7 倍）端到端五阶段连续状态迁移剧本，检验长时程无漂移、
无锁死、无记忆泄露及 amp=0.06 跨 5 seed 严格零毛刺稳定性：

五阶段连续剧本（STEPS = 640，末窗 [560, 640) 共 80 拍）
--------------------------------------------------------------------
  阶段 1（t=19..159）  双故障拦截：
      共享 V1 窗唤醒全脑九模块，其中 P93 初始双槽故障（SA93=OFF, SB93=OFF）；
      t=35 点火 ZD95/ZD96，t=36 同步突变 P95.S2 与 P96.SA → Round 1 失败触发 D3 #1，
      经桥 4/桥 6 置位 SY94=ON、SC93=ON，但 P93 双故障严格静默（F1=F2=F3=Fall=0），
      应急通道 SE2_94=0、A2_94=0 严格拦截。
  阶段 2（t=160..259） 半修仍拦截 + 精准报 F1：
      t=160 仅修复 SB93=ON（SA93 仍 OFF）→ P93 精准独亮 F1 报警（F1>=4, F2=F3=Fall=0），
      SE2_94=0、A2_94=0 依然严格拦截，绝不提前放行。
  阶段 3（t=260..319） 全修解锁应急接管：
      t=260 补修 SA93=ON → P93 触发 F3→Fall → 桥 7 置位 SE2_94=ON，
      与已锁存近 200 拍的 SY94 汇合，A2_94 立即解锁带载上线。
  阶段 4（t=320..529） STM 写入 → 双轮内生巩固 LTM → 硬否决退场：
      t=320 写入 P99.STM；t=340 Round 2 重试触发 D3 #2 → 桥 3 巩固 P1=ON；
      t=400 Round 3 重试触发 D3 #3 → 桥 3 巩固 LTM=ON →
      桥 5 硬否决擦除 SY94=OFF（A2_94 立即退场，严格互斥），桥 2 置位 SE2_97=ON。
  阶段 5（t=530..639） STM 遗忘后二次验证纯 LTM 免疫：
      待 STM 自然衰减归零后，t=530 Round 4 重试 SC1 → 经 SE2_97 直接命中 A2_97，
      D3 绝不再触（d3_post_ltm=0），SY94/A2_94 零反弹，独立 4 模块全程 640 拍零毛刺。

验收矩阵（13 runs，只读 data/fly-data-diagloop-h2/）
--------------------------------------------------------------------
  1. 1_BLANK                  ：amp=0.00, seed=11 → 全脑 640 拍 0 放电
  2. 2_SAGA_LOOP5_ONLY_CLEAN  ：amp=0.00, seed=11 → 仅五模块闭环（idle4+INH_P92=0），全五阶段 PASS
  3. 3_SAGA_ALL9_CLEAN        ：amp=0.00, seed=11 → 九模块全并发，9/9 STRICT PASS 且 zero_shift=True
  4. 4_SAGA_ALL9_AMP004 × 5   ：amp=0.04, seeds=[11,22,33,44,55] → 5/5 STRICT PASS
  5. 5_SAGA_ALL9_AMP006 × 5   ：amp=0.06, seeds=[11,22,33,44,55] → 5/5 STRICT PASS（全零毛刺）

日志写入 results/p109_stdout.txt。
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
DFRZ = os.path.join(ROOT, "data", "fly-data-diagloop-h2")
LOG_PATH = os.path.join(ROOT, "results", "p109_stdout.txt")

STEPS = 640
DRIVE = 25.0
GAIN = 0.3
WIN = 12

# 五阶段关键时间锚点
T_ZD = 35
T_MUT1 = 36                     # 阶段 1：环境突变（P95.S2 & P96.SA 同步擦除）
T_HALF_FIX_SB = 160             # 阶段 2：半修（仅修 P93.SB，SA 仍 OFF）
T_FULL_FIX_SA = 260             # 阶段 3：全修（补修 P93.SA，解锁 Fall→SE2_94→A2_94）
T_STM_WRITE = 355               # 阶段 4：写入 P99.STM（在 T_RETRY2 V1 窗之后，确保覆盖 D3 #2）
T_RETRY2 = 340                  # 阶段 4：Round 2 重试 → D3 #2 (t≈379) → P1=ON
T_RETRY3 = 400                  # 阶段 4：Round 3 重试 → D3 #3 → LTM=ON（硬否决 SY94，置位 SE2_97）
T_RETRY4 = 530                  # 阶段 5：STM 自然遗忘后 Round 4 重试 → 纯 LTM 命中 A2_97
LATE_T = 560                    # 末窗 [560, 640) 共 80 拍
LATE_N = STEPS - LATE_T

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


# ────────────────────────────────────────────────────────── h2 原生解析器（兼容 7 桥 + 4 APL INH）
def find_all_9_modules_h2(W0):
    W_csc = W0.tocsc()
    chain_set = set(E) | set(I_LIST)

    def pres_of(post, w_target):
        a, b = int(W0.indptr[post]), int(W0.indptr[post + 1])
        return [int(W0.indices[k]) for k in range(a, b) if abs(float(W0.data[k]) - w_target) < 1e-6]

    def posts_of(pre, w_target):
        a, b = int(W_csc.indptr[pre]), int(W_csc.indptr[pre + 1])
        return [int(W_csc.indices[k]) for k in range(a, b) if abs(float(W_csc.data[k]) - w_target) < 1e-6]

    def pres_and(post):
        a, b = int(W0.indptr[post]), int(W0.indptr[post + 1])
        return [int(W0.indices[k]) for k in range(a, b) if is_and_weight(float(W0.data[k]))]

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

    # 识别 4 个 APL 抑制节点（出边含 W_SHUNT_INH = -0.090 且入边为 W_OR = 1.6）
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

    # 归类 4 个 APL INH 节点
    inh_map = {}
    for inh in inh_all:
        tgts = set(posts_of(inh, W_SHUNT_INH))
        for k in ("P92", "P93", "P94", "P97"):
            if tgts <= groups[k]:
                inh_map[k] = inh
                break
    assert set(inh_map.keys()) == {"P92", "P93", "P94", "P97"}, f"INH 映射不全: {inh_map}"
    return groups, maps, inh_map


# ────────────────────────────────────────────────────────── 排程与仿真器
def add_write(sched, t0, val_key, sels):
    for t in range(t0, min(t0 + WIN, STEPS)):
        sched.setdefault(t, []).append(V_NODE[val_key])
        sched[t].extend(sels)


def build_saga_sched(maps, all9=True):
    """五阶段长时程剧本排程（STEPS=640）。"""
    p90, p91, p92, p93 = maps["P90"], maps["P91"], maps["P92"], maps["P93"]
    p95, p96, p97, p99 = maps["P95"], maps["P96"], maps["P97"], maps["P99"]
    sched = {}

    # 阶段 1：初始唤醒（P93 双槽故障：SA93=OFF, SB93=OFF；SC93 由桥 6 内生置位）
    sels_init = [p96["SelP_S"], p96["SelA_S"], p97["SelC1_S"]]
    if all9:
        sels_init = [
            p90["Sel0_S"],
            p91["SelA_S"], p91["SelB_S"],
            p92["SelB_S"], p92["SelC_S"],
            p95["Sel1_S"], p95["Sel2_S"],
        ] + sels_init
    add_write(sched, VAL_POS["V1"], "V1", sels_init)

    zd_list = [p96["ZD"]] + ([p95["ZD"]] if all9 else [])
    sched.setdefault(T_ZD, []).extend(zd_list)

    mut_sels = [p96["SelA_R"]] + ([p95["Sel2_R"]] if all9 else [])
    add_write(sched, T_MUT1, "V4", mut_sels)

    # 阶段 2：t=160 半修 SB93（SA93 仍 OFF → 报 F1 且仍拦截，处方通道用 V4）
    add_write(sched, T_HALF_FIX_SB, "V4", [p93["SelB_S"]])

    # 阶段 3：t=260 全修 SA93（解锁 Fall_93 → SE2_94 → A2_94，处方通道用 V4）
    add_write(sched, T_FULL_FIX_SA, "V4", [p93["SelA_S"]])

    # 阶段 4：t=320 写 STM，t=340 Round 2（→P1），t=400 Round 3（→LTM 硬否决 SY94）
    add_write(sched, T_STM_WRITE, "V1", [p99["SelM_S"]])
    add_write(sched, T_RETRY2, "V1", [p97["SelC1_S"]])
    add_write(sched, T_RETRY3, "V1", [p97["SelC1_S"]])

    # 阶段 5：t=530（STM 遗忘后）Round 4 重试（纯 LTM 命中 A2_97，D3 零复发）
    add_write(sched, T_RETRY4, "V1", [p97["SelC1_S"]])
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


# ────────────────────────────────────────────────────────── 五阶段评估函数
def eval_indep4(res, maps):
    tm = res["times"]
    p90, p91, p92, p95 = maps["P90"], maps["P91"], maps["P92"], maps["P95"]
    chk = {}
    chk["P90"] = (cnt_win(tm[p90["S0"]], LATE_T, STEPS) == LATE_N)
    chk["P91"] = (
        cnt_win(tm[p91["SA"]], LATE_T, STEPS) == LATE_N
        and cnt_win(tm[p91["SB"]], LATE_T, STEPS) == LATE_N
        and cnt_win(tm[p91["Z"]], LATE_T, STEPS) >= 4
    )
    p92_gl = len(tm[p92["F2"]]) + len(tm[p92["F3"]]) + len(tm[p92["Fall"]])
    chk["P92"] = (
        len(tm[p92["SA"]]) == 0
        and cnt_win(tm[p92["SB"]], LATE_T, STEPS) == LATE_N
        and cnt_win(tm[p92["SC"]], LATE_T, STEPS) == LATE_N
        and cnt_win(tm[p92["F1"]], LATE_T, STEPS) >= 4
        and p92_gl == 0
    )
    w95_f = first_t(tm[p95["W"]])
    chk["P95"] = (
        w95_f is not None and w95_f > T_MUT1
        and cnt_win(tm[p95["S1"]], LATE_T, STEPS) == LATE_N
        and cnt_win(tm[p95["S2"]], LATE_T, STEPS) == 0
        and cnt_win(tm[p95["W"]], LATE_T, STEPS) == LATE_N
    )
    return chk, p92_gl


def eval_saga_loop5(res, maps):
    p93, p94, p97, p99 = maps["P93"], maps["P94"], maps["P97"], maps["P99"]
    tm = res["times"]

    d3 = tm[p97["D3"]]
    rev = tm[p99["REV"]]
    sc93_f = first_t(tm[p93["SC"]])
    sy_ts = tm[p94["SY"]]
    sy_f = first_t(sy_ts)
    fall_f = first_t(tm[p93["Fall"]])
    se2_94_f = first_t(tm[p94["SE2"]])
    p1_f = first_t(tm[p99["P1"]])
    ltm_f = first_t(tm[p99["LTM"]])
    se2_97_f = first_t(tm[p97["SE2"]])
    stm_l = last_t(tm[p99["STM"]])

    # 阶段 1（双故障 [0, 160)）：P93 全静默，SE2_94/A2_94 严格拦截
    st1_p93_any = (
        cnt_win(tm[p93["F1"]], 0, T_HALF_FIX_SB)
        + cnt_win(tm[p93["F2"]], 0, T_HALF_FIX_SB)
        + cnt_win(tm[p93["F3"]], 0, T_HALF_FIX_SB)
        + cnt_win(tm[p93["Fall"]], 0, T_HALF_FIX_SB)
    )
    st1_blk = cnt_win(tm[p94["SE2"]], 0, T_HALF_FIX_SB) + cnt_win(tm[p94["A2"]], 0, T_HALF_FIX_SB)
    ok_st1 = (
        len(d3) >= 1 and d3[0] < T_HALF_FIX_SB
        and sc93_f == d3[0] + 1 and sy_f == d3[0] + 1
        and st1_p93_any == 0 and st1_blk == 0
    )

    # 阶段 2（半修 [160, 260)）：F1 独亮报警，F2/F3/Fall/SE2_94/A2_94 严格为 0
    st2_f1 = cnt_win(tm[p93["F1"]], T_HALF_FIX_SB, T_FULL_FIX_SA)
    st2_oth = (
        cnt_win(tm[p93["F2"]], T_HALF_FIX_SB, T_FULL_FIX_SA)
        + cnt_win(tm[p93["F3"]], T_HALF_FIX_SB, T_FULL_FIX_SA)
        + cnt_win(tm[p93["Fall"]], T_HALF_FIX_SB, T_FULL_FIX_SA)
        + cnt_win(tm[p94["SE2"]], T_HALF_FIX_SB, T_FULL_FIX_SA)
        + cnt_win(tm[p94["A2"]], T_HALF_FIX_SB, T_FULL_FIX_SA)
    )
    ok_st2 = (st2_f1 >= 4 and st2_oth == 0)

    # 阶段 3（全修 [260, ltm_f]）：Fall 解锁 SE2_94，A2_94 在 LTM 巩固前持续带载上线
    a2_94_ts = tm[p94["A2"]]
    a2_97_ts = tm[p97["A2"]]
    a2_94_mid = cnt_win(a2_94_ts, T_FULL_FIX_SA, ltm_f + 1) if ltm_f is not None else 0
    ok_st3 = (
        fall_f is not None and T_FULL_FIX_SA < fall_f < T_RETRY2
        and se2_94_f == fall_f + 1
        and a2_94_mid >= 4
    )

    # 阶段 4（STM→P1→LTM 硬否决退场，严格互斥）
    a2_94_post = cnt_win(a2_94_ts, ltm_f + 1, STEPS) if ltm_f is not None else -1
    sy_post = cnt_win(sy_ts, ltm_f + 1, STEPS) if ltm_f is not None else -1
    a2_94_last = last_t(a2_94_ts)
    a2_97_first = first_t(a2_97_ts)
    strict_mutex = (
        a2_94_last is not None and a2_97_first is not None and ltm_f is not None
        and a2_94_last <= ltm_f < a2_97_first
    )
    ok_st4 = (
        p1_f is not None and ltm_f is not None and se2_97_f is not None
        and T_RETRY2 < p1_f < T_RETRY3 < ltm_f < T_RETRY4
        and se2_97_f == ltm_f + 1
        and sy_post == 0 and a2_94_post == 0 and strict_mutex
    )

    # 阶段 5（STM 遗忘后 Round 4 纯 LTM 免疫）
    d3_post_ltm = cnt_win(d3, ltm_f + 1, STEPS) if ltm_f is not None else -1
    a2_97_late = cnt_win(a2_97_ts, LATE_T, STEPS)
    ok_st5 = (
        stm_l is not None and stm_l < T_RETRY4
        and cnt_win(tm[p99["STM"]], LATE_T, STEPS) == 0
        and cnt_win(tm[p99["LTM"]], LATE_T, STEPS) == LATE_N
        and cnt_win(tm[p97["SE2"]], LATE_T, STEPS) == LATE_N
        and a2_97_late >= 4
        and d3_post_ltm == 0
    )

    d3_extra = max(0, len(d3) - 3)
    strict_ok = (
        ok_st1 and ok_st2 and ok_st3 and ok_st4 and ok_st5
        and len(d3) == 3 and len(rev) == 3
    )
    info = {
        "D3": d3, "SC93": sc93_f, "st2_f1": st2_f1, "Fall": fall_f, "SE2_94": se2_94_f,
        "P1": p1_f, "LTM": ltm_f, "SE2_97": se2_97_f, "STM_l": stm_l,
        "A2_94": f"{a2_94_mid}/{a2_94_post}", "A2_97": a2_97_late,
        "stages": [ok_st1, ok_st2, ok_st3, ok_st4, ok_st5], "d3_extra": d3_extra,
    }
    return strict_ok, info


def eval_saga_all9(res, maps):
    c4, p92_gl = eval_indep4(res, maps)
    ok5, inf5 = eval_saga_loop5(res, maps)
    c4["SAGA5"] = ok5
    fails = [k for k, v in c4.items() if not v]
    return len(fails) == 0, fails, inf5, p92_gl


def main():
    open_log()
    t_all = time.time()
    hr("=")
    log("P109（7j）：端到端五阶段长时程剧本压测（只读审计 data/fly-data-diagloop-h2/，STEPS=640）")
    log(f"只读权重: {DFRZ}")
    hr("=")

    md5_1 = md5_file(os.path.join(DFRZ, "weights.npz"))
    assert md5_1 == EXPECTED_MD5, f"md5 不匹配: {md5_1} != {EXPECTED_MD5}"
    W0 = read_W(DFRZ)
    assert W0.nnz == EXPECTED_NNZ, f"nnz 不匹配: {W0.nnz} != {EXPECTED_NNZ}"
    groups, maps, inh_map = find_all_9_modules_h2(W0)
    all9 = set().union(*groups.values())
    inh_nodes = set(inh_map.values())
    idle4_set = groups["P90"] | groups["P91"] | groups["P92"] | groups["P95"] | {inh_map["P92"]}
    watch = sorted(all9 | inh_nodes)
    log(f"[1/3] 只读基线校验通过: nnz={W0.nnz:,}  md5={md5_1}  设计节点=230 + APL_INH={inh_map}")
    del W0
    gc.collect()

    os.environ["FLY_DATA"] = DFRZ
    t0 = time.time()
    import flybrain
    fb = flybrain.FlyBrain(device="cpu")
    fb.noise_amp = 0.0
    fb.noise_hz = 0.0
    log(f"      加载 fly-data-diagloop-h2 用时 {time.time() - t0:.2f}s  n={fb.n:,}  nnz={fb.weights.size:,}")

    sched_loop5 = build_saga_sched(maps, all9=False)
    sched_all9 = build_saga_sched(maps, all9=True)
    all_ok = True

    # Clean 3 项基线
    hr()
    log("[2/3] Clean 长时程基线（STEPS=640，amp=0.00，seed=11）:")
    r_blk = run_sched(fb, {}, watch, set(), 0.0, 0.0, 11)
    ok_blk = (r_blk["total"] == 0)
    all_ok &= ok_blk
    log(f"  - {'1_BLANK':24s} | {'PASS' if ok_blk else 'FAIL':6s} | {r_blk['dt']:.2f}s | total={r_blk['total']}")

    r_l5 = run_sched(fb, sched_loop5, watch, idle4_set, 0.0, 0.0, 11)
    ok_l5_s, inf_l5 = eval_saga_loop5(r_l5, maps)
    ok_l5 = ok_l5_s and (r_l5["idle"] == 0)
    all_ok &= ok_l5
    log(
        f"  - {'2_SAGA_LOOP5_CLEAN':24s} | {'PASS' if ok_l5 else 'FAIL':6s} | {r_l5['dt']:.2f}s | "
        f"D3={inf_l5['D3']} F1={inf_l5['st2_f1']} Fall={inf_l5['Fall']} P1={inf_l5['P1']} "
        f"LTM={inf_l5['LTM']} STM_l={inf_l5['STM_l']} A2_94={inf_l5['A2_94']} A2_97={inf_l5['A2_97']} idle4={r_l5['idle']}"
    )

    r_a9 = run_sched(fb, sched_all9, watch, set(), 0.0, 0.0, 11)
    ok_a9_s, f_a9, inf_a9, gl_a9 = eval_saga_all9(r_a9, maps)
    zero_shift = all(
        inf_a9[k] == inf_l5[k]
        for k in ("D3", "SC93", "st2_f1", "Fall", "SE2_94", "P1", "LTM", "SE2_97", "STM_l", "A2_94", "A2_97")
    )
    ok_a9 = ok_a9_s and zero_shift
    all_ok &= ok_a9
    log(
        f"  - {'3_SAGA_ALL9_CLEAN':24s} | {'PASS' if ok_a9 else 'FAIL':6s} | {r_a9['dt']:.2f}s | "
        f"D3={inf_a9['D3']} Fall={inf_a9['Fall']} LTM={inf_a9['LTM']} A2_94={inf_a9['A2_94']} "
        f"A2_97={inf_a9['A2_97']} zero_shift={zero_shift} fail={f_a9}"
    )

    # 跨 5 seed amp=0.04 与 amp=0.06 长时程验收
    hr()
    log("[3/3] 跨 5 seed 长时程噪声验收（STEPS=640，noise_hz=1.2，seeds=[11,22,33,44,55]）:")
    for tag, amp in [("4_SAGA_AMP004", 0.04), ("5_SAGA_AMP006", 0.06)]:
        s_cnt = 0
        for sd in SEEDS_5:
            rn = run_sched(fb, sched_all9, watch, set(), amp, NOISE_HZ, sd)
            sn, fn, infn, gln = eval_saga_all9(rn, maps)
            s_cnt += int(sn)
            all_ok &= sn
            log(
                f"  - {tag}_S{sd:<10d} | {'PASS' if sn else 'FAIL':6s} | {rn['dt']:.2f}s | "
                f"D3={infn['D3']} F1={infn['st2_f1']} Fall={infn['Fall']} P1={infn['P1']} "
                f"LTM={infn['LTM']} STM_l={infn['STM_l']} A2_94={infn['A2_94']} A2_97={infn['A2_97']} "
                f"gl={gln}/{infn['d3_extra']} fail={fn}"
            )
        log(f"    >> {tag} 汇总: STRICT={s_cnt}/5")

    md5_2 = md5_file(os.path.join(DFRZ, "weights.npz"))
    md5_ok = (md5_1 == md5_2)
    all_ok &= md5_ok

    hr("=")
    log(f"只读权重校验: nnz={EXPECTED_NNZ:,}  md5_1={md5_1}  md5_2={md5_2}  {'PASS' if md5_ok else 'FAIL'}")
    log(f"总耗时: {time.time() - t_all:.1f}s")
    log(f"P109（7j）总验收: {'ALL PASS ✓' if all_ok else 'FAIL ✗'}")
    hr("=")
    close_log()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
