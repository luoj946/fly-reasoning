"""P102（7c）：全脑 AND 门抗噪加固与九套+双闭环回归体检

问题
----
P98 体检精确定位了冻结权重体系的唯一底噪瓶颈：
  - 静息槽/惰性 fabric 单发噪声余量高达 1.0 − v_rest(0.772332) = 0.2277；
  - 但全套九个模块的连续双腿 AND 门（W_AND = 0.103）单腿稳态电位高达 v_ss(0.103) = 0.9428，
    **单发临界余量仅 0.0572**（P99 混合腿 W_MIX = 0.56 单拍峰 0.9403，余量仅 0.0597）；
  - 导致 amp = 0.06 时即刻越过悬崖，引发共享总线写门串扰（idle 暴涨）与 P97 D3 误触 FAIL。

加固方案（0 新增节点、0 新增边、不触碰原生果蝇脑任何边）
--------------------------------------------------------------------
    从 data/fly-data-ltmgate 复制建立 data/fly-data-hardened（nnz 严格保持 25,583,424）：
    仅对反推识别出的九套 fabric（230 设计节点）内部入边做物理抗噪重标定：
      1. W_AND : 0.103 → 0.079
         - 单腿稳态电位：0.9428 → 0.9030，**单发噪声余量 0.0572 → 0.0970（+69.6%）**；
         - 双腿稳态电位：1.0338 > 1.0，静息合击点火 11 拍（≤ WIN=12），单腿预充电合击 7 拍；
      2. W_MIX : 0.56 → 0.45（仅 P99 的 REV→G_P1、REV→G_LTM 2 条边）
         - 单拍脉冲峰：0.9403 → 0.9073，**单发余量 0.0597 → 0.0927（+55.3%）**；
         - 混合腿合击峰：0.9080 + 0.3×0.45 = 1.0430 > 1.0（单拍稳定点火）。

三组验收
--------------------------------------------------------------------
    1. 悬崖对照（加固前 data/fly-data-ltmgate @ amp=0.06）：
       验证加固前在 amp=0.06 下发生相变破裂（idle > 0 或任务失败）。
    2. 加固后底噪扫档（data/fly-data-hardened，noise_hz=1.2）：
       - 三模块二阶闭环 REV2_LTM_RESCUE：扫档 amp ∈ {0.00, 0.02, 0.04, 0.06(seed=11/22), 0.08}；
       - 最脆弱 2 步重选 P100 DELAYED_SUR（E1=E2=OFF, E3=ON）：验证 amp=0.06 下 FAIL=0、idle7=0、SC3=100。
    3. 全量功能回归（data/fly-data-hardened @ amp=0.00）：
       - BLANK（全脑 0）；
       - P90 单槽写 ON 保持 + 中期写 OFF 擦除（验证新 W_AND=0.082 在 WIN=12 写窗内稳定工作）；
       - P101 NO_REV_FAIL（验证未巩固仍三败弃权，与 REV2_LTM_RESCUE 行为分化完整保留）。

判据：对照组确认 amp=0.06 破裂；加固后 amp ≤ 0.06（含双 seed 及 2 步重选）全部 PASS 且休眠回路 0；
      回归全过；nnz=25,583,424；md5 前后一致。日志写入 results/p102_stdout.txt。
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
DSRC = os.path.join(ROOT, "data", "fly-data-ltmgate")           # 源（只读，P90–P101）
DDST = os.path.join(ROOT, "data", "fly-data-hardened")          # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p102_stdout.txt")

STEPS = 320
DRIVE = 25.0
GAIN = 0.3
WIN = 12
T_ZD96 = 35
T_REV1, T_REV2 = 60, 110
T_PHASE2_P101 = 180
T_PHASE2_P100 = 120
MID_LO, MID_HI = 140, 180
LATE_T = 240                            # 末窗 [240, 320) 共 80 拍（适配加固后多级级联延迟）
LATE_N = STEPS - LATE_T
NOISE_HZ = 1.2

W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_AND_OLD = 0.103
W_AND_NEW = 0.079
W_MIX_OLD = 0.56
W_MIX_NEW = 0.45
W_DEC = 0.145
W_F3_FALL = 0.58
W_OR = 1.6
W_NOT_Z = 3.0
W_NOT_INH = -3.2

EXPECTED_NNZ = 25583424

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]
VAL_POS = {"V1": 19, "V2": 12, "V3": 7, "V4": 3}
V_NODE = {k: int(E[p]) for k, p in VAL_POS.items()}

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


def out_wmax(W, node):
    s, e = int(W.indptr[node]), int(W.indptr[node + 1])
    return float(np.abs(W.data[s:e]).max()) if e > s else 0.0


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
    log(f"        加载 {tag} 用时 {time.time() - t0:.1f}s  n={fb.n}  nnz={fb.weights.size:,}")
    return fb


# ────────────────────────────────────────────────────────── 反推九套 fabric（兼容 P100+P101 双桥接边）
def inspect_9_fabrics(W0, chain_set):
    W_csc = W0.tocsc()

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
                if abs(w - W_AND_OLD) < 1e-6 and p not in chain_set:
                    out.add(p)
        return out

    def is_reset_gate(g):
        a, b = int(W0.indptr[g]), int(W0.indptr[g + 1])
        return any(int(W0.indices[k]) in chain_set and abs(float(W0.data[k]) - W_AND_OLD) < 1e-6
                   for k in range(a, b))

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
        if len(sp) == 1 and len(rp) == 0 and len(pres_of(sp[0], W_MIX_OLD)) == 1:
            ltm_cands.append((s0, sp[0]))
    LTM99, G_LTM99 = ltm_cands[0]
    REV99 = pres_of(G_LTM99, W_MIX_OLD)[0]
    P1_99 = pres_of(G_LTM99, W_AND_OLD)[0]
    G_P1_99 = pres_of(P1_99, W_SET)[0]
    STM99 = pres_of(G_P1_99, W_AND_OLD)[0]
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

    # 2. P97（兼容 P101 桥接边 LTM99→SE2）
    fail_cands = []
    for s0 in cands:
        if s0 in p99:
            continue
        sp, rp = pres_of(s0, W_SET), pres_of(s0, W_RST)
        if len(sp) == 1 and len(rp) == 0 and len(pres_of(sp[0], W_AND_OLD)) == 2:
            fail_cands.append((s0, sp[0]))
    FAIL97, D3 = fail_cands[0]
    SC3 = posts_of(D3, W_RST)[0]
    D2 = pres_of(SC3, W_SET)[0]
    SC2 = posts_of(D2, W_RST)[0]
    D1 = pres_of(SC2, W_SET)[0]
    SC1 = posts_of(D1, W_RST)[0]
    NotE1 = [p for p in pres_of(D1, W_AND_OLD) if p != SC1][0]
    NotE2 = [p for p in pres_of(D2, W_AND_OLD) if p != SC2][0]
    NotE3 = [p for p in pres_of(D3, W_AND_OLD) if p != SC3][0]
    ZD97 = pres_of(NotE1, W_NOT_Z)[0]
    SE1, SE2, SE3 = pres_of(NotE1, W_NOT_INH)[0], pres_of(NotE2, W_NOT_INH)[0], pres_of(NotE3, W_NOT_INH)[0]
    A1 = sorted(set(posts_of(SC1, W_AND_OLD)) & set(posts_of(SE1, W_AND_OLD)))[0]
    A2 = sorted(set(posts_of(SC2, W_AND_OLD)) & set(posts_of(SE2, W_AND_OLD)))[0]
    A3 = sorted(set(posts_of(SC3, W_AND_OLD)) & set(posts_of(SE3, W_AND_OLD)))[0]

    p97_map = {
        "SC1": SC1, "SC2": SC2, "SC3": SC3,
        "SE1": SE1, "SE2": SE2, "SE3": SE3,
        "ZD": ZD97, "NotE1": NotE1, "NotE2": NotE2, "NotE3": NotE3,
        "D1": D1, "D2": D2, "D3": D3,
        "A1": A1, "A2": A2, "A3": A3, "FAIL": FAIL97,
    }
    p97 = [SC2, SC3, ZD97, NotE1, NotE2, NotE3, D1, D2, D3, A1, A2, A3, FAIL97]
    for nm, sx in (("C1", SC1), ("E1", SE1), ("E2", SE2), ("E3", SE3)):
        # SE2 除了 SetE2 外还有来自 LTM99 的桥接边，按 pres_of(setx, W_OR)==2 精准选出 Set 节点
        setx = [p for p in pres_of(sx, W_SET) if len(pres_of(p, W_OR)) == 2][0]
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
        if len(sp) == 1 and len(rp) == 0 and len(pres_of(sp[0], W_OR)) == 2:
            sur_w_cands.append((s0, sp[0]))
    p95, p96, p96_map = None, None, None
    for W_n, SUR_n in sur_w_cands:
        xs = sorted(pres_of(SUR_n, W_OR))
        has_fb = any(posts_of(x, W_SET) or posts_of(x, W_RST) for x in xs)
        s_set, not_set, zd_set = set(), set(), set()
        for xn in xs:
            for p in pres_of(xn, W_AND_OLD):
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
            setx = [p for p in pres_of(sx, W_SET) if len(pres_of(p, W_OR)) == 2][0]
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

    # 4. P90–P94
    used = set(p99) | set(p97) | set(p95) | set(p96)
    p90_slots, dual_tri, p94_sx = [], [], []
    for s0 in cands:
        if s0 in used:
            continue
        sp, rp = pres_of(s0, W_SET), pres_of(s0, W_RST)
        if len(sp) == 1 and len(rp) == 1:
            p90_slots.append((s0, sp[0], rp[0]))
        elif len(sp) == 1 and len(rp) == 2:
            dual_tri.append((s0, sp[0], sorted(rp)))
        elif len(sp) == 1 and len(rp) == 3:
            p94_sx.append((s0, sp[0], sorted(rp)))

    S0, Set0, Rst0 = p90_slots[0]
    gS0, gR0 = pres_of(Set0, W_OR), pres_of(Rst0, W_OR)
    sel_s0, sel_r0 = sorted(sel_of(gS0))[0], sorted(sel_of(gR0))[0]
    p90 = [S0, Set0, Rst0] + sorted(gS0) + sorted(gR0) + [sel_s0, sel_r0]
    p90_map = {"S0": S0, "SelS": sel_s0, "SelR": sel_r0}

    SX94, SetX94, rstX_all = p94_sx[0]
    gRX94 = sorted(g for g in rstX_all if is_reset_gate(g))
    D94 = [g for g in rstX_all if not is_reset_gate(g)][0]
    NotE94 = [p for p in pres_of(D94, W_AND_OLD) if p != SX94][0]
    ZD94, SE94 = pres_of(NotE94, W_NOT_Z)[0], pres_of(NotE94, W_NOT_INH)[0]
    A94 = sorted(set(posts_of(SX94, W_AND_OLD)) & set(posts_of(SE94, W_AND_OLD)))[0]

    slot_info = {sx: (setx, grx) for sx, setx, grx in dual_tri}
    slot_info[SX94] = (SetX94, gRX94)
    rem_ids = [sx for sx, _, _ in dual_tri if sx != SE94]
    and_posts = defaultdict(list)
    for sx in rem_ids:
        for p in posts_of(sx, W_AND_OLD):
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
    p91 = [Z91] + [n for sx in p91_s for n in collect_slot(sx, *slot_info[sx])[0]]
    p94 = [ZD94, NotE94, D94, A94, A2_94] + [
        n for sx in ([SX94, SE94] + p94_pair) for n in collect_slot(sx, *slot_info[sx])[0]
    ]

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
        ns = [n for sx in s_ids for n in collect_slot(sx, *slot_info[sx])[0]]
        f_ns = sorted(p for p, pres in pair_ands.items() if set(pres) < set(s_ids))
        fall_n = [p for fn in f_ns for p in posts_of(fn, W_F3_FALL)
                  if any(sx in s_ids for sx in and_posts.get(p, []))][0]
        return ns + f_ns + [fall_n]

    p92, p93 = build_tri(comps[0]), build_tri(comps[1])
    groups = {
        "P90": set(p90), "P91": set(p91), "P92": set(p92), "P93": set(p93),
        "P94": set(p94), "P95": set(p95), "P96": set(p96), "P97": set(p97), "P99": set(p99),
    }
    all_9 = sorted(set().union(*groups.values()))
    if len(all_9) != 230:
        raise RuntimeError(f"九套 fabric 节点总数 {len(all_9)} ≠ 230")
    return groups, p90_map, p99_map, p96_map, p97_map


def harden_weights(W0, all_9_set, p99_map):
    """仅对 230 个设计节点的入边做抗噪重标定：W_AND 0.103→0.082，P99 W_MIX 0.56→0.45。"""
    W = W0.tocsr().copy()
    n_and, n_mix = 0, 0
    mix_targets = {p99_map["G_P1"], p99_map["G_LTM"]}
    rev_node = p99_map["REV"]
    for post in sorted(all_9_set):
        a, b = int(W.indptr[post]), int(W.indptr[post + 1])
        for k in range(a, b):
            pre = int(W.indices[k])
            val = float(W.data[k])
            if abs(val - W_AND_OLD) < 1e-6:
                W.data[k] = np.float32(W_AND_NEW)
                n_and += 1
            elif post in mix_targets and pre == rev_node and abs(val - W_MIX_OLD) < 1e-6:
                W.data[k] = np.float32(W_MIX_NEW)
                n_mix += 1
    assert n_mix == 2, f"预期更新 2 条 W_MIX 边，实际 {n_mix}"
    return W, n_and, n_mix


# ────────────────────────────────────────────────────────── 刺激排程与运行器
def sched_p101(p99, p96, p97, rev_times, e3_on):
    sched = {}
    t_v1 = VAL_POS["V1"]
    sels_on = [p99["SelM_S"], p96["SelP_S"], p96["SelA_S"], p97["SelC1_S"]]
    if e3_on:
        sels_on.append(p97["SelE3_S"])
    for t in range(t_v1, min(t_v1 + WIN, STEPS)):
        sched.setdefault(t, []).append(V_NODE["V1"])
        sched[t].extend(sels_on)
    sched.setdefault(T_ZD96, []).append(p96["ZD"])
    for tr in rev_times:
        sched.setdefault(tr, []).append(p99["REV"])
    t_v4 = T_PHASE2_P101 + VAL_POS["V4"]
    for t in range(t_v4, min(t_v4 + WIN, STEPS)):
        sched.setdefault(t, []).extend([V_NODE["V4"], p96["SelA_R"]])
    return sched


def sched_p100_delayed(p96, p97):
    sched = {}
    t_v1 = VAL_POS["V1"]
    sels_on = [p96["SelP_S"], p96["SelA_S"], p97["SelC1_S"], p97["SelE3_S"]]
    for t in range(t_v1, min(t_v1 + WIN, STEPS)):
        sched.setdefault(t, []).append(V_NODE["V1"])
        sched[t].extend(sels_on)
    sched.setdefault(T_ZD96, []).append(p96["ZD"])
    t_v4 = T_PHASE2_P100 + VAL_POS["V4"]
    for t in range(t_v4, min(t_v4 + WIN, STEPS)):
        sched.setdefault(t, []).extend([V_NODE["V4"], p96["SelA_R"]])
    return sched


def sched_p90_latch(p90):
    sched = {}
    t_v1 = VAL_POS["V1"]
    for t in range(t_v1, min(t_v1 + WIN, STEPS)):
        sched.setdefault(t, []).extend([V_NODE["V1"], p90["SelS"]])
    t_v4 = 160 + VAL_POS["V4"]
    for t in range(t_v4, min(t_v4 + WIN, STEPS)):
        sched.setdefault(t, []).extend([V_NODE["V4"], p90["SelR"]])
    return sched


def run_sched(fb, sched, watch, noise_amp=0.0, noise_hz=0.0, seed=11):
    fb.gain = float(GAIN)
    fb.noise_amp = float(noise_amp)
    fb.noise_hz = float(noise_hz)
    fb.reset(seed=seed)
    wset = set(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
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
            for x in fired.tolist():
                if x in wset:
                    counts[x] += 1
                    if first[x] is None:
                        first[x] = t
                    times[x].append(t)
    return {"counts": counts, "first": first, "times": times, "total": total, "elapsed": time.time() - t0}


def cnt_win(times, node, lo, hi):
    return sum(1 for t in times[node] if lo <= t < hi)


def eval_p101_rescue(r, p99, p96, p97, idle6_set):
    ts, cnt = r["times"], r["counts"]
    idle6 = sum(cnt[n] for n in idle6_set)
    sc1_mid = cnt_win(ts, p97["SC1"], MID_LO, MID_HI)
    zd_mid = cnt_win(ts, p97["ZD"], MID_LO, MID_HI)
    ltm_l = cnt_win(ts, p99["LTM"], LATE_T, STEPS)
    se2_l = cnt_win(ts, p97["SE2"], LATE_T, STEPS)
    sc2_l = cnt_win(ts, p97["SC2"], LATE_T, STEPS)
    a2_l = cnt_win(ts, p97["A2"], LATE_T, STEPS)
    fail_l = cnt_win(ts, p97["FAIL"], LATE_T, STEPS)
    w_l = cnt_win(ts, p96["W"], LATE_T, STEPS)
    ok = (
        sc1_mid == 40 and zd_mid == 0
        and ltm_l == LATE_N and se2_l == LATE_N and sc2_l == LATE_N
        and a2_l >= 4 and fail_l == 0 and w_l == LATE_N and idle6 == 0
    )
    return ok, dict(sc1_mid=sc1_mid, zd_mid=zd_mid, ltm_l=ltm_l, se2_l=se2_l,
                    sc2_l=sc2_l, a2_l=a2_l, fail_l=fail_l, idle6=idle6)


def main():
    init_log(LOG_PATH)
    t_all = time.time()
    hr()
    log("P102（7c）：全脑 AND 门抗噪加固（W_AND 0.103→0.079, W_MIX 0.56→0.45）与十连+双闭环回归体检")
    log(f"源: {DSRC}")
    log(f"目标: {DDST}")
    hr()

    # 1. 复制权重 & 反推九套 fabric & 执行精准抗噪重标定
    if os.path.exists(DDST):
        shutil.rmtree(DDST)
    shutil.copytree(DSRC, DDST)
    W0 = read_W(DDST)
    chain_set = set(E) | set(I_LIST)
    assert W0.nnz == EXPECTED_NNZ

    groups, p90, p99, p96, p97 = inspect_9_fabrics(W0, chain_set)
    all_9_set = set().union(*groups.values())
    idle6_set = set().union(*(groups[k] for k in ("P90", "P91", "P92", "P93", "P94", "P95")))
    idle7_set = idle6_set | groups["P99"]
    idle8_p90 = all_9_set - groups["P90"]
    watch = sorted(chain_set | all_9_set)

    W1, n_and, n_mix = harden_weights(W0, all_9_set, p99)
    assert W1.nnz == EXPECTED_NNZ
    sz = save_W(DDST, W1)
    md5_1 = md5_file(os.path.join(DDST, "weights.npz"))
    log(f"[1/4] 精准抗噪重标定完成（0 新增节点、0 新增边，不触碰原生脑边）:")
    log(f"      更新 W_AND(0.103→0.079)={n_and} 条（单发余量 0.0572→0.0970，+69.6%）")
    log(f"      更新 W_MIX(0.56→0.45)={n_mix} 条（脉冲余量 0.0597→0.0927，+55.3%）")
    log(f"      nnz={W1.nnz:,}  size={sz:,}B  md5={md5_1}")
    del W0, W1
    gc.collect()

    # 2. 对照组：加固前 fly-data-ltmgate 在 amp=0.06 必然越过 0.0572 悬崖破裂
    log("[2/4] 对照基线（加固前 data/fly-data-ltmgate @ amp=0.06, noise_hz=1.2）:")
    fb_old = load_fb(DSRC, "ltmgate(before)")
    r_old = run_sched(fb_old, sched_p101(p99, p96, p97, [T_REV1, T_REV2], False),
                      watch, noise_amp=0.06, noise_hz=NOISE_HZ, seed=11)
    ok_old, st_old = eval_p101_rescue(r_old, p99, p96, p97, idle6_set)
    cliff_confirmed = not ok_old
    log(f"      BEFORE_AMP006 | {'CLIFF_BROKEN (预期)' if cliff_confirmed else 'UNEXPECTED_PASS'} | "
        f"{r_old['elapsed']:.2f}s | mid(SC1={st_old['sc1_mid']},ZD={st_old['zd_mid']}) "
        f"SC2={st_old['sc2_l']} A2={st_old['a2_l']} FAIL={st_old['fail_l']} idle6={st_old['idle6']}")
    del fb_old
    gc.collect()

    # 3. 加固后底噪扫档
    log("[3/4] 加固后底噪扫档（data/fly-data-hardened，noise_hz=1.2）:")
    fb = load_fb(DDST, "hardened(after)")

    all_ok = cliff_confirmed
    sweep_cases = [
        ("RESCUE_AMP000",     0.00, 11, True),
        ("RESCUE_AMP002",     0.02, 11, True),
        ("RESCUE_AMP004",     0.04, 11, True),
        ("RESCUE_AMP006_S11", 0.06, 11, True),
        ("RESCUE_AMP006_S22", 0.06, 22, True),
        ("RESCUE_AMP008_S11", 0.08, 11, False),   # 探测新边界（不计入硬门，观察实测表现）
    ]
    for name, amp, sd, required in sweep_cases:
        r = run_sched(fb, sched_p101(p99, p96, p97, [T_REV1, T_REV2], False),
                      watch, noise_amp=amp, noise_hz=(NOISE_HZ if amp > 0 else 0.0), seed=sd)
        ok, st = eval_p101_rescue(r, p99, p96, p97, idle6_set)
        if required:
            all_ok = all_ok and ok
        tag = "PASS" if ok else ("FAIL" if required else "EDGE_BREAK")
        log(f"  - {name:18s} | {tag:10s} | {r['elapsed']:.2f}s | "
            f"mid(SC1={st['sc1_mid']},ZD={st['zd_mid']}) LTM={st['ltm_l']:3d} SE2={st['se2_l']:3d} "
            f"SC2={st['sc2_l']:3d} A2={st['a2_l']:2d} FAIL={st['fail_l']:3d} | idle6={st['idle6']}")

    # P100 延迟 2 步重选（原 P98 最脆弱路径：amp=0.06 下原会误触 D3→FAIL）
    r_bt2 = run_sched(fb, sched_p100_delayed(p96, p97), watch, noise_amp=0.06, noise_hz=NOISE_HZ, seed=11)
    ts_b, cnt_b = r_bt2["times"], r_bt2["counts"]
    idle7_b = sum(cnt_b[n] for n in idle7_set)
    sc3_b = cnt_win(ts_b, p97["SC3"], LATE_T, STEPS)
    a3_b = cnt_win(ts_b, p97["A3"], LATE_T, STEPS)
    fail_b = cnt_win(ts_b, p97["FAIL"], LATE_T, STEPS)
    ok_bt2 = (sc3_b == LATE_N and a3_b >= 4 and fail_b == 0 and idle7_b == 0)
    all_ok = all_ok and ok_bt2
    log(f"  - {'P100_BT2_AMP006':18s} | {'PASS' if ok_bt2 else 'FAIL':10s} | {r_bt2['elapsed']:.2f}s | "
        f"SC3={sc3_b:3d}/{LATE_N} A3={a3_b:2d} FAIL={fail_b:3d} | idle7={idle7_b}")

    # 4. 加固后无噪回归体检
    log("[4/4] 加固后无噪回归体检（amp=0.00）:")
    # 4a. 空白全脑
    r_blk = run_sched(fb, {}, watch)
    ok_blk = (r_blk["total"] == 0)
    all_ok = all_ok and ok_blk
    log(f"  - {'BLANK':18s} | {'PASS' if ok_blk else 'FAIL':10s} | total={r_blk['total']}")

    # 4b. P90 单槽写 ON 保持 + t=160 写 OFF 擦除
    r_p90 = run_sched(fb, sched_p90_latch(p90), watch)
    s0_mid = cnt_win(r_p90["times"], p90["S0"], 80, 150)
    s0_late = cnt_win(r_p90["times"], p90["S0"], LATE_T, STEPS)
    idle8_p = sum(r_p90["counts"][n] for n in idle8_p90)
    ok_p90 = (s0_mid == 70 and s0_late == 0 and idle8_p == 0)
    all_ok = all_ok and ok_p90
    log(f"  - {'P90_LATCH_REG':18s} | {'PASS' if ok_p90 else 'FAIL':10s} | "
        f"S0_mid={s0_mid}/70 S0_late={s0_late} | idle8={idle8_p}")

    # 4c. P101 NO_REV_FAIL 回归（验证未巩固仍三败弃权）
    r_nf = run_sched(fb, sched_p101(p99, p96, p97, [], False), watch)
    ts_nf, cnt_nf = r_nf["times"], r_nf["counts"]
    idle6_nf = sum(cnt_nf[n] for n in idle6_set)
    ltm_nf = cnt_win(ts_nf, p99["LTM"], LATE_T, STEPS)
    fail_nf = cnt_win(ts_nf, p97["FAIL"], LATE_T, STEPS)
    ok_nf = (ltm_nf == 0 and fail_nf == LATE_N and idle6_nf == 0)
    all_ok = all_ok and ok_nf
    log(f"  - {'P101_NO_REV_FAIL':18s} | {'PASS' if ok_nf else 'FAIL':10s} | "
        f"LTM={ltm_nf:3d} FAIL={fail_nf:3d}/{LATE_N} | idle6={idle6_nf}")

    md5_2 = md5_file(os.path.join(DDST, "weights.npz"))
    md5_ok = (md5_1 == md5_2)
    all_ok = all_ok and md5_ok

    hr()
    log(f"冻结权重校验: md5_1={md5_1}  md5_2={md5_2}  {'PASS' if md5_ok else 'FAIL'}")
    log(f"总耗时: {time.time() - t_all:.1f}s")
    log(f"P102（7c）总验收: {'ALL PASS ✓' if all_ok else 'FAIL ✗'}")
    hr()
    close_log()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
