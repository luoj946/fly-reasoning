"""P101（7b）：跨 fabric 二阶闭环 —— P99 永久巩固记忆 LTM 内生门控 P97 决策偏好与绝境翻盘

问题
----
P100（7a）用 1 条桥接边 SUR96→ZD97(+60) 打通了「惊讶→重选」的一阶跨模块闭环。
本实验在 data/fly-data-crossloop 基础上，不新增任何池节点（0 新增节点）、不动任何既有
模块内部边，仅再写入 **1 条跨 fabric 单向突触桥接边**：
    LTM99 → SE2_97 (+60.0)
将三套独立认知模块串联为**二阶跨 fabric 因果闭环（P99 巩固 + P96 惊讶 + P97 决策）**：
  「早期学习写入 STM → 仅经二次复习才能跃迁巩固至永久 LTM 并跨模块内生置位 SE2 →
    待所有条件的 STM 均自然消退后（t=180），外部突发环境违背预期触发 P96 惊讶 SUR96 →
    经 P100 桥 1 唤醒 P97 重选 ZD97 →
      - 未巩固（NO_REV / REV1 / LATE_REV，LTM=0 ⇒ SE2=0）：C1 败、C2 亦败，被迫 2 步退回兜底 A3，
        或在无兜底（E3=OFF）时三败弃权 FAIL；
      - 已巩固（REV2_CONSOL，LTM=ON ⇒ SE2=ON）：即使 STM 已于 t=177 消退，LTM 仍支撑 C2 通过，
        1 步直采 A2（更快），且在无兜底绝境下从 FAIL 翻盘为 A2」。

结构（0 新增池节点，仅新增 1 条跨 fabric 桥接边）
--------------------------------------------------------------------
    从 data/fly-data-crossloop 复制到 data/fly-data-ltmgate；
    全脑累计跨模块桥接边 = 2 条：
      - 桥 1（P100）：SUR96 → ZD97 (+60.0)
      - 桥 2（P101）：LTM99 → SE2_97 (+60.0)
    联动激活三套模块：P99(16) + P96(23) + P97(45) = 84 节点；
    其余六套休眠对照：P90(13)+P91(17)+P92(28)+P93(28)+P94(37)+P95(23) = 146 节点（全程惰性 0）。
    nnz = BASE(25,582,997) + 425 (P90–P99) + 1 (P100) + 1 (P101) = 25,583,424。

七道题（同一份冻结 weights.npz，外部绝不直接刺激 ZD97 与 SE2，仅改 P99 复习节奏与 E3 兜底）
----------------------------------------------------------------------
    1. 无复习退回兜底   (NO_REV_FALLBACK)  ：无复习, E3=ON  ⇒ STM(t=73)遗忘, LTM=0, SE2=0 ⇒ t=180突变 2 步退采 A3
    2. 单次复习仍退回   (REV1_FALLBACK)    ：t=60 复习, E3=ON ⇒ STM 延至 t=127 仍遗忘, LTM=0 ⇒ t=180突变仍退采 A3
    3. 过期复习仍退回   (LATE_REV_FALLBACK)：t=95,120 过期复习, E3=ON ⇒ 错过巩固窗, LTM=0 ⇒ t=180突变仍退采 A3
    4. 二次巩固 1 步捷径 (REV2_LTM_SHORTCUT)：t=60,110 复习, E3=ON ⇒ LTM(112)→SE2(113), STM(177)消退后仍 1 步直采 A2
    5. 无复习绝境弃权   (NO_REV_FAIL)      ：无复习, E3=OFF ⇒ LTM=0, SE2=0 ⇒ t=180突变三败弃权 FAIL=100
    6. 二次巩固绝境翻盘 (REV2_LTM_RESCUE)  ：t=60,110 复习, E3=OFF ⇒ 同一绝境靠 LTM→SE2 翻盘直采 A2, FAIL=0
    7. 底噪鲁棒绝境翻盘 (NOISY_LTM_RESCUE) ：同题 6 + 全脑底噪 noise_hz=1.2, amp=0.02 (seed=11) ⇒ 全闭环通过且 idle6=0

判据：七题状态、中窗巡航、STM 消退后行为分化、跨三模块因果时序链全过；md5 前后一致；
      nnz=25,583,424；空白全脑 0；无噪六题链外残余 0；其余六套（P90–P95，146 节点）全程惰性 0。
      日志写入 results/p101_stdout.txt。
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
DSRC = os.path.join(ROOT, "data", "fly-data-crossloop")         # 源（只读，含 P90–P100 共 426 边）
DDST = os.path.join(ROOT, "data", "fly-data-ltmgate")           # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p101_stdout.txt")

STEPS = 320
DRIVE = 25.0
GAIN = 0.3
WIN = 12
T_ZD96 = 35
T_REV1, T_REV2 = 60, 110
T_LATE1, T_LATE2 = 95, 120
T_PHASE2 = 180                          # 在 REV2_CONSOL 的 STM(t=177) 自然消退之后触发环境突变
MID_LO, MID_HI = 140, 180               # 突变前稳态巡航检测窗（40 拍）
LATE_T = 220                            # 末窗 [220, 320) 共 100 拍

W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_AND = 0.103
W_MIX = 0.56
W_DEC = 0.145
W_F3_FALL = 0.58
W_OR = 1.6
W_NOT_Z = 3.0
W_NOT_INH = -3.2

BASE_NNZ = 25582997
PREV_ADD = 27 + 30 + 50 + 50 + 66 + 41 + 43 + 84 + 34 + 1   # 426 (P90–P100)
OUR_ADD = 1                                                  # 1 条跨 fabric 桥接边：LTM99 → SE2_97 (+60)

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


def edge_val(W, pre, post):
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    return float(W.data[s + int(hit[0])]) if len(hit) else None


def add_edges(W, edges):
    coo = W.tocoo()
    add_r = np.asarray([post for pre, post, w in edges], dtype=coo.row.dtype)
    add_c = np.asarray([pre for pre, post, w in edges], dtype=coo.col.dtype)
    add_v = np.asarray([w for pre, post, w in edges], dtype=np.float32)
    out = sparse.coo_matrix(
        (np.concatenate([coo.data.astype(np.float32), add_v]),
         (np.concatenate([coo.row, add_r]), np.concatenate([coo.col, add_c]))),
        shape=W.shape,
    ).tocsr()
    del coo
    gc.collect()
    out.sum_duplicates()
    out.sort_indices()
    return out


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
    s, e = int(fb.indptr[pre]), int(fb.indptr[pre + 1])
    hit = np.where(np.asarray(fb.indices[s:e]) == post)[0]
    return float(fb.weights[s + int(hit[0])]) if len(hit) else None


# ────────────────────────────────────────────────────────── 反推全部九套 fabric（兼容 P100 桥接边）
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
                if abs(w - W_AND) < 1e-6 and p not in chain_set:
                    out.add(p)
        return out

    def is_reset_gate(g):
        a, b = int(W0.indptr[g]), int(W0.indptr[g + 1])
        return any(int(W0.indices[k]) in chain_set and abs(float(W0.data[k]) - W_AND) < 1e-6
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
        if len(sp) == 1 and len(rp) == 0 and len(pres_of(sp[0], W_MIX)) == 1:
            ltm_cands.append((s0, sp[0]))
    LTM99, G_LTM99 = ltm_cands[0]
    REV99 = pres_of(G_LTM99, W_MIX)[0]
    P1_99 = pres_of(G_LTM99, W_AND)[0]
    G_P1_99 = pres_of(P1_99, W_SET)[0]
    STM99 = pres_of(G_P1_99, W_AND)[0]
    t_nodes = sorted(posts_of(REV99, W_RST))
    T1_99 = posts_of(STM99, W_DEC)[0]
    T2_99 = posts_of(T1_99, W_DEC)[0]
    T3_99 = posts_of(T2_99, W_DEC)[0]
    assert set(t_nodes) == {T1_99, T2_99, T3_99}
    stm_ns, sel_m_s, sel_m_r = collect_slot(
        STM99, pres_of(STM99, W_SET)[0],
        sorted(g for g in pres_of(STM99, W_RST) if is_reset_gate(g)),
    )
    p99 = sorted(set(stm_ns + [REV99, T1_99, T2_99, T3_99, G_P1_99, P1_99, G_LTM99, LTM99]))
    assert len(p99) == 16
    p99_map = {
        "STM": STM99, "REV": REV99, "T1": T1_99, "T2": T2_99, "T3": T3_99,
        "G_P1": G_P1_99, "P1": P1_99, "G_LTM": G_LTM99, "LTM": LTM99,
        "SelM_S": sel_m_s, "SelM_R": sel_m_r,
    }

    # 2. P97（先识别出 ZD97，防止 P100 桥接边 SUR96→ZD97 让 ZD97 混入 sur_w_cands）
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
        ns, sel_s, sel_r = collect_slot(sx, pres_of(sx, W_SET)[0],
                                        sorted(g for g in pres_of(sx, W_RST) if is_reset_gate(g)))
        p97 += ns
        p97_map[f"Sel{nm}_S"] = sel_s
        p97_map[f"Sel{nm}_R"] = sel_r

    # 3. P95 & P96（排除 ZD97）
    sur_w_cands = []
    for s0 in cands:
        if s0 in p99 or s0 == ZD97:
            continue
        sp, rp = pres_of(s0, W_SET), pres_of(s0, W_RST)
        if len(sp) == 1 and len(rp) == 0 and len(pres_of(sp[0], W_OR)) == 2:
            sur_w_cands.append((s0, sp[0]))
    assert len(sur_w_cands) == 2

    p95, p96, p96_map = None, None, None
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
            NotP = [p for p in not_set if pres_of(p, W_NOT_INH)[0] == SP][0]
            NotA = [p for p in not_set if pres_of(p, W_NOT_INH)[0] == SA][0]
            p96_map = {
                "SP": SP, "SA": SA, "ZD": zd_n,
                "NotP": NotP, "NotA": NotA, "X1": X1, "X2": X2, "SUR": SUR_n, "W": W_n,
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
    p90 = [S0, Set0, Rst0] + sorted(gS0) + sorted(gR0) + sorted(sel_of(gS0)) + sorted(sel_of(gR0))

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
    return groups, p99_map, p96_map, p97_map


# ────────────────────────────────────────────────────────── 刺激排程与运行器
def build_sched(p99, p96, p97, rev_times, e3_on):
    """三模块二阶闭环刺激表：外部绝不直接刺激 ZD97 与 SE2。"""
    sched = {}
    # 1. t=19..30（V1 窗口）：同步写入 STM=ON、SP=ON、SA=ON、SC1=ON 及可选 SE3=ON（绝不写 SE2）
    t_v1 = VAL_POS["V1"]
    sels_on = [p99["SelM_S"], p96["SelP_S"], p96["SelA_S"], p97["SelC1_S"]]
    if e3_on:
        sels_on.append(p97["SelE3_S"])
    for t in range(t_v1, min(t_v1 + WIN, STEPS)):
        sched.setdefault(t, []).append(V_NODE["V1"])
        sched[t].extend(sels_on)

    # 2. t=35：仅点火 P96 常驱动 ZD96（绝不刺激 ZD97）
    sched.setdefault(T_ZD96, []).append(p96["ZD"])

    # 3. P99 复习单拍脉冲
    for tr in rev_times:
        sched.setdefault(tr, []).append(p99["REV"])

    # 4. t=180（所有条件 STM 均已消退之后）：仅翻转 P96 的 SA=OFF（经 V4 + SelA_R）
    t_v4 = T_PHASE2 + VAL_POS["V4"]
    for t in range(t_v4, min(t_v4 + WIN, STEPS)):
        sched.setdefault(t, []).extend([V_NODE["V4"], p96["SelA_R"]])
    return sched


def run_sched(fb, sched, watch, noise_amp=0.0, noise_hz=0.0, seed=11):
    fb.gain = float(GAIN)
    fb.noise_amp = float(noise_amp)
    fb.noise_hz = float(noise_hz)
    fb.reset(seed=seed)
    wset = set(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    last = defaultdict(lambda: None)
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
                    last[x] = t
                    times[x].append(t)
    return {
        "counts": counts, "first": first, "last": last, "times": times,
        "total": total, "elapsed": time.time() - t0,
    }


def cnt_win(times, node, lo, hi):
    return sum(1 for t in times[node] if lo <= t < hi)


def main():
    init_log(LOG_PATH)
    t_all = time.time()
    hr()
    log("P101（7b）：跨 fabric 二阶闭环 —— P99 永久巩固记忆 LTM 内生门控 P97 决策偏好与绝境翻盘")
    log(f"源: {DSRC}")
    log(f"目标: {DDST}")
    hr()

    # 1. 复制数据目录 & 读取权重
    if os.path.exists(DDST):
        shutil.rmtree(DDST)
    shutil.copytree(DSRC, DDST)
    W0 = read_W(DDST)
    chain_set = set(E) | set(I_LIST)
    log(f"[1/5] 复制权重完成: shape={W0.shape}  nnz={W0.nnz:,}  (预期 BASE+426={BASE_NNZ + PREV_ADD:,})")
    assert W0.nnz == BASE_NNZ + PREV_ADD

    # 2. 反推九套 fabric 并验证桥 1、写入桥 2
    groups, p99, p96, p97 = inspect_9_fabrics(W0, chain_set)
    idle6_names = ("P90", "P91", "P92", "P93", "P94", "P95")
    idle6_set = set().union(*(groups[k] for k in idle6_names))
    assert len(idle6_set) == 146
    log(f"[2/5] 反推九套 fabric 成功（230 节点）: 联动 P99(16)+P96(23)+P97(45)=84，休眠六套({len(idle6_set)} 节点)")
    log(f"      P99 关键节点: STM={p99['STM']} REV={p99['REV']} T3={p99['T3']} P1={p99['P1']} LTM={p99['LTM']}")
    log(f"      P96 关键节点: SP={p96['SP']} SA={p96['SA']} SUR={p96['SUR']} W={p96['W']}")
    log(f"      P97 关键节点: SC1={p97['SC1']} SC2={p97['SC2']} SC3={p97['SC3']} SE2={p97['SE2']} "
        f"ZD={p97['ZD']} D1={p97['D1']} D2={p97['D2']} D3={p97['D3']} A2={p97['A2']} A3={p97['A3']} FAIL={p97['FAIL']}")

    # 验证桥 1（P100）存在且桥 2（P101）原本不存在
    assert abs(edge_val(W0, p96["SUR"], p97["ZD"]) - W_SET) < 1e-5, "P100 桥 1 缺失！"
    assert edge_val(W0, p99["LTM"], p97["SE2"]) is None, "P101 桥 2 已存在！"

    W1 = add_edges(W0, [(p99["LTM"], p97["SE2"], W_SET)])
    assert W1.nnz == BASE_NNZ + PREV_ADD + OUR_ADD
    sz = save_W(DDST, W1)
    md5_1 = md5_file(os.path.join(DDST, "weights.npz"))
    log(f"[3/5] 写入第 2 条跨 fabric 桥接边 LTM99({p99['LTM']}) → SE2_97({p97['SE2']}) (+60.0)")
    log(f"      nnz={W1.nnz:,} (BASE+426+1={BASE_NNZ + PREV_ADD + OUR_ADD:,})  size={sz:,}B  md5={md5_1}")
    del W0, W1
    gc.collect()

    # 3. 载入 FlyBrain 并验证双桥接边
    fb = load_fb(DDST, "ltmgate")
    assert abs(fb_edge(fb, p97["ZD"], p96["SUR"]) - W_SET) < 1e-5
    assert abs(fb_edge(fb, p97["SE2"], p99["LTM"]) - W_SET) < 1e-5
    assert fb.weights.size == BASE_NNZ + PREV_ADD + OUR_ADD

    watch = sorted(chain_set | set().union(*groups.values()))
    active_union = chain_set | groups["P99"] | groups["P96"] | groups["P97"]

    # 4. 空白全脑检验
    r_blank = run_sched(fb, {}, watch)
    blank_ok = (r_blank["total"] == 0)
    log(f"[4/5] 空白全脑检验: total={r_blank['total']}  {'PASS' if blank_ok else 'FAIL'}")

    # 5. 七道跨三模块二阶闭环验收题
    log("[5/5] 运行七道三模块二阶闭环验收题（外部绝不直接刺激 ZD97 与 SE2）...")
    cases = [
        ("NO_REV_FALLBACK",   [],                 True,  0.00, 0.0, "A3"),
        ("REV1_FALLBACK",     [T_REV1],           True,  0.00, 0.0, "A3"),
        ("LATE_REV_FALLBACK", [T_LATE1, T_LATE2], True,  0.00, 0.0, "A3"),
        ("REV2_LTM_SHORTCUT", [T_REV1, T_REV2],   True,  0.00, 0.0, "A2"),
        ("NO_REV_FAIL",       [],                 False, 0.00, 0.0, "FAIL"),
        ("REV2_LTM_RESCUE",   [T_REV1, T_REV2],   False, 0.00, 0.0, "A2"),
        ("NOISY_LTM_RESCUE",  [T_REV1, T_REV2],   False, 0.02, 1.2, "A2"),
    ]

    all_ok = blank_ok
    deltas = {}
    summary = []

    for name, rev_ts, e3_on, n_amp, n_hz, expect in cases:
        sched = build_sched(p99, p96, p97, rev_ts, e3_on)
        r = run_sched(fb, sched, watch, noise_amp=n_amp, noise_hz=n_hz, seed=11)
        ts, fst, lst, cnt = r["times"], r["first"], r["last"], r["counts"]

        idle6_tot = sum(cnt[n] for n in idle6_set)
        active_tot = sum(cnt[n] for n in active_union)
        resid = r["total"] - active_tot - idle6_tot

        # 突变前中窗 [140, 180) 稳态巡航
        sc1_mid = cnt_win(ts, p97["SC1"], MID_LO, MID_HI)
        zd97_mid = cnt_win(ts, p97["ZD"], MID_LO, MID_HI)
        sur_mid = cnt_win(ts, p96["SUR"], MID_LO, MID_HI)

        # t=180 突变时刻及之后 STM 应已完全消退
        stm_post = cnt_win(ts, p99["STM"], T_PHASE2, STEPS)

        # 末窗 [220, 320)
        ltm_l = cnt_win(ts, p99["LTM"], LATE_T, STEPS)
        se2_l = cnt_win(ts, p97["SE2"], LATE_T, STEPS)
        sp_l = cnt_win(ts, p96["SP"], LATE_T, STEPS)
        sa_l = cnt_win(ts, p96["SA"], LATE_T, STEPS)
        sur_l = cnt_win(ts, p96["SUR"], LATE_T, STEPS)
        w_l = cnt_win(ts, p96["W"], LATE_T, STEPS)
        sc1_l = cnt_win(ts, p97["SC1"], LATE_T, STEPS)
        sc2_l = cnt_win(ts, p97["SC2"], LATE_T, STEPS)
        sc3_l = cnt_win(ts, p97["SC3"], LATE_T, STEPS)
        a2_l = cnt_win(ts, p97["A2"], LATE_T, STEPS)
        a3_l = cnt_win(ts, p97["A3"], LATE_T, STEPS)
        fail_l = cnt_win(ts, p97["FAIL"], LATE_T, STEPS)

        t_sur = fst[p96["SUR"]]
        t_zd = fst[p97["ZD"]]
        t_d1 = fst[p97["D1"]]
        t_d2 = fst[p97["D2"]]
        t_d3 = fst[p97["D3"]]
        t_sc2 = fst[p97["SC2"]]
        t_sc3 = fst[p97["SC3"]]
        t_a2 = fst[p97["A2"]]
        t_a3 = fst[p97["A3"]]
        t_fail = fst[p97["FAIL"]]
        t_ltm = fst[p99["LTM"]]
        t_se2 = fst[p97["SE2"]]
        t_stm_end = lst[p99["STM"]]

        common_ok = (
            sc1_mid == 40 and zd97_mid == 0 and sur_mid == 0
            and stm_post == 0
            and sp_l == 0 and sa_l == 0 and sur_l == 0 and w_l == 100
            and idle6_tot == 0
            and (resid == 0 if n_amp == 0.0 else True)
        )

        if expect == "A2":
            order_ok = (
                None not in (t_ltm, t_se2, t_sur, t_zd, t_d1, t_sc2, t_a2)
                and t_ltm < t_se2 < T_PHASE2 < t_sur < t_zd < t_d1 < t_sc2 < t_a2
            )
            ok = (
                common_ok and order_ok
                and ltm_l == 100 and se2_l == 100
                and sc1_l == 0 and sc2_l == 100 and sc3_l == 0
                and a2_l >= 7 and a3_l == 0 and fail_l == 0
                and cnt[p97["D2"]] == 0 and cnt[p97["D3"]] == 0
            )
            delta = (t_a2 - t_sur) if (t_a2 is not None and t_sur is not None) else -1
            deltas[name] = delta
            chain_str = (
                f"LTM({t_ltm})→SE2({t_se2}) | STM消退({t_stm_end}) < t=180突变 → "
                f"SUR({t_sur})→ZD97({t_zd})→D1({t_d1})→SC2({t_sc2})→A2({t_a2}) [Δ={delta}]"
            )
        elif expect == "A3":
            order_ok = (
                None not in (t_sur, t_zd, t_d1, t_d2, t_sc3, t_a3)
                and T_PHASE2 < t_sur < t_zd < t_d1 < t_d2 < t_sc3 < t_a3
            )
            ok = (
                common_ok and order_ok
                and ltm_l == 0 and se2_l == 0 and cnt[p99["LTM"]] == 0 and cnt[p97["SE2"]] == 0
                and sc1_l == 0 and sc2_l == 0 and sc3_l == 100
                and a2_l == 0 and a3_l >= 7 and fail_l == 0
                and cnt[p97["D3"]] == 0
            )
            delta = (t_a3 - t_sur) if (t_a3 is not None and t_sur is not None) else -1
            deltas[name] = delta
            chain_str = (
                f"LTM=0,SE2=0 | STM消退({t_stm_end}) < t=180突变 → "
                f"SUR({t_sur})→ZD97({t_zd})→D1({t_d1})→D2({t_d2})→SC3({t_sc3})→A3({t_a3}) [Δ={delta}]"
            )
        else:  # FAIL
            order_ok = (
                None not in (t_sur, t_zd, t_d1, t_d2, t_d3, t_fail)
                and T_PHASE2 < t_sur < t_zd < t_d1 < t_d2 < t_d3 < t_fail
            )
            ok = (
                common_ok and order_ok
                and ltm_l == 0 and se2_l == 0 and cnt[p99["LTM"]] == 0 and cnt[p97["SE2"]] == 0
                and sc1_l == 0 and sc2_l == 0 and sc3_l == 0
                and a2_l == 0 and a3_l == 0 and fail_l == 100
            )
            delta = (t_fail - t_sur) if (t_fail is not None and t_sur is not None) else -1
            deltas[name] = delta
            chain_str = (
                f"LTM=0,SE2=0 | STM消退({t_stm_end}) < t=180突变 → "
                f"SUR({t_sur})→ZD97({t_zd})→D1({t_d1})→D2({t_d2})→D3({t_d3})→FAIL({t_fail}) [Δ={delta}]"
            )

        all_ok = all_ok and ok
        summary.append((name, ok, expect, ltm_l, se2_l, sc2_l, sc3_l, a2_l, a3_l, fail_l, idle6_tot, resid, chain_str))
        log(f"  - {name:18s} | {'PASS' if ok else 'FAIL'} | {r['elapsed']:.2f}s | "
            f"mid(SC1={sc1_mid},ZD97={zd97_mid}) stm_post={stm_post} | "
            f"LTM={ltm_l:3d} SE2={se2_l:3d} SC2={sc2_l:3d} SC3={sc3_l:3d} "
            f"A2={a2_l:2d} A3={a3_l:2d} FAIL={fail_l:3d} | idle6={idle6_tot} resid={resid}")
        log(f"    时序: {chain_str}")

    # 速度优势梯度校验：已巩固 1 步直采 A2 < 未巩固 2 步退采 A3 < 未巩固三败 FAIL
    grad_ok = (
        deltas.get("REV2_LTM_SHORTCUT", 999) < deltas.get("NO_REV_FALLBACK", -1)
        and deltas.get("REV2_LTM_SHORTCUT", 999) < deltas.get("REV1_FALLBACK", -1)
        and deltas.get("NO_REV_FALLBACK", 999) < deltas.get("NO_REV_FAIL", -1)
    )
    all_ok = all_ok and grad_ok

    md5_2 = md5_file(os.path.join(DDST, "weights.npz"))
    md5_ok = (md5_1 == md5_2)
    all_ok = all_ok and md5_ok

    hr()
    log(f"巩固加速梯度: Δ(REV2→A2)={deltas.get('REV2_LTM_SHORTCUT')} < "
        f"Δ(NO_REV→A3)={deltas.get('NO_REV_FALLBACK')} < "
        f"Δ(NO_REV→FAIL)={deltas.get('NO_REV_FAIL')}  {'PASS' if grad_ok else 'FAIL'}")
    log(f"冻结权重校验: md5_1={md5_1}  md5_2={md5_2}  {'PASS' if md5_ok else 'FAIL'}")
    log(f"总耗时: {time.time() - t_all:.1f}s")
    log(f"P101（7b）总验收: {'ALL PASS ✓' if all_ok else 'FAIL ✗'}")
    hr()
    close_log()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
