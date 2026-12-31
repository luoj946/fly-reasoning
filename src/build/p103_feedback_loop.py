"""P103（7d）：三阶反向反馈自愈闭环 —— P97 受挫脉冲 D3 反向驱动 P99 内生巩固并二次绝境翻盘

问题
----
P100–P102 在冻结权重体系上建成了单向二阶跨 fabric 闭环（SUR96→ZD97, LTM99→SE2_97）并完成
抗噪加固（W_AND 0.103→0.079, W_MIX 0.56→0.45，安全底噪上限 amp=0.06）。
本实验在抗噪基线 data/fly-data-hardened 基础上，不新增任何节点（0 新增节点）、不动任何既有
模块内部边，仅再写入 **1 条跨 fabric 反向桥接边**：
    D3_97(63288) → REV99(140362) (+60.0)
将三个独立认知模块闭合为**真正的三阶反馈环路（P96 → P97 → P99 → P97）**：
  - 为何用 D3 而非自锁槽 FAIL？
    D3 点火瞬间经 D3→SC3(-60) 立刻切断自身输入腿，天然形成严格的**单拍脉冲**；
    在抗噪版 W_MIX=0.45 下，REV99 单拍脉冲对 G_P1/G_LTM 的单腿峰仅 0.9073 < 1.0，
    彻底杜绝「STM 已遗忘后仍无记忆伪巩固」的幻觉风险；
  - 闭环涌现行为（全程 0 外部 REV、0 外部 SE2、0 外部 ZD97 刺激）：
    1. 第 1 轮受挫（STM 尚存）：环境突变触发 SUR96→ZD97，三败触发第 1 次 D3 单拍脉冲
       → 经桥 3 内生敲响 REV99 → 复位 T1/T2/T3 续命 STM 并置位预巩固态 P1（LTM 仍为 0）；
    2. 第 2 轮受挫（STM 续命窗内重试 SC1）：再次三败触发第 2 次 D3 脉冲
       → 经桥 3 二次敲响 REV99 → 与 P1 合击 G_LTM，全内生跃迁为永久记忆 LTM99
       → 经桥 2（LTM99→SE2_97）内生置位 SE2_97；
    3. 第 3 轮绝境翻盘（待 STM 完全自然遗忘后重试 SC1）：尽管 STM 已归零，LTM 支撑的 SE2
       依然在线，决策 1 步停在 SC2 并持续点火 A2，且 D3=0（彻底自愈，不再受挫）。

结构（0 新增池节点，仅新增 1 条跨 fabric 反向桥接边）
--------------------------------------------------------------------
    从 data/fly-data-hardened 复制到 data/fly-data-feedback；
    全脑累计跨模块桥接边 = 3 条（形成闭合三阶环路）：
      - 桥 1（P100）：SUR96 → ZD97 (+60.0)
      - 桥 2（P101）：LTM99 → SE2_97 (+60.0)
      - 桥 3（P103）：D3_97 → REV99 (+60.0)
    联动激活三套模块：P99(16) + P96(23) + P97(45) = 84 节点；
    其余六套休眠对照：P90–P95 共 146 节点（全程惰性 0）。
    nnz = 25,583,424 (hardened) + 1 (P103) = 25,583,425。

八道验收题（同一份冻结 weights.npz）
--------------------------------------------------------------------
    1. DOUBLE_FAIL_SELF_HEAL ：纯内生「吃二堑长一智」三阶自愈闭环（0 外部 REV/SE2/ZD97）
    2. SINGLE_FAIL_NO_LTM    ：单次受挫只续命 STM + 拉起 P1，未二次受挫则不生成 LTM，遗忘后重试仍败
    3. LATE_FAIL_NO_STM      ：STM 自然遗忘后才受挫（两轮 D3）→ 零伪巩固（P1=0, LTM=0, SE2=0, A2=0）
    4. PRE_REV_PLUS_ONE_FAIL ：1 次外部预习 + 1 次受挫内生脉冲等价叠加 → 巩固 LTM 并在遗忘后翻盘 A2
    5. NO_FAIL_NO_REV        ：有兜底 E3=ON 退采 A3 → D3=0, REV=0, P1=0, LTM=0（无错零误触）
    6. NOISY_SELF_HEAL_S11   ：题 1 + 全脑底噪 amp=0.06, noise_hz=1.2, seed=11 → 闭环通过且 idle6=0
    7. NOISY_SELF_HEAL_S22   ：题 1 + 全脑底噪 amp=0.06, noise_hz=1.2, seed=22 → 闭环通过且 idle6=0
    8. BLANK                 ：零刺激对照 → 全脑 0 放电

判据：八题全过；三阶因果时序链严格递增；无记忆零伪巩固；amp=0.06 双 seed 通过且 idle6=0；
      nnz=25,583,425；md5 前后一致。日志写入 results/p103_stdout.txt。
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
DSRC = os.path.join(ROOT, "data", "fly-data-hardened")          # 源（只读，P90–P102 抗噪基线）
DDST = os.path.join(ROOT, "data", "fly-data-feedback")          # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p103_stdout.txt")

STEPS = 380
DRIVE = 25.0
GAIN = 0.3
WIN = 12
T_ZD96 = 35
T_MUT1 = 36                             # Round 1 环境突变（V4 擦除 SA96）
T_STM_WRITE = 50                        # 写入 STM99（t≈61 点亮，无复习时约 t≈105 自然遗忘，给 amp=0.06 留足余量）
T_RETRY2 = 92                           # Round 2 重试 SC1（落在 Round 1 D3 续命窗内）
T_RETRY3 = 230                          # Round 3 重试 SC1（落在 STM 彻底自然遗忘之后）
LATE_T = 300                            # 末窗 [300, 380) 共 80 拍
LATE_N = STEPS - LATE_T
NOISE_HZ = 1.2
NOISE_AMP = 0.06

W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_AND = 0.079                           # 抗噪加固后权重
W_MIX = 0.45                            # 抗噪加固后权重
W_DEC = 0.145
W_F3_FALL = 0.58
W_OR = 1.6
W_NOT_Z = 3.0
W_NOT_INH = -3.2

PREV_NNZ = 25583424
OUR_ADD = 1
EXPECTED_NNZ = PREV_NNZ + OUR_ADD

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


def hr(ch="=", n=108):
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
    log(f"        加载 {tag} 用时 {time.time() - t0:.1f}s  n={fb.n}  nnz={fb.weights.size:,}")
    return fb


# ────────────────────────────────────────────────────────── 反推九套 fabric（基于抗噪版 W_AND=0.079, W_MIX=0.45）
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


# ────────────────────────────────────────────────────────── 刺激排程与仿真器
def add_write(sched, t0, val_key, sels):
    for t in range(t0, min(t0 + WIN, STEPS)):
        sched.setdefault(t, []).append(V_NODE[val_key])
        sched[t].extend(sels)


def build_sched(p99, p96, p97, *, t_stm=T_STM_WRITE, t_mut=T_MUT1,
                retry_times=(), ext_revs=(), e3_on=False):
    """通用排程：外部绝不触碰 ZD97 与 SE2；通过突变时刻/重试时刻/是否预习/是否兜底分化八题。"""
    sched = {}
    sels_init = [p96["SelP_S"], p96["SelA_S"], p97["SelC1_S"]]
    if e3_on:
        sels_init.append(p97["SelE3_S"])
    add_write(sched, VAL_POS["V1"], "V1", sels_init)
    if t_stm is not None:
        add_write(sched, t_stm, "V1", [p99["SelM_S"]])
    sched.setdefault(T_ZD96, []).append(p96["ZD"])
    for tr in ext_revs:
        sched.setdefault(tr, []).append(p99["REV"])
    if t_mut is not None:
        add_write(sched, t_mut, "V4", [p96["SelA_R"]])
    for t_r in retry_times:
        add_write(sched, t_r, "V1", [p97["SelC1_S"]])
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
        "counts": counts, "first": first, "last": last,
        "times": times, "total": total, "elapsed": time.time() - t0,
    }


def cnt_win(times, node, lo, hi):
    return sum(1 for t in times[node] if lo <= t < hi)


def main():
    init_log(LOG_PATH)
    t_all = time.time()
    hr()
    log("P103（7d）：三阶反向反馈自愈闭环 —— 1 边 D3_97→REV99(+60) 闭合 P96→P97→P99→P97")
    log(f"源: {DSRC}")
    log(f"目标: {DDST}")
    hr()

    # 1. 复制抗噪基线 & 反推九套 fabric & 写入 1 条反向桥接边
    if os.path.exists(DDST):
        shutil.rmtree(DDST)
    shutil.copytree(DSRC, DDST)
    W0 = read_W(DDST)
    chain_set = set(E) | set(I_LIST)
    assert W0.nnz == PREV_NNZ, f"源 nnz={W0.nnz} ≠ {PREV_NNZ}"

    groups, p99, p96, p97 = inspect_9_fabrics(W0, chain_set)
    all_9_set = set().union(*groups.values())
    idle6_set = set().union(*(groups[k] for k in ("P90", "P91", "P92", "P93", "P94", "P95")))
    watch = sorted(chain_set | all_9_set)

    D3_97 = p97["D3"]
    REV99 = p99["REV"]
    assert edge_val(W0, D3_97, REV99) is None, "D3_97→REV99 已有旧边"
    assert edge_val(W0, p96["SUR"], p97["ZD"]) == W_SET, "缺少 P100 桥 1"
    assert edge_val(W0, p99["LTM"], p97["SE2"]) == W_SET, "缺少 P101 桥 2"

    W1 = add_edges(W0, [(D3_97, REV99, W_SET)])
    assert W1.nnz == EXPECTED_NNZ, f"新 nnz={W1.nnz} ≠ {EXPECTED_NNZ}"
    sz = save_W(DDST, W1)
    md5_1 = md5_file(os.path.join(DDST, "weights.npz"))
    log(f"[1] 写入反向桥 3: D3_97({D3_97}) → REV99({REV99}) (+{W_SET})")
    log(f"    nnz = {W1.nnz:,} (Δ=+{W1.nnz - W0.nnz}), size={sz / 1e6:.1f} MB, md5_1={md5_1}")
    log(f"    三阶闭合环路: SUR96({p96['SUR']})→ZD97({p97['ZD']}) → ... → D3_97({D3_97})→REV99({REV99}) "
        f"→ ... → LTM99({p99['LTM']})→SE2_97({p97['SE2']})")

    del W0, W1
    gc.collect()

    # 2. 加载冻结脑并执行八道验收题
    fb = load_fb(DDST, "data/fly-data-feedback")
    hr("-")
    log("[2] 八道验收题（STEPS=380，末窗 [300, 380) 共 80 拍，外部绝不直接刺激 ZD97 与 SE2）")
    hr("-")

    cases = [
        ("1_DOUBLE_FAIL_SELF_HEAL",
         build_sched(p99, p96, p97, t_stm=T_STM_WRITE, t_mut=T_MUT1, retry_times=(T_RETRY2, T_RETRY3)),
         0.0, 0.0, 11),
        ("2_SINGLE_FAIL_NO_LTM",
         build_sched(p99, p96, p97, t_stm=T_STM_WRITE, t_mut=T_MUT1, retry_times=(T_RETRY3,)),
         0.0, 0.0, 11),
        ("3_LATE_FAIL_NO_STM",
         build_sched(p99, p96, p97, t_stm=19, t_mut=120, retry_times=(175, T_RETRY3)),
         0.0, 0.0, 11),
        ("4_PRE_REV_PLUS_ONE_FAIL",
         build_sched(p99, p96, p97, t_stm=T_STM_WRITE, t_mut=T_MUT1, ext_revs=(75,), retry_times=(T_RETRY3,)),
         0.0, 0.0, 11),
        ("5_NO_FAIL_NO_REV",
         build_sched(p99, p96, p97, t_stm=T_STM_WRITE, t_mut=T_MUT1, e3_on=True),
         0.0, 0.0, 11),
        ("6_NOISY_SELF_HEAL_S11",
         build_sched(p99, p96, p97, t_stm=T_STM_WRITE, t_mut=T_MUT1, retry_times=(T_RETRY2, T_RETRY3)),
         NOISE_AMP, NOISE_HZ, 11),
        ("7_NOISY_SELF_HEAL_S22",
         build_sched(p99, p96, p97, t_stm=T_STM_WRITE, t_mut=T_MUT1, retry_times=(T_RETRY2, T_RETRY3)),
         NOISE_AMP, NOISE_HZ, 22),
        ("8_BLANK", {}, 0.0, 0.0, 11),
    ]

    results = {}
    all_pass = True
    for name, sched, n_amp, n_hz, seed in cases:
        r = run_sched(fb, sched, watch, noise_amp=n_amp, noise_hz=n_hz, seed=seed)
        results[name] = r
        ts, cnt, fst, lst = r["times"], r["counts"], r["first"], r["last"]
        idle6 = sum(cnt[n] for n in idle6_set)

        d3_ts = ts[p97["D3"]]
        rev_ts = ts[p99["REV"]]
        stm_last = lst[p99["STM"]]
        p1_f, ltm_f, se2_f = fst[p99["P1"]], fst[p99["LTM"]], fst[p97["SE2"]]
        stm_l = cnt_win(ts, p99["STM"], LATE_T, STEPS)
        ltm_l = cnt_win(ts, p99["LTM"], LATE_T, STEPS)
        se2_l = cnt_win(ts, p97["SE2"], LATE_T, STEPS)
        sc2_l = cnt_win(ts, p97["SC2"], LATE_T, STEPS)
        sc3_l = cnt_win(ts, p97["SC3"], LATE_T, STEPS)
        a2_l = cnt_win(ts, p97["A2"], LATE_T, STEPS)
        a3_l = cnt_win(ts, p97["A3"], LATE_T, STEPS)
        d3_r3 = cnt_win(ts, p97["D3"], T_RETRY3, STEPS)

        if name in ("1_DOUBLE_FAIL_SELF_HEAL", "6_NOISY_SELF_HEAL_S11", "7_NOISY_SELF_HEAL_S22"):
            ok = (
                len(d3_ts) == 2 and len(rev_ts) == 2 and d3_r3 == 0
                and p1_f is not None and ltm_f is not None and se2_f is not None
                and d3_ts[0] < rev_ts[0] < p1_f < d3_ts[1] < rev_ts[1] < ltm_f < se2_f
                and stm_last is not None and stm_last < T_RETRY3
                and stm_l == 0 and ltm_l == LATE_N and se2_l == LATE_N
                and sc2_l == LATE_N and a2_l >= 4 and idle6 == 0
            )
        elif name == "2_SINGLE_FAIL_NO_LTM":
            ok = (
                len(d3_ts) == 2 and p1_f is not None and ltm_f is None and se2_f is None
                and d3_r3 == 1 and stm_l == 0 and ltm_l == 0 and se2_l == 0 and a2_l == 0 and idle6 == 0
            )
        elif name == "3_LATE_FAIL_NO_STM":
            ok = (
                len(d3_ts) >= 2 and len(rev_ts) >= 2
                and stm_last is not None and stm_last < d3_ts[0]
                and p1_f is None and ltm_f is None and se2_f is None and a2_l == 0 and idle6 == 0
            )
        elif name == "4_PRE_REV_PLUS_ONE_FAIL":
            ok = (
                len(d3_ts) == 1 and len(rev_ts) == 2 and d3_r3 == 0
                and p1_f is not None and ltm_f is not None and se2_f is not None
                and rev_ts[0] < p1_f < d3_ts[0] < rev_ts[1] < ltm_f < se2_f
                and stm_last is not None and stm_last < T_RETRY3
                and stm_l == 0 and ltm_l == LATE_N and se2_l == LATE_N
                and sc2_l == LATE_N and a2_l >= 4 and idle6 == 0
            )
        elif name == "5_NO_FAIL_NO_REV":
            ok = (
                len(d3_ts) == 0 and len(rev_ts) == 0
                and p1_f is None and ltm_f is None and se2_f is None
                and sc3_l == LATE_N and a3_l >= 4 and a2_l == 0 and idle6 == 0
            )
        else:
            ok = (r["total"] == 0 and idle6 == 0)

        all_pass = all_pass and ok
        verdict = "PASS" if ok else "FAIL"
        log(f"  [{verdict}] {name:<24} (amp={n_amp:.2f}, seed={seed}, {r['elapsed']:.1f}s)")
        log(f"         D3={d3_ts}  REV={rev_ts}  STM_last={stm_last}  P1={p1_f}  LTM={ltm_f}  SE2={se2_f}")
        log(f"         late[300,380): STM={stm_l} LTM={ltm_l} SE2={se2_l} SC2={sc2_l} SC3={sc3_l} "
            f"A2={a2_l} A3={a3_l} D3_r3={d3_r3} | idle6={idle6} total={r['total']}")

    md5_2 = md5_file(os.path.join(DDST, "weights.npz"))
    md5_ok = (md5_1 == md5_2)
    hr()
    log(f"冻结校验: md5_1={md5_1}  md5_2={md5_2}  一致={md5_ok}")
    log(f"总耗时: {time.time() - t_all:.1f}s  |  总体结论: {'ALL PASS' if (all_pass and md5_ok) else 'FAILED'}")
    hr()
    close_log()
    if not (all_pass and md5_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
