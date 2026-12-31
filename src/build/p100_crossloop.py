"""P100（7a 百号里程碑）：跨 fabric 因果联动闭环 —— P96 惊讶信号 SUR 内生驱动 P97 多候选重选

问题
----
此前 6a–6j（P90–P99）在冻结权重全脑中实现了九套认知电路的隔离共存。
本实验作为百号里程碑（7a），首次跨越模块隔离边界：在不改动 P96/P97 内部任何一条边、
不新增任何池节点（0 新增节点）的前提下，仅用 **1 条跨 fabric 突触桥接边**：
    SUR96 → ZD97 (+60.0)
将 P96（惊讶检测 + 内生预测更新）与 P97（3 选 1 多候选犹豫与逐层淘汰）串联为完整认知闭环：
  「默认方案巡航 → 环境违背预期触发 P96 惊讶 SUR → 同步完成 P96 预测槽内生修正 +
    跨模块点燃 P97 审视引擎 ZD97 → P97 纯突触逐层淘汰 C1→C2→C3/FAIL 并采纳新方案」。

结构（0 新增池节点，仅新增 1 条跨 fabric 桥接边）
--------------------------------------------------------------------
    从 data/fly-data-consolidate 复制到 data/fly-data-crossloop；
    反推识别全部九套既有 fabric（P90–P99 共 230 节点）：
      - 联动激活：P96（23 节点）+ P97（45 节点）
      - 其余七套休眠对照：P90(13)+P91(17)+P92(28)+P93(28)+P94(37)+P95(23)+P99(16) = 162 节点（全程惰性 0）
    nnz = BASE(25,582,997) + 425 (P90–P99) + 1 (SUR96→ZD97) = 25,583,423。

六道题（同一份冻结 weights.npz，外部绝不直接刺激 ZD97，仅靠 P96/P97 初始刺激与环境变化）
----------------------------------------------------------------------
    1. 预测吻合巡航 (MATCH_STAY) ：SP=ON, SA=ON；P97 设为 SC1=ON, E1=OFF, E2=ON, E3=ON
       ⇒ 预测吻合无惊讶（SUR96=0, W96=0）⇒ ZD97 保持静默（0）⇒ 不触发重选，维持 SC1=ON（D1-3/SC2-3/A2-3/FAIL 全 0）。
    2. 惊讶触发 1 步重选 (SUR_BT1)：SP=ON, SA=OFF（过度预测）；SC1=ON, E1=OFF, E2=ON, E3=ON
       ⇒ X1→SUR96 闪亮 ⇒ 同步：P96 内生擦除 SP=OFF 平息惊讶 + 跨模块点燃 ZD97 ⇒ D1 淘汰 C1、激活 C2 ⇒ 采纳 A2。
    3. 惊讶触发 2 步重选 (SUR_BT2)：SP=OFF, SA=ON（遗漏预测）；SC1=ON, E1=OFF, E2=OFF, E3=ON
       ⇒ X2→SUR96 闪亮 ⇒ 同步：P96 内生置位 SP=ON 平息惊讶 + 跨模块点燃 ZD97 ⇒ D1→D2 逐层淘汰 C1/C2、激活 C3 ⇒ 采纳 A3。
    4. 惊讶触发三败弃权 (SUR_FAIL)：SP=ON, SA=OFF；SC1=ON, E1=OFF, E2=OFF, E3=OFF
       ⇒ SUR96 点燃 ZD97 ⇒ D1→D2→D3 逐层淘汰 C1/C2/C3 ⇒ 触发内生弃权锁存 FAIL=ON（A1/A2/A3 全 0）。
    5. 延迟惊讶重选 (DELAYED_SUR) ：阶段一 SP=ON, SA=ON（t=35 点火 ZD96），P97 设为 SC1=ON, E1=OFF, E2=OFF, E3=ON；
       中窗 [80,120) 预测吻合、ZD97=0、稳态维持 SC1=ON；阶段二 t=120 仅外部翻转 P96 的 SA=OFF（不碰 P97）
       ⇒ 中期触发 X1→SUR96 ⇒ P96 修正 SP=OFF 并于中期跨模块唤醒 ZD97 ⇒ P97 完成 C1→C2→C3 重选并采纳 A3。
    6. 底噪鲁棒闭环 (NOISY_DELAYED)：与 DELAYED_SUR 完全相同，叠加全脑底噪 noise_hz=1.2, noise_amp=0.02（seed=11）
       ⇒ 验证跨 fabric 因果闭环在底噪下仍完整通过，且其余七套（162 节点）保持惰性 0。

判据：六题状态与跨模块因果时序链全过；md5 前后一致；nnz=25,583,423；空白全脑 0；
      无噪五题链外残余 0；其余七套（P90–P95 + P99，162 节点）全程惰性 0。
      日志写入 results/p100_stdout.txt。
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
DSRC = os.path.join(ROOT, "data", "fly-data-consolidate")       # 源（只读，含 P90–P99 共 425 边）
DDST = os.path.join(ROOT, "data", "fly-data-crossloop")         # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p100_stdout.txt")

STEPS = 320
DRIVE = 25.0
GAIN = 0.3
WIN = 12
T_ZD96 = 35
T_PHASE2 = 120
MID_LO, MID_HI = 80, 120
LATE_T = 220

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
PREV_ADD = 27 + 30 + 50 + 50 + 66 + 41 + 43 + 84 + 34   # 425 (P90–P99)
OUR_ADD = 1                                              # 1 条跨 fabric 桥接边：SUR96 → ZD97 (+60)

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


# ────────────────────────────────────────────────────────── 反推全部九套 fabric（P90–P99，230 节点）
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

    # 1. P99（LTM 唯一特征：W_SET 来自有 W_MIX 输入的 G_LTM，且无 W_RST）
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
    stm_ns, _, _ = collect_slot(STM99, pres_of(STM99, W_SET)[0],
                                sorted(g for g in pres_of(STM99, W_RST) if is_reset_gate(g)))
    p99 = sorted(set(stm_ns + [REV99, T1_99, T2_99, T3_99, G_P1_99, P1_99, G_LTM99, LTM99]))
    assert len(p99) == 16

    # 2. P97 & P95 & P96
    fail_cands, sur_w_cands = [], []
    for s0 in cands:
        if s0 in p99:
            continue
        sp, rp = pres_of(s0, W_SET), pres_of(s0, W_RST)
        if len(sp) == 1 and len(rp) == 0:
            if len(pres_of(sp[0], W_AND)) == 2:
                fail_cands.append((s0, sp[0]))
            elif len(pres_of(sp[0], W_OR)) == 2:
                sur_w_cands.append((s0, sp[0]))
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

    # 3. P90–P94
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
    return groups, p96_map, p97_map


# ────────────────────────────────────────────────────────── 刺激排程与运行器
def build_sched(p96, p97, sp_on, sa_on, e_flags, flip_sa_off_t=None):
    """构造跨模块联动刺激表：外部绝不直接刺激 ZD97，仅靠 SUR96 内生驱动。"""
    sched = {}
    # 1. t=19..30（V1 窗口）：同步置位所有初始 ON 的槽
    t_v1 = VAL_POS["V1"]
    sels_on = [p97["SelC1_S"]]
    if sp_on:
        sels_on.append(p96["SelP_S"])
    if sa_on:
        sels_on.append(p96["SelA_S"])
    for flag, k in zip(e_flags, ("SelE1_S", "SelE2_S", "SelE3_S")):
        if flag:
            sels_on.append(p97[k])
    for t in range(t_v1, min(t_v1 + WIN, STEPS)):
        sched.setdefault(t, []).append(V_NODE["V1"])
        sched[t].extend(sels_on)

    # 2. t=35：仅点火 P96 常驱动 ZD96（绝不刺激 ZD97）
    sched.setdefault(T_ZD96, []).append(p96["ZD"])

    # 3. 可选阶段二：中期外部翻转 P96 实际环境槽 SA=OFF（经 V4 + SelA_R）
    if flip_sa_off_t is not None:
        t_v4 = flip_sa_off_t + VAL_POS["V4"]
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
    return {
        "counts": counts, "first": first, "times": times,
        "total": total, "elapsed": time.time() - t0,
    }


def cnt_win(times, node, lo, hi):
    return sum(1 for t in times[node] if lo <= t < hi)


def main():
    init_log(LOG_PATH)
    t_all = time.time()
    hr()
    log("P100（7a 百号里程碑）：跨 fabric 因果联动闭环 —— P96 惊讶信号 SUR 内生驱动 P97 多候选重选")
    log(f"源: {DSRC}")
    log(f"目标: {DDST}")
    hr()

    # 1. 复制数据目录 & 读取权重
    if os.path.exists(DDST):
        shutil.rmtree(DDST)
    shutil.copytree(DSRC, DDST)
    W0 = read_W(DDST)
    chain_set = set(E) | set(I_LIST)
    log(f"[1/5] 复制权重完成: shape={W0.shape}  nnz={W0.nnz:,}  (预期 BASE+425={BASE_NNZ + PREV_ADD:,})")
    assert W0.nnz == BASE_NNZ + PREV_ADD

    # 2. 反推九套 fabric 并加 1 条跨 fabric 桥接边
    groups, p96, p97 = inspect_9_fabrics(W0, chain_set)
    idle7_names = ("P90", "P91", "P92", "P93", "P94", "P95", "P99")
    idle7_set = set().union(*(groups[k] for k in idle7_names))
    assert len(idle7_set) == 162
    log(f"[2/5] 反推全部九套 fabric 成功（230 节点）: 联动 P96(23) + P97(45)，休眠对照七套({len(idle7_set)} 节点)")
    log(f"      P96 关键节点: SP={p96['SP']} SA={p96['SA']} ZD={p96['ZD']} X1={p96['X1']} X2={p96['X2']} "
        f"SUR={p96['SUR']} W={p96['W']}")
    log(f"      P97 关键节点: SC1={p97['SC1']} SC2={p97['SC2']} SC3={p97['SC3']} ZD={p97['ZD']} "
        f"D1={p97['D1']} D2={p97['D2']} D3={p97['D3']} A1={p97['A1']} A2={p97['A2']} A3={p97['A3']} FAIL={p97['FAIL']}")

    # 检查桥接边原本不存在
    assert edge_val(W0, p96["SUR"], p97["ZD"]) is None, "桥接边已存在！"
    W1 = add_edges(W0, [(p96["SUR"], p97["ZD"], W_SET)])
    assert W1.nnz == BASE_NNZ + PREV_ADD + OUR_ADD
    sz = save_W(DDST, W1)
    md5_1 = md5_file(os.path.join(DDST, "weights.npz"))
    log(f"[3/5] 写入 1 条跨 fabric 桥接边 SUR96({p96['SUR']}) → ZD97({p97['ZD']}) (+60.0)")
    log(f"      nnz={W1.nnz:,} (BASE+425+1={BASE_NNZ + PREV_ADD + OUR_ADD:,})  size={sz:,}B  md5={md5_1}")
    del W0, W1
    gc.collect()

    # 3. 载入 FlyBrain 并验证桥接边存在
    fb = load_fb(DDST, "crossloop")
    assert abs(fb_edge(fb, p97["ZD"], p96["SUR"]) - W_SET) < 1e-5
    assert fb.weights.size == BASE_NNZ + PREV_ADD + OUR_ADD

    watch = sorted(chain_set | set().union(*groups.values()))
    active_union = chain_set | groups["P96"] | groups["P97"]

    # 4. 空白全脑检验
    r_blank = run_sched(fb, {}, watch)
    blank_ok = (r_blank["total"] == 0)
    log(f"[4/5] 空白全脑检验: total={r_blank['total']}  {'PASS' if blank_ok else 'FAIL'}")

    # 5. 六道跨模块闭环验收题
    log("[5/5] 运行六道跨 fabric 因果联动验收题（外部绝不直接刺激 ZD97）...")
    cases = [
        ("MATCH_STAY",    True,  True,  (False, True,  True),  None,     0.00, 0.0),
        ("SUR_BT1",       True,  False, (False, True,  True),  None,     0.00, 0.0),
        ("SUR_BT2",       False, True,  (False, False, True),  None,     0.00, 0.0),
        ("SUR_FAIL",      True,  False, (False, False, False), None,     0.00, 0.0),
        ("DELAYED_SUR",   True,  True,  (False, False, True),  T_PHASE2, 0.00, 0.0),
        ("NOISY_DELAYED", True,  True,  (False, False, True),  T_PHASE2, 0.02, 1.2),
    ]

    all_ok = blank_ok
    results_summary = []

    for name, sp_on, sa_on, e_flags, flip_t, n_amp, n_hz in cases:
        sched = build_sched(p96, p97, sp_on, sa_on, e_flags, flip_sa_off_t=flip_t)
        r = run_sched(fb, sched, watch, noise_amp=n_amp, noise_hz=n_hz, seed=11)
        ts, fst, cnt = r["times"], r["first"], r["counts"]

        idle7_tot = sum(cnt[n] for n in idle7_set)
        active_tot = sum(cnt[n] for n in active_union)
        resid = r["total"] - active_tot - idle7_tot

        # 末窗计数 [220, 320)
        sp_l = cnt_win(ts, p96["SP"], LATE_T, STEPS)
        sa_l = cnt_win(ts, p96["SA"], LATE_T, STEPS)
        sur_l = cnt_win(ts, p96["SUR"], LATE_T, STEPS)
        w_l = cnt_win(ts, p96["W"], LATE_T, STEPS)
        zd97_l = cnt_win(ts, p97["ZD"], LATE_T, STEPS)
        sc1_l = cnt_win(ts, p97["SC1"], LATE_T, STEPS)
        sc2_l = cnt_win(ts, p97["SC2"], LATE_T, STEPS)
        sc3_l = cnt_win(ts, p97["SC3"], LATE_T, STEPS)
        a1_l = cnt_win(ts, p97["A1"], LATE_T, STEPS)
        a2_l = cnt_win(ts, p97["A2"], LATE_T, STEPS)
        a3_l = cnt_win(ts, p97["A3"], LATE_T, STEPS)
        fail_l = cnt_win(ts, p97["FAIL"], LATE_T, STEPS)

        # 判定
        if name == "MATCH_STAY":
            ok = (
                sp_l == 100 and sa_l == 100 and sur_l == 0 and w_l == 0
                and cnt[p96["SUR"]] == 0 and cnt[p97["ZD"]] == 0
                and sc1_l == 100 and sc2_l == 0 and sc3_l == 0
                and cnt[p97["D1"]] == 0 and cnt[p97["D2"]] == 0 and cnt[p97["D3"]] == 0
                and a2_l == 0 and a3_l == 0 and fail_l == 0
                and idle7_tot == 0 and resid == 0
            )
            chain_str = "SUR=0 ⇒ ZD97=0 ⇒ 维持 SC1=100"
        elif name == "SUR_BT1":
            t_sur, t_zd, t_d1, t_sc2, t_a2 = (
                fst[p96["SUR"]], fst[p97["ZD"]], fst[p97["D1"]], fst[p97["SC2"]], fst[p97["A2"]]
            )
            order_ok = (
                None not in (t_sur, t_zd, t_d1, t_sc2, t_a2)
                and T_ZD96 < t_sur < t_zd < t_d1 < t_sc2 < t_a2
            )
            ok = (
                order_ok and sp_l == 0 and sa_l == 0 and sur_l == 0 and w_l == 100
                and zd97_l == 100 and sc1_l == 0 and sc2_l == 100 and sc3_l == 0
                and cnt[p97["D1"]] == 1 and cnt[p97["D2"]] == 0 and cnt[p97["D3"]] == 0
                and a1_l == 0 and a2_l >= 8 and a3_l == 0 and fail_l == 0
                and idle7_tot == 0 and resid == 0
            )
            chain_str = f"SUR({t_sur})→ZD97({t_zd})→D1({t_d1})→SC2({t_sc2})→A2({t_a2})  Δ={t_a2 - t_sur}"
        elif name == "SUR_BT2":
            t_sur, t_zd, t_d1, t_sc2, t_d2, t_sc3, t_a3 = (
                fst[p96["SUR"]], fst[p97["ZD"]], fst[p97["D1"]], fst[p97["SC2"]],
                fst[p97["D2"]], fst[p97["SC3"]], fst[p97["A3"]],
            )
            order_ok = (
                None not in (t_sur, t_zd, t_d1, t_sc2, t_d2, t_sc3, t_a3)
                and T_ZD96 < t_sur < t_zd < t_d1 < t_sc2 < t_d2 < t_sc3 < t_a3
            )
            ok = (
                order_ok and sp_l == 100 and sa_l == 100 and sur_l == 0 and w_l == 100
                and zd97_l == 100 and sc1_l == 0 and sc2_l == 0 and sc3_l == 100
                and cnt[p97["D1"]] == 1 and cnt[p97["D2"]] == 1 and cnt[p97["D3"]] == 0
                and a1_l == 0 and a2_l == 0 and a3_l >= 8 and fail_l == 0
                and idle7_tot == 0 and resid == 0
            )
            chain_str = f"SUR({t_sur})→ZD97({t_zd})→D1({t_d1})→D2({t_d2})→SC3({t_sc3})→A3({t_a3})  Δ={t_a3 - t_sur}"
        elif name == "SUR_FAIL":
            t_sur, t_zd, t_d1, t_d2, t_d3, t_fail = (
                fst[p96["SUR"]], fst[p97["ZD"]], fst[p97["D1"]],
                fst[p97["D2"]], fst[p97["D3"]], fst[p97["FAIL"]],
            )
            order_ok = (
                None not in (t_sur, t_zd, t_d1, t_d2, t_d3, t_fail)
                and T_ZD96 < t_sur < t_zd < t_d1 < t_d2 < t_d3 < t_fail
            )
            ok = (
                order_ok and sp_l == 0 and sa_l == 0 and sur_l == 0 and w_l == 100
                and zd97_l == 100 and sc1_l == 0 and sc2_l == 0 and sc3_l == 0
                and cnt[p97["D1"]] == 1 and cnt[p97["D2"]] == 1 and cnt[p97["D3"]] == 1
                and a1_l == 0 and a2_l == 0 and a3_l == 0 and fail_l == 100
                and idle7_tot == 0 and resid == 0
            )
            chain_str = f"SUR({t_sur})→ZD97({t_zd})→D1({t_d1})→D2({t_d2})→D3({t_d3})→FAIL({t_fail})  Δ={t_fail - t_sur}"
        else:  # DELAYED_SUR / NOISY_DELAYED
            mid_sc1 = cnt_win(ts, p97["SC1"], MID_LO, MID_HI)
            mid_zd97 = cnt_win(ts, p97["ZD"], MID_LO, MID_HI)
            mid_sur = cnt_win(ts, p96["SUR"], MID_LO, MID_HI)
            t_sur, t_zd, t_d1, t_d2, t_sc3, t_a3 = (
                fst[p96["SUR"]], fst[p97["ZD"]], fst[p97["D1"]],
                fst[p97["D2"]], fst[p97["SC3"]], fst[p97["A3"]],
            )
            order_ok = (
                None not in (t_sur, t_zd, t_d1, t_d2, t_sc3, t_a3)
                and T_PHASE2 < t_sur < t_zd < t_d1 < t_d2 < t_sc3 < t_a3
            )
            resid_ok = True if n_amp > 0 else (resid == 0)
            ok = (
                order_ok and mid_sc1 == 40 and mid_zd97 == 0 and mid_sur == 0
                and sp_l == 0 and sa_l == 0 and sur_l == 0 and w_l == 100
                and zd97_l == 100 and sc1_l == 0 and sc2_l == 0 and sc3_l == 100
                and cnt[p97["D1"]] == 1 and cnt[p97["D2"]] == 1 and cnt[p97["D3"]] == 0
                and a1_l == 0 and a2_l == 0 and a3_l >= 8 and fail_l == 0
                and idle7_tot == 0 and resid_ok
            )
            chain_str = (
                f"中窗[80,120) SC1={mid_sc1}/40,ZD97={mid_zd97} | "
                f"t=120突变→SUR({t_sur})→ZD97({t_zd})→D1({t_d1})→D2({t_d2})→SC3({t_sc3})→A3({t_a3})"
            )

        all_ok = all_ok and ok
        log(f"  [{name:13s}] {'PASS' if ok else 'FAIL'}  ({r['elapsed']:.1f}s)  "
            f"P96末[SP={sp_l},SA={sa_l},SUR={sur_l},W={w_l}]  "
            f"P97末[ZD={zd97_l},SC={sc1_l}/{sc2_l}/{sc3_l},A={a1_l}/{a2_l}/{a3_l},FAIL={fail_l}]  "
            f"idle7={idle7_tot} resid={resid}")
        log(f"                  时序: {chain_str}")
        results_summary.append((name, ok))

    md5_2 = md5_file(os.path.join(DDST, "weights.npz"))
    md5_ok = (md5_1 == md5_2)
    all_ok = all_ok and md5_ok

    hr()
    log(f"冻结权重 md5 校验: 前={md5_1}  后={md5_2}  {'PASS' if md5_ok else 'FAIL'}")
    log(f"总判据: {'ALL PASS ✅' if all_ok else 'FAIL ❌'}  (总耗时 {time.time() - t_all:.1f}s)")
    hr()
    close_log()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
