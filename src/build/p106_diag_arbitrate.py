"""P106（7g）：五模块诊断门控与双路径仲裁闭环 —— P93 三槽故障诊断 × P94 应急 × P96→P97→P99→P97 三阶自愈

问题
----
P105（7f）在 data/fly-data-arbitrate（nnz=25,583,427）上实现了 P94 + P96 + P97 + P99 四模块双路径
冲突仲裁，但应急通道的使能许可 SE2_94 仍需由外部提前手动置位，系统缺乏对自身硬件/前置子条件是否
健康的自主体检与安全联锁能力。

本实验从 data/fly-data-arbitrate 复制建立 data/fly-data-diagloop，**0 新增节点、不动任何既有
模块内部边**，仅再写入 **2 条跨 fabric 桥接边**，将 P93（三槽故障诊断与定向修复）正式接入四模块
仲裁闭环，构成五模块（P93 + P94 + P96 + P97 + P99 = 147 节点；P90–P92, P95 共 83 节点休眠对照）
「受挫触发诊断 → 健康自检门控 → 故障拦截与处方修复 → 主路径巩固接管」全自动闭环：
  - 桥 6（受挫触发诊断 Diag Trigger）：D3_97 → SC_93 (+60.0)
      主决策模块 P97 三选一全败触发受挫脉冲 D3_97 时，除驱动 P99 预巩固（桥 3）与拉起 P94 应急槽
      SY94（桥 4）外，同步自动置位 P93 的诊断触发槽 SC_93，启动三槽健康自检（SA, SB, SC）。
      若主路径未失败（D3_97=0），SC_93 保持 OFF，即使前置条件 SA/SB 就绪也不会误签发应急许可。
  - 桥 7（健康自检授权 Health Gate）：Fall_93 → SE2_94 (+60.0)
      仅当三槽前置条件 SA、SB、SC 全部健康（Fall_93 点火）时，P93 自动签发应急通道使能许可
      SE2_94 = ON（全程 0 外部写入 SE2_94 / SC_93），应急通道 A2_94 随即上线接管过渡托底；
      若存在单槽或双槽结构性故障，Fall_93 保持静默、SE2_94 锁死 OFF（拒绝盲目带病启动），
      同时 P93 输出精确诊断码（F1 指认 SA 阻塞，F2 指认 SB 阻塞）；按诊断处方定向补写故障槽后，
      Fall_93 立即点火解锁 SE2_94，应急通道瞬间带载上线！

结构增量
--------------------------------------------------------------------
  源：data/fly-data-arbitrate（nnz = 25,583,427，只读）
  新：data/fly-data-diagloop（nnz = 25,583,427 + 2 = 25,583,429）
  全脑累计 7 条跨模块桥接边：
    桥 1（P100）：SUR96 → ZD97 (+60.0)
    桥 2（P101）：LTM99 → SE2_97 (+60.0)
    桥 3（P103）：D3_97 → REV99 (+60.0)
    桥 4（P105）：D3_97 → SY94 (+60.0)
    桥 5（P105）：LTM99 → SY94 (-60.0)
    桥 6（P106）：D3_97 → SC_93 (+60.0)
    桥 7（P106）：Fall_93 → SE2_94 (+60.0)

八道验收题（共 10 runs，同一份冻结 weights.npz）
--------------------------------------------------------------------
  1. HEALTHY_AUTO_ARB       ：SA=SB=ON（0 外部写 SC_93/SE2_94）→ 受挫 1 自动触发 SC→Fall→SE2_94→A2_94 过渡接管 → 受挫 2 LTM99 巩固撤回 SY94 → A2_97 独占（strict mutex）
  2. FAULT_BLOCK_THEN_FIX   ：SA=OFF, SB=ON（单槽故障，无 STM）→ 受挫后 F1=ON 指认 SA 阻塞、SE2_94/A2_94=0 拦截 → t=150 处方修 SA=ON → Fall 点火解锁 SE2_94 → A2_94 上线托底
  3. DOUBLE_FAULT_HALF_FIX  ：【阴性对照】SA=SB=OFF → 受挫后全 F=0 → t=150 只修 SA=ON → F2=ON 指认 SB 阻塞，Fall/SE2_94/A2_94 全程仍为 0
  4. DOUBLE_FAULT_FULL_FIX  ：SA=SB=OFF → t=150 修 SA=ON（仍拦截）→ t=210 按新处方补修 SB=ON → Fall 点火解锁 SE2_94 → A2_94 末窗上线托底
  5. NO_FAIL_NO_DIAG        ：SA=SB=ON 且主路径有 E3=ON 退采 A3 → D3=0 → SC_93/Fall/SE2_94/SY94/A2_94/LTM 全为 0（零误触）
  6. P93_NATIVE_DIAG        ：P93 原生单槽诊断（SA=OFF, SB=SC=ON）→ F1_late>=4, F2/F3/Fall=0，其余 8 模块严格静默 idle8=0
  7. NOISY_5MOD × 3         ：题 1 + 全脑底噪 amp=0.04, noise_hz=1.2, seed ∈ {11, 22, 33} → 3/3 严格互斥全通且 idle4=0
  8. BLANK                  ：零刺激对照 → 全脑 0 放电

判据：8 题 10 runs 全过；零外部写 SC_93/SE2_94 下五模块全自动闭环与严格互斥（mutex=True）成立；
      单/双槽故障安全联锁与半修复阴性对照、定向修复上线全通过；amp=0.04 跨 3 seed 3/3 通过且 idle4=0；
      nnz=25,583,429；md5 前后一致。日志写入 results/p106_stdout.txt。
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
DSRC = os.path.join(ROOT, "data", "fly-data-arbitrate")         # 源（只读：P105 四模块仲裁）
DDST = os.path.join(ROOT, "data", "fly-data-diagloop")          # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p106_stdout.txt")

STEPS = 380
DRIVE = 25.0
GAIN = 0.3
WIN = 12
T_ZD = 35
T_MUT1 = 36
T_STM_WRITE = 50
T_RETRY2 = 96                           # 兼顾 SC_93→Fall_93→SE2_94→A2_94 过渡窗口与 STM 续命寿命(~141)安全裕度
T_FIX1 = 150                            # 故障处方首修时刻
T_FIX2 = 210                            # 双槽故障第二处方补修时刻
T_RETRY3 = 230
LATE_T = 300
LATE_N = STEPS - LATE_T
NOISE_HZ = 1.2
NOISE_AMP = 0.04
NOISE_SEEDS = [11, 22, 33]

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

PREV_NNZ = 25583427
OUR_ADD = 2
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


def hr(ch="=", n=112):
    log(ch * n)


def read_W(dir_path):
    with open(os.path.join(dir_path, "weights.npz"), "rb") as fh:
        W = sparse.load_npz(fh).tocsr()
    W.sum_duplicates()
    W.sort_indices()
    return W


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


# ────────────────────────────────────────────────────────── 从基线反推九套 fabric（兼容跨模块桥边）
def inspect_all_9_fabrics(W0, chain_set):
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

    # 4. P90–P94（过滤掉来自 used 的跨模块桥接源，兼容任意已建桥边）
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

    p91 = [Z91]
    for sx in p91_s:
        ns, _, _ = collect_slot(sx, *slot_info[sx])
        p91 += ns

    p94_sels = {}
    p94 = [ZD94, NotE94, D94, A94, A2_94]
    for sx in ([SX94, SE94] + p94_pair):
        ns, ss, sr = collect_slot(sx, *slot_info[sx])
        p94 += ns
        p94_sels[sx] = (ss, sr)
    SY94, SE2_94 = p94_pair[0], p94_pair[1]
    # 校验 SY94 为桥 4/5 目标，确保排序一致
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
        "P90": p90_map, "P92": p92_map, "P93": p93_map, "P94": p94_map,
        "P95": p95_map, "P96": p96_map, "P97": p97_map, "P99": p99_map,
    }
    all_9 = sorted(set().union(*groups.values()))
    if len(all_9) != 230:
        raise RuntimeError(f"九套 fabric 节点总数 {len(all_9)} ≠ 230")
    return groups, maps


# ────────────────────────────────────────────────────────── 构建 data/fly-data-diagloop
def build_diagloop_data(W0, maps, rebuild=False):
    D3_97 = maps["P97"]["D3"]
    SC_93 = maps["P93"]["SC"]
    Fall_93 = maps["P93"]["Fall"]
    SE2_94 = maps["P94"]["SE2"]
    w_path = os.path.join(DDST, "weights.npz")

    if not rebuild and os.path.exists(w_path):
        W_cur = read_W(DDST)
        if (
            W_cur.nnz == EXPECTED_NNZ
            and abs(float(W_cur[SC_93, D3_97]) - W_SET) < 1e-6
            and abs(float(W_cur[SE2_94, Fall_93]) - W_SET) < 1e-6
        ):
            return w_path, W_cur.nnz, True

    if os.path.exists(DDST):
        shutil.rmtree(DDST)
    shutil.copytree(DSRC, DDST)

    W_lil = W0.tolil()
    if W_lil[SC_93, D3_97] != 0.0 or W_lil[SE2_94, Fall_93] != 0.0:
        raise RuntimeError(
            f"目标桥接边已存在非零权重：({D3_97}->{SC_93})={W_lil[SC_93, D3_97]}, "
            f"({Fall_93}->{SE2_94})={W_lil[SE2_94, Fall_93]}"
        )
    W_lil[SC_93, D3_97] = W_SET      # 桥 6：受挫触发诊断 D3_97 -> SC_93 (+60.0)
    W_lil[SE2_94, Fall_93] = W_SET   # 桥 7：健康自检授权 Fall_93 -> SE2_94 (+60.0)

    W_new = W_lil.tocsr()
    W_new.sum_duplicates()
    W_new.sort_indices()
    if W_new.nnz != EXPECTED_NNZ:
        raise RuntimeError(f"nnz 异常：{W_new.nnz} != {EXPECTED_NNZ}")

    with open(w_path, "wb") as fh:
        sparse.save_npz(fh, W_new, compressed=False)
    return w_path, W_new.nnz, False


# ────────────────────────────────────────────────────────── 排程与仿真器
def add_write(sched, t0, val_key, sels):
    for t in range(t0, min(t0 + WIN, STEPS)):
        sched.setdefault(t, []).append(V_NODE[val_key])
        sched[t].extend(sels)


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
    dt = time.time() - t0
    return {"total": total, "times": times, "idle": idle_cnt, "dt": dt}


def cnt_win(times_list, t0, t1):
    return sum(1 for t in times_list if t0 <= t < t1)


def first_t(times_list):
    return times_list[0] if times_list else None


def last_t(times_list):
    return times_list[-1] if times_list else None


def build_5mod_sched(
    maps,
    sa_init=True,
    sb_init=True,
    with_stm=True,
    with_retry2=True,
    with_e3=False,
    fix_sa_at=None,
    fix_sb_at=None,
):
    """全程 0 外部写入 SC_93、0 外部写入 SE2_94，完全由桥 6 与桥 7 内生驱动。"""
    p93, p96, p97, p99 = maps["P93"], maps["P96"], maps["P97"], maps["P99"]
    sched = {}
    sels_init = [p96["SelP_S"], p96["SelA_S"], p97["SelC1_S"]]
    if sa_init:
        sels_init.append(p93["SelA_S"])
    if sb_init:
        sels_init.append(p93["SelB_S"])
    if with_e3:
        sels_init.append(p97["SelE3_S"])
    add_write(sched, VAL_POS["V1"], "V1", sels_init)

    sched.setdefault(T_ZD, []).append(p96["ZD"])
    add_write(sched, T_MUT1, "V4", [p96["SelA_R"]])

    if with_stm:
        add_write(sched, T_STM_WRITE, "V1", [p99["SelM_S"]])
    if with_retry2:
        add_write(sched, T_RETRY2, "V1", [p97["SelC1_S"]])
    if fix_sa_at is not None:
        add_write(sched, fix_sa_at, "V4", [p93["SelA_S"]])
    if fix_sb_at is not None:
        add_write(sched, fix_sb_at, "V1", [p93["SelB_S"]])
    add_write(sched, T_RETRY3, "V1", [p97["SelC1_S"]])
    return sched


def build_p93_native_sched(maps):
    p93 = maps["P93"]
    sched = {}
    add_write(sched, VAL_POS["V1"], "V1", [p93["SelB_S"], p93["SelC_S"]])
    return sched


def eval_healthy_auto_arb(res, maps, label):
    p93, p94, p97, p99 = maps["P93"], maps["P94"], maps["P97"], maps["P99"]
    tm = res["times"]
    d3 = tm[p97["D3"]]
    sc93_first = first_t(tm[p93["SC"]])
    fall_first = first_t(tm[p93["Fall"]])
    se2_94_first = first_t(tm[p94["SE2"]])
    sy_ts = tm[p94["SY"]]
    sy_first, sy_last = first_t(sy_ts), last_t(sy_ts)
    ltm = first_t(tm[p99["LTM"]])
    se2_97 = first_t(tm[p97["SE2"]])
    stm_last = last_t(tm[p99["STM"]])

    a2_94_ts = tm[p94["A2"]]
    a2_97_ts = tm[p97["A2"]]
    a2_94_mid = cnt_win(a2_94_ts, d3[0] + 1, ltm + 1) if (d3 and ltm is not None) else 0
    a2_94_post = cnt_win(a2_94_ts, ltm + 1, STEPS) if ltm is not None else -1
    sy_post = cnt_win(sy_ts, ltm + 1, STEPS) if ltm is not None else -1
    a2_97_late = cnt_win(a2_97_ts, LATE_T, STEPS)
    d3_r3 = cnt_win(d3, T_RETRY3, STEPS)

    a2_94_last = last_t(a2_94_ts)
    a2_97_first = first_t(a2_97_ts)
    strict_mutex = (
        a2_94_last is not None
        and a2_97_first is not None
        and ltm is not None
        and a2_94_last <= ltm < a2_97_first
    )

    ok = (
        len(d3) == 2
        and ltm is not None and se2_97 is not None
        and sc93_first == d3[0] + 1
        and sy_first == d3[0] + 1
        and fall_first is not None and sc93_first < fall_first
        and se2_94_first == fall_first + 1
        and a2_94_mid >= 2
        and sy_last == ltm
        and sy_post == 0
        and a2_94_post == 0
        and stm_last is not None and stm_last < T_RETRY3
        and a2_97_late >= 4
        and d3_r3 == 0
        and strict_mutex
        and res["idle"] == 0
    )
    log(
        f"    {label:<24s}: D3={d3} SC93={sc93_first} Fall={fall_first} SE2_94={se2_94_first} "
        f"A2_94(m/p)={a2_94_mid}/{a2_94_post} LTM={ltm} A2_97_late={a2_97_late} "
        f"mutex={strict_mutex} idle4={res['idle']} ({res['dt']:.1f}s)  {'PASS' if ok else 'FAIL'}"
    )
    return ok


def main():
    t_all = time.time()
    init_log(LOG_PATH)
    hr()
    log("P106（7g）：五模块诊断门控与双路径仲裁闭环（P93 三槽诊断 × P94 应急 × P96→P97→P99→P97 三阶自愈）")
    hr()

    W0 = read_W(DSRC)
    if W0.nnz != PREV_NNZ:
        raise RuntimeError(f"源基线 nnz 异常：{W0.nnz} != {PREV_NNZ}")
    chain_set = set(E) | set(I_LIST)
    groups, maps = inspect_all_9_fabrics(W0, chain_set)

    D3_97 = maps["P97"]["D3"]
    SC_93 = maps["P93"]["SC"]
    Fall_93 = maps["P93"]["Fall"]
    SE2_94 = maps["P94"]["SE2"]
    log(f"[1] 源基线核验: nnz={W0.nnz:,}  九套 fabric=230 节点（五模块联动=147，休眠对照=83）")
    log(f"    新增桥 6（受挫触发诊断）: D3_97({D3_97}) -> SC_93({SC_93}) (+{W_SET:.1f})")
    log(f"    新增桥 7（健康自检授权）: Fall_93({Fall_93}) -> SE2_94({SE2_94}) (+{W_SET:.1f})")

    w_path, new_nnz, reused = build_diagloop_data(W0, maps, rebuild=("--rebuild" in sys.argv))
    md5_1 = md5_file(w_path)
    tag_io = "复用已构建" if reused else "新写入"
    log(f"    {tag_io} {DDST}  nnz={new_nnz:,} (Δ=+{OUR_ADD})  md5_1={md5_1}")

    fb = load_fb(DDST, "data/fly-data-diagloop")
    idle4 = groups["P90"] | groups["P91"] | groups["P92"] | groups["P95"]
    active5 = groups["P93"] | groups["P94"] | groups["P96"] | groups["P97"] | groups["P99"]
    watch = sorted(active5)
    p93, p94, p97, p99 = maps["P93"], maps["P94"], maps["P97"], maps["P99"]

    hr("-")
    log("[2] 八道验收题（共 10 runs，STEPS=380，末窗 [300, 380)）")
    hr("-")

    results_ok = {}

    # 1. HEALTHY_AUTO_ARB
    sched1 = build_5mod_sched(maps, sa_init=True, sb_init=True, with_stm=True, with_retry2=True)
    res1 = run_sched(fb, sched1, watch, idle4, noise_amp=0.0, noise_hz=0.0, seed=11)
    results_ok["1_HEALTHY_AUTO_ARB"] = eval_healthy_auto_arb(res1, maps, "1_HEALTHY_AUTO_ARB")

    # 2. FAULT_BLOCK_THEN_FIX（SA=OFF, SB=ON，无 STM → F1 指认 SA 阻塞 & 安全拦截 → t=150 处方修 SA → 应急上线）
    sched2 = build_5mod_sched(maps, sa_init=False, sb_init=True, with_stm=False, with_retry2=False, fix_sa_at=T_FIX1)
    res2 = run_sched(fb, sched2, watch, idle4, noise_amp=0.0, noise_hz=0.0, seed=11)
    tm2 = res2["times"]
    f1_pre = cnt_win(tm2[p93["F1"]], 84, T_FIX1)
    f2_pre = cnt_win(tm2[p93["F2"]], 0, T_FIX1)
    f3_pre = cnt_win(tm2[p93["F3"]], 0, T_FIX1)
    fall_pre = cnt_win(tm2[p93["Fall"]], 0, T_FIX1)
    se2_pre = cnt_win(tm2[p94["SE2"]], 0, T_FIX1)
    a2_94_pre = cnt_win(tm2[p94["A2"]], 0, T_FIX1)
    fall_first2 = first_t(tm2[p93["Fall"]])
    se2_first2 = first_t(tm2[p94["SE2"]])
    a2_94_late2 = cnt_win(tm2[p94["A2"]], LATE_T, STEPS)
    ok2 = (
        f1_pre >= 2 and f2_pre == 0 and f3_pre == 0 and fall_pre == 0
        and se2_pre == 0 and a2_94_pre == 0
        and fall_first2 is not None and fall_first2 >= T_FIX1
        and se2_first2 == fall_first2 + 1
        and a2_94_late2 >= 4
        and res2["idle"] == 0
    )
    results_ok["2_FAULT_BLOCK_THEN_FIX"] = ok2
    log(
        f"    {'2_FAULT_BLOCK_THEN_FIX':<24s}: pre(F1={f1_pre},F2/F3/Fall={f2_pre}/{f3_pre}/{fall_pre},SE2/A2={se2_pre}/{a2_94_pre}) "
        f"post(Fall={fall_first2},SE2={se2_first2},A2_94_late={a2_94_late2}) idle4={res2['idle']} "
        f"({res2['dt']:.1f}s)  {'PASS' if ok2 else 'FAIL'}"
    )

    # 3. DOUBLE_FAULT_HALF_FIX（阴性对照：SA=SB=OFF → t=150 只修 SA → F2 指认 SB 阻塞，Fall/SE2_94/A2_94 全程 0）
    sched3 = build_5mod_sched(maps, sa_init=False, sb_init=False, with_stm=False, with_retry2=False, fix_sa_at=T_FIX1)
    res3 = run_sched(fb, sched3, watch, idle4, noise_amp=0.0, noise_hz=0.0, seed=11)
    tm3 = res3["times"]
    f_all_pre3 = (
        cnt_win(tm3[p93["F1"]], 0, T_FIX1)
        + cnt_win(tm3[p93["F2"]], 0, T_FIX1)
        + cnt_win(tm3[p93["F3"]], 0, T_FIX1)
    )
    f2_late3 = cnt_win(tm3[p93["F2"]], LATE_T, STEPS)
    f1_tot3 = len(tm3[p93["F1"]])
    f3_tot3 = len(tm3[p93["F3"]])
    fall_tot3 = len(tm3[p93["Fall"]])
    se2_tot3 = len(tm3[p94["SE2"]])
    a2_94_tot3 = len(tm3[p94["A2"]])
    ok3 = (
        f_all_pre3 == 0
        and f2_late3 >= 4
        and f1_tot3 == 0 and f3_tot3 == 0 and fall_tot3 == 0
        and se2_tot3 == 0 and a2_94_tot3 == 0
        and res3["idle"] == 0
    )
    results_ok["3_DOUBLE_FAULT_HALF_FIX"] = ok3
    log(
        f"    {'3_DOUBLE_FAULT_HALF_FIX':<24s}: pre_F={f_all_pre3} post(F2_late={f2_late3},F1/F3/Fall={f1_tot3}/{f3_tot3}/{fall_tot3}) "
        f"SE2/A2_94={se2_tot3}/{a2_94_tot3} idle4={res3['idle']} ({res3['dt']:.1f}s)  {'PASS' if ok3 else 'FAIL'}"
    )

    # 4. DOUBLE_FAULT_FULL_FIX（SA=SB=OFF → t=150 修 SA 仍拦截 → t=210 补修 SB → 解锁应急上线）
    sched4 = build_5mod_sched(
        maps, sa_init=False, sb_init=False, with_stm=False, with_retry2=False,
        fix_sa_at=T_FIX1, fix_sb_at=T_FIX2,
    )
    res4 = run_sched(fb, sched4, watch, idle4, noise_amp=0.0, noise_hz=0.0, seed=11)
    tm4 = res4["times"]
    f2_mid4 = cnt_win(tm4[p93["F2"]], T_FIX1, T_FIX2)
    se2_pre4 = cnt_win(tm4[p94["SE2"]], 0, T_FIX2)
    a2_pre4 = cnt_win(tm4[p94["A2"]], 0, T_FIX2)
    fall_first4 = first_t(tm4[p93["Fall"]])
    se2_first4 = first_t(tm4[p94["SE2"]])
    a2_94_late4 = cnt_win(tm4[p94["A2"]], LATE_T, STEPS)
    ok4 = (
        f2_mid4 >= 2
        and se2_pre4 == 0 and a2_pre4 == 0
        and fall_first4 is not None and fall_first4 >= T_FIX2
        and se2_first4 == fall_first4 + 1
        and a2_94_late4 >= 4
        and res4["idle"] == 0
    )
    results_ok["4_DOUBLE_FAULT_FULL_FIX"] = ok4
    log(
        f"    {'4_DOUBLE_FAULT_FULL_FIX':<24s}: mid(F2={f2_mid4},SE2/A2={se2_pre4}/{a2_pre4}) "
        f"post(Fall={fall_first4},SE2={se2_first4},A2_94_late={a2_94_late4}) idle4={res4['idle']} "
        f"({res4['dt']:.1f}s)  {'PASS' if ok4 else 'FAIL'}"
    )

    # 5. NO_FAIL_NO_DIAG（SA=SB=ON 且主路径 E3=ON 退采 A3 → D3=0 → SC_93/Fall/SE2_94/SY94/A2_94/LTM 全为 0）
    sched5 = build_5mod_sched(maps, sa_init=True, sb_init=True, with_stm=True, with_retry2=True, with_e3=True)
    res5 = run_sched(fb, sched5, watch, idle4, noise_amp=0.0, noise_hz=0.0, seed=11)
    tm5 = res5["times"]
    a3_late5 = cnt_win(tm5[p97["A3"]], LATE_T, STEPS)
    ok5 = (
        len(tm5[p97["D3"]]) == 0
        and len(tm5[p93["SC"]]) == 0
        and len(tm5[p93["Fall"]]) == 0
        and len(tm5[p94["SE2"]]) == 0
        and len(tm5[p94["SY"]]) == 0
        and len(tm5[p94["A2"]]) == 0
        and len(tm5[p99["LTM"]]) == 0
        and a3_late5 >= 4
        and res5["idle"] == 0
    )
    results_ok["5_NO_FAIL_NO_DIAG"] = ok5
    log(
        f"    {'5_NO_FAIL_NO_DIAG':<24s}: D3={len(tm5[p97['D3']])} SC93={len(tm5[p93['SC']])} "
        f"Fall={len(tm5[p93['Fall']])} SE2_94={len(tm5[p94['SE2']])} A2_94={len(tm5[p94['A2']])} "
        f"A3_97_late={a3_late5} idle4={res5['idle']} ({res5['dt']:.1f}s)  {'PASS' if ok5 else 'FAIL'}"
    )

    # 6. P93_NATIVE_DIAG（仅测 P93 原生 SA=OFF, SB=SC=ON → F1_late>=4, F2/F3/Fall=0, idle8=0）
    sched6 = build_p93_native_sched(maps)
    idle8 = idle4 | groups["P94"] | groups["P96"] | groups["P97"] | groups["P99"]
    res6 = run_sched(fb, sched6, watch, idle8, noise_amp=0.0, noise_hz=0.0, seed=11)
    tm6 = res6["times"]
    f1_late6 = cnt_win(tm6[p93["F1"]], LATE_T, STEPS)
    ok6 = (
        f1_late6 >= 4
        and len(tm6[p93["F2"]]) == 0
        and len(tm6[p93["F3"]]) == 0
        and len(tm6[p93["Fall"]]) == 0
        and res6["idle"] == 0
    )
    results_ok["6_P93_NATIVE_DIAG"] = ok6
    log(
        f"    {'6_P93_NATIVE_DIAG':<24s}: F1_late={f1_late6} F2/F3/Fall={len(tm6[p93['F2']])}/"
        f"{len(tm6[p93['F3']])}/{len(tm6[p93['Fall']])} idle8={res6['idle']} "
        f"({res6['dt']:.1f}s)  {'PASS' if ok6 else 'FAIL'}"
    )

    # 7. NOISY_5MOD × 3 (amp=0.04, seeds=[11, 22, 33])
    noisy_pass = 0
    for sd in NOISE_SEEDS:
        res_n = run_sched(fb, sched1, watch, idle4, noise_amp=NOISE_AMP, noise_hz=NOISE_HZ, seed=sd)
        ok_n = eval_healthy_auto_arb(res_n, maps, f"7_NOISY_5MOD_S{sd}")
        results_ok[f"7_NOISY_5MOD_S{sd}"] = ok_n
        if ok_n:
            noisy_pass += 1

    # 8. BLANK
    res8 = run_sched(fb, {}, [], set(), noise_amp=0.0, noise_hz=0.0, seed=11)
    ok8 = (res8["total"] == 0)
    results_ok["8_BLANK"] = ok8
    log(f"    {'8_BLANK':<24s}: total={res8['total']} ({res8['dt']:.1f}s)  {'PASS' if ok8 else 'FAIL'}")

    # 最终 md5 校验
    md5_2 = md5_file(w_path)
    md5_ok = (md5_1 == md5_2)
    all_pass = all(results_ok.values()) and md5_ok and (new_nnz == EXPECTED_NNZ)

    hr()
    log(f"[3] 验收汇总（总耗时 {time.time() - t_all:.1f}s）")
    log(f"    - Clean 6 题 + BLANK           : {sum(1 for k, v in results_ok.items() if not k.startswith('7_') and v)}/7 PASS")
    log(f"    - Noisy amp={NOISE_AMP:.2f} (3 seeds)     : {noisy_pass}/{len(NOISE_SEEDS)} PASS")
    log(f"    - 冻结权重校验                 : nnz={new_nnz:,} (Δ=+{OUR_ADD}), md5_ok={md5_ok} ({md5_2})")
    log(f"    - 最终判定                     : {'ALL PASS' if all_pass else 'FAIL'}")
    hr()
    close_log()
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
