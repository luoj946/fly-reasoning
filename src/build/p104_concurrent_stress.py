"""P104（7e）：九模块 + 三阶闭环全并发统计压测与零串扰体检（只读审计 data/fly-data-feedback）

问题
----
P100–P103 在冻结权重体系上建成了 P96→P97→P99→P97 三阶自愈闭环，并完成了全脑 AND/MIX 门抗噪加固
（W_AND=0.079, W_MIX=0.45，单发底噪上限 amp=0.06）。但此前所有闭环验收中，P90–P95 共 6 套既有认知
模块均处于休眠对照态（idle6=0），且底噪验证仅覆盖单闭环 × 2 seed。

本实验**不修改任何权重**（只读 data/fly-data-feedback，nnz=25,583,425，md5 严格锁定），在单次
380 拍仿真中将**全脑九套认知模块（230 个设计节点）同步激活并发运行**，共用同一根 E 链 V1/V4 总线，
并跨 5 组随机种子（seed ∈ {11, 22, 33, 44, 55}）做 amp=0.00 / 0.04 / 0.06 双指标统计体检：

  - P90（单槽锁存）      ：V1 写 S0=ON → 末窗保持 80/80
  - P91（双槽 AND）      ：V1 写 SA91=SB91=ON → 末窗双槽 80/80 且 Z91 ≥ 4
  - P92（三槽诊断-局部） ：仅写 SB92=SC92=ON（SA92=OFF）→ 末窗 F1 ≥ 4，SA92/F2/F3/Fall 静默
  - P93（三槽诊断-满载） ：全写 SA93=SB93=SC93=ON → 末窗三槽 80/80 且 F1/F2/F3/Fall 全部 ≥ 4
  - P94（犹豫与回溯）    ：写 SX94=ON（SE94=OFF）+ t=35 点 ZD94 → D94 擦除 SX94；
                           t=150 写备选 SY94=SE2_94=ON（与 P97 重试窗充分错峰，避免 V1 总线预充电耦合）
                           → 末窗 SX94=A94=0, SY94=SE2_94=80, A2_94 ≥ 4
  - P95（无反馈惊讶）    ：t=19 写 S1=S2=ON，t=35 点 ZD95，t=36 经 V4 擦除 S2 → 失配锁存 W95=80/80
  - P96→P97→P99→P97     ：三阶自愈闭环（0 外部 REV/SE2/ZD97），严格满足
                           D3[0] < REV[0] < P1 < D3[1] < REV[1] < LTM < SE2，STM 自然遗忘后
                           第 3 轮重试 SC1 翻盘 A2 ≥ 4 且末窗稳定保持

理论噪声边界解析（W_AND=0.079, decay=0.818731, v_ss=0.903077）
--------------------------------------------------------------------
  - 单发底噪峰：v_1hit(amp) = 0.9031 + amp
      amp=0.04 → 0.9431 < 1.0；amp=0.06 → 0.9631 < 1.0（单发均免疫）
  - 连续两拍连击峰：v_2hit(amp) = 0.9031 + (1 + decay) * amp = 0.9031 + 1.8187 * amp
      amp=0.04 → 0.9758 < 1.0（二连击免疫 → 严格零毛刺安全区）
      amp=0.06 → 1.0122 > 1.0（越过二连击阈值 → 长暴露单腿预充电门进入偶发单拍毛刺边缘区）
  因此本实验对每个 seed 同时统计两个正交指标：
    1. STRICT（严格零毛刺）：九模块全对且未激活诊断门（P92 F2/F3/Fall）与 P97 D3 全程零毛刺；
    2. FUNC  （功能稳态）  ：九模块全部末窗稳态与最终翻盘决策正确（验证二连击毛刺不摧毁系统功能）。

体检矩阵（13 runs，只读 data/fly-data-feedback）
--------------------------------------------------------------------
  1. BLANK           ：amp=0.00, seed=11 → 全脑 0 放电
  2. LOOP_ONLY_CLEAN ：amp=0.00, seed=11 → 仅三阶闭环（P90–P95 休眠 idle6=0），作零串扰时序基线
  3. ALL9_CLEAN      ：amp=0.00, seed=11 → 九模块全并发，验证 9/9 STRICT PASS 且三阶闭环时序 0 偏移
  4. ALL9_AMP004 × 5 ：amp=0.04, noise_hz=1.2, seed ∈ {11,22,33,44,55} → 验收 5/5 STRICT PASS
  5. ALL9_AMP006 × 5 ：amp=0.06, noise_hz=1.2, seed ∈ {11,22,33,44,55} → 量化二连击边缘区 FUNC vs STRICT

判据：BLANK=0；LOOP_ONLY 与 ALL9_CLEAN 三阶闭环时序 0 偏移且 9/9 STRICT PASS；
      amp=0.04 跨 5 seed 达到 5/5 STRICT PASS；amp=0.06 跨 5 seed 达到 5/5 FUNC PASS 并量化毛刺率；
      nnz=25,583,425；md5 前后严格一致。日志写入 results/p104_stdout.txt。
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
DFRZ = os.path.join(ROOT, "data", "fly-data-feedback")          # 只读：P103 三阶闭环冻结基线
LOG_PATH = os.path.join(ROOT, "results", "p104_stdout.txt")

STEPS = 380
DRIVE = 25.0
GAIN = 0.3
WIN = 12
T_ZD = 35
T_MUT1 = 36                             # Round 1 环境突变（P96 SA96 与 P95 S2_95 同步经 V4 擦除）
T_STM_WRITE = 50                        # 写入 P99 STM
T_RETRY2 = 92                           # P97 Round 2 重试 SC1
T_P94_ALT = 150                         # P94 写入备选 SY94 & SE2_94（与 T_RETRY2/T_RETRY3 充分错峰）
T_RETRY3 = 230                          # P97 Round 3 重试 SC1（STM 自然遗忘后）
LATE_T = 300                            # 末窗 [300, 380) 共 80 拍
LATE_N = STEPS - LATE_T
NOISE_HZ = 1.2
SEEDS = [11, 22, 33, 44, 55]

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

EXPECTED_NNZ = 25583425
EXPECTED_MD5 = "80097c41764d45fc94f3d3c2212831ef"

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


# ────────────────────────────────────────────────────────── 反推全部九套 fabric 及完整端口映射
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
        f3_n = [fn for fn in f_ns if fall_n in posts_of(fn, W_F3_FALL)][0]
        sc_n = [sx for sx in s_ids if sx in pres_of(fall_n, W_AND)][0]
        ab = sorted(sx for sx in s_ids if sx != sc_n)
        sa_n, sb_n = ab[0], ab[1]
        f1_n = [fn for fn in f_ns if set(pair_ands[fn]) == {sb_n, sc_n}][0]
        f2_n = [fn for fn in f_ns if set(pair_ands[fn]) == {sa_n, sc_n}][0]
        m = {
            "SA": sa_n, "SB": sb_n, "SC": sc_n,
            "F1": f1_n, "F2": f2_n, "F3": f3_n, "Fall": fall_n,
            "SelA_S": sels[sa_n][0], "SelA_R": sels[sa_n][1],
            "SelB_S": sels[sb_n][0], "SelB_R": sels[sb_n][1],
            "SelC_S": sels[sc_n][0], "SelC_R": sels[sc_n][1],
        }
        return ns + f_ns + [fall_n], m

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


def build_loop_only_sched(maps):
    p96, p97, p99 = maps["P96"], maps["P97"], maps["P99"]
    sched = {}
    add_write(sched, VAL_POS["V1"], "V1", [p96["SelP_S"], p96["SelA_S"], p97["SelC1_S"]])
    add_write(sched, T_STM_WRITE, "V1", [p99["SelM_S"]])
    sched.setdefault(T_ZD, []).append(p96["ZD"])
    add_write(sched, T_MUT1, "V4", [p96["SelA_R"]])
    add_write(sched, T_RETRY2, "V1", [p97["SelC1_S"]])
    add_write(sched, T_RETRY3, "V1", [p97["SelC1_S"]])
    return sched


def build_all9_concurrent_sched(maps):
    p90, p91, p92, p93 = maps["P90"], maps["P91"], maps["P92"], maps["P93"]
    p94, p95, p96, p97, p99 = maps["P94"], maps["P95"], maps["P96"], maps["P97"], maps["P99"]
    sched = {}

    # t=19..30（共享 V1 写窗）：同步写入 9 套模块的初始状态
    sels_v1_init = [
        p90["Sel0_S"],                                          # P90: S0=ON
        p91["SelA_S"], p91["SelB_S"],                           # P91: SA=SB=ON
        p92["SelB_S"], p92["SelC_S"],                           # P92: SB=SC=ON, SA=OFF (局部诊断 F1 独亮)
        p93["SelA_S"], p93["SelB_S"], p93["SelC_S"],            # P93: SA=SB=SC=ON (满载诊断 Fall 全亮)
        p94["SelX_S"],                                          # P94: SX=ON, SE=OFF (触发犹豫回溯)
        p95["Sel1_S"], p95["Sel2_S"],                           # P95: S1=S2=ON (初始一致)
        p96["SelP_S"], p96["SelA_S"],                           # P96: SP=SA=ON (初始一致)
        p97["SelC1_S"],                                         # P97: SC1=ON (进入三阶闭环)
    ]
    add_write(sched, VAL_POS["V1"], "V1", sels_v1_init)

    # t=35：同步点火 ZD94 / ZD95 / ZD96（绝不触碰 ZD97）
    sched.setdefault(T_ZD, []).extend([p94["ZD"], p95["ZD"], p96["ZD"]])

    # t=36..47（共享 V4 擦除窗）：P95 S2 与 P96 SA 同步突变
    add_write(sched, T_MUT1, "V4", [p95["Sel2_R"], p96["SelA_R"]])

    # t=50..61：写入 P99 STM
    add_write(sched, T_STM_WRITE, "V1", [p99["SelM_S"]])

    # t=92..103：P97 Round 2 重试 SC1
    add_write(sched, T_RETRY2, "V1", [p97["SelC1_S"]])

    # t=150..161：P94 犹豫擦除 SX94 后写入备选 SY94 & SE2_94（与 P97 重试窗充分错峰）
    add_write(sched, T_P94_ALT, "V1", [p94["SelY_S"], p94["SelE2_S"]])

    # t=230..241：P97 Round 3 重试 SC1（STM 自然遗忘后）
    add_write(sched, T_RETRY3, "V1", [p97["SelC1_S"]])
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


def eval_loop(r, maps):
    p97, p99 = maps["P97"], maps["P99"]
    ts, fst, lst = r["times"], r["first"], r["last"]
    d3_ts = ts[p97["D3"]]
    rev_ts = ts[p99["REV"]]
    stm_last = lst[p99["STM"]]
    p1_f, ltm_f, se2_f = fst[p99["P1"]], fst[p99["LTM"]], fst[p97["SE2"]]
    stm_l = cnt_win(ts, p99["STM"], LATE_T, STEPS)
    ltm_l = cnt_win(ts, p99["LTM"], LATE_T, STEPS)
    se2_l = cnt_win(ts, p97["SE2"], LATE_T, STEPS)
    sc2_l = cnt_win(ts, p97["SC2"], LATE_T, STEPS)
    a2_l = cnt_win(ts, p97["A2"], LATE_T, STEPS)
    d3_r3 = cnt_win(ts, p97["D3"], T_RETRY3, STEPS)

    # 功能稳态判定：两次真实受挫内生巩固 LTM→SE2，STM 自然遗忘后第 3 轮成功翻盘 A2
    func_ok = (
        len(d3_ts) >= 2 and len(rev_ts) >= 2
        and p1_f is not None and ltm_f is not None and se2_f is not None
        and d3_ts[0] < rev_ts[0] < p1_f < d3_ts[1] < rev_ts[1] < ltm_f < se2_f
        and stm_last is not None and stm_last < T_RETRY3
        and stm_l == 0 and ltm_l == LATE_N and se2_l == LATE_N
        and sc2_l == LATE_N and a2_l >= 4
    )
    # 严格零毛刺判定：除两次真实受挫外，D3/REV 全程零额外二连击毛刺
    strict_ok = func_ok and (len(d3_ts) == 2 and len(rev_ts) == 2 and d3_r3 == 0)
    info = {
        "D3": d3_ts, "REV": rev_ts, "P1": p1_f, "LTM": ltm_f, "SE2": se2_f,
        "STM_last": stm_last, "A2_l": a2_l, "D3_extra": max(0, len(d3_ts) - 2),
    }
    return strict_ok, func_ok, info


def eval_all9(r, maps):
    ts, cnt, fst, lst = r["times"], r["counts"], r["first"], r["last"]
    p90, p91, p92, p93 = maps["P90"], maps["P91"], maps["P92"], maps["P93"]
    p94, p95 = maps["P94"], maps["P95"]

    strict_chk, func_chk = {}, {}

    # P90
    ok90 = (cnt_win(ts, p90["S0"], LATE_T, STEPS) == LATE_N)
    strict_chk["P90"] = func_chk["P90"] = ok90

    # P91
    ok91 = (
        cnt_win(ts, p91["SA"], LATE_T, STEPS) == LATE_N
        and cnt_win(ts, p91["SB"], LATE_T, STEPS) == LATE_N
        and cnt_win(ts, p91["Z"], LATE_T, STEPS) >= 4
    )
    strict_chk["P91"] = func_chk["P91"] = ok91

    # P92（仅 SB=SC=ON → F1 独亮；末窗 F2/F3/Fall 静默或偶发单拍毛刺）
    p92_glitches = cnt[p92["F2"]] + cnt[p92["F3"]] + cnt[p92["Fall"]]
    func_chk["P92"] = (
        cnt[p92["SA"]] == 0
        and cnt_win(ts, p92["SB"], LATE_T, STEPS) == LATE_N
        and cnt_win(ts, p92["SC"], LATE_T, STEPS) == LATE_N
        and cnt_win(ts, p92["F1"], LATE_T, STEPS) >= 4
        and cnt_win(ts, p92["F2"], LATE_T, STEPS) <= 1
        and cnt_win(ts, p92["F3"], LATE_T, STEPS) <= 1
        and cnt_win(ts, p92["Fall"], LATE_T, STEPS) <= 1
    )
    strict_chk["P92"] = func_chk["P92"] and (p92_glitches == 0)

    # P93（全 3 槽满载 ON）
    ok93 = (
        cnt_win(ts, p93["SA"], LATE_T, STEPS) == LATE_N
        and cnt_win(ts, p93["SB"], LATE_T, STEPS) == LATE_N
        and cnt_win(ts, p93["SC"], LATE_T, STEPS) == LATE_N
        and cnt_win(ts, p93["F1"], LATE_T, STEPS) >= 4
        and cnt_win(ts, p93["F2"], LATE_T, STEPS) >= 4
        and cnt_win(ts, p93["F3"], LATE_T, STEPS) >= 4
        and cnt_win(ts, p93["Fall"], LATE_T, STEPS) >= 4
    )
    strict_chk["P93"] = func_chk["P93"] = ok93

    # P94（犹豫擦除 SX 后切换备选 SY & SE2 → A2）
    sx_f, d_f, sx_l = fst[p94["SX"]], fst[p94["D"]], lst[p94["SX"]]
    ok94 = (
        sx_f is not None and d_f is not None and sx_l is not None
        and sx_f < d_f <= sx_l < T_P94_ALT
        and cnt[p94["A"]] == 0
        and cnt_win(ts, p94["SX"], LATE_T, STEPS) == 0
        and cnt_win(ts, p94["SY"], LATE_T, STEPS) == LATE_N
        and cnt_win(ts, p94["SE2"], LATE_T, STEPS) == LATE_N
        and cnt_win(ts, p94["A2"], LATE_T, STEPS) >= 4
    )
    strict_chk["P94"] = func_chk["P94"] = ok94

    # P95（无反馈惊讶检测）
    w95_f = fst[p95["W"]]
    ok95 = (
        w95_f is not None and w95_f > T_MUT1
        and cnt_win(ts, p95["S1"], LATE_T, STEPS) == LATE_N
        and cnt_win(ts, p95["S2"], LATE_T, STEPS) == 0
        and cnt_win(ts, p95["W"], LATE_T, STEPS) == LATE_N
    )
    strict_chk["P95"] = func_chk["P95"] = ok95

    # P96→P97→P99→P97 三阶自愈闭环
    loop_strict, loop_func, loop_info = eval_loop(r, maps)
    strict_chk["LOOP3"] = loop_strict
    func_chk["LOOP3"] = loop_func

    strict_fail = [k for k, v in strict_chk.items() if not v]
    func_fail = [k for k, v in func_chk.items() if not v]
    glitches = {"p92_off_gate": p92_glitches, "d3_extra": loop_info["D3_extra"]}
    return len(strict_fail) == 0, len(func_fail) == 0, strict_fail, func_fail, loop_info, glitches


def main():
    init_log(LOG_PATH)
    t_all = time.time()
    hr()
    log("P104（7e）：九模块 + 三阶闭环全并发统计压测与零串扰体检（只读 data/fly-data-feedback）")
    log(f"只读基线: {DFRZ}")
    hr()

    w_path = os.path.join(DFRZ, "weights.npz")
    md5_1 = md5_file(w_path)
    W0 = read_W(DFRZ)
    chain_set = set(E) | set(I_LIST)
    assert W0.nnz == EXPECTED_NNZ, f"nnz={W0.nnz} ≠ {EXPECTED_NNZ}"
    assert md5_1 == EXPECTED_MD5, f"md5={md5_1} ≠ {EXPECTED_MD5}"

    groups, maps = inspect_all_9_fabrics(W0, chain_set)
    all_9_set = set().union(*groups.values())
    idle6_set = set().union(*(groups[k] for k in ("P90", "P91", "P92", "P93", "P94", "P95")))
    watch = sorted(chain_set | all_9_set)
    log(f"[1] 基线核验: nnz={W0.nnz:,}  md5_1={md5_1}  九套 fabric 节点={len(all_9_set)}")
    del W0
    gc.collect()

    fb = load_fb(DFRZ, "data/fly-data-feedback")
    sched_loop = build_loop_only_sched(maps)
    sched_all9 = build_all9_concurrent_sched(maps)

    # Part A: 空白对照 + 单闭环基线 + 全并发无噪基准
    hr("-")
    log("[2] Part A：空白对照 & 单闭环 vs 九模块全并发零串扰对标（amp=0.00, seed=11）")
    hr("-")

    r_blank = run_sched(fb, {}, watch, noise_amp=0.0, noise_hz=0.0, seed=11)
    ok_blank = (r_blank["total"] == 0)
    log(f"    BLANK           : total={r_blank['total']}  ({r_blank['elapsed']:.1f}s)  "
        f"{'PASS' if ok_blank else 'FAIL'}")

    r_loop = run_sched(fb, sched_loop, watch, noise_amp=0.0, noise_hz=0.0, seed=11)
    ok_loop_s, ok_loop_f, info_loop_base = eval_loop(r_loop, maps)
    idle6_base = sum(r_loop["counts"][n] for n in idle6_set)
    ok_loop_only = ok_loop_s and (idle6_base == 0)
    log(f"    LOOP_ONLY_CLEAN : D3={info_loop_base['D3']} REV={info_loop_base['REV']} "
        f"P1={info_loop_base['P1']} LTM={info_loop_base['LTM']} SE2={info_loop_base['SE2']} "
        f"STM_last={info_loop_base['STM_last']} A2={info_loop_base['A2_l']} idle6={idle6_base} "
        f"({r_loop['elapsed']:.1f}s)  {'PASS' if ok_loop_only else 'FAIL'}")

    r_clean = run_sched(fb, sched_all9, watch, noise_amp=0.0, noise_hz=0.0, seed=11)
    ok_clean_s, ok_clean_f, sfail_c, ffail_c, info_clean, _ = eval_all9(r_clean, maps)
    zero_shift = (
        info_clean["D3"] == info_loop_base["D3"]
        and info_clean["REV"] == info_loop_base["REV"]
        and info_clean["P1"] == info_loop_base["P1"]
        and info_clean["LTM"] == info_loop_base["LTM"]
        and info_clean["SE2"] == info_loop_base["SE2"]
        and info_clean["STM_last"] == info_loop_base["STM_last"]
    )
    log(f"    ALL9_CLEAN      : D3={info_clean['D3']} REV={info_clean['REV']} "
        f"P1={info_clean['P1']} LTM={info_clean['LTM']} SE2={info_clean['SE2']} "
        f"STM_last={info_clean['STM_last']} A2={info_clean['A2_l']} "
        f"zero_shift={zero_shift} sfail={sfail_c} ({r_clean['elapsed']:.1f}s)  "
        f"{'PASS' if (ok_clean_s and zero_shift) else 'FAIL'}")

    ts, cnt, fst, lst = r_clean["times"], r_clean["counts"], r_clean["first"], r_clean["last"]
    p90, p91, p92, p93, p94, p95 = (maps[k] for k in ("P90", "P91", "P92", "P93", "P94", "P95"))
    log(f"      ├─ P90: S0_late={cnt_win(ts, p90['S0'], LATE_T, STEPS)}/{LATE_N}")
    log(f"      ├─ P91: SA/SB={cnt_win(ts, p91['SA'], LATE_T, STEPS)}/{cnt_win(ts, p91['SB'], LATE_T, STEPS)} "
        f"Z_late={cnt_win(ts, p91['Z'], LATE_T, STEPS)}")
    log(f"      ├─ P92: SA={cnt[p92['SA']]} SB/SC={cnt_win(ts, p92['SB'], LATE_T, STEPS)}/"
        f"{cnt_win(ts, p92['SC'], LATE_T, STEPS)} F1_late={cnt_win(ts, p92['F1'], LATE_T, STEPS)} "
        f"F2/F3/Fall={cnt[p92['F2']]}/{cnt[p92['F3']]}/{cnt[p92['Fall']]}")
    log(f"      ├─ P93: F1/F2/F3/Fall_late={cnt_win(ts, p93['F1'], LATE_T, STEPS)}/"
        f"{cnt_win(ts, p93['F2'], LATE_T, STEPS)}/{cnt_win(ts, p93['F3'], LATE_T, STEPS)}/"
        f"{cnt_win(ts, p93['Fall'], LATE_T, STEPS)}")
    log(f"      ├─ P94: SX=[{fst[p94['SX']]}..{lst[p94['SX']]}] D={fst[p94['D']]} A={cnt[p94['A']]} "
        f"SY/SE2={cnt_win(ts, p94['SY'], LATE_T, STEPS)}/{cnt_win(ts, p94['SE2'], LATE_T, STEPS)} "
        f"A2_late={cnt_win(ts, p94['A2'], LATE_T, STEPS)}")
    log(f"      └─ P95: S1/S2_late={cnt_win(ts, p95['S1'], LATE_T, STEPS)}/"
        f"{cnt_win(ts, p95['S2'], LATE_T, STEPS)} W95_first={fst[p95['W']]} "
        f"W95_late={cnt_win(ts, p95['W'], LATE_T, STEPS)}/{LATE_N}")

    # Part B: 跨 5 组 seed × 2 档底噪统计压测（双指标：STRICT 零毛刺 vs FUNC 功能稳态）
    hr("-")
    log(f"[3] Part B：九模块全并发跨 5 seed 统计压测（noise_hz={NOISE_HZ}, seeds={SEEDS}）")
    log("    理论二连击峰 v_2hit(W_AND=0.079) = 0.9031 + 1.8187*amp : amp=0.04→0.9758(<1) | amp=0.06→1.0122(>1)")
    hr("-")

    stat_strict, stat_func, stat_glitches = {}, {}, {}
    for amp in (0.04, 0.06):
        n_s, n_f, g_p92, g_d3 = 0, 0, 0, 0
        for sd in SEEDS:
            r = run_sched(fb, sched_all9, watch, noise_amp=amp, noise_hz=NOISE_HZ, seed=sd)
            ok_s, ok_f, sf, ff, info, gl = eval_all9(r, maps)
            n_s += int(ok_s)
            n_f += int(ok_f)
            g_p92 += gl["p92_off_gate"]
            g_d3 += gl["d3_extra"]
            log(f"    amp={amp:.2f} seed={sd:2d} | D3={info['D3']} P1={info['P1']} LTM={info['LTM']} "
                f"SE2={info['SE2']} A2={info['A2_l']} gl(P92/D3)={gl['p92_off_gate']}/{gl['d3_extra']} "
                f"({r['elapsed']:.1f}s) | STRICT={'PASS' if ok_s else 'GLITCH'} FUNC={'PASS' if ok_f else 'FAIL'}")
        stat_strict[amp], stat_func[amp], stat_glitches[amp] = n_s, n_f, (g_p92, g_d3)
        log(f"    >>> amp={amp:.2f} 统计汇总: STRICT={n_s}/{len(SEEDS)}  FUNC={n_f}/{len(SEEDS)}  "
            f"累计二连击毛刺(P92/D3)={g_p92}/{g_d3}")

    # 校验 md5 未变
    md5_2 = md5_file(w_path)
    md5_ok = (md5_1 == md5_2 == EXPECTED_MD5)
    all_pass = (
        ok_blank and ok_loop_only and ok_clean_s and zero_shift
        and stat_strict[0.04] == len(SEEDS)
        and stat_func[0.06] == len(SEEDS)
        and md5_ok
    )

    hr()
    log(f"[4] 验收汇总（总耗时 {time.time() - t_all:.1f}s）")
    log(f"    - BLANK=0 / LOOP_ONLY / ALL9_CLEAN / zero_shift  : "
        f"{ok_blank} / {ok_loop_only} / {ok_clean_s} / {zero_shift}")
    log(f"    - amp=0.04（二连击免疫区，5 seeds）              : "
        f"STRICT={stat_strict[0.04]}/{len(SEEDS)}, FUNC={stat_func[0.04]}/{len(SEEDS)}, "
        f"毛刺(P92/D3)={stat_glitches[0.04][0]}/{stat_glitches[0.04][1]}")
    log(f"    - amp=0.06（二连击边缘区，5 seeds）              : "
        f"STRICT={stat_strict[0.06]}/{len(SEEDS)}, FUNC={stat_func[0.06]}/{len(SEEDS)}, "
        f"毛刺(P92/D3)={stat_glitches[0.06][0]}/{stat_glitches[0.06][1]}")
    log(f"    - 冻结权重校验                                   : nnz={EXPECTED_NNZ:,}, md5_ok={md5_ok} ({md5_2})")
    log(f"    - 最终判定                                       : {'ALL PASS' if all_pass else 'FAIL'}")
    hr()
    close_log()
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
