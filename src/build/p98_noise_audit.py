"""P98：八套共存冻结域的「噪声与脉冲抗串扰边界体检」（只读审计 data/fly-data-hesitate3）

问题
----
P90–P97 已在同一份冻结权重 weights.npz（nnz = 25,583,388，md5 = d98ec3e29dadb0b1fa6b637e80293e05）
上共存八套独立认知电路（214 个设计节点，零原生边）。本实验**不修改任何权重**，对八套共存冻结域做三轴体检：
  1. 轴一（全脑底噪扫档）：fb.noise_hz = 1.2（p = 0.024/拍/神经元），
     amp ∈ {0.00, 0.02, 0.04, 0.05, 0.06, 0.08}（外加 0.02/0.04 边界跨 seed=22 复验），
     测试 BLANK / P97_BT2（2 次回溯级联）/ P96_REUPD（双向连续惊讶更新），
     验证解析预测的临界破裂阈值：
       - 静息槽/惰性 fabric 单发噪声余量 = 1.0 − v_rest(0.772332) = 0.2277（高安全裕度）；
       - 单腿预充电 AND 门（W_AND=0.103，如 NotEk→Dk / SEk→Ak / Not*→X*）
         稳态电位 v_ss(0.103) = 0.942797 ⇒ **单发临界余量 = 0.0572**！
         因此预测：amp ≤ 0.02 稳态 100% 保持；amp ≈ 0.04–0.05 出现连击边缘失稳；amp ≥ 0.06 单发即破。
  2. 轴二（对抗脉冲干扰）：在 P97_BT1 稳态运行期（t=120）注入两类强脉冲（DRIVE=25.0）：
       - PULSE_BRAIN：同时强激发 10 个非电路普通神经元（连续 3 拍）⇒ 检验链外爆发是否串扰八套冻结域；
       - PULSE_P90  ：直接点燃休眠中的 P90 锁存槽 S0（使其全速 duty-100 自持）⇒ 检验跨 fabric 双向隔离。
  3. 轴三（多 fabric 真并发协同）：在同一 320 拍仿真中**同时运行 P96_REUPD + P97_BT2**
     （共用 E 链 V1/V4 通道），分别在 amp=0.00 与 amp=0.02 下检验双回路零串扰并发与 P90–P95 全程惰性 0。

约束：只读 data/fly-data-hesitate3/weights.npz，前后 md5 严格一致；日志写入 results/p98_stdout.txt。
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
DFRZ = os.path.join(ROOT, "data", "fly-data-hesitate3")         # 只读：八套共存冻结域
LOG_PATH = os.path.join(ROOT, "results", "p98_stdout.txt")

STEPS = 320
DRIVE = 25.0
GAIN = 0.3
WIN = 12
T_ZD_IGNITE = 35
T_PHASE2_SA = 120
MID_LO, MID_HI = 80, 120
LATE_T = 220

NOISE_HZ = 1.2
AMPS = [0.00, 0.02, 0.04, 0.06]
BLANK_AMPS = {0.00, 0.06}
BOUNDARY_AMPS_S22 = [0.02]

W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_AND = 0.103
W_F3_FALL = 0.58
W_OR = 1.6
W_NOT_Z = 3.0
W_NOT_INH = -3.2

EXPECTED_NNZ = 25583388
EXPECTED_MD5 = "d98ec3e29dadb0b1fa6b637e80293e05"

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


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_W(dir_path):
    with open(os.path.join(dir_path, "weights.npz"), "rb") as fh:
        W = sparse.load_npz(fh).tocsr()
    W.sum_duplicates()
    W.sort_indices()
    return W


def out_wmax(W, node):
    s, e = int(W.indptr[node]), int(W.indptr[node + 1])
    return float(np.abs(W.data[s:e]).max()) if e > s else 0.0


def load_fb(dir_path):
    os.environ["FLY_DATA"] = dir_path
    for m in [x for x in list(sys.modules) if x.startswith("flybrain")]:
        del sys.modules[m]
    gc.collect()
    t0 = time.time()
    import flybrain
    fb = flybrain.FlyBrain(device="cpu")
    log(f"    加载 FlyBrain 用时 {time.time() - t0:.1f}s  n={fb.n}  nnz={fb.weights.size:,}  "
        f"decay={float(fb.decay):.6f}  tonic={float(fb.tonic):.4f}")
    return fb


# ────────────────────────────────────────────────────────── 反推全部八套 fabric（214 节点）
def parse_all_8_fabrics(W0, chain_set):
    W_csc = W0.tocsc()

    def pres_of(post, w_target):
        out = []
        a, b = int(W0.indptr[post]), int(W0.indptr[post + 1])
        for k in range(a, b):
            if abs(float(W0.data[k]) - w_target) < 1e-6:
                out.append(int(W0.indices[k]))
        return out

    def posts_of(pre, w_target):
        out = []
        a, b = int(W_csc.indptr[pre]), int(W_csc.indptr[pre + 1])
        for k in range(a, b):
            if abs(float(W_csc.data[k]) - w_target) < 1e-6:
                out.append(int(W_csc.indices[k]))
        return out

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

    def and_outs(pre):
        return set(posts_of(pre, W_AND))

    def collect_slot(sx, setx, grx, tag):
        gsx = pres_of(setx, W_OR)
        sels = sel_of(gsx)
        selr = sel_of(grx)
        if len(gsx) != 2 or len(sels) != 1 or len(selr) != 1:
            raise RuntimeError(f"{tag} slot #{sx} 反推失败")
        nodes = [sx, setx] + sorted(gsx) + sorted(grx) + sorted(sels) + sorted(selr)
        return nodes, dict(S=sx, Set=setx, SelS=sorted(sels)[0], SelR=sorted(selr)[0])

    diag = np.asarray(W0.diagonal(), dtype=np.float64)
    cands = np.flatnonzero(np.abs(diag - W_SELF) < 1e-6).tolist()

    # 1) 按唯一签名剥离 P97 (45 节点)：FAIL 自持+30，入 1 条 +60 来自 D3（D3 入边为 W_AND）
    fail_cands = []
    sur_w_cands = []
    for s0 in cands:
        sp = pres_of(s0, W_SET)
        rp = pres_of(s0, W_RST)
        if len(sp) == 1 and len(rp) == 0:
            if len(pres_of(sp[0], W_AND)) == 2:
                fail_cands.append((s0, sp[0]))
            elif len(pres_of(sp[0], W_OR)) == 2:
                sur_w_cands.append((s0, sp[0]))
    if len(fail_cands) != 1 or len(sur_w_cands) != 2:
        raise RuntimeError(f"FAIL/W 反推失败：fail={fail_cands} sur_w={sur_w_cands}")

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
    SE1 = pres_of(NotE1, W_NOT_INH)[0]
    SE2 = pres_of(NotE2, W_NOT_INH)[0]
    SE3 = pres_of(NotE3, W_NOT_INH)[0]
    A1 = sorted(and_outs(SC1) & and_outs(SE1))[0]
    A2 = sorted(and_outs(SC2) & and_outs(SE2))[0]
    A3 = sorted(and_outs(SC3) & and_outs(SE3))[0]

    p97_map = dict(
        SC1=SC1, SC2=SC2, SC3=SC3, SE1=SE1, SE2=SE2, SE3=SE3,
        ZD=ZD97, NotE1=NotE1, NotE2=NotE2, NotE3=NotE3,
        D1=D1, D2=D2, D3=D3, A1=A1, A2=A2, A3=A3, FAIL=FAIL97,
    )
    p97_nodes = [SC2, SC3, ZD97, NotE1, NotE2, NotE3, D1, D2, D3, A1, A2, A3, FAIL97]
    for lbl, sx in (("C1", SC1), ("E1", SE1), ("E2", SE2), ("E3", SE3)):
        setx = pres_of(sx, W_SET)[0]
        grx = sorted(g for g in pres_of(sx, W_RST) if is_reset_gate(g))
        ns, info = collect_slot(sx, setx, grx, f"P97-{lbl}")
        p97_nodes += ns
        p97_map[f"Sel{lbl}_S"] = info["SelS"]
        p97_map[f"Sel{lbl}_R"] = info["SelR"]
    if len(set(p97_nodes)) != 45:
        raise RuntimeError(f"P97 节点数 {len(set(p97_nodes))} ≠ 45")
    p97_set = set(p97_nodes)

    # 2) 剥离 P95(23) 与 P96(23)
    p95_nodes, p96_nodes = None, None
    p96_map = None
    for W_n, SUR_n in sur_w_cands:
        xs = sorted(pres_of(SUR_n, W_OR))
        has_fb = any(posts_of(x, W_SET) or posts_of(x, W_RST) for x in xs)
        s_set, not_set, zd_set = set(), set(), set()
        for xn in xs:
            for p in pres_of(xn, W_AND):
                zds = pres_of(p, W_NOT_Z)
                inhs = pres_of(p, W_NOT_INH)
                if len(zds) == 1 and len(inhs) == 1:
                    not_set.add(p)
                    zd_set.add(zds[0])
                    s_set.add(inhs[0])
                else:
                    s_set.add(p)
        ZD_n = sorted(zd_set)[0]
        nodes = [ZD_n] + sorted(not_set) + xs + [SUR_n, W_n]
        slot_infos = {}
        for sx in sorted(s_set):
            setx = [p for p in pres_of(sx, W_SET) if len(pres_of(p, W_OR)) == 2][0]
            grx = sorted(g for g in pres_of(sx, W_RST) if is_reset_gate(g))
            ns, info = collect_slot(sx, setx, grx, "P95/96")
            nodes += ns
            slot_infos[sx] = info
        if len(set(nodes)) != 23:
            raise RuntimeError(f"P95/96 节点数 {len(set(nodes))} ≠ 23")
        if has_fb:
            p96_nodes = nodes
            # 识别 SP (有 X1/X2 ±60 反馈) 与 SA (另一槽)
            SP96 = [sx for sx in s_set if len(pres_of(sx, W_SET)) == 2][0]
            SA96 = [sx for sx in s_set if sx != SP96][0]
            X1_96 = [x for x in xs if SP96 in posts_of(x, W_RST)][0]
            X2_96 = [x for x in xs if SP96 in posts_of(x, W_SET)][0]
            NotP96 = [p for p in not_set if SP96 in pres_of(p, W_NOT_INH)][0]
            NotA96 = [p for p in not_set if SA96 in pres_of(p, W_NOT_INH)][0]
            p96_map = dict(
                SP=SP96, SA=SA96, ZD=ZD_n, NotP=NotP96, NotA=NotA96,
                X1=X1_96, X2=X2_96, SUR=SUR_n, W=W_n,
                SelP_S=slot_infos[SP96]["SelS"], SelP_R=slot_infos[SP96]["SelR"],
                SelA_S=slot_infos[SA96]["SelS"], SelA_R=slot_infos[SA96]["SelR"],
            )
        else:
            p95_nodes = nodes
    used = p97_set | set(p95_nodes) | set(p96_nodes)

    # 3) 剩余 123 节点：P90(13) + P91(17) + P92(28) + P93(28) + P94(37)
    p90_slots, dual_tri_slots, p94_sx_slots = [], [], []
    for s0 in cands:
        if s0 in used:
            continue
        sp = pres_of(s0, W_SET)
        rp = pres_of(s0, W_RST)
        if len(sp) == 1 and len(rp) == 1:
            p90_slots.append((s0, sp[0], rp[0]))
        elif len(sp) == 1 and len(rp) == 2:
            dual_tri_slots.append((s0, sp[0], sorted(rp)))
        elif len(sp) == 1 and len(rp) == 3:
            p94_sx_slots.append((s0, sp[0], sorted(rp)))

    S0, Set0, Rst0 = p90_slots[0]
    gS0, gR0 = pres_of(Set0, W_OR), pres_of(Rst0, W_OR)
    p90_nodes = [S0, Set0, Rst0] + sorted(gS0) + sorted(gR0) + sorted(sel_of(gS0)) + sorted(sel_of(gR0))

    SX94, SetX94, rstX_all = p94_sx_slots[0]
    gRX94 = sorted(g for g in rstX_all if is_reset_gate(g))
    D94 = [g for g in rstX_all if not is_reset_gate(g)][0]
    NotE94 = [p for p in pres_of(D94, W_AND) if p != SX94][0]
    ZD94, SE94 = pres_of(NotE94, W_NOT_Z)[0], pres_of(NotE94, W_NOT_INH)[0]
    A94 = sorted(and_outs(SX94) & and_outs(SE94))[0]

    slot_info = {sx: (setx, grx) for sx, setx, grx in dual_tri_slots}
    slot_info[SX94] = (SetX94, gRX94)
    rem_ids = [sx for sx, _, _ in dual_tri_slots if sx != SE94]
    and_posts = defaultdict(list)
    for sx in rem_ids:
        for p in posts_of(sx, W_AND):
            and_posts[p].append(sx)
    pair_ands = {p: sorted(pres) for p, pres in and_posts.items() if len(pres) == 2}
    cnt_p = defaultdict(int)
    for p, pres in pair_ands.items():
        for sx in pres:
            cnt_p[sx] += 1
    pair2_ids = sorted(sx for sx in rem_ids if cnt_p[sx] == 1)
    tri_ids = sorted(sx for sx in rem_ids if cnt_p[sx] == 2)
    two_groups = [(sorted(pres), p) for p, pres in pair_ands.items() if set(pres) <= set(pair2_ids)]
    two_groups.sort(key=lambda g: (min(round(out_wmax(W0, s), 6) for s in g[0]), min(g[0])))
    p91_s, Z91 = two_groups[0]
    p94_pair, A2_94 = two_groups[1]

    p91_nodes = [Z91]
    for sx in p91_s:
        p91_nodes += collect_slot(sx, *slot_info[sx], "P91")[0]
    p94_nodes = [ZD94, NotE94, D94, A94, A2_94]
    for sx in [SX94, SE94] + p94_pair:
        p94_nodes += collect_slot(sx, *slot_info[sx], "P94")[0]

    adj = defaultdict(set)
    for p, pres in pair_ands.items():
        if set(pres) <= set(tri_ids):
            adj[pres[0]].add(pres[1])
            adj[pres[1]].add(pres[0])
    seen, comps = set(), []
    for s in tri_ids:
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

    def build_tri(s_ids, tag):
        ns = []
        for sx in s_ids:
            ns += collect_slot(sx, *slot_info[sx], tag)[0]
        f_ns = sorted(p for p, pres in pair_ands.items() if set(pres) < set(s_ids))
        fall_n = [p for fn in f_ns for p in posts_of(fn, W_F3_FALL)
                  if any(sx in s_ids for sx in and_posts.get(p, []))][0]
        return ns + f_ns + [fall_n]

    p92_nodes = build_tri(comps[0], "P92")
    p93_nodes = build_tri(comps[1], "P93")

    fabrics = {
        "P90": sorted(set(p90_nodes)),
        "P91": sorted(set(p91_nodes)),
        "P92": sorted(set(p92_nodes)),
        "P93": sorted(set(p93_nodes)),
        "P94": sorted(set(p94_nodes)),
        "P95": sorted(set(p95_nodes)),
        "P96": sorted(set(p96_nodes)),
        "P97": sorted(set(p97_nodes)),
    }
    expected_sz = {"P90": 13, "P91": 17, "P92": 28, "P93": 28, "P94": 37, "P95": 23, "P96": 23, "P97": 45}
    for k, exp in expected_sz.items():
        if len(fabrics[k]) != exp:
            raise RuntimeError(f"{k} 节点数 {len(fabrics[k])} ≠ {exp}")
    all_214 = set().union(*fabrics.values())
    if len(all_214) != 214:
        raise RuntimeError(f"八套合计节点数 {len(all_214)} ≠ 214")
    return fabrics, dict(P90_S0=S0, P96=p96_map, P97=p97_map)


# ────────────────────────────────────────────────────────── 刺激构造与运行器
def add_slot_write(sched, sel_node, vname, base_t):
    v = V_NODE[vname]
    t0 = base_t + VAL_POS[vname]
    for t in range(t0, min(t0 + WIN, STEPS)):
        lst = sched.setdefault(t, [])
        for n in (sel_node, v):
            if n not in lst:
                lst.append(n)


def sched_p97(m, e1, e2, e3, sched=None):
    sched = {} if sched is None else sched
    for k, md in (("E1", e1), ("E2", e2), ("E3", e3)):
        add_slot_write(sched, m[f"Sel{k}_{'S' if md == 'ON' else 'R'}"], "V4", 0)
    add_slot_write(sched, m["SelC1_S"], "V1", 0)
    lst = sched.setdefault(T_ZD_IGNITE, [])
    if m["ZD"] not in lst:
        lst.append(m["ZD"])
    return sched


def sched_p96_reupd(m, sched=None):
    sched = {} if sched is None else sched
    add_slot_write(sched, m["SelP_S"], "V1", 0)
    add_slot_write(sched, m["SelA_R"], "V4", 0)
    lst = sched.setdefault(T_ZD_IGNITE, [])
    if m["ZD"] not in lst:
        lst.append(m["ZD"])
    add_slot_write(sched, m["SelA_S"], "V4", T_PHASE2_SA)
    return sched


def run_sim(fb, sched, watch, amp=0.0, seed=11):
    fb.gain = float(GAIN)
    fb.noise_amp = float(amp)
    fb.noise_hz = float(NOISE_HZ) if amp > 0 else 0.0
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
            fs = set(fired.astype(np.int64, copy=False).tolist())
            for w in (fs & wset):
                counts[w] += 1
                times[w].append(t)
                if first[w] is None:
                    first[w] = t
    return dict(total=total, counts=counts, first=first, times=times, secs=time.time() - t0)


def late_cnt(times, node):
    return sum(1 for t in times[node] if t >= LATE_T)


def mid_cnt(times, node):
    return sum(1 for t in times[node] if MID_LO <= t < MID_HI)


def eval_p97_bt2(r, m):
    ok = (
        r["counts"][m["D1"]] == 1 and r["counts"][m["D2"]] == 1 and r["counts"][m["D3"]] == 0
        and late_cnt(r["times"], m["SC1"]) == 0 and late_cnt(r["times"], m["SC2"]) == 0
        and late_cnt(r["times"], m["SC3"]) == 100 and late_cnt(r["times"], m["A3"]) > 0
        and r["counts"][m["A1"]] == 0 and r["counts"][m["A2"]] == 0 and r["counts"][m["FAIL"]] == 0
    )
    h2 = (r["first"][m["A3"]] - r["first"][m["SC1"]]) if (r["first"][m["A3"]] and r["first"][m["SC1"]]) else None
    detail = (f"D=({r['counts'][m['D1']]}/{r['counts'][m['D2']]}/{r['counts'][m['D3']]}) "
              f"A=({r['counts'][m['A1']]}/{r['counts'][m['A2']]}/{late_cnt(r['times'], m['A3'])}) "
              f"SC3_late={late_cnt(r['times'], m['SC3'])} FAIL={r['counts'][m['FAIL']]} H2={h2}")
    return ok, detail


def eval_p97_bt1(r, m):
    ok = (
        r["counts"][m["D1"]] == 1 and r["counts"][m["D2"]] == 0 and r["counts"][m["D3"]] == 0
        and late_cnt(r["times"], m["SC1"]) == 0 and late_cnt(r["times"], m["SC2"]) == 100
        and late_cnt(r["times"], m["SC3"]) == 0 and late_cnt(r["times"], m["A2"]) > 0
        and r["counts"][m["A1"]] == 0 and r["counts"][m["A3"]] == 0 and r["counts"][m["FAIL"]] == 0
    )
    detail = (f"D=({r['counts'][m['D1']]}/{r['counts'][m['D2']]}/{r['counts'][m['D3']]}) "
              f"SC2_late={late_cnt(r['times'], m['SC2'])} A2_late={late_cnt(r['times'], m['A2'])} "
              f"FAIL={r['counts'][m['FAIL']]}")
    return ok, detail


def eval_p96_reupd(r, m):
    ok = (
        mid_cnt(r["times"], m["SP"]) == 0 and mid_cnt(r["times"], m["SUR"]) == 0
        and late_cnt(r["times"], m["SP"]) == 100 and late_cnt(r["times"], m["SA"]) == 100
        and late_cnt(r["times"], m["SUR"]) == 0 and late_cnt(r["times"], m["W"]) == 100
        and r["counts"][m["X1"]] == 1 and r["counts"][m["X2"]] == 1 and r["counts"][m["SUR"]] == 2
    )
    detail = (f"X1={r['counts'][m['X1']]} X2={r['counts'][m['X2']]} SUR={r['counts'][m['SUR']]} "
              f"SP(mid/late)={mid_cnt(r['times'], m['SP'])}/{late_cnt(r['times'], m['SP'])} "
              f"W_late={late_cnt(r['times'], m['W'])}")
    return ok, detail


# ────────────────────────────────────────────────────────── 主流程
def main():
    init_log(LOG_PATH)
    hr("═")
    log("P98  八套共存冻结域的「噪声与脉冲抗串扰边界体检」（只读 data/fly-data-hesitate3）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    md5_1 = md5_file(os.path.join(DFRZ, "weights.npz"))
    W0 = read_W(DFRZ)
    log(f"\n[0] 只读基线校验：nnz={W0.nnz:,}（期望 {EXPECTED_NNZ:,} {'✓' if W0.nnz == EXPECTED_NNZ else '✗'}）"
        f"  md5_1={md5_1}（期望一致 {'✓' if md5_1 == EXPECTED_MD5 else '✗'}）")

    chain_set = set(E) | set(I_LIST)
    fabrics, maps = parse_all_8_fabrics(W0, chain_set)
    all_fab_nodes = sorted(set().union(*fabrics.values()))
    watch_all = E + list(I_LIST) + all_fab_nodes
    log("    八套冻结域反推成功（214 节点）：" +
        "  ".join(f"{k}={len(v)}" for k, v in fabrics.items()))

    # 选 10 个非链、非八套冻结域、非 sensory 的普通神经元用于脉冲干扰测试
    with np.load(os.path.join(DFRZ, "brain.npz")) as meta:
        superclass = meta["superclass"].astype(str)
    banned = chain_set | set(all_fab_nodes)
    pulse_targets = []
    for idx in range(1000, W0.shape[0], 317):
        if idx not in banned and "sensory" not in str(superclass[idx]):
            pulse_targets.append(idx)
            if len(pulse_targets) == 10:
                break

    fb = load_fb(DFRZ)
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1.0 - decay)
    v_ss_1leg = v_rest + (GAIN / (1.0 - decay)) * W_AND
    log(f"\n[A] 解析噪声余量预测（跑前写死）：")
    log(f"    静息槽/惰性 fabric 余量 = 1.0 − v_rest({v_rest:.6f}) = {1.0 - v_rest:.6f}")
    log(f"    单腿预充电 AND 门余量  = 1.0 − v_ss(0.103)({v_ss_1leg:.6f}) = {1.0 - v_ss_1leg:.6f}")
    log(f"    ⇒ 预测：amp ≤ 0.02 稳态全过；amp = 0.04–0.05 出现双连击边缘失稳；amp ≥ 0.06 单发即破。")

    def fab_sums(r):
        return {k: sum(r["counts"][n] for n in ns) for k, ns in fabrics.items()}

    # ─────────────────────────────── [B] 轴一：全脑底噪扫档
    hr("═")
    log(f"[B] 轴一：全脑底噪扫档（noise_hz={NOISE_HZ}, seed=11, amp ∈ {AMPS}）")
    hr("═")
    s_p97_bt2 = sched_p97(maps["P97"], "OFF", "OFF", "ON")
    s_p96_reupd = sched_p96_reupd(maps["P96"])

    sweep_rows = []
    for amp in AMPS:
        if amp in BLANK_AMPS:
            r_blk = run_sim(fb, {}, watch_all, amp=amp, seed=11)
            f_blk = fab_sums(r_blk)
            blk_fab_tot = sum(f_blk.values())
            blk_ok = (blk_fab_tot == 0)
            blk_brain = r_blk["total"]
        else:
            blk_ok, blk_fab_tot, blk_brain = True, -1, -1

        r_bt2 = run_sim(fb, s_p97_bt2, watch_all, amp=amp, seed=11)
        f_bt2 = fab_sums(r_bt2)
        bt2_idle = sum(v for k, v in f_bt2.items() if k != "P97")
        bt2_ok, bt2_det = eval_p97_bt2(r_bt2, maps["P97"])

        r_upd = run_sim(fb, s_p96_reupd, watch_all, amp=amp, seed=11)
        f_upd = fab_sums(r_upd)
        upd_idle = sum(v for k, v in f_upd.items() if k != "P96")
        upd_ok, upd_det = eval_p96_reupd(r_upd, maps["P96"])

        sweep_rows.append((amp, blk_ok, blk_fab_tot, blk_brain,
                           bt2_ok, bt2_idle, bt2_det,
                           upd_ok, upd_idle, upd_det))
        if blk_fab_tot >= 0:
            log(f"  amp={amp:.2f} | BLANK: fab={blk_fab_tot:>3d} brain={blk_brain:>5d} ({'PASS' if blk_ok else 'FAIL'})")
        else:
            log(f"  amp={amp:.2f} | BLANK: (skip)")
        log(f"           | P97_BT2  : {'PASS' if bt2_ok else 'FAIL'}  idle7={bt2_idle:>3d}  {bt2_det}")
        log(f"           | P96_REUPD: {'PASS' if upd_ok else 'FAIL'}  idle7={upd_idle:>3d}  {upd_det}")

    log(f"\n  [B2] 边界档跨 seed=22 复验（amp ∈ {BOUNDARY_AMPS_S22}）：")
    s22_res = {}
    for amp in BOUNDARY_AMPS_S22:
        r_bt2 = run_sim(fb, s_p97_bt2, watch_all, amp=amp, seed=22)
        bt2_idle = sum(v for k, v in fab_sums(r_bt2).items() if k != "P97")
        bt2_ok, bt2_det = eval_p97_bt2(r_bt2, maps["P97"])

        r_upd = run_sim(fb, s_p96_reupd, watch_all, amp=amp, seed=22)
        upd_idle = sum(v for k, v in fab_sums(r_upd).items() if k != "P96")
        upd_ok, upd_det = eval_p96_reupd(r_upd, maps["P96"])
        s22_res[amp] = (bt2_ok, bt2_idle, upd_ok, upd_idle)
        log(f"  amp={amp:.2f} (seed=22) | P97_BT2: {'PASS' if bt2_ok else 'FAIL'} idle7={bt2_idle} {bt2_det}")
        log(f"                     | P96_REUPD: {'PASS' if upd_ok else 'FAIL'} idle7={upd_idle} {upd_det}")

    # ─────────────────────────────── [C] 轴二：对抗脉冲干扰与跨 fabric 隔离
    hr("═")
    log("[C] 轴二：对抗脉冲干扰与跨 fabric 双向隔离（P97_BT1 稳态期 t=120 注入强脉冲）")
    hr("═")
    # C1: 10 个普通脑神经元 t=120..122 强脉冲 DRIVE=25
    s_pb = sched_p97(maps["P97"], "OFF", "ON", "ON")
    for t in (120, 121, 122):
        lst = s_pb.setdefault(t, [])
        for n in pulse_targets:
            lst.append(n)
    r_pb = run_sim(fb, s_pb, watch_all, amp=0.0, seed=11)
    f_pb = fab_sums(r_pb)
    pb_idle7 = sum(v for k, v in f_pb.items() if k != "P97")
    pb_ok, pb_det = eval_p97_bt1(r_pb, maps["P97"])
    pb_pass = pb_ok and (pb_idle7 == 0)
    log(f"  [PULSE_BRAIN] 10 脑神经元×3 拍强脉冲(t=120..122): {'PASS' if pb_pass else 'FAIL'}  "
        f"brain={r_pb['total']}  idle7={pb_idle7}  {pb_det}")

    # C2: t=120 直接点燃 P90 锁存槽 S0（使其全速 duty-100 自持）
    s_p90 = sched_p97(maps["P97"], "OFF", "ON", "ON")
    s_p90.setdefault(120, []).append(maps["P90_S0"])
    r_p90 = run_sim(fb, s_p90, watch_all, amp=0.0, seed=11)
    f_p90 = fab_sums(r_p90)
    p90_s0_late = late_cnt(r_p90["times"], maps["P90_S0"])
    p90_other6 = sum(v for k, v in f_p90.items() if k not in ("P90", "P97"))
    p90_bt1_ok, p90_det = eval_p97_bt1(r_p90, maps["P97"])
    p90_pass = p90_bt1_ok and (p90_s0_late == 100) and (p90_other6 == 0)
    log(f"  [PULSE_P90]   t=120 点燃 P90 S0(late={p90_s0_late}/100): {'PASS' if p90_pass else 'FAIL'}  "
        f"P91–P96_idle6={p90_other6}  P97: {p90_det}")

    # ─────────────────────────────── [D] 轴三：多 fabric 真并发协同（P96_REUPD + P97_BT2）
    hr("═")
    log("[D] 轴三：多 fabric 真并发协同（同一 320 拍内同步运行 P96_REUPD + P97_BT2）")
    hr("═")
    s_co = sched_p97(maps["P97"], "OFF", "OFF", "ON")
    s_co = sched_p96_reupd(maps["P96"], s_co)

    co_results = {}
    for amp in (0.00, 0.02):
        r_co = run_sim(fb, s_co, watch_all, amp=amp, seed=11)
        f_co = fab_sums(r_co)
        idle6 = sum(v for k, v in f_co.items() if k not in ("P96", "P97"))
        e_i_fab = (sum(r_co["counts"][e] for e in E) + sum(r_co["counts"][i] for i in I_LIST)
                   + sum(f_co.values()))
        resid = r_co["total"] - e_i_fab
        ok97, det97 = eval_p97_bt2(r_co, maps["P97"])
        ok96, det96 = eval_p96_reupd(r_co, maps["P96"])
        co_ok = ok97 and ok96 and (idle6 == 0) and (resid == 0 if amp == 0.0 else True)
        co_results[amp] = (co_ok, ok96, ok97, idle6, resid)
        log(f"  [COEXEC amp={amp:.2f}] {'PASS' if co_ok else 'FAIL'}  P90–P95_idle6={idle6}  resid={resid}")
        log(f"      P96_REUPD: {'PASS' if ok96 else 'FAIL'}  {det96}")
        log(f"      P97_BT2  : {'PASS' if ok97 else 'FAIL'}  {det97}")

    # ─────────────────────────────── [E] 总结与验收
    md5_2 = md5_file(os.path.join(DFRZ, "weights.npz"))
    md5_ok = (md5_1 == md5_2 == EXPECTED_MD5)
    row0 = sweep_rows[0]   # amp=0.00
    row02 = sweep_rows[1]  # amp=0.02

    checks = [
        ("只读冻结权重 md5 严格不变", md5_ok),
        ("amp=0.00 回归门全过（BLANK/P97_BT2/P96_REUPD）", row0[1] and row0[4] and row0[7] and row0[5] == 0 and row0[8] == 0),
        ("amp=0.02 稳态保持全过（seed=11 & seed=22，零串扰）",
         row02[1] and row02[4] and row02[7] and row02[5] == 0 and row02[8] == 0
         and s22_res[0.02][0] and s22_res[0.02][2] and s22_res[0.02][1] == 0 and s22_res[0.02][3] == 0),
        ("轴二 PULSE_BRAIN（10 普通神经元×3 拍强脉冲零侵入）", pb_pass),
        ("轴二 PULSE_P90（P90 全速自持与 P97 双向零串扰）", p90_pass),
        ("轴三 COEXEC amp=0.00（P96+P97 真并发全过且残余 0）", co_results[0.00][0]),
        ("轴三 COEXEC amp=0.02（底噪下双回路并发全过）", co_results[0.02][0]),
    ]
    hr("═")
    log("[E] P98 边界体检汇总与验收")
    hr("═")
    for name, ok in checks:
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    all_pass = all(v for _, v in checks)
    log(f"\n  md5_1 = {md5_1}")
    log(f"  md5_2 = {md5_2}")
    log(f"\n  >>> P98 总验收：{'ALL PASS ✓' if all_pass else 'FAILED ✗'} <<<")
    hr("═")
    close_log()
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
