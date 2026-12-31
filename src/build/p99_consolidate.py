"""P99：冻结权重下的「记忆衰减与巩固」—— 内生三级遗忘钟 + 复习刷新 + 二次复习跃迁至永久长时记忆 LTM

问题
----
此前 P90–P97 的锁存槽均为「写入即永存」的理想双稳态。本实验在同一冻结权重体系上构建
**纯突触内生「短期记忆衰减 → 复习刷新延长 → 重复复习巩固为永久 LTM」完整机制**
（零权重可塑性、零外部记忆调度器，同一冻结 weights.npz 仅改复习刺激时刻）：
  1. 短期记忆槽 STM：标准可写锁存（+60/−60/+30 自持，2 置位门 + OR + 2 复位门）；
  2. 三级内生遗忘钟 T1 → T2 → T3(FORGET)：
       - STM → T1 (+0.145)，T1 → T1 (+30)：每级慢积分约 15 拍（v_ss(0.145)=1.0123 > 1，稳定高于浮32阈值）；
       - T1 → T2 (+0.145)，T2 → T2 (+30)；
       - T2 → T3 (+0.145)（无自持）：T3 点火即单发擦除 STM/T1/T2/P1（均 −60），实现约 46 拍自动遗忘；
  3. 复习刷新与巩固计数（混合腿 AND 口径 w_c=0.103 / w_s=0.56）：
       - 复习脉冲节点 REV（单拍刺激）：REV → T1/T2/T3 (−60) 同步清零遗忘钟，延长 STM 保持时长；
       - 一级巩固门 G_P1 = AND_mix(STM [0.103], REV [0.56]) → P1 (+60, 自持 +30)：
         首次复习（且 STM 仍存活）点亮巩固预备槽 P1；若过期遗忘，T3→P1(−60) 同步清除进度；
       - 二级巩固门 G_LTM = AND_mix(P1 [0.103], REV [0.56]) → LTM (+60, 自持 +30)：
         二次复习触发永久长时记忆 LTM 锁存（不受 T3 遗忘擦除），实现系统巩固（STM 可自然消退而 LTM 永存）。

结构（新开 16 个 T2a 池节点，新增 34 条边）
--------------------------------------------------------------------
    从 data/fly-data-hesitate3 复制到 data/fly-data-consolidate；
    反推并禁选旧 P90–P97 八套 fabric 共 214 个节点（全部保持惰性 0，九套冻结电路共存）。
    nnz = BASE(25,582,997) + 27 + 30 + 50 + 50 + 66 + 41 + 43 + 84 + 34 = 25,583,422。

四道题（同一份冻结 weights.npz，仅复习脉冲时刻不同）
----------------------------------------------------------------------
    - 无复习遗忘 (NO_REV)      ：仅学习写入 STM=ON，无复习 ⇒ STM 保持 ~46 拍后被 T3 自动擦除，P1=0, LTM=0；
    - 单次复习延长 (REV1)      ：t=60 复习 1 次 ⇒ 重置遗忘钟 + P1=ON，STM 保持时长显著延长（> 90 拍），
                                 但无二次复习最终仍遗忘（末窗 STM=0, P1=0, LTM=0）；
    - 二次复习巩固 (REV2_CONSOL)：t=60 与 t=110 复习 2 次 ⇒ 跃迁锁存永久 LTM=ON（末窗 100/100），
                                 即使此后不再复习、STM 自然消退，LTM 永不遗忘；
    - 过期复习无效 (LATE_REV)  ：待 STM 自动遗忘后于 t=95、t=120 补发两次复习 ⇒ 因 STM=OFF 无法触发 G_P1/G_LTM，
                                 验证临界巩固窗口（P1=0, LTM=0）。

判据：四题状态与保持时长梯度 T_no_rev < T_rev1 < T_consol(LTM 永存) 全过；md5 前后一致；
      零原生边；nnz=25,583,422；五组残余 0；空白全脑 0；旧 P90–P97 八套(214 节点)全程惰性 0（九套共存）。
      日志写入 results/p99_stdout.txt。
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
DSRC = os.path.join(ROOT, "data", "fly-data-hesitate3")         # 源（只读，含 P90–P97 共 391 边）
DDST = os.path.join(ROOT, "data", "fly-data-consolidate")       # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p99_stdout.txt")

STEPS = 320
DRIVE = 25.0
GAIN = 0.3
WIN = 12
LATE_T = 220
TRACE_N = 180

T_REV1 = 60                               # 第一次复习（在遗忘前）
T_REV2 = 110                              # 第二次复习（在首次复习延长期内）
T_LATE1, T_LATE2 = 95, 120                # 过期复习（在 NO_REV 自动遗忘之后）

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0
W_RST = -60.0
W_SELF = 30.0
W_AND = 0.103           # 连续腿 AND（单腿稳态 0.9428 < 1）
W_MIX = 0.56            # 稀疏单拍腿（单腿峰 0.9403 < 1；与 0.103 合击 1.1108 ≥ 1）
W_DEC = 0.145           # 慢积分遗忘钟（v_ss = 1.0123，约 15 拍/级）
W_F3_FALL = 0.58
W_OR = 1.6
W_NOT_Z = 3.0
W_NOT_INH = -3.2

BASE_NNZ = 25582997
PREV_ADD = 27 + 30 + 50 + 50 + 66 + 41 + 43 + 84   # 391 (P90–P97)
OUR_ADD = 34                                        # 14 (STM 槽) + 12 (三级遗忘钟) + 8 (巩固路径)
CELL_TYPE = "T2a"
W_MAX_OUT = 0.12

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]
VAL_POS = {"V1": 19, "V2": 12, "V3": 7, "V4": 3}
V_NODE = {k: int(E[p]) for k, p in VAL_POS.items()}

# 16 个池节点：8 个 STM 可写槽 + 8 个衰减与巩固机制节点
NEED = [
    "SelM_S", "SelM_R",
    "G_MS1", "G_MS4", "G_MR1", "G_MR4",
    "SetM", "STM",
    "REV", "T1", "T2", "T3",
    "G_P1", "P1", "G_LTM", "LTM",
]
CORE = ("STM", "REV", "T1", "T2", "T3", "G_P1", "P1", "G_LTM", "LTM")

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


def edge_val(W, pre, post):
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    return float(W.data[s + int(hit[0])]) if len(hit) else None


def out_wmax(W, node):
    s, e = int(W.indptr[node]), int(W.indptr[node + 1])
    return float(np.abs(W.data[s:e]).max()) if e > s else 0.0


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


def compress_ranges(ts):
    if not ts:
        return "—"
    out, s, p = [], ts[0], ts[0]
    for t in ts[1:]:
        if t == p + 1:
            p = t
            continue
        out.append(f"{s}" if s == p else f"{s}-{p}")
        s = p = t
    out.append(f"{s}" if s == p else f"{s}-{p}")
    return ",".join(out)


def first_gap_after(ts, t_start=0):
    sub = [t for t in ts if t >= t_start]
    if not sub:
        return None
    prev = sub[0]
    for t in sub[1:]:
        if t > prev + 1:
            return int(prev + 1)
        prev = t
    return None if prev >= STEPS - 1 else int(prev + 1)


# ────────────────────────────────────────────────────────── 反推旧 P90–P97 八套 fabric（214 节点）
def old_8_fabrics(W0, chain_set):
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
        return [sx, setx] + sorted(gsx) + sorted(grx) + sorted(sel_of(gsx)) + sorted(sel_of(grx))

    diag = np.asarray(W0.diagonal(), dtype=np.float64)
    cands = np.flatnonzero(np.abs(diag - W_SELF) < 1e-6).tolist()

    fail_cands, sur_w_cands = [], []
    for s0 in cands:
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
    p97 = [SC2, SC3, ZD97, NotE1, NotE2, NotE3, D1, D2, D3, A1, A2, A3, FAIL97]
    for sx in (SC1, SE1, SE2, SE3):
        p97 += collect_slot(sx, pres_of(sx, W_SET)[0], sorted(g for g in pres_of(sx, W_RST) if is_reset_gate(g)))

    p95, p96 = None, None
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
        ns = [sorted(zd_set)[0]] + sorted(not_set) + xs + [SUR_n, W_n]
        for sx in sorted(s_set):
            setx = [p for p in pres_of(sx, W_SET) if len(pres_of(p, W_OR)) == 2][0]
            grx = sorted(g for g in pres_of(sx, W_RST) if is_reset_gate(g))
            ns += collect_slot(sx, setx, grx)
        if has_fb:
            p96 = ns
        else:
            p95 = ns

    used = set(p97) | set(p95) | set(p96)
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
    p91 = [Z91] + [n for sx in p91_s for n in collect_slot(sx, *slot_info[sx])]
    p94 = [ZD94, NotE94, D94, A94, A2_94] + [n for sx in ([SX94, SE94] + p94_pair) for n in collect_slot(sx, *slot_info[sx])]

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
        ns = [n for sx in s_ids for n in collect_slot(sx, *slot_info[sx])]
        f_ns = sorted(p for p, pres in pair_ands.items() if set(pres) < set(s_ids))
        fall_n = [p for fn in f_ns for p in posts_of(fn, W_F3_FALL)
                  if any(sx in s_ids for sx in and_posts.get(p, []))][0]
        return ns + f_ns + [fall_n]

    p92, p93 = build_tri(comps[0]), build_tri(comps[1])
    groups = {"P90": set(p90), "P91": set(p91), "P92": set(p92), "P93": set(p93),
              "P94": set(p94), "P95": set(p95), "P96": set(p96), "P97": set(p97)}
    all_old = sorted(set().union(*groups.values()))
    if len(all_old) != 214:
        raise RuntimeError(f"旧 P90–P97 节点数 {len(all_old)} ≠ 214")
    return groups, all_old


# ────────────────────────────────────────────────────────── 运行器
def build_sched(NODE, rev_times=()):
    sched = {}
    t0 = VAL_POS["V1"]
    for t in range(t0, min(t0 + WIN, STEPS)):
        sched.setdefault(t, []).extend([NODE["SelM_S"], V_NODE["V1"]])
    for tr in rev_times:
        sched.setdefault(tr, []).append(NODE["REV"])
    return sched


def run_sched(fb, sched, watch):
    fb.gain = float(GAIN)
    fb.reset(seed=11)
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


# ────────────────────────────────────────────────────────── 主流程
def main():
    init_log(LOG_PATH)
    hr("═")
    log("P99  冻结权重下的「记忆衰减与巩固」：三级内生遗忘钟 + 复习刷新 + 二次复习巩固至永久 LTM")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    log("\n[0] 建 data/fly-data-consolidate（从 fly-data-hesitate3 复制，含 P90–P97 共 391 边）")
    if os.path.isdir(DDST):
        shutil.rmtree(DDST)
    os.makedirs(DDST, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(DSRC, fn), os.path.join(DDST, fn))
    W0 = read_W(DDST)
    nnz_base_exp = BASE_NNZ + PREV_ADD
    nnz_base_ok = (W0.nnz == nnz_base_exp)
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {nnz_base_exp:,}  {'✓' if nnz_base_ok else '✗'}")

    chain_nodes = list(E) + list(I_LIST)
    chain_set = set(chain_nodes)
    old_groups, old_nodes = old_8_fabrics(W0, chain_set)
    log("    旧 P90–P97 八套 fabric 反推 214 节点 ✓：" +
        " ".join(f"{k}={len(v)}" for k, v in old_groups.items()))

    # 选 16 个 T2a 池节点
    with np.load(os.path.join(DDST, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    banned = chain_set | set(old_nodes)
    thr = (1.0 - 0.772332) / 1.654997

    cand = []
    for c in members.tolist():
        if c in banned or "sensory" in str(superclass[c]):
            continue
        if any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None for e in chain_nodes):
            continue
        if edge_val(W0, c, c) is not None or out_wmax(W0, c) > W_MAX_OUT:
            continue
        cand.append(c)
    cand.sort(key=lambda c: (round(out_wmax(W0, c), 6), int(out_deg[c]), c))

    def out_edges(c):
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        return [(int(W0.indices[k]), float(W0.data[k])) for k in range(s, e)]

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    base_sumw = defaultdict(float)
    for c in chain_nodes:
        for t, w in out_edges(c):
            if t not in chain_set:
                base_sumw[t] += abs(w)

    picked, pool_sumw = [], defaultdict(float)
    for c in cand:
        if not all(free_between(c, p) for p in picked):
            continue
        if any(base_sumw[t] + pool_sumw[t] + abs(w) >= thr
               for t, w in out_edges(c) if t not in chain_set and t not in picked):
            continue
        picked.append(c)
        for t, w in out_edges(c):
            if t not in chain_set:
                pool_sumw[t] += abs(w)
        if len(picked) == len(NEED):
            break
    if len(picked) != len(NEED):
        raise RuntimeError(f"池不足：{len(picked)}/{len(NEED)}")
    NODE = dict(zip(NEED, [int(v) for v in picked]))
    log(f"    选出 16 个 T2a 池节点 ✓：" + " ".join(f"{k}=#{NODE[k]}" for k in CORE))

    # 接线 34 条边
    spec = []
    SS, SR, SetN, SN = NODE["SelM_S"], NODE["SelM_R"], NODE["SetM"], NODE["STM"]
    for vs in ("1", "4"):
        vx = V_NODE[f"V{vs}"]
        gs, gr = NODE[f"G_MS{vs}"], NODE[f"G_MR{vs}"]
        spec += [
            (vx, gs, W_AND), (SS, gs, W_AND), (gs, SetN, W_OR),
            (vx, gr, W_AND), (SR, gr, W_AND), (gr, SN, W_RST),
        ]
    spec += [(SetN, SN, W_SET), (SN, SN, W_SELF)]

    # 三级内生遗忘钟 + 复习清零 + 擦除 STM/P1
    spec += [
        (NODE["STM"], NODE["T1"], W_DEC), (NODE["T1"], NODE["T1"], W_SELF),
        (NODE["REV"], NODE["T1"], W_RST), (NODE["T3"], NODE["T1"], W_RST),
        (NODE["T1"],  NODE["T2"], W_DEC), (NODE["T2"], NODE["T2"], W_SELF),
        (NODE["REV"], NODE["T2"], W_RST), (NODE["T3"], NODE["T2"], W_RST),
        (NODE["T2"],  NODE["T3"], W_DEC), (NODE["REV"], NODE["T3"], W_RST),
        (NODE["T3"],  NODE["STM"], W_RST), (NODE["T3"], NODE["P1"], W_RST),
    ]
    # 混合腿 AND 巩固路径：STM+REV → P1，P1+REV → LTM
    spec += [
        (NODE["STM"],  NODE["G_P1"],  W_AND), (NODE["REV"],  NODE["G_P1"],  W_MIX),
        (NODE["G_P1"], NODE["P1"],    W_SET), (NODE["P1"],   NODE["P1"],    W_SELF),
        (NODE["P1"],   NODE["G_LTM"], W_AND), (NODE["REV"],  NODE["G_LTM"], W_MIX),
        (NODE["G_LTM"], NODE["LTM"],  W_SET), (NODE["LTM"],  NODE["LTM"],   W_SELF),
    ]
    assert len(spec) == OUR_ADD
    Wn = add_edges(W0, spec)
    nnz_exp = nnz_base_exp + OUR_ADD
    nnz_ok = (Wn.nnz == nnz_exp)
    save_W(DDST, Wn)
    md5_1 = md5_file(os.path.join(DDST, "weights.npz"))
    zero_w0_ok = all(edge_val(W0, p, c) is None and edge_val(W0, c, p) is None
                     for p in NODE.values() for c in chain_nodes)
    c2p = sum(1 for p in NODE.values() for c in chain_nodes if edge_val(Wn, c, p) is not None)
    p2c = sum(1 for p in NODE.values() for c in chain_nodes if edge_val(Wn, p, c) is not None)
    del Wn
    gc.collect()
    log(f"\n[C] 写入 {OUR_ADD} 条边；nnz={nnz_exp:,} ({'✓' if nnz_ok else '✗'})  md5_1={md5_1}")
    log(f"    零边校验：W0 链↔池无原生边={zero_w0_ok}  W1 链→池={c2p}(应4)  池→链={p2c}(应0)")

    fb = load_fb(DDST, "consolidate")
    watch_all = E + list(I_LIST) + [NODE[n] for n in NEED] + old_nodes

    cases = [
        ("BLANK",       "空白基线（零刺激）",                        None),
        ("NO_REV",      "无复习遗忘（STM=ON，不复习）",              ()),
        ("REV1",        f"单次复习延长（t={T_REV1} 复习 1 次）",     (T_REV1,)),
        ("REV2_CONSOL", f"二次复习巩固（t={T_REV1},{T_REV2} → LTM）", (T_REV1, T_REV2)),
        ("LATE_REV",    f"过期复习无效（t={T_LATE1},{T_LATE2}）",    (T_LATE1, T_LATE2)),
    ]

    hr("═")
    log(f"[E] 运行五组测试（STEPS={STEPS}，末窗 t≥{LATE_T} 共 100 拍；冻结权重零可塑性）")
    hr("═")
    R = {}
    for code, title, revs in cases:
        sched = {} if revs is None else build_sched(NODE, revs)
        r = run_sched(fb, sched, watch_all)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][NODE[n]] for n in NEED)
        old_tot = sum(r["counts"][n] for n in old_nodes)
        resid = r["total"] - e_sum - i_sum - n_sum - old_tot
        log(f"\n  [{code}] {title}  ({r['secs']:.2f}s, total={r['total']}, resid={resid}, old8={old_tot})")
        info = dict(total=r["total"], resid=resid, old=old_tot)
        for nm in CORE:
            nd = NODE[nm]
            ts = r["times"][nd]
            late = sum(1 for t in ts if t >= LATE_T)
            er = first_gap_after(ts, 0)
            info[nm] = dict(cnt=r["counts"][nd], first=r["first"][nd], erase=er, late=late, ts=ts)
            if code != "BLANK" or r["counts"][nd] > 0:
                log(f"    {nm:<5s} cnt={r['counts'][nd]:>3d}  first={str(r['first'][nd]):>4s}  "
                    f"erase={str(er):>4s}  late={late:>3d}  ts={compress_ranges(ts[:10])}"
                    f"{'…' if len(ts) > 10 else ''}")
        R[code] = info

    md5_2 = md5_file(os.path.join(DDST, "weights.npz"))
    md5_ok = (md5_1 == md5_2)

    # 保持时长量化
    dur_no = R["NO_REV"]["STM"]["cnt"]
    dur_r1 = R["REV1"]["STM"]["cnt"]
    dur_r2_stm = R["REV2_CONSOL"]["STM"]["cnt"]
    ltm_r2_late = R["REV2_CONSOL"]["LTM"]["late"]

    no_ok = (R["NO_REV"]["STM"]["first"] == 27 and R["NO_REV"]["STM"]["late"] == 0
             and R["NO_REV"]["T3"]["cnt"] == 1 and R["NO_REV"]["P1"]["cnt"] == 0
             and R["NO_REV"]["LTM"]["cnt"] == 0)
    r1_ok = (R["REV1"]["STM"]["late"] == 0 and R["REV1"]["P1"]["cnt"] > 0
             and R["REV1"]["P1"]["late"] == 0 and R["REV1"]["LTM"]["cnt"] == 0
             and dur_r1 > dur_no + 25)
    r2_ok = (R["REV2_CONSOL"]["P1"]["first"] is not None
             and R["REV2_CONSOL"]["LTM"]["first"] is not None
             and R["REV2_CONSOL"]["P1"]["first"] < R["REV2_CONSOL"]["LTM"]["first"]
             and ltm_r2_late == 100 and R["REV2_CONSOL"]["STM"]["late"] == 0)
    late_ok = (R["LATE_REV"]["STM"]["late"] == 0 and R["LATE_REV"]["STM"]["cnt"] == dur_no
               and R["LATE_REV"]["G_P1"]["cnt"] == 0 and R["LATE_REV"]["P1"]["cnt"] == 0
               and R["LATE_REV"]["LTM"]["cnt"] == 0)

    checks = [
        ("基线与新增边 nnz=25,583,422", nnz_base_ok and nnz_ok),
        ("零原生边与链↔池边界 (4/0)", zero_w0_ok and c2p == 4 and p2c == 0),
        ("冻结权重 md5 一致", md5_ok),
        ("空白全脑 0", R["BLANK"]["total"] == 0),
        ("五组链外残余全 0", all(R[c]["resid"] == 0 for c, _, _ in cases)),
        ("旧 P90–P97 八套(214节点)全程惰性 0", all(R[c]["old"] == 0 for c, _, _ in cases)),
        ("NO_REV 无复习自动遗忘", no_ok),
        ("REV1 单次复习刷新并显著延长保持", r1_ok),
        ("REV2_CONSOL 二次复习巩固跃迁至永久 LTM", r2_ok),
        ("LATE_REV 过期复习无效（临界巩固窗口）", late_ok),
    ]
    hr("═")
    log("[F] 记忆保持曲线量化与全判据验收")
    hr("═")
    log(f"  记忆保持曲线：NO_REV={dur_no} 拍 → REV1={dur_r1} 拍 (+{dur_r1 - dur_no}) → "
        f"REV2_CONSOL(STM={dur_r2_stm} 拍交接至永久 LTM={ltm_r2_late}/100)")
    for name, ok in checks:
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    all_pass = all(v for _, v in checks)
    log(f"\n  md5_1 = {md5_1}")
    log(f"  md5_2 = {md5_2}")
    log(f"\n  >>> P99 总验收：{'ALL PASS ✓（九套冻结电路共存）' if all_pass else 'FAILED ✗'} <<<")
    hr("═")
    close_log()
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
