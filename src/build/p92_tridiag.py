"""P92：冻结权重下的三槽诊断网络 ——「三念头写入 + 两级 AND 故障定位」

问题
----
P91 实现了双槽（SA、SB）冻结写入与单级组合 Z = SA ∧ SB（四题全对）。
本实验将两槽扩成三槽（SA、SB、SC），并叠加一层两级诊断网络，测试三槽
ON/OFF 的全部 8 种排列（只改刺激调度，weights.npz 全程冻结）：
    F1   = AND(SB, SC)    （SB 与 SC 同 ON ⇒ 仅 SA 缺失时独亮，指认 SA 阻塞）
    F2   = AND(SA, SC)    （SA 与 SC 同 ON ⇒ 仅 SB 缺失时独亮，指认 SB 阻塞）
    F3   = AND(SA, SB)    （SA 与 SB 同 ON ⇒ 仅 SC 缺失时独亮，指认 SC 阻塞）
    Fall = AND(F3, SC)    （两级 AND：三槽全 ON 时亮 ⇒ 诊断「无阻塞」）

结构（三槽写入照抄 P91；诊断层新增 F1/F2/F3/Fall）
--------------------------------------------------
    v ← v*decay + gain*ΣW*s + tonic    decay=0.818731  tonic=0.14  gain=0.3
    v_rest = 0.772332   v_ss(W) = 0.772332 + 1.654997*W
    单路连续阈 W_thr = 0.137564
    三槽 SA / SB / SC：Set → +60 置位 / 复位门 → −60 直写 / 自持 +30（P91 同配方）
        ON ⇒ 每拍持续放电（duty-100，自持 9.14 ≥ 1）；−60 单发 ⇒ 熄灭不自起
    置位线（每槽 2 门 + OR 汇总）：G_XS{1,4} = AND(V{1,4}, SelX_S) 每路 0.103
        → SetX = OR(两门) 稀疏口径 1.6 → S_X +60
    复位线（每槽 2 门直写 −60）：G_XR{1,4} = AND(V{1,4}, SelX_R) 每路 0.103
        → S_X −60 直连
    第一级诊断 F1 / F2 / F3：输入均为槽的连续放电（duty-100），每路权重 0.103
        单源 v_ss = 0.9428 < 1 永不点火；双源 v_ss = 1.1133 > 1 ⇒ 周期-12 稳态放电
    第二级诊断 Fall = AND(F3, SC)：
        SC → Fall 为连续放电，权重仍为 0.103（单源 v_ss = 0.9428 < 1）
        F3 → Fall 为周期-12 稀疏放电（非 duty-100），若取 0.103 则双源峰值仅
        0.9428 + 0.3*0.103 = 0.9737 < 1 永不点火；按解析窗口 (0.4757, 0.6901)
        取中值 W_F3_FALL = 0.58（[D] 详算：仅 F3 亮峰值 0.9637 < 1，仅 SC 亮
        0.9428 < 1，F3 与 SC 同亮 12 拍复位再积累达 1.0313 > 1 ⇒ 周期-12 稳态）
    值 V1..V4 = E19/E12/E7/E3（本设计同 P91 用 V1/V4，均满足 index ≥ 3）
    池节点 28 = 6 Sel + 12 写入门 + 3 OR + 3 槽 + 4 诊断(F1/F2/F3/Fall)（T2a）
    从 data/fly-data-dual 复制到 data/fly-data-tridiag；反推并禁选 P90(13) + P91(17)
    共 30 个旧节点（旧 fabric 全程保持惰性 0）。

8 组测试（三槽 ON/OFF 全排列，同一份 weights.npz 只改刺激）
----------------------------------------------------------
    Q1 (ON,  ON,  ON ) ⇒ Fall=ON,  F1/F2/F3=ON/ON/ON    ⇒ 诊断「无阻塞」
    Q2 (OFF, ON,  ON ) ⇒ Fall=OFF, F1/F2/F3=ON/OFF/OFF  ⇒ 诊断「SA阻塞」
    Q3 (ON,  OFF, ON ) ⇒ Fall=OFF, F1/F2/F3=OFF/ON/OFF  ⇒ 诊断「SB阻塞」
    Q4 (ON,  ON,  OFF) ⇒ Fall=OFF, F1/F2/F3=OFF/OFF/ON  ⇒ 诊断「SC阻塞」
    Q5 (ON,  OFF, OFF) ⇒ Fall=OFF, F1/F2/F3=OFF/OFF/OFF ⇒ 诊断「无单一解」
    Q6 (OFF, ON,  OFF) ⇒ Fall=OFF, F1/F2/F3=OFF/OFF/OFF ⇒ 诊断「无单一解」
    Q7 (OFF, OFF, ON ) ⇒ Fall=OFF, F1/F2/F3=OFF/OFF/OFF ⇒ 诊断「无单一解」
    Q8 (OFF, OFF, OFF) ⇒ Fall=OFF, F1/F2/F3=OFF/OFF/OFF ⇒ 诊断「无单一解」

判据：8 组 Fall 与诊断全对；重绑定（同一份权重仅刺激不同）；md5 前后一致；
      槽持久性（含 F1–F3/Fall 读窗前后半窗记录）；零边；nnz 自检；残余 0；
      空白 0；P90/P91 旧 fabric 惰性 0。日志同时写入 results/p92_stdout.txt。
"""
from __future__ import annotations

import gc
import hashlib
import os
import shutil
import sys
import time
from collections import defaultdict

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DSRC = os.path.join(ROOT, "data", "fly-data-dual")            # 源（只读，含 P90+P91 共 57 条边）
DTRI = os.path.join(ROOT, "data", "fly-data-tridiag")         # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p92_stdout.txt")

STEPS = 320
DRIVE = 25.0
GAIN = 0.3
WIN = 12                                 # 写入紧窗长度（AND 恰好点火一次）

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0            # Set → S 置位
W_RST = -60.0           # 复位门 → S 复位（直写）
W_SELF = 30.0           # S → S 自持
W_AND = 0.103           # 双连续源 → AND（窗口 (0.0688, 0.1376) 内）
W_F3_FALL = 0.58        # F3(周期-12稀疏源) → Fall（解析窗口 (0.4757, 0.6901) 中值）
W_OR = 1.6              # AND(稀疏单发) → SetX，稀疏口径（P90/P91 同款）

BASE_NNZ = 25582997
P90_ADD = 27                                # P90 已有设计边
P91_ADD = 30                                # P91 已有设计边
OUR_ADD = 50                                # 本设计新增边：3*14 写入锁存 + 8 诊断
CELL_TYPE = "T2a"
W_MAX_OUT = 0.12
LATE_T = 220
LATE_LBL = "(≥220)"
TRACE_N = 40

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 值神经元：名字 → E 链位置（均满足 index >= 3；首放延迟 L = 位置）
VAL_POS = {"V1": 19, "V2": 12, "V3": 7, "V4": 3}

# 28 个池节点：6 选择 + 12 写入门 + 3 汇总 OR + 3 槽 + 4 诊断
NEED = [
    "SelA_S", "SelA_R", "SelB_S", "SelB_R", "SelC_S", "SelC_R",
    "G_AS1", "G_AS4", "G_AR1", "G_AR4",
    "G_BS1", "G_BS4", "G_BR1", "G_BR4",
    "G_CS1", "G_CS4", "G_CR1", "G_CR4",
    "SetA", "SetB", "SetC",
    "SA", "SB", "SC",
    "F1", "F2", "F3", "Fall",
]

SLOTS = ("SA", "SB", "SC")
DIAGS = ("F1", "F2", "F3", "Fall")

# 8 组全排列（三槽 ON/OFF），只改刺激调度不改边
QUESTIONS = [
    dict(tag="Q1", a=("ON", "V1"),  b=("ON", "V4"),  c=("ON", "V1"),
         exp_fall=True,  exp_f=(True,  True,  True),  exp_diag="无阻塞",
         note="三槽全 ON ⇒ Fall=ON，诊断「无阻塞」"),
    dict(tag="Q2", a=("OFF", "V4"), b=("ON", "V1"),  c=("ON", "V4"),
         exp_fall=False, exp_f=(True,  False, False), exp_diag="SA阻塞",
         note="仅 SA OFF ⇒ Fall=OFF、F1=ON，指认 SA【重绑定】"),
    dict(tag="Q3", a=("ON", "V1"),  b=("OFF", "V4"), c=("ON", "V4"),
         exp_fall=False, exp_f=(False, True,  False), exp_diag="SB阻塞",
         note="仅 SB OFF ⇒ Fall=OFF、F2=ON，指认 SB"),
    dict(tag="Q4", a=("ON", "V4"),  b=("ON", "V1"),  c=("OFF", "V1"),
         exp_fall=False, exp_f=(False, False, True),  exp_diag="SC阻塞",
         note="仅 SC OFF ⇒ Fall=OFF、F3=ON，指认 SC"),
    dict(tag="Q5", a=("ON", "V1"),  b=("OFF", "V4"), c=("OFF", "V1"),
         exp_fall=False, exp_f=(False, False, False), exp_diag="无单一解",
         note="两槽 OFF(SB/SC) ⇒ Fall=OFF 且三 F 全 OFF，诊断「无单一解」"),
    dict(tag="Q6", a=("OFF", "V4"), b=("ON", "V1"),  c=("OFF", "V4"),
         exp_fall=False, exp_f=(False, False, False), exp_diag="无单一解",
         note="两槽 OFF(SA/SC) ⇒ Fall=OFF 且三 F 全 OFF，诊断「无单一解」"),
    dict(tag="Q7", a=("OFF", "V1"), b=("OFF", "V4"), c=("ON", "V1"),
         exp_fall=False, exp_f=(False, False, False), exp_diag="无单一解",
         note="两槽 OFF(SA/SB) ⇒ Fall=OFF 且三 F 全 OFF，诊断「无单一解」"),
    dict(tag="Q8", a=("OFF", "V4"), b=("OFF", "V4"), c=("OFF", "V4"),
         exp_fall=False, exp_f=(False, False, False), exp_diag="无单一解",
         note="三槽全 OFF（同窗 [3,15)）⇒ Fall=OFF 且三 F 全 OFF，诊断「无单一解」"),
]


# ────────────────────────────────────────────────────────── 日志
_LOG_FH = None


def init_log(path):
    """同时写 stdout 与 results/p92_stdout.txt；若 stdout 已被重定向到同文件则不重复写。"""
    global _LOG_FH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        if os.path.exists(path):
            st_out = os.fstat(sys.stdout.fileno())
            st_file = os.stat(path)
            if (st_out.st_ino != 0 and st_out.st_ino == st_file.st_ino
                    and st_out.st_dev == st_file.st_dev):
                _LOG_FH = None
                return
    except Exception:                                           # noqa: BLE001
        pass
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


# ────────────────────────────────────────────────────────── IO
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


# ────────────────────────────────────────────────────────── 边操作（行 = post）
def edge_pos(W, pre, post):
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None, None
    k = s + int(hit[0])
    return k, float(W.data[k])


def edge_val(W, pre, post):
    return edge_pos(W, pre, post)[1]


def out_wmax(W, node):
    s, e = int(W.indptr[node]), int(W.indptr[node + 1])
    return float(np.abs(W.data[s:e]).max()) if e > s else 0.0


def add_edges(W, edges):
    coo = W.tocoo()
    add_r = np.asarray([post for pre, post, w in edges], dtype=coo.row.dtype)
    add_c = np.asarray([pre for pre, post, w in edges], dtype=coo.col.dtype)
    add_v = np.asarray([w for pre, post, w in edges], dtype=np.float32)
    rows = np.concatenate([coo.row, add_r])
    cols = np.concatenate([coo.col, add_c])
    vals = np.concatenate([coo.data.astype(np.float32), add_v])
    del coo
    gc.collect()
    out = sparse.coo_matrix((vals, (rows, cols)), shape=W.shape).tocsr()
    out.sum_duplicates()
    out.sort_indices()
    return out


def expected_new(W_base, spec):
    pairs = {(post, pre) for pre, post, w in spec}
    return sum(1 for post, pre in pairs if edge_val(W_base, pre, post) is None)


# ────────────────────────────────────────────────────────── FlyBrain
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
    try:
        s, e = int(fb.indptr[pre]), int(fb.indptr[pre + 1])
        hit = np.where(np.asarray(fb.indices[s:e]) == post)[0]
        if len(hit) == 0:
            return None
        return float(fb.weights[s + int(hit[0])])
    except Exception as exc:                                   # noqa: BLE001
        return f"<读取失败: {type(exc).__name__}>"


# ────────────────────────────────────────────────────────── 工具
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


def bits(per_step, node, lo, hi):
    return "".join("█" if node in per_step[i] else "·" for i in range(lo, hi))


def gaps_of(ts):
    return [b - a for a, b in zip(ts, ts[1:])]


def lock_info(ts):
    g = gaps_of(ts)
    if not g:
        return dict(G=None, lock=None, gaps=[])
    G = g[-1]
    j = len(g) - 1
    while j >= 0 and g[j] == G:
        j -= 1
    start = j + 1
    return dict(G=int(G), lock=int(ts[start]), gaps=sorted(set(g)))


def gate_name(slot, mode, vname):
    """('A', 'ON', 'V1') → 'G_AS1'"""
    return f"G_{slot}{'S' if mode == 'ON' else 'R'}{vname[1:]}"


def decode_diag(fall_on, f1_on, f2_on, f3_on):
    """根据 Fall 与 F1/F2/F3 末窗判定解码诊断结论。"""
    if fall_on:
        return "无阻塞"
    if f1_on and not f2_on and not f3_on:
        return "SA阻塞"
    if f2_on and not f1_on and not f3_on:
        return "SB阻塞"
    if f3_on and not f1_on and not f2_on:
        return "SC阻塞"
    if not f1_on and not f2_on and not f3_on:
        return "无单一解"
    return "异常组合"


# ────────────────────────────────────────────────────────── 反推 P90(13) + P91(17) 旧节点
def old_fabric_nodes(W0, chain_set):
    """从 fly-data-dual（含 P90 的 27 边 + P91 的 30 边）按结构签名反推全部 30 个旧池节点。

    签名区分：
      - P90 槽（1 个）：自环 +30，入边含 1 条 +60（Set0，入 4 条 1.6）与 1 条 −60（Rst0，入 4 条 1.6）
      - P91 槽（2 个）：自环 +30，入边含 1 条 +60（SetX，入 2 条 1.6）与 2 条 −60（复位门直写）
      - P91 Z（1 个）：同时收到两个 P91 槽的 0.103 入边
    """
    def pres_of(post, w_target):
        out = []
        a, b = int(W0.indptr[post]), int(W0.indptr[post + 1])
        for k in range(a, b):
            if abs(float(W0.data[k]) - w_target) < 1e-6:
                out.append(int(W0.indices[k]))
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

    diag = np.asarray(W0.diagonal(), dtype=np.float64)
    cands = np.flatnonzero(np.abs(diag - W_SELF) < 1e-6).tolist()
    p90_slots, p91_slots = [], []
    for s0 in cands:
        set_pre = pres_of(s0, W_SET)
        rst_pre = pres_of(s0, W_RST)
        if len(set_pre) == 1 and len(rst_pre) == 1:
            p90_slots.append((s0, set_pre[0], rst_pre[0]))
        elif len(set_pre) == 1 and len(rst_pre) == 2:
            p91_slots.append((s0, set_pre[0], sorted(rst_pre)))

    if len(p90_slots) != 1:
        raise RuntimeError(f"P90 槽反推失败：候选 {len(p90_slots)} 个（应恰 1）")
    if len(p91_slots) != 2:
        raise RuntimeError(f"P91 槽反推失败：候选 {len(p91_slots)} 个（应恰 2）")

    # P90 (13 节点)
    S0, Set0, Rst0 = p90_slots[0]
    gS0 = pres_of(Set0, W_OR)
    gR0 = pres_of(Rst0, W_OR)
    if len(gS0) != 4 or len(gR0) != 4:
        raise RuntimeError(f"P90 门反推失败：Set 门 {len(gS0)}、Rst 门 {len(gR0)}（应各 4）")
    selS0 = sel_of(gS0)
    selR0 = sel_of(gR0)
    if len(selS0) != 1 or len(selR0) != 1:
        raise RuntimeError(f"P90 Sel 反推失败：{selS0} / {selR0}")
    p90 = [S0, Set0, Rst0] + sorted(gS0) + sorted(gR0) + sorted(selS0) + sorted(selR0)
    if len(set(p90)) != 13:
        raise RuntimeError(f"P90 节点数 {len(set(p90))} ≠ 13")

    # P91 (17 节点)
    p91 = []
    p91_s_ids = []
    p91_detail = []
    for sx, setx, grx in p91_slots:
        gsx = pres_of(setx, W_OR)
        if len(gsx) != 2:
            raise RuntimeError(f"P91 Set 门反推失败：{len(gsx)} ≠ 2")
        sels = sel_of(gsx)
        selr = sel_of(grx)
        if len(sels) != 1 or len(selr) != 1:
            raise RuntimeError(f"P91 Sel 反推失败：{sels} / {selr}")
        p91_s_ids.append(sx)
        p91 += [sx, setx] + sorted(gsx) + sorted(grx) + sorted(sels) + sorted(selr)
        p91_detail.append(dict(S=sx, Set=setx, gS=sorted(gsx), gR=sorted(grx),
                               SelS=sorted(sels)[0], SelR=sorted(selr)[0]))

    # 找 P91 的 Z：同时收到两个 P91 槽 0.103 边的 post
    W_csc = W0.tocsc()
    post_sets = []
    for sx in p91_s_ids:
        a, b = int(W_csc.indptr[sx]), int(W_csc.indptr[sx + 1])
        ps = {int(W_csc.indices[k]) for k in range(a, b)
              if abs(float(W_csc.data[k]) - W_AND) < 1e-6}
        post_sets.append(ps)
    z_hits = sorted(post_sets[0] & post_sets[1])
    if len(z_hits) != 1:
        raise RuntimeError(f"P91 Z 反推失败：候选 {z_hits}（应恰 1）")
    Z91 = z_hits[0]
    p91.append(Z91)
    if len(set(p91)) != 17:
        raise RuntimeError(f"P91 节点数 {len(set(p91))} ≠ 17")

    all_old = p90 + p91
    if len(set(all_old)) != 30:
        raise RuntimeError(f"P90+P91 去重节点数 {len(set(all_old))} ≠ 30")
    return p90, p91, dict(
        p90=dict(S=S0, Set=Set0, Rst=Rst0, gS=sorted(gS0), gR=sorted(gR0),
                 SelS=sorted(selS0)[0], SelR=sorted(selR0)[0]),
        p91=dict(slots=p91_detail, Z=Z91),
    )


# ────────────────────────────────────────────────────────── 运行器（逐拍刺激表）
def build_sched(q, NODE, V_NODE):
    """题 q 的逐拍刺激表：t → [idx…]。只改刺激，不改边。"""
    sched = {}
    for side in ("a", "b", "c"):
        mode, vname = q[side]
        slot = side.upper()
        sel = NODE[f"Sel{slot}_{'S' if mode == 'ON' else 'R'}"]
        v = V_NODE[vname]
        L = VAL_POS[vname]
        for t in range(L, L + WIN):
            lst = sched.setdefault(t, [])
            for n in (sel, v):
                if n not in lst:
                    lst.append(n)
    return sched


def run_sched(fb, sched, watch):
    fb.gain = float(GAIN)
    fb.reset(seed=11)
    watch = list(watch)
    wset = set(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    per_step = []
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
            hit = sorted(fs & wset)
            per_step.append(hit)
            for w in hit:
                counts[w] += 1
                times[w].append(t)
                if first[w] is None:
                    first[w] = t
        else:
            per_step.append([])
    v = {n: float(np.asarray(fb.v[n]).ravel()[0]) for n in watch}
    return dict(total=total, counts=counts, first=first, times=times,
                per_step=per_step, v=v, secs=time.time() - t0)


# ────────────────────────────────────────────────────────── 主流程
def main():
    init_log(LOG_PATH)
    hr("═")
    log("P92  冻结权重的三槽诊断网络：6 Sel + 12 AND + 3 OR + 3 槽 + 4 诊断(F1/F2/F3/Fall)，8 组只换刺激")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-tridiag（从 fly-data-dual 复制，含 P90 27 边 + P91 30 边；"
        "不碰其他 fly-data-* 目录）")
    if os.path.isdir(DTRI):
        for _ in range(5):
            try:
                shutil.rmtree(DTRI)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-tridiag")
    os.makedirs(DTRI, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(DSRC, fn), os.path.join(DTRI, fn))
    same = (open(os.path.join(DSRC, "weights.npz"), "rb").read()
            == open(os.path.join(DTRI, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DTRI, fn)) / 1e6:8.1f} MB")
    log(f"    与 fly-data-dual 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W（dual），校验 E 链 / I 回路 / nnz（含 P90 27 + P91 30）")
    W0 = read_W(DTRI)
    nnz_base_exp = BASE_NNZ + P90_ADD + P91_ADD
    nnz_base_ok = W0.nnz == nnz_base_exp
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {nnz_base_exp:,} "
        f"（BASE {BASE_NNZ:,} + P90 {P90_ADD} + P91 {P91_ADD}）  {'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:+g}）：{'✓' if ok_inh else '✗'}")

    chain_nodes = list(E) + list(I_LIST)
    chain_set = set(chain_nodes)

    # ─────────────────────────────── [B] 反推 P90+P91 旧节点 + 选 28 个池节点（T2a）
    log("\n[B] 反推 P90(13) + P91(17) 共 30 个旧节点 → 禁选；再选本设计 28 个池节点")
    log(f"    （T2a；与 E/I 双向无原生边；无自接；两两双向无原生边；max|w_out| ≤ {W_MAX_OUT}；"
        "旧 fabric 保持惰性）")
    p90_nodes, p91_nodes, old_map = old_fabric_nodes(W0, chain_set)
    old_nodes = p90_nodes + p91_nodes
    log(f"    P90 旧节点反推 {len(p90_nodes)} 个 ✓：S=#{old_map['p90']['S']}  "
        f"Set=#{old_map['p90']['Set']}  Rst=#{old_map['p90']['Rst']}")
    log(f"    P91 旧节点反推 {len(p91_nodes)} 个 ✓：S={[d['S'] for d in old_map['p91']['slots']]}  "
        f"Z=#{old_map['p91']['Z']}")

    with np.load(os.path.join(DTRI, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    banned = set(chain_nodes) | set(old_nodes)
    thr = (1.0 - 0.772332) / 1.654997          # 单路连续源点火阈 ≈ 0.137564

    cand, n_clash, n_big = [], 0, 0
    for c in members.tolist():
        if c in banned or "sensory" in str(superclass[c]):
            continue
        clash = any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                    for e in chain_nodes)
        if clash or edge_val(W0, c, c) is not None:
            n_clash += 1
            continue
        if out_wmax(W0, c) > W_MAX_OUT:
            n_big += 1
            continue
        cand.append(c)
    cand.sort(key=lambda c: (round(out_wmax(W0, c), 6), int(out_deg[c]), c))
    log(f"    cell_type={CELL_TYPE} {len(members):,} 个；剔除链/旧节点/自接/原生边 {n_clash:,} 个；"
        f"出权 > {W_MAX_OUT} 剔除 {n_big:,} 个；合格 {len(cand):,} 个")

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
    over_base = sum(1 for x in base_sumw.values() if x >= thr)
    log(f"    链节点对链外目标的累计 |w| 基底：目标 {len(base_sumw):,}  "
        f"最大 {max(base_sumw.values()) if base_sumw else 0:.4f}  超阈 {over_base} 个")

    picked = []
    pool_sumw = defaultdict(float)
    n_skip_cum = 0
    for c in cand:
        if not all(free_between(c, p) for p in picked):
            continue
        bad = False
        for t, w in out_edges(c):
            if t in chain_set or t in picked:
                continue
            if base_sumw[t] + pool_sumw[t] + abs(w) >= thr:
                bad = True
                break
        if bad:
            n_skip_cum += 1
            continue
        picked.append(c)
        for t, w in out_edges(c):
            if t not in chain_set:
                pool_sumw[t] += abs(w)
        if len(picked) == len(NEED):
            break
    log(f"    贪心取 {len(picked)}/{len(NEED)}（累计超阈剔除 {n_skip_cum} 个候选）"
        f"  {'✓' if len(picked) == len(NEED) else '✗ 池不足'}")
    if len(picked) != len(NEED):
        raise RuntimeError(f"池不足：{len(picked)}/{len(NEED)}")
    NODE = dict(zip(NEED, [int(v) for v in picked]))
    for nm in NEED:
        c = NODE[nm]
        log(f"    ⇒ {nm:<7s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={out_wmax(W0, c):.6f}")

    V_NODE = {k: int(E[p]) for k, p in VAL_POS.items()}
    for k, p in VAL_POS.items():
        log(f"    ⇒ {k:<3s} = E[{p}] = #{V_NODE[k]}  （链首放延迟 L={p} 拍）")

    zero_ok = all(edge_val(W0, p, c) is None and edge_val(W0, c, p) is None
                  for p in NODE.values() for c in chain_nodes)
    log(f"    {len(NEED)} 池节点 vs {len(chain_nodes)} 个 E/I 双向零原生边："
        f"{'✓' if zero_ok else '✗'}")
    pair_free = all(free_between(NODE[NEED[i]], NODE[NEED[j]])
                    for i in range(len(NEED)) for j in range(i + 1, len(NEED)))
    log(f"    {len(NEED)} 节点两两双向无原生边：{'✓' if pair_free else '✗'}")

    sumw = defaultdict(float)
    for nm in NEED:
        for t, w in out_edges(NODE[nm]):
            if t not in chain_set:
                sumw[t] += abs(w)
    mx = max((base_sumw[t] + sumw[t] for t in set(base_sumw) | set(sumw)),
             default=0.0)
    over = sum(1 for t in set(base_sumw) | set(sumw)
               if base_sumw[t] + sumw[t] >= thr)
    log(f"    链+池合并下游累计 |w|（含旧节点）：最大 {mx:.4f}  "
        f"超阈(≥{thr:.4f}) 目标 {over} 个  "
        f"{'✓ 解析残余 0' if over == 0 else '✗ 有超阈目标'}")

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未加本设计接线；含 P90+P91 冻结 fabric），CSC 自检 + 静息电平")
    fb = load_fb(DTRI, "dual-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge 链三条 +{CHAIN_W:g}：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank0 = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        未加线真空跑 60 步：全脑放电 {blank0:,}  "
        f"{'✓ 基线静默' if blank0 == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    log(f"        静息：解析 {v_rest:.6f}  实测 v[SA] "
        f"{float(np.asarray(fb.v[NODE['SA']]).ravel()[0]):.6f}")

    d = decay

    def vss(W):
        return v_rest + GAIN * W / (1 - decay)

    # ─────────────────────────────── [D] 方案推演（跑前）
    hr("═")
    log("[D] 方案推演（跑前写死：三槽写入 + 第一级 F1/F2/F3 + 第二级 Fall 权重复核 + 8 组预期）")
    hr("═")
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}   v_ss(W) = {v_rest:.6f} + {GAIN / (1 - decay):.6f}*W")
    log(f"    单路连续阈 W_thr = (1−v_rest)*(1−d)/gain = {(1 - v_rest) * (1 - decay) / GAIN:.6f}")
    log("")
    log("    1) 第一级诊断 F1/F2/F3（双连续槽源，每路 W_AND = 0.103）：")
    f_single = vss(W_AND)
    f_double = vss(2 * W_AND)
    c_on = GAIN * 2 * W_AND + tonic
    v_cur, n1 = v_rest, 0
    while v_cur < 1.0 and n1 < 100:
        v_cur = v_cur * d + c_on
        n1 += 1
    v_cur, n2 = 0.0, 0
    while v_cur < 1.0 and n2 < 100:
        v_cur = v_cur * d + c_on
        n2 += 1
    log(f"       单源 v_ss = {f_single:.6f} < 1 永不点火；双源 v_ss = {f_double:.6f} > 1 ⇒ 点火")
    log(f"       从静息 {n1} 拍首发；从 0 复位再积累 {n2} 拍 ⇒ F1/F2/F3 为周期-{n2} 稳态放电"
        f"（读窗 100 拍预期 ≈{100 // n2}–{100 // n2 + 1} 火）")
    log("")
    log("    2) 第二级诊断 Fall = AND(F3, SC) 权重复核：")
    v_sc_only = vss(W_AND)
    v_naive = v_sc_only + GAIN * W_AND
    v_11 = v_sc_only * (1 - d ** (n2 - 1))
    v_12_base = v_11 * d + GAIN * W_AND + tonic
    w_f3_min = (1.0 - v_12_base) / GAIN
    w_f3_max = (1.0 - v_rest) * (1 - d ** n2) / GAIN
    v_f3_only_peak = v_rest + GAIN * W_F3_FALL / (1 - d ** n2)
    v_both_12 = v_12_base + GAIN * W_F3_FALL
    log(f"       关键差异：SC 为 duty-100 连续源（SC→Fall 取 {W_AND:g}，单源 v_ss={v_sc_only:.4f} < 1），")
    log(f"                 F3 为周期-{n2} 稀疏源（非连续）。")
    log(f"       若 F3→Fall 也取 0.103：SC 稳态上叠加单发 F3 仅达 {v_naive:.4f} < 1 ⇒ 永不点火。")
    log(f"       解析可行窗口：")
    log(f"         下界（F3+SC 周期-{n2} 复位再积累过阈）：W_F3 > {w_f3_min:.4f}")
    log(f"         上界（仅 F3 周期-{n2} 单源永不过阈）：  W_F3 < {w_f3_max:.4f}")
    log(f"       取中值 W_F3_FALL = {W_F3_FALL:g}：")
    log(f"         仅 SC ON：稳态 {v_sc_only:.4f} < 1（安全余量 {1 - v_sc_only:.4f}）")
    log(f"         仅 F3 ON：周期-{n2} 峰值 {v_f3_only_peak:.4f} < 1（安全余量 {1 - v_f3_only_peak:.4f}）")
    log(f"         F3 + SC 同 ON：周期-{n2} 末电位 {v_both_12:.4f} > 1 ⇒ 周期-{n2} 稳态点火"
        f"（读窗预期 ≈{100 // n2}–{100 // n2 + 1} 火）")
    log("")
    log("    3) 三槽写入调度（6 Sel 独立路径 + 12 拍值对齐紧窗）：")
    for q in QUESTIONS:
        parts = []
        for side in ("a", "b", "c"):
            mode, v = q[side]
            L = VAL_POS[v]
            parts.append(f"{side.upper()}={mode}({v}[{L},{L + WIN}))")
        log(f"         {q['tag']}: " + "  ".join(parts)
            + f"  ⇒ 期望 Fall={'ON' if q['exp_fall'] else 'OFF'}  诊断={q['exp_diag']}")
    log("")
    log("    4) 冻结与判据：接线写盘后取 md5_1，跑完空白 + 8 组后再取 md5_2，必须完全一致；")
    log(f"       nnz = {BASE_NNZ:,} + {P90_ADD} + {P91_ADD} + {OUR_ADD} = "
        f"{BASE_NNZ + P90_ADD + P91_ADD + OUR_ADD:,}；残余 0；空白 0；P90+P91 旧 fabric 惰性 0。")

    # ─────────────────────────────── [E] 接线 + 冻结
    hr("═")
    log("[E] 接线（一次接成，此后冻结）")
    hr("═")
    spec = []
    for X in ("A", "B", "C"):
        SS, SR = NODE[f"Sel{X}_S"], NODE[f"Sel{X}_R"]
        SetN, SN = NODE[f"Set{X}"], NODE[f"S{X}"]
        for vs in ("1", "4"):
            vx = V_NODE[f"V{vs}"]
            gs = NODE[f"G_{X}S{vs}"]
            gr = NODE[f"G_{X}R{vs}"]
            spec += [
                (vx, gs, W_AND,  f"V{vs}(E{VAL_POS['V' + vs]}) → G_{X}S{vs} 置位门"),
                (SS, gs, W_AND,  f"Sel{X}_S → G_{X}S{vs}"),
                (gs, SetN, W_OR, f"G_{X}S{vs} → Set{X}（稀疏 {W_OR:g}/路）"),
                (vx, gr, W_AND,  f"V{vs} → G_{X}R{vs} 复位门"),
                (SR, gr, W_AND,  f"Sel{X}_R → G_{X}R{vs}"),
                (gr, SN, W_RST,  f"G_{X}R{vs} → S{X} 复位(−60 直写)"),
            ]
        spec += [
            (SetN, SN, W_SET, f"Set{X} → S{X} 置位(+60)"),
            (SN, SN, W_SELF,  f"S{X} → S{X} 自持(+30)"),
        ]
    # 诊断层 8 条边
    spec += [
        (NODE["SB"], NODE["F1"],   W_AND,     "SB → F1（连续源 0.103）"),
        (NODE["SC"], NODE["F1"],   W_AND,     "SC → F1（连续源 0.103）"),
        (NODE["SA"], NODE["F2"],   W_AND,     "SA → F2（连续源 0.103）"),
        (NODE["SC"], NODE["F2"],   W_AND,     "SC → F2（连续源 0.103）"),
        (NODE["SA"], NODE["F3"],   W_AND,     "SA → F3（连续源 0.103）"),
        (NODE["SB"], NODE["F3"],   W_AND,     "SB → F3（连续源 0.103）"),
        (NODE["F3"], NODE["Fall"], W_F3_FALL, f"F3 → Fall（周期-12稀疏源 {W_F3_FALL:g}）"),
        (NODE["SC"], NODE["Fall"], W_AND,     "SC → Fall（连续源 0.103）"),
    ]
    for pre, post, w, lab in spec:
        old = edge_val(W0, pre, post)
        log(f"    接线 {lab:<42s} W[{post}, {pre}] = {w:+g}  原值 "
            f"{old if old is not None else '无(新增)'}")
    n_new = expected_new(W0, [(x, y, z) for x, y, z, _ in spec])
    Wn = add_edges(W0, [(x, y, z) for x, y, z, _ in spec])
    nnz_exp = BASE_NNZ + P90_ADD + P91_ADD + OUR_ADD
    nnz_ok = (Wn.nnz == BASE_NNZ + P90_ADD + P91_ADD + n_new == nnz_exp
              and n_new == OUR_ADD)
    log(f"    nnz 自检：{BASE_NNZ:,} + {P90_ADD} + {P91_ADD} + {n_new} = "
        f"{BASE_NNZ + P90_ADD + P91_ADD + n_new:,}  实测 {Wn.nnz:,}  {'✓' if nnz_ok else '✗'}")
    sz = save_W(DTRI, Wn)
    del Wn
    gc.collect()
    md5_1 = md5_file(os.path.join(DTRI, "weights.npz"))
    log(f"    写盘 {sz / 1e6:.1f} MB；【冻结 md5_1】{md5_1}")

    fb = load_fb(DTRI, "接线后（冻结起点）")
    bad = []
    for pre, post, w, lab in spec:
        got = fb_edge(fb, post, pre)
        if not (isinstance(got, float) and abs(got - w) < 1e-4):
            bad.append((lab, got))
    log(f"    回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad)}")

    # 回读后的零边复核：链→本设计池方向应恰为 12 条 V→门；本设计池→链应 0 条
    extra = [(p, c) for p in NODE.values() for c in chain_nodes
             if fb_edge(fb, p, c) is not None]
    pool2chain = [(c, p) for p in NODE.values() for c in chain_nodes
                  if fb_edge(fb, c, p) is not None]
    log(f"    链→本设计池的边（应恰为 12 条 V→门）：{len(extra)} 条 "
        f"{'✓' if len(extra) == 12 else '✗'}  {extra if len(extra) != 12 else ''}")
    log(f"    本设计池→链的边（应 0 条）：{len(pool2chain)} 条 "
        f"{'✓' if not pool2chain else '✗'}")
    core_zero = all(fb_edge(fb, NODE[nm], c) is None and fb_edge(fb, c, NODE[nm]) is None
                    for nm in SLOTS + DIAGS for c in chain_nodes)
    log(f"    三槽 SA/SB/SC 与诊断 F1/F2/F3/Fall vs E/I 双向零边：{'✓' if core_zero else '✗'}")

    # ─────────────────────────────── [F] 运行：空白 + 8 组
    watch_all = E + list(I_LIST) + [NODE[n] for n in NEED] + old_nodes

    def report(label, r, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][NODE[n]] for n in NEED)
        p90_sum = sum(r["counts"][n] for n in p90_nodes)
        p91_sum = sum(r["counts"][n] for n in p91_nodes)
        resid = r["total"] - e_sum - i_sum - n_sum - p90_sum - p91_sum
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  本设计 {n_sum}  "
            f"P90旧 {p90_sum}  P91旧 {p91_sum}  ⇒ 链外残余 {resid:,}  "
            f"{'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        log(f"     E 首放 {[r['first'][e] for e in E]}")
        out = dict(label=label, resid=resid, total=r["total"],
                   p90=p90_sum, p91=p91_sum, old=p90_sum + p91_sum)
        for nm in NEED:
            n = NODE[nm]
            ts = r["times"][n]
            late = [t for t in ts if t >= LATE_T]
            li = lock_info(ts)
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=ts, first=r["first"][n], G=li["G"],
                           h1=sum(1 for t in ts if LATE_T <= t < 270),
                           h2=sum(1 for t in ts if t >= 270))
            if nm in SLOTS + DIAGS or r["counts"][n] > 0:
                log(f"     {nm:<7s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                    f"末窗{LATE_LBL} {len(late):>3d}  末电位 {r['v'][n]:.6f}  "
                    f"周期 {li['G']}  时刻 {compress_ranges(ts)}")
        out["diag"] = decode_diag(out["Fall"]["on"], out["F1"]["on"],
                                  out["F2"]["on"], out["F3"]["on"])
        out["per_step_raw"] = r["per_step"]
        return out

    def trace_block(res_item, nms):
        ps = res_item["per_step_raw"]
        log("      头 " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log(f"      {nm:<7s}" + bits(ps, NODE[nm], 0, TRACE_N))
        lo = STEPS - 30
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log(f"      {nm:<7s}" + bits(ps, NODE[nm], lo, STEPS))

    hr("═")
    log("[F] 运行（空白 + 8 组全排列；同一份冻结 W，只改刺激调度）")
    hr("═")

    res = {}
    r_blank = run_sched(fb, {}, watch_all)
    res["BLANK"] = report("空白（零刺激 320 步）", r_blank,
                          "预期：全脑 0、三槽与诊断层不自点、P90/P91 旧 fabric 0")
    blank_ok = (r_blank["total"] == 0
                and all(res["BLANK"][nm]["cnt"] == 0 for nm in SLOTS + DIAGS)
                and res["BLANK"]["old"] == 0)

    for q in QUESTIONS:
        sched = build_sched(q, NODE, V_NODE)
        stim_desc = []
        for side in ("a", "b", "c"):
            mode, v = q[side]
            L = VAL_POS[v]
            stim_desc.append(f"{side.upper()}={mode}({v}[{L},{L + WIN}))")
        r = run_sched(fb, sched, watch_all)
        res[q["tag"]] = report(
            f"{q['tag']}（A={q['a'][0]}({q['a'][1]})  B={q['b'][0]}({q['b'][1]})  "
            f"C={q['c'][0]}({q['c'][1]})）", r,
            f"刺激 {' '.join(stim_desc)}；期望 Fall={'ON' if q['exp_fall'] else 'OFF'} 诊断={q['exp_diag']}")
        log(f"     ⇒ 解码诊断：{res[q['tag']]['diag']}（期望 {q['exp_diag']}）  "
            f"Fall={'ON' if res[q['tag']]['Fall']['on'] else 'OFF'}  "
            f"F1/F2/F3={'ON' if res[q['tag']]['F1']['on'] else 'OFF'}/"
            f"{'ON' if res[q['tag']]['F2']['on'] else 'OFF'}/"
            f"{'ON' if res[q['tag']]['F3']['on'] else 'OFF'}")
        active = [gate_name(side.upper(), q[side][0], q[side][1]) for side in ("a", "b", "c")]
        log("      逐拍（头 40 / 尾 30）：")
        trace_block(res[q["tag"]],
                    active + ["SetA", "SetB", "SetC", "SA", "SB", "SC", "F1", "F2", "F3", "Fall"])

    # ─────────────────────────────── [G] 判据
    hr("═")
    log("[G] 判据汇总")
    hr("═")
    md5_2 = md5_file(os.path.join(DTRI, "weights.npz"))

    c_diag, c_slot, persist = {}, {}, {}
    for q in QUESTIONS:
        r = res[q["tag"]]
        fall_got = r["Fall"]["on"]
        f_got = (r["F1"]["on"], r["F2"]["on"], r["F3"]["on"])
        diag_got = r["diag"]
        ok_d = (fall_got == q["exp_fall"] and f_got == q["exp_f"]
                and diag_got == q["exp_diag"])
        c_diag[q["tag"]] = ok_d
        log(f"  判据·8组诊断  {q['tag']}: Fall={'ON ' if fall_got else 'OFF'} "
            f"F1/F2/F3={'/'.join('ON ' if x else 'OFF' for x in f_got)} "
            f"诊断={diag_got:<4s}（期望 {q['exp_diag']}）  {'✓' if ok_d else '✗'}")

        a_exp, b_exp, c_exp = q["a"][0] == "ON", q["b"][0] == "ON", q["c"][0] == "ON"
        s_got = (r["SA"]["on"], r["SB"]["on"], r["SC"]["on"])
        c_slot[q["tag"]] = (s_got == (a_exp, b_exp, c_exp))
        if not c_slot[q["tag"]]:
            log(f"                槽实测 SA/SB/SC={s_got} 期望={(a_exp, b_exp, c_exp)}  ✗")

        ok_p = True
        for side, nm in (("a", "SA"), ("b", "SB"), ("c", "SC")):
            exp_on = q[side][0] == "ON"
            want = STEPS - LATE_T if exp_on else 0
            got = r[nm]["late"]
            if got != want:
                ok_p = False
        for nm, exp_on in (("F1", q["exp_f"][0]), ("F2", q["exp_f"][1]),
                           ("F3", q["exp_f"][2]), ("Fall", q["exp_fall"])):
            if exp_on:
                if not (r[nm]["late"] > 0 and r[nm]["h1"] > 0 and r[nm]["h2"] > 0):
                    ok_p = False
            else:
                if r[nm]["late"] != 0:
                    ok_p = False
        persist[q["tag"]] = ok_p
        log(f"  判据·持久性   {q['tag']}: 槽末窗 SA/SB/SC="
            f"{r['SA']['late']}/{r['SB']['late']}/{r['SC']['late']}  "
            f"F1/F2/F3/Fall={r['F1']['late']}/{r['F2']['late']}/{r['F3']['late']}/{r['Fall']['late']}  "
            f"Fall前后半={r['Fall']['h1']}/{r['Fall']['h2']}  {'✓' if ok_p else '✗'}")

    q1_fall = res["Q1"]["Fall"]["on"]
    q2_fall = res["Q2"]["Fall"]["on"]
    rebind = (q1_fall and not q2_fall
              and res["Q1"]["diag"] == "无阻塞"
              and res["Q2"]["diag"] == "SA阻塞"
              and res["Q5"]["diag"] == "无单一解"
              and md5_1 == md5_2)
    log(f"  判据·重绑定   Q1={res['Q1']['diag']} / Q2={res['Q2']['diag']} / "
        f"Q5={res['Q5']['diag']} 且 md5_1==md5_2 ⇒ 同一权重仅刺激不同  {'✓' if rebind else '✗'}")

    freeze_ok = (md5_1 == md5_2)
    log(f"  判据·冻结     md5_1 = {md5_1}")
    log(f"                md5_2 = {md5_2}  "
        f"{'✓ 一致（权重未被任何运行改动）' if freeze_ok else '✗ 不一致'}")

    zero_ok2 = (zero_ok and core_zero and len(extra) == 12 and not pool2chain)
    log(f"  判据·零边     {len(NEED)} 池节点 vs E/I 双向无原生边 + 槽/诊断层零边  "
        f"{'✓' if zero_ok2 else '✗'}")
    log(f"  判据·nnz      {nnz_ok}（BASE + {P90_ADD} + {P91_ADD} + {OUR_ADD} = {nnz_exp:,}）")

    run_tags = ["BLANK"] + [q["tag"] for q in QUESTIONS]
    resid_ok = all(res[t]["resid"] == 0 for t in run_tags)
    log("  判据·残余     "
        + "  ".join(f"{t}={res[t]['resid']}" for t in run_tags)
        + f"  {'✓ 全部 0' if resid_ok else '✗'}")

    old_ok = all(res[t]["old"] == 0 for t in run_tags)
    log("  判据·旧惰性   "
        + "  ".join(f"{t}={res[t]['old']}" for t in run_tags)
        + f"  {'✓ P90+P91 旧 fabric 全程 0' if old_ok else '✗ 被意外激活'}")

    log(f"  判据·空白     全脑 {r_blank['total']}、槽/诊断层放电 "
        + "/".join(str(res["BLANK"][nm]["cnt"]) for nm in SLOTS + DIAGS)
        + f"  {'✓' if blank_ok else '✗'}")

    ok_all = (all(c_diag.values()) and all(c_slot.values()) and all(persist.values())
              and rebind and freeze_ok and zero_ok2 and nnz_ok and resid_ok
              and blank_ok and old_ok)

    # ─────────────────────────────── [H] 失败分层定位（不调参）
    hr("═")
    log("[H] 失败分层定位（槽层 → F1/F2/F3 层 → Fall 层 → 别的；只诊断，不调参）")
    hr("═")
    failed = [q for q in QUESTIONS if not (c_diag[q["tag"]] and c_slot[q["tag"]])]
    if not failed:
        log("    8 组全部符合期望，无需分层定位。")
    for q in failed:
        r = res[q["tag"]]
        log(f"    {q['tag']}（期望 Fall={'ON' if q['exp_fall'] else 'OFF'} 诊断={q['exp_diag']}，"
            f"实测 Fall={'ON' if r['Fall']['on'] else 'OFF'} 诊断={r['diag']}）：")
        slot_bad = []
        for side, nm in (("a", "SA"), ("b", "SB"), ("c", "SC")):
            exp_on = q[side][0] == "ON"
            if r[nm]["on"] != exp_on:
                slot_bad.append(nm)
                mode, v = q[side]
                g = gate_name(side.upper(), mode, v)
                log(f"      ① 槽层 {nm} 错误：期望 {'ON' if exp_on else 'OFF'}，实测 "
                    f"{'ON' if r[nm]['on'] else 'OFF'}（首放 {r[nm]['first']} 末窗 {r[nm]['late']} "
                    f"末电位 {r[nm]['v_end']:.6f}）；门 {g} 首放 {r[g]['first']} 总 {r[g]['cnt']}")
        if slot_bad:
            log(f"      ⇒ 定位到 ① 槽层（{'/'.join(slot_bad)}）。")
            continue
        f_bad = []
        for nm, exp_on in zip(("F1", "F2", "F3"), q["exp_f"]):
            if r[nm]["on"] != exp_on:
                f_bad.append(nm)
                log(f"      ② 第一级 {nm} 错误：期望 {'ON' if exp_on else 'OFF'}，实测 "
                    f"{'ON' if r[nm]['on'] else 'OFF'}（首放 {r[nm]['first']} 末窗 {r[nm]['late']} "
                    f"末电位 {r[nm]['v_end']:.6f}）")
        if f_bad:
            log(f"      ⇒ 定位到 ② F1/F2/F3 层（{'/'.join(f_bad)}）。")
            continue
        if r["Fall"]["on"] != q["exp_fall"]:
            log(f"      ③ 第二级 Fall 错误：F3={'ON' if r['F3']['on'] else 'OFF'} "
                f"SC={'ON' if r['SC']['on'] else 'OFF'}，但 Fall={'ON' if r['Fall']['on'] else 'OFF'} "
                f"（首放 {r['Fall']['first']} 末窗 {r['Fall']['late']} 末电位 {r['Fall']['v_end']:.6f}）")

    # ─────────────────────────────── [I] 结论
    hr("═")
    log("[I] 结论")
    hr("═")
    if ok_all:
        log("  ⇒ 成：冻结权重下的三槽两级诊断网络达成 —— 一次接线、8 组全排列只换刺激：")
        log("    8 组 Fall 与诊断（无阻塞 / SA阻塞 / SB阻塞 / SC阻塞 / 无单一解）全对；")
        log("    三槽写入与读窗持久性（ON duty-100 100/100、OFF 全 0）全过；")
        log(f"    重绑定成立（同一 weights.npz md5={md5_1[:16]}…、仅刺激不同、诊断随组合切换）；")
        log(f"    md5 冻结前后一致；零边、nnz={nnz_exp:,}、残余 0、空白 0、旧 fabric 惰性 0 全过。")
    else:
        log("  ⇒ 未全过，按 [H] 分层定位如实报告；不调参、不凑成功。")
    log(f"\n日志：{LOG_PATH}  数据：{DTRI}")
    hr("═")
    close_log()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        close_log()
        raise
    sys.exit(0)
