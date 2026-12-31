"""P93：冻结权重下的诊断→修复闭环 ——「诊断即处方：只换写入刺激、不改边」

问题
----
P92 在冻结权重下实现了三槽写入（SA/SB/SC）与两级诊断网络（F1/F2/F3/Fall），
8 组全排列诊断全对。本实验在其基础上增加「修复」闭环，验证诊断输出是可执行的
修复处方 —— 诊断出阻塞槽后，不改任何边（weights.npz 全程冻结、md5 不变），
只通过重新运行写入刺激（换值刺激把阻塞槽写成 ON）完成修复并复验。

结构（完全复用 P92 三槽写入 + 两级诊断；新开 28 个 T2a 池节点）
--------------------------------------------------------------
    v ← v*decay + gain*ΣW*s + tonic    decay=0.818731  tonic=0.14  gain=0.3
    v_rest = 0.772332   v_ss(W) = 0.772332 + 1.654997*W
    单路连续阈 W_thr = 0.137564
    三槽 SA / SB / SC：Set → +60 置位 / 复位门 → −60 直写 / 自持 +30
        ON ⇒ 每拍持续放电（duty-100）；−60 单发 ⇒ 熄灭不自起
    置位线（每槽 2 门 + OR 汇总）：G_XS{1,4} = AND(V{1,4}, SelX_S) 每路 0.103
        → SetX = OR(两门) 稀疏口径 1.6 → S_X +60
    复位线（每槽 2 门直写 −60）：G_XR{1,4} = AND(V{1,4}, SelX_R) 每路 0.103
        → S_X −60 直连
    第一级诊断 F1 / F2 / F3：双连续槽源，每路 0.103（周期-12 稳态放电）
    第二级诊断 Fall = AND(F3, SC)：SC → Fall 连续源 0.103；F3 → Fall 周期-12
        稀疏源 0.58（解析窗口 (0.4757, 0.6901) 中值）
    值 V1..V4 = E19/E12/E7/E3（本设计用 V1/V4，均满足 index ≥ 3）
    池节点 28 = 6 Sel + 12 写入门 + 3 OR + 3 槽 + 4 诊断(F1/F2/F3/Fall)（T2a）
    从 data/fly-data-tridiag 复制到 data/fly-data-fixfrz；反推并禁选
    P90(13) + P91(17) + P92(28) 共 58 个旧节点（旧 fabric 全程保持惰性 0）。

三类修复场景（同一份冻结 weights.npz，每次修复只重跑写入刺激）
--------------------------------------------------------------
    场景一（单槽阻塞 → 诊断指认 → 处方修复 → 复验通过，测 SA 与 SB 两组）：
      - S1A_DIAG: SA=OFF(V4), SB=ON(V1), SC=ON(V4)  ⇒ Fall=OFF, F1=ON, 诊断「SA阻塞」
      - S1A_FIX : 按处方只改 SA=ON(V1)，其余不变    ⇒ Fall=ON,  全 F ON, 诊断「无阻塞」
      - S1B_DIAG: SA=ON(V4), SB=OFF(V1), SC=ON(V1)  ⇒ Fall=OFF, F2=ON, 诊断「SB阻塞」
      - S1B_FIX : 按处方只改 SB=ON(V4)，其余不变    ⇒ Fall=ON,  全 F ON, 诊断「无阻塞」

    场景二（双槽阻塞 → 无单一解 → 半修复阴性对照 → 全修复通过）：
      - S2_DIAG : SA=OFF(V1), SB=OFF(V4), SC=ON(V1) ⇒ Fall=OFF, 三 F 全 OFF, 诊断「无单一解」
      - S2_HALF : 【阴性对照】只修 SA=ON(V4)，SB 仍 OFF ⇒ Fall 仍 OFF, F2=ON, 诊断指认「SB阻塞」
      - S2_FULL : 按新诊断处方再修 SB=ON(V1)        ⇒ Fall=ON,  全 F ON, 诊断「无阻塞」

    场景三（三槽全 ON 基线，修复环节无需动）：
      - S3_BASE : SA=ON(V1), SB=ON(V4), SC=ON(V1)   ⇒ Fall=ON,  全 F ON, 诊断「无阻塞」（跳过修复）

判据：三类场景的诊断与修复复验全对；阴性对照成立（只修一个不够，Fall 仍 OFF 且指认余槽）；
      md5 前后一致；重绑定；槽与诊断持久性；零边；nnz 自检；残余 0；空白 0；
      旧 P90/P91/P92 fabric 惰性 0。日志同时写入 results/p93_stdout.txt。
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
DSRC = os.path.join(ROOT, "data", "fly-data-tridiag")          # 源（只读，含 P90+P91+P92 共 107 边）
DFIX = os.path.join(ROOT, "data", "fly-data-fixfrz")           # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p93_stdout.txt")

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
W_OR = 1.6              # AND(稀疏单发) → SetX，稀疏口径（P90/P91/P92 同款）

BASE_NNZ = 25582997
P90_ADD = 27                                # P90 已有设计边（13 节点）
P91_ADD = 30                                # P91 已有设计边（17 节点）
P92_ADD = 50                                # P92 已有设计边（28 节点）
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
DIAG_TO_SIDE = {"SA阻塞": "a", "SB阻塞": "b", "SC阻塞": "c"}


def flip_val(vname):
    """修复时换一个值刺激（V1 ↔ V4），证明不依赖原值通路。"""
    return "V1" if vname == "V4" else "V4"


def expected_from_cfg(cfg):
    """由三槽配置推导期望的 Fall、F1/F2/F3 与诊断文本。"""
    a_on = cfg["a"][0] == "ON"
    b_on = cfg["b"][0] == "ON"
    c_on = cfg["c"][0] == "ON"
    f1 = b_on and c_on
    f2 = a_on and c_on
    f3 = a_on and b_on
    fall = f3 and c_on
    return dict(exp_fall=fall, exp_f=(f1, f2, f3),
                exp_diag=decode_diag(fall, f1, f2, f3))


def make_step(tag, scene, phase, cfg, note):
    exp = expected_from_cfg(cfg)
    return dict(tag=tag, scene=scene, phase=phase,
                a=cfg["a"], b=cfg["b"], c=cfg["c"],
                exp_fall=exp["exp_fall"], exp_f=exp["exp_f"],
                exp_diag=exp["exp_diag"], note=note)


def apply_prescription(diag, cur_cfg, manual_side=None):
    """把诊断结论翻译为可执行处方（只改刺激配置，不改边）。

    返回 (action_desc, next_cfg, target_side)：
      - 若 diag == '无阻塞'：无需修复，next_cfg = None
      - 若 diag 指认单槽（SA/SB/SC 阻塞）：把该槽置 ON 并切换值刺激（V1↔V4）
      - 若 diag == '无单一解' 且提供 manual_side（阴性对照半修复）：只修该槽
    """
    if diag == "无阻塞":
        return "诊断无阻塞 ⇒ 修复环节不动（跳过）", None, None
    side = DIAG_TO_SIDE.get(diag)
    if side is not None:
        old_mode, old_v = cur_cfg[side]
        new_v = flip_val(old_v)
        nxt = dict(cur_cfg)
        nxt[side] = ("ON", new_v)
        return (f"按诊断「{diag}」执行处方：S{side.upper()} 由 {old_mode}({old_v}) "
                f"改写为 ON({new_v})，其余槽与权重不动"), nxt, side
    if diag == "无单一解" and manual_side is not None:
        old_mode, old_v = cur_cfg[manual_side]
        new_v = flip_val(old_v)
        nxt = dict(cur_cfg)
        nxt[manual_side] = ("ON", new_v)
        return (f"诊断「无单一解」⇒ 阴性对照半修复：先仅修 S{manual_side.upper()} "
                f"由 {old_mode}({old_v}) 改写为 ON({new_v})，另一故障槽暂不动"), nxt, manual_side
    return f"异常诊断「{diag}」无法生成自动处方", None, None


# ────────────────────────────────────────────────────────── 日志
_LOG_FH = None


def init_log(path):
    """同时写 stdout 与 results/p93_stdout.txt；若 stdout 已被重定向到同文件则不重复写。"""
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


def fmt_cfg(cfg):
    return "  ".join(f"S{s.upper()}={cfg[s][0]}({cfg[s][1]})" for s in ("a", "b", "c"))


# ────────────────────────────────────────────────────────── 反推 P90(13)+P91(17)+P92(28) 旧节点
def old_fabric_nodes(W0, chain_set):
    """从 fly-data-tridiag（含 P90 27 边 + P91 30 边 + P92 50 边）按结构签名反推全部 58 个旧节点。

    签名区分：
      - P90 槽（1 个）：自环 +30，入 1 条 +60（Set0，入 4 条 1.6）与 1 条 −60（Rst0，入 4 条 1.6）
      - P91/P92 槽（共 5 个）：自环 +30，入 1 条 +60（SetX，入 2 条 1.6）与 2 条 −60（复位门直写）
        进一步按它们共同指向的双槽 AND 节点（Z91 / F1 / F2 / F3）区分：
          * P91 2 个槽：各自仅指向 1 个双槽 AND（Z91）
          * P92 3 个槽：各自指向 2 个双槽 AND（F1/F2/F3 两两配对），且其中 1 个槽（SC）
            还与 F3（0.58 稀疏边）共同指向第二级 Fall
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
    p90_slots, dual_tri_slots = [], []
    for s0 in cands:
        set_pre = pres_of(s0, W_SET)
        rst_pre = pres_of(s0, W_RST)
        if len(set_pre) == 1 and len(rst_pre) == 1:
            p90_slots.append((s0, set_pre[0], rst_pre[0]))
        elif len(set_pre) == 1 and len(rst_pre) == 2:
            dual_tri_slots.append((s0, set_pre[0], sorted(rst_pre)))

    if len(p90_slots) != 1:
        raise RuntimeError(f"P90 槽反推失败：候选 {len(p90_slots)} 个（应恰 1）")
    if len(dual_tri_slots) != 5:
        raise RuntimeError(f"P91+P92 槽反推失败：候选 {len(dual_tri_slots)} 个（应恰 5）")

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

    # 区分 P91(2 槽) 与 P92(3 槽)：统计 5 槽的 W_AND 出边共同指向的双槽 AND 节点
    W_csc = W0.tocsc()
    slot_info = {sx: (setx, grx) for sx, setx, grx in dual_tri_slots}
    slot_ids = [sx for sx, _, _ in dual_tri_slots]
    and_posts = defaultdict(list)          # post -> [来自 5 槽的 pre 列表]
    for sx in slot_ids:
        a, b = int(W_csc.indptr[sx]), int(W_csc.indptr[sx + 1])
        for k in range(a, b):
            if abs(float(W_csc.data[k]) - W_AND) < 1e-6:
                and_posts[int(W_csc.indices[k])].append(sx)

    pair_ands = {p: sorted(pres) for p, pres in and_posts.items() if len(pres) == 2}
    if len(pair_ands) != 4:
        raise RuntimeError(f"P91 Z + P92 F1/F2/F3 反推失败：双槽 AND 候选 {len(pair_ands)} 个（应恰 4）")

    slot_pair_cnt = defaultdict(int)
    for p, pres in pair_ands.items():
        for sx in pres:
            slot_pair_cnt[sx] += 1

    p91_s_ids = sorted(sx for sx in slot_ids if slot_pair_cnt[sx] == 1)
    p92_s_ids = sorted(sx for sx in slot_ids if slot_pair_cnt[sx] == 2)
    if len(p91_s_ids) != 2 or len(p92_s_ids) != 3:
        raise RuntimeError(f"P91/P92 槽划分失败：P91={len(p91_s_ids)}(应2) P92={len(p92_s_ids)}(应3)")

    def collect_slot_nodes(s_ids, tag):
        nodes, detail = [], []
        for sx in s_ids:
            setx, grx = slot_info[sx]
            gsx = pres_of(setx, W_OR)
            if len(gsx) != 2:
                raise RuntimeError(f"{tag} Set 门反推失败：{len(gsx)} ≠ 2")
            sels = sel_of(gsx)
            selr = sel_of(grx)
            if len(sels) != 1 or len(selr) != 1:
                raise RuntimeError(f"{tag} Sel 反推失败：{sels} / {selr}")
            nodes += [sx, setx] + sorted(gsx) + sorted(grx) + sorted(sels) + sorted(selr)
            detail.append(dict(S=sx, Set=setx, gS=sorted(gsx), gR=sorted(grx),
                               SelS=sorted(sels)[0], SelR=sorted(selr)[0]))
        return nodes, detail

    # P91 (17 节点)
    p91, p91_detail = collect_slot_nodes(p91_s_ids, "P91")
    z_hits = [p for p, pres in pair_ands.items() if set(pres) == set(p91_s_ids)]
    if len(z_hits) != 1:
        raise RuntimeError(f"P91 Z 反推失败：候选 {z_hits}（应恰 1）")
    Z91 = z_hits[0]
    p91.append(Z91)
    if len(set(p91)) != 17:
        raise RuntimeError(f"P91 节点数 {len(set(p91))} ≠ 17")

    # P92 (28 节点)
    p92, p92_detail = collect_slot_nodes(p92_s_ids, "P92")
    p92_s_set = set(p92_s_ids)
    f_nodes = sorted(p for p, pres in pair_ands.items() if set(pres) < p92_s_set)
    if len(f_nodes) != 3:
        raise RuntimeError(f"P92 F1/F2/F3 反推失败：候选 {f_nodes}（应恰 3）")

    # 找 P92 的 Fall：收到来自 F1/F2/F3 之一的 W_F3_FALL(0.58) 边，且收到来自 P92 槽的 W_AND 边
    fall_hits = []
    for fn in f_nodes:
        a, b = int(W_csc.indptr[fn]), int(W_csc.indptr[fn + 1])
        for k in range(a, b):
            if abs(float(W_csc.data[k]) - W_F3_FALL) < 1e-6:
                cand_fall = int(W_csc.indices[k])
                sc_pres = [sx for sx in and_posts.get(cand_fall, []) if sx in p92_s_set]
                if len(sc_pres) == 1:
                    fall_hits.append((cand_fall, fn, sc_pres[0]))
    if len(fall_hits) != 1:
        raise RuntimeError(f"P92 Fall 反推失败：候选 {fall_hits}（应恰 1）")
    Fall92, F3_92, SC_92 = fall_hits[0]
    p92 += f_nodes + [Fall92]
    if len(set(p92)) != 28:
        raise RuntimeError(f"P92 节点数 {len(set(p92))} ≠ 28")

    all_old = p90 + p91 + p92
    if len(set(all_old)) != 58:
        raise RuntimeError(f"P90+P91+P92 去重节点数 {len(set(all_old))} ≠ 58")
    return p90, p91, p92, dict(
        p90=dict(S=S0, Set=Set0, Rst=Rst0, gS=sorted(gS0), gR=sorted(gR0),
                 SelS=sorted(selS0)[0], SelR=sorted(selR0)[0]),
        p91=dict(slots=p91_detail, Z=Z91),
        p92=dict(slots=p92_detail, F=f_nodes, F3=F3_92, SC=SC_92, Fall=Fall92),
    )


# ────────────────────────────────────────────────────────── 运行器（逐拍刺激表）
def build_sched(cfg, NODE, V_NODE):
    """三槽配置 cfg 的逐拍刺激表：t → [idx…]。只改刺激，不改边。"""
    sched = {}
    for side in ("a", "b", "c"):
        mode, vname = cfg[side]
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
    log("P93  冻结权重下的诊断→修复闭环：诊断即处方，不改任何边，只重跑写入刺激并复验")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-fixfrz（从 fly-data-tridiag 复制，含 P90 27 + P91 30 + P92 50 边；"
        "不碰其他 fly-data-* 目录）")
    if os.path.isdir(DFIX):
        for _ in range(5):
            try:
                shutil.rmtree(DFIX)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-fixfrz")
    os.makedirs(DFIX, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(DSRC, fn), os.path.join(DFIX, fn))
    same = (open(os.path.join(DSRC, "weights.npz"), "rb").read()
            == open(os.path.join(DFIX, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DFIX, fn)) / 1e6:8.1f} MB")
    log(f"    与 fly-data-tridiag 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W（tridiag），校验 E 链 / I 回路 / nnz（含 P90 27 + P91 30 + P92 50）")
    W0 = read_W(DFIX)
    nnz_base_exp = BASE_NNZ + P90_ADD + P91_ADD + P92_ADD
    nnz_base_ok = W0.nnz == nnz_base_exp
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {nnz_base_exp:,} "
        f"（BASE {BASE_NNZ:,} + P90 {P90_ADD} + P91 {P91_ADD} + P92 {P92_ADD}）  "
        f"{'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:+g}）：{'✓' if ok_inh else '✗'}")

    chain_nodes = list(E) + list(I_LIST)
    chain_set = set(chain_nodes)

    # ─────────────────────────────── [B] 反推 P90+P91+P92 旧节点 + 选 28 个池节点（T2a）
    log("\n[B] 反推 P90(13) + P91(17) + P92(28) 共 58 个旧节点 → 禁选；再选本设计 28 个池节点")
    log(f"    （T2a；与 E/I 双向无原生边；无自接；两两双向无原生边；max|w_out| ≤ {W_MAX_OUT}；"
        "旧 fabric 保持惰性）")
    p90_nodes, p91_nodes, p92_nodes, old_map = old_fabric_nodes(W0, chain_set)
    old_nodes = p90_nodes + p91_nodes + p92_nodes
    log(f"    P90 旧节点反推 {len(p90_nodes)} 个 ✓：S=#{old_map['p90']['S']}  "
        f"Set=#{old_map['p90']['Set']}  Rst=#{old_map['p90']['Rst']}")
    log(f"    P91 旧节点反推 {len(p91_nodes)} 个 ✓：S={[d['S'] for d in old_map['p91']['slots']]}  "
        f"Z=#{old_map['p91']['Z']}")
    log(f"    P92 旧节点反推 {len(p92_nodes)} 个 ✓：S={[d['S'] for d in old_map['p92']['slots']]}  "
        f"F={old_map['p92']['F']}  Fall=#{old_map['p92']['Fall']}")

    with np.load(os.path.join(DFIX, "brain.npz")) as meta:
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
    log("\n[C] 首批加载 FlyBrain（未加本设计接线；含 P90+P91+P92 冻结 fabric），CSC 自检 + 静息电平")
    fb = load_fb(DFIX, "tridiag-orig")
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

    # ─────────────────────────────── [D] 方案推演（跑前）
    hr("═")
    log("[D] 方案推演（跑前写死：复用 P92 三槽+两级诊断；新增三类诊断→修复闭环场景）")
    hr("═")
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}   v_ss(W) = {v_rest:.6f} + {GAIN / (1 - decay):.6f}*W")
    log(f"    锁存 +{W_SET:g}/{W_RST:+g}/+{W_SELF:g}；AND 每路 {W_AND:g}；"
        f"Fall 稀疏路 F3→Fall={W_F3_FALL:g}、SC→Fall={W_AND:g}；STEPS={STEPS} 末窗 t≥{LATE_T}")
    log("")
    log("    三类场景（不改任何边，每次修复仅按诊断处方重跑写入刺激）：")
    log("      场景一（单槽阻塞 → 诊断指认 → 处方修复 → 复验通过）：")
    log("        1A) S1A_DIAG: SA=OFF(V4), SB=ON(V1), SC=ON(V4)  ⇒ 期望 Fall=OFF  诊断「SA阻塞」")
    log("            S1A_FIX : 处方把 SA 改写成 ON(V1)           ⇒ 期望 Fall=ON   诊断「无阻塞」")
    log("        1B) S1B_DIAG: SA=ON(V4), SB=OFF(V1), SC=ON(V1)  ⇒ 期望 Fall=OFF  诊断「SB阻塞」")
    log("            S1B_FIX : 处方把 SB 改写成 ON(V4)           ⇒ 期望 Fall=ON   诊断「无阻塞」")
    log("      场景二（双槽阻塞 → 无单一解 → 半修复阴性对照 → 全修复通过）：")
    log("        2a) S2_DIAG : SA=OFF(V1), SB=OFF(V4), SC=ON(V1) ⇒ 期望 Fall=OFF  诊断「无单一解」")
    log("        2b) S2_HALF : 【阴性对照】只修 SA=ON(V4)        ⇒ 期望 Fall=OFF  诊断「SB阻塞」")
    log("        2c) S2_FULL : 按新诊断处方再修 SB=ON(V1)        ⇒ 期望 Fall=ON   诊断「无阻塞」")
    log("      场景三（三槽全 ON 基线，修复环节不动）：")
    log("        3a) S3_BASE : SA=ON(V1), SB=ON(V4), SC=ON(V1)   ⇒ 期望 Fall=ON   诊断「无阻塞」（无需修复）")
    log("")
    log(f"    冻结与 nnz：接线写盘后取 md5_1，全场景跑完取 md5_2 必须一致；"
        f"nnz = {BASE_NNZ:,} + {P90_ADD} + {P91_ADD} + {P92_ADD} + {OUR_ADD} = "
        f"{BASE_NNZ + P90_ADD + P91_ADD + P92_ADD + OUR_ADD:,}；"
        "残余 0；空白 0；旧 P90+P91+P92 fabric 惰性 0。")

    # ─────────────────────────────── [E] 接线 + 冻结
    hr("═")
    log("[E] 接线（一次接成，此后全程冻结，修复阶段绝不改边）")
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
    # 诊断层 8 条边（照抄 P92）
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
    nnz_exp = BASE_NNZ + P90_ADD + P91_ADD + P92_ADD + OUR_ADD
    nnz_ok = (Wn.nnz == BASE_NNZ + P90_ADD + P91_ADD + P92_ADD + n_new == nnz_exp
              and n_new == OUR_ADD)
    log(f"    nnz 自检：{BASE_NNZ:,} + {P90_ADD} + {P91_ADD} + {P92_ADD} + {n_new} = "
        f"{BASE_NNZ + P90_ADD + P91_ADD + P92_ADD + n_new:,}  实测 {Wn.nnz:,}  "
        f"{'✓' if nnz_ok else '✗'}")
    sz = save_W(DFIX, Wn)
    del Wn
    gc.collect()
    md5_1 = md5_file(os.path.join(DFIX, "weights.npz"))
    log(f"    写盘 {sz / 1e6:.1f} MB；【冻结 md5_1】{md5_1}")

    fb = load_fb(DFIX, "接线后（冻结起点）")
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

    # ─────────────────────────────── [F] 运行：空白 + 三类诊断修复场景
    watch_all = E + list(I_LIST) + [NODE[n] for n in NEED] + old_nodes

    def report(label, r, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][NODE[n]] for n in NEED)
        p90_sum = sum(r["counts"][n] for n in p90_nodes)
        p91_sum = sum(r["counts"][n] for n in p91_nodes)
        p92_sum = sum(r["counts"][n] for n in p92_nodes)
        old_sum = p90_sum + p91_sum + p92_sum
        resid = r["total"] - e_sum - i_sum - n_sum - old_sum
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  本设计 {n_sum}  "
            f"旧(P90/P91/P92) {p90_sum}/{p91_sum}/{p92_sum}  ⇒ 链外残余 {resid:,}  "
            f"{'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        log(f"     E 首放 {[r['first'][e] for e in E]}")
        out = dict(label=label, resid=resid, total=r["total"],
                   p90=p90_sum, p91=p91_sum, p92=p92_sum, old=old_sum)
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

    def exec_step(step):
        sched = build_sched(step, NODE, V_NODE)
        stim_desc = []
        for side in ("a", "b", "c"):
            mode, v = step[side]
            L = VAL_POS[v]
            stim_desc.append(f"{side.upper()}={mode}({v}[{L},{L + WIN}))")
        r = run_sched(fb, sched, watch_all)
        rep = report(
            f"{step['tag']} [{step['scene']}·{step['phase']}] ({fmt_cfg(step)})", r,
            f"刺激 {' '.join(stim_desc)}；期望 Fall={'ON' if step['exp_fall'] else 'OFF'} "
            f"诊断={step['exp_diag']}")
        log(f"     ⇒ 解码诊断：{rep['diag']}（期望 {step['exp_diag']}）  "
            f"Fall={'ON' if rep['Fall']['on'] else 'OFF'}  "
            f"F1/F2/F3={'ON' if rep['F1']['on'] else 'OFF'}/"
            f"{'ON' if rep['F2']['on'] else 'OFF'}/"
            f"{'ON' if rep['F3']['on'] else 'OFF'}")
        active = [gate_name(side.upper(), step[side][0], step[side][1])
                  for side in ("a", "b", "c")]
        log("      逐拍（头 40 / 尾 30）：")
        trace_block(rep,
                    active + ["SetA", "SetB", "SetC", "SA", "SB", "SC", "F1", "F2", "F3", "Fall"])
        return rep

    hr("═")
    log("[F] 运行（空白 + 三类诊断修复闭环；同一份冻结 W，只换写入刺激）")
    hr("═")

    res = {}
    steps_run = []
    prescriptions = {}

    r_blank = run_sched(fb, {}, watch_all)
    res["BLANK"] = report("空白（零刺激 320 步）", r_blank,
                          "预期：全脑 0、三槽与诊断层不自点、旧 P90/P91/P92 fabric 0")
    blank_ok = (r_blank["total"] == 0
                and all(res["BLANK"][nm]["cnt"] == 0 for nm in SLOTS + DIAGS)
                and res["BLANK"]["old"] == 0)

    # ── 场景一 A：SA 阻塞 → 诊断指认 SA → 按处方修 SA → 复验 Fall=ON
    log("\n  ══ 场景一 A：单槽阻塞（SA=OFF）→ 诊断指认 → 处方重写修复 → 复验")
    s1a_cfg = dict(a=("OFF", "V4"), b=("ON", "V1"), c=("ON", "V4"))
    s1a_diag = make_step("S1A_DIAG", "场景一A", "诊断", s1a_cfg, "只写坏 SA，诊断应指认 SA阻塞")
    steps_run.append(s1a_diag)
    res["S1A_DIAG"] = exec_step(s1a_diag)

    act_1a, fix_1a_cfg, tgt_1a = apply_prescription(res["S1A_DIAG"]["diag"], s1a_cfg)
    prescriptions["S1A"] = dict(diag=res["S1A_DIAG"]["diag"], target=tgt_1a,
                                auto_ok=(tgt_1a == "a" and fix_1a_cfg is not None))
    log(f"     [处方引擎·S1A] {act_1a}")
    if fix_1a_cfg is None:
        # 兜底按预期故障槽继续执行以便完整观测，但 prescriptions['S1A']['auto_ok'] 如实为 False
        fix_1a_cfg = dict(s1a_cfg, a=("ON", flip_val(s1a_cfg["a"][1])))
    s1a_fix = make_step("S1A_FIX", "场景一A", "修复复验", fix_1a_cfg,
                        "按诊断处方把 SA 重写为 ON（换值刺激、边不动），复验 Fall 翻 ON")
    steps_run.append(s1a_fix)
    res["S1A_FIX"] = exec_step(s1a_fix)

    # ── 场景一 B：SB 阻塞 → 诊断指认 SB → 按处方修 SB → 复验 Fall=ON（双向值切换 V1→V4）
    log("\n  ══ 场景一 B：单槽阻塞（SB=OFF）→ 诊断指认 → 处方重写修复 → 复验")
    s1b_cfg = dict(a=("ON", "V4"), b=("OFF", "V1"), c=("ON", "V1"))
    s1b_diag = make_step("S1B_DIAG", "场景一B", "诊断", s1b_cfg, "只写坏 SB，诊断应指认 SB阻塞")
    steps_run.append(s1b_diag)
    res["S1B_DIAG"] = exec_step(s1b_diag)

    act_1b, fix_1b_cfg, tgt_1b = apply_prescription(res["S1B_DIAG"]["diag"], s1b_cfg)
    prescriptions["S1B"] = dict(diag=res["S1B_DIAG"]["diag"], target=tgt_1b,
                                auto_ok=(tgt_1b == "b" and fix_1b_cfg is not None))
    log(f"     [处方引擎·S1B] {act_1b}")
    if fix_1b_cfg is None:
        fix_1b_cfg = dict(s1b_cfg, b=("ON", flip_val(s1b_cfg["b"][1])))
    s1b_fix = make_step("S1B_FIX", "场景一B", "修复复验", fix_1b_cfg,
                        "按诊断处方把 SB 重写为 ON（换值刺激 V1→V4、边不动），复验 Fall 翻 ON")
    steps_run.append(s1b_fix)
    res["S1B_FIX"] = exec_step(s1b_fix)

    # ── 场景二：双槽阻塞 → 报无单一解 → 只修一个（阴性对照）→ 再修第二个 → Fall 翻 ON
    log("\n  ══ 场景二：双槽阻塞（SA/SB=OFF）→ 无单一解 → 半修复阴性对照 → 全修复复验")
    s2_cfg = dict(a=("OFF", "V1"), b=("OFF", "V4"), c=("ON", "V1"))
    s2_diag = make_step("S2_DIAG", "场景二", "初诊", s2_cfg, "写坏两槽 SA/SB，诊断应报无单一解")
    steps_run.append(s2_diag)
    res["S2_DIAG"] = exec_step(s2_diag)

    act_2h, s2_half_cfg, tgt_2h = apply_prescription(res["S2_DIAG"]["diag"], s2_cfg,
                                                     manual_side="a")
    prescriptions["S2_HALF"] = dict(diag=res["S2_DIAG"]["diag"], target=tgt_2h,
                                    auto_ok=(res["S2_DIAG"]["diag"] == "无单一解"
                                             and s2_half_cfg is not None))
    log(f"     [处方引擎·S2半修] {act_2h}")
    if s2_half_cfg is None:
        s2_half_cfg = dict(s2_cfg, a=("ON", flip_val(s2_cfg["a"][1])))
    s2_half = make_step("S2_HALF", "场景二", "半修阴性对照", s2_half_cfg,
                        "只修 SA 为 ON、SB 仍 OFF：阴性对照 Fall 应仍 OFF 且诊断指认 SB阻塞")
    steps_run.append(s2_half)
    res["S2_HALF"] = exec_step(s2_half)

    act_2f, s2_full_cfg, tgt_2f = apply_prescription(res["S2_HALF"]["diag"], s2_half_cfg)
    prescriptions["S2_FULL"] = dict(diag=res["S2_HALF"]["diag"], target=tgt_2f,
                                    auto_ok=(tgt_2f == "b" and s2_full_cfg is not None))
    log(f"     [处方引擎·S2全修] {act_2f}")
    if s2_full_cfg is None:
        s2_full_cfg = dict(s2_half_cfg, b=("ON", flip_val(s2_half_cfg["b"][1])))
    s2_full = make_step("S2_FULL", "场景二", "全修复验", s2_full_cfg,
                        "按半修后诊断处方把 SB 也修成 ON，复验 Fall 翻 ON、诊断无阻塞")
    steps_run.append(s2_full)
    res["S2_FULL"] = exec_step(s2_full)

    # ── 场景三：三槽全 ON 基线，修复环节不动，Fall 本来就 ON
    log("\n  ══ 场景三：三槽全 ON 基线 → 诊断无阻塞 → 修复环节不动")
    s3_cfg = dict(a=("ON", "V1"), b=("ON", "V4"), c=("ON", "V1"))
    s3_base = make_step("S3_BASE", "场景三", "基线", s3_cfg,
                        "三槽全 ON 基线，Fall 应本来就 ON，修复环节不动")
    steps_run.append(s3_base)
    res["S3_BASE"] = exec_step(s3_base)

    act_3, fix_3_cfg, tgt_3 = apply_prescription(res["S3_BASE"]["diag"], s3_cfg)
    prescriptions["S3"] = dict(diag=res["S3_BASE"]["diag"], target=tgt_3,
                               auto_ok=(res["S3_BASE"]["diag"] == "无阻塞"
                                        and fix_3_cfg is None))
    log(f"     [处方引擎·S3] {act_3}")

    # ─────────────────────────────── [G] 判据
    hr("═")
    log("[G] 判据汇总")
    hr("═")
    md5_2 = md5_file(os.path.join(DFIX, "weights.npz"))

    c_diag, c_slot, persist = {}, {}, {}
    for st in steps_run:
        r = res[st["tag"]]
        fall_got = r["Fall"]["on"]
        f_got = (r["F1"]["on"], r["F2"]["on"], r["F3"]["on"])
        diag_got = r["diag"]
        ok_d = (fall_got == st["exp_fall"] and f_got == st["exp_f"]
                and diag_got == st["exp_diag"])
        c_diag[st["tag"]] = ok_d
        log(f"  判据·诊断复验 {st['tag']:<9s}({st['scene']}·{st['phase']}): "
            f"Fall={'ON ' if fall_got else 'OFF'} "
            f"F1/F2/F3={'/'.join('ON ' if x else 'OFF' for x in f_got)} "
            f"诊断={diag_got:<4s}（期望 {st['exp_diag']}）  {'✓' if ok_d else '✗'}")

        a_exp, b_exp, c_exp = st["a"][0] == "ON", st["b"][0] == "ON", st["c"][0] == "ON"
        s_got = (r["SA"]["on"], r["SB"]["on"], r["SC"]["on"])
        c_slot[st["tag"]] = (s_got == (a_exp, b_exp, c_exp))
        if not c_slot[st["tag"]]:
            log(f"                槽实测 SA/SB/SC={s_got} 期望={(a_exp, b_exp, c_exp)}  ✗")

        ok_p = True
        for side, nm in (("a", "SA"), ("b", "SB"), ("c", "SC")):
            exp_on = st[side][0] == "ON"
            want = STEPS - LATE_T if exp_on else 0
            if r[nm]["late"] != want:
                ok_p = False
        for nm, exp_on in (("F1", st["exp_f"][0]), ("F2", st["exp_f"][1]),
                           ("F3", st["exp_f"][2]), ("Fall", st["exp_fall"])):
            if exp_on:
                if not (r[nm]["late"] > 0 and r[nm]["h1"] > 0 and r[nm]["h2"] > 0):
                    ok_p = False
            else:
                if r[nm]["late"] != 0:
                    ok_p = False
        persist[st["tag"]] = ok_p
        log(f"  判据·持久性   {st['tag']:<9s}: 槽末窗 SA/SB/SC="
            f"{r['SA']['late']}/{r['SB']['late']}/{r['SC']['late']}  "
            f"F1/F2/F3/Fall={r['F1']['late']}/{r['F2']['late']}/{r['F3']['late']}/{r['Fall']['late']}  "
            f"Fall前后半={r['Fall']['h1']}/{r['Fall']['h2']}  {'✓' if ok_p else '✗'}")

    # 场景级闭环汇总
    scene1_ok = (c_diag["S1A_DIAG"] and c_diag["S1A_FIX"] and prescriptions["S1A"]["auto_ok"]
                 and c_diag["S1B_DIAG"] and c_diag["S1B_FIX"] and prescriptions["S1B"]["auto_ok"]
                 and not res["S1A_DIAG"]["Fall"]["on"] and res["S1A_FIX"]["Fall"]["on"]
                 and not res["S1B_DIAG"]["Fall"]["on"] and res["S1B_FIX"]["Fall"]["on"])
    log(f"  判据·场景一   单槽阻塞→诊断指认→处方修复→Fall翻ON（SA 与 SB 两组）  "
        f"{'✓' if scene1_ok else '✗'}")

    neg_ctrl_ok = (res["S2_DIAG"]["diag"] == "无单一解"
                   and not res["S2_DIAG"]["Fall"]["on"]
                   and not res["S2_HALF"]["Fall"]["on"]
                   and res["S2_HALF"]["diag"] == "SB阻塞"
                   and prescriptions["S2_HALF"]["auto_ok"])
    scene2_ok = (neg_ctrl_ok
                 and c_diag["S2_DIAG"] and c_diag["S2_HALF"] and c_diag["S2_FULL"]
                 and res["S2_FULL"]["Fall"]["on"] and res["S2_FULL"]["diag"] == "无阻塞"
                 and prescriptions["S2_FULL"]["auto_ok"])
    log(f"  判据·阴性对照 双槽 OFF 只修一槽(SA)：Fall 仍 OFF 且诊断收敛指认「SB阻塞」  "
        f"{'✓' if neg_ctrl_ok else '✗'}")
    log(f"  判据·场景二   双槽无单一解→半修阴性对照→补修第二槽(SB) Fall 翻 ON  "
        f"{'✓' if scene2_ok else '✗'}")

    scene3_ok = (c_diag["S3_BASE"] and res["S3_BASE"]["Fall"]["on"]
                 and res["S3_BASE"]["diag"] == "无阻塞" and prescriptions["S3"]["auto_ok"])
    log(f"  判据·场景三   三槽全 ON 基线：Fall 本来就 ON、修复环节不动  "
        f"{'✓' if scene3_ok else '✗'}")

    freeze_ok = (md5_1 == md5_2)
    rebind = (scene1_ok and scene2_ok and freeze_ok)
    log(f"  判据·重绑定   同一冻结 weights.npz 仅换刺激完成 SA/SB 修复翻转与半修收敛  "
        f"{'✓' if rebind else '✗'}")
    log(f"  判据·冻结     md5_1 = {md5_1}")
    log(f"                md5_2 = {md5_2}  "
        f"{'✓ 一致（权重未被任何运行或修复改动）' if freeze_ok else '✗ 不一致'}")

    zero_ok2 = (zero_ok and core_zero and len(extra) == 12 and not pool2chain)
    log(f"  判据·零边     {len(NEED)} 池节点 vs E/I 双向无原生边 + 槽/诊断层零边  "
        f"{'✓' if zero_ok2 else '✗'}")
    log(f"  判据·nnz      {nnz_ok}（BASE + {P90_ADD} + {P91_ADD} + {P92_ADD} + {OUR_ADD} = {nnz_exp:,}）")

    run_tags = ["BLANK"] + [st["tag"] for st in steps_run]
    resid_ok = all(res[t]["resid"] == 0 for t in run_tags)
    log("  判据·残余     "
        + "  ".join(f"{t}={res[t]['resid']}" for t in run_tags)
        + f"  {'✓ 全部 0' if resid_ok else '✗'}")

    old_ok = all(res[t]["old"] == 0 for t in run_tags)
    log("  判据·旧惰性   "
        + "  ".join(f"{t}={res[t]['p90']}/{res[t]['p91']}/{res[t]['p92']}" for t in run_tags)
        + f"  {'✓ 旧 P90/P91/P92 fabric 全程 0' if old_ok else '✗ 被意外激活'}")

    log(f"  判据·空白     全脑 {r_blank['total']}、槽/诊断层放电 "
        + "/".join(str(res["BLANK"][nm]["cnt"]) for nm in SLOTS + DIAGS)
        + f"  {'✓' if blank_ok else '✗'}")

    ok_all = (all(c_diag.values()) and all(c_slot.values()) and all(persist.values())
              and scene1_ok and neg_ctrl_ok and scene2_ok and scene3_ok
              and rebind and freeze_ok and zero_ok2 and nnz_ok and resid_ok
              and blank_ok and old_ok)

    # ─────────────────────────────── [H] 失败分层定位（不调参）
    hr("═")
    log("[H] 失败分层定位（槽层 → F1/F2/F3 层 → Fall 层 → 处方闭环；只诊断，不调参）")
    hr("═")
    failed = [st for st in steps_run if not (c_diag[st["tag"]] and c_slot[st["tag"]])]
    if not failed:
        log("    三类场景全部步骤均符合期望，无需分层定位。")
    for st in failed:
        r = res[st["tag"]]
        log(f"    {st['tag']}（期望 Fall={'ON' if st['exp_fall'] else 'OFF'} 诊断={st['exp_diag']}，"
            f"实测 Fall={'ON' if r['Fall']['on'] else 'OFF'} 诊断={r['diag']}）：")
        slot_bad = []
        for side, nm in (("a", "SA"), ("b", "SB"), ("c", "SC")):
            exp_on = st[side][0] == "ON"
            if r[nm]["on"] != exp_on:
                slot_bad.append(nm)
                mode, v = st[side]
                g = gate_name(side.upper(), mode, v)
                log(f"      ① 槽层 {nm} 错误：期望 {'ON' if exp_on else 'OFF'}，实测 "
                    f"{'ON' if r[nm]['on'] else 'OFF'}（首放 {r[nm]['first']} 末窗 {r[nm]['late']} "
                    f"末电位 {r[nm]['v_end']:.6f}）；门 {g} 首放 {r[g]['first']} 总 {r[g]['cnt']}")
        if slot_bad:
            log(f"      ⇒ 定位到 ① 槽层（{'/'.join(slot_bad)}）。")
            continue
        f_bad = []
        for nm, exp_on in zip(("F1", "F2", "F3"), st["exp_f"]):
            if r[nm]["on"] != exp_on:
                f_bad.append(nm)
                log(f"      ② 第一级 {nm} 错误：期望 {'ON' if exp_on else 'OFF'}，实测 "
                    f"{'ON' if r[nm]['on'] else 'OFF'}（首放 {r[nm]['first']} 末窗 {r[nm]['late']} "
                    f"末电位 {r[nm]['v_end']:.6f}）")
        if f_bad:
            log(f"      ⇒ 定位到 ② F1/F2/F3 层（{'/'.join(f_bad)}）。")
            continue
        if r["Fall"]["on"] != st["exp_fall"]:
            log(f"      ③ 第二级 Fall 错误：F3={'ON' if r['F3']['on'] else 'OFF'} "
                f"SC={'ON' if r['SC']['on'] else 'OFF'}，但 Fall={'ON' if r['Fall']['on'] else 'OFF'} "
                f"（首放 {r['Fall']['first']} 末窗 {r['Fall']['late']} 末电位 {r['Fall']['v_end']:.6f}）")

    # ─────────────────────────────── [I] 结论
    hr("═")
    log("[I] 结论")
    hr("═")
    if ok_all:
        log("  ⇒ 成：冻结权重下的诊断→修复闭环达成 —— 诊断输出即为可执行处方，不改任何边：")
        log("    场景一（SA/SB 单槽阻塞）：诊断准确指认阻塞槽，仅换写入刺激后 Fall 翻 ON、诊断变「无阻塞」；")
        log("    场景二（双槽阻塞与阴性对照）：初诊报「无单一解」；只修一槽 Fall 仍 OFF 且诊断收敛指认余槽；")
        log("      按新处方补修第二槽后 Fall 翻 ON、诊断变「无阻塞」；")
        log("    场景三（全 ON 基线）：Fall 本来就 ON，修复环节无需介入；")
        log(f"    md5 全程冻结一致（{md5_1[:16]}…）；重绑定、零边、nnz={nnz_exp:,}、残余 0、空白 0、")
        log("    旧 P90/P91/P92 fabric 惰性 0 全部通过。")
    else:
        log("  ⇒ 未全过，按 [H] 分层定位如实报告；不调参、不凑成功。")
    log(f"\n日志：{LOG_PATH}  数据：{DFIX}")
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
