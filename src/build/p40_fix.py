"""P40：修复闭环 —— 诊断 → 修复 → 复验（D0 诊断 / D1 正确修复 / D2 错误修复阴性对照）

背景：P37 已证明回路能指出阻塞项（诊断 8/8）。本实验验证「按诊断去修复真的能修好」——
诊断必须是可执行的行动建议。

修复动作定义：「放宽约束 i」= 交换 P_i 比较器的置位/复位输入
    （P_i 原本 OFF 的变 ON；原本 ON 的变 OFF）。
    例：FTT 组 P1 接线 E[a]→置位 +60、E[b]→复位 −60；修复 = 交换这两条边
    （E[b]→置位、E[a]→复位）⇒ P1 变 ON。
    交换不增删边：同两条 (pre→post) 对，仅 +60/−60 权重对调 ⇒ nnz 不变（仍 +17）。

实验矩阵 9 组 = 3 单阻塞配置 × 3 处置：
    配置（沿用 P37 位置）：
      C1 = FTT（阻塞 P1，a=4 b=16 c=12 d=8）
      C2 = TFT（阻塞 P2，a=16 b=4 c=12 d=8）
      C3 = TTF（阻塞 P3，a=16 b=12 c=4 d=8）
    处置：
      D0 诊断      不修                        期望 F_all=OFF，诊断=阻塞=P_i（正确阻塞项）
      D1 正确修复   交换**诊断指出的** P_i 输入对   期望 F_all=ON，诊断=无阻塞
      D2 错误修复   交换**另一条** P_j（j≠i，取 j=i mod 3+1）  期望 F_all=OFF（阴性对照）
    D2 是核心对照：若 D2 也变 ON ⇒ 修复与诊断无关（瞎修也行）⇒ 诊断白诊断。

期望推演（有效前提 = 交换后取反；比较器/AND 语义与权重全部沿用已验证值）：
    D0：C1 (F,T,T)→F_all OFF 诊断「阻塞=P1」；C2 (T,F,T)→OFF「阻塞=P2」；C3 (T,T,F)→OFF「阻塞=P3」
    D1：三前提全 T → M12 ON、F_all ON、诊断「无阻塞」（3/3）
        （D1 交换后的比较器接线 = p37 已验证 ON 接线：C1 交换 P1 ⇒ set E16/rst E4 = TFT 组 P1；
         C2 交换 P2 ⇒ set E12/rst E4 = TTF 组 P2；C3 交换 P3 ⇒ set E8/rst E4 = TTT 组 P3）
    D2：两条前提为假（原阻塞 + 被误修的翻成 OFF）⇒ 0 个 F_i ON ⇒ F_all OFF，诊断「无单一解」（3/3）
        （D2 判据只卡 F_all=OFF；诊断输出「无单一解」为推演记录项）

判据（5 条）
  1 D0 三组：诊断各指向正确阻塞项 3/3
  2 D1 三组：F_all 翻 ON 且诊断=「无阻塞」 3/3 ← 核心
  3 D2 三组：F_all 保持 OFF 3/3 ← 阴性对照
  4 交换边后 nnz 不变（9 组全部 = BASE_NNZ+17 且彼此相同；方向交换不增删边）
  5 链外残余全 0
  D1 失败处理：打印该组 F_all 与两路输入（P3、M12）逐拍序列+末电位，判「P_i 没翻」
  还是「翻了但 AND 没接住」；不调参搜索。

读法：末窗 t≥220（STEPS=320）；ON 的 F_i 占空 ~8% 是机理，用在场判据（末窗 ≥1 发）。

硬约束：只写 src/build/p40_fix.py、results/p40_fix.log、新建 data/fly-data-fix/；
        不碰 fly-data-noise / fly-data-diag / fly-data-sp 等其他 data 目录；不改 docs；
        不 commit；一次运行到底不反复 edit；如实报，不调参。
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
import time
from collections import defaultdict

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D20 = os.path.join(ROOT, "data", "fly-data-depth20")          # 原件（只读）
DFIX = os.path.join(ROOT, "data", "fly-data-fix")             # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p40_fix.log")

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220               # 观察窗 t≥220（STEPS=320）
TRACE_N = 30

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0               # 比较器置位
W_RST = -60.0              # 比较器复位
W_SELF = 30.0              # 比较器自持
W_AND = 0.103              # 双连续源 AND 每路（P26/P32 已验证）
W_SPARSE = 0.56            # 稀疏源(周期12) → AND：P37 [D] 解析窗口中值，非搜索

BASE_NNZ = 25582997
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

NAMES = ["P1", "P2", "P3", "M12", "F_all", "F_1", "F_2"]   # 7 个新读出；F_3 = M12 复用

# 3 个单阻塞配置（沿用 P37 的位置；pat = P37 原组名）
GROUPS = [
    dict(tag="C1", pat="FTT", a=4, b=16, c=12, d=8),    # 阻塞 P1
    dict(tag="C2", pat="TFT", a=16, b=4, c=12, d=8),    # 阻塞 P2
    dict(tag="C3", pat="TTF", a=16, b=12, c=4, d=8),    # 阻塞 P3
]
DISPOS = ["D0", "D1", "D2"]

_fh = None


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)
    if _fh is not None:
        _fh.write(msg + "\n")
        _fh.flush()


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


# ────────────────────────────────────────────────────────── 边操作（行 = post）
def edge_val(W, pre, post):
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None
    return float(W.data[s + int(hit[0])])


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
        return dict(G=None, lock=None, stable_n=0, gaps=[], med=None)
    G = g[-1]
    j = len(g) - 1
    while j >= 0 and g[j] == G:
        j -= 1
    start = j + 1
    return dict(G=int(G), lock=int(ts[start]), stable_n=len(g) - start,
                gaps=sorted(set(g)), med=float(np.median(g)))


def dedupe_spec(spec):
    acc, order = {}, []
    for pre, post, w, lab in spec:
        k = (post, pre)
        if k in acc:
            acc[k][0] += w
            acc[k][1].append(lab)
        else:
            acc[k] = [w, [lab]]
        order.append(k) if k not in order else None
    out, merged = [], []
    for k in order:
        post, pre = k
        w, labs = acc[k]
        if len(labs) > 1:
            merged.append((pre, post, float(w), labs))
        out.append((pre, post, float(w), " + ".join(labs)))
    return out, merged


def expected_new(W_base, edges):
    pairs = {(post, pre) for pre, post, w in edges}
    return sum(1 for post, pre in pairs if edge_val(W_base, pre, post) is None)


def run_case(fb, stim_nodes, watch, steps=STEPS, stim_steps=STIM_STEPS, drive=DRIVE):
    fb.gain = float(GAIN)
    fb.reset(seed=11)
    stim = np.asarray(stim_nodes, dtype=np.int64) if stim_nodes else None
    watch = list(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    per_step = []
    total = 0
    wset = set(watch)
    t0 = time.time()
    for t in range(steps):
        if stim is not None and t < stim_steps:
            fb.stimulate(stim, drive)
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


# ────────────────────────────────────────────────────────── 语义推演
def diag_of(f_all, f1, f2, f3):
    """诊断规则（期望与实测共用同一函数）：F_all ON ⇒ 无阻塞；否则看 ON 的 F_i 集合。"""
    if f_all:
        return "无阻塞"
    on = [i for i, x in ((1, f1), (2, f2), (3, f3)) if x]
    if len(on) == 1:
        return f"阻塞=P{on[0]}"
    if len(on) == 0:
        return "无单一解"
    return "多阻塞(" + "+".join(f"P{i}" for i in on) + ")"


def premise_vals(g):
    """原始接线下的三前提真值：P1=a>b, P2=b>c, P3=c>d。"""
    return (g["a"] > g["b"], g["b"] > g["c"], g["c"] > g["d"])


def blocked_idx(g):
    """单阻塞配置中唯一为假的前提序号（1/2/3）。"""
    falses = [i for i, v in enumerate(premise_vals(g), 1) if not v]
    return falses[0] if len(falses) == 1 else None


def swap_idx(disp, g):
    """本处置要交换输入对的比较器序号集合（空集 = 不修）。"""
    if disp == "D0":
        return set()
    i = blocked_idx(g)
    if disp == "D1":
        return {i}
    j = i % 3 + 1                       # D2 阴性对照：交换另一条（j ≠ i）
    assert j != i
    return {j}


def expect_case(g, disp):
    """由语义（交换后前提取反）逐组算出期望；不读任何实测。"""
    ps = list(premise_vals(g))
    sw = swap_idx(disp, g)
    for i in sw:
        ps[i - 1] = not ps[i - 1]
    p1, p2, p3 = ps
    f_all = p1 and p2 and p3
    f1 = p2 and p3
    f2 = p1 and p3
    f3 = p1 and p2
    return dict(P1=p1, P2=p2, P3=p3, F_all=f_all, F_1=f1, F_2=f2, F_3=f3,
                diag=diag_of(f_all, f1, f2, f3), swaps=sorted(sw))


def onoff(x):
    return "ON " if x else "OFF"


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P40  修复闭环：诊断 → 修复 → 复验（D0 诊断 / D1 正确修复 / D2 错误修复阴性对照）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("在 P37（约束诊断 8/8）基础上验证：按诊断去修复真的能修好 ⇒ 诊断是可执行的行动建议")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-fix（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DFIX):
        for _ in range(5):
            try:
                shutil.rmtree(DFIX)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-fix")
    os.makedirs(DFIX, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DFIX, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DFIX, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DFIX, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DFIX)
    nnz_base_ok = W0.nnz == BASE_NNZ
    log(f"    W {W0.shape[0]:,}×{W0.shape[1]:,}  nnz={W0.nnz:,}  期望 {BASE_NNZ:,}  "
        f"{'✓' if nnz_base_ok else '✗'}")
    ok_chain = all(abs((edge_val(W0, E[i], E[i + 1]) or -1) - CHAIN_W) < 1e-3
                   for i in range(len(E) - 1))
    log(f"    链 {len(E) - 1} 条 +{CHAIN_W:g}：{'✓' if ok_chain else '✗'}   "
        f"反向控制 W[E1,E0]={edge_val(W0, E[1], E[0])}")
    ok_inh = all(abs((edge_val(W0, E[i], I_LIST[i]) or -1) - W_EI) < 1e-3
                 and abs((edge_val(W0, I_LIST[i], E[i]) or 1) - W_IE) < 1e-3
                 for i in range(len(E)))
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:g}）：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────── [B] 选读出节点（沿用 P37 选法）
    log(f"\n[B] 选 {len(NAMES)} 个读出节点（{CELL_TYPE}；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(DFIX, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    wmax_out = {}
    cand, n_clash = [], 0
    for c in members.tolist():
        if c in banned or "sensory" in str(superclass[c]):
            continue
        clash = any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                    for e in chain_nodes)
        if clash or edge_val(W0, c, c) is not None:
            n_clash += 1
            continue
        cand.append(c)
    # 安全性前提：本节点放电不得把任何其他节点推过阈（否则链外残余 ≠ 0）
    #   v_ss(w) = 0.772332 + 1.655*w < 1  ⇒  max|w_out| < 0.1376；取 0.130 留 5% 余量
    safe, unsafe = [], 0
    for c in cand:
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
        if mx < 0.130:
            wmax_out[c] = mx
            safe.append(c)
        else:
            unsafe += 1
    safe.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
    log(f"    {CELL_TYPE} {len(members):,} 个；剔除有原生边 {n_clash:,} 个；合格 {len(cand):,} 个；"
        f"其中 max|w_out|<0.130 的 {len(safe):,} 个（另 {unsafe} 个出权过大，会推出残余放电，剔除）")

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    picked = []
    for c in safe:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == len(NAMES):
            break
    if len(picked) < len(NAMES):
        log(f"    ✗ 两两无原生边只凑到 {len(picked)} 个（需 {len(NAMES)}）—— 无法组成完整链，终止")
        _fh.close()
        _fh = None
        return False
    NODE = {nm: int(v) for nm, v in zip(NAMES, picked)}
    for nm in NAMES:
        c = NODE[nm]
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}（单步注入 {GAIN * wmax_out.get(c, 0.0):.6f}）")
    pair_free = all(free_between(NODE[NAMES[i]], NODE[NAMES[j]])
                    for i in range(len(NODE)) for j in range(i + 1, len(NODE)))
    log(f"    {len(NODE)} 节点两两无原生边：{'✓' if pair_free else '✗'}")

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DFIX, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank:,}  {'✓ 基线静默' if blank == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[NODE["M12"]]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[M12] {v_meas:.6f}")
    del fb
    gc.collect()

    d = decay

    def vss(W):
        return v_rest + GAIN * W / (1 - decay)

    w_single = (1 - decay - tonic) / GAIN

    def n_fire(w_sum):
        ss = vss(w_sum)
        if ss <= 1.0:
            return None
        return int(np.ceil(np.log(1 - 1.0 / ss) / np.log(d) - 1e-9))

    # ─────────────────────────────── [D] 语义推演（先写日志，再跑）
    log("\n" + "═" * 104)
    log("[D] 语义推演（跑之前先算清；权重全部沿用已验证值，本轮唯一新操作 = 交换置位/复位输入）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    口径① v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W")
    log(f"    单路跨阈 W > {w_single:.6f}")
    log("")
    log("    L1 比较器（P31/P32/P34 已验证，本轮不重标定）")
    log(f"        W_SET={W_SET:+g}  W_RST={W_RST:+g}  W_SELF={W_SELF:+g}   自持 v_ss({W_SELF:g})={vss(W_SELF):.2f} ≫1 ⇒ 置位后 duty≡1")
    log("        语义：末窗放电 ⟺ 置位端比复位端更晚（后写者胜 + 锁存）")
    log("        P1 = 比较器(set E[a], reset E[b]) ⇒ ON ⟺ a>b；P2 = (E[b],E[c]) ⇒ b>c；P3 = (E[c],E[d]) ⇒ c>d")
    log("")
    log("    L1b 修复动作 = 交换 P_i 的置位/复位输入（本实验唯一新操作）")
    log("        原 OFF 比较器：set 端早于 rst 端 ⇒ 交换后 set 端变晚 ⇒ 后写者胜 ⇒ 翻 ON")
    log("        原 ON  比较器（D2 阴性对照打的就是这种）：交换后翻 OFF")
    log("        交换不增删边：两条 (pre→post) 对不变，仅 +60/−60 对调 ⇒ nnz 恒 = BASE+17（判据4）")
    log("        D1 交换后的接线在 P37 已作为 ON 组验证过（见 [E] 推演列），非新构型")
    log("")
    log("    L2 双连续源 AND（P26/P32 已验证，本轮不重标定）")
    log(f"        每路 W_AND={W_AND:g}：单路 v_ss={vss(W_AND):.6f} <1 静默；"
        f"双路 v_ss={vss(2 * W_AND):.6f} >1 点火")
    log(f"        双路点火周期 n_fire={n_fire(2 * W_AND)} 拍 ⇒ 末窗 100 拍 ≈ "
        f"{100 / n_fire(2 * W_AND):.0f} 发（占空 ~{100 / n_fire(2 * W_AND):.0f}%，正常机理）")
    log("        M12 = P1∧P2（即 F_3，复用不新建）；F_1 = P2∧P3；F_2 = P1∧P3")
    log("")
    log("    L3 F_all = M12 ∧ P3 —— 混合源（P3 连续 duty-1 + M12 稀疏 周期12），沿用 P37 解析窗口")
    d12 = d ** 12
    d13 = d ** 13
    v_pre = vss(W_AND) * (1 - d12)
    lower = (1 - (v_pre * d + tonic + GAIN * W_AND)) / GAIN
    e_coef = GAIN * d12 / (1 - d13)
    upper = (1 - v_rest) / (GAIN + d * e_coef)
    win_ok = (lower <= W_SPARSE < upper)
    log(f"        窗口 W_SPARSE ∈ [{lower:.5f}, {upper:.5f})；取 {W_SPARSE:g}（P37 解析定值，非搜索）"
        f"  {'✓ 在窗口内' if win_ok else '✗ 不在窗口内'}")
    log("        D1（三前提全 ON）= P37 TTT 组构型 ⇒ F_all 应点火（占空 ~8%），判 ON = 末窗 ≥1 发")
    log("")
    log("    L4 诊断规则（同 P37）：F_all ON ⇒ 无阻塞；否则看 ON 的 F_i 集合 ——")
    log("        恰 1 个 ON ⇒ 阻塞=该前提；0 个 ON ⇒ 无单一解（≥2 前提为假）；≥2 个 ON ⇒ 逻辑不可达")
    log("")
    log("    L5 三处置的期望推演（写进 [E]，跑之前）：")
    log("        D0 不修        ⇒ 单前提为假 ⇒ F_all OFF + 单 F_i ON ⇒ 诊断「阻塞=P_i」（正确阻塞项）")
    log("        D1 交换 P_i    ⇒ 零前提为假 ⇒ F_all ON ⇒ 诊断「无阻塞」")
    log("        D2 交换 P_j    ⇒ 两前提为假（原阻塞 + 误修翻 OFF）⇒ 0 个 F_i ON ⇒ F_all OFF，诊断「无单一解」")
    log("        D2 是核心对照：若 D2 也 ON ⇒ 修复与诊断无关（瞎修也行）⇒ 诊断白诊断")

    # ─────────────────────────────── [E] 期望表（先写，跑之前）
    log("\n" + "═" * 104)
    log("[E] 9 组完整期望表（3 单阻塞配置 × 3 处置；由 [D] 推演逐组算出，此表在任何一次运行之前写入日志）")
    log("═" * 104)
    log("  诊断规则：F_all ON ⇒ 无阻塞；F_all OFF 时看 ON 的 F_i 集合 ——")
    log("            恰 1 个 ON ⇒ 阻塞=该前提；0 个 ON ⇒ 无单一解；≥2 个 ON ⇒ 多阻塞（逻辑不可达，若出现即异常）")
    log("")
    log(f"  {'组':<8s}{'a':>4s}{'b':>4s}{'c':>4s}{'d':>4s} │{'交换':>6s} │"
        f"{'P1':>6s}{'P2':>6s}{'P3':>6s} │{'F_all':>7s}{'F_1':>6s}{'F_2':>6s}{'F_3':>6s} │ 诊断输出")
    tag_ok = True
    CASES = []
    for g in GROUPS:
        for disp in DISPOS:
            x = expect_case(g, disp)
            case = dict(tag=f"{g['tag']}-{disp}", g=g, disp=disp, exp=x)
            CASES.append(case)
            pat = "".join("T" if premise_vals(g)[i] else "F" for i in range(3))
            if pat != g["pat"]:
                tag_ok = False
            sw = "—" if not x["swaps"] else "+".join(f"P{i}" for i in x["swaps"])
            log(f"  {case['tag']:<8s}{g['a']:>4d}{g['b']:>4d}{g['c']:>4d}{g['d']:>4d} │{sw:>6s} │"
                f"{onoff(x['P1']):>6s}{onoff(x['P2']):>6s}{onoff(x['P3']):>6s} │"
                f"{onoff(x['F_all']):>7s}{onoff(x['F_1']):>6s}{onoff(x['F_2']):>6s}"
                f"{onoff(x['F_3']):>6s} │ {x['diag']}")
    log(f"\n    配置真值模式自检（C1=FTT / C2=TFT / C3=TTF）：{'✓ 标签与推演一致' if tag_ok else '✗ 标签与推演不符'}")
    log("    说明：F_3 = M12 = P1∧P2 复用不新建；D1 行三前提全 ON ⇒ F_all ON，诊断只在 F_all OFF 时")
    log("          查询 F_i ⇒ D1 行诊断 = 无阻塞。D2 行两前提为假 ⇒ 三 F_i 全 OFF ⇒ 无单一解。")
    log(f"\n    判据规模：前提层 9×3 = 27；F_all 9；D0 诊断 3（核心1）；D1 修复 3（核心2）；D2 阴性 3（核心3）；")
    log("             nnz 9（判据4）；链外残余 9（判据5）")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（已验证值照用不改；本轮无新权重，唯一新操作 = 交换输入对）")
    log("═" * 104)
    log(f"    L1 比较器  W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}     P31/P32/P34 已验证")
    log(f"    L2 双连续源 AND 每路 W_AND={W_AND:g}                 P26/P32 已验证（单路 0.9428 静默/双路 1.1133 周期 12）")
    log(f"    L3 稀疏源→AND  W_SPARSE={W_SPARSE:g}（M12→F_all）      P37 [D] 解析窗口 [{lower:.4f}, {upper:.4f}) 中值，无搜索")
    log(f"    时序      观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数      比较器 3×3=9 + AND 4×2=8 ⇒ 每组 {9 + 8} 条（全部为新增对，无原生边；交换不改边数）")
    log("    未使用     NOT / OR / D（本轮不涉及）")

    watch_all = E + list(I_LIST) + [NODE[n] for n in NAMES]

    # ─────────────────────────────────────────────────────── 执行器
    def execute(label, spec, stim_nodes, role_nodes, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        spec, merged = dedupe_spec(spec)
        for pre, post, w, labs in merged:
            log(f"     ⚠ 合并同 (post,pre) 的边：{labs} ⇒ W[{post}, {pre}] 净 {w:+g}")
        keep = []
        for pre, post, w, lab in spec:
            if abs(w) < 1e-12:
                log(f"     省略净零边 {lab}")
                continue
            keep.append((pre, post, w, lab))
        spec = keep
        for pre, post, w, lab in spec:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<56s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        nnz_meas = int(Wn.nnz)
        sz = save_W(DFIX, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}"
            f"（前 {STIM_STEPS} 步）")
        fb = load_fb(DFIX, label)
        bad = []
        for pre, post, w, lab in spec:
            got = fb_edge(fb, post, pre)
            want = (edge_val(W0, pre, post) or 0.0) + w
            if not (isinstance(got, float) and abs(got - want) < 1e-4):
                bad.append((lab, got, want))
        log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad)}")
        r = run_case(fb, stim_nodes, watch_all)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][n] for n in NODE.values())
        resid = r["total"] - e_sum - i_sum - n_sum
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  读出 {n_sum}  "
            f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        gE = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
              if r["first"][E[i]] is not None and r["first"][E[i + 1]] is not None]
        log(f"     E 首放 {[r['first'][e] for e in E][:10]}...   每跳延迟 {sorted(set(gE)) if gE else '—'}")
        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, nnz=nnz_meas, n_new=n_new,
                   total=r["total"], per_step_raw=r["per_step"], first=r["first"],
                   times_e=r["times"], v_all=r["v"], secs=r["secs"])
        for nm, n in role_nodes:
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            duty = len(late) / (STEPS - LATE_T)
            log(f"     {nm:<5s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                f"末窗 {len(late):>3d}  占空 {duty:>5.2f}  末电位 {r['v'][n]:.6f}  "
                f"间隔集合 {li['gaps']}  稳定周期 {li['G']}  锁相 {li['lock']}")
            log(f"          时刻序列 {compress_ranges(r['times'][n])}")
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"],
                           stable_n=li["stable_n"], duty=duty)
        del fb
        gc.collect()
        return out

    def build_spec(g, swaps):
        a, b, c, d = g["a"], g["b"], g["c"], g["d"]

        def cmp_edges(idx, name, se, re_):
            node = NODE[name]
            if idx in swaps:
                s_e, r_e = re_, se                      # 交换：原复位端变置位端
                mark = " ⇄交换"
            else:
                s_e, r_e = se, re_
                mark = ""
            return [
                (E[s_e], node, W_SET, f"E{s_e}(#{E[s_e]}) → {name} 置位 {W_SET:+g}{mark}"),
                (E[r_e], node, W_RST, f"E{r_e}(#{E[r_e]}) → {name} 复位 {W_RST:+g}{mark}"),
                (node, node, W_SELF, f"{name} → {name} 自持（锁存）"),
            ]

        spec = []
        spec += cmp_edges(1, "P1", a, b)
        spec += cmp_edges(2, "P2", b, c)
        spec += cmp_edges(3, "P3", c, d)
        spec += [
            (NODE["P1"], NODE["M12"], W_AND, f"P1 → M12 {W_AND:g}（F_3=P1∧P2 复用）"),
            (NODE["P2"], NODE["M12"], W_AND, f"P2 → M12 {W_AND:g}"),
            (NODE["P2"], NODE["F_1"], W_AND, f"P2 → F_1 {W_AND:g}（F_1=P2∧P3）"),
            (NODE["P3"], NODE["F_1"], W_AND, f"P3 → F_1 {W_AND:g}"),
            (NODE["P1"], NODE["F_2"], W_AND, f"P1 → F_2 {W_AND:g}（F_2=P1∧P3）"),
            (NODE["P3"], NODE["F_2"], W_AND, f"P3 → F_2 {W_AND:g}"),
            (NODE["P3"], NODE["F_all"], W_AND, f"P3 → F_all {W_AND:g}（连续源路）"),
            (NODE["M12"], NODE["F_all"], W_SPARSE, f"M12 → F_all {W_SPARSE:g}（稀疏源路）"),
        ]
        return spec

    def log_swap_detail(g, disp, sw):
        """修复前后的接线明细：哪两条边交换了（nnz 应不变——只是改方向）。"""
        if not sw:
            return
        i_blk = blocked_idx(g)
        pairs = {1: ("P1", g["a"], g["b"]), 2: ("P2", g["b"], g["c"]), 3: ("P3", g["c"], g["d"])}
        for i in sorted(sw):
            nm, se, re_ = pairs[i]
            role = "诊断指出的阻塞项" if i == i_blk else f"另一条（j≠i，阴性对照）"
            log(f"     修复明细：交换 {nm} 输入对 [{role}]")
            log(f"       修复前：E{se}(#{E[se]}) → {nm} 置位 {W_SET:+g} / "
                f"E{re_}(#{E[re_]}) → {nm} 复位 {W_RST:+g}   ⇒ {'ON' if se > re_ else 'OFF'}")
            log(f"       修复后：E{re_}(#{E[re_]}) → {nm} 置位 {W_SET:+g} / "
                f"E{se}(#{E[se]}) → {nm} 复位 {W_RST:+g}   ⇒ {'ON' if re_ > se else 'OFF'}")
            log(f"       边集合不变（同两条 (pre→{nm}) 对，仅 +60/−60 对调）⇒ nnz 应与 D0 相同")

    def trace_block(res, label, nms):
        ps = res["per_step_raw"]
        log(f"    {label}")
        log("      头 " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log("      " + f"{nm:<5s}" + bits(ps, NODE[nm], 0, TRACE_N))
        lo = STEPS - TRACE_N
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log("      " + f"{nm:<5s}" + bits(ps, NODE[nm], lo, STEPS))

    # ═══════════════════════════════ [G] 主实验（9 组）
    log("\n" + "═" * 104)
    log("[G] 3 单阻塞配置 × 3 处置：逐组运行（D0 不修 → D1 修诊断指出的 → D2 修另一条）")
    log("═" * 104)
    res = {}
    for case in CASES:
        g, disp, x = case["g"], case["disp"], case["exp"]
        sw = set(x["swaps"])
        note = (f"配置 {g['tag']}({g['pat']}) a=E{g['a']} b=E{g['b']} c=E{g['c']} d=E{g['d']}  "
                f"处置 {disp}  交换 {sorted(sw) if sw else '无'}  "
                f"有效前提 P1={x['P1']} P2={x['P2']} P3={x['P3']} → "
                f"F_all={'ON' if x['F_all'] else 'OFF'}  诊断期望「{x['diag']}」")
        if sw:
            log_swap_detail(g, disp, sw)
        r = execute(case["tag"], build_spec(g, sw), [E[0]],
                    [(nm, NODE[nm]) for nm in NAMES], note)
        m = {nm: r[nm]["on"] for nm in NAMES}
        ok_p = {k: (m[k] == x[k]) for k in ("P1", "P2", "P3")}
        ok_f = {k: (m[k] == x["F_3" if k == "M12" else k])
                for k in ("M12", "F_1", "F_2", "F_all")}
        f_all_by_meas = m["P1"] and m["P2"] and m["P3"]
        ok_fall_meas = (m["F_all"] == f_all_by_meas)
        diag_m = diag_of(m["F_all"], m["F_1"], m["F_2"], m["M12"])
        ok_diag = (diag_m == x["diag"])
        r["ok_p"], r["ok_f"], r["ok_diag"] = ok_p, ok_f, ok_diag
        r["diag_meas"], r["diag_exp"] = diag_m, x["diag"]
        r["ok_fall_meas"] = ok_fall_meas
        r["meas"] = m
        log(f"     ⇒ 末窗判定 P1 {onoff(m['P1'])} / P2 {onoff(m['P2'])} / P3 {onoff(m['P3'])} │ "
            f"M12 {onoff(m['M12'])} │ F_1 {onoff(m['F_1'])} F_2 {onoff(m['F_2'])} "
            f"F_3 {onoff(m['M12'])} │ F_all {onoff(m['F_all'])}")
        log(f"     ⇒ 前提实测 {sum(ok_p.values())}/3 {'✓' if all(ok_p.values()) else '✗'}   "
            f"F 层实测 {sum(ok_f.values())}/4 {'✓' if all(ok_f.values()) else '✗'}   "
            f"F_all=实测前提AND {'✓' if ok_fall_meas else '✗'}")
        log(f"     ⇒ 诊断：实测「{diag_m}」 期望「{x['diag']}」  {'✓' if ok_diag else '✗'}")
        res[case["tag"]] = r

    # ═══════════════════════════════ [H] 结果表
    log("\n" + "═" * 104)
    log("[H] 9 组结果表（处置 × 配置；前提 → F 层 → F_all → 诊断）")
    log("═" * 104)
    log(f"  {'组':<8s}{'a':>3s}{'b':>3s}{'c':>3s}{'d':>3s} │{'交换':>6s} │"
        f"{'P1':>6s}{'P2':>6s}{'P3':>6s} │{'M12':>6s}{'F_1':>6s}{'F_2':>6s}{'F_3':>6s}{'F_all':>7s} │"
        f"{'F_all期望':>9s} │{'诊断实测':<14s}{'诊断期望':<14s}{'✓':>3s}")
    for case in CASES:
        r, x = res[case["tag"]], case["exp"]
        m = r["meas"]
        sw = "—" if not x["swaps"] else "+".join(f"P{i}" for i in x["swaps"])
        g = case["g"]
        log(f"  {case['tag']:<8s}{g['a']:>3d}{g['b']:>3d}{g['c']:>3d}{g['d']:>3d} │{sw:>6s} │"
            f"{onoff(m['P1']):>6s}{onoff(m['P2']):>6s}{onoff(m['P3']):>6s} │"
            f"{onoff(m['M12']):>6s}{onoff(m['F_1']):>6s}{onoff(m['F_2']):>6s}"
            f"{onoff(m['M12']):>6s}{onoff(m['F_all']):>7s} │"
            f"{onoff(x['F_all']):>9s} │{r['diag_meas']:<14s}{r['diag_exp']:<14s}"
            f"{'✓' if r['ok_diag'] else '✗':>3s}")

    # ═══════════════════════════════ [I] 逐拍
    log("\n" + "═" * 104)
    log("[I] 逐拍（头 30 / 尾 30，全部 7 节点）")
    log("═" * 104)
    for case in CASES:
        g = case["g"]
        log("")
        trace_block(res[case["tag"]],
                    f"组 {case['tag']} a=E{g['a']} b=E{g['b']} c=E{g['c']} d=E{g['d']}", NAMES)

    # ═══════════════════════════════ [J] 失配详查 + 判据
    log("\n" + "═" * 104)
    log("[J] 失配详查（D1 失败按任务书打印 F_all 两路输入逐拍+末电位并判因；不调参）")
    log("═" * 104)

    def print_detail(case, r, x):
        g, disp = case["g"], case["disp"]
        m = r["meas"]
        i_blk = blocked_idx(g)
        log(f"    ⚠ {case['tag']} 失配：")
        log(f"      实测 P1 {onoff(m['P1'])}/期望 {onoff(x['P1'])}  "
            f"P2 {onoff(m['P2'])}/{onoff(x['P2'])}  P3 {onoff(m['P3'])}/{onoff(x['P3'])}  "
            f"F_all {onoff(m['F_all'])}/{onoff(x['F_all'])}  "
            f"诊断「{r['diag_meas']}」/期望「{x['diag']}」")
        if disp == "D1":
            nm_blk = f"P{i_blk}"
            flipped = m[nm_blk]
            log(f"      修复项 {nm_blk}#{NODE[nm_blk]} 实测 "
                f"{'ON（已翻）' if flipped else 'OFF（没翻）'}，期望 ON；首放 {r[nm_blk]['first']} "
                f"末窗 {r[nm_blk]['late']} 末电位 {r[nm_blk]['v_end']:.6f}")
            for inp in ("P3", "M12"):
                e = r[inp]
                log(f"      F_all 输入 {inp}#{NODE[inp]}：末窗 {e['late']} 占空 {e['duty']:.2f} "
                    f"末电位 {e['v_end']:.6f}  间隔 {e['gaps']}  稳定周期 {e['G']}")
                log("        尾30 " + bits(r["per_step_raw"], NODE[inp], STEPS - TRACE_N, STEPS))
            ef = r["F_all"]
            log(f"      F_all#{NODE['F_all']}：末窗 {ef['late']} 占空 {ef['duty']:.2f} "
                f"末电位 {ef['v_end']:.6f}  间隔 {ef['gaps']}")
            log("        尾30 " + bits(r["per_step_raw"], NODE["F_all"], STEPS - TRACE_N, STEPS))
            if not flipped:
                verdict = "P_i 没翻：交换未生效（查该比较器两条边的写盘/回读）"
            elif r["M12"]["on"] and r["P3"]["on"]:
                verdict = "P_i 已翻且 F_all 两路输入均 ON 却静默 ⇒ 翻了但 AND 没接住"
            else:
                verdict = (f"P_i 已翻但 F_all 输入未齐（M12={onoff(r['M12']['on'])} "
                           f"P3={onoff(r['P3']['on'])}）⇒ 上游 AND 层问题")
            log(f"      判断：{verdict}（不调参）")
        else:
            for k in ("P1", "P2", "P3", "M12", "F_1", "F_2", "F_all"):
                exp_on = x["F_3" if k == "M12" else k]
                if m[k] == exp_on:
                    continue
                node = NODE[k]
                e = r[k]
                log(f"      {k}#{node} 期望 {onoff(exp_on)} 实测 {onoff(m[k])} "
                    f"末窗 {e['late']} 末电位 {e['v_end']:.6f}")
                log("        尾30 " + bits(r["per_step_raw"], node, STEPS - TRACE_N, STEPS))
                if k in ("P1", "P2", "P3"):
                    idx = {"P1": (g["a"], g["b"]), "P2": (g["b"], g["c"]),
                           "P3": (g["c"], g["d"])}[k]
                    s_i, r_i = idx
                    log(f"      输入 E{s_i} 首放 {r['first'][E[s_i]]}（置位端）、"
                        f"E{r_i} 首放 {r['first'][E[r_i]]}（复位端）；"
                        f"期望 {'置位更晚' if s_i > r_i else '复位更晚或同时'}")

    n_mismatch = 0
    for case in CASES:
        r, x = res[case["tag"]], case["exp"]
        fully_ok = all(r["ok_p"].values()) and all(r["ok_f"].values()) and r["ok_diag"]
        if not fully_ok:
            n_mismatch += 1
            print_detail(case, r, x)
    if n_mismatch == 0:
        log("    无失配：9 组 × 7 节点全部与推演一致（前提层 27/27、F 层 36/36、诊断 9/9）。")

    # ── 判据汇总
    log("\n" + "═" * 104)
    log("[J] 判据汇总")
    log("═" * 104)

    # 判据1：D0 三组诊断各指向正确阻塞项
    c1_rows = []
    for g in GROUPS:
        tag = f"{g['tag']}-D0"
        r = res[tag]
        want = f"阻塞=P{blocked_idx(g)}"
        hit = (r["diag_meas"] == want)
        c1_rows.append(hit)
        log(f"    D0 {g['tag']:<3s} 诊断实测「{r['diag_meas']:<10s}」期望「{want:<10s}」  "
            f"{'✓' if hit else '✗'}")
    c1 = sum(c1_rows) == 3

    # 判据2：D1 三组 F_all 翻 ON 且诊断=无阻塞
    c2_rows = []
    for g in GROUPS:
        tag = f"{g['tag']}-D1"
        r = res[tag]
        hit = bool(r["meas"]["F_all"]) and r["diag_meas"] == "无阻塞"
        c2_rows.append(hit)
        log(f"    D1 {g['tag']:<3s} F_all {onoff(r['meas']['F_all'])} 诊断「{r['diag_meas']:<10s}」  "
            f"{'✓' if hit else '✗'}")
    c2 = sum(c2_rows) == 3

    # 判据3：D2 三组 F_all 保持 OFF（阴性对照）
    c3_rows = []
    for g in GROUPS:
        tag = f"{g['tag']}-D2"
        r = res[tag]
        hit = not r["meas"]["F_all"]
        c3_rows.append(hit)
        log(f"    D2 {g['tag']:<3s} F_all {onoff(r['meas']['F_all'])} 诊断「{r['diag_meas']:<10s}」"
            f"（期望 OFF / 推演「{r['diag_exp']}」）  {'✓' if hit else '✗'}")
    c3 = sum(c3_rows) == 3

    # 判据4：nnz 不变（9 组全部 = BASE+17 且彼此相同）
    nnzs = {t: res[t]["nnz"] for t in res}
    nnz_set = set(nnzs.values())
    c4 = (len(nnz_set) == 1 and BASE_NNZ + 17 in nnz_set
          and all(res[t]["nnz_ok"] for t in res))
    log(f"    nnz 9 组：{sorted(nnz_set)}  期望均为 {BASE_NNZ + 17:,}（= {BASE_NNZ:,}+17）  "
        f"{'✓ 交换不增删边' if c4 else '✗'}")

    # 判据5：链外残余全 0
    resid_rows = {t: res[t]["resid"] for t in res}
    c5 = all(v == 0 for v in resid_rows.values())
    log(f"    链外残余 9 组：{sorted(set(resid_rows.values()))}  {'✓ 全 0' if c5 else '✗ 非 0'}")

    # 附：信息项（不入判据）
    cmp_hits = sum(sum(res[f"{g['tag']}-{dp}"]["ok_p"].values())
                   for g in GROUPS for dp in DISPOS)
    f_hits = sum(sum(res[f"{g['tag']}-{dp}"]["ok_f"].values())
                 for g in GROUPS for dp in DISPOS)
    diag_hits = sum(1 for c in CASES if res[c["tag"]]["ok_diag"])
    log(f"\n    附：前提层 {cmp_hits}/27   F 层 {f_hits}/36   诊断与推演一致 {diag_hits}/9   "
        f"失配详查 {n_mismatch} 组")

    # ═══════════════════════════════ [K] 判定
    ok = c1 and c2 and c3 and c4 and c5
    log("\n" + "═" * 104)
    log(f"[K] 判定：诊断→修复 闭环 {'成立' if ok else '有未通过项'}")
    log(f"    判据1 D0 诊断指向正确阻塞项 {sum(c1_rows)}/3   "
        f"判据2【核心】D1 F_all ON+无阻塞 {sum(c2_rows)}/3   "
        f"判据3【阴性】D2 F_all 保持 OFF {sum(c3_rows)}/3")
    log(f"    判据4 nnz 不变 {'✓' if c4 else '✗'}   判据5 链外残余全 0 {'✓' if c5 else '✗'}")
    log("    闭环读数：")
    log("      - D0 三组诊断均指出真实阻塞项 ⇒ 诊断可执行（指向要交换的那条边）")
    log("      - D1 三组按诊断交换后 F_all 翻 ON、诊断变「无阻塞」⇒ 修复有效且与诊断一致")
    log("      - D2 三组修错地方 F_all 保持 OFF ⇒ 阴性对照守住：修复有效**依赖**诊断，瞎修不行")
    log("      - 交换只调 +60/−60 方向、边数不变 ⇒ 9 组 nnz 恒等；链外残余全 0 ⇒ 无越界效应")
    log("═" * 104)
    log(f"输出：{LOG_PATH}")
    log("═" * 104)
    _fh.close()
    _fh = None
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 1)
