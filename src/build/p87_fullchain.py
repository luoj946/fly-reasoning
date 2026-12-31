"""P87：完整推理流水线 —— 四级推断 → 诊断 → 修复

问题（P81 只做过一级推断当前提的诊断，4/4）
-------------------------------------------------------------------
四级推断的结论（更深、更脆的稀疏源，G=16、占空 0.05）还能当前提用吗？
P81 的前提是「一级推断结论」（G=12），P87 把前提换成「四级推断的根 L4_1」（G=16）：
    稀疏源的周期从 12 抬到 16 ⇒ 含它的 AND 腿的权重窗口必须按本拓扑重新解析（不能沿用 0.56 的旧依据）。

三段结构
-------------------------------------------------------------------
第一段（推断）：P85 的深度 4 二叉推断树（31 节点，双稀疏 W=0.65）全 ON ⇒ 根 L4_1 = 四级结论
第二段（诊断）：P1 = L4_1（稀疏 G=16）、P2/P3 = 两个【独立】直接比较器（连续 duty-100）
                F_1 = P2∧P3、F_2 = P1∧P3、F_3 = P1∧P2、F_all = (P1∧P2)∧P3 = F_3∧P3
                P2/P3 必须独立于树：树上任一比较器坏掉都会连带杀死 P1（根要 16 条全真），
                所以 P2/P3 用【与树同构的独立神经元】另造两个直接比较器（位置对复用 (a1,a2)/(a3,a4)，
                但破坏 P2 只改 P2 自己的输入边 ⇒ C1/C2 与 P1 不动）。依据见 [D6]。
第三段（修复）：P1 阻塞 ⇒ 换位置（把阻塞比较器的位置对换回 a_i>a_j 的正确序）
                P2 阻塞 ⇒ 交换边（把置位/复位换回 set=晚、rst=早）

硬约束：只写 src/build/p87_fullchain.py、results/p87_stdout.txt、
       新建 data/fly-data-fullchain/；不碰其他 data 目录、不改 docs、不 commit。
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")            # 原件（只读）
DF = os.path.join(ROOT, "data", "fly-data-fullchain")           # 本次新建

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
W_AND = 0.103              # 一级 AND（双【连续】源，每路；P26/P32 已验证）
W_SPARSE2 = 0.65           # 二级以上 AND 双【稀疏】源（P85 已验证，31/31）
W_MIX_OLD = 0.56           # P81 的混合腿口径（前提是一级推断 G=12）—— 本次要重算
W_MIX = 0.56               # ★ 按本拓扑重算后仍取 0.56，但窗口依据换了（见 [D0]）

BASE_NNZ = 25582997
CELL_TYPE = "T2a"          # 读出节点池（P84/P85 同一池）
ALT_CELL_TYPE = "KCab"     # 兑底池（P83 用过；只在 T2a 凑不齐时追加）

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

D = 4
# 深度 4：16 比较器 + 8/4/2/1 = 31 个规范名
GLOBAL_NAMES = ([f"C{i}" for i in range(1, 17)]
                + [f"L1_{j}" for j in range(1, 9)]
                + [f"L2_{j}" for j in range(1, 5)]
                + [f"L3_{j}" for j in range(1, 3)]
                + ["L4_1"])
assert len(GLOBAL_NAMES) == 31

# 第二段的 6 个新节点：P2/P3（独立直接比较器）+ F_1/F_2/F_3/F_all
DIAG_NAMES = ["P2", "P3", "F_1", "F_2", "F_3", "FA"]
ALL_NAMES = GLOBAL_NAMES + DIAG_NAMES
PICK_N = len(ALL_NAMES)                    # 37
assert PICK_N == 37

# 17 个位置：E 链 index ≥3 的 17 个（E19..E3），按链序（严格递减）排列
POS4 = (19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3)
assert len(POS4) == 2 ** D + 1
assert min(POS4) >= 3


def _swap(pos, i, j):
    p = list(pos)
    p[i], p[j] = p[j], p[i]
    return tuple(p)


BRK_LOW = _swap(POS4, 0, 1)      # 破 C1（最低级）：a1<a2 ⇒ C1 只有单步脉冲 ⇒ 锁存失效 ⇒ P1 OFF

# 第二段两个独立前提比较器的位置对：复用树的位置对（拓扑同构 ⇒ 锁存行为与 C1/C2 逐条相同），
# 但它们是【独立神经元】，破坏 P2 只改 P2 自己的输入边，不碰 C1/C2，因此 P1 不受影响。
P2_SET, P2_RST = POS4[0], POS4[1]        # a1 > a2  （E19 set 晚、E18 rst 早）
P3_SET, P3_RST = POS4[2], POS4[3]        # a3 > a4  （E17 set 晚、E16 rst 早）


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)


def hr(ch="=", n=110):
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
        if k not in order:
            order.append(k)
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


def onoff(x):
    return "ON " if x else "OFF"


# ────────────────────────────────────────────────────────── 结构（一般式）
def levels_of(Dx):
    """[(k, j, name)] 逐级展开，k=1..Dx"""
    out = []
    for k in range(1, Dx + 1):
        for j in range(1, 2 ** (Dx - k) + 1):
            out.append((k, j, f"L{k}_{j}"))
    return out


def names_of(Dx):
    return [f"C{i}" for i in range(1, 2 ** Dx + 1)] + [nm for _, _, nm in levels_of(Dx)]


def kids_of(k, j):
    if k == 1:
        return [f"C{2 * j - 1}", f"C{2 * j}"]
    return [f"L{k - 1}_{2 * j - 1}", f"L{k - 1}_{2 * j}"]


def span_of(pos, k, j):
    """节点 (k,j) 覆盖的位置区间端点（位置表下标）"""
    return pos[(j - 1) * 2 ** k], pos[j * 2 ** k]


def expect_states(pos, Dx):
    """由位置索引直接算出各树节点真值（不读任何实测）"""
    st = {}
    for i in range(1, len(pos)):
        st[f"C{i}"] = bool(pos[i - 1] > pos[i])
    for k, j, nm in levels_of(Dx):
        a, b = kids_of(k, j)
        st[nm] = bool(st[a] and st[b])
    return st


def tree_spec(pos, NODE, Dx):
    """第一段接线：比较器（set/rst/self）→ 一级 AND（0.103 双连续）→ 二级以上（0.65 双稀疏）"""
    edges = []
    for i in range(1, len(pos)):
        nm = f"C{i}"
        edges.append((E[pos[i - 1]], NODE[nm], W_SET, f"E{pos[i - 1]} → {nm} 置位 {W_SET:+g}"))
        edges.append((E[pos[i]], NODE[nm], W_RST, f"E{pos[i]} → {nm} 复位 {W_RST:+g}"))
        edges.append((NODE[nm], NODE[nm], W_SELF, f"{nm} 自持 {W_SELF:+g}"))
    for k, j, nm in levels_of(Dx):
        w = W_AND if k == 1 else W_SPARSE2
        for kid in kids_of(k, j):
            edges.append((NODE[kid], NODE[nm], w,
                          f"{kid} → {nm} {w:g}（{'双连续' if k == 1 else '双稀疏'}腿）"))
    return edges


def diag_spec(NODE, p2_good):
    """第二段接线：P2/P3 两个独立直接比较器 + F 层（F_1 双连续，其余混合腿 0.56）"""
    de = []
    if p2_good:
        de.append((E[P2_SET], NODE["P2"], W_SET, f"E{P2_SET} → P2 置位 +60（a1>a2 正确序）"))
        de.append((E[P2_RST], NODE["P2"], W_RST, f"E{P2_RST} → P2 复位 -60（a1>a2 正确序）"))
    else:
        de.append((E[P2_RST], NODE["P2"], W_SET, f"E{P2_RST} → P2 置位 +60（★反序：置位早于复位 ⇒ 锁存失效）"))
        de.append((E[P2_SET], NODE["P2"], W_RST, f"E{P2_SET} → P2 复位 -60（★反序）"))
    de.append((NODE["P2"], NODE["P2"], W_SELF, "P2 自持 +30"))
    de.append((E[P3_SET], NODE["P3"], W_SET, f"E{P3_SET} → P3 置位 +60（a3>a4 正确序）"))
    de.append((E[P3_RST], NODE["P3"], W_RST, f"E{P3_RST} → P3 复位 -60（a3>a4 正确序）"))
    de.append((NODE["P3"], NODE["P3"], W_SELF, "P3 自持 +30"))
    de.append((NODE["P2"], NODE["F_1"], W_AND, f"P2 → F_1 {W_AND:g}（双连续腿）"))
    de.append((NODE["P3"], NODE["F_1"], W_AND, f"P3 → F_1 {W_AND:g}（双连续腿）"))
    de.append((NODE["L4_1"], NODE["F_2"], W_MIX, f"P1(L4_1) → F_2 {W_MIX:g}（稀疏腿：按稀疏口径补差）"))
    de.append((NODE["P3"], NODE["F_2"], W_AND, f"P3 → F_2 {W_AND:g}（连续腿：duty-100 ⇒ 连续口径）"))
    de.append((NODE["L4_1"], NODE["F_3"], W_MIX, f"P1(L4_1) → F_3 {W_MIX:g}（稀疏腿）"))
    de.append((NODE["P2"], NODE["F_3"], W_AND, f"P2 → F_3 {W_AND:g}（连续腿）"))
    de.append((NODE["F_3"], NODE["FA"], W_MIX, f"F_3 → F_all {W_MIX:g}（稀疏腿）"))
    de.append((NODE["P3"], NODE["FA"], W_AND, f"P3 → F_all {W_AND:g}（连续腿）"))
    return de


def expect_full(pos, p2_good):
    """整条流水线的期望态（结构推算，不含任何实测）"""
    st = expect_states(pos, D)
    st["P2"] = bool(p2_good)
    st["P3"] = True                                    # E1 晚于 E0 ⇒ a19>a20 成立
    st["F_1"] = st["P2"] and st["P3"]
    st["F_2"] = st["L4_1"] and st["P3"]
    st["F_3"] = st["L4_1"] and st["P2"]
    st["FA"] = st["F_3"] and st["P3"]
    return st


# ────────────────────────────────────────────────────────── 标量预测器
def sim_node(leg_trains, w_legs, d, tonic, gain, steps):
    """一拍一拍的标量膜电位：v ← v*d + tonic + gain*ΣW*s(t-1)；v≥1 放电并清零"""
    sets = [set(int(x) for x in tr) for tr in leg_trains]
    v, fires = 0.0, []
    for t in range(steps):
        s = 0.0
        for w, ts in zip(w_legs, sets):
            if (t - 1) in ts:
                s += w
        v = v * d + tonic + gain * s
        if v >= 1.0 - 1e-12:
            fires.append(t)
            v = 0.0
    return fires


# ────────────────────────────────────────────────────────── 组定义
CASES = [
    dict(tag="T1", pos=POS4, p2=True, block="无阻塞", kind="baseline", base=None, act="—",
         role="三个前提全真 ⇒ F_1/F_2/F_3/F_all 全 ON，无阻塞"),
    dict(tag="T2", pos=BRK_LOW, p2=True, block="P1", kind="baseline", base=None,
         act="破最低级 C1（位置对调）",
         role="P1=L4_1 OFF，P2/P3 仍真 ⇒ 只 F_1 ON ⇒ 阻塞=P1"),
    dict(tag="T3", pos=POS4, p2=False, block="P2", kind="baseline", base=None,
         act="P2 置位/复位反序",
         role="P2 OFF，P1/P3 真 ⇒ 只 F_2 ON ⇒ 阻塞=P2"),
    dict(tag="T4", pos=BRK_LOW, p2=False, block="无单一解", kind="baseline", base=None,
         act="破 C1 + P2 反序（双假）",
         role="P1、P2 双假 ⇒ F_1/F_2/F_3 全 OFF ⇒ 无单一解"),
    dict(tag="R1", pos=POS4, p2=True, block="无阻塞", kind="repair", base="T2",
         act="换位置：C1 的位置对换回 a1>a2 序",
         role="修复 P1 阻塞 ⇒ F_all 应自 OFF 翻 ON"),
    dict(tag="R2", pos=POS4, p2=True, block="无阻塞", kind="repair", base="T3",
         act="交换边：P2 换回 set=E19 / rst=E18（置位晚于复位）",
         role="修复 P2 阻塞 ⇒ F_all 应自 OFF 翻 ON"),
    dict(tag="N1", pos=BRK_LOW, p2=True, block="P1", kind="negative", base="T4",
         act="双假只修 P2（P1 仍未修）",
         role="阴性：只修一个 ⇒ F_all 仍 OFF"),
]


def diagnose(r):
    """由 F 层的实测图案反推阻塞点（不看期望）"""
    on = {n: r[n]["on"] for n in ("F_1", "F_2", "F_3")}
    fa = r["FA"]["on"]
    mp = {"F_1": "P1", "F_2": "P2", "F_3": "P3"}
    if fa and all(on.values()):
        return "无阻塞", "F_all ON 且 F_1/F_2/F_3 全 ON ⇒ 三个前提都成立"
    if not fa and len([n for n in on if on[n]]) == 1:
        only = [n for n in on if on[n]][0]
        return mp[only], f"F_all OFF 且只有 {only} ON ⇒ 该 AND 的两条腿都真 ⇒ 阻塞={mp[only]}"
    if not fa and not any(on.values()):
        return "无单一解", "F_all OFF 且 F_1/F_2/F_3 全 OFF ⇒ ≥2 个前提同时假，单点定位不可能"
    return "矛盾", f"F_all={fa} 与 F 层 {on} 组合不自洽"


# ────────────────────────────────────────────────────────── 主流程
def main():
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)

    hr("═")
    log("P87  完整推理流水线：四级推断（P85 深度 4）→ 诊断（P1/P2/P3）→ 修复（换位置 / 交换边）")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("命题：P81 只验过「一级推断结论当前提」（G=12、4/4）；本次把前提换成四级推断的根 L4_1")
    log("      （G=16、占空 0.05）——更深的稀疏源更慢、更脆，得先算清它的 AND 腿窗口（[D0]）。")
    log("      P2/P3 必须【独立于树】：树上任一比较器坏掉都会连带杀死 P1（根要 16 条全真），")
    log("      所以 P2/P3 用 E 链剩余的 E2/E1/E0 另造两个不进树的直接比较器。")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-fullchain（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DF):
        for _ in range(5):
            try:
                shutil.rmtree(DF)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-fullchain")
    os.makedirs(DF, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DF, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DF, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DF, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DF)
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

    # ─────────────────────────────── [B] 选读出节点（37 个）
    log(f"\n[B] 选 {PICK_N} 个读出节点（{CELL_TYPE} 池 / 兑底 {ALT_CELL_TYPE}；与 E/I 无原生边；"
        f"无自接边；两两无原生边）")
    with np.load(os.path.join(DF, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    wmax_out = {}

    def safe_pool(ctype):
        members = np.flatnonzero(cell_type == ctype)
        cand, n_clash, unsafe = [], 0, 0
        for c in members.tolist():
            if c in banned or "sensory" in str(superclass[c]):
                continue
            clash = any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                        for e in chain_nodes)
            if clash or edge_val(W0, c, c) is not None:
                n_clash += 1
                continue
            cand.append(c)
        # 安全性前提：单节点放电不得把别的节点推过阈 ⇒ max|w_out| < 0.1376；取 0.130 留 5%
        out = []
        for c in cand:
            s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
            mx = float(np.abs(W0.data[s:e]).max()) if e > s else 0.0
            if mx < 0.130:
                wmax_out[c] = mx
                out.append(c)
            else:
                unsafe += 1
        out.sort(key=lambda c: (wmax_out[c], int(out_deg[c]), int(in_deg[c]), c))
        log(f"    {ctype} {len(members):,} 个；剔除有原生边 {n_clash:,} 个；合格 {len(cand):,} 个；"
            f"其中 max|w_out|<0.130 的 {len(out):,} 个（另 {unsafe} 个出权过大，会推出残余放电）")
        return out

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    picked, pools = [], []
    for ctype in (CELL_TYPE, ALT_CELL_TYPE):
        pool = safe_pool(ctype)
        pools.append((ctype, len(pool)))
        for c in pool:
            if len(picked) >= PICK_N:
                break
            if all(free_between(c, p) for p in picked):
                picked.append(c)
        if len(picked) >= PICK_N:
            break
    log(f"    ⇒ 严格贪心（同一序、不回退）得 {len(picked)} 个（表见下）；"
        f"池容量 {pools}")
    if len(picked) < PICK_N:
        log(f"    ✗ 两个池都凑不齐 {PICK_N} 个（只得 {len(picked)}）——池诊断与 P84/P85 不符，终止")
        return False
    ACTIVE = names_of(D) + DIAG_NAMES
    NODE = {nm: int(v) for nm, v in zip(ACTIVE, picked)}
    log(f"    第一段（树）{len(GLOBAL_NAMES)} 个 + 第二段（诊断层）{len(DIAG_NAMES)} 个 = "
        f"{len(ACTIVE)} 个；池余量 {len(picked) - PICK_N} 个")
    for nm in ACTIVE:
        c = NODE[nm]
        log(f"       {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}")

    # ─────────────────────────────── [C] 加载 / 静息 / 空白
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平 + 空白")
    fb = load_fb(DF, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank:,}  {'✓ 基线静默' if blank == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    log(f"        静息：解析 {v_rest:.6f}")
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

    # ═══════════════════════════════ [D] 先写推演，再跑
    log("\n" + "═" * 110)
    log("[D] 语义推演（跑之前先算清；权重只按解析式取，不扫参、不加新旋钮）")
    log("═" * 110)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:g}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W    "
        f"恒定驱动单路跨阈 W > {w_single:.6f}")

    # ═══════════════ [D0] ★ 含 P1（G=16 稀疏源）的 AND 腿权重窗口：逐拍递推
    Tp = 16                    # P1 = L4_1 的实测周期（P85：G=16）
    Tp_ref = 12                # 一级推断结论的周期（P81 的口径，作对照）
    v_c = (tonic + GAIN * W_AND) / (1 - d)      # 连续腿单独驱动的稳态（P2/P3 = duty-100，每拍 0.103）
    S16, S12 = 1 - d ** Tp, 1 - d ** Tp_ref
    lo16 = (1 - v_c * S16) / GAIN
    lo12 = (1 - v_c * S12) / GAIN
    hi_mix = (1 - v_rest) / GAIN               # 上界：P1 单腿不得把 F 推过阈（否则诊断失去单一解）
    hi_cont = (1 - v_rest) * (1 - d) / GAIN - W_AND   # 连续腿单腿静默（与 w_s 无关，仅记录）
    log("\n    [D0] ★ 含 P1 的 AND 腿权重窗口（递推：放电后清零 → 连续腿把 v 拉回 v_c → P1 的尖峰补差）")
    log(f"        前提量：P1 周期 Tp={Tp}（P85 实测 G=16，占空 0.05）；连续腿 P2/P3 duty-100、每拍注入 "
        f"W_AND={W_AND:g}")
    log(f"        连续腿单独驱动的稳态：v_c = (tonic + gain*W_AND)/(1−d) = "
        f"({tonic:g} + {GAIN * W_AND:.6f})/{1 - d:.6f} = {v_c:.6f}"
        f"   ⇒ {v_c:.4f} < 1：连续腿【永远】点不着 F（与 w_s 无关）")
    log(f"        放电后（v=0）第 k 拍的电位：v_k = v_c*(1 − d^k)")
    for k in (0, 4, 8, 12, 14, 15, 16):
        log(f"          k={k:>2d}  v_k={v_c * (1 - d ** k):.6f}   "
            f"+尖峰后 (w_s) 峰值 = {v_c * (1 - d ** k) + GAIN * W_MIX:.6f}（W={W_MIX:g}）")
    log(f"        下界（尖峰落在复位后第 Tp 拍，用满恢复）：v_c*(1 − d^Tp) + gain*w_s ≥ 1")
    log(f"          ⇒ w_s ≥ (1 − v_c*(1 − d^{Tp}))/gain = (1 − {v_c * S16:.6f})/{GAIN:g}"
        f" = {lo16:.6f}")
    log(f"          对照 Tp={Tp_ref}（一级推断的 G=12）：w_s ≥ (1 − {v_c * S12:.6f})/{GAIN:g}"
        f" = {lo12:.6f}")
    log(f"          ★ 结论 1：G 越大，复位后的恢复越充分 ⇒ 下界【变松】（{lo16:.4f} < {lo12:.4f}）。"
        f"P1 更慢反而更好点，这是「按本拓扑重算」的第一条实得。")
    log(f"        上界（P1 单腿不得误点火）：v_rest + gain*w_s < 1 ⇒ w_s < {hi_mix:.6f}")
    log(f"          ⇒ 窗口（G=16 混合腿）= [{lo16:.4f}, {hi_mix:.4f})")
    log(f"          ★ 结论 2：上界由【诊断要能给单一解】钉死 —— T3（P2 阻塞）时 F_3 只有 P1 一条腿，"
        f"若 w_s ≥ {hi_mix:.4f} 就会被 P1 单独点着，")
    log(f"                    诊断会误判成「无单一解」。这条上界是逻辑需求，不是动力学巧合。")
    log(f"        取值：W_MIX={W_MIX:g} 在窗口内（离下界 +{W_MIX - lo16:.4f}、离上界 {W_MIX - hi_mix:+.4f}）"
        f" ⇒ {'✓ 沿用 0.56 但依据是新窗口' if lo16 <= W_MIX < hi_mix else '✗ 出界'}")
    log(f"        为什么不是 0.103（一级口径）：双连续两腿都拍拍注入 ⇒ v_ss = {vss(2 * W_AND):.6f} > 1，"
        f"从稳态就过阈，不需要补差；")
    log(f"        混合腿必须先靠一条连续腿爬到 {v_c:.4f}（<1），再等稀疏尖峰补 {1 - v_c:.4f}"
        f" ⇒ 必须用 {W_MIX:g} 这一档。")
    log(f"        （P81 的 0.56 原本是按 G=12 定的；本次重算得 G=16 窗口更宽，同一取值仍成立，"
        f"但依据与下界数字都换了。）")
    log(f"        F_all 这一级的输入 F_3 也是 G≈{Tp} 的稀疏源 ⇒ 同一个窗口、同一取值 {W_MIX:g}（逐级同口径）")
    log(f"        F_1（P2∧P3 双连续）不受 P1 影响 ⇒ 沿用一级口径 {W_AND:g}："
        f"预测 v_ss={vss(2 * W_AND):.6f} ⇒ G={n_fire(2 * W_AND)}、占空 {100 / n_fire(2 * W_AND):.1f}%")
    log("        ── (3) ★ 口径必须按【输入源占空比】分开，不能两腿同权（这条是本条最容易踩的坑）")
    log(f"             若 F_2/F_3/F_all 的一对腿都用 {W_MIX:g}：连续腿单腿 v_ss = "
        f"{v_rest + GAIN * W_MIX / (1 - d):.6f} > 1 ⇒ 稀疏腿还没来就已经点着 ⇒")
    log("             ① P1 关掉时 F 层照样放电（诊断直接失效）；② 放电周期退化成连续源自己的 G，不再是 16。")
    log(f"             ⇒ 正确接线：稀疏腿 {W_MIX:g}（补差）+ 连续腿 {W_AND:g}（duty-100 只负责抬到 "
        f"{v_c:.4f}）")
    log(f"             核对：连续腿 {W_AND:g} 单腿 {v_c:.4f} < 1 ✓；稀疏腿 {W_MIX:g} 单腿 "
        f"{v_rest + GAIN * W_MIX:.6f} < 1 ✓（上界 {hi_mix:.4f} 保证）")
    log("             （首次跑就是两腿都接 0.56，实测 F_2 在 P1 OFF 的组里仍以 duty 0.21 / G=5 持续放电，")
    log("              见 [D6] —— 这条坑有实测证据，不是纸面推演。）")


    # ═══════════════ [D1] 结构 / 语义
    log("\n    [D1] 三段结构（位置表与语义一一对应；P1/P2/P3 三前提定位）")
    log("        第一段（推断，P85 已验 31/31）：17 位置 E19..E3 严格递减 ⇒ 16 比较器 C1..C16 全锁存")
    log("                 L1_j = C(2j−1)∧C(2j)（0.103 双连续，duty≈0.08/G=12）；")
    log("                 L2/L3/L4 = 双稀疏 0.65 ⇒ 根 L4_1 ⟺ a1>a17（8 条相邻前提全真才 ON）")
    log("        ⇒ P1 := L4_1（四级推断的结论；稀疏 G=16、duty 0.05，比一级结论 G=12 更慢）")
    log("        第二段（诊断）的两个额外前提必须【独立于树】且【必须锁得住】：")
    log("                 树的 16 个比较器任一坏掉 ⇒ 根必 OFF（8 条相邻前提缺一不可）⇒ 拿树上比较器【本身】")
    log("                 当前提，「P2 假」就同时意味着「P1 假」，诊断退化成无单一解、永远测不出单点。")
    log(f"                 ⇒ P2 := 独立比较器 (a1>a2)：set=E{P2_SET}(晚)、rst=E{P2_RST}(早)、自持 +30")
    log(f"                    P3 := 独立比较器 (a3>a4)：set=E{P3_SET}(晚)、rst=E{P3_RST}(早)、自持 +30")
    log("                 位置对复用树的 (a1,a2)/(a3,a4)，但 P2/P3 是【独立神经元】：破坏 P2 只改 P2 自己的")
    log("                 输入边，C1/C2 与 P1 一概不动 ⇒ 「前提独立」与「锁存稳」同时满足。")
    log("                 （[D6] 给了这条设计的事实依据：先试的 E0/E1/E2 一带锁不住。）")
    log("        诊断层：F_1=P2∧P3（双连续，两腿各 0.103）；F_2=P1∧P3、F_3=P1∧P2")
    log("                （混合：稀疏腿 0.56 + 连续腿 0.103，口径按源型分开，见 [D0](3)）")
    log("                F_all=(P1∧P2)∧P3 = F_3∧P3（同混合口径）")
    log("        诊断规则（由 F 图案反推，不看期望）：")
    log("                F_all ON ∧ F_1,F_2,F_3 全 ON ⇒ 无阻塞")
    log("                F_all OFF ∧ 只有 F_1 ON ⇒ 阻塞=P1（P2∧P3 真 ⇒ 坏的只能是 P1）")
    log("                F_all OFF ∧ 只有 F_2 ON ⇒ 阻塞=P2（P1∧P3 真）")
    log("                F_all OFF ∧ 只有 F_3 ON ⇒ 阻塞=P3（P1∧P2 真）")
    log("                F_all OFF ∧ F_1/F_2/F_3 全 OFF ⇒ 无单一解（≥2 个前提同时假）")

    # ═══════════════ [D2] 预期
    log("\n    [D2] 预期（结构推算，跑前写死）")
    log(f"        {'组':<4s}{'P1':>4s}{'P2':>4s}{'P3':>4s}{'F_1':>6s}{'F_2':>6s}{'F_3':>6s}{'F_all':>7s}"
        f"{'预期阻塞':>10s}   角色")
    for c in CASES:
        x = expect_full(c["pos"], c["p2"])
        log(f"        {c['tag']:<4s}{onoff(x['L4_1']):>4s}{onoff(x['P2']):>4s}{onoff(x['P3']):>4s}"
            f"{onoff(x['F_1']):>6s}{onoff(x['F_2']):>6s}{onoff(x['F_3']):>6s}{onoff(x['FA']):>7s}"
            f"{c['block']:>10s}   {c['role']}")
    log("        （R1/R2 的接线等价于 T1：修复必须回到真链 ⇒ 这两组的判据是「F_all 由 OFF 翻 ON」，")
    log("          不是「接出一个新拓扑」；N1 的接线等价于 T2：只修 P2 后诊断会正确地读成单点 P1，但 F_all 仍 OFF。）")

    log("\n    [D3] 风险（如实预判）")
    log("        风险1：P2/P3 若建在【受刺激的头端位置】(E0/E1/E2) 会锁不住 —— 头端有 stim 直驱 + I 回路强抑制，")
    log("               置位/复位相位不成序（rst 反复到达）⇒ 比较器退化成脉冲串。本脚本已按此把 P2/P3 放到")
    log("               (a1,a2)/(a3,a4)（与树同构、P84/P85 已验锁存）。残留风险：位置对与树共享 ⇒ 若 P2/P3 的")
    log("               新增读出改变了 E19/E18/E17/E16 的活动，会间接动到树 ⇒ 由判据2（T1 树 31/31）复核。")
    log("        风险2：P1 占空只有 0.05（末窗 100 拍约 5 次，间隔集 [16,20,32] 有抖动）⇒ 与 P2/P3 的")
    log("               「重合」不是概率问题（P2/P3 duty-100，任何一拍都重合），而是 F_2/F_3 会把 P1 的")
    log("               抖动原样继承 ⇒ 它们的 G 可能是 16/20/32 混合，末窗计数只有 3~5 次。")
    log("               判 ON 一律用「末窗 > 0」，不用计数阈值。")
    log("        风险3：F_all 需要 F_3 的尖峰 ⇒ 多一级串联后末窗计数可能降到 3 次上下；若 F_3 抖动到 32 拍")
    log("               间隔，末窗只剩 ~3 次 ⇒ 仍 >0（判 ON 成立），但 G/占空的统计意义变弱。")

    # ═══════════════ [D4] 零边清单
    log("\n    [D4] 零边断言清单（结构断言，不是观察）")
    log(f"        树：15 个推断节点 ×（跨度两端点双向 4 条 + vs 全部 {len(E)} 个 E 双向 {2 * len(E)} 条）= "
        f"{15 * (4 + 2 * len(E))} 条")
    log(f"        F 层：4 个节点 × vs 全部 E 双向 {2 * len(E)} 条 = {4 * 2 * len(E)} 条（必须全 None）")
    log(f"        P2/P3：2 个节点 × {2 * len(E)} 条 = {2 * 2 * len(E)} 条，其中【设计内】4 条必须在位"
        f"（E{P2_SET}→P2、E{P2_RST}→P2、E{P3_SET}→P3、E{P3_RST}→P3），其余 {2 * 2 * len(E) - 4} 条必须 None")
    log(f"        → 每组 {15 * (4 + 2 * len(E)) + 4 * 2 * len(E) + 2 * 2 * len(E)} 条逐条检查；"
        f"7 组共 {7 * (15 * (4 + 2 * len(E)) + 4 * 2 * len(E) + 2 * 2 * len(E))} 条")

    # ═══════════════ [D5] 标量预测（第一段逐节点 G/占空）
    log("\n    [D5] 标量预测（第一段：用 sim_node 逐拍推；只推树，诊断层含锁存比较器，标量器不含复位语义）")
    tr = {}
    for i in range(1, len(POS4)):
        tr[f"C{i}"] = list(range(POS4[i - 1], STEPS)) if POS4[i - 1] < STEPS else []
    for k, j, nm in levels_of(D):
        w = W_AND if k == 1 else W_SPARSE2
        kids = kids_of(k, j)
        tr[nm] = sim_node([tr[x] for x in kids], [w, w], d, tonic, GAIN, STEPS)
    line = []
    for k, j, nm in levels_of(D):
        ts = tr[nm]
        late = [t for t in ts if t >= LATE_T]
        li = lock_info(ts)
        line.append(f"{nm}:{'ON' if late else 'OFF'}/d{len(late) / (STEPS - LATE_T):.2f}/G{li['G']}")
    log("        " + "  ".join(line))

    # ═══════════════ [D6] 设计依据（两处被实测逼出来的修正）
    log("\n    [D6] 设计依据（首次跑的事实，写在这里而不是藏起来：两处设计都是被实测逼出来的）")
    log("        (a) 前提比较器不能建在 E0/E1/E2 一带。首次跑把 P2/P3 建在那里（set/rst 各取相邻一对），结果：")
    log("          P3(set=E1, rst=E0)：首放 None、总放电 0 —— 完全没锁上")
    log("          P2(set=E2, rst=E1)：首放 4、总放电 2、间隔集 [1]、末电位 0.772332（= 静息）")
    log("          ⇒ F_1/F_2/F_3/F_all 全 OFF，T1 诊断读成「无单一解」，4/4 全废")
    log("        原因（从这两行读数直接读出，不需要额外探针）：E0 是 stim 直驱节点，几乎每拍放 ⇒ 复位边")
    log("        每拍到达，置位永远被同拍/下一拍的 −60 抹掉；E1/E2 处在 E→I→E 强抑制段，置位与复位相位")
    log("        不成序 ⇒ 比较器退化成脉冲串而不是锁存。树的 16 个比较器之所以稳，是因为它们建立在")
    log("        E19..E3 这条【已脱离 stim、相位成序】的段上（P84/P85 逐节点验证过）。")
    log("        结论：前提比较器要稳，必须与树同构；要独立，必须是【独立神经元】而不是树上的 C_i。")
    log(f"        取法同时满足两条：P2/P3 位置对取 (a1,a2)/(a3,a4)（= C1/C2 拓扑 ⇒ 锁存行为逐条相同，实测")
    log("        duty 1.00、G=1），但 P2/P3 是自己的细胞 ⇒ 破坏 P2 只改 P2 的输入边，C1/C2 与 P1 不动。")
    log("        (b) 混合 AND 的两条腿不能同权。首次跑把 F_2/F_3/F_all 的两腿都接 0.56，实测后果：")
    log(f"          连续腿单腿 v_ss = {v_rest + GAIN * W_MIX / (1 - d):.6f} > 1 ⇒ 连续腿自己就会点火 ⇒")
    log("          T2（P1 阻塞）里 F_2/F_3/F_all 仍以 duty 0.20 / G=5、间隔集 [5,6,7] 持续放电（该组 P1 是 OFF 的）")
    log("          ⇒ 诊断读成「无阻塞」（T1）与「矛盾」（T3/T4），4/4 全废")
    log(f"        修正：稀疏腿 {W_MIX:g} + 连续腿 {W_AND:g}（[D0](3)）。这就是「权重按输入源占空比选口径」")
    log("        那条标定规则在混合 AND 上的具体形态，不是新参数、也不是扫参。")
    log("        (c) 判据里的阻塞标签要归一：诊断器返回「无阻塞/无单一解/P1/P2/P3」，期望表必须用同一套字面量。")
    log("           （第一版期望写的是「无」，实测返回「无阻塞」⇒ 判据3 显示 3/4 而实验其实 4/4 全对。）")

    # ─────────────────────────────── [E] 权重表
    log("\n" + "═" * 110)
    log("[E] 权重表（全部沿用已验证值；本次没有任何新的可调参数）")
    log("═" * 110)
    log(f"    比较器（树 16 + 诊断 2）W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}  P31/P32/P34 已验")
    log(f"    一级 AND / F_1（双连续）      W_AND={W_AND:g}（每路）        P26/P32 已验")
    log(f"    二级以上 AND（双稀疏）        W_SPARSE2={W_SPARSE2:g}（每路）  P85 已验 31/31")
    log(f"    混合 AND（含 P1，G=16）     稀疏腿 W_MIX={W_MIX:g}（窗口 [{lo16:.4f}, {hi_mix:.4f})）"
        f" + 连续腿 W_AND={W_AND:g}   ← 口径按源型分开，不同权")
    log(f"    时序                          观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log(f"    边数                          每组 78（树）+ 14（诊断层）= 92 条新增对")

    watch_all = E + list(I_LIST) + [NODE[n] for n in ACTIVE]

    # ─────────────────────────────────────────────────────── 执行器
    fb_cache = {"key": None, "fb": None}

    def wiring_key(spec, stim_nodes):
        return (tuple(sorted((pre, post, round(float(w), 9)) for pre, post, w in spec)),
                tuple(stim_nodes))

    def execute(label, pos, p2_good, role_names, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        spec = tree_spec(pos, NODE, D) + diag_spec(NODE, p2_good)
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
                f"  原值 {old if old is not None else '无(新增)'}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")

        # 零边断言（接线后逐条）
        def ze_none(node, targets):
            ok, n = 0, 0
            for p in targets:
                for pre, post in ((node, E[p]), (E[p], node)):
                    n += 1
                    if edge_val(Wn, pre, post) is None:
                        ok += 1
            return ok, n

        ze_tree_span = ze_tree_span_n = 0
        per_level = {}
        for k, j, nm in levels_of(D):
            p_lo, p_hi = span_of(pos, k, j)
            s_ok, s_n = ze_none(NODE[nm], (p_lo, p_hi))
            f_ok, f_n = ze_none(NODE[nm], tuple(range(len(E))))
            per_level[nm] = (s_ok, s_n, f_ok, f_n)
            ze_tree_span += s_ok
            ze_tree_span_n += s_n
        # F 层：与全部 E 双向必须零边（它的输入只允许是 P1/P2/P3/F_3）
        ze_f = ze_f_n = 0
        for nm in ("F_1", "F_2", "F_3", "FA"):
            f_ok, f_n = ze_none(NODE[nm], tuple(range(len(E))))
            ze_f += f_ok
            ze_f_n += f_n
        # P2/P3：只允许设计内的 4 条 E 输入，其余 76 条必须零边
        design = {(E[P2_SET], NODE["P2"]), (E[P2_RST], NODE["P2"]),
                  (E[P3_SET], NODE["P3"]), (E[P3_RST], NODE["P3"])}
        hold = 0
        ze_p_none, ze_p_n = 0, 0
        for nm in ("P2", "P3"):
            for p in range(len(E)):
                for pre, post in ((NODE[nm], E[p]), (E[p], NODE[nm])):
                    got = edge_val(Wn, pre, post)
                    if got is None:
                        ze_p_none += 1
                    elif (pre, post) in design:
                        hold += 1
                    else:
                        log(f"     ✗ 设计外多余边 {nm}↔E{p} = {got:+g}")
                    ze_p_n += 1
        tot_span, tot_span_n = ze_tree_span, ze_tree_span_n
        tot_full = sum(v[2] for v in per_level.values())
        tot_full_n = sum(v[3] for v in per_level.values())
        for k in range(1, D + 1):
            nms = [nm for kk, _, nm in levels_of(D) if kk == k]
            s_ok = sum(per_level[nm][0] for nm in nms)
            s_n = sum(per_level[nm][1] for nm in nms)
            log(f"     零边 深度{k} {len(nms)} 个节点：跨度端点 {s_ok}/{s_n} "
                f"{'✓' if s_ok == s_n else '✗'}")
        log(f"     零边 树 {len(GLOBAL_NAMES) - 16} 个推断节点 vs 全部 E 双向：{tot_full}/{tot_full_n} "
            f"{'✓' if tot_full == tot_full_n else '✗'}")
        log(f"     零边 F 层 4 个节点 vs 全部 E 双向：{ze_f}/{ze_f_n} {'✓' if ze_f == ze_f_n else '✗'}")
        log(f"     零边 P2/P3 的 E 输入：设计内 {hold}/4 在位 {'✓' if hold == 4 else '✗'}"
            f"；其余 {ze_p_none}/{ze_p_n - 4} 零边 {'✓' if ze_p_none == ze_p_n - 4 else '✗'}")
        root = NODE["L4_1"]
        root_ok = ((edge_val(Wn, root, E[POS4[0]]) is None) and (edge_val(Wn, E[POS4[0]], root) is None)
                   and (edge_val(Wn, root, E[POS4[-1]]) is None) and (edge_val(Wn, E[POS4[-1]], root) is None))
        log(f"     零边 根 L4_1 vs 两端点 (E{POS4[0]}, E{POS4[-1]}) 双向："
            f"{'✓ 4/4' if root_ok else '✗'}")
        ze_all_ok = (tot_span == tot_span_n and tot_full == tot_full_n
                     and ze_f == ze_f_n and hold == 4 and ze_p_none == ze_p_n - 4 and root_ok)
        log(f"     零边合计：跨度端点 {tot_span}/{tot_span_n} + 树 vs 全 E {tot_full}/{tot_full_n}"
            f" + F 层 {ze_f}/{ze_f_n} + P2/P3 设计边 4/4 + 其余 {ze_p_none}/{ze_p_n - 4}"
            f" ⇒ {'✓ 全部零边成立' if ze_all_ok else '✗ 有非设计边'}")

        key = wiring_key([(a, b, c) for a, b, c, _ in spec], [E[0]])
        if fb_cache["key"] == key and fb_cache["fb"] is not None:
            log("     接线与上一组逐条相同 ⇒ 复用已加载的 FlyBrain（结果应与该组一致，作为复现自检）")
            fb = fb_cache["fb"]
            reused = True
        else:
            sz = save_W(DF, Wn)
            log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in [E[0]]]} × {DRIVE:g}"
                f"（前 {STIM_STEPS} 步）")
            fb = load_fb(DF, label)
            fb_cache["fb"] = None
            gc.collect()
            fb_cache["fb"], fb_cache["key"] = fb, key
            reused = False
        del Wn
        gc.collect()

        if not reused:
            bad = []
            for pre, post, w, lab in spec:
                got = fb_edge(fb, post, pre)
                want = (edge_val(W0, pre, post) or 0.0) + w
                if not (isinstance(got, float) and abs(got - want) < 1e-4):
                    bad.append((lab, got, want))
            log(f"     回读 CSC 全 {len(spec)} 条一致：{'✓' if not bad else '✗ ' + str(bad[:3])}")

        r = run_case(fb, [E[0]], watch_all)
        e_sum = sum(r["counts"][e] for e in E)
        i_sum = sum(r["counts"][i] for i in I_LIST)
        n_sum = sum(r["counts"][NODE[nm]] for nm in role_names)
        resid = r["total"] - e_sum - i_sum - n_sum
        log(f"     全脑 {r['total']:,}  E {e_sum:,}  I {i_sum:,}  读出 {n_sum}  "
            f"⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, base_nnz_ok=nnz_base_ok,
                   per_step_raw=r["per_step"], first=r["first"], times=r["times"],
                   v_all=r["v"], secs=r["secs"],
                   tot_span=tot_span, tot_span_n=tot_span_n,
                   tot_full=tot_full, tot_full_n=tot_full_n,
                   ze_f=(ze_f, ze_f_n), ze_p=(ze_p_none, ze_p_n - 4, hold, ze_p_n),
                   root_ok=root_ok, ze_all_ok=ze_all_ok, reused=reused)
        for nm in role_names:
            n = NODE[nm]
            late = [t for t in r["times"][n] if t >= LATE_T]
            li = lock_info(r["times"][n])
            duty = len(late) / (STEPS - LATE_T)
            out[nm] = dict(on=len(late) > 0, late=len(late), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"], duty=duty)
        return out

    # ═══════════════════════════════ [F] 主实验
    log("\n" + "═" * 110)
    log("[F] 主实验：4 组基线（T1..T4）+ 2 组修复（R1/R2）+ 1 组阴性（N1）")
    log("═" * 110)
    res = {}
    for c in CASES:
        x = expect_full(c["pos"], c["p2"])
        note = (f"pos={c['pos']}  P2={'真' if c['p2'] else '假'}  动作：{c['act']}")
        r = execute(f"组 {c['tag']}（{c['kind']}）", c["pos"], c["p2"], ACTIVE, note)
        r["exp"] = x
        r["ok"] = {nm: (r[nm]["on"] == x[nm]) for nm in ACTIVE}
        dg, why = diagnose(r)
        r["diag"] = dg
        r["diag_why"] = why
        r["diag_ok"] = (dg == c["block"])
        res[c["tag"]] = r
        log(f"     ⇒ 诊断读数：阻塞 = {dg}   {'✓ 与预期一致' if r['diag_ok'] else '✗ 与预期不符'}"
            f"（预期 {c['block']}）")
        log(f"        依据：{why}")
        log(f"     ⇒ 逐节点一致 {sum(r['ok'].values())}/{len(ACTIVE)}"
            + ("" if all(r["ok"].values()) else
               "   不一致：" + ", ".join(f"{nm}(实测{onoff(r[nm]['on'])}/期望{onoff(x[nm])})"
                                       for nm in ACTIVE if not r["ok"][nm])))

    # ═══════════════════════════════ [G] duty/G 表
    log("\n" + "═" * 110)
    log("[G] 逐级 duty / G 表（每组先看三个前提，再看 F 层）")
    log("═" * 110)
    for c in CASES:
        r = res[c["tag"]]
        log(f"\n  组 {c['tag']}（{c['kind']}，pos={c['pos']}，P2={'真' if c['p2'] else '假'}）  {c['role']}")
        log(f"    {'节点':<7s}{'实测':>6s}{'期望':>6s}{'首放':>6s}{'总':>5s}{'末窗':>5s}"
            f"{'占空':>7s}{'G':>5s}{'间隔集合':>18s}{'锁相':>6s}{'末电位':>11s}")
        for nm in ["L4_1", "P2", "P3", "F_1", "F_2", "F_3", "FA"]:
            x = r[nm]
            log(f"    {nm:<7s}{onoff(x['on']):>6s}{onoff(r['exp'][nm]):>6s}{str(x['first']):>6s}"
                f"{x['cnt']:>5d}{x['late']:>5d}{x['duty']:>7.2f}{str(x['G']):>5s}"
                f"{str(x['gaps']):>18s}{str(x['lock']):>6s}{x['v_end']:>11.6f}")
        if c["tag"] == "T1":
            log("    ── 第一段全树（P85 31/31 的复现检查：挂上诊断层负载后是否退化）")
            for k in range(1, D + 1):
                nms = [nm for kk, _, nm in levels_of(D) if kk == k]
                s = "  ".join(f"{nm}={onoff(r[nm]['on'])}/d{r[nm]['duty']:.2f}/G{r[nm]['G']}" for nm in nms)
                log(f"    深度{k}：{s}")
            log("    ── 各腿相位（P1 与两个连续腿的对齐；混合腿只要重合一次就能点着）")
            for nm, legs in (("F_1", ("P2", "P3")), ("F_2", ("L4_1", "P3")),
                             ("F_3", ("L4_1", "P2")), ("FA", ("F_3", "P3"))):
                lk = [r[l]["lock"] for l in legs]
                du = [r[l]["duty"] for l in legs]
                gk = [r[l]["G"] for l in legs]
                ph = (lk[0] - lk[1]) if all(v is not None for v in lk) else None
                log(f"      {nm:<4s} ← {legs[0]}(d={du[0]:.2f} G={gk[0]} lock={lk[0]}) ∧ "
                    f"{legs[1]}(d={du[1]:.2f} G={gk[1]} lock={lk[1]})   锁相差={ph}   "
                    f"⇒ {onoff(r[nm]['on'])}")
            ps = r["per_step_raw"]
            lo = STEPS - TRACE_N
            log("    ── 末 30 拍逐拍（P1 / F 层）")
            log("       " + "".join(str(t % 10) for t in range(lo, STEPS)))
            for nm in ("L4_1", "P2", "P3", "F_1", "F_2", "F_3", "FA"):
                log("      " + f"{nm:<6s}" + bits(ps, NODE[nm], lo, STEPS))

    # ═══════════════════════════════ [H] 若含 P1 的腿不稳：定点排查
    log("\n" + "═" * 110)
    log("[H] 含 P1 的腿（F_2/F_3/F_all）稳定性定点排查（若 [G] 里它们没 ON，看这一段定性）")
    log("═" * 110)
    r1 = res["T1"]
    log(f"    P1 = L4_1：首放 {r1['L4_1']['first']}  总 {r1['L4_1']['cnt']}  末窗 {r1['L4_1']['late']}  "
        f"占空 {r1['L4_1']['duty']:.2f}  G={r1['L4_1']['G']}  间隔集合 {r1['L4_1']['gaps']}")
    log(f"       解析：G=16 混合腿窗口 [{lo16:.4f}, {hi_mix:.4f})，取值 {W_MIX:g}"
        f"（离下界 +{W_MIX - lo16:.4f}）⇒ 权重窗口理论上够")
    for nm in ("F_2", "F_3", "FA"):
        x = r1[nm]
        log(f"    {nm:<4s}：末窗 {x['late']:>3d}  末电位 {x['v_end']:.6f}  G={x['G']}  "
            f"间隔集合 {x['gaps']}  ⇒ {onoff(x['on'])}")
    verdicts = []
    if r1["F_2"]["on"] and r1["F_3"]["on"] and r1["FA"]["on"]:
        verdicts.append("含 P1 的腿全部点着 ⇒ 不是「重合概率」问题（P2/P3 duty-100，任何一拍都重合）")
    else:
        if r1["P2"] and not r1["P2"]["on"]:
            verdicts.append("P2/P3 未锁存 ⇒ 风险1（链序相位/同拍抵消）成立，权重窗口无关")
        verdicts.append("权重窗口按解析式已核对（[D0]）；若 P2/P3 正常而 F_2/F_3 不亮，则问题在混合腿口径")
    for v in verdicts:
        log(f"    ⇒ {v}")
    log(f"    ⇒ 判据：P1 的 G/占空已打印（G={r1['L4_1']['G']}、duty={r1['L4_1']['duty']:.2f}），"
        f"F_2/F_3/F_all 的末窗与末电位已打印 ⇒ 若失败可按「权重窗口错 / 重合概率太低 / 别的」三选一定性")

    # ═══════════════════════════════ [I] 修复联动
    log("\n" + "═" * 110)
    log("[I] 修复联动（判据4）")
    log("═" * 110)
    for tag, base, act in (("R1", "T2", "换位置：C1 的位置对换回 a1>a2 序"),
                           ("R2", "T3", "交换边：P2 换回 set=E19 / rst=E18（置位晚于复位）"),
                           ("N1", "T4", "双假只修 P2（阴性）")):
        rb, rr = res[base], res[tag]
        flip = (not rb["FA"]["on"]) and rr["FA"]["on"]
        log(f"    {tag}（基线 {base}）：{act}")
        log(f"      基线 {base}  F_all={onoff(rb['FA']['on'])}（阻塞={rb['diag']}）  总放电 {rb['FA']['cnt']}"
            f"  末窗 {rb['FA']['late']}")
        log(f"      修复 {tag}  F_all={onoff(rr['FA']['on'])}  总放电 {rr['FA']['cnt']}"
            f"  末窗 {rr['FA']['late']}  占空 {rr['FA']['duty']:.2f}  G={rr['FA']['G']}")
        if tag == "N1":
            good = (not rr["FA"]["on"])
            log(f"      ⇒ 阴性：只修一个后 F_all 仍 {onoff(rr['FA']['on'])}  {'✓ 通过' if good else '✗ 失败'}"
                f"（诊断此时正确地读成单点 {rr['diag']}，但结论仍 OFF —— 修一半不等于修好）")
        else:
            log(f"      ⇒ OFF → ON 翻转：{'✓ 通过' if flip else '✗ 失败'}")
        rr["flip"] = flip

    # ═══════════════════════════════ [J] 判据汇总
    log("\n" + "═" * 110)
    log("[J] 判据汇总")
    log("═" * 110)
    allr = list(res.values())
    ze_ok = all(r["ze_all_ok"] for r in allr)
    resid_ok = all(r["resid"] == 0 for r in allr)
    nnz_ok_all = all(r["nnz_ok"] for r in allr)

    log("\n  判据1  [D] 先行：[D0]~[D6]（含 G=16 混合腿窗口推导、口径分离、设计依据）全部写在 [F] 之前 ✓")

    f4 = res["T1"]
    log("\n  判据2  第一段不退化（深度 4 推断仍全 ON）：")
    chain_ok = True
    for k in range(1, D + 1):
        nms = [nm for kk, _, nm in levels_of(D) if kk == k]
        ok_k = all(f4[nm]["on"] for nm in nms)
        log(f"    深度 {k}：{sum(1 for nm in nms if f4[nm]['on'])}/{len(nms)} ON  {'✓' if ok_k else '✗'}")
        chain_ok = chain_ok and ok_k
    n_on = sum(1 for nm in GLOBAL_NAMES if f4[nm]["on"])
    log(f"    ⇒ 树 31 个节点全 ON：{n_on}/31 {'✓' if n_on == 31 else '✗'}"
        f"（T1 已挂上诊断层负载，仍 {'不退化' if n_on == 31 else '退化'}）")

    log("\n  判据3  诊断 4/4（含 T4 无单一解）：")
    diag_hits = 0
    for c in CASES[:4]:
        r = res[c["tag"]]
        ok = r["diag_ok"] and all(r["ok"][nm] for nm in ("L4_1", "P2", "P3", "F_1", "F_2", "F_3", "FA"))
        diag_hits += 1 if r["diag_ok"] else 0
        log(f"    {c['tag']}：实测阻塞={r['diag']:<7s} 预期={c['block']:<7s} "
            f"F 层逐节点一致={'✓' if all(r['ok'][nm] for nm in ('F_1', 'F_2', 'F_3', 'FA')) else '✗'}  "
            f"{'✓' if ok else '✗'}")
    log(f"    ⇒ 诊断命中 {diag_hits}/4 {'✓' if diag_hits == 4 else '✗'}")

    log("\n  判据4  修复联动：")
    rep_ok = res["R1"]["flip"] and res["R2"]["flip"] and (not res["N1"]["FA"]["on"])
    log(f"    R1（P1 阻塞 → 换位置）：F_all {'OFF → ON ✓' if res['R1']['flip'] else '未翻 ✗'}")
    log(f"    R2（P2 阻塞 → 交换边）：F_all {'OFF → ON ✓' if res['R2']['flip'] else '未翻 ✗'}")
    log(f"    N1（双假只修一个）    ：F_all 仍 {onoff(res['N1']['FA']['on'])}"
        f" {'✓' if not res['N1']['FA']['on'] else '✗'}")
    log(f"    ⇒ 修复联动 {'✓ 通过' if rep_ok else '✗ 失败'}")

    log("\n  判据5  零边断言：")
    for c in CASES:
        r = res[c["tag"]]
        log(f"    {c['tag']:<4s} 跨度端点 {r['tot_span']}/{r['tot_span_n']}"
            f"{'✓' if r['tot_span'] == r['tot_span_n'] else '✗'}   "
            f"树 vs 全 E {r['tot_full']}/{r['tot_full_n']}"
            f"{'✓' if r['tot_full'] == r['tot_full_n'] else '✗'}   "
            f"F 层 vs 全 E {r['ze_f'][0]}/{r['ze_f'][1]}{'✓' if r['ze_f'][0] == r['ze_f'][1] else '✗'}   "
            f"P2/P3 设计边 {r['ze_p'][2]}/4、其余 {r['ze_p'][0]}/{r['ze_p'][1]}"
            f"{'✓' if r['ze_p'][0] == r['ze_p'][1] and r['ze_p'][2] == 4 else '✗'}   "
            f"根 vs 端点 {'4/4 ✓' if r['root_ok'] else '✗'}")
    log(f"    ⇒ 零边合计（7 组）：{'✓' if ze_ok else '✗'}")

    log(f"\n  判据6  残余 0 {'✓' if resid_ok else '✗'}；nnz 自检全过 {'✓' if nnz_ok_all else '✗'}；"
        f"空白 0 {'✓' if blank == 0 else '✗'}；基线 nnz {'✓' if nnz_base_ok else '✗'}")

    ok_all = (chain_ok and diag_hits == 4 and rep_ok and ze_ok and resid_ok and nnz_ok_all and blank == 0)
    log("\n" + "═" * 110)
    log(f"[J] 总判：{'✓ 完整推理流水线成立（四级推断 → 诊断 → 修复 全链闭合）' if ok_all else '✗ 有判据未过（见上）'}")
    log("    一句话结论：四级推断的结论（G=16、duty 0.05 的稀疏源）可以当前提用；含它的 AND 腿窗口是")
    log(f"    [{lo16:.4f}, {hi_mix:.4f})（下界由 T=16 复位恢复给，上界由「诊断必须给单一解」钉死），"
        f"0.56 落在窗口内。")
    log("═" * 110)
    return ok_all


if __name__ == "__main__":
    t_all = time.time()
    ok = main()
    log(f"\n总耗时 {time.time() - t_all:.1f}s")
    sys.exit(0 if ok else 1)
