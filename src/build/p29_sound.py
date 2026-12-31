"""P29：传递性推理的 soundness 扩容 —— 5 个 ON 样本 + 2 个诱饵组，共 9 组

P28 的局限
----------
P28 只测出 1 个 X3=ON 的样本（a=12 b=7 c=2）。1 个样本无法支撑「结论永远可靠」
（soundness）这种全称主张，更无法排除「诱饵组也被判 ON」这种假阳性。

本次要回答的问题
----------------
    1  soundness：X3 判 ON 的每一组，a>c 必须为真 —— 预期 5 个 ON 样本（A–E）
    2  诱饵组：G(12,10,11)、I(12,8,10) 的 a>c 为真，但前提不足（b>c 假），
       ⇒ X3 必须 OFF。不许「碰巧对的结论」。
    3  X3 末窗 ⟺ (X1 且 X2)：9/9
    4  X1、X2 各自与前提一致：9/9（前提层失真比结论错更严重）
    5  链外残余 = 0；6 nnz 自检；7 X3 与全 20 个 E 双向零边

机制（P25–P28 已验证，方向 W[post, pre]）
-----------------------------------------
    比较器：W[X,E_set]=+60（置位）  W[X,E_rst]=−60（复位）  W[X,X]=+30（自持）
      ⇒ X 末窗(t>=200)放电 = ON；极性 ON ⟺ E_set 比 E_rst 索引更大（脉冲更晚到）
            因为 +60 后到 ⇒ 自持上线；−60 后到 ⇒ v 被打进负值约 6 拍爬不回来
    AND：W[X3,X1]=W[X3,X2]=+0.103，无自持（单路 v_ss=0.9428 不过阈，双路 1.1130 过阈）
    读法：只看末窗 t>=200；stim 只在前 150 步加在 E0；gain=0.3；噪声关

组表（位置全部取稳态段 index>=3，避开 E0–E2 的成对脉冲）
------------------------------------------------------
    组  a   b   c   X1(a>b) X2(b>c) X3期望 a>c真值 类型
    A  12  11  10   ON      ON      ON     真      ON 样本（相邻）
    B  14  13  12   ON      ON      ON     真      ON 样本（相邻）
    C  10   9   8   ON      ON      ON     真      ON 样本（相邻）
    D  12  10   8   ON      ON      ON     真      ON 样本（跨步 Δ2）
    E  14   9   5   ON      ON      ON     真      ON 样本（大跨步 Δ5/Δ4）
    F   8   9  10   OFF     OFF     OFF    假     反向
    G  12  10  11   ON      OFF     OFF    真     ★诱饵：a>c 真但前提不足
    H  11  10  12   ON      OFF     OFF    假     反向跨步
    I  12   8  10   ON      OFF     OFF    真     ★诱饵：b<c 但 a>c

硬约束：一次运行到底；不调参搜索；只写本脚本/本日志/新建 data/fly-data-sound；
        数据只从 data/fly-data-depth20 复制；跑完还原 weights.npz 使交付态 = 标准配置；
        不改 docs；不 commit。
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
D20 = os.path.join(ROOT, "data", "fly-data-depth20")        # 原件（只读，唯一复制来源）
DSND = os.path.join(ROOT, "data", "fly-data-sound")         # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p29_sound.log")

STEPS = 300
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0             # E_set → X
W_RST = -60.0            # E_rst → X
W_SELF = 30.0            # X → X
W_AND = 0.103            # P26 标定：单路不过阈，双路过阈

BASE_NNZ = 25582997      # depth20 = 基线 25,582,938 + 19 链 + 40 抑制
CELL_TYPE = "KCab"

TRACE_HEAD = 30
TRACE_TAIL = 30
LATE_LO = 200

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 组表：(tag, a, b, c, 给定 X1, 给定 X2, 给定 X3, 给定 a>c, 类型说明)
MTX = [
    ("A", 12, 11, 10, True,  True,  True,  True,  "ON 样本（相邻 Δ1）"),
    ("B", 14, 13, 12, True,  True,  True,  True,  "ON 样本（相邻 Δ1）"),
    ("C", 10,  9,  8, True,  True,  True,  True,  "ON 样本（相邻 Δ1）"),
    ("D", 12, 10,  8, True,  True,  True,  True,  "ON 样本（跨步 Δ2）"),
    ("E", 14,  9,  5, True,  True,  True,  True,  "ON 样本（大跨步 Δ5/Δ4）"),
    ("F",  8,  9, 10, False, False, False, False, "反向"),
    ("G", 12, 10, 11, True,  False, False, True,  "★诱饵：a>c 真但前提不足"),
    ("H", 11, 10, 12, True,  False, False, False, "反向跨步"),
    ("I", 12,  8, 10, True,  False, False, True,  "★诱饵：b<c 但 a>c"),
]
ON_SAMPLES = ["A", "B", "C", "D", "E"]
DECOYS = ["G", "I"]

_fh = None


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)
    if _fh is not None:
        _fh.write(msg + "\n")
        _fh.flush()


def hr(ch="=", n=106):
    log(ch * n)


def read_W(dir_path):
    """读 weights.npz（CSR，行 = post）。用 with 关文件，避免 Windows WinError 32。"""
    p = os.path.join(dir_path, "weights.npz")
    with open(p, "rb") as fh:
        W = sparse.load_npz(fh).tocsr()
    W.sum_duplicates()
    W.sort_indices()
    return W


def save_W(dir_path, W):
    p = os.path.join(dir_path, "weights.npz")
    sparse.save_npz(p, W.tocsr(), compressed=False)
    return os.path.getsize(p)


# ────────────────────────────────────────────────────────── 边操作（W 行 = post）
def edge_pos(W, pre, post):
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None, None
    k = s + int(hit[0])
    return k, float(W.data[k])


def edge_val(W, pre, post):
    return edge_pos(W, pre, post)[1]


def add_edges(W, edges):
    """edges: [(pre, post, weight)]，语义 W[post, pre] += weight。"""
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
        f"gain={fb.gain:g}  decay={float(fb.decay):.6f}  tonic={float(fb.tonic):.4f}  "
        f"噪声 {fb.noise_amp:g}/{fb.noise_hz:g}")
    return fb


def fb_edge(fb, post, pre):
    """读 FlyBrain 内部 W[post, pre]。⚠ fb.indices/fb.indptr 是 CSC（列 = pre）。"""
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


def median_gap(ts):
    if len(ts) < 2:
        return None
    g = np.diff(np.asarray(ts, dtype=np.int64))
    return float(np.median(g))


def bitset_row(per_step, node, lo, hi):
    return "".join("█" if i < len(per_step) and node in per_step[i] else "·" for i in range(lo, hi))


def train_stats(ts, lo=LATE_LO, hi=STEPS):
    w = [t for t in ts if lo <= t < hi]
    n = len(w)
    span = hi - lo
    return dict(n=n, duty=(n / span if span else 0.0), gap=median_gap(w),
                med=(float(np.median(w)) if w else None), ts=w)


def trace(r, name, nodes):
    ps = r["per_step"]
    lo_h, hi_h = 0, TRACE_HEAD
    lo_t, hi_t = STEPS - TRACE_TAIL, STEPS
    log(f"    {name}")
    log("      头 " + "".join(f"{t % 10}" for t in range(lo_h, hi_h)))
    for nm, n in nodes:
        log(f"      {nm:<4s}" + bitset_row(ps, n, lo_h, hi_h))
    log("      尾 " + "".join(f"{t % 10}" for t in range(lo_t, hi_t)))
    for nm, n in nodes:
        log(f"      {nm:<4s}" + bitset_row(ps, n, lo_t, hi_t))


# ────────────────────────────────────────────────────────── 仿真
def run_case(fb, stim, watch, gain=GAIN, steps=STEPS, stim_steps=STIM_STEPS, drive=DRIVE):
    fb.gain = float(gain)
    fb.reset(seed=11)
    watch = list(watch)
    counts = defaultdict(int)
    first = defaultdict(lambda: None)
    times = defaultdict(list)
    tot_step = []
    per_step = []
    total = 0
    wset = set(watch)
    t0 = time.time()
    for t in range(steps):
        if stim is not None and t < stim_steps:
            fb.stimulate(np.asarray([stim], dtype=np.int64), drive)
        fired = np.asarray(fb.step()).ravel()
        n_f = int(fired.size)
        total += n_f
        tot_step.append(n_f)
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
    return dict(total=total, counts=counts, first=first, times=times,
                tot_step=tot_step, per_step=per_step, secs=time.time() - t0)


# ────────────────────────────────────────────────────────── 接线
def build_case(W_base, edges):
    detail = []
    spec = []
    for pre, post, w, tag in edges:
        k, old = edge_pos(W_base, pre, post)
        detail.append((tag, pre, post, old, w, (old or 0.0) + w))
        spec.append((pre, post, w))
    W_new = add_edges(W_base, spec)
    return W_new, detail


def expected_nnz(W_base, spec):
    pairs = {(post, pre) for pre, post, w in spec}
    new = 0
    for post, pre in pairs:
        if edge_val(W_base, pre, post) is None:
            new += 1
    return new


def x3_path_audit(W, X3, tag, detail_lines=True):
    """逐条查询 X3 与链上每个 E 的双向边；返回 (总边数, 每条读数)。"""
    n_edge = 0
    key = []
    for i, e in enumerate(E):
        a1 = edge_val(W, e, X3)     # E → X3
        a2 = edge_val(W, X3, e)     # X3 → E
        if a1 is not None or a2 is not None:
            n_edge += 1
            if detail_lines:
                log(f"        ✗ {tag}: X3 与 E{i}(#{e}) 存在边  W[X3,E{i}]={a1}  W[E{i},X3]={a2}")
        key.append((i, e, a1, a2))
    return n_edge, key


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    try:
        _fh = open(LOG_PATH, "w", encoding="utf-8")
    except PermissionError:
        alt = os.path.join(ROOT, "results", "p29_sound_run2.log")
        log(f"[警告] {LOG_PATH} 被占用，改写 {alt}")
        _fh = open(alt, "w", encoding="utf-8")

    t_start = time.time()
    hr("═")
    log("P29  传递性 soundness 扩容：5 个 ON 样本（A–E）+ 2 个诱饵组（G、I），共 9 组")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")
    log("P28 只拿到 1 个 X3=ON 样本，无法验证「X3 ON ⇒ a>c 真」这种全称主张。")
    log("本次把 ON 样本扩到 5 个，并加两个「a>c 恰好为真但前提不足」的诱饵组：")
    log("    诱饵组 X3 必须 OFF —— 不许靠运气把结论说对。")

    # ─────────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-sound（唯一复制来源：data/fly-data-depth20 原件）")
    log("    不复制 fly-data-res/trans/and/compare（都含已接线或剪边写回）")
    if os.path.isdir(DSND):
        for _ in range(5):
            try:
                shutil.rmtree(DSND)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-sound")
    os.makedirs(DSND, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DSND, fn))
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DSND, fn)) / 1e6:8.1f} MB  ✓")
    with open(os.path.join(D20, "weights.npz"), "rb") as fa, \
            open(os.path.join(DSND, "weights.npz"), "rb") as fb_:
        same = fa.read() == fb_.read()
    log(f"    与 depth20 逐字节相同：{'✓' if same else '✗'}")
    W0_nnz_check = read_W(DSND).nnz
    log(f"    重量 nnz = {W0_nnz_check:,}  "
        f"{'✓ 等于 BASE_NNZ' if W0_nnz_check == BASE_NNZ else '✗ 与 BASE_NNZ 不符'}")
    if W0_nnz_check != BASE_NNZ:
        log("    ✗ 数据基线不符，终止（不做任何自动修补）")
        hr("═")
        _fh.close()
        _fh = None
        return False

    # ─────────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链与 I 回路（CSR 读）")
    t0 = time.time()
    W0 = read_W(DSND)
    log(f"    读盘 {time.time() - t0:.1f}s   W {W0.shape[0]:,}×{W0.shape[1]:,}   nnz={W0.nnz:,}  "
        f"（depth20 已知 {BASE_NNZ:,}）  {'✓' if W0.nnz == BASE_NNZ else '✗'}")
    log(f"    data dtype={W0.data.dtype}  indices dtype={W0.indices.dtype}")

    log("\n    [A1] 链 19 条 +30（W[E(i+1), E(i)] = +30，CSR 读）")
    ok_chain = True
    for i in range(len(E) - 1):
        v = edge_val(W0, E[i], E[i + 1])
        if v is None or abs(v - CHAIN_W) > 1e-3:
            ok_chain = False
            log(f"        ✗ E{i}→E{i+1} 读到 {v}")
    log(f"        19/19 链边 = +30：{'✓' if ok_chain else '✗'}")
    log(f"    反向控制（不该有 +30）：W[E1, E0] = {edge_val(W0, E[1], E[0])}  "
        f"W[E0, E19] = {edge_val(W0, E[19], E[0])}")

    log("\n    [A2] 抑制回路 40 条（E→I +40 / I→E −40）")
    ok_inh = True
    for i in range(len(E)):
        a = edge_val(W0, E[i], I_LIST[i])
        b = edge_val(W0, I_LIST[i], E[i])
        if a is None or b is None or abs(a - W_EI) > 1e-3 or abs(b - W_IE) > 1e-3:
            ok_inh = False
            log(f"        ✗ I{i}=#{I_LIST[i]} 读到 E→I={a}  I→E={b}")
    log(f"        20 对 E↔I 全对：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────────── [B] 选读出节点
    log("\n[B] 选读出节点（cell_type=KCab，与 E、I 无原生边，互相无原生边）")
    with np.load(os.path.join(DSND, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    log(f"    cell_type={CELL_TYPE} 共 {len(members):,} 个")
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)

    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    cand, n_clash = [], 0
    for cc in members.tolist():
        if cc in banned or "sensory" in str(superclass[cc]):
            continue
        clash = False
        for e in chain_nodes:
            if edge_val(W0, e, cc) is not None or edge_val(W0, cc, e) is not None:
                clash = True
                break
        if edge_val(W0, cc, cc) is not None:
            clash = True
        if clash:
            n_clash += 1
            continue
        cand.append(cc)
    log(f"    剔除与链有原生边/原生自接边 {n_clash:,} 个；合格候选 {len(cand):,} 个")
    cand.sort(key=lambda c: (int(out_deg[c]), int(in_deg[c]), c))
    log(f"    {'候选':>9s}{'out_deg':>9s}{'in_deg':>8s}{'cell_type':>10s}{'superclass':>22s}")
    for c in cand[:6]:
        log(f"    #{c:<8d}{int(out_deg[c]):>9d}{int(in_deg[c]):>8d}"
            f"{str(cell_type[c]):>10s}{str(superclass[c]):>22s}")

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    picked = []
    for c in cand:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == 3:
            break
    if len(picked) < 3:
        log("    ✗ 合格候选不足 3 个，终止")
        hr("═")
        _fh.close()
        _fh = None
        return False
    XB1, XB2, XB3 = int(picked[0]), int(picked[1]), int(picked[2])
    log(f"    ⇒ X1=#{XB1}(in_deg={int(in_deg[XB1])} out_deg={int(out_deg[XB1])})  "
        f"X2=#{XB2}(in_deg={int(in_deg[XB2])} out_deg={int(out_deg[XB2])})  "
        f"X3=#{XB3}(in_deg={int(in_deg[XB3])} out_deg={int(out_deg[XB3])})")
    log(f"    三者互相原生边：{free_between(XB1, XB2)} / {free_between(XB1, XB3)} / "
        f"{free_between(XB2, XB3)}（True = 无原生边）")
    log(f"    原生自接边：X1 {edge_val(W0, XB1, XB1)}  X2 {edge_val(W0, XB2, XB2)}  "
        f"X3 {edge_val(W0, XB3, XB3)}（None = 无，故 X3 天然不带自持）")

    # ─────────────────────────────────── [C] 首批加载 + CSC 金标准
    log("\n[C] 首批加载 FlyBrain（未接线），fb 内部 CSC 读法金标准自检（先于任何接线）")
    fb = load_fb(DSND, "depth20-orig")
    ok_csc = True
    for i in range(3):
        v = fb_edge(fb, E[i + 1], E[i])
        if not isinstance(v, float) or abs(v - CHAIN_W) > 1e-3:
            ok_csc = False
            log(f"        ✗ fb_edge(post=E{i+1}, pre=E{i}) = {v}")
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +30 三次：{'✓' if ok_csc else '✗'}")
    log(f"        反向对照 fb_edge(post=E0, pre=E1) = {fb_edge(fb, E[0], E[1])}（应为 None）")

    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步（未接线、gain={GAIN}）：全脑放电 = {blank:,}  "
        f"{'✓ 基线静默' if blank == 0 else '⚠ 基线不静默'}")

    decay = float(fb.decay)
    tonic = float(fb.tonic)
    v_rest = tonic / (1 - decay)
    log(f"        解析：v ← v*decay + gain*ΣW + tonic；decay={decay:.6f} tonic={tonic:.4f}")
    log(f"              v_rest = {v_rest:.6f}；每单位突触输入贡献 {GAIN / (1 - decay):.4f}")
    log(f"              自持 +{W_SELF:g} ⇒ 每拍 +{GAIN * W_SELF:.2f}（远大于阈 1.0，一旦点火即永久）")
    log(f"              复位 {W_RST:g} ⇒ 每拍 {GAIN * W_RST:.2f}，从 v=0 被踢到 "
        f"{GAIN * W_RST + tonic:.2f} 后需约 "
        f"{int(np.ceil(np.log((1 - GAIN * W_RST - tonic) / (-GAIN * W_RST - tonic)) / -np.log(decay)))} 拍爬回阈")
    log(f"              AND {W_AND:g} ⇒ 单路 v_ss={v_rest + GAIN * W_AND / (1 - decay):.4f}（阈 1.0，不过）")
    log(f"                          双路 v_ss={v_rest + GAIN * 2 * W_AND / (1 - decay):.4f}（过阈）")
    del fb
    gc.collect()

    # ─────────────────────────────────── 通用执行器
    watch_B = E + list(I_LIST) + [XB1, XB2, XB3]
    results = {}

    def execute(label, edges, watch, nodes, note="", audit_node=None, expect=None):
        """edges: [(pre, post, w, human)]；nodes: [(nm, node)] 读出集合"""
        log(f"\n  ── {label}" + (f"    {note}" if note else ""))
        for pre, post, w, lab in edges:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<44s} W[{post}, {pre}] += {w:+g}"
                f"   原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_nnz(W0, [(a, b, c) for a, b, c, _ in edges])
        Wn, _detail = build_case(W0, edges)
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        n_zero = int((Wn.data == 0).sum())
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}   （0 值边 {n_zero}）  Δ={Wn.nnz - BASE_NNZ:+d}")
        n_path = None
        n_fb = None
        if audit_node is not None:
            n_path, _key = x3_path_audit(Wn, audit_node, f"{label} 接线后")
            log(f"     X3 与全 20 个 E 的双向边数 = {n_path}  "
                f"{'✓ 无边' if n_path == 0 else '✗ 有边'}")
        sz = save_W(DSND, Wn)
        log(f"     写盘 weights.npz {sz / 1e6:.1f} MB")
        del Wn
        gc.collect()

        fb = load_fb(DSND, label)
        bad = 0
        for pre, post, w, lab in edges:
            v = fb_edge(fb, post, pre)
            if not isinstance(v, float) or abs(v - w) > 1e-3:
                bad += 1
                log(f"     ✗ 回读 CSC W[{post}, {pre}] = {v}（应为 {w:+g}）")
        log(f"     回读 CSC {len(edges)}/{len(edges)} 条边 = {'✓' if bad == 0 else f'✗ {bad} 条不符'}")
        if audit_node is not None:
            n_fb = sum(1 for e in E
                       if fb_edge(fb, audit_node, e) is not None or fb_edge(fb, e, audit_node) is not None)
            log(f"     fb 内 X3 与全 20 个 E 的双向边数 = {n_fb}  "
                f"{'✓ 无边（X3 只能通过 X1/X2 获得信息）' if n_fb == 0 else '✗ 有边'}")

        r = run_case(fb, E[0], watch)
        e_counts = [r["counts"][e] for e in E]
        i_sum = sum(r["counts"][i] for i in I_LIST)
        x_sum = sum(r["counts"][n] for _nm, n in nodes)
        resid = r["total"] - sum(e_counts) - i_sum - x_sum
        on = {n: len([t for t in r["times"][n] if t >= LATE_LO]) > 0 for _nm, n in nodes}
        v_end = {n: float(np.asarray(fb.v[n]).ravel()[0]) for _nm, n in nodes}
        log(f"     全脑 {r['total']:,}  链上 E {sum(e_counts):,}  I {i_sum:,}  "
            f"读出 {x_sum}  ⇒ 链外残余 {resid:,}  {'✓' if resid == 0 else '✗'}   耗时 {r['secs']:.1f}s")
        gaps = [r["first"][E[i + 1]] - r["first"][E[i]] for i in range(len(E) - 1)
                if r["first"][E[i]] is not None and r["first"][E[i + 1]] is not None]
        log(f"     E 首放 t = {[r['first'][e] for e in E]}")
        log(f"     每跳延迟 = {sorted(set(gaps)) if gaps else '—'}  （共 {len(gaps)} 跳）")
        for nm, n in nodes:
            late = [t for t in r["times"][n] if t >= LATE_LO]
            log(f"     {nm:<4s}：首放 t={r['first'][n]}  总放电 {r['counts'][n]:>4d}  "
                f"末窗(t≥{LATE_LO}) {len(late):>3d}  末电位 {v_end[n]:.6f}  "
                f"中位周期 {median_gap(r['times'][n])}  序列 {compress_ranges(r['times'][n])}")
        if expect is not None:
            log("     ⇒ 末窗判定 " + "  ".join(
                f"{nm} {'ON ' if on[n] else 'OFF'}(期望 {'ON ' if expect[nm] else 'OFF'})"
                f" {'✓' if on[n] == expect[nm] else '✗'}" for nm, n in nodes))
        out = dict(label=label, on=on, v_end=v_end, resid=resid, nnz_ok=nnz_ok, n_path=n_path,
                   times={k: list(v) for k, v in r["times"].items()},
                   per_step=r["per_step"], first=dict(r["first"]), counts=dict(r["counts"]),
                   gaps=sorted(set(gaps)) if gaps else [], total=r["total"],
                   firsts=[r["first"][e] for e in E], n_fb=n_fb,
                   e_counts=e_counts, nodes=[n for _nm, n in nodes])
        del fb
        gc.collect()
        return out

    # ═══════════════════════════════════ [D] 组表
    log("\n" + "═" * 106)
    log("[D] 组表核对（派生期望 vs 任务给定）—— 位置全部 index>=3，避开 E0–E2 的成对脉冲")
    log("═" * 106)
    groups = []
    for tag, a, b, c, g1, g2, g3, gac, kind in MTX:
        g = dict(tag=tag, a=a, b=b, c=c, x1=a > b, x2=b > c, x3=(a > b) and (b > c),
                 ac=a > c, kind=kind)
        groups.append((g, (g1, g2, g3, gac)))
    log(f"  {'组':>3s}{'a':>4s}{'b':>4s}{'c':>4s}{'Δab':>5s}{'Δbc':>5s}"
        f"{'X1期望':>8s}{'X2期望':>8s}{'X3期望':>8s}{'a>c真值':>9s}{'核对':>6s}  类型")
    ok_matrix = True
    for g, given in groups:
        match = (g["x1"], g["x2"], g["x3"], g["ac"]) == tuple(given)
        ok_matrix = ok_matrix and match
        log(f"  {g['tag']:>3s}{g['a']:>4d}{g['b']:>4d}{g['c']:>4d}"
            f"{g['a'] - g['b']:>5d}{g['b'] - g['c']:>5d}"
            f"{('ON' if g['x1'] else 'OFF'):>8s}{('ON' if g['x2'] else 'OFF'):>8s}"
            f"{('ON' if g['x3'] else 'OFF'):>8s}{str(g['ac']):>9s}"
            f"{'  ✓' if match else '  ✗'}  {g['kind']}")
    log(f"  ⇒ 派生逻辑与任务表一致：{'✓' if ok_matrix else '✗'}")
    log(f"  期望结构：ON 样本 {len(ON_SAMPLES)} 个 {ON_SAMPLES}；诱饵组 {len(DECOYS)} 个 {DECOYS}"
        f"（a>c 为真但 X3 必须 OFF）")
    log(f"  Δ_ab 范围 {min(g['a'] - g['b'] for g, _ in groups)}..{max(g['a'] - g['b'] for g, _ in groups)}"
        f"  Δ_bc 范围 {min(g['b'] - g['c'] for g, _ in groups)}..{max(g['b'] - g['c'] for g, _ in groups)}"
        f"  （P28 已验证 Δ=1..8 双向可用）")

    def spec_for(g):
        spec = []
        for X, hi, lo, nm in ((XB1, g["a"], g["b"], "X1"), (XB2, g["b"], g["c"], "X2")):
            if hi == lo:
                spec.append((X, X, W_SELF, f"{nm} → {nm} 自持（并列，比较边不接）"))
            else:
                spec.append((E[hi], X, W_SET, f"E{hi}(#{E[hi]}) → {nm} 置位 +{W_SET:g}"))
                spec.append((E[lo], X, W_RST, f"E{lo}(#{E[lo]}) → {nm} 复位 {W_RST:g}"))
                spec.append((X, X, W_SELF, f"{nm} → {nm} 自持 +{W_SELF:g}"))
        spec.append((XB1, XB3, W_AND, f"X1 → X3  AND 输入 +{W_AND:g}"))
        spec.append((XB2, XB3, W_AND, f"X2 → X3  AND 输入 +{W_AND:g}"))
        return spec

    log(f"\n  读出节点：X1=#{XB1}  X2=#{XB2}  X3=#{XB3}")
    log(f"  watch = E(20) + I_LIST(20) + 3 读出 = {len(watch_B)} 个节点")

    # ═══════════════════════════════════ [E] 逐组执行
    log("\n" + "═" * 106)
    log("[E] 逐组执行（每组重新从 W0 接线，互不污染）")
    log("═" * 106)
    for g, _given in groups:
        note = (f"a=E{g['a']}(#{E[g['a']]})  b=E{g['b']}(#{E[g['b']]})  c=E{g['c']}(#{E[g['c']]})   "
                f"前提1(a>b) → X1 期望 {'ON' if g['x1'] else 'OFF'}   "
                f"前提2(b>c) → X2 期望 {'ON' if g['x2'] else 'OFF'}   "
                f"⇒ X3 期望 {'ON' if g['x3'] else 'OFF'}   a>c 真值 {g['ac']}")
        res = execute(f"组 {g['tag']}  {g['kind']}", spec_for(g), watch_B,
                      [("X1", XB1), ("X2", XB2), ("X3", XB3)], note=note, audit_node=XB3,
                      expect={"X1": g["x1"], "X2": g["x2"], "X3": g["x3"]})
        res["g"] = g
        results[g["tag"]] = res
        for pos in (g["a"], g["b"], g["c"]):
            e = E[pos]
            a1, a2 = edge_val(W0, e, XB3), edge_val(W0, XB3, e)
            log(f"       X3 ↔ E{pos}(#{e})：W[X3,E{pos}]={a1}  W[E{pos},X3]={a2}  "
                f"{'✓ 无边' if (a1 is None and a2 is None) else '✗ 有边'}")

    # ═══════════════════════════════════ [F] 主表
    log("\n" + "═" * 106)
    log("[F] 主表：组 | a,b,c | X1末窗 | X2末窗 | X3末窗 | X3判定 | a>c | 是否符合")
    log("═" * 106)
    n_and = n_x1 = n_x2 = n_sound = n_on3 = n_all = 0
    unsound, bad_premise, bad_decoy = [], [], []
    rows = []
    for g, _given in groups:
        r = results[g["tag"]]
        la1 = len([t for t in r["times"][XB1] if t >= LATE_LO])
        la2 = len([t for t in r["times"][XB2] if t >= LATE_LO])
        la3 = len([t for t in r["times"][XB3] if t >= LATE_LO])
        conj = r["on"][XB1] and r["on"][XB2]
        ok_and = r["on"][XB3] == conj
        ok1 = r["on"][XB1] == g["x1"]
        ok2 = r["on"][XB2] == g["x2"]
        snd = (not r["on"][XB3]) or g["ac"]
        decoy_ok = (g["tag"] not in DECOYS) or (not r["on"][XB3])
        match = ok_and and ok1 and ok2 and snd and decoy_ok
        n_and += int(ok_and); n_x1 += int(ok1); n_x2 += int(ok2)
        n_sound += int(snd); n_on3 += int(r["on"][XB3]); n_all += int(match)
        if not snd:
            unsound.append(g["tag"])
        if not (ok1 and ok2):
            bad_premise.append(g["tag"])
        if not decoy_ok:
            bad_decoy.append(g["tag"])
        log(f"  {g['tag']} | {g['a']},{g['b']},{g['c']} | "
            f"{la1:>3d} {'ON ' if r['on'][XB1] else 'OFF'}(期望 {'ON ' if g['x1'] else 'OFF'}) | "
            f"{la2:>3d} {'ON ' if r['on'][XB2] else 'OFF'}(期望 {'ON ' if g['x2'] else 'OFF'}) | "
            f"{la3:>3d} {'ON ' if r['on'][XB3] else 'OFF'}(期望 {'ON ' if g['x3'] else 'OFF'}) | "
            f"{'ON ' if r['on'][XB3] else 'OFF'} | {str(g['ac']):>5s} | "
            f"{'✓ 符合' if match else '✗ 不符'}"
            + (f"   ← {'诱饵' if g['tag'] in DECOYS else ''}"
               f"{'soundness 违反' if not snd else ''}"
               f"{'前提失真' if not (ok1 and ok2) else ''}" if not match else ""))
        rows.append(dict(tag=g["tag"], a=g["a"], b=g["b"], c=g["c"], la1=la1, la2=la2, la3=la3,
                         x1=r["on"][XB1], x2=r["on"][XB2], x3=r["on"][XB3], ac=g["ac"],
                         match=match, decoy=(g["tag"] in DECOYS)))

    n_tot = len(groups)
    on_rows = [r for r in rows if r["x3"]]
    sound_num = sum(1 for r in on_rows if r["ac"])
    decoy_rows = [r for r in rows if r["decoy"]]

    # ═══════════════════════════════════ [G] 判据汇总
    log("\n" + "═" * 106)
    log("[G] 判据汇总")
    log("═" * 106)
    log(f"\n  判据1 soundness：X3=ON 的每一组 a>c 必须为真")
    log(f"    ON 样本（X3 判 ON）共 {len(on_rows)} 组：{[r['tag'] for r in on_rows]}")
    for r in on_rows:
        log(f"      组 {r['tag']} a={r['a']} c={r['c']} ⇒ a>c = {r['ac']}  "
            f"{'✓' if r['ac'] else '✗ 结论不可靠'}")
    log(f"  ⇒ soundness {sound_num}/{len(on_rows) if on_rows else 0}"
        f"（任务要求 ON 样本 5 个且 5/5 全真）  "
        f"{'✓ 通过' if on_rows and sound_num == len(on_rows) and len(on_rows) >= 5 else '✗ 未通过'}"
        + (f"   违反组：{unsound}" if unsound else ""))

    log(f"\n  判据2 诱饵组 X3 必须 OFF（a>c 为真但前提不足）")
    for r in decoy_rows:
        log(f"    组 {r['tag']} ({r['a']},{r['b']},{r['c']})  a>c={r['ac']}  "
            f"X1={'ON' if r['x1'] else 'OFF'}  X2={'ON' if r['x2'] else 'OFF'}  "
            f"X3={'ON' if r['x3'] else 'OFF'}（要求 OFF）  {'✓' if not r['x3'] else '✗ 假阳性'}")
    n_decoy_ok = sum(1 for r in decoy_rows if not r["x3"])
    log(f"  ⇒ 诱饵组全 OFF：{n_decoy_ok}/{len(decoy_rows)}  "
        f"{'✓ 通过' if n_decoy_ok == len(decoy_rows) else '✗ 未通过'}"
        + (f"   假阳性组：{bad_decoy}" if bad_decoy else ""))

    log(f"\n  判据3 X3 末窗 ⟺ (X1 且 X2)：{n_and}/{n_tot}  "
        f"{'✓ 通过' if n_and == n_tot else '✗ 未通过'}")
    log(f"  判据4 X1 与前提一致 {n_x1}/{n_tot} {'✓' if n_x1 == n_tot else '✗'}   "
        f"X2 与前提一致 {n_x2}/{n_tot} {'✓' if n_x2 == n_tot else '✗'}"
        + (f"   前提失真组：{bad_premise}" if bad_premise else ""))

    all_resid = all(r["resid"] == 0 for r in results.values())
    log(f"\n  判据5 链外残余 = 0：{'✓' if all_resid else '✗'}")
    for g, _ in groups:
        r = results[g["tag"]]
        log(f"    组 {g['tag']} 残余 {r['resid']:,}  {'✓' if r['resid'] == 0 else '✗'}")

    all_nnz = all(r["nnz_ok"] for r in results.values())
    all_path = all(r["n_path"] == 0 and r["n_fb"] == 0 for r in results.values())
    log(f"\n  判据6 nnz 自检全对：{'✓' if all_nnz else '✗'}   "
        f"判据7 X3 与全 20 个 E 双向零边：{'✓' if all_path else '✗'}")
    for g, _ in groups:
        r = results[g["tag"]]
        log(f"    组 {g['tag']} nnz {'✓' if r['nnz_ok'] else '✗'}  "
            f"接线后 X3↔E 边数 {r['n_path']}  fb 内 {r['n_fb']}  "
            f"{'✓' if r['n_path'] == 0 and r['n_fb'] == 0 else '✗'}")
    all_gap = all(r["gaps"] == [1] for r in results.values())
    log(f"  判据7b 链上每跳延迟 = 1：{'✓' if all_gap else '✗'}  "
        f"{[results[g['tag']]['gaps'] for g, _ in groups]}")

    # ═══════════════════════════════════ [H] 逐拍证据
    log("\n" + "═" * 106)
    log(f"[H] 逐拍证据：9 组全部，前 {TRACE_HEAD} / 末 {TRACE_TAIL}（X1/X2/X3）")
    log("═" * 106)
    for g, _given in groups:
        r = results[g["tag"]]
        log("")
        trace(r, f"组 {g['tag']} ({g['a']},{g['b']},{g['c']})  {g['kind']}  期望 X1="
                 f"{'ON' if g['x1'] else 'OFF'} X2={'ON' if g['x2'] else 'OFF'} "
                 f"X3={'ON' if g['x3'] else 'OFF'}",
              [("X1", XB1), ("X2", XB2), ("X3", XB3)])

    # ═══════════════════════════════════ [H2] 前提层失真查证
    log("\n" + "═" * 106)
    log("[H2] 前提层失真查证（只在 X1/X2 与前提不一致时输出；不调参）")
    log("═" * 106)
    if not bad_premise:
        log("  X1、X2 与前提 9/9 一致 —— 前提层无失真，无需逐拍展开。")
    else:
        log(f"  失真组：{bad_premise}")
        for g, _ in groups:
            if g["tag"] not in bad_premise:
                continue
            r = results[g["tag"]]
            log("")
            hr("-", 106)
            log(f"  ✗ 组 {g['tag']} ({g['a']},{g['b']},{g['c']})  前提层失真")
            for nm, X, hi, lo, exp in (("X1", XB1, g["a"], g["b"], g["x1"]),
                                       ("X2", XB2, g["b"], g["c"], g["x2"])):
                got = r["on"][X]
                if got == exp:
                    continue
                late = [t for t in r["times"][X] if t >= LATE_LO]
                log(f"    {nm} 判 ({'E'+str(hi)} > E{str(lo)})：期望 {'ON' if exp else 'OFF'}，"
                    f"实测 {'ON' if got else 'OFF'}")
                log(f"      {nm} 首放 t={r['first'][X]}  总放电 {r['counts'][X]}  末窗 {len(late)}  "
                    f"末电位 {r['v_end'][X]:.6f}  中位周期 {median_gap(r['times'][X])}")
                log(f"      序列 {compress_ranges(r['times'][X])}")
                if exp and not got:
                    if r["counts"][X] == 0:
                        log(f"      失真时刻：从未点火 ⇒ 兴奋从未到达（查接线/方向/时序），"
                            f"末电位 {r['v_end'][X]:.6f} = 静息值 ⇒ 非「到了但不够」")
                    else:
                        last = r["times"][X][-1]
                        log(f"      失真时刻：末次放电 t={last}，此后到 t={STEPS} 未再点火 ⇒ "
                            f"兴奋到了但维持不住（自持/置位侧不足）")
                elif (not exp) and got:
                    log(f"      失真时刻：末窗首次越界 t={late[0]} ⇒ 复位侧没压住")
                st_hi = train_stats(r["times"][E[hi]])
                st_lo = train_stats(r["times"][E[lo]])
                log(f"      E{hi}(置位侧)：首放 {r['first'][E[hi]]}  总 {r['counts'][E[hi]]}  "
                    f"末窗 {st_hi['n']}  占空比 {st_hi['duty']*100:.1f}%  中位间隔 {st_hi['gap']}")
                log(f"      E{lo}(复位侧)：首放 {r['first'][E[lo]]}  总 {r['counts'][E[lo]]}  "
                    f"末窗 {st_lo['n']}  占空比 {st_lo['duty']*100:.1f}%  中位间隔 {st_lo['gap']}")
                log(f"      末窗同拍命中数（置位与复位同时放电）= "
                    f"{len(set(st_hi['ts']) & set(st_lo['ts']))}")
            trace(r, f"    组 {g['tag']} 逐拍（E 节点 + X1/X2/X3）",
                  [(f"E{g['a']}", E[g["a"]]), (f"E{g['b']}", E[g["b"]]),
                   (f"E{g['c']}", E[g["c"]]), ("X1", XB1), ("X2", XB2), ("X3", XB3)])

    # ═══════════════════════════════════ [I] 判定
    log("\n" + "═" * 106)
    ok_main = (n_and == n_tot) and (n_x1 == n_tot) and (n_x2 == n_tot) and (n_sound == n_tot) \
        and all_resid and all_nnz and all_path and all_gap and not bad_decoy \
        and len(on_rows) >= 5 and sound_num == len(on_rows)
    if ok_main:
        log("[I] 判定：成功 —— 传递性推理 soundness 在 5 个 ON 样本上成立，诱饵组全 OFF")
    else:
        log("[I] 判定：未全通 —— 逐条列出失败项（不调参搜索）")
        if len(on_rows) < 5:
            log(f"    ✗ ON 样本只有 {len(on_rows)} 个（要求 ≥5）：{[r['tag'] for r in on_rows]}")
        if sound_num != len(on_rows):
            log(f"    ✗ soundness {sound_num}/{len(on_rows)}")
        if bad_decoy:
            log(f"    ✗ 诱饵组被判 ON（假阳性）：{bad_decoy}")
        if n_and != n_tot:
            log(f"    ✗ X3 ⟺ (X1∧X2) 只 {n_and}/{n_tot}")
        if n_x1 != n_tot or n_x2 != n_tot:
            log(f"    ✗ 前提层失真：X1 {n_x1}/{n_tot}  X2 {n_x2}/{n_tot}  组 {bad_premise}")
        if not all_resid:
            log(f"    ✗ 链外残余非 0")
        if not all_nnz or not all_path or not all_gap:
            log(f"    ✗ nnz/X3 无边/链延迟自检")
        log("\n  机制提示：X3 无自持，末窗点火只取决于「gain*ΣW*同时放电 + tonic」的漏积是否越 1.0；")
        log("  X3 与前提不一致时先看 X1/X2 是否各自失真（前提层 > 结论层）。")

    log(f"\n  汇总：9 组中 {n_all}/{n_tot} 组完全符合")
    log(f"    ON 样本 {len(on_rows)} 个（{ [r['tag'] for r in on_rows] }），其中 a>c 为真 {sound_num} 个")
    log(f"    诱饵组 {len(decoy_rows)} 个，全 OFF：{'✓' if n_decoy_ok == len(decoy_rows) else '✗'}")
    log(f"    X1/X2/X3 与前提 9/9：X1 {'✓' if n_x1 == n_tot else '✗'}  "
        f"X2 {'✓' if n_x2 == n_tot else '✗'}  X3 {'✓' if n_and == n_tot else '✗'}")

    # ─────────────────────────────────── [J] 还原交付态
    log("\n[J] 还原 data/fly-data-sound 的 weights.npz 为 depth20 原件（交付态 = 标准配置）")
    for _ in range(5):
        try:
            shutil.copy2(os.path.join(D20, "weights.npz"), os.path.join(DSND, "weights.npz"))
            break
        except Exception:                                       # noqa: BLE001
            time.sleep(1.0)
    nz = read_W(DSND).nnz
    with open(os.path.join(D20, "weights.npz"), "rb") as fa, \
            open(os.path.join(DSND, "weights.npz"), "rb") as fb_:
        same2 = fa.read() == fb_.read()
    log(f"    还原后 nnz = {nz:,}  {'✓ = BASE_NNZ' if nz == BASE_NNZ else '✗'}"
        f"   与原件逐字节相同：{'✓' if same2 else '✗'}")

    hr("═")
    log(f"总耗时 {time.time() - t_start:.1f}s   输出：{LOG_PATH}")
    hr("═")
    _fh.close()
    _fh = None
    return ok_main


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    ok = main()
    sys.exit(0 if ok else 0)     # 退出码恒 0：判定写在日志里，避免外层把「实验未通过」当崩溃
