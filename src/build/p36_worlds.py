"""P36：三个反事实世界（构造性）+ 2-of-3 多数表决决策

结论先行 —— 三个世界的语义推演（写进日志、再跑）
--------------------------------------------------------------------
L1 比较器（P31/P32/P34 已验证，不重标定）：W_SET=+60  W_RST=−60  W_SELF=+30
    E 链实测首放 [0,1,2,...,19]、每跳延迟 1 ⇒ E[i] 在 t=i 开始放电（duty-1 至刺激撤除后衰减）
    语义：末窗放电 ⟺ 置位端比复位端**更晚**（后写者胜、锁存）

W1 = 比较器(set E[a], reset E[b])            ⇒ ON ⟺ a>b
W2 = 比较器(set E[a], 复位端留空)              ⇒ ON ⟺ E[a] 放过了电（a 存在）
W3(任务书原方案) = 比较器(不接 a, reset E[b])  ⇒ **结构上恒 OFF，信息量 0**
     推演：该节点唯一入边是 E[b] 的 −60。
       v_ss(−60) = 0.772332 + 1.655*(−60) = −98.53 ≪ 1
       更一般地：每拍 v ← v*0.818731 + 0.3*(−60·[E[b]放]) + 0.14，输入项 ≤ 0
       ⇒ v 自 v_rest=0.772332 单调不增，任何一拍都不可能到 1；自持边 +30 只在放电后才有输入，
         节点从不放电 ⇒ 自持边永远不生效。
       ⇒ 输出恒 OFF，与 a、b 无关 ⇒ 该世界不携带任何关于「a 是否存在」的信息，
         把它放进多数表决等于塞了一票恒假票（不是「噪声」而是「常数」）。
       ⇒ 换设计（任务书授权）：H3 = 比较器(set E[b], reset E[a])，语义 = b>a。
         理由：a 不存在时，剩下能决定的只有 b 的位置；「b 比 a 更晚到」即
         「b 相对更远」= [a>b] 的真反事实（严格取反）。角色交换后结构与 W1 同构（已验证），
         且与 W1 在 a≠b 时恰好一真一假、a=b 时同假（等长静默），是**信息完备**的第三世界。

于是 2-of-3：M = [H1+H2+H3 ≥ 2]，每路 W=0.103（P32 已验证：1 路 v_ss=0.9428 静默 /
2 路 1.1133 点火、周期 12 ⇒ 末窗占空 ≈8%）。
    W2 恒 ON（a 始终存在）⇒ M ≡ OR(H1,H3) ≡ [a≠b] ≡ 「拿掉 b 会改变结论」。
    这在语义上正是要的决策规则；但必须如实标注：4 组主实验的 ON 计数全是 2，
    没覆盖「1 ON」「3 ON」两个区间 ⇒ 额外加 K5(a=b=8) 作补充对照（计数 1，期望 M OFF），
    单独统计、不计入 4/4。

期望（由上面语义逐组算出，先写日志再跑）
    K1 (a,b)=(12,8)：W1 ON、W2 ON、W3 OFF → 2 ON → M ON
    K2 (4,8)       ：W1 OFF、W2 ON、W3 ON → 2 ON → M ON
    K3 (8,4)       ：W1 ON、W2 ON、W3 OFF → 2 ON → M ON
    K4 (12,4)      ：W1 ON、W2 ON、W3 OFF → 2 ON → M ON
    K5 (8,8) 对照  ：W1 OFF、W2 ON、W3 OFF → 1 ON → M OFF
    c（第三个给定索引）本轮不参与拓扑：三世界只由 a、b 的相对次序决定（如实标注，留作四世界扩展）

判据
  1 前提层 W1/W2/W3 与推演一致 12/12（K1~K4）
  1b 旧 W3（仅复位端）NRST 实测 4/4 恒 OFF ⇒ 用数据证「无信息量」
  2 M 与「≥2 个前提 ON」一致 4/4；K5 补充对照 M OFF（1 ON）
  3 链外残余 0、nnz 自检全通过
  4 M 末窗占空比记录（预期稀疏 ~8%，弱点火属机理，如实标注）
  5 不涉及 D/XOR 层（本轮不做）

硬约束：只写 src/build/p36_worlds.py、results/p36_worlds.log、data/fly-data-mw/；一次跑完。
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
DMW = os.path.join(ROOT, "data", "fly-data-mw")               # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p36_worlds.log")

STEPS = 320
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3
LATE_T = 220               # 观察窗：T_stim+10+5*G_max = 150+10+5*12 = 220
TRACE_N = 30

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0               # 置位
W_RST = -60.0              # 复位
W_SELF = 30.0              # 自持（比较器锁存）
W_MAJ = 0.103              # 2-of-3 每路（P32 已验证：连续源口径）

BASE_NNZ = 25582997
CELL_TYPE = "KCab"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

NAMES = ["H1", "H2", "H3", "M", "NRST"]

GROUPS = [
    dict(tag="K1", a=12, b=8, c=4),
    dict(tag="K2", a=4, b=8, c=12),
    dict(tag="K3", a=8, b=4, c=12),
    dict(tag="K4", a=12, b=4, c=8),
    dict(tag="K5", a=8, b=8, c=4, ctrl=True),
]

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
    """同一 (post, pre) 的多条边合并求和；返回 (边界列表, 被合并的记录)。"""
    acc, order = {}, []
    for pre, post, w, lab in spec:
        k = (post, pre)
        if k in acc:
            acc[k][0] += w
            acc[k][1].append(lab)
        else:
            acc[k] = [w, [lab]]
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


# ────────────────────────────────────────────────────────── 语义推演
def expect_worlds(a, b):
    """由 [D] 段推演逐组算出期望；不读任何实测。"""
    w1 = a > b                     # 置位端 E[a] 比复位端 E[b] 更晚 ⇒ 后写者胜 ⇒ ON
    w2 = True                      # a≥3 ⇒ E[a] 必放；无复位端 ⇒ 锁住不撤 ⇒ 恒 ON
    w3 = b > a                     # 交换角色后 = [b 比 a 更晚] = ¬[a>b]
    n = int(w1) + int(w2) + int(w3)
    return dict(W1=w1, W2=w2, W3=w3, n=n, M=n >= 2)


def onoff(x):
    return "ON " if x else "OFF"


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P36  三个反事实世界（构造性）+ 2-of-3 多数表决")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("在 P34（2 世界 + XOR，3/3 通过）基础上扩到 3 世界；决策层换用 P32 已验证的多数表决（8/8）")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-mw（从 fly-data-depth20 复制；只碰这一个目录）")
    if os.path.isdir(DMW):
        for _ in range(5):
            try:
                shutil.rmtree(DMW)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-mw")
    os.makedirs(DMW, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DMW, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DMW, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DMW, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DMW)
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

    # ─────────────────────────────── [B] 选读出节点
    log(f"\n[B] 选 {len(NAMES)} 个读出节点（{CELL_TYPE}；与 E/I 无原生边；无自接边；两两无原生边）")
    with np.load(os.path.join(DMW, "brain.npz")) as meta:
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
        log(f"    ⚠ 两两无原生边只凑到 {len(picked)} 个（需 {len(NAMES)}）——按实际数量继续")
    NODE = {nm: int(v) for nm, v in zip(NAMES[:len(picked)], picked)}
    for nm in NAMES:
        if nm not in NODE:
            continue
        c = NODE[nm]
        log(f"    ⇒ {nm:<5s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={wmax_out.get(c, 0.0):.6f}（单步注入 {GAIN * wmax_out.get(c, 0.0):.6f}）")
    pair_free = all(free_between(NODE[NAMES[i]], NODE[NAMES[j]])
                    for i in range(len(NODE)) for j in range(i + 1, len(NODE)))
    log(f"    {len(NODE)} 节点两两无原生边：{'✓' if pair_free else '✗'}")
    H1, H2, H3, M, NRST = NODE["H1"], NODE["H2"], NODE["H3"], NODE["M"], NODE["NRST"]

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DMW, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank:,}  {'✓ 基线静默' if blank == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[NODE["M"]]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[M] {v_meas:.6f}")
    del fb
    gc.collect()

    d = decay

    def vss(W):
        return v_rest + GAIN * W / (1 - decay)

    w_single = (1 - decay - tonic) / GAIN
    w_double = w_single / 2

    def n_fire(w_sum):
        ss = vss(w_sum)
        if ss <= 1.0:
            return None
        return int(np.ceil(np.log(1 - 1.0 / ss) / np.log(d) - 1e-9))

    # ─────────────────────────────── [D] 三世界语义推演（先写日志，再跑）
    log("\n" + "═" * 104)
    log("[D] 三世界语义推演（跑之前先算清；W3 原方案若不成立就地换设计并说明理由）")
    log("═" * 104)
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}    口径① v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W")
    log(f"    单路跨阈 W > {w_single:.6f}    2-of-3 允许窗口 W ∈ ({w_double:.6f}, {w_single:.6f})")
    log("")
    log("    L1 比较器（P31/P32/P34 已验证，本轮不重标定）")
    log(f"        W_SET={W_SET:+g}  W_RST={W_RST:+g}  W_SELF={W_SELF:+g}   自持 v_ss({W_SELF:g})={vss(W_SELF):.2f} ≫1 ⇒ 置位后 duty≡1")
    log("        E 链实测首放 [0,1,2,...,19]、每跳延迟 1 ⇒ E[i] 于 t=i 起放电")
    log("        语义（P34 三组实测确认）：末窗放电 ⟺ 置位端比复位端**更晚**（后写者胜 + 锁存）")
    log("")
    log("    L2 三个世界")
    log("        W1 = 比较器(set E[a], reset E[b])                  ⇒ ON ⟺ a>b          （现实：两者都在）")
    log("        W2 = 比较器(set E[a], 复位端留空)                    ⇒ ON ⟺ E[a] 放过电 ⇒ 恒 ON（a 存在）")
    log("        W3(原方案) = 比较器(不接 a, reset E[b])              ⇒ 推演为**恒 OFF**，见下")
    log("")
    log("        ⚠ W3 原方案的严格推演：")
    log(f"            该节点唯一入边 = E[b] 的 {W_RST:+g}；输入项 gain*ΣW*s ≤ 0 恒成立")
    log(f"            v_ss({W_RST:+g}) = {vss(W_RST):.4f} ≪ 1；且每拍 v ← v*{d:.6f} + (≤0) + {tonic:g}")
    log(f"            ⇒ v 自 v_rest={v_rest:.6f} 起单调不增，任何一拍都到不了 1.0")
    log("            ⇒ 节点从不放电 ⇒ 自持边 +30 从不生效（自持要有放电才有输入）")
    log("            ⇒ 输出恒 OFF **与 a、b 取值无关**：这是常数函数，不是信息通道")
    log("               它若进多数表决，等于一票恒假票 —— 会把握手权全压到另两票上，")
    log("               而 W2 本身恒 ON ⇒ 三票里两票是常数 ⇒ 表决退化成单路 H1（还是 NOT+AND 的残废版）")
    log("            ⇒ 结论：**只有复位端的比较器无信息量**。按任务书授权换设计：")
    log("        W3 = 比较器(set E[b], reset E[a])，语义 = b>a")
    log("            理由：a 不存在时，唯一还能定位的是 b —— 「b 比 a 更晚到」就是 a>b 的真反事实")
    log("            （严格取反，且与 W1 同构：同一套已验证权重、只交换 a/b 位置）")
    log("            自洽性：a≠b 时 W1/W3 恰一真一假；a=b 时两者同假（P34 X3 已验证的等长静默）")
    log("            ⇒ W3 是信息完备的第三世界，而不是常数票")
    log("")
    log("    L3 多数表决（P32 已验证口径）")
    log(f"        M ← H1,H2,H3 各 {W_MAJ:g}（连续源口径：1 路 v_ss={vss(W_MAJ):.4f} <1 静默；"
        f"2 路 {vss(2 * W_MAJ):.4f} >1 点火；3 路 {vss(3 * W_MAJ):.4f}）")
    log(f"        2 路放电周期 ≈ {n_fire(2 * W_MAJ)} 拍 ⇒ 末窗（100 拍）占空 ≈ "
        f"{100 / n_fire(2 * W_MAJ):.0f}%（弱点火，属 P32/P34 已确认的机理）")
    log("        语义：至少两个世界说 ON ⇒ M ON")
    log("")
    log("    L4 注意（如实标注）：W2 恒 ON ⇒ M ≡ OR(H1,H3) ≡ [a≠b] ≡ 「拿掉 b 会改变结论」")
    log("        4 组主实验里 ON 计数都是 2，没覆盖 1 / 3 两个区间 ⇒ 另加 K5(a=b=8) 补充对照")
    log("        （计数 1，期望 M OFF）单独统计，不计入 4/4 —— 否则多数表决的门限没被真正压过")
    log("")
    log("    L5 c 的说明：题目给的第三个索引 c 本轮不参与拓扑；三世界只由 a、b 的相对次序决定。")
    log("        照原样记录 c，留作四世界扩展用（不硬接无用边，避免引入未验证的语义）")

    # ─────────────────────────────── [E] 期望表（先写，跑之前）
    log("\n" + "═" * 104)
    log("[E] 期望值（由 [D] 推演逐组算出；此表在任何一次运行之前写入日志）")
    log("═" * 104)
    log(f"  {'组':<5s}{'a':>4s}{'b':>4s}{'c':>4s}   {'W1(a>b)':>9s}{'W2(a存在)':>11s}"
        f"{'W3(b>a)':>9s}{'ON 数':>7s}{'期望 M':>8s}   说明")
    for g in GROUPS:
        x = expect_worlds(g["a"], g["b"])
        g["exp"] = x
        note = ("a=b ⇒ W1/W3 同假（等长静默），仅 W2 一票 ⇒ 门限被压过"
                if g["a"] == g["b"] else f"a{'≠' if g['a'] != g['b'] else '='}b ⇒ W1/W3 一真一假 + W2 ⇒ 2 票")
        if g.get("ctrl"):
            note = "补充对照（不计入 4/4）：" + note
        log(f"  {g['tag']:<5s}{g['a']:>4d}{g['b']:>4d}{g['c']:>4d}   {onoff(x['W1']):>9s}"
            f"{onoff(x['W2']):>11s}{onoff(x['W3']):>9s}{x['n']:>7d}{onoff(x['M']):>8s}   {note}")
    n_main = sum(1 for g in GROUPS if not g.get("ctrl"))
    log(f"\n    主实验 {n_main} 组 × 3 世界 = {n_main * 3} 条前提判据；M 判据 {n_main}/{n_main}；"
        f"另 K5 对照 1 条")

    # ─────────────────────────────── [F] 权重表
    log("\n" + "═" * 104)
    log("[F] 权重表（全部沿用已验证值）")
    log("═" * 104)
    log(f"    L1 比较器  W_SET={W_SET:+g} / W_RST={W_RST:+g} / W_SELF={W_SELF:+g}"
        f"     口径：P31/P32/P34 已验证")
    log(f"    L2 多数    W_MAJ={W_MAJ:g}（每路）                口径①：三世界输出末窗 duty≡1")
    log(f"    时序      观察窗 t≥{LATE_T}（STEPS={STEPS}，T_stim={STIM_STEPS}）；判 ON = 末窗放电 > 0")
    log("    未使用     NOT / AND / OR / D（本轮不涉及 XOR 层，按任务书省略）")

    watch_all = E + list(I_LIST) + [NODE[n] for n in NAMES if n in NODE]

    # ─────────────────────────────── 执行器
    def execute(label, spec, stim_nodes, role_nodes, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        spec, merged = dedupe_spec(spec)
        for pre, post, w, labs in merged:
            log(f"     ⚠ 合并同 (post,pre) 的边：{labs} ⇒ W[{post}, {pre}] 净 {w:+g}")
        keep = []
        for pre, post, w, lab in spec:
            if abs(w) < 1e-12:
                log(f"     省略净零边 {lab} ⇒ W[{post}, {pre}] = 0（等价于该输入不存在：等长静默）")
                continue
            keep.append((pre, post, w, lab))
        spec = keep
        for pre, post, w, lab in spec:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<48s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(a, b, c) for a, b, c, _ in spec])
        Wn = add_edges(W0, [(a, b, c) for a, b, c, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DMW, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}"
            f"（前 {STIM_STEPS} 步）")
        fb = load_fb(DMW, label)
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
        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, total=r["total"],
                   per_step_raw=r["per_step"])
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

    def world_spec(a, b):
        return [
            (E[a], H1, W_SET, f"E{a}(#{E[a]}) → H1 置位 {W_SET:+g}"),
            (E[b], H1, W_RST, f"E{b}(#{E[b]}) → H1 复位 {W_RST:+g}"),
            (H1, H1, W_SELF, "H1 → H1 自持（锁存）"),
            (E[a], H2, W_SET, f"E{a}(#{E[a]}) → H2 置位 {W_SET:+g}（复位端留空）"),
            (H2, H2, W_SELF, "H2 → H2 自持（锁存）"),
            (E[b], H3, W_SET, f"E{b}(#{E[b]}) → H3 置位 {W_SET:+g}（交换角色）"),
            (E[a], H3, W_RST, f"E{a}(#{E[a]}) → H3 复位 {W_RST:+g}（交换角色）"),
            (H3, H3, W_SELF, "H3 → H3 自持（锁存）"),
            (E[b], NRST, W_RST, f"E{b}(#{E[b]}) → NRST 复位 {W_RST:+g}（旧 W3：只有复位端）"),
            (NRST, NRST, W_SELF, "NRST → NRST 自持（旧 W3：无置位端）"),
            (H1, M, W_MAJ, f"H1 → M {W_MAJ:g}（W1 一票）"),
            (H2, M, W_MAJ, f"H2 → M {W_MAJ:g}（W2 一票）"),
            (H3, M, W_MAJ, f"H3 → M {W_MAJ:g}（W3 一票）"),
        ]

    def trace_block(res, label, nms):
        ps = res["per_step_raw"]
        log(f"    {label}")
        log("      头 " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log(f"      {nm:<5s}" + bits(ps, NODE[nm], 0, TRACE_N))
        lo = STEPS - TRACE_N
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log(f"      {nm:<5s}" + bits(ps, NODE[nm], lo, STEPS))

    # ═══════════════════════════════ [G] 主实验
    log("\n" + "═" * 104)
    log("[G] 三世界 + 多数表决：逐组运行")
    log("═" * 104)
    res = {}
    for g in GROUPS:
        x = g["exp"]
        note = (f"a=E{g['a']} b=E{g['b']}  c=E{g['c']}（c 不入拓扑）  "
                f"期望 W1={x['W1']} W2={x['W2']} W3={x['W3']} → M={'ON' if x['M'] else 'OFF'}")
        r = execute(f"组 {g['tag']}" + ("（补充对照）" if g.get("ctrl") else ""),
                    world_spec(g["a"], g["b"]), [E[0]],
                    [(nm, NODE[nm]) for nm in NAMES], note)
        got = {k: r[k]["on"] for k in ("H1", "H2", "H3")}
        n_on = sum(got.values())
        r["n_on"] = n_on
        r["ok_cmp"] = {k: (got[k] == x["W" + k[1]]) for k in ("H1", "H2", "H3")}
        r["ok_M_by_meas"] = (r["M"]["on"] == (n_on >= 2))
        r["ok_M_by_exp"] = (r["M"]["on"] == x["M"])
        log(f"     ⇒ 前提实测 W1 {'ON ' if got['H1'] else 'OFF'} / W2 {'ON ' if got['H2'] else 'OFF'}"
            f" / W3 {'ON ' if got['H3'] else 'OFF'}   期望 {'ON ' if x['W1'] else 'OFF'}/"
            f"{'ON ' if x['W2'] else 'OFF'}/{'ON ' if x['W3'] else 'OFF'}   "
            f"前提层 {sum(r['ok_cmp'].values())}/3 {'✓' if all(r['ok_cmp'].values()) else '✗'}")
        log(f"     ⇒ M：实测 {'ON ' if r['M']['on'] else 'OFF'}（末窗 {r['M']['late']:>3d}，"
            f"占空 {r['M']['duty']:.2f}，间隔集合 {r['M']['gaps']}）；"
            f"实测 ON 计数 {n_on} ⇒ 期望 M {'ON ' if n_on >= 2 else 'OFF'}  "
            f"{'✓' if r['ok_M_by_meas'] else '✗'}；按推演期望 {'ON ' if x['M'] else 'OFF'}  "
            f"{'✓' if r['ok_M_by_exp'] else '✗'}")
        res[g["tag"]] = r

    # ═══════════════════════════════ [H] 结果表
    log("\n" + "═" * 104)
    log("[H] 结果表")
    log("═" * 104)
    log(f"  {'组':<5s}{'a':>4s}{'b':>4s}{'c':>4s} │{'W1':>8s}{'W2':>8s}{'W3':>8s}"
        f"{'ON':>4s} │{'M 实':>7s}{'末窗':>5s}{'占空':>5s}{'间隔':>9s}{'M 期望':>7s}")
    for g in GROUPS:
        r, x = res[g["tag"]], g["exp"]
        tag = g["tag"] + ("*" if g.get("ctrl") else "")
        log(f"  {tag:<5s}{g['a']:>4d}{g['b']:>4d}{g['c']:>4d} │"
            f"{onoff(r['H1']['on']):>8s}{onoff(r['H2']['on']):>8s}{onoff(r['H3']['on']):>8s}"
            f"{r['n_on']:>4d} │{onoff(r['M']['on']):>7s}{r['M']['late']:>5d}{r['M']['duty']:>5.2f}"
            f"{str(r['M']['gaps']):>9s}{onoff(x['M']):>7s}")
    log("  * = 补充对照（a=b，ON 计数 1），不计入 4/4")

    # ═══════════════════════════════ [I] 逐拍
    log("\n" + "═" * 104)
    log("[I] 逐拍（头 30 / 尾 30）")
    log("═" * 104)
    for g in GROUPS:
        log("")
        trace_block(res[g["tag"]], f"组 {g['tag']} a=E{g['a']} b=E{g['b']}",
                    ["H1", "H2", "H3", "M", "NRST"])

    # ═══════════════════════════════ [J] 判据
    log("\n" + "═" * 104)
    log("[J] 判据汇总")
    log("═" * 104)
    main = [g for g in GROUPS if not g.get("ctrl")]
    ctrl = [g for g in GROUPS if g.get("ctrl")]

    cmp_hits = sum(sum(res[g["tag"]]["ok_cmp"].values()) for g in main)
    cmp_tot = len(main) * 3
    m_hits = sum(1 for g in main if res[g["tag"]]["ok_M_by_meas"])
    m_exp_hits = sum(1 for g in main if res[g["tag"]]["ok_M_by_exp"])
    nrst_off = sum(1 for g in GROUPS if not res[g["tag"]]["NRST"]["on"])
    ctrl_ok = all(res[g["tag"]]["ok_M_by_meas"] for g in ctrl)
    resid_ok = all(res[g["tag"]]["resid"] == 0 for g in GROUPS)
    nnz_ok_all = all(res[g["tag"]]["nnz_ok"] for g in GROUPS)

    log(f"\n  判据1  前提层 W1/W2/W3 与推演一致：{cmp_hits}/{cmp_tot}  "
        f"{'✓' if cmp_hits == cmp_tot else '✗'}")
    for g in GROUPS:
        r, x = res[g["tag"]], g["exp"]
        bad = [k for k in ("H1", "H2", "H3") if not r["ok_cmp"][k]]
        log(f"    {g['tag']:<3s} a={g['a']:<2d} b={g['b']:<2d}  "
            f"W1 {'ON ' if r['H1']['on'] else 'OFF'}/{onoff(x['W1'])}  "
            f"W2 {'ON ' if r['H2']['on'] else 'OFF'}/{onoff(x['W2'])}  "
            f"W3 {'ON ' if r['H3']['on'] else 'OFF'}/{onoff(x['W3'])}  "
            f"{'✓' if not bad else '✗ ' + str(bad)}")
    log(f"\n  判据1b 旧 W3（仅复位端）恒 OFF 实测：{nrst_off}/{len(GROUPS)} 次末窗 0  "
        f"{'✓ 用数据证「无信息量」' if nrst_off == len(GROUPS) else '✗ 居然有放电 ⇒ 推演错'}")
    for g in GROUPS:
        r = res[g["tag"]]["NRST"]
        log(f"    {g['tag']:<3s} 末窗 {r['late']:>3d}  总 {r['cnt']:>4d}  末电位 {r['v_end']:.6f}"
            f"（v_rest={v_rest:.6f}，预期 ≤ v_rest）")
    log(f"\n  判据2  M 与「实测 ≥2 个前提 ON」一致：{m_hits}/{len(main)}  "
        f"{'✓' if m_hits == len(main) else '✗'}   ；与推演期望一致：{m_exp_hits}/{len(main)}  "
        f"{'✓' if m_exp_hits == len(main) else '✗'}")
    for g in ctrl:
        log(f"    补充对照 {g['tag']}（a=b，ON 计数 {res[g['tag']]['n_on']}）M 实测 "
            f"{onoff(res[g['tag']]['M']['on'])}，末窗 {res[g['tag']]['M']['late']}  "
            f"{'✓ 门限真的被压过' if ctrl_ok else '✗'}")
    log(f"\n  判据3  链外残余：{sum(1 for g in GROUPS if res[g['tag']]['resid'] == 0)}/{len(GROUPS)} 为 0  "
        f"{'✓' if resid_ok else '✗'}   ；nnz 自检全通过：{'✓' if nnz_ok_all else '✗'}")
    log(f"\n  判据4  M 末窗占空比（预期稀疏 ~{100 / n_fire(2 * W_MAJ):.0f}%，弱点火属机理而非缺陷）：")
    for g in GROUPS:
        r = res[g["tag"]]["M"]
        log(f"    {g['tag']:<3s} 末窗 {r['late']:>3d}/100  占空 {r['duty']:.2f}  间隔集合 {r['gaps']} "
            f"G={str(r['G']):<5s} 锁相 {str(r['lock']):<5s} 末电位 {r['v_end']:.6f}")
    log("\n  判据5  D/XOR 层：本轮不涉及（按任务书省略）")

    # 源占空比（0.103 口径的依据）
    log("\n  附：M 的三路输入源末窗占空比（决定 0.103 口径）")
    for g in GROUPS:
        r = res[g["tag"]]
        log(f"    {g['tag']:<3s} H1 {r['H1']['duty']:.2f}  H2 {r['H2']['duty']:.2f}  "
            f"H3 {r['H3']['duty']:.2f}")

    # ═══════════════════════════════ [K] 判定
    ok = (cmp_hits == cmp_tot) and (m_hits == len(main)) and resid_ok and nnz_ok_all and ctrl_ok
    log("\n" + "═" * 104)
    log(f"[K] 判定：三世界 + 多数表决 {'成立' if ok else '有未通过项'}")
    log(f"    前提层 {cmp_hits}/{cmp_tot}   M {m_hits}/{len(main)}（+ 对照 {'过' if ctrl_ok else '不过'}）"
        f"   残余 {'全 0' if resid_ok else '非 0'}   nnz {'全过' if nnz_ok_all else '有失败'}")
    log("    机制读数：W2 恒 ON（a 存在）+ W1/W3 恰一真一假（a≠b）⇒ M ≡ [a≠b]")
    log("      ⇒ 「三个世界里至少两个说 ON」在本拓扑上等价于「拿掉 b 会改变结论」——")
    log("        这正是反事实推理要的决策；P34 的 XOR 与 P36 的多数表决在 a≠b 时同真同假，")
    log("        差别在 a=b：XOR 判 OFF（无差异），多数表决也判 OFF（只有 W2 一票）⇒ 两条决策线一致。")
    log(f"    代价读数：3 个世界 = 3 套比较器（每套 3 节点边）+ 1 个多数节点；"
        f"P34 的 2 世界用 2 套 + XOR(4 节点) ⇒ 3 世界多数线更省（无需 NOT/AND/OR）")
    log("═" * 104)
    log(f"输出：{LOG_PATH}")
    log("═" * 104)
    _fh.close()
    _fh = None
    return ok


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
    sys.exit(0)
