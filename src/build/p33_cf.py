"""P33：真实脉冲神经元回路上的「反事实推理」—— 复制世界 + 干预门 + 异或差异检测

问题
----
项目早期在抽象模型上结论是「做不到」：前馈网络在耦合生效前就把结论算完了，装不下两个世界。
现在有可用的比较器（W_SET/W_RST/W_SELF）和逻辑门（AND/OR/NOT），重做一次。
唯一可行路线：复制两套比较器 —— F（事实世界）与 H（假设世界），再比较两者结论。

机制（P31 已验证，本轮沿用）
----------------------------
    v <- v*decay + gain*ΣW*s + tonic      decay=0.818731  tonic=0.14  gain=0.3
    v_rest = 0.772332    v_ss(W) = 0.7723 + 1.6550*W
    比较器（P31/P26）：W_SET=+60  W_RST=-60  W_SELF=+30
        末窗放电 ⟺ 置位端首脉冲晚于复位端（后到者定态，然后自持锁存）
        ⇒ F ON ⟺ Ea 的链索引 > Eb 的链索引（「a 比 b 远」= 首脉冲更晚）
    稀疏周期源（P31 解析）：W_min(T) = (1 − v_rest*(1−d^(T-1))*d − tonic)/gain
        T=12 → 0.9924    T=16 → 0.8638

为什么不用「方案A：D 直连 F/H 比较器（后写者胜）」
--------------------------------------------------
    D 有自持 ⇒ 锁存器，极性由「最后一次不对称到达的脉冲」决定。四格里 F 与 H 由同一对源
    驱动、首次放电只差 0~2 拍、稳定后都以周期 1 放电：
      X1/X2  F=ON H=ON ⇒ 每拍 +60 与 −60 同拍到达、净输入 0 ⇒ D 只能靠初值，
             ON/OFF 由最开始一两拍的偶然相位决定，与语义无关（不可判）。
      X4     F=OFF H=ON ⇒ 只有 H 放电；H 接复位端 ⇒ D 恒 OFF（与期望相反）；
             改接置位端则 X1/X2 仍卡在「同拍抵消」不可判。
    根本原因：「后写者胜」编码的是「谁更晚」这一不对称顺序关系；D 要的是「不相等」这一
    对称关系（ON/ON 与 OFF/OFF 都必须 OFF）。比较器无法区分「两个都在放电」与「只有一个
    在放电」，因为两者在时间上完全重合 ⇒ 方案A 结构上不可能表达异或。
    ⇒ 选 方案B：D = (F ∧ ¬H) ∨ (¬F ∧ H)。

方案B 的接线（两个尝试共用同一拓扑，只差相位标定与干预门自持）
--------------------------------------------------------------
    b 的副本（关键）：Ea/Eb 不能直接当复位端，比较器读的是「首脉冲先后」，需要一条和 Ea
      对称、延时相同的复位通路。故每条 b 都过一个「无自持副本」：
          B_F / B_H :  Eb → +60（唯一驱动，无自持）
          副本放电后 v 清零 ⇒ 不锁存、忠实镜像 Eb，只多 1 拍延迟。
      F = Ea 置位 + B_F 复位 + 自持   （事实世界）
      H = Ea 置位 + B_H 复位 + 自持   （假设世界）—— 与 F 完全对称
    干预门 G：G → B_H 抑制 W_GATE
        解析：G 放电当拍 B_H 收到 gain*W_GATE，与 Eb 的 +18 相抵后必须 < 阈
              ⇒ B_H 恒静默 ⇒ H 的复位端被截断 ⇒ H 只剩 Ea 的推动。
        标定：B_H 首脉冲当拍 v_rest*d + tonic + gain*(W_SET + W_GATE) < 1 ⇒ |W_GATE| > 59.24
              取 −100 = 1.69× 余量。
        ⚠ 不能直接抑制 Eb 本体：E 链是 +30 串联回路，杀掉 Eb 会截断 b 之后整段链，
           Ea/Eb 的先后语义随之崩塌；所以用「副本 + 门」而不是「抑制源」。
    差异检测（方案B 异或）：
        NFF = Z 常驱动 − F 抑制      NFH = Z 常驱动 − H 抑制
        P   = F ∧ ¬H   (W_AND ×2)    Q   = ¬F ∧ H   (W_AND ×2)
        D   = P ∨ Q    (W_OR ×2) + 自持
    相位要求（尝试 2 的新增认知，尝试 1 就是死在这里）：
        AND 的判决条件是「两路连续共发 ≥ 6 拍」：
            v_ss(2W) − (v_ss(2W) − v_rest)*d^n ≥ 1 ⇒ n ≥ 5.51 ⇒ n = 6
        所以 NOT 门 / OR 门必须是「周期 1」源。若用 P31 的 W_NOT_Z=+0.2 / W_NOT_INH=−0.25，
        NOT 的 v_ss 只有 1.1033 ⇒ 放电后要 12 拍才爬回阈值 ⇒ 它是 T=12 弛豫振荡器
        （实测间隔集合 [12]），AND 永远等不到 6 拍共发 ⇒ 异或点不亮。
        周期 1 条件：放电后 v=0，单拍需 tonic + gain*W ≥ 1 ⇒ W_Z ≥ 2.867
        抑制条件：抑制源也是周期 1 ⇒ 稳态 gain*(W_Z + W_INH) + tonic < 1 ⇒ W_Z+W_INH < 0.1376
        ⇒ 尝试 2 取 W_NOT_Z=W_OR=+3.0（1.05× 下限），W_NOT_INH=−4.0（合成 −1.0 ⇒ v_ss=−0.88）
    干预门的持续性（尝试 1 的第二个死因）：
        尝试 1 的 G 没有自持边，只在前 150 拍（刺激窗）放电，撤刺激后门自动打开，
        BH 在 Eb 最后一拍（t=160）复活一次 → H 被复位 → H 从 161 起灭。
        ⇒ 尝试 2 加 G → G 自持 +30：干预全程有效，且 G 关时完全静默（v_rest 无输入），
          四组共用同一套接线，只改干预信号。

实验矩阵（4 组，X4 是核心）
--------------------------
    组   a vs b        G     H 期望  F 期望  D 期望(异或)
    X1   a>b 真(远)   OFF    ON      ON      OFF
    X2   a>b 真        ON     ON      ON      OFF
    X3   a<b (近)     OFF    OFF     OFF     OFF
    X4   a<b          ON     ON      OFF     ON

判据：F/H 各自末窗符合表；D 在 X4 亮、X1/X3 不亮；X2 如实报告；链外残余 0；nnz 自检；
      失败则打印 F/H/D 末 30 拍 + 末电位，区分「相位问题」与「异或表达不了」。

硬约束：一次运行到底；两套方案（T1/T2，同一份日志里都跑）；不做参数搜索；
        数据只用 data/fly-data-depth20 → data/fly-data-cf。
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
DCF = os.path.join(ROOT, "data", "fly-data-cf")               # 本次新建
LOG_PATH = os.path.join(ROOT, "results", "p33_cf.log")

STEPS = 300
STIM_STEPS = 150
DRIVE = 25.0
GAIN = 0.3

CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

W_SET = 60.0            # Ea/Eb → 比较器 置位
W_RST = -60.0           # 副本   → 比较器 复位
W_SELF = 30.0           # 自持

W_AND = 0.103           # 双路 → AND（P26 实测；单路 0.9428 静默 / 双路 1.1133 放电）
W_GATE = -100.0         # G → B_H（干预门；解析下限 59.24，1.69× 余量）

BASE_NNZ = 25582997
CELL_TYPE = "KCab"
TRACE_N = 30
LATE_T = 200
LATE_T2 = 220           # P31 推荐观察窗（次读法）
LO_LBL = "(≥200)"
LO_LBL2 = "(≥220)"

E = [1740, 2971, 11822, 13293, 14360, 28085, 29124, 29903, 31701, 35691,
     40681, 41911, 42306, 44874, 46111, 50121, 50357, 51996, 52030, 52527]
I_LIST = [80, 72, 569, 21, 325, 1098, 480, 221, 1220, 31,
          1387, 2351, 105, 507, 124, 478, 126921, 348, 220, 144350]

# 11 个读出节点：F/H 两世界、B_F/B_H 副本、G 干预门、NOT×2、AND×2、OR(D)、Z 常驱动
NEED = ["F", "H", "BF", "BH", "G", "NFF", "NFH", "P", "Q", "D", "Z"]

A_FAR, B_FAR = 10, 4      # a 比 b 远（a 的链索引更大 ⇒ 首脉冲更晚 ⇒ 事实世界 ON）
A_NEAR, B_NEAR = 4, 10    # a 比 b 近

GROUPS = [
    dict(tag="X1", a=A_FAR,  b=B_FAR,  g=False, exp_F=True,  exp_H=True,  exp_D=False,
         note="a>b 真，无干预；两世界相同"),
    dict(tag="X2", a=A_FAR,  b=B_FAR,  g=True,  exp_F=True,  exp_H=True,  exp_D=False,
         note="a>b 真 + 干预 b；结论不变 ⇒ 两世界仍相同"),
    dict(tag="X3", a=A_NEAR, b=B_NEAR, g=False, exp_F=False, exp_H=False, exp_D=False,
         note="a<b，无干预；两世界相同"),
    dict(tag="X4", a=A_NEAR, b=B_NEAR, g=True,  exp_F=False, exp_H=True,  exp_D=True,
         note="a<b + 干预 b；b 被拿掉后 a 单独推动 ⇒ 结论翻转 ⇒ 两世界不同 【核心】"),
]

ATTEMPTS = [
    dict(tag="T1", w_z=0.20, w_inh=-0.25, w_or=0.20, g_self=False, d_self=True,
         desc="沿用 P31 门权重（NOT/OR 为 T=12 弛豫振荡器）+ G 无自持（门只在前 150 拍有效）"),
    dict(tag="T2", w_z=3.00, w_inh=-4.00, w_or=3.00, g_self=True, d_self=True,
         desc="NOT/OR 标定为周期 1 源（W≥2.867 解析下限）+ G 加自持（干预全程有效）；D 仍自持"),
    dict(tag="T3", w_z=3.00, w_inh=-4.00, w_or=3.00, g_self=True, d_self=False,
         desc="同 T2，唯一改动：去掉 D 自持 —— XOR 的输出是「读」不是「锁」"),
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
        return dict(G=None, lock=None, stable_n=0, gaps=[])
    G = g[-1]
    j = len(g) - 1
    while j >= 0 and g[j] == G:
        j -= 1
    start = j + 1
    return dict(G=int(G), lock=int(ts[start]), stable_n=len(g) - start, gaps=sorted(set(g)))


def expected_new(W_base, spec):
    pairs = {(post, pre) for pre, post, w in spec}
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


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr("═")
    log("P33  真实回路反事实推理：复制两套比较器（F 事实 / H 假设）+ 干预门 G + 异或差异检测 D")
    log(f"时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    hr("═")

    # ─────────────────────────────── [0] 数据目录
    log("\n[0] 建 data/fly-data-cf（从 fly-data-depth20 复制；不碰其他 fly-data-* 副本）")
    if os.path.isdir(DCF):
        for _ in range(5):
            try:
                shutil.rmtree(DCF)
                break
            except Exception:                                   # noqa: BLE001
                time.sleep(1.0)
        log("    已删除旧的 fly-data-cf")
    os.makedirs(DCF, exist_ok=True)
    for fn in ("brain.npz", "weights.npz"):
        shutil.copy2(os.path.join(D20, fn), os.path.join(DCF, fn))
    same = (open(os.path.join(D20, "weights.npz"), "rb").read()
            == open(os.path.join(DCF, "weights.npz"), "rb").read())
    for fn in ("brain.npz", "weights.npz"):
        log(f"    {fn:12s} {os.path.getsize(os.path.join(DCF, fn)) / 1e6:8.1f} MB")
    log(f"    与 depth20 逐字节相同：{same}  {'✓' if same else '✗'}")

    # ─────────────────────────────── [A] 基线校验
    log("\n[A] 读基线 W，校验 E 链 / I 回路 / nnz")
    W0 = read_W(DCF)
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
    log(f"    抑制 {len(E)} 对（E→I +{W_EI:g} / I→E {W_IE:+g}）：{'✓' if ok_inh else '✗'}")

    # ─────────────────────────────── [B] 选 11 个读出节点
    log("\n[B] 选 11 个读出节点（KCab；与 E/I 无原生边；无自接边；两两无原生边）")
    log("    排序改为「原生出权重最小优先」：11 个周期 1 源会同时放电，")
    log("    必须让任意下游单源 v_ss ≤ 1（否则会点亮链外神经元，残余 ≠ 0）")
    with np.load(os.path.join(DCF, "brain.npz")) as meta:
        cell_type = meta["cell_type"].astype(str)
        superclass = meta["superclass"].astype(str)
    members = np.flatnonzero(cell_type == CELL_TYPE)
    in_deg = np.diff(W0.indptr)
    out_deg = np.bincount(W0.indices, minlength=W0.shape[0]).astype(np.int64)
    chain_nodes = list(E) + list(I_LIST)
    banned = set(chain_nodes)
    cand, n_clash = [], 0
    for c in members.tolist():
        if c in banned or "sensory" in str(superclass[c]):
            continue
        clash = any(edge_val(W0, e, c) is not None or edge_val(W0, c, e) is not None
                    for e in chain_nodes)
        if clash or edge_val(W0, c, c) is not None:
            n_clash += 1
            continue
        if out_wmax(W0, c) > 0.12:
            continue
        cand.append(c)
    cand.sort(key=lambda c: (round(out_wmax(W0, c), 6), int(out_deg[c]), c))
    log(f"    cell_type={CELL_TYPE} {len(members):,} 个；剔除有原生边 {n_clash:,} 个；"
        f"合格（max|w_out|≤0.12）{len(cand):,} 个")

    def out_edges(c):
        s, e = int(W0.indptr[c]), int(W0.indptr[c + 1])
        return [(int(W0.indices[k]), float(W0.data[k])) for k in range(s, e)]

    def free_between(a, b):
        return (edge_val(W0, a, b) is None) and (edge_val(W0, b, a) is None)

    picked = []
    for c in cand:
        if all(free_between(c, p) for p in picked):
            picked.append(c)
        if len(picked) == len(NEED):
            break
    NODE = dict(zip(NEED, [int(v) for v in picked]))
    for nm in NEED:
        c = NODE[nm]
        log(f"    ⇒ {nm:<4s} = #{c:<7d} out_deg={int(out_deg[c]):>3d} in_deg={int(in_deg[c]):>3d} "
            f"max|w_out|={out_wmax(W0, c):.6f}（单步注入 {GAIN * out_wmax(W0, c):.6f}）")
    pair_free = all(free_between(NODE[NEED[i]], NODE[NEED[j]])
                    for i in range(len(NEED)) for j in range(i + 1, len(NEED)))
    log(f"    {len(NEED)} 节点两两无原生边：{'✓' if pair_free else '✗'}")

    sumw = defaultdict(float)
    for nm in NEED:
        for t, w in out_edges(NODE[nm]):
            sumw[t] += abs(w)
    mx = max(sumw.values()) if sumw else 0.0
    thr = (1.0 - 0.772332) / 1.6550
    over = sum(1 for x in sumw.values() if x >= thr)
    log(f"    下游累计 |w| ：目标数 {len(sumw):,}  最大 {mx:.4f}  超阈(≥{thr:.4f}) 的目标 {over} 个")
    log(f"    解析：单目标 ΣW<{thr:.4f} ⇒ v_ss<1 ⇒ 永不开火 ⇒ 残余 0"
        f"  {'✓' if over == 0 else '⚠ 有 ' + str(over) + ' 个目标可能被点亮（看实测残余）'}")

    F, H = NODE["F"], NODE["H"]
    BF, BH = NODE["BF"], NODE["BH"]
    G, Z = NODE["G"], NODE["Z"]
    NFF, NFH = NODE["NFF"], NODE["NFH"]
    P, Q, D = NODE["P"], NODE["Q"], NODE["D"]

    # ─────────────────────────────── [C] 加载 / 静息
    log("\n[C] 首批加载 FlyBrain（未接线），CSC 自检 + 静息电平")
    fb = load_fb(DCF, "depth20-orig")
    ok_csc = all(abs((fb_edge(fb, E[i + 1], E[i]) or -1) - CHAIN_W) < 1e-3 for i in range(3))
    log(f"        fb_edge(post=E(i+1), pre=E(i)) = +{CHAIN_W:g} 三次：{'✓' if ok_csc else '✗'}   "
        f"反向对照 {fb_edge(fb, E[0], E[1])}（应 None）")
    fb.gain = GAIN
    fb.reset(seed=11)
    blank = sum(len(np.asarray(fb.step()).ravel()) for _ in range(60))
    log(f"        真空跑 60 步：全脑放电 {blank:,}  {'✓ 基线静默' if blank == 0 else '⚠ 不静默'}")
    decay, tonic = float(fb.decay), float(fb.tonic)
    v_rest = tonic / (1 - decay)
    v_meas = float(np.asarray(fb.v[NODE["F"]]).ravel()[0])
    log(f"        静息：解析 {v_rest:.6f}  实测 v[F] {v_meas:.6f}")
    del fb
    gc.collect()

    d = decay

    def vss(W):
        return v_rest + GAIN * W / (1 - decay)

    def w_needed_periodic(T, pulse=1):
        v_pre = v_rest * (1 - d ** (T - pulse))
        for _ in range(pulse):
            v_pre = v_pre * d + tonic
        return (1.0 - v_pre) * (1 - d) / (1 - d ** pulse)

    wr = {T: w_needed_periodic(T) / GAIN for T in (12, 16, 20)}
    w_p1 = (1.0 - tonic) / GAIN          # 周期 1 源下限：放电后 v=0，单拍 tonic+gain*W ≥ 1
    w_p1_lim = (1 - decay - tonic) / GAIN  # 抑制后稳态必须 < 阈

    # ─────────────────────────────── [D] W 表 + 方案推演
    hr("═")
    log("[D] W 标定 + 差异检测方案推演（先推演 → 定期望 → 再跑）")
    hr("═")
    log(f"    v ← v*decay + gain*ΣW*s + tonic    decay={decay:.6f}  tonic={tonic:.4f}  gain={GAIN:g}")
    log(f"    v_rest = {v_rest:.6f}   v_ss(W) = {v_rest:.4f} + {GAIN / (1 - decay):.4f}*W")
    log(f"    阈值 W_single = {w_p1_lim:.6f}   稀疏口径 W_min(12)={wr[12]:.4f} W_min(16)={wr[16]:.4f}")
    log(f"    周期 1 源下限（本轮新增口径）W ≥ (1−tonic)/gain = {w_p1:.4f}")
    log("")
    rows = [
        ("W_SET",  f"{W_SET:+g}",  "Ea → F/H 置位",   vss(W_SET),  "比较器置位；单脉冲 +18 ⇒ 必跨阈（P31 同值）"),
        ("W_RST",  f"{W_RST:+g}",  "B_F/B_H → F/H 复位", vss(W_RST), "比较器复位；后到者定态（P31 同值）"),
        ("W_SELF", f"{W_SELF:+g}", "F/H/D/Z/G 自持",  vss(W_SELF), "锁存 v_ss≫1 ⇒ 末窗周期 1（P31 同值）"),
        ("副本",   "无自持",        "B_F/B_H",         vss(W_SET),  "放电后清零 ⇒ 忠实镜像 Eb，只慢 1 拍"),
        ("W_AND",  f"{W_AND:+.4f}", "P/Q 双路",        vss(W_AND),
         f"单路 {vss(W_AND):.4f} 静默 / 双路 {vss(2 * W_AND):.4f} 放电（P26/P31 实测）"),
        ("W_GATE", f"{W_GATE:+g}", "G → B_H 抑制",    vss(W_SET + W_GATE), "干预门；见下方标定"),
    ]
    log(f"    {'符号':<8s}{'值':>9s}  {'边':<20s}{'合成v_ss':>9s}  依据")
    for nm, w, ed, ss, why in rows:
        log(f"    {nm:<8s}{w:>9s}  {ed:<20s}{ss:>9.4f}  {why}")
    log("")
    for att in ATTEMPTS:
        log(f"    [{att['tag']}] W_NOT_Z={att['w_z']:+.4f}  W_NOT_INH={att['w_inh']:+.4f}  "
            f"W_OR={att['w_or']:+.4f}  G 自持={'有' if att['g_self'] else '无'}"
            f"  D 自持={'有' if att['d_self'] else '无'}"
            f"   ⇒ NOT 合成 v_ss={vss(att['w_z'] + att['w_inh']):.4f}（<1 ⇒ 被抑制时静默）"
            f" / 常驱动 v_ss={vss(att['w_z']):.2f}")
        log(f"          {att['desc']}")
    log("")
    gate_need = (v_rest * d + tonic + GAIN * W_SET - 1.0) / GAIN
    log("    W_GATE 标定（唯一新权重，解析非搜索）：")
    log(f"        B_H 在 Eb 首脉冲当拍：v_rest*d + tonic + gain*(W_SET + W_GATE) 必须 < 1")
    log(f"        v_rest*d = {v_rest * d:.4f} ⇒ 要求 |W_GATE| > {gate_need:.2f}")
    log(f"        取 |W_GATE| = {abs(W_GATE):g} = {abs(W_GATE) / gate_need:.2f}× 余量"
        f"（当拍合成 {v_rest * d + tonic + GAIN * (W_SET + W_GATE):.4f} < 1 ⇒ 永不开火）")
    log(f"        G 关时 G 完全静默（v_rest={v_rest:.4f} 无输入）⇒ 四组共用同一套接线，只改干预信号")
    log("")
    log("    NOT/OR 相位标定（尝试 2 的依据）：")
    log(f"        周期 1 要求：失火后 v=0，下一拍 tonic + gain*W ≥ 1 ⇒ W ≥ {w_p1:.4f}")
    log(f"        P31 的 +0.2 只给 v_ss={vss(0.2):.4f}（刚过阈）⇒ 放电后要 12 拍才爬回阈值")
    log(f"        ⇒ 那是 T=12 弛豫振荡器（P31 实测间隔集合 [12]），不是周期 1 源")
    log(f"        AND 需要两路连续共发 6 拍；T=12 源每 12 拍才来 1 拍 ⇒ 异或永远点不亮")
    log(f"        抑制要求：W_Z + W_INH < {w_p1_lim:.4f}（稳态 v_ss < 1）")
    log(f"        ⇒ W_NOT_Z=W_OR=+3.0（{3.0 / w_p1:.2f}× 下限）；W_NOT_INH=−4.0（合成 −1.0）")
    log("")
    log("    方案A（D 直连比较器，后写者胜）推演 —— 舍弃：")
    log("      D 有自持 ⇒ 锁存器，极性由「最后一次不对称到达的脉冲」决定。")
    log("      四格里 F 与 H 由同一对源驱动、首次放电只差 0~2 拍、稳定后都以周期 1 放电：")
    log("        X1/X2  F=ON H=ON ⇒ 每拍 +60 与 −60 同拍到达、净输入 0 ⇒ D 只能靠初值，")
    log("               ON/OFF 由最开始一两拍的偶然相位决定，与语义无关（不可判）。")
    log("        X4     F=OFF H=ON ⇒ 只有 H 放电；H 接复位端 ⇒ D 恒 OFF（与期望相反）；")
    log("               改接置位端则 X1/X2 仍卡在「同拍抵消」不可判。")
    log("      根本原因：「后写者胜」编码的是「谁更晚」这一不对称顺序关系；D 要的是")
    log("      「不相等」这一对称关系（ON/ON 与 OFF/OFF 都必须 OFF）。比较器无法区分")
    log("      「两个都在放电」与「只有一个在放电」，因为两者在时间上完全重合。")
    log("      ⇒ 方案A 结构上不可能表达异或。")
    log("    方案B（异或，采用）：D = (F ∧ ¬H) ∨ (¬F ∧ H) = F ⊕ H")
    log(f"      AND 跨阈所需连续共发拍数：1.1133 − (1.1133−{v_rest:.4f})*d^n ≥ 1 ⇒ n ≥ "
        f"{np.log((vss(2 * W_AND) - 1) / (vss(2 * W_AND) - v_rest)) / np.log(d):.2f} ⇒ n = 6 拍")
    log("      ⇒ 瞬态里「F 已亮、H 未亮」的 1~2 拍不足以点亮 P/Q，可安全读末窗。")

    # ─────────────────────────────── 执行器
    watch_all = E + list(I_LIST) + [NODE[n] for n in NEED]

    def build_spec(a, b, att):
        Ea, Eb = E[a], E[b]
        spec = [
            (Ea, F,  W_SET,   f"E{a}(#{Ea}) → F 置位【事实世界】"),
            (Eb, BF, W_SET,   f"E{b}(#{Eb}) → B_F 置位（b 副本，无自持）"),
            (BF, F,  W_RST,   f"B_F → F 复位"),
            (F,  F,  W_SELF,  f"F → F 自持"),
            (Ea, H,  W_SET,   f"E{a}(#{Ea}) → H 置位【假设世界】"),
            (Eb, BH, W_SET,   f"E{b}(#{Eb}) → B_H 置位（b 副本）"),
            (G,  BH, W_GATE,  f"G → B_H 抑制({W_GATE:g})【干预门：截断 b】"),
            (BH, H,  W_RST,   f"B_H → H 复位"),
            (H,  H,  W_SELF,  f"H → H 自持"),
            (Z,  NFF, att["w_z"],   f"Z → NFF 常驱动({att['w_z']:+g})"),
            (F,  NFF, att["w_inh"], f"F → NFF 抑制({att['w_inh']:+g})  ⇒ NFF = ¬F"),
            (Z,  NFH, att["w_z"],   f"Z → NFH 常驱动({att['w_z']:+g})"),
            (H,  NFH, att["w_inh"], f"H → NFH 抑制({att['w_inh']:+g})  ⇒ NFH = ¬H"),
            (F,  P,  W_AND,   f"F → P（F ∧ ¬H）"),
            (NFH, P, W_AND,   f"¬H → P"),
            (NFF, Q, W_AND,   f"¬F → Q"),
            (H,  Q,  W_AND,   f"H → Q（¬F ∧ H）"),
            (P,  D,  att["w_or"], f"P → D ①({att['w_or']:+g})"),
            (Q,  D,  att["w_or"], f"Q → D ②  ⇒ D = P ∨ Q = F ⊕ H"),
            (Z,  Z,  W_SELF,  f"Z → Z 自持（常驱动源）"),
        ]
        if att["d_self"]:
            spec.append((D, D, W_SELF, f"D → D 自持（锁存）"))
        if att["g_self"]:
            spec.append((G, G, W_SELF, f"G → G 自持（干预全程有效）"))
        return spec

    def execute(label, spec, stim_nodes, note=""):
        log(f"\n  ── {label}" + (f"  {note}" if note else ""))
        for pre, post, w, lab in spec:
            old = edge_val(W0, pre, post)
            log(f"     接线 {lab:<42s} W[{post}, {pre}] += {w:+g}"
                f"  原值 {old if old is not None else '无(新增)'} → {(old or 0.0) + w:+g}")
        n_new = expected_new(W0, [(x, y, z) for x, y, z, _ in spec])
        Wn = add_edges(W0, [(x, y, z) for x, y, z, _ in spec])
        nnz_ok = (Wn.nnz == BASE_NNZ + n_new)
        log(f"     nnz 自检：{BASE_NNZ:,} + {n_new} = {BASE_NNZ + n_new:,}  实测 {Wn.nnz:,}  "
            f"{'✓' if nnz_ok else '✗'}")
        sz = save_W(DCF, Wn)
        del Wn
        gc.collect()
        log(f"     写盘 {sz / 1e6:.1f} MB；刺激 {[f'#{n}' for n in stim_nodes]} × {DRIVE:g}"
            f"（前 {STIM_STEPS} 步）")
        fb = load_fb(DCF, label)
        bad = [(lab, fb_edge(fb, post, pre)) for pre, post, w, lab in spec
               if not (isinstance(fb_edge(fb, post, pre), float)
                       and abs(fb_edge(fb, post, pre) - ((edge_val(W0, pre, post) or 0.0) + w)) < 1e-4)]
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
        log(f"     E 首放 {[r['first'][e] for e in E]}   每跳延迟 {sorted(set(gE)) if gE else '—'}")
        log(f"     E 各节点放电数 {[r['counts'][e] for e in E]}  （总 {e_sum}）")
        out = dict(label=label, resid=resid, nnz_ok=nnz_ok, total=r["total"])
        for nm in NEED:
            n = NODE[nm]
            late = [t for t in r["times"][n] if t >= LATE_T]
            late2 = [t for t in r["times"][n] if t >= LATE_T2]
            li = lock_info(r["times"][n])
            log(f"     {nm:<4s}#{n:<7d} 首放 {str(r['first'][n]):>4s}  总 {r['counts'][n]:>4d}  "
                f"末窗{LO_LBL} {len(late):>3d}  末窗{LO_LBL2} {len(late2):>3d}  "
                f"末电位 {r['v'][n]:.6f}  间隔集合 {li['gaps']}  周期 {li['G']}  锁相 {li['lock']}")
            log(f"          时刻序列 {compress_ranges(r['times'][n])}")
            out[nm] = dict(on=len(late) > 0, late=len(late), late2=len(late2), cnt=r["counts"][n],
                           v_end=r["v"][n], times=r["times"][n], first=r["first"][n],
                           G=li["G"], lock=li["lock"], gaps=li["gaps"])
        out["per_step_raw"] = r["per_step"]
        del fb
        gc.collect()
        return out

    def trace_block(res, nms):
        ps = res["per_step_raw"]
        log("      头 " + "".join(str(t % 10) for t in range(0, TRACE_N)))
        for nm in nms:
            log(f"      {nm:<5s}" + bits(ps, NODE[nm], 0, TRACE_N))
        lo = STEPS - TRACE_N
        log("      尾 " + "".join(str(t % 10) for t in range(lo, STEPS)))
        for nm in nms:
            log(f"      {nm:<5s}" + bits(ps, NODE[nm], lo, STEPS))

    # ─────────────────────────────── [E] 两个尝试 × 四组
    all_res = {}
    for att in ATTEMPTS:
        hr("═")
        log(f"[E-{att['tag']}] {att['desc']}")
        log(f"    W_NOT_Z={att['w_z']:+g}  W_NOT_INH={att['w_inh']:+g}  W_OR={att['w_or']:+g}  "
            f"G 自持={'有' if att['g_self'] else '无'}")
        log("    a=10,b=4 ⇒ a 的链索引更大 ⇒ 首脉冲更晚 ⇒ 事实世界 F=ON 表示「a 比 b 远」")
        hr("═")
        res_att = {}
        for gp in GROUPS:
            stim = [E[0], Z] + ([G] if gp["g"] else [])
            spec = build_spec(gp["a"], gp["b"], att)
            log(f"\n  组 {att['tag']}/{gp['tag']}  a=E{gp['a']}  b=E{gp['b']}  "
                f"G={'ON' if gp['g'] else 'OFF'}   {gp['note']}")
            log(f"      期望：F {'ON' if gp['exp_F'] else 'OFF'}   "
                f"H {'ON' if gp['exp_H'] else 'OFF'}   D {'ON' if gp['exp_D'] else 'OFF'}")
            res_att[gp["tag"]] = execute(f"组 {att['tag']}/{gp['tag']}", spec, stim)
        all_res[att["tag"]] = res_att

        # ── 真值表
        log("\n" + "═" * 104)
        log(f"[F-{att['tag']}] 真值表（末窗 t≥200）")
        log("═" * 104)
        log(f"    {'组':<5s}{'a vs b':<10s}{'G':<6s}{'H实测':<8s}{'H期望':<7s}"
            f"{'F实测':<8s}{'F期望':<7s}{'D实测':<8s}{'D期望':<7s}结论")
        for gp in GROUPS:
            r = res_att[gp["tag"]]
            f_on, h_on, d_on = r["F"]["on"], r["H"]["on"], r["D"]["on"]
            ok = (f_on == gp["exp_F"]) and (h_on == gp["exp_H"]) and (d_on == gp["exp_D"])
            ab = f"a{gp['a']}{'>' if gp['a'] > gp['b'] else '<'}b{gp['b']}"
            log(f"    {gp['tag']:<5s}{ab:<10s}{('ON' if gp['g'] else 'OFF'):<6s}"
                f"{('ON' if h_on else 'OFF'):<8s}{('ON' if gp['exp_H'] else 'OFF'):<7s}"
                f"{('ON' if f_on else 'OFF'):<8s}{('ON' if gp['exp_F'] else 'OFF'):<7s}"
                f"{('ON' if d_on else 'OFF'):<8s}{('ON' if gp['exp_D'] else 'OFF'):<7s}"
                f"{'✓' if ok else '✗'}")
        log("")
        log("    末窗放电数（t≥200 / t≥220）与末电位：")
        for gp in GROUPS:
            r = res_att[gp["tag"]]
            log(f"    {gp['tag']}: F {r['F']['late']:>3d}/{r['F']['late2']:<3d}"
                f"  H {r['H']['late']:>3d}/{r['H']['late2']:<3d}"
                f"  D {r['D']['late']:>3d}/{r['D']['late2']:<3d}"
                f"   |  v_end F {r['F']['v_end']:.4f} H {r['H']['v_end']:.4f} "
                f"D {r['D']['v_end']:.4f} G {r['G']['v_end']:.4f} BH {r['BH']['v_end']:.4f}")
        log("")
        log("    逐拍（前 30 / 末 30）：")
        for gp in GROUPS:
            log(f"    ── {att['tag']}/{gp['tag']}")
            trace_block(res_att[gp["tag"]], ["F", "H", "NFF", "NFH", "P", "Q", "D"])

    # ─────────────────────────────── [G] 判据（逐尝试）
    hr("═")
    log("[G] 判据汇总")
    hr("═")
    verdicts = {}
    for att in ATTEMPTS:
        res_att = all_res[att["tag"]]
        c1 = all((res_att[g["tag"]]["F"]["on"] == g["exp_F"]
                  and res_att[g["tag"]]["H"]["on"] == g["exp_H"]) for g in GROUPS)
        d_x4 = res_att["X4"]["D"]["on"]
        d_x1 = res_att["X1"]["D"]["on"]
        d_x2 = res_att["X2"]["D"]["on"]
        d_x3 = res_att["X3"]["D"]["on"]
        c2 = d_x4 and (not d_x1) and (not d_x2) and (not d_x3)
        c3 = (res_att["X2"]["F"]["on"] == True and res_att["X2"]["H"]["on"] == True)
        c4 = all(res_att[g["tag"]]["resid"] == 0 for g in GROUPS)
        c5 = all(res_att[g["tag"]]["nnz_ok"] for g in GROUPS)
        ok = c1 and c2 and c3 and c4 and c5
        verdicts[att["tag"]] = dict(ok=ok, c1=c1, c2=c2, c3=c3, c4=c4, c5=c5)
        log(f"\n  【{att['tag']}】{att['desc']}")
        log(f"  判据1  F/H 各自末窗符合上表  {'✓ 通过' if c1 else '✗ 未通过'}")
        for gp in GROUPS:
            r = res_att[gp["tag"]]
            good = (r["F"]["on"] == gp["exp_F"] and r["H"]["on"] == gp["exp_H"])
            log(f"    {gp['tag']}  F {'ON ' if r['F']['on'] else 'OFF'}"
                f" (期望 {'ON ' if gp['exp_F'] else 'OFF'})"
                f"   H {'ON ' if r['H']['on'] else 'OFF'}"
                f" (期望 {'ON ' if gp['exp_H'] else 'OFF'})   {'✓' if good else '✗'}")
        log(f"  判据2  D：X4 亮={d_x4}  X1 灭={not d_x1}  X2 灭={not d_x2}  X3 灭={not d_x3}"
            f"  {'✓ 通过' if c2 else '✗ 未通过'}")
        log(f"  判据3  X2 如实报告：F={'ON' if res_att['X2']['F']['on'] else 'OFF'}, "
            f"H={'ON' if res_att['X2']['H']['on'] else 'OFF'}, "
            f"D={'ON' if res_att['X2']['D']['on'] else 'OFF'}"
            f"（干预 b 后结论不变）⇒ F/H 符合={'✓' if c3 else '✗'}，"
            f"D 期望 OFF {'✓' if not d_x2 else '✗'}")
        log(f"  判据4  链外残余 " + "  ".join(f"{g['tag']}={res_att[g['tag']]['resid']}"
                                             for g in GROUPS)
            + f"  {'✓ 全部 0' if c4 else '✗'}")
        log(f"  判据5  nnz 自检 {[res_att[g['tag']]['nnz_ok'] for g in GROUPS]}  "
            f"{'✓' if c5 else '✗'}")
        log(f"  ⇒ {att['tag']} 总判：{'全部通过' if ok else '未通过'}")

    # ─────────────────────────────── [H] 失败机制分析
    hr("═")
    log("[H] 失败机制分析（逐尝试；区分「相位问题」与「异或本身表达不了」）")
    hr("═")
    for att in ATTEMPTS:
        res_att = all_res[att["tag"]]
        fail = [gp for gp in GROUPS
                if (res_att[gp["tag"]]["F"]["on"] != gp["exp_F"]
                    or res_att[gp["tag"]]["H"]["on"] != gp["exp_H"]
                    or res_att[gp["tag"]]["D"]["on"] != gp["exp_D"])]
        log(f"\n  【{att['tag']}】")
        if not fail:
            log("    四组 F/H/D 全部符合期望 ⇒ 无需机制分析。")
            continue
        for gp in fail:
            r = res_att[gp["tag"]]
            f_on, h_on, d_on = r["F"]["on"], r["H"]["on"], r["D"]["on"]
            log(f"    组 {gp['tag']}：F {'ON' if f_on else 'OFF'}(期望{'ON' if gp['exp_F'] else 'OFF'})"
                f"  H {'ON' if h_on else 'OFF'}(期望{'ON' if gp['exp_H'] else 'OFF'})"
                f"  D {'ON' if d_on else 'OFF'}(期望{'ON' if gp['exp_D'] else 'OFF'})")
            ps = r["per_step_raw"]
            lo = STEPS - TRACE_N
            log("      末 30 拍：" + "".join(str(t % 10) for t in range(lo, STEPS)))
            for nm in ["F", "H", "NFF", "NFH", "P", "Q", "D"]:
                log(f"        {nm:<5s}" + bits(ps, NODE[nm], lo, STEPS))
            log("      末电位：" + "  ".join(f"{nm}={r[nm]['v_end']:.6f}"
                                            for nm in ["F", "H", "NFF", "NFH", "P", "Q", "D"]))
            log(f"      G: 末窗{r['G']['late']} 总{r['G']['cnt']} 时刻{compress_ranges(r['G']['times'])}")
            log(f"      BH: 末窗{r['BH']['late']} 总{r['BH']['cnt']} 时刻{compress_ranges(r['BH']['times'])}")
            # 诊断 1：干预门是否全程有效
            if gp["g"] and r["G"]["late"] == 0 and r["G"]["cnt"] > 0:
                log(f"      ⇒ 相位问题①：干预门 G 在 t={r['G']['times'][-1]} 之后就灭了"
                    f"（无自持 ⇒ 撤刺激即开门），B_H 随即复活 → H 被复位")
            elif gp["g"] and r["G"]["cnt"] == 0:
                log("      ⇒ 干预门 G 全程未放电（应检查刺激/自持）")
            # 诊断 2：NOT 门周期
            for nm in ("NFF", "NFH"):
                if r[nm]["G"] == 12:
                    log(f"      ⇒ 相位问题②：{nm} 是 T=12 弛豫振荡器（v_ss={vss(att['w_z']):.4f} 刚过阈，"
                        f"放电后 12 拍才爬回）⇒ AND 的 6 拍连续共发永远不满足")
            # 诊断 3：AND/OR 差多少
            for nm in ("P", "Q"):
                if not r[nm]["on"]:
                    gap = 1.0 - r[nm]["v_end"]
                    log(f"      ⇒ {nm} 未点火：末电位 {r[nm]['v_end']:.6f}，距阈 {gap:.6f}"
                        f"（单路 v_ss={vss(W_AND):.4f} 本来就 < 1 ⇒ 只有稀疏单路输入时必静默）")
            if att["d_self"] and d_on and (r["P"]["late"] == 0 and r["Q"]["late"] == 0):
                log(f"      ⇒ 差异检测结构问题（锁存）：P/Q 末窗都为 0（瞬态过后已无差异），")
                log(f"        但 D 因自持在 t={r['D']['first']} 锁存后一直亮。")
                log(f"        Q 首放 {r['Q']['first']}、总 {r['Q']['cnt']}：只在「F 还在抖、H 已定」")
                log("        的瞬态窗口里成立过一次 ⇒ 锁存把「曾经不同」读成了「现在不同」。")
            if f_on == gp["exp_F"] and h_on == gp["exp_H"] and d_on != gp["exp_D"]:
                log("      判定：F/H 正确 ⇒ 不是相位问题，是差异检测结构（异或表达/读法）问题")
            elif h_on != gp["exp_H"]:
                log("      判定：H 本身不符 ⇒ 相位问题（假设世界的复位端没有被正确截断）")
    # ─────────────────────────────── [I] 结论
    hr("═")
    log("[I] 结论")
    hr("═")
    best = [a["tag"] for a in ATTEMPTS if verdicts[a["tag"]]["ok"]]
    for att in ATTEMPTS:
        v = verdicts[att["tag"]]
        log(f"  {att['tag']}: F/H {v['c1']}  D 选择性 {v['c2']}  残余0 {v['c4']}  nnz {v['c5']}"
            f"  ⇒ {'通过' if v['ok'] else '未通过'}")
    if best:
        log(f"\n  ⇒ 真实脉冲回路做到了反事实推理（通过方案：{'/'.join(best)}）")
        log("    与抽象模型「做不到」的结论相反：差别不在前馈深度，而在「是否复制状态」。")
        log("    神经元一节点只有一状态，但「复制比较器 + 干预门截断一路输入」让两个世界")
        log("    同时存在于不同节点上；异或门在末窗读出「两者不同」这一对称关系。")
    else:
        log("\n  ⇒ 按 [H] 的机制分析如实报告，不调参凑成功。")
        log("    若两个尝试都失败且失败点都落在「相位」（门被撤刺激打开 / NOT 是弛豫振荡器），")
        log("    则结论是「本轮架构不足以表达反事实」，而非「异或表达不了」。")
    log(f"\n输出：{LOG_PATH}")
    hr("═")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        raise
    sys.exit(0)
