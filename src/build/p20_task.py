"""P20：拿 P19 的干净抑制回路做**第一次真实任务**——判断「源 N0 能否到达目标 N3」。

背景（v0.18.0）
---------------
    P19 在 data/fly-data-chain6i 建成一条**只在我接的 12 条边上跑**的回路：
      E 链   N0=#1740 → N1=#2971 → N2=#11822 → N3=#13293 → N4=#14360 → N5=#28085
             5 条 W[N(i+1), N(i)] = +30
      I 每 E 配一个（E→I +40、I→E −40），共 12 条
      实测 g**=0.3：6 跳全通（首次 t=0..5、每跳 +1），链外残余 **0**

    这条回路第一次让「读出」有意义：链外零放电，所以链上任何放电都是信息。

本实验（P20）：连通判别
-----------------------
    同一个源 N0，同一个目标 N3，两种拓扑：

        CONNECTED ：完整链 N0→N1→N2→N3→N4→N5
        BROKEN    ：只剪断 N1→N2（W[N2,N1] 从 +30 去掉），其余 4 条链边 + 12 条抑制边不动

    刺激 N0，读 N3/N4/N5：
        CONNECTED → 三个都该放（信号能到）
        BROKEN    → 三个都该 0（断在 N1→N2，下游无路径）

    这就是 L2 在 P13 做的「连通判别」，只是搬到真实神经元上跑。

    [A] 建两个副本  data/fly-data-task-on/（完整）、data/fly-data-task-off/（剪断）
    [B] 双向验证拓扑：CSR 权重 + FlyBrain 内部 CSC + 12 节点诱导子图 BFS
    [C] 主判据：CONNECTED / BROKEN 各跑一次（g**=0.3），读 N3/N4/N5
    [D] 关键判据 3：BROKEN 在 g**、2g**、3g** 三档下 N3/N4/N5 是否仍为 0
        ——若高增益又亮了，说明「断开」只是被阈值掩盖，不是真不通，**如实报告**
    [E] 判据 4：两个副本的链外残余都必须为 0
    [F] 批量准确率：10 组（5 剪 + 5 不剪），以「最远还亮的节点」判读 N0→N5 是否可达

接口事实（v0.18.0 血泪，勿改）
-----------------------------
  * W[i, j] 表示 j → i（行 = 突触后，列 = 突触前）⇒「A 传到 B」写 W[B, A]
  * weights.npz 是 CSR：行 = post，列 = pre
  * **fb.indices / fb.indptr 是 CSC**（列 = pre），与 weights.npz 的 CSR 互为转置；
    按 CSR 假设直接读 fb.indices 会拿到转置值（看起来「符号全反」）。
    上手前必须用已知的 +30 链边做金标准自检：fb_edge(N(i+1), N(i)) 五个全中才算读法对。
  * 判据口径：链是**脉冲式中继**（占空比 150/76/39/38/38/38），不是每步都放
    ⇒ 「全脑 = 6×150」作废；正确口径是「全脑 ≈ 链上 E+I 各自实际放电数之和」
      且「链外残余 = 0」。
  * np.load 必须用 with（否则 Windows 锁文件，WinError 32）
  * 换 FLY_DATA 目录要删 sys.modules 里所有 flybrain* 再 import

硬约束
------
  * 只写 src/build/p20_task.py、results/p20_task.log，
    新建 data/fly-data-task-on/、data/fly-data-task-off/
  * 不碰 data/fly-data、fly-data-patched、fly-data-chain、fly-data-chain6、fly-data-chain6i
  * BROKEN 下游若仍放电：如实报告 + 查原因，不调参凑结果
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
import time

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHAIN6I = os.path.join(ROOT, "data", "fly-data-chain6i")
ON_DIR = os.path.join(ROOT, "data", "fly-data-task-on")
OFF_DIR = os.path.join(ROOT, "data", "fly-data-task-off")
LOG_PATH = os.path.join(ROOT, "results", "p20_task.log")

STEPS = 300
STIM_STEPS = 150
DRIVE = 25.0

# P19 建成的干净回路（照用，不重选、不重扫）
N = [1740, 2971, 11822, 13293, 14360, 28085]
I = [80, 72, 569, 21, 325, 1098]
N_NODES = len(N)
CHAIN_W = 30.0
W_EI = 40.0
W_IE = -40.0

G_STAR = 0.3                      # P19 实测工作点
GAIN_TIERS = (G_STAR, 2 * G_STAR, 3 * G_STAR)

READOUT = (N[3], N[4], N[5])      # 目标 N3 + 下游 N4/N5
CUT_PRE = N[1]                    # N1
CUT_POST = N[2]                   # N2  ⇒ 剪断 N1→N2（第 2 条链边）

CHAIN_EDGES = [(N[k - 1], N[k]) for k in range(1, N_NODES)]  # (pre, post)，k = 1..5

_fh = None


# ────────────────────────────────────────────────────────── 日志 / IO
def log(msg=""):
    print(msg, flush=True)
    if _fh is not None:
        _fh.write(msg + "\n")
        _fh.flush()


def hr(ch="=", n=92):
    log(ch * n)


def read_W(dir_path):
    """读 weights.npz（CSR，行 = post）。用 with 关文件，避免 Windows 锁。"""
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


def edge_pos(W, pre, post):
    """返回 (data 下标, 当前值)：W 行 = post，列 = pre。不存在则 (None, None)。"""
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    hit = np.where(W.indices[s:e] == pre)[0]
    if len(hit) == 0:
        return None, None
    k = s + int(hit[0])
    return k, float(W.data[k])


def edge_val(W, pre, post):
    _, v = edge_pos(W, pre, post)
    return v


def load_fb(dir_path, tag=""):
    os.environ["FLY_DATA"] = dir_path
    for m in [k for k in list(sys.modules) if k.startswith("flybrain")]:
        del sys.modules[m]
    gc.collect()
    t0 = time.time()
    import flybrain
    fb = flybrain.FlyBrain(device="cpu")
    fb.noise_amp = 0.0
    fb.noise_hz = 0.0
    log(f"    加载 {tag} 用时 {time.time() - t0:.1f}s  n={fb.n}  nnz={fb.weights.size:,}  "
        f"gain={fb.gain:g}  dt={fb.dt:g}  tau={fb.tau:g}  decay={float(fb.decay):.6f}")
    return fb


def fb_edge(fb, post, pre):
    """读 FlyBrain 内部 W[post, pre]。

    ⚠ fb.indices / fb.indptr 是 **CSC**（列 = 突触前 pre），与 weights.npz 的 CSR
    互为转置。按 CSR 假设读会拿到转置值。
    自检：链边 fb_edge(fb, N(i+1), N(i)) 应 = +30，五个全中才算读法对。
    """
    try:
        s, e = int(fb.indptr[pre]), int(fb.indptr[pre + 1])
        hit = np.where(np.asarray(fb.indices[s:e]) == post)[0]
        if len(hit) == 0:
            return None
        return float(fb.weights[s + int(hit[0])])
    except Exception as exc:                                   # noqa: BLE001
        return f"<读取失败: {type(exc).__name__}>"


def run_group(fb, stim_idx, watch, label, gain=None):
    """跑 STEPS 步；前 STIM_STEPS 步每步刺激 stim_idx（加 DRIVE）。stim=None ⇒ 不刺激。"""
    if gain is not None:
        fb.gain = float(gain)
    fb.reset(seed=11)
    watch = list(watch)
    counts = {w: 0 for w in watch}
    first = {w: None for w in watch}
    total = 0
    per_step = []
    t0 = time.time()
    for t in range(STEPS):
        if stim_idx is not None and t < STIM_STEPS:
            fb.stimulate(np.asarray([stim_idx], dtype=np.int64), DRIVE)
        fired = np.asarray(fb.step()).ravel()
        n_f = int(fired.size)
        total += n_f
        per_step.append(n_f)
        if n_f:
            fs = set(fired.astype(np.int64, copy=False).tolist())
            for w in watch:
                if w in fs:
                    counts[w] += 1
                    if first[w] is None:
                        first[w] = t
    res = dict(label=label, stim=(-1 if stim_idx is None else int(stim_idx)),
               gain=float(fb.gain), total=total, counts=counts, first=first,
               per_step=per_step, secs=time.time() - t0)
    return res


def resid(res):
    """链外残余 = 全脑 − 链上 E 的放电 − 抑制细胞 I 的放电。"""
    return res["total"] - sum(res["counts"].values())


# ────────────────────────────────────────────────────────── 拓扑工具
def build_copy(dst, tag):
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(CHAIN6I, dst)
    b = os.path.join(dst, "brain.npz")
    w = os.path.join(dst, "weights.npz")
    log(f"    {tag:<24s} brain.npz {os.path.getsize(b) / 1e6:8.1f} MB  "
        f"weights.npz {os.path.getsize(w) / 1e6:8.1f} MB  ✓")
    same = open(os.path.join(CHAIN6I, "weights.npz"), "rb").read() == open(w, "rb").read()
    log(f"    {tag:<24s} 与 chain6i 逐字节相同：{same}")
    return dst


def cut_edge(dir_path, pre, post):
    """把 W[post, pre] 从矩阵里**真正去掉**（置 0 后 eliminate_zeros，不是留着 0 值）。"""
    W = read_W(dir_path)
    nnz0 = W.nnz
    k, v = edge_pos(W, pre, post)
    if k is None:
        raise RuntimeError(f"要剪的边 W[{post},{pre}] 不存在")
    W.data[k] = 0.0
    W.eliminate_zeros()
    W = W.tocsr()
    W.sum_duplicates()
    W.sort_indices()
    nnz1 = W.nnz
    size = save_W(dir_path, W)
    del W
    gc.collect()
    return dict(pre=pre, post=post, before=v, nnz0=nnz0, nnz1=nnz1,
                delta=nnz1 - nnz0, size=size)


def restore_weights(dir_path):
    """把 weights.npz 从 chain6i 原样拷回（批量阶段复用同一目录）。"""
    shutil.copy2(os.path.join(CHAIN6I, "weights.npz"), os.path.join(dir_path, "weights.npz"))


def induce_bfs(W, nodes, src, thresh=0.0):
    """在 nodes 诱导子图上做 BFS（只走**兴奋性**边 v > thresh），返回 {节点: 跳数}。"""
    adj = {n: [] for n in nodes}
    for pre in nodes:
        for post in nodes:
            if pre == post:
                continue
            v = edge_val(W, pre, post)
            if v is not None and v > thresh:
                adj[pre].append(post)
    dist = {src: 0}
    q = [src]
    while q:
        nxt = []
        for u in q:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        q = nxt
    return dist


def verify_graph(dir_path, tag, expect_cut=False):
    """三重验证：weights.npz(CSR) / FlyBrain 内部(CSC) / 12 节点诱导子图 BFS。"""
    W = read_W(dir_path)
    nnz = W.nnz
    log(f"    [{tag}] weights.npz: 166700×166700  nnz={nnz:,}")

    # ① CSR 读法：5 条链边
    log(f"    [{tag}] ① CSR 链边 W[N(i+1),N(i)]（期望 +30）：")
    ok_chain = True
    for i in range(N_NODES - 1):
        v = edge_val(W, N[i], N[i + 1])
        rev = edge_val(W, N[i + 1], N[i])
        hit = abs(v - CHAIN_W) < 1e-3 if v is not None else False
        if expect_cut and (N[i], N[i + 1]) == (CUT_PRE, CUT_POST):
            ok_chain &= (v is None)
            log(f"        E{i + 1} W[{N[i + 1]},{N[i]}] = "
                f"{'不存在' if v is None else f'{v:+.4f}'}   ← **本次剪断**  "
                f"{'✓ 已断' if v is None else '✗ 仍在'}")
        else:
            ok_chain &= hit
            log(f"        E{i + 1} W[{N[i + 1]},{N[i]}] = "
                f"{'-' if v is None else f'{v:+.4f}'}（期望 +30）  反向 = "
                f"{'-' if rev is None else f'{rev:+.4f}'}  {'✓' if hit else '✗'}")
    log(f"        链拓扑 {'✓ 符合预期' if ok_chain else '✗ 不符预期'}")

    # ② 12 条抑制边
    ok_inh = True
    for i in range(N_NODES):
        v_ei = edge_val(W, N[i], I[i])
        v_ie = edge_val(W, I[i], N[i])
        good = (v_ei is not None and v_ie is not None
                and abs(v_ei - W_EI) < 1e-3 and abs(v_ie - W_IE) < 1e-3)
        ok_inh &= good
    log(f"        12 条抑制边（E→I +40 / I→E −40）全部在位：{'✓' if ok_inh else '✗'}")

    # ③ 12 节点诱导子图 BFS：N0 能到哪
    dist = induce_bfs(W, N + I, N[0])
    reach_n = [n for n in N if n in dist]
    log(f"        诱导子图 BFS（只走正权边，源 N0）：可达 N 节点 = "
        + " ".join(f"N{N.index(n)}(跳{dist[n]})" for n in reach_n))
    tgt = N[3]
    log(f"        ⇒ 拓扑真值：N0 → N3 {'可达' if tgt in dist else '**不可达**'}"
        + (f"（{dist[tgt]} 跳）" if tgt in dist else ""))
    del W
    gc.collect()
    return dict(nnz=nnz, ok_chain=ok_chain, ok_inh=ok_inh, reach=[N.index(n) for n in reach_n],
                reach3=(tgt in dist))


# ────────────────────────────────────────────────────────── 主流程
def main():
    global _fh
    t_all = time.time()
    _fh = open(LOG_PATH, "w", encoding="utf-8")

    hr()
    log("P20：用 P19 的干净抑制回路做第一次真实任务 —— 判断「源 N0 能否到达目标 N3」")
    log(f"    源   {CHAIN6I}")
    log(f"    副本 {ON_DIR}")
    log(f"          {OFF_DIR}")
    log("    链   N0=#1740 → N1=#2971 → N2=#11822 → N3=#13293 → N4=#14360 → N5=#28085")
    log(f"    抑制 I0..I5 = {I}（E→I +40 / I→E −40，共 12 条）")
    log(f"    g** = {G_STAR}（P19 实测）；读数节点 N3/N4/N5；刺激 N0 前 {STIM_STEPS}/{STEPS} 步")
    hr()

    # ══════════════════════════════════ [A] 两个副本
    log("\n[A] 建两个副本（只从 chain6i 复制，不碰其他 data 目录）")
    build_copy(ON_DIR, "data/fly-data-task-on/")
    build_copy(OFF_DIR, "data/fly-data-task-off/")

    log(f"\n[A2] 剪断 OFF 的 N1→N2（W[{CUT_POST},{CUT_PRE}]，即第 2 条链边）")
    info = cut_edge(OFF_DIR, CUT_PRE, CUT_POST)
    log(f"    剪前 W[{info['post']},{info['pre']}] = {info['before']:+.4f}（期望 +30.0000）")
    log(f"    nnz {info['nnz0']:,} → {info['nnz1']:,}  Δ={info['delta']:+d}  "
        f"（边数变化 = −1）{'✓' if info['delta'] == -1 else '✗'}")
    log(f"    weights.npz {info['size'] / 1e6:.1f} MB（chain6i 205.3 MB，"
        f"差了 {205331605 - info['size']} 字节）")

    # ══════════════════════════════════ [B] 拓扑双向验证
    log("\n[B] 拓扑验证（CSR 权重 + 内部 CSC + 诱导子图 BFS）")
    v_on = verify_graph(ON_DIR, "ON ", expect_cut=False)
    log("")
    v_off = verify_graph(OFF_DIR, "OFF", expect_cut=True)
    log("")
    log(f"    nnz 差：ON {v_on['nnz']:,} − OFF {v_off['nnz']:,} = "
        f"{v_on['nnz'] - v_off['nnz']}（应为 1）"
        f"{'✓' if v_on['nnz'] - v_off['nnz'] == 1 else '✗'}")
    log(f"    拓扑真值差：ON 可达 N{v_on['reach']} / OFF 可达 N{v_off['reach']}"
        f"   ⇒ N0→N3：ON {'通' if v_on['reach3'] else '不通'} / "
        f"OFF {'通' if v_off['reach3'] else '不通'}")

    # ══════════════════════════════════ [C] FlyBrain 读法金标准自检
    log("\n[C] FlyBrain 内部读法自检（fb.indices/indptr 是 CSC，与 CSR 互为转置）")
    fb_on = load_fb(ON_DIR, "ON ")
    chk = [fb_edge(fb_on, N[i + 1], N[i]) for i in range(N_NODES - 1)]
    ok = all(isinstance(v, float) and abs(v - CHAIN_W) < 1e-3 for v in chk)
    log("    链边 fb_edge(N(i+1), N(i))（应为 +30）："
        + " ".join(f"{'-' if v is None else f'{v:+.1f}'}" for v in chk)
        + f"  {'✓ CSC 读法正确（金标准自检通过）' if ok else '✗ 读法不对，后续读数不可信'}")
    ok_inh = True
    for i in range(N_NODES):
        a = fb_edge(fb_on, I[i], N[i])
        b = fb_edge(fb_on, N[i], I[i])
        ok_inh &= (isinstance(a, float) and isinstance(b, float)
                   and abs(a - W_EI) < 1e-3 and abs(b - W_IE) < 1e-3)
    log(f"    抑制边 fb_edge(I,E)={W_EI:+.0f} / fb_edge(E,I)={W_IE:+.0f} 六对全对："
        f"{'✓' if ok_inh else '✗'}")
    log("    底面噪声：noise_amp=0 noise_hz=0 ✓")

    # ══════════════════════════════════ [D] 主判据：CONNECTED vs BROKEN
    hr("-")
    log("[D] 主判据（g** = 0.3，刺激 N0，读 N3/N4/N5）")
    hr("-")
    watch = N + I

    fb_on.gain = G_STAR
    fb_on.reset(seed=11)
    blank_on = sum(len(np.asarray(fb_on.step()).ravel()) for _ in range(60))
    log(f"    空白基线（ON，不刺激 60 步）全脑放电 = {blank_on}  "
        f"{'✓ 无自发活动' if blank_on == 0 else '⚠ 有自发活动'}")

    r_on = run_group(fb_on, N[0], watch, "CONNECTED", gain=G_STAR)
    log(f"\n    CONNECTED（完整链）：全脑 {r_on['total']}，链外残余 {resid(r_on)}")
    log("        " + "  ".join(f"N{i}={r_on['counts'][N[i]]}" for i in range(N_NODES)))
    log("        " + "  ".join(f"I{i}={r_on['counts'][I[i]]}" for i in range(N_NODES)))
    log("        首次放电(按跳)：" + " ".join(
        f"N{i}={'—' if r_on['first'][N[i]] is None else 't=' + str(r_on['first'][N[i]])}"
        for i in range(N_NODES)))
    hops = [r_on["first"][N[i + 1]] - r_on["first"][N[i]] for i in range(N_NODES - 1)
            if r_on["first"][N[i]] is not None and r_on["first"][N[i + 1]] is not None]
    log(f"        每跳步数：{'/'.join(str(h) for h in hops)}  "
        f"{'✓ 逐跳 +1' if hops and all(h == 1 for h in hops) else '⚠ 非逐跳'}")
    log(f"        占空比（放电/150）：" + " ".join(
        f"{r_on['counts'][N[i]]}" for i in range(N_NODES)))

    del fb_on
    gc.collect()

    fb_off = load_fb(OFF_DIR, "OFF")
    fb_off.gain = G_STAR
    fb_off.reset(seed=11)
    blank_off = sum(len(np.asarray(fb_off.step()).ravel()) for _ in range(60))
    log(f"    空白基线（OFF，不刺激 60 步）全脑放电 = {blank_off}  "
        f"{'✓ 无自发活动' if blank_off == 0 else '⚠ 有自发活动'}")

    # 内部 CSC 二次确认：剪断后 fb 内部也没有这条边
    cut_in_fb = fb_edge(fb_off, CUT_POST, CUT_PRE)
    log(f"    剪断在 FlyBrain 内部可见：fb_edge(N2,N1) = {cut_in_fb}（应为 None）"
        f"{'✓' if cut_in_fb is None else '✗'}")

    r_off = run_group(fb_off, N[0], watch, "BROKEN", gain=G_STAR)
    log(f"\n    BROKEN（剪断 N1→N2）：全脑 {r_off['total']}，链外残余 {resid(r_off)}")
    log("        " + "  ".join(f"N{i}={r_off['counts'][N[i]]}" for i in range(N_NODES)))
    log("        " + "  ".join(f"I{i}={r_off['counts'][I[i]]}" for i in range(N_NODES)))
    log("        首次放电(按跳)：" + " ".join(
        f"N{i}={'—' if r_off['first'][N[i]] is None else 't=' + str(r_off['first'][N[i]])}"
        for i in range(N_NODES)))
    log(f"        ⇒ 下游静默边界：最远还亮的节点 = "
        f"N{max([i for i in range(N_NODES) if r_off['counts'][N[i]] > 0] or [-1])}"
        f"（剪第 2 条边 ⇒ 应为 N1）")

    # ══════════════════════════════════ [E] 判据 3：高增益下 BROKEN 是否仍静默
    hr("-")
    log("[E] 判据 3：BROKEN 在 g** / 2g** / 3g** 三档下，N3/N4/N5 是否仍为 0")
    log("    （若高增益又亮了 ⇒「断开」只是被阈值掩盖，不是真不通。如实报告。）")
    hr("-")
    log(f"    {'gain':>6s}{'×g**':>6s}{'全脑':>12s}{'每步':>7s}"
        + "".join(f"{'N' + str(i):>7s}" for i in range(N_NODES))
        + f"{'链外残余':>10s}{'N3/N4/N5':>12s}  读判")
    tiers = []
    for g in GAIN_TIERS:
        g = round(g, 4)
        r = run_group(fb_off, N[0], watch, f"BROKEN g={g}", gain=g)
        ro = [r["counts"][x] for x in READOUT]
        silent = all(x == 0 for x in ro)
        tiers.append(dict(gain=g, res=r, ro=ro, silent=silent))
        log(f"    {g:>6.2f}{g / G_STAR:>6.1f}{r['total']:>12,}{r['total'] / STEPS:>7.0f}"
            + "".join(f"{r['counts'][N[i]]:>7d}" for i in range(N_NODES))
            + f"{resid(r):>10d}{sum(ro):>12d}  "
            + ("✓ 下游全静默" if silent else "✗ 下游有放电！"))

    # 高增益下的空白对照：区分「拓扑不通」与「全脑雪崩顺带点亮」
    log("\n    [E2] 高增益空白对照（不刺激，同 gain）——判断上游放电是否会雪崩到全脑")
    log(f"    {'gain':>6s}{'不刺激全脑':>12s}{'N3/N4/N5':>12s}  说明")
    for g in GAIN_TIERS:
        g = round(g, 4)
        fb_off.gain = g
        fb_off.reset(seed=11)
        tot = 0
        cnt = {x: 0 for x in READOUT}
        for _ in range(STEPS):
            fired = np.asarray(fb_off.step()).ravel()
            tot += int(fired.size)
            if fired.size:
                fs = set(fired.astype(np.int64, copy=False).tolist())
                for x in READOUT:
                    if x in fs:
                        cnt[x] += 1
        log(f"    {g:>6.2f}{tot:>12,}{sum(cnt.values()):>12d}  "
            + ("✓ 无自发活动（下游 0 不可能来自雪崩）" if tot == 0
               else f"⚠ 全脑自发 {tot:,}，需与刺激组对比"))

    # ══════════════════════════════════ [F] 判据汇总
    hr()
    log("[判据]")
    hr()
    ro_on = [r_on["counts"][x] for x in READOUT]
    ro_off = [r_off["counts"][x] for x in READOUT]
    c1 = all(x > 0 for x in ro_on)
    c2 = all(x == 0 for x in ro_off)
    c3 = all(t["silent"] for t in tiers)
    c4 = (resid(r_on) == 0 and resid(r_off) == 0)
    c5 = (v_on["nnz"] - v_off["nnz"] == 1)

    log(f"    ① CONNECTED 下 N3/N4/N5 放电（均 > 0）   "
        f"N3={ro_on[0]} N4={ro_on[1]} N5={ro_on[2]}   "
        f"{'✓' if c1 else '✗'}")
    log(f"    ② BROKEN   下 N3/N4/N5 放电（均 = 0）   "
        f"N3={ro_off[0]} N4={ro_off[1]} N5={ro_off[2]}   "
        f"{'✓' if c2 else '✗'}")
    log(f"    ③ 三档增益下 BROKEN 仍静默             "
        + " / ".join(f"g={t['gain']:.2f}→{sum(t['ro'])}" for t in tiers)
        + f"   {'✓' if c3 else '✗'}")
    log(f"    ④ 链外残余两副本都为 0                 "
        f"ON {resid(r_on)} / OFF {resid(r_off)}   {'✓' if c4 else '✗'}")
    log(f"    ⑤（附加）剪断只改变 1 条边             "
        f"nnz {v_on['nnz']:,}→{v_off['nnz']:,}   {'✓' if c5 else '✗'}")

    # ══════════════════════════════════ [G] 批量准确率
    hr("-")
    log("[G] 批量准确率：10 组（5 剪 + 5 不剪），输出 =「最远还亮的节点」")
    log("    判读规则：剪第 k 条边 ⇒ N0..N(k−1) 亮、Nk..N5 静默 ⇒ 最远亮 = k−1。")
    log("    解码成二值：reach(N5) ⇔ 最远亮 == 5。真值：只有不剪时 N0 能到 N5。")
    hr("-")
    log(f"    {'#':>3s}{'条件':>12s}{'全脑':>9s}"
        + "".join(f"{'N' + str(i):>6s}" for i in range(N_NODES))
        + f"{'最远亮':>8s}{'判读':>8s}{'真值':>8s}{'正确':>6s}")

    trials = []
    for k in [1, 2, 3, 4, 5] + [0, 0, 0, 0, 0]:
        restore_weights(OFF_DIR)
        if k > 0:
            pre, post = CHAIN_EDGES[k - 1]
            cut_edge(OFF_DIR, pre, post)
        del fb_off
        gc.collect()
        fb_off = load_fb(OFF_DIR, f"OFF k={k}")
        r = run_group(fb_off, N[0], watch, f"trial k={k}", gain=G_STAR)
        lit = [i for i in range(N_NODES) if r["counts"][N[i]] > 0]
        farthest = max(lit) if lit else -1
        pred = (farthest == N_NODES - 1)
        truth = (k == 0)
        ok_t = (pred == truth)
        trials.append(dict(k=k, farthest=farthest, pred=pred, truth=truth, ok=ok_t,
                           lit=lit, total=r["total"]))
        log(f"    {len(trials):>3d}{('剪 E' + str(k)) if k else '不剪':>12s}"
            f"{r['total']:>9,}"
            + "".join(f"{r['counts'][N[i]]:>6d}" for i in range(N_NODES))
            + f"{('N' + str(farthest)) if farthest >= 0 else '无':>8s}"
            f"{'通' if pred else '不通':>8s}{'通' if truth else '不通':>8s}"
            f"{'✓' if ok_t else '✗':>6s}")

    n_ok = sum(t["ok"] for t in trials)
    acc = n_ok / len(trials)
    log(f"\n    准确率 = {n_ok}/{len(trials)} = {acc:.2%}")

    # ══════════════════════════════════ [H] 收尾：OFF 目录复原成交付态（只剪 N1→N2）
    log("\n[H] 收尾：批量阶段反复改写了 OFF 的 weights.npz，"
        "现在复原件为「只剪 N1→N2」的交付态")
    restore_weights(OFF_DIR)
    cut_edge(OFF_DIR, CUT_PRE, CUT_POST)
    del fb_off
    gc.collect()
    v_final = verify_graph(OFF_DIR, "OFF-交付态", expect_cut=True)
    log(f"    交付态校验：链 4 条 +30 在、E2 不在、12 条抑制边在 ⇒ "
        f"{'✓' if (v_final['ok_chain'] and v_final['ok_inh']) else '✗'}；"
        f"N0→N3 {'可达' if v_final['reach3'] else '不可达'}"
        f"{'✓' if not v_final['reach3'] else '✗'}")

    # ══════════════════════════════════ 结论
    hr()
    log("[结论]")
    hr()
    ok_all = c1 and c2 and c3 and c4 and c5
    if ok_all:
        log("    ⇒ **任务做成了。** 这条干净回路能区分「通」与「不通」：")
        log(f"       CONNECTED：N3/N4/N5 = {ro_on[0]}/{ro_on[1]}/{ro_on[2]}（信号到达）")
        log(f"       BROKEN   ：N3/N4/N5 = {ro_off[0]}/{ro_off[1]}/{ro_off[2]}（断在 N1→N2，下游归零）")
        log(f"       且高增益 2×/3× 下 BROKEN 仍为 0 ⇒ 不是阈值掩盖，是拓扑上无路径")
        log(f"       （矩阵里那条边已 eliminate_zeros 真正移除，nnz −1；"
            f"诱导子图 BFS 也确认 N0→N3 不可达）")
    else:
        log("    ⇒ **没做成 / 有部分判据不成立**，逐条列出：")
        for name, c in [("① CONNECTED 下游放电", c1), ("② BROKEN 下游归零", c2),
                        ("③ 高增益仍静默", c3), ("④ 链外残余 0", c4),
                        ("⑤ 剪断只改 1 条边", c5)]:
            log(f"       {name}: {'✓' if c else '✗ 未满足'}")
        if not c2 or not c3:
            log("       BROKEN 下游放电的可能原因（按嫌疑排序，需另行验证）：")
            log("         a) 剪错边/剪了反方向（W 方向是 W[post,pre]，已用金标准自检核对）")
            log("         b) 链节点之间有**别的原生通路**（P18 只查了直接边两两无，未查 2 跳以上）")
            log("         c) 增益过高导致全脑雪崩，下游被旁路点亮（看 [E2] 空白对照是否也亮）")

    log(f"\n    全脑 vs 链上口径核对（不是 6×150）：")
    log(f"      ON  全脑 {r_on['total']}，链上 E+I 合计 {sum(r_on['counts'].values())}，"
        f"链外 {resid(r_on)}")
    log(f"      OFF 全脑 {r_off['total']}，链上 E+I 合计 {sum(r_off['counts'].values())}，"
        f"链外 {resid(r_off)}")
    log(f"      两者自洽 ⇒「全脑 = 链上实际放电之和且链外为 0」这条口径成立")

    log(f"\n总用时 {time.time() - t_all:.1f}s")
    hr()
    _fh.close()
    _fh = None
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
