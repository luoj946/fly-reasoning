"""P4：端到端 —— L1（果蝇 KC）→ 解析器 → L2（Wilson-Cowan）

之前两段是分开测的：
    L1 符号解码   1.000（s0fix 配置 D）
    L2 可达性     1.000（Wilson-Cowan，w_edge>w_ei）

现在接起来，并暴露一个被忽略的接口问题：

    **token 序列 ≠ 边集合。**
    从 [A, >, B, B, >, C, A, ?, C] 里提取出 [(A,B), (B,C)]，
    需要一层「序列解析器」——这不是 L1 也不是 L2。

    果蝇里有类似机制（song 检测、序列检测器），但它不会自动出现。

接口设计：
    L1:  每个 token → KC 模式 → 与 6 个符号模板的余弦 → 6 维向量 → argmax
    PARSE: 滑动窗口检测 [sym, >, sym] → 边列表
    L2:  边写入 → 扩散 → 目标群是否点亮

端到端准确率 ≈ 各级准确率之积（级联错误）。这是要测的。
"""
from __future__ import annotations

import os
import random
import sys
import time

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")

import numpy as np  # noqa: E402
from flybrain import FlyBrain  # noqa: E402

STEPS = 10
WIN = (5, 10)
DRIVE = 0.3
K = 200
SYMS = list("ABCDEF")
REL = {">": 6, "?": 7}
G = 6

# ---------------- L1
brain = FlyBrain(device="cpu")
brain.noise_amp = 0.0
brain.noise_hz = 0.0
ct = np.array([str(t) for t in brain.cell_type])
orn = sorted({t for t in ct if t.startswith("ORN_")})
in_idx = {t: np.where(ct == t)[0] for t in orn[:8]}
kc_idx = np.where(np.char.startswith(ct, "KC"))[0]
n_kc = len(kc_idx)
mask = np.zeros(brain.n, dtype=bool)
TPL = None
CACHE: dict[str, np.ndarray] = {}


def kwta():
    v = brain.v
    vals = v[kc_idx, 0]
    if len(vals) <= K:
        return
    thr = np.partition(vals, -K)[-K]
    v[kc_idx[vals < thr], 0] = 0.0


def present(ch):
    brain.reset()
    counts = np.zeros(n_kc, dtype=np.float32)
    for t in range(STEPS):
        kwta()
        f = brain.step(inject=[(in_idx[orn[ch]], DRIVE)])
        if f.size and WIN[0] <= t < WIN[1]:
            mask[:] = False
            mask[f] = True
            counts += mask[kc_idx]
    return counts


def build_tpl():
    out = []
    for i in range(6):
        c = present(i)
        n = np.linalg.norm(c)
        out.append(c / n if n > 1e-9 else c)
    return np.array(out)


def encode(tok):
    """返回 (是否关系符号, 符号索引或 None, 6 维置信度)"""
    if tok in CACHE:
        return CACHE[tok]
    ch = SYMS.index(tok) if tok in SYMS else REL[tok]
    c = present(ch)
    n = np.linalg.norm(c)
    vec = np.array([float((c / n) @ t) if n > 1e-9 else 0.0 for t in TPL])
    if tok in SYMS:
        res = (False, int(np.argmax(vec)), vec)
    else:
        res = (True, None, vec)
    CACHE[tok] = res
    return res


# ---------------- L2
TAU, DT, A, THETA = 1.0, 0.1, 4.0, 1.0


def sig(x):
    return 1.0 / (1.0 + np.exp(-A * (x - THETA))) - 1.0 / (1.0 + np.exp(A * THETA))


class L2:
    def __init__(self, w_ee=0.8, w_ei=0.8, w_ie=1.5, w_edge=2.0):
        self.w_ee, self.w_ei, self.w_ie, self.w_edge = w_ee, w_ei, w_ie, w_edge

    def answer(self, pairs, src, dst, drive=2.0, max_iter=60, tol=1e-3):
        edge = np.zeros((G, G))
        for a, b in pairs:
            edge[a, b] = edge[b, a] = 1.0
        E, I = np.zeros(G), 0.0
        d = np.zeros(G)
        d[src] = drive
        for it in range(1, max_iter + 1):
            inp = self.w_ee * E + self.w_edge * (edge @ E) - self.w_ei * I + d
            En = E + DT / TAU * (-E + sig(inp))
            I = I + DT / TAU * (-I + sig(self.w_ie * En.sum()))
            delta = np.abs(En - E).max()
            E = En
            if delta < tol:
                return int(E[dst] > 0.5), it
        return int(E[dst] > 0.5), max_iter


# ---------------- 解析器
def parse(tokens):
    """滑动窗口 [sym, '>', sym] → 边。返回 (边列表, 解析成功率)"""
    kinds = [encode(t) for t in tokens]
    edges, ok, total = [], 0, 0
    for i in range(len(tokens) - 2):
        if kinds[i][0] or kinds[i + 1][0] is False or kinds[i + 2][0]:
            continue
        total += 1
        if tokens[i + 1] == ">":
            edges.append((kinds[i][1], kinds[i + 2][1]))
            ok += 1
    return edges, (ok / total if total else 1.0)


# ---------------- 任务
def gen(rng):
    if rng.random() < 0.5:
        o = rng.sample(SYMS, 3)
        pairs = [[o[0], ">", o[1]], [o[1], ">", o[2]]]
        rng.shuffle(pairs)
        toks = [t for p in pairs for t in p] + [o[0], "?", o[2]]
        return toks, SYMS.index(o[0]), SYMS.index(o[2]), 1
    o = rng.sample(SYMS, 4)
    pairs = [[o[0], ">", o[1]], [o[2], ">", o[3]]]
    rng.shuffle(pairs)
    toks = [t for p in pairs for t in p] + [o[0], "?", o[3]]
    return toks, SYMS.index(o[0]), SYMS.index(o[3]), 0


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    global TPL
    print("=" * 74)
    print("P4：端到端 L1 → 解析器 → L2")
    print("=" * 74)

    TPL = build_tpl()
    t0 = time.time()
    for s in SYMS + list(REL):
        encode(s)
    print(f"L1 模板 + 8 个 token 编码：{time.time()-t0:.1f}s（之后查表）")

    # 1) L1 单独准确率：随机 token 的 argmax 是否等于真符号
    rng = random.Random(1)
    ok = 0
    for _ in range(200):
        s = rng.choice(SYMS)
        _, idx, _ = encode(s)
        ok += (idx == SYMS.index(s))
    print(f"\n[1] L1 单 token 解码准确率 {ok/200:.4f}（应 1.0）")

    l2 = L2()
    for n in (200, 2000):
        rng = random.Random(10_000)
        hit, parse_ok_sum, iters = 0, 0.0, []
        tp = {0: [0, 0], 1: [0, 0]}
        for _ in range(n):
            toks, src, dst, label = gen(rng)
            edges, pok = parse(toks)
            parse_ok_sum += pok
            pred, it = l2.answer(edges, src, dst)
            iters.append(it)
            hit += (pred == label)
            tp[label][1] += 1
            if pred == label:
                tp[label][0] += 1
        print(f"\n[2] n={n}")
        print(f"  端到端准确率 {hit/n:.4f}")
        print(f"  解析成功率   {parse_ok_sum/n:.4f}")
        print(f"  平均迭代     {np.mean(iters):.2f}")
        print(f"  连通 {tp[1][0]/tp[1][1]:.4f}   断开 {tp[0][0]/tp[0][1]:.4f}")

    print("\n" + "=" * 74)
    print("对照：L1 单独 1.000 · L2 单独 1.000 · 线性读出 0.495")
    print("若端到端 < 1.0，缺口 = 级联错误 + 解析层损失")
    print("=" * 74)


if __name__ == "__main__":
    main()
