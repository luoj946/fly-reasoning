"""P1b：验证 + 断开链任务

两件事：

【A 验证】上一轮 S0–S3 全 1.000 是否可信
   - 大样本（500 / 200）
   - 随机标签对照（打乱 y 后应回落到 0.167，否则有泄漏）

【B 断开链】真正线性不可分的任务
   连通： a>b, b>c, 问 a?c   → 可达（1）
   断开： a>b, c>d, 问 a?d   → 不可达（0）

   为什么线性不可分：
     两种情况的 token 总数相同（9），各通道计数总量相同
      连通: a=2, b=2, c=2  （3 个符号出现 2 次）
      断开: a=2, b=1, c=1, d=2（2 个符号出现 2 次）
     差别是「有几个通道计数为 2」→ 需要非线性；
     线性模型看 sum(count) 完全一样。

【工程发现】每 token reset 让编码**上下文无关**，所以可以缓存：
   8 个 token 各编一次，之后全是查表。2000 个任务几秒跑完。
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
SYMS = ["A", "B", "C", "D", "E", "F"]
REL = {">": 6, "?": 7}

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


def encode_tok(tok):
    if tok in CACHE:
        return CACHE[tok]
    ch = SYMS.index(tok) if tok in SYMS else REL[tok]
    c = present(ch)
    n = np.linalg.norm(c)
    v = np.array([float((c / n) @ t) if n > 1e-9 else 0.0 for t in TPL])
    CACHE[tok] = v
    return v


def feats(toks):
    return np.concatenate([encode_tok(t) for t in toks])


def fit_ridge(X, Y, lam=1.0):
    Xb = np.hstack([X, np.ones((len(X), 1))]).astype(np.float64)
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    return np.linalg.solve(A, Xb.T @ Y)


def run_eval(name, gen, n_tr, n_te, n_cls, shuffle_label=False):
    rng = random.Random(42)
    Xtr, Ytr = [], []
    for _ in range(n_tr):
        toks, ans = gen(rng)
        Xtr.append(feats(toks)); Ytr.append(ans)
    rng = random.Random(10_000)
    Xte, Yte = [], []
    for _ in range(n_te):
        toks, ans = gen(rng)
        Xte.append(feats(toks)); Yte.append(ans)
    Xtr, Xte = np.array(Xtr), np.array(Xte)
    Ytr, Yte = np.array(Ytr), np.array(Yte)
    if shuffle_label:
        rng2 = np.random.default_rng(7)
        Ytr = rng2.permutation(Ytr)
    W = fit_ridge(Xtr, np.eye(n_cls)[Ytr])
    a_tr = ((np.hstack([Xtr, np.ones((len(Xtr), 1))]) @ W).argmax(1) == Ytr).mean()
    a_te = ((np.hstack([Xte, np.ones((len(Xte), 1))]) @ W).argmax(1) == Yte).mean()
    maj = np.bincount(Yte, minlength=n_cls).max() / len(Yte)
    tag = "（随机标签）" if shuffle_label else ""
    print(f"{name:<26}{tag:<10}{len(toks):>5}{Xtr.shape[1]:>5}"
          f"{a_tr:>8.3f}{a_te:>8.3f}{maj:>8.3f}")
    return a_te


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    global TPL
    print("=" * 84)
    print("P1b：验证 + 断开链")
    print("=" * 84)
    TPL = build_tpl()
    print(f"模板 L2 = {np.linalg.norm(TPL.mean(0)):.3f}")

    # 预编码 8 个 token
    t0 = time.time()
    for s in SYMS:
        encode_tok(s)
    for r in REL:
        encode_tok(r)
    print(f"8 个 token 编码并缓存：{time.time()-t0:.1f}s（之后全是查表）")

    # ---- 任务定义
    def gen_s3(rng):
        o = rng.sample(SYMS, 4)
        pairs = [[o[i], ">", o[i + 1]] for i in range(3)]
        rng.shuffle(pairs)
        a, b = (o[0], o[3]) if rng.random() < 0.5 else (o[3], o[0])
        toks = [t for p in pairs for t in p] + [a, "?", b]
        return toks, SYMS.index(o[0])

    def gen_link(rng):
        """连通 vs 断开，二分类。"""
        if rng.random() < 0.5:
            a, b, c = rng.sample(SYMS, 3)
            return [a, ">", b, b, ">", c, a, "?", c], 1
        a, b, c, d = rng.sample(SYMS, 4)
        return [a, ">", b, c, ">", d, a, "?", d], 0

    print(f"\n{'任务':<26}{'标记':<10}{'tok':>5}{'维':>5}{'train':>8}{'test':>8}{'多数':>8}")
    print("-" * 84)

    print("\n[A 验证]")
    run_eval("S3 大样本", gen_s3, 500, 200, 6)
    run_eval("S3 大样本", gen_s3, 500, 200, 6, shuffle_label=True)
    print("\n[B 断开链]")
    run_eval("连通/断开 二分类", gen_link, 500, 200, 2)
    run_eval("连通/断开 二分类", gen_link, 500, 200, 2, shuffle_label=True)

    print("\n" + "=" * 84)
    print("判读：")
    print("  A 组的随机标签对照应 ≈0.167；若仍高 → 特征泄漏")
    print("  B 组若掉到 0.5 → 线性不可分被证实，说明 L2 确实必须存在")
    print("=" * 84)


if __name__ == "__main__":
    main()
