"""P1a v2：修正任务设计 + 正确 L1 参数，测能力阶梯

两处修正（都是前面踩坑的直接后果）：

1. L1 参数：10 步、只累积 t=5..9、每 token reset
   （s0fix 配置 D 已验证：S0 = 1.000）

2. **任务设计缺陷**：旧版 gen_s2/s3 的答案永远落在固定位置（o[0] 在位置 0），
   线性模型只要「复制位置 0」就能满分，测不出任何东西。
   → 现在：边顺序打乱 + 随机问链头/链尾，答案位置和符号都随机。

阶梯：
  S0  k=2，问 (o0, o1)，答 o0         单边、正向
  S1  k=2，随机问 (o0,o1) 或 (o1,o0)，答 o0（较大者）   需区分左右
  S2  k=3，边打乱，随机问首/尾          需跨 1 步传递
  S3  k=4，边打乱，随机问首/尾          需跨 2 步传递（= T1 结构）

判据：哪一级从高位掉到 1/6 = 0.167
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


def kwta():
    v = brain.v
    vals = v[kc_idx, 0]
    if len(vals) <= K:
        return
    thr = np.partition(vals, -K)[-K]
    v[kc_idx[vals < thr], 0] = 0.0


def present(ch, do_reset=True):
    if do_reset:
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
    ch = SYMS.index(tok) if tok in SYMS else REL[tok]
    c = present(ch)
    n = np.linalg.norm(c)
    return np.array([float((c / n) @ t) if n > 1e-9 else 0.0 for t in TPL])


def feats(toks):
    return np.concatenate([encode_tok(t) for t in toks])


# ---------------- 任务
def make(k, rng, syms, shuffle=True, ask_random=True):
    o = rng.sample(syms, k)
    pairs = [[o[i], ">", o[i + 1]] for i in range(k - 1)]
    if shuffle:
        rng.shuffle(pairs)
    if ask_random:
        a, b = (o[0], o[-1]) if rng.random() < 0.5 else (o[-1], o[0])
    else:
        a, b = o[0], o[-1]
    toks = [t for p in pairs for t in p] + [a, "?", b]
    return toks, syms.index(o[0])       # 链头 = 最大者


LEVELS = [
    ("S0", lambda r, s: make(2, r, s, shuffle=False, ask_random=False)),
    ("S1", lambda r, s: make(2, r, s, shuffle=False, ask_random=True)),
    ("S2", lambda r, s: make(3, r, s, shuffle=True, ask_random=True)),
    ("S3", lambda r, s: make(4, r, s, shuffle=True, ask_random=True)),
]


def fit_ridge(X, Y, lam=1.0):
    Xb = np.hstack([X, np.ones((len(X), 1))]).astype(np.float64)
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    return np.linalg.solve(A, Xb.T @ Y)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    global TPL
    n_tr = int(os.environ.get("N_TRAIN", "60"))
    n_te = int(os.environ.get("N_TEST", "30"))

    print("=" * 76)
    print("P1a v2：能力阶梯（修正任务设计 + 正确 L1 参数）")
    print("=" * 76)
    print(f"L1: {STEPS} 步 / 窗 {WIN} / 每 token reset / kWTA k={K}")
    print(f"随机水平 1/6 = 0.167   n_train={n_tr} n_test={n_te}")

    TPL = build_tpl()
    print(f"模板 L2 = {np.linalg.norm(TPL.mean(0)):.3f}（应 > 0，否则零模板）")

    print(f"\n{'级别':<5}{'token':>7}{'维':>6}{'train':>8}{'test':>8}{'多数类':>8}{'耗时':>7}")
    print("-" * 76)

    for name, gen in LEVELS:
        t0 = time.time()
        rng = random.Random(42)
        Xtr, Ytr = [], []
        for _ in range(n_tr):
            toks, ans = gen(rng, SYMS)
            Xtr.append(feats(toks)); Ytr.append(ans)
        rng = random.Random(10_000)
        Xte, Yte = [], []
        for _ in range(n_te):
            toks, ans = gen(rng, SYMS)
            Xte.append(feats(toks)); Yte.append(ans)
        Xtr, Xte = np.array(Xtr), np.array(Xte)
        W = fit_ridge(Xtr, np.eye(6)[Ytr])
        a_tr = ((np.hstack([Xtr, np.ones((len(Xtr), 1))]) @ W).argmax(1) == Ytr).mean()
        pr = (np.hstack([Xte, np.ones((len(Xte), 1))]) @ W).argmax(1)
        a_te = (pr == Yte).mean()
        maj = np.bincount(Yte, minlength=6).max() / len(Yte)
        print(f"{name:<5}{len(toks):>7}{Xtr.shape[1]:>6}{a_tr:>8.3f}{a_te:>8.3f}"
              f"{maj:>8.3f}{time.time()-t0:>6.0f}s")

    print("\n" + "=" * 76)
    print("判读：哪一级从高位掉到 0.167，那里就是 L2 必须补的第一块")
    print("=" * 76)


if __name__ == "__main__":
    main()
