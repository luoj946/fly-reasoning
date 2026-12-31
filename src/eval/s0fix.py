"""修正验证：KC 响应窗口

上一步的决定性发现（rapid.py）：
    t = 0–4   KC = 0            ← 我原来只跑 5 步，正好全在这个死区
    t = 5–9   KC = 3…102        ← 稀疏窗口（0.07%–2.5%，接近真果蝇 5%）
    t ≥ 10    雪崩到 4064       ← 过驱动

推论：**之前所有基线的符号模板都是零向量**（reset 后跑 5 步 → KC 全 0），
      所以 v1/v2/v3/S0–S3 的 0.5 结果全部无效。

本脚本对 S0 做三组对照，验证窗口假设：
  A  5 步，全程累积         （旧参数，预期 ≈0.17）
  B  10 步，全程累积         （含雪崩，预期 ≈0.17 或更低）
  C  10 步，只累积 t=5..9    （新参数，预期 > 0.7）
  D  C + 每 token 后 reset   （确保上下文无关）
"""
from __future__ import annotations

import os
import random
import sys

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")

import numpy as np  # noqa: E402
from flybrain import FlyBrain  # noqa: E402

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


def present(ch_idx, steps, win=None, do_reset=False):
    """呈现一个通道，返回 KC counts。win=(a,b) 只累积该步区间。"""
    if do_reset:
        brain.reset()
    counts = np.zeros(n_kc, dtype=np.float32)
    for t in range(steps):
        kwta()
        f = brain.step(inject=[(in_idx[orn[ch_idx]], DRIVE)])
        if f.size and (win is None or win[0] <= t < win[1]):
            mask[:] = False
            mask[f] = True
            counts += mask[kc_idx]
    return counts


def build_tpl(steps, win, do_reset):
    out = []
    for i in range(6):
        brain.reset()
        c = present(i, steps, win, do_reset=False)
        n = np.linalg.norm(c)
        out.append(c / n if n > 1e-9 else c)
    return np.array(out)


def task_feats(steps, win, do_reset, toks):
    F = []
    for tok in toks:
        ch = SYMS.index(tok) if tok in SYMS else REL[tok]
        c = present(ch, steps, win, do_reset)
        n = np.linalg.norm(c)
        F.append(np.array([float((c / n) @ t) if n > 1e-9 else 0.0 for t in TPL]))
    return np.concatenate(F)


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
    n_tr, n_te = 80, 40

    print("=" * 78)
    print("S0 修正验证（读一条边，答左侧符号，6 类，随机 0.167）")
    print("=" * 78)
    print(f"{'配置':<32}{'模板L2':>9}{'train':>8}{'test':>8}")

    for name, steps, win, do_reset in [
        ("A  5 步 / 全程", 5, None, False),
        ("B  10 步 / 全程", 10, None, False),
        ("C  10 步 / 窗 5-9", 10, (5, 10), False),
        ("D  10 步 / 窗 5-9 / reset", 10, (5, 10), True),
    ]:
        TPL = build_tpl(steps, win, do_reset)
        tpl_l2 = float(np.linalg.norm(TPL.mean(0)))
        # 模板是否退化为零
        if tpl_l2 < 1e-6:
            print(f"{name:<32}{'零模板':>9}{'—':>8}{'—':>8}")
            continue

        def gen(rng):
            x, y = rng.sample(SYMS, 2)
            return [x, ">", y, x, "?", y], SYMS.index(x)

        rng = random.Random(42)
        Xtr, Ytr = [], []
        for _ in range(n_tr):
            toks, ans = gen(rng)
            Xtr.append(task_feats(steps, win, do_reset, toks))
            Ytr.append(ans)
        rng = random.Random(10_000)
        Xte, Yte = [], []
        for _ in range(n_te):
            toks, ans = gen(rng)
            Xte.append(task_feats(steps, win, do_reset, toks))
            Yte.append(ans)
        Xtr, Xte = np.array(Xtr), np.array(Xte)
        W = fit_ridge(Xtr, np.eye(6)[Ytr])
        a_tr = ((np.hstack([Xtr, np.ones((len(Xtr), 1))]) @ W).argmax(1) == Ytr).mean()
        a_te = ((np.hstack([Xte, np.ones((len(Xte), 1))]) @ W).argmax(1) == Yte).mean()
        print(f"{name:<32}{tpl_l2:>9.3f}{a_tr:>8.3f}{a_te:>8.3f}")


if __name__ == "__main__":
    main()
