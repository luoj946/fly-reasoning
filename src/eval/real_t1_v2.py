"""P0 真脑 T1 基线 v2：kWTA 稀疏化 + KC 模式特征

v1 失败的原因（已定位，见 TECH_NOTES 坑 6）：
  - 未加 kWTA → KC 层在注入撤离后雪崩到 100%（4064/4064）
  - 特征用「类型级平均放电数」→ 把 KC 的模式差异（Jaccard 0.004，极可分）抹平
  → 两个错误叠加，导致 test acc 恰好等于多数类基线（零信号）

v2 修正：
  ① 每步前对 KC 层做 kWTA（k=200，真果蝇 5% 稀疏度）
  ② 特征 = KC 层 4064 维累积放电模式 → PCA 32 维（在 train 上拟合）
  ③ 仍保持：训练/测试符号与种子段完全不相交
"""
from __future__ import annotations

import os
import random
import sys
import time

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from flybrain import FlyBrain  # noqa: E402

from p0_baseline import SYM_TEST, SYM_TRAIN, gen_t1  # noqa: E402

STEPS_PER_TOKEN = 5
GAP_STEPS = 2
DRIVE = 0.3
K_WTA = 200


class AdapterV2:
    def __init__(self, brain):
        self.b = brain
        brain.noise_amp = 0.0
        brain.noise_hz = 0.0
        ct = np.array([str(t) for t in brain.cell_type])
        orn = sorted({t for t in ct if t.startswith("ORN_")})
        self.input_types = orn[:8]
        self.in_idx = {t: np.where(ct == t)[0] for t in self.input_types}
        self.kc_idx = np.where(np.char.startswith(ct, "KC"))[0]
        self.n_kc = len(self.kc_idx)

    def reset(self):
        self.b.reset()

    def _kwta(self):
        v = self.b.v
        vals = v[self.kc_idx, 0] if v.ndim > 1 else v[self.kc_idx]
        if len(vals) <= K_WTA:
            return
        thr = np.partition(vals, -K_WTA)[-K_WTA]
        kill = vals < thr
        if v.ndim > 1:
            v[self.kc_idx[kill], 0] = 0.0
        else:
            v[self.kc_idx[kill]] = 0.0

    def drive(self, sym):
        ch = self.in_idx[self.input_types[SYM2CH[sym]]]
        counts = np.zeros(self.n_kc, dtype=np.float32)
        mask = np.zeros(self.b.n, dtype=bool)
        for _ in range(STEPS_PER_TOKEN):
            self._kwta()
            fired = self.b.step(inject=[(ch, DRIVE)])
            if fired.size:
                mask[:] = False
                mask[fired] = True
                counts += mask[self.kc_idx]
        for _ in range(GAP_STEPS):
            self._kwta()
            self.b.step(inject=[])
        return counts

    def run(self, prompt):
        self.reset()
        acc = np.zeros(self.n_kc, dtype=np.float32)
        for line in prompt:
            a, rel, b = line.split()
            for tok in (a, rel, b):
                acc += self.drive(tok)
        return acc


SYM2CH: dict[str, int] = {}


def bind(train_syms, test_syms):
    SYM2CH.clear()
    for i, s in enumerate(train_syms):
        SYM2CH[s] = i
    for i, s in enumerate(test_syms):
        SYM2CH[s] = i
    SYM2CH[">"] = 6
    SYM2CH["?"] = 7


def pca_fit(X, k):
    mu = X.mean(0)
    Xc = X - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return mu, Vt[:k].T


def pca_apply(X, mu, W):
    return (X - mu) @ W


def fit_logistic(X, y, lam=0.05, iters=500):
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))]).astype(np.float64)
    w = np.zeros(d + 1)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -30, 30)))
        w -= 0.5 * (Xb.T @ (p - y) / n + lam * w)
    return w


def predict(w, X):
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    return (1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -30, 30)))) > 0.5


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    n_tr = int(os.environ.get("N_TRAIN", "120"))
    n_te = int(os.environ.get("N_TEST", "60"))

    print("=" * 70)
    print("P0 真脑 T1 基线 v2（kWTA + KC 模式）")
    print("=" * 70)

    brain = FlyBrain(device="cpu")
    ad = AdapterV2(brain)
    print(f"神经元 {brain.n}  KC {ad.n_kc}  kWTA k={K_WTA}  drive={DRIVE}")
    print(f"每 token {STEPS_PER_TOKEN} 步 + 间隔 {GAP_STEPS} 步")

    bind(SYM_TRAIN, SYM_TEST)

    def collect(n, syms, seed):
        rng = random.Random(seed)
        X, y = [], []
        for _ in range(n):
            t = gen_t1(rng, syms, 3)
            X.append(ad.run(t.prompt))
            y.append(1.0 if t.answer == ">" else 0.0)
        return np.array(X), np.array(y)

    print(f"\n采样 train (n={n_tr}) ...")
    t0 = time.time()
    Xtr, ytr = collect(n_tr, SYM_TRAIN, 42)
    print(f"  {time.time()-t0:.1f}s  {Xtr.shape}  正例 {ytr.mean():.2f}")

    print(f"采样 test (n={n_te}) ...")
    t0 = time.time()
    Xte, yte = collect(n_te, SYM_TEST, 10_000)
    print(f"  {time.time()-t0:.1f}s  {Xte.shape}  正例 {yte.mean():.2f}")

    # 特征是否随任务变化
    sd = Xte.std(axis=0)
    nz = int((sd > 0).sum())
    print(f"\n特征诊断: 非零方差维度 {nz}/{Xte.shape[1]}  "
          f"平均标准差 {sd.mean():.3f}  平均激活 {Xte.sum(1).mean():.0f}")

    print("\n=== 结果 ===")
    for k in (16, 32, 64):
        mu, W = pca_fit(Xtr, k)
        w = fit_logistic(pca_apply(Xtr, mu, W), ytr)
        a_tr = (predict(w, pca_apply(Xtr, mu, W)) == ytr).mean()
        a_te = (predict(w, pca_apply(Xte, mu, W)) == yte).mean()
        print(f"  PCA {k:>2d} 维:  train {a_tr:.3f}   test {a_te:.3f}")

    maj = max(yte.mean(), 1 - yte.mean())
    print(f"\n多数类基线 = {maj:.3f}")
    print("v1（类型级特征 + 无 kWTA）: test 0.550 = 多数类 → 零信号")


if __name__ == "__main__":
    main()
