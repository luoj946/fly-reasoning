"""P0 真脑 T1 基线 v3：符号解码特征（保留顺序信息）

v2 的诊断结果（关键）：
  - KC 模式确实随输入变化（4064/4064 维有非零方差）
  - 但 train acc = 0.508 ≈ 随机
  → 不是过拟合，是「任务在特征空间线性不可分」

原因：v2 用「全序列累积 counts」做特征，**丢失了 token 顺序**。
     而 T1 的答案恰恰由顺序决定（A>B 和 B>A 是相反的）。

v3 修正：先解码符号，再做推理。
  ① 为每个符号建 KC 模板（单独呈现 → 归一化模式）
  ② 任务特征 = 12 个时段 × 8 个符号模板 的余弦相似度 = 96 维
  ③ 顺序因此被保留（位置 i 的相似度向量）

这正是 ARCHITECTURE.md 的两层结构：L1 感知（解码符号）→ L2 推理（用符号）。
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


class AdapterV3:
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
        self.mask = np.zeros(brain.n, dtype=bool)

    def reset(self):
        self.b.reset()

    def _kwta(self):
        v = self.b.v
        vals = v[self.kc_idx, 0]
        if len(vals) <= K_WTA:
            return
        thr = np.partition(vals, -K_WTA)[-K_WTA]
        v[self.kc_idx[vals < thr], 0] = 0.0

    def drive(self, ch_idx):
        """呈现一个通道，返回该时段的 KC 放电 counts。"""
        ch = self.in_idx[self.input_types[ch_idx]]
        counts = np.zeros(self.n_kc, dtype=np.float32)
        for _ in range(STEPS_PER_TOKEN):
            self._kwta()
            fired = self.b.step(inject=[(ch, DRIVE)])
            if fired.size:
                self.mask[:] = False
                self.mask[fired] = True
                counts += self.mask[self.kc_idx]
        for _ in range(GAP_STEPS):
            self._kwta()
            self.b.step(inject=[])
        return counts


SYM2CH: dict[str, int] = {}
ORDER: list[str] = []


def bind(train_syms, test_syms):
    global ORDER
    SYM2CH.clear()
    # ORN 通道只有 8 个：6 个符号位 + 2 个关系位
    for i, s in enumerate(train_syms[:6]):
        SYM2CH[s] = i
    for i, s in enumerate(test_syms[:6]):
        SYM2CH[s] = i
    SYM2CH[">"] = 6
    SYM2CH["?"] = 7
    ORDER = sorted(SYM2CH, key=lambda k: SYM2CH[k])


def build_templates(ad):
    """每个符号单独呈现一次，取归一化 KC 模式作为模板。"""
    tpl = {}
    for s in ORDER:
        ad.reset()
        c = ad.drive(SYM2CH[s])
        n = np.linalg.norm(c)
        tpl[s] = c / (n + 1e-9)
    return tpl


def tokenize(prompt):
    toks = []
    for line in prompt:
        a, rel, b = line.split()
        toks += [a, rel, b]
    return toks


def features(ad, tpl, prompt):
    toks = tokenize(prompt)
    N = len(toks)
    F = np.zeros((N, len(ORDER)), dtype=np.float32)
    for i, tok in enumerate(toks):
        c = ad.drive(SYM2CH[tok])
        n = np.linalg.norm(c)
        if n < 1e-9:
            continue
        c = c / n
        F[i] = [float(c @ tpl[s]) for s in ORDER]
    return F.ravel()


def fit_logistic(X, y, lam=0.1, iters=600):
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))]).astype(np.float64)
    w = np.zeros(d + 1)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -30, 30)))
        w -= 0.4 * (Xb.T @ (p - y) / n + lam * w)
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
    print("P0 真脑 T1 基线 v3（符号解码特征，保留顺序）")
    print("=" * 70)

    brain = FlyBrain(device="cpu")
    ad = AdapterV3(brain)
    bind(SYM_TRAIN, SYM_TEST)
    print(f"神经元 {brain.n}  KC {ad.n_kc}  kWTA {K_WTA}")
    print(f"符号通道: {[(s, SYM2CH[s]) for s in ORDER]}")

    print("\n建符号模板 ...")
    t0 = time.time()
    tpl = build_templates(ad)
    print(f"  {time.time()-t0:.1f}s")
    # 模板互相关（应接近 0，否则符号不可分）
    M = np.array([[float(tpl[a] @ tpl[b]) for b in ORDER] for a in ORDER])
    off = M[~np.eye(len(ORDER), dtype=bool)]
    print(f"  模板非对角平均余弦 = {off.mean():.3f}  (越低越可分)")

    def collect(n, syms, seed):
        rng = random.Random(seed)
        X, y = [], []
        for _ in range(n):
            t = gen_t1(rng, syms, 3)
            X.append(features(ad, tpl, t.prompt))
            y.append(1.0 if t.answer == ">" else 0.0)
        return np.array(X), np.array(y)

    print(f"\n采样 train (n={n_tr}) ...")
    t0 = time.time(); Xtr, ytr = collect(n_tr, SYM_TRAIN, 42)
    print(f"  {time.time()-t0:.1f}s  {Xtr.shape}  正例 {ytr.mean():.2f}")

    print(f"采样 test (n={n_te}) ...")
    t0 = time.time(); Xte, yte = collect(n_te, SYM_TEST, 10_000)
    print(f"  {time.time()-t0:.1f}s  {Xte.shape}  正例 {yte.mean():.2f}")

    print("\n=== 结果 ===")
    w = fit_logistic(Xtr, ytr)
    print(f"  train acc = {(predict(w, Xtr) == ytr).mean():.3f}")
    print(f"  test  acc = {(predict(w, Xte) == yte).mean():.3f}")
    print(f"  多数类基线 = {max(yte.mean(), 1-yte.mean()):.3f}")
    print(f"\n  对比: v1 test 0.550(=多数类)  v2 train 0.508(=随机)")
    print("  判据: v3 test > 0.65 → 符号可解码且顺序信息有效")


if __name__ == "__main__":
    main()
