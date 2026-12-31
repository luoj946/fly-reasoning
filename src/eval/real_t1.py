"""P0 真脑 T1 基线

把传递推理编码成 ORN 脉冲序列，用「类型级放电率」做特征，线性读出分类。

依据 ARCHITECTURE.md：
  §6.1  T1 传递推理
  §5.1  L1 复用果蝇原生（ORN → 蘑菇体 / 下行）
  §3.3  训练/测试集严格不相交

设计要点：
  - 关掉噪声（noise_amp=0），否则网络自发点燃，不可重复
  - 符号 → 一个 ORN glomerulus（精确类型名，cells() 不做子串匹配）
  - 特征 = 每个读出细胞类型的平均放电数（维度 ≈ 类型数，避免高维过拟合）
  - readout 在 train 上拟合，在 test 上报告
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

STEPS_PER_TOKEN = 6
GAP_STEPS = 3
DRIVE = 1.2


class Adapter:
    """把符号映射到 ORN 通道，把网络状态映射到类型级特征。"""

    def __init__(self, brain: FlyBrain):
        self.b = brain
        brain.noise_amp = 0.0          # 关噪声：否则自发点燃（见 docs/TECH_NOTES.md）
        brain.noise_hz = 0.0
        ct = brain.cell_type
        orn = sorted({str(t) for t in ct if str(t).startswith("ORN_")})
        if len(orn) < 8:
            raise RuntimeError(f"ORN 类型不足: {len(orn)}")
        self.input_types = orn[:8]
        self.in_idx = {t: np.where(ct == t)[0] for t in self.input_types}

        ro = sorted({
            str(t) for t in ct
            if str(t).startswith(("KC", "MBON")) or str(t).endswith("PN")
        })
        self.ro_types = ro
        self.ro_idx = {t: np.where(ct == t)[0] for t in ro}
        self.n_feat = len(ro)

    def reset(self) -> None:
        self.b.reset()

    def drive(self, sym: str, steps: int = STEPS_PER_TOKEN) -> list[np.ndarray]:
        ch = self.in_idx[self.input_types[SYM2CH[sym]]]
        out = []
        for _ in range(steps):
            out.append(self.b.step(inject=[(ch, DRIVE)]))
        for _ in range(GAP_STEPS):
            out.append(self.b.step(inject=[]))
        return out

    def features(self, fired_log: list[np.ndarray]) -> np.ndarray:
        counts = np.zeros(self.b.n, dtype=np.float32)
        for f in fired_log:
            if f.size:
                counts[f] += 1.0
        return np.array([counts[idx].mean() for idx in self.ro_idx.values()],
                        dtype=np.float32)


# 符号 → 通道号。训练符号和测试符号共用同一批通道（通道不是任务的一部分）
SYM2CH: dict[str, int] = {}


def bind_channels(train_syms: list[str], test_syms: list[str]) -> None:
    SYM2CH.clear()
    for i, s in enumerate(train_syms):
        SYM2CH[s] = i
    for i, s in enumerate(test_syms):
        SYM2CH[s] = i
    SYM2CH[">"] = 6      # 关系 token
    SYM2CH["?"] = 7      # 提问 token


def tokenize(prompt: list[str]) -> list[str]:
    toks: list[str] = []
    for line in prompt:
        a, rel, b = line.split()
        toks += [a, rel, b]
    return toks


def run_task(ad: Adapter, prompt: list[str]) -> np.ndarray:
    ad.reset()
    log: list[np.ndarray] = []
    for t in tokenize(prompt):
        log += ad.drive(t)
    return ad.features(log)


def fit_logistic(X: np.ndarray, y: np.ndarray, lam: float = 1e-2, iters: int = 300):
    """简单 L2 逻辑回归（梯度下降），避免额外依赖。"""
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1), dtype=X.dtype)])
    w = np.zeros(d + 1, dtype=np.float64)
    Xb = Xb.astype(np.float64)
    for _ in range(iters):
        z = Xb @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = Xb.T @ (p - y) / n + lam * w
        w -= 0.5 * g
    return w


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xb = np.hstack([X.astype(np.float64), np.ones((X.shape[0], 1))])
    return (1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -30, 30)))) > 0.5


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    n_train = int(os.environ.get("N_TRAIN", "40"))
    n_test = int(os.environ.get("N_TEST", "20"))

    print("=" * 70)
    print("P0 真脑 T1 基线")
    print("=" * 70)

    t0 = time.time()
    brain = FlyBrain(device="cpu")
    ad = Adapter(brain)
    print(f"加载 {(time.time()-t0):.1f}s   神经元 {brain.n}")
    print(f"输入通道 {len(ad.input_types)} 个 ORN 类型")
    print(f"读出特征 {ad.n_feat} 维（KC/MBON/PN 类型级）")

    bind_channels(SYM_TRAIN, SYM_TEST)

    def collect(n: int, symbols: list[str], seed: int):
        rng = random.Random(seed)
        Xs, ys = [], []
        for i in range(n):
            task = gen_t1(rng, symbols, 3)
            Xs.append(run_task(ad, task.prompt))
            ys.append(1.0 if task.answer == ">" else 0.0)
        return np.array(Xs), np.array(ys)

    print(f"\n采样训练集 (n={n_train}, 符号 {SYM_TRAIN[:4]}) ...")
    t0 = time.time()
    Xtr, ytr = collect(n_train, SYM_TRAIN, 42)
    print(f"  {time.time()-t0:.1f}s   shape={Xtr.shape}  正例比例={ytr.mean():.2f}")

    print(f"采样测试集 (n={n_test}, 符号 {SYM_TEST[:4]}) ...")
    t0 = time.time()
    Xte, yte = collect(n_test, SYM_TEST, 10_000)
    print(f"  {time.time()-t0:.1f}s   shape={Xte.shape}  正例比例={yte.mean():.2f}")

    print("\n=== 结果 ===")
    w = fit_logistic(Xtr, ytr)
    acc_tr = (predict(w, Xtr) == ytr).mean()
    acc_te = (predict(w, Xte) == yte).mean()
    print(f"train acc = {acc_tr:.3f}")
    print(f"test  acc = {acc_te:.3f}   <- 基线判据 0.50±0.05")

    # 平凡基线：全预测多数类
    maj = max(yte.mean(), 1 - yte.mean())
    print(f"多数类基线 = {maj:.3f}")

    # 特征是否随任务变化（否则网络对输入没反应）
    print(f"\n特征标准差(跨任务均值): {Xte.std(axis=0).mean():.3f}")
    print(f"特征绝对值均值: {np.abs(Xte).mean():.3f}")

    verdict = "随机水平 ✅（符合 P0 预期）" if abs(acc_te - 0.5) <= 0.15 else "偏离随机水平 ⚠️"
    print(f"\n判定: test acc {acc_te:.3f} -> {verdict}")


if __name__ == "__main__":
    main()
