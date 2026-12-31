"""信号传播深度测量（P0 最高优先项）

问题：从 ORN 注入一次脉冲，信号能走几跳？每跳衰减多少？

依据 ARCHITECTURE.md：
  §5.2  分层（L1 感知 → L2 推理）
  C3    深度是拓扑属性
  TECH_NOTES §4  待验证：72 步是否够走 4–5 跳

设计：
  1. 在 ORN_DA1 注入 1 步强脉冲（DRIVE=3.0），之后 300 步空跑
  2. 按解剖层统计每一步的放电数：ORN → PN → KC → MBON → DN
  3. 对照：随机选同数量细胞注入，比较传播曲线（证明传播是结构性的）
  4. 输出每层的峰值步数与峰值幅度
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")

import numpy as np  # noqa: E402
from flybrain import FlyBrain  # noqa: E402

STEPS = 300
DRIVE = 3.0
WINDOW = 20


def build_groups(brain: FlyBrain) -> dict[str, np.ndarray]:
    ct = np.array([str(t) for t in brain.cell_type])
    g = {
        "ORN":  np.where(np.char.startswith(ct, "ORN_"))[0],
        "PN":   np.where(np.char.endswith(ct, "PN"))[0],
        "KC":   np.where(np.char.startswith(ct, "KC"))[0],
        "MBON": np.where(np.char.startswith(ct, "MBON"))[0],
        "DAN":  np.where(np.char.startswith(ct, "PAM") | np.char.startswith(ct, "PPL"))[0],
        "DN":   brain.cells(["descending_neuron"]),
    }
    return {k: v for k, v in g.items() if len(v) > 0}


def measure(brain: FlyBrain, src: np.ndarray, groups: dict[str, np.ndarray],
            steps: int = STEPS, drive: float = DRIVE) -> dict[str, list[int]]:
    brain.reset()
    trace = {g: [0] * steps for g in groups}
    mask = np.zeros(brain.n, dtype=bool)
    for t in range(steps):
        inj = [(src, drive)] if t == 0 else []
        fired = brain.step(inject=inj)
        if fired.size:
            mask[:] = False
            mask[fired] = True
            for g, idx in groups.items():
                trace[g][t] = int(mask[idx].sum())
    return trace


def summarize(trace: dict[str, list[int]], groups: dict[str, np.ndarray]) -> None:
    print(f"{'层':<6}{'细胞数':>9}{'峰值':>8}{'峰值步':>8}{'峰值/细胞':>12}{'峰值窗':>8}")
    print("-" * 54)
    peaks = {}
    for g, tr in trace.items():
        arr = np.array(tr)
        n = len(groups[g])
        p = int(arr.max())
        pt = int(arr.argmax())
        win = int(arr[: WINDOW * 3].sum())
        peaks[g] = (p, pt, win)
        print(f"{g:<6}{n:>9}{p:>8}{pt:>8}{p/max(n,1):>12.4f}{win:>8}")
    return peaks


def waveform(trace: dict[str, list[int]], name: str, n_win: int = 8) -> None:
    arr = np.array(trace[name])
    print(f"\n  {name} 波形（每 {WINDOW} 步一格）:")
    row = []
    for i in range(0, min(len(arr), WINDOW * n_win), WINDOW):
        row.append(int(arr[i:i + WINDOW].sum()))
    mx = max(row) or 1
    for i, v in enumerate(row):
        bar = "█" * int(40 * v / mx)
        print(f"    t={i*WINDOW:<4d} {v:>6} {bar}")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    brain = FlyBrain(device="cpu")
    brain.noise_amp = 0.0
    brain.noise_hz = 0.0
    groups = build_groups(brain)

    print("=" * 66)
    print("信号传播深度测量")
    print("=" * 66)
    print(f"神经元 {brain.n}   dt={brain.dt}   steps={STEPS}   drive={DRIVE}")
    print("\n解剖分组:")
    for g, idx in groups.items():
        print(f"  {g:<6} {len(idx):>7}")

    # --- 主实验：ORN_DA1
    src = brain.cells(["ORN_DA1"])
    print(f"\n[主实验] 注入 ORN_DA1（{len(src)} 个细胞），单步脉冲")
    tr = measure(brain, src, groups)
    summarize(tr, groups)
    for g in ("PN", "KC", "MBON", "DN"):
        if g in tr:
            waveform(tr, g)

    # --- 对照：随机同数量细胞
    rng = np.random.default_rng(0)
    rnd = rng.choice(brain.n, size=len(src), replace=False)
    print(f"\n[对照] 随机注入 {len(rnd)} 个细胞（与 ORN_DA1 同数量）")
    tr_r = measure(brain, rnd, groups)
    summarize(tr_r, groups)

    # --- 结论判读
    print("\n" + "=" * 66)
    print("判读")
    print("=" * 66)
    for g in ("PN", "KC", "MBON", "DN"):
        if g not in tr:
            continue
        a = np.array(tr[g])
        b = np.array(tr_r[g])
        print(f"  {g:<6} 结构注入峰值 {int(a.max()):>5} (t={int(a.argmax())})   "
              f"随机注入峰值 {int(b.max()):>5}   "
              f"{'结构性 ✅' if a.max() > 2 * max(b.max(), 1) else '与随机无差异 ⚠️'}")


if __name__ == "__main__":
    main()
