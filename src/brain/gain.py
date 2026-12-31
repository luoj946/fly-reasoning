"""找线性工作区：扫 gain / tonic，看能否让 KC 从「全或无」变成可分级

上一步结论：drive 0.10 → 全 0，drive 0.20 → KC 100%。
**中间没有过渡，系统是双稳态开关。** 强度编码因此不可用。

本步假设：`brain.gain`（默认 3.0）是导致雪崩的原因。
降低 gain 或提高 threshold（tonic 反向）可能打开中间区。

输出：每个 (gain, tonic) 组合下，KC 峰值随 drive 的变化。
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")

import numpy as np  # noqa: E402
from flybrain import FlyBrain  # noqa: E402

GAINS = [0.3, 0.5, 1.0, 1.5, 2.0, 3.0]
TONICS = [0.14, 0.10, 0.05, 0.0]
DRIVES = [0.1, 0.15, 0.2, 0.3, 0.5]
INJECT_STEPS = 6
TAIL = 20


def kc_peak(brain, src, kc_idx, drive):
    brain.reset()
    mask = np.zeros(brain.n, dtype=bool)
    peak = 0
    for t in range(INJECT_STEPS + TAIL):
        fired = brain.step(inject=[(src, drive)] if t < INJECT_STEPS else [])
        if fired.size:
            mask[:] = False
            mask[fired] = True
            peak = max(peak, int(mask[kc_idx].sum()))
    return peak


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    brain = FlyBrain(device="cpu")
    brain.noise_amp = 0.0
    brain.noise_hz = 0.0
    ct = np.array([str(t) for t in brain.cell_type])
    kc_idx = np.where(np.char.startswith(ct, "KC"))[0]
    src = brain.cells(["ORN_DA1"])
    n_kc = len(kc_idx)

    print("=" * 76)
    print("线性工作区搜索：KC 峰值激活数（总数 4064，5% = 203）")
    print("=" * 76)
    print(f"{'gain':>6}{'tonic':>7}" + "".join(f"{'d='+str(d):>9}" for d in DRIVES))
    print("-" * 76)

    hits = []
    for g in GAINS:
        for tonic in TONICS:
            brain.reset()
            brain.gain = g
            brain.tonic = tonic
            row = []
            for d in DRIVES:
                row.append(kc_peak(brain, src, kc_idx, d))
            print(f"{g:>6.1f}{tonic:>7.2f}" + "".join(f"{v:>9}" for v in row))
            if any(50 <= v <= 800 for v in row):
                hits.append((g, tonic, row))

    print("\n" + "=" * 76)
    if hits:
        print("找到可用工作点（存在 50–800 之间的 KC 峰值）：")
        for g, tonic, row in hits:
            print(f"  gain={g}  tonic={tonic}  KC 峰值序列={row}")
    else:
        print("未找到中间工作点。")
        print("→ 结论：该模型无法用强度编码。必须改用「脉冲时间/持续时长」编码，")
        print("   或显式加 kWTA 抑制（fly-brain 的 top-k 5% 做法）。")
    print("=" * 76)


if __name__ == "__main__":
    main()
