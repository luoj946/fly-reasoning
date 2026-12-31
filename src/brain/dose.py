"""剂量-反应曲线：找到蘑菇体（KC）不饱和的工作点

上一步发现：DRIVE=3.0 注入 204 个 ORN → KC 峰值 4064 = 100%（全亮）
            且 t=20 之后每一步都全亮（持续饱和）
→ 所有符号都让 KC 全亮，readout 拿到的特征完全相同 → T1 零信号的真正原因

真果蝇的 KC 是稀疏编码：top-k 5% ≈ 203 / 4064。
所以必须找到让 KC 激活 ~5% 的驱动强度。

输出：DRIVE → (ORN, PN, KC, MBON) 峰值激活数
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")

import numpy as np  # noqa: E402
from flybrain import FlyBrain  # noqa: E402

DRIVES = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0]
INJECT_STEPS = 6
TAIL_STEPS = 30


def build_groups(brain):
    ct = np.array([str(t) for t in brain.cell_type])
    return {
        "ORN":  np.where(np.char.startswith(ct, "ORN_"))[0],
        "PN":   np.where(np.char.endswith(ct, "PN"))[0],
        "KC":   np.where(np.char.startswith(ct, "KC"))[0],
        "MBON": np.where(np.char.startswith(ct, "MBON"))[0],
    }


def run(brain, src, groups, drive):
    brain.reset()
    peak = {g: 0 for g in groups}
    final = {g: 0 for g in groups}
    mask = np.zeros(brain.n, dtype=bool)
    for t in range(INJECT_STEPS + TAIL_STEPS):
        inj = [(src, drive)] if t < INJECT_STEPS else []
        fired = brain.step(inject=inj)
        if fired.size:
            mask[:] = False
            mask[fired] = True
            for g, idx in groups.items():
                c = int(mask[idx].sum())
                peak[g] = max(peak[g], c)
                final[g] = c
    return peak, final


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    brain = FlyBrain(device="cpu")
    brain.noise_amp = 0.0
    brain.noise_hz = 0.0
    groups = build_groups(brain)
    src = brain.cells(["ORN_DA1"])

    n_kc = len(groups["KC"])
    target = int(0.05 * n_kc)   # 真果蝇稀疏度

    print("=" * 78)
    print("剂量-反应曲线：找 KC 稀疏工作点")
    print("=" * 78)
    print(f"注入源 ORN_DA1 = {len(src)} 个细胞，注入 {INJECT_STEPS} 步")
    print(f"KC 总数 {n_kc}，目标 5% = {target} 个")
    print()
    print(f"{'DRIVE':>6}{'ORN':>8}{'PN':>8}{'KC':>8}{'KC%':>8}{'MBON':>8}{'尾段KC':>9}  稀疏?")
    print("-" * 78)

    best = None
    for d in DRIVES:
        pk, fin = run(brain, src, groups, d)
        kc = pk["KC"]
        pct = 100 * kc / n_kc
        ok = "✅ 稀疏" if kc <= 2 * target else ("⚠️ 偏多" if kc <= 0.3 * n_kc else "❌ 饱和")
        print(f"{d:>6.2f}{pk['ORN']:>8}{pk['PN']:>8}{kc:>8}{pct:>7.1f}%"
              f"{pk['MBON']:>8}{fin['KC']:>9}  {ok}")
        if kc > 0 and (best is None or abs(kc - target) < abs(best[1] - target)):
            best = (d, kc)

    print("\n" + "=" * 78)
    if best:
        print(f"最接近 5% 稀疏的驱动: DRIVE={best[0]:.2f} → KC 峰值 {best[1]} ({100*best[1]/n_kc:.1f}%)")
    print("判据：KC 峰值落在 100–400（2.5%–10%）之间 = 可用工作点")
    print("=" * 78)


if __name__ == "__main__":
    main()
