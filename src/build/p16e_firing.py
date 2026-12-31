"""P16e：数放电次数——改边之后 #26056 还放电吗

P16d 的关键发现：step() 每步返回的是**该步放电的神经元索引列表**（长度不等），
不是状态数组。这反而是最好的观测量：直接数目标神经元放电了几次。

设计：
    刺激 #105716（P16 改动的源），跑 200 步
    A 原版：边权 -0.135593
    B 改版：边权 -2.711864（强抑制，×20）
判据：
    B 的 #26056 放电次数应当**少于** A（放大的是抑制权重）
    若相同 ⇒ 这条边在 200 步内没起作用，需换更强的改法或换更长积分
"""
from __future__ import annotations

import os
import sys

import numpy as np

ORIG = r"C:\Users\luojie\projects\fly-reasoning\data\fly-data"
PATCHED = r"C:\Users\luojie\projects\fly-reasoning\data\fly-data-patched"

SRC = 105716
DST = 26056
STEPS = 300
DRIVE = 25.0


def load(dir_path):
    os.environ["FLY_DATA"] = dir_path
    for m in [k for k in list(sys.modules) if k.startswith("flybrain")]:
        del sys.modules[m]
    from flybrain import FlyBrain
    fb = FlyBrain(device="cpu")
    fb.noise_amp = 0.0
    fb.noise_hz = 0.0
    return fb


def run(fb, label):
    fb.reset(seed=11)
    src_hits = 0
    dst_hits = 0
    total_fired = 0
    first_dst = None
    for t in range(STEPS):
        if t < STEPS // 2:
            fb.stimulate(np.array([SRC], dtype=np.int64), DRIVE)
        o = fb.step()
        arr = np.asarray(o).ravel()
        if arr.dtype.kind == "f" and arr.size <= 4:
            # 兼容：若返回的是标量/小向量，按阈值判放电
            fired = np.array([], dtype=np.int64) if arr.max() < 0.5 else None
        else:
            fired = arr.astype(np.int64, copy=False)
        if fired is None:
            continue
        total_fired += len(fired)
        if SRC in fired:
            src_hits += 1
        if DST in fired:
            dst_hits += 1
            if first_dst is None:
                first_dst = t
    print(f"  {label:6s} 全脑放电总数 {total_fired:>9,}  "
          f"源#{SRC} 放电 {src_hits:>4} 步  目标#{DST} 放电 {dst_hits:>4} 步"
          + (f"  首发于 t={first_dst}" if first_dst is not None else "  （从未放电）"))
    return src_hits, dst_hits, total_fired


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 88)
    print("P16e：刺激 #105716，数 #26056 放电")
    print("=" * 88)
    print(f"{STEPS} 步，前 {STEPS//2} 步持续驱动 {DRIVE}，噪声关闭")

    print("\n[A] 原版（边权 −0.135593）")
    fa = load(ORIG)
    a = run(fa, "原版")

    print("\n[B] 改版（边权 −2.711864，×20）")
    fb2 = load(PATCHED)
    b = run(fb2, "改版")

    print("\n" + "=" * 88)
    print("[C] 结论")
    print(f"    源神经元放电步数   原版 {a[0]:>4}   改版 {b[0]:>4}   "
          f"{'一致 → 刺激有效且可复现' if a[0] == b[0] else '不一致 → 刺激本身受扰动'}")
    print(f"    目标神经元放电步数 原版 {a[1]:>4}   改版 {b[1]:>4}")
    print(f"    全脑放电总数       原版 {a[2]:>9,}   改版 {b[2]:>9,}")

    if a[0] != b[0]:
        print("\n    ⚠ 源神经元行为就不同了，说明改动影响到了上游或初始化不确定")
    elif a[1] == b[1]:
        print("\n    → 目标放电次数相同：这条边在 300 步内没影响 #26056 的发放")
        print("      可能：(1) #26056 由别的强输入主导 (2) 单条边效应太小")
    elif b[1] < a[1]:
        print("\n    → 改版放电更少：**符合预期**（放大的是抑制权重）")
        print("      ⇒ 改写生效，FlyBrain 读到了新权重")
    else:
        print("\n    → 改版放电更多：方向反常，需查是否经由多跳回路")
    print("=" * 88)


if __name__ == "__main__":
    main()
