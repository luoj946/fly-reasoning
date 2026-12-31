"""P16d：用 step() 的返回值做对照——改版 vs 原版

P16c 的发现：
    batch = 1                       ⇒ step() 返回 1 个值，不是全脑状态
    _visual   (6006,) int32          ⇒ 视觉神经元索引，值域 1053~166200
    azimuth   (6006,) float32        ⇒ 每个视觉神经元的方位角

所以 FlyBrain 是「刺激 → 读出」的封装，不是能直接看全脑状态的模拟器。
验证改边，只能比**输出**。

设计：
    固定刺激（_visual 里方位角最接近 0 的一批神经元 + 一个远离的神经元）
    分别跑原版 / 改版，各 200 步，比输出的时间序列
"""
from __future__ import annotations

import os
import sys

import numpy as np

ORIG = r"C:\Users\luojie\projects\fly-reasoning\data\fly-data"
PATCHED = r"C:\Users\luojie\projects\fly-reasoning\data\fly-data-patched"

STEPS = 200
N_DRIVE = 120


def load(dir_path):
    os.environ["FLY_DATA"] = dir_path
    for m in [k for k in list(sys.modules) if k.startswith("flybrain")]:
        del sys.modules[m]
    from flybrain import FlyBrain
    fb = FlyBrain(device="cpu")
    fb.noise_amp = 0.0
    fb.noise_hz = 0.0
    return fb


def run(fb, drive_idx, label):
    fb.reset(seed=7)
    out = []
    for t in range(STEPS):
        if t < N_DRIVE:
            fb.stimulate(drive_idx, 20.0)
        o = fb.step()
        arr = np.asarray(o, dtype=np.float64).ravel()
        out.append(arr)
    M = np.array(out)                      # (STEPS, out_dim)
    print(f"  {label:8s} 输出维度 {M.shape[1]}  "
          f"基线 {M[:20].mean():+.6f}  刺激期 {M[20:N_DRIVE].mean():+.6f}  "
          f"末期 {M[-30:].mean():+.6f}")
    return M


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 84)
    print("P16d：改版 vs 原版，比 step() 输出")
    print("=" * 84)

    fa = load(ORIG)
    vis = np.asarray(fa._visual)
    az = np.asarray(fa.azimuth)
    print(f"\n视觉神经元 {len(vis)} 个，方位角范围 [{az.min():.3f}, {az.max():.3f}]")

    # 选目标附近的视觉神经元做刺激（这是一组真实的输入通道）
    near = vis[np.argsort(np.abs(az))[:50]]
    drive = near.astype(np.int64)
    print(f"刺激组：方位角最接近 0 的 50 个视觉神经元，索引范围 [{drive.min()}, {drive.max()}]")
    print(f"其中是否包含被改动的 #105716 / #26056："
          f"{105716 in drive} / {26056 in drive}")

    print("\n[A] 原版")
    Ma = run(fa, drive, "原版")

    print("\n[B] 改版")
    fb2 = load(PATCHED)
    Mb = run(fb2, drive, "改版")

    print("\n" + "=" * 84)
    print("[C] 比较")
    if Ma.shape != Mb.shape:
        print(f"    输出维度不同：{Ma.shape} vs {Mb.shape}")
        return

    d = np.abs(Ma - Mb)
    print(f"    逐帧最大差 |Δ| = {d.max():.10e}")
    print(f"    平均差          = {d.mean():.10e}")
    print(f"    刺激期差        = {np.abs(Ma[20:N_DRIVE] - Mb[20:N_DRIVE]).mean():.10e}")
    print()
    if d.max() < 1e-12:
        print("    → 输出完全一致：这条边在 200 步内没影响读出")
        print("      两种可能：(1) 该边不在输出通路上 (2) 权重被归一化抵消")
    else:
        print("    → 输出有差异 ⇒ **改写生效，FlyBrain 读到了新权重**")
        idx = np.unravel_index(np.argmax(d), d.shape)
        print(f"      最大差出现在 第{idx[0]}帧 第{idx[1]}维："
              f"原版 {Ma[idx]:+.8f} → 改版 {Mb[idx]:+.8f}")
    print("=" * 84)


if __name__ == "__main__":
    main()
