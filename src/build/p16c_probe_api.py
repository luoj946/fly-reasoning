"""P16c：探测 FlyBrain 的运行接口——step() 返回什么、状态存在哪

P16b 失败：fb.step() 返回的数组 size=1，不是 166700 个神经元的状态。
本脚本只做探测，不改任何东西。
"""
from __future__ import annotations

import os
import sys

import numpy as np

ORIG = r"C:\Users\luojie\projects\fly-reasoning\data\fly-data"


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    os.environ["FLY_DATA"] = ORIG
    from flybrain import FlyBrain
    fb = FlyBrain(device="cpu")

    print("=" * 80)
    print("P16c：FlyBrain 接口探测")
    print("=" * 80)

    print("\n[1] 实例属性")
    for k, v in sorted(vars(fb).items()):
        if isinstance(v, np.ndarray):
            print(f"    {k:20s} ndarray {v.shape} {v.dtype}  "
                  f"min={v.min():.4g} max={v.max():.4g}")
        elif isinstance(v, (int, float, str, bool)):
            print(f"    {k:20s} {type(v).__name__} = {v}")
        else:
            print(f"    {k:20s} {type(v).__name__}")

    print("\n[2] reset 后状态")
    fb.reset(seed=1)
    for k, v in sorted(vars(fb).items()):
        if isinstance(v, np.ndarray):
            print(f"    {k:20s} {v.shape}  sum={v.sum():.6f}")

    print("\n[3] step() 返回什么")
    for i in range(3):
        out = fb.step()
        t = type(out).__name__
        if isinstance(out, np.ndarray):
            print(f"    第{i+1}步: ndarray shape={out.shape} dtype={out.dtype} "
                  f"值前5={out.ravel()[:5]}")
        elif isinstance(out, tuple):
            print(f"    第{i+1}步: tuple len={len(out)} → "
                  f"{[type(x).__name__ for x in out]}")
        else:
            print(f"    第{i+1}步: {t} = {out}")

    print("\n[4] stimulate 签名")

    import inspect
    print(f"    {inspect.signature(fb.stimulate)}")
    print(f"    step:       {inspect.signature(fb.step)}")
    print(f"    synaptic_input: {inspect.signature(fb.synaptic_input)}")

    print("\n[5] 刺激后状态变化")
    fb.reset(seed=1)
    before = {k: v.copy() for k, v in vars(fb).items()
              if isinstance(v, np.ndarray) and v.size > 100}
    fb.stimulate(np.array([105716], dtype=np.int64), 20.0)
    for _ in range(5):
        fb.step()
    print("    刺激 #105716 后，各状态量的变化：")
    for k, v in sorted(vars(fb).items()):
        if isinstance(v, np.ndarray) and v.size > 100 and k in before:
            d = np.abs(v - before[k]).max()
            print(f"      {k:20s} max|Δ| = {d:.6f}  "
                  f"{'← 变了' if d > 1e-9 else ''}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
