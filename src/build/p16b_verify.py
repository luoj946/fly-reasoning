"""P16b：因果验证——改了一条边，行为变不变

P16 已把 #105716 → #26056 的权重从 -0.135593 放大 20 倍到 -2.711864（强抑制）。
本脚本做对照实验：
    A 原版   fly-data           → 刺激 #105716，测 #26056
    B 改版   fly-data-patched   → 同样的刺激，测 #26056
判据：
    改的是**负权重**（抑制），放大 20 倍 ⇒ B 组的 #26056 响应应当**低于** A 组
    若两组无差异 ⇒ 这条边在回路里不起作用（也有可能），需换更强的改法

注意：这是「改完之后 FlyBrain 认不认」的最小验证，不涉及任务准确率。
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = r"C:\Users\luojie\projects\fly-reasoning"
ORIG = os.path.join(ROOT, "data", "fly-data")
PATCHED = os.path.join(ROOT, "data", "fly-data-patched")

SRC = 105716      # P16 改动的源神经元
DST = 26056       # P16 改动的目标神经元
STEPS = 80
DRIVE = 8.0


def load(dir_path):
    """在指定数据目录上加载一个 FlyBrain（每次都要改环境变量）。"""
    os.environ["FLY_DATA"] = dir_path
    # 清掉已导入的模块缓存，强制重新读数据
    for m in [k for k in list(sys.modules) if k.startswith("flybrain")]:
        del sys.modules[m]
    from flybrain import FlyBrain
    fb = FlyBrain(device="cpu")
    fb.noise_amp = 0.0          # 关噪声，否则测的是噪声不是刺激
    fb.noise_hz = 0.0
    fb.reset(seed=1234)
    return fb


def probe(fb, label):
    """刺激 SRC，记录 DST 的逐帧响应。"""
    fb.reset(seed=1234)
    idx = np.array([SRC], dtype=np.int64)
    trace = []
    fired_total = []
    for t in range(STEPS):
        if t < 10:                                  # 前 10 帧给持续驱动
            fb.stimulate(idx, DRIVE)
        out = fb.step()
        arr = np.asarray(out, dtype=np.float64).ravel()
        trace.append(arr[DST])
        fired_total.append(float(arr.mean()))
    tr = np.array(trace)
    print(f"  {label:10s} DST 响应: 基线 {tr[:10].mean():+.6f}  "
          f"刺激期 {tr[10:40].mean():+.6f}  末期 {tr[-20:].mean():+.6f}")
    print(f"  {'':10s} 全脑均值: 基线 {np.mean(fired_total[:10]):.6f}  "
          f"刺激期 {np.mean(fired_total[10:40]):.6f}  峰值 {tr.max():+.6f}")
    return tr


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 84)
    print("P16b：改一条边，行为变不变")
    print("=" * 84)
    print(f"源 #{SRC} → 目标 #{DST}   驱动 {DRIVE}×10 帧   总 {STEPS} 帧")

    print("\n[A] 原版权重")
    fa = load(ORIG)
    ta = probe(fa, "原版")

    print("\n[B] 改版权重（该边 ×20，强抑制）")
    fb_ = load(PATCHED)
    tb = probe(fb_, "改版")

    # ── 比较 ──────────────────────────────────────────────
    seg_a = ta[10:40].mean()
    seg_b = tb[10:40].mean()
    diff = seg_b - seg_a
    rel = diff / (abs(seg_a) + 1e-12)

    print("\n" + "=" * 84)
    print("[C] 结论")
    print(f"    刺激期均值  原版 {seg_a:+.6f}   改版 {seg_b:+.6f}")
    print(f"    差值 {diff:+.6f}   相对变化 {rel*100:+.2f}%")
    print()
    if abs(rel) < 1e-6:
        print("    → 完全无变化：这条边在 80 帧内未影响 DST")
        print("      可能原因：(1) DST 有其它强输入压倒它 (2) 需要更长积分时间")
        verdict = "无变化"
    elif diff < 0:
        print("    → 改版更低：**符合预期**（放大的是抑制权重）")
        print("      ⇒ 改写生效，FlyBrain 读到了新权重")
        verdict = "符合预期"
    else:
        print("    → 改版更高：方向出乎意料（放大抑制却升高）")
        print("      可能经由多跳回路间接去抑制，需进一步查")
        verdict = "方向异常"

    print("=" * 84)
    return verdict


if __name__ == "__main__":
    main()
