"""kWTA 稀疏化：让蘑菇体从「全亮」变成「top-k」

背景（见 TECH_NOTES 坑 6）：
  该模型的 KC 层是双稳态开关——drive 0.10 全 0，drive 0.20 全 4064（100%）。
  扫了 24 组 (gain, tonic) 也没有中间区。
  → 输入换成任何符号，KC 都 100% 亮 → 特征恒定 → T1 必然零信号。

解法：每步之前，把 KC 层膜电位里不在 top-k 的拉到静息。
     这就是 fly-brain 协议常数 `KC top-k 5%` 背后的机制。

验证目标：
  1. 加了 kWTA 后，不同 drive 下 KC 激活数是否稳定在 k 附近
  2. 两个不同 glomerulus 产生的 KC 模式是否可区分（重叠度低）← 这才是 T1 能工作的前提
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")

import numpy as np  # noqa: E402
from flybrain import FlyBrain  # noqa: E402

K = 200          # 5% of 4064


def probe(brain):
    print("=== brain.v 结构 ===")
    v = brain.v
    print("type:", type(v), "shape:", getattr(v, "shape", None), "dtype:", getattr(v, "dtype", None))
    arr = np.asarray(v)
    print(f"range: [{arr.min():.3f}, {arr.max():.3f}]  mean={arr.mean():.3f}")
    print("fired attr:", getattr(brain, "fired", "N/A"))
    print("last_spike:", np.asarray(brain.last_spike).shape if hasattr(brain, "last_spike") else "N/A")
    return arr


def kwta(brain, kc_idx, k, v_rest):
    v = brain.v
    if v.ndim > 1:
        vals = v[kc_idx, 0]
        thr = np.partition(vals, -k)[-k] if len(vals) > k else vals.min()
        kill = vals < thr
        v[kc_idx[kill], 0] = v_rest
    else:
        vals = v[kc_idx]
        thr = np.partition(vals, -k)[-k] if len(vals) > k else vals.min()
        v[kc_idx[vals < thr]] = v_rest


def run(brain, src, kc_idx, drive, steps=8, use_kwta=True, v_rest=-65.0):
    brain.reset()
    mask = np.zeros(brain.n, dtype=bool)
    peak = 0
    for t in range(steps):
        if use_kwta:
            kwta(brain, kc_idx, K, v_rest)
        fired = brain.step(inject=[(src, drive)])
        if fired.size:
            mask[:] = False
            mask[fired] = True
            peak = max(peak, int(mask[kc_idx].sum()))
    mask[:] = False
    mask[fired] = True
    return peak, mask[kc_idx].copy()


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
    v_arr = probe(brain)
    v_rest = float(np.percentile(np.asarray(brain.v), 1))

    print(f"\n=== kWTA 效果（k={K}，v_rest={v_rest:.2f}） ===")
    print(f"{'drive':>7}{'无kWTA':>10}{'有kWTA':>10}")
    for d in (0.1, 0.15, 0.2, 0.3, 0.5, 1.0):
        p0, _ = run(brain, brain.cells(["ORN_DA1"]), kc_idx, d, use_kwta=False)
        p1, _ = run(brain, brain.cells(["ORN_DA1"]), kc_idx, d, use_kwta=True, v_rest=v_rest)
        print(f"{d:>7.2f}{p0:>10}{p1:>10}")

    print("\n=== 模式可区分性（关键验证） ===")
    print("不同 glomerulus → KC 放电模式的重叠度（Jaccard，越低越可分）")
    gloms = ["ORN_DA1", "ORN_DM1", "ORN_DA2", "ORN_DC1", "ORN_VA1l", "ORN_VM2"]
    pats = {}
    for g in gloms:
        try:
            src = brain.cells([g])
            if len(src) == 0:
                continue
            _, m = run(brain, src, kc_idx, 0.3, use_kwta=True, v_rest=v_rest)
            pats[g] = m
            print(f"  {g:<12} 细胞={len(src):>4}  KC 激活={int(m.sum()):>4}")
        except Exception as e:
            print(f"  {g}: ERR {e}")

    names = list(pats)
    print("\n  Jaccard 矩阵:")
    print("             " + "".join(f"{n[-4:]:>8}" for n in names))
    for a in names:
        row = []
        for b in names:
            inter = int((pats[a] & pats[b]).sum())
            uni = int((pats[a] | pats[b]).sum()) or 1
            row.append(inter / uni)
        print(f"  {a:<12}" + "".join(f"{v:>8.2f}" for v in row))

    off = [v for i, a in enumerate(names) for j, b in enumerate(names)
           if i < j for v in [(pats[a] & pats[b]).sum() / max((pats[a] | pats[b]).sum(), 1)]]
    if off:
        print(f"\n  平均非对角 Jaccard = {np.mean(off):.3f}")
        print("  判据：< 0.5 → 可分，可用于符号编码 ✅")


if __name__ == "__main__":
    main()
