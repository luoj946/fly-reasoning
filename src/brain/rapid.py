"""诊断：KC 需要多少步才响应？（修正「5 步/token」的错误假设）

上一步发现：
  冷启动单次呈现 6 个符号，KC 激活数**全部为 0**
  但连续序列跑到第 3 个 token 时，KC 激活 3500（86%）

推论：KC 需要预热。5 步（= 0.1 s = 1 个 tau）不足以让信号走完 ORN→PN→KC。
     而 kWTA 每步清零非 top-k 的膜电位，进一步阻止累积。

本脚本：冷启动注入 10 步，再空跑 30 步，逐 step 记录 KC 激活数。
       分别测「有 kWTA」和「无 kWTA」。
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")

import numpy as np  # noqa: E402
from flybrain import FlyBrain  # noqa: E402

INJ = 10
TOTAL = 50
DRIVE = 0.3
K = 200

brain = FlyBrain(device="cpu")
brain.noise_amp = 0.0
brain.noise_hz = 0.0
ct = np.array([str(t) for t in brain.cell_type])
orn = sorted({t for t in ct if t.startswith("ORN_")})
in_idx = {t: np.where(ct == t)[0] for t in orn[:8]}
kc_idx = np.where(np.char.startswith(ct, "KC"))[0]
pn_idx = np.where(np.char.endswith(ct, "PN"))[0]
mask = np.zeros(brain.n, dtype=bool)


def kwta():
    v = brain.v
    vals = v[kc_idx, 0]
    if len(vals) <= K:
        return
    thr = np.partition(vals, -K)[-K]
    v[kc_idx[vals < thr], 0] = 0.0


def run(use_kwta):
    brain.reset()
    out = {"KC": [], "PN": []}
    for t in range(TOTAL):
        if use_kwta:
            kwta()
        f = brain.step(inject=[(in_idx[orn[0]], DRIVE)] if t < INJ else [])
        mask[:] = False
        if f.size:
            mask[f] = True
        out["KC"].append(int(mask[kc_idx].sum()))
        out["PN"].append(int(mask[pn_idx].sum()))
    return out


def show(name, arr):
    print(f"\n  {name}:")
    for i in range(0, len(arr), 10):
        chunk = arr[i:i + 10]
        print(f"    t={i:>2}-{i+9:<2} " + " ".join(f"{v:>5}" for v in chunk))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 72)
    print(f"KC 响应时间曲线（注入 {INJ} 步，共 {TOTAL} 步，drive={DRIVE}）")
    print("=" * 72)

    for use in (False, True):
        r = run(use)
        tag = "有 kWTA" if use else "无 kWTA"
        print(f"\n[{tag}]")
        show("KC", r["KC"])
        show("PN", r["PN"])
        first = next((i for i, v in enumerate(r["KC"]) if v > 0), None)
        peak = max(r["KC"])
        print(f"    → KC 首次放电于 t={first}  峰值 {peak}")

    print("\n" + "=" * 72)
    print("判读：")
    print("  若 KC 首次放电 > 5 步 → 5 步/token 太短，必须加长")
    print("  若有 kWTA 时永不放电   → kWTA 抑制过强，需要软化或延后")
    print("=" * 72)


if __name__ == "__main__":
    main()
