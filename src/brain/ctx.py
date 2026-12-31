"""诊断：为什么连 S0（读一条边、答左侧符号）都失败？

假设：KC 响应依赖上下文——同一符号在序列不同位置产生不同模式，
      导致「符号模板匹配」失效，特征不再是 one-hot。

验证：同一符号在「冷启动（每次 reset）」与「连续序列」两种条件下的
      KC 模式相似度。

判据：
  冷启动自相似 ≈ 1.0  且  连续序列自相似 << 1  → 假设成立
  → L1 缺少上下文无关的符号编码（等于 §4.2 的"没有变量绑定"）
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")

import numpy as np  # noqa: E402
from flybrain import FlyBrain  # noqa: E402

STEPS = 5
GAP = 2
DRIVE = 0.3
K = 200

brain = FlyBrain(device="cpu")
brain.noise_amp = 0.0
brain.noise_hz = 0.0
ct = np.array([str(t) for t in brain.cell_type])
orn = sorted({t for t in ct if t.startswith("ORN_")})
in_idx = {t: np.where(ct == t)[0] for t in orn[:8]}
kc_idx = np.where(np.char.startswith(ct, "KC"))[0]
mask = np.zeros(brain.n, dtype=bool)


def kwta():
    v = brain.v
    vals = v[kc_idx, 0]
    if len(vals) <= K:
        return
    thr = np.partition(vals, -K)[-K]
    v[kc_idx[vals < thr], 0] = 0.0


def run_ch(ch):
    src = in_idx[orn[ch]]
    counts = np.zeros(len(kc_idx), dtype=np.float32)
    for _ in range(STEPS):
        kwta()
        f = brain.step(inject=[(src, DRIVE)])
        if f.size:
            mask[:] = False
            mask[f] = True
            counts += mask[kc_idx]
    for _ in range(GAP):
        kwta()
        brain.step(inject=[])
    return counts


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float((a @ b) / (na * nb))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 70)
    print("上下文依赖性诊断")
    print("=" * 70)

    # 1) 冷启动自相似：同一符号连续两次独立呈现
    print("\n[1] 冷启动自相似（每次 reset 后单独呈现同一符号）")
    print(f"{'符号':<6}{'激活数1':>9}{'激活数2':>9}{'余弦':>9}")
    cold = {}
    for ch in range(6):
        brain.reset(); a = run_ch(ch)
        brain.reset(); b = run_ch(ch)
        cold[ch] = a
        print(f"ch{ch:<5}{int((a>0).sum()):>9}{int((b>0).sum()):>9}{cos(a, b):>9.3f}")

    # 2) 冷启动互相似：不同符号之间
    print("\n[2] 冷启动互相似（不同符号应接近 0）")
    M = np.zeros((6, 6))
    for i in range(6):
        for j in range(6):
            M[i, j] = cos(cold[i], cold[j])
    print("      " + "".join(f"{'ch'+str(j):>8}" for j in range(6)))
    for i in range(6):
        print(f"ch{i:<4}" + "".join(f"{M[i,j]:>8.2f}" for j in range(6)))
    off = M[~np.eye(6, dtype=bool)]
    print(f"  非对角平均 = {off.mean():.3f}")

    # 3) 连续序列中同一符号（位置 0 vs 位置 3）
    print("\n[3] 连续序列中的自相似（该符号出现在位置 0 与位置 3）")
    print(f"{'符号':<6}{'pos0 激活':>10}{'pos3 激活':>10}{'余弦':>9}")
    for ch in range(6):
        brain.reset()
        p0 = run_ch(ch)
        for _ in range(2):          # 中间插入两个别的 token
            run_ch((ch + 1) % 6)
        p3 = run_ch(ch)
        print(f"ch{ch:<5}{int((p0>0).sum()):>10}{int((p3>0).sum()):>10}{cos(p0, p3):>9.3f}")

    print("\n" + "=" * 70)
    print("判读：")
    print("  [1]/[2] 好（≈1 / ≈0）但 [3] 低  → 上下文依赖，L1 无稳定符号编码")
    print("  [3] 也高                        → 上下文无关，问题在别处")
    print("=" * 70)


if __name__ == "__main__":
    main()
