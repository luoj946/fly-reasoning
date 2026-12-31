"""P16h：按正确方向改边——W 的行是突触后，列是突触前

P16g 确认文件写入没问题（sparse.load_npz 读出来是 1000），但行为不变。
根因在方向：flybrain/web.py:65 注释写明 `rows = postsynaptic`。

    W[i, j]  =  j → i 的权重   （j 突触前，i 突触后）

P16 改的是 W[105716, 26056]，实际是 **26056 → 105716**，方向反了：
   - 我刺激 105716（外部驱动压过这条边）
   - 我观察 26056（完全没被触及）
所以毫无反应。

本脚本：
    1. 把误改的 W[105716, 26056] 恢复成原值 -0.135593
    2. 把正确的 W[26056, 105716] 设为 +200（强兴奋）
    3. 刺激 105716，看 26056 是否放电暴增
判据：若 26056 放电暴增 ⇒ 改写通道彻底打通
"""
from __future__ import annotations

import gc
import os
import sys
import zipfile

import numpy as np
from scipy import sparse

ROOT = r"C:\Users\luojie\projects\fly-reasoning"
ORIG = os.path.join(ROOT, "data", "fly-data")
PATCHED = os.path.join(ROOT, "data", "fly-data-patched")

SRC = 105716      # 突触前（要刺激的）
DST = 26056       # 突触后（要观察的）
STEPS = 300
DRIVE = 25.0
STRONG = 200.0
ORIG_W = -0.135593


def load_npz(dir_path):
    return sparse.load_npz(os.path.join(dir_path, "weights.npz")).tocsr()


def edge_pos(W, pre, post):
    """返回 (data 下标, 当前值)；W 的行是 post，列是 pre。"""
    s, e = int(W.indptr[post]), int(W.indptr[post + 1])
    seg = W.indices[s:e]
    hit = np.where(seg == pre)[0]
    if len(hit) == 0:
        return None, None
    k = s + int(hit[0])
    return k, float(W.data[k])


def patch_and_save(dir_path, edits):
    """edits: [(data_index, value), ...]；用 scipy 自己的 save_npz 写回。"""
    dt_path = os.path.join(dir_path, "data.npy")
    dt = np.load(dt_path, mmap_mode="r+")
    old = []
    for i, v in edits:
        old.append(float(dt[i]))
        dt[i] = np.float32(v)
    dt.flush()
    del dt
    gc.collect()

    # 用 scipy 原生 save_npz：保证与 load_npz 完全对齐
    npz = os.path.join(dir_path, "weights.npz")
    W = sparse.load_npz(npz).tocsr()
    W.data = np.load(dt_path, mmap_mode="r").astype(np.float32)
    sparse.save_npz(npz, W, compressed=False)
    del W
    gc.collect()
    return old


def load_fb(dir_path):
    os.environ["FLY_DATA"] = dir_path
    for m in [k for k in list(sys.modules) if k.startswith("flybrain")]:
        del sys.modules[m]
    gc.collect()
    import flybrain
    fb = flybrain.FlyBrain(device="cpu")
    fb.noise_amp = 0.0
    fb.noise_hz = 0.0
    # 直接核对它内部持有的权重
    w = fb.weights
    print(f"    内部 weights: shape={w.shape}  "
          f"含 {STRONG} 的边数={int((np.abs(w) > 100).sum())}")
    return fb


def run(fb):
    fb.reset(seed=11)
    src_hits = dst_hits = total = 0
    for t in range(STEPS):
        if t < STEPS // 2:
            fb.stimulate(np.array([SRC], dtype=np.int64), DRIVE)
        arr = np.asarray(fb.step()).ravel()
        if arr.dtype.kind == "f" and arr.size <= 4:
            continue
        fired = arr.astype(np.int64, copy=False)
        total += len(fired)
        if SRC in fired:
            src_hits += 1
        if DST in fired:
            dst_hits += 1
    return src_hits, dst_hits, total


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 88)
    print("P16h：按正确方向改边（行=突触后，列=突触前）")
    print("=" * 88)

    W = load_npz(PATCHED)

    # ── 1. 定位两条边 ────────────────────────────────────
    wrong_i, wrong_v = edge_pos(W, DST, SRC)      # W[105716, 26056]：上一轮误改的
    right_i, right_v = edge_pos(W, SRC, DST)      # W[26056, 105716]：本轮要改的
    print(f"\n[1] 两条边的真实含义")
    print(f"    W[{SRC}, {DST}]  index={wrong_i}  值={wrong_v:+.6f}")
    print(f"       → 表示 {DST} → {SRC}（上一轮误改的就是它，需恢复）")
    print(f"    W[{DST}, {SRC}]  index={right_i}  值={right_v:+.6f}")
    print(f"       → 表示 {SRC} → {DST}（**这才是要改的**）")

    if right_i is None:
        print(f"\n[!] 找不到 {SRC}→{DST} 这条边，换一对神经元")
        return

    # ── 2. 修正 + 强兴奋 ─────────────────────────────────
    edits = [(wrong_i, ORIG_W), (right_i, STRONG)]
    old = patch_and_save(PATCHED, edits)
    print(f"\n[2] 改值（用 scipy.save_npz 写回）")
    print(f"    W[{SRC},{DST}] : {old[0]:+.6f} → {ORIG_W:+.6f}  （恢复原值）")
    print(f"    W[{DST},{SRC}] : {old[1]:+.6f} → {STRONG:+.6f}  （强兴奋）")

    # ── 3. 回读校验 ──────────────────────────────────────
    W2 = load_npz(PATCHED)
    _, v1 = edge_pos(W2, DST, SRC)
    _, v2 = edge_pos(W2, SRC, DST)
    print(f"\n[3] 回读（sparse.load_npz）")
    print(f"    W[{SRC},{DST}] = {v1:+.6f}")
    print(f"    W[{DST},{SRC}] = {v2:+.6f}  "
          f"{'✓' if abs(v2 - STRONG) < 1e-3 else '✗'}")

    # ── 4. 跑对照 ────────────────────────────────────────
    print(f"\n[4] 原版")
    a = run(load_fb(ORIG))
    print(f"\n[5] 改版（{SRC}→{DST} 权重 {STRONG}）")
    b = run(load_fb(PATCHED))

    print("\n" + "=" * 88)
    print("[6] 结论")
    print(f"    {'':10s}{'源放电':>8}{'目标放电':>10}{'全脑放电':>12}")
    print(f"    {'原版':10s}{a[0]:>8}{a[1]:>10}{a[2]:>12,}")
    print(f"    {'改版':10s}{b[0]:>8}{b[1]:>10}{b[2]:>12,}")
    print()
    if a[1] == b[1] and a[2] == b[2]:
        print("    → 仍无变化")
    else:
        print(f"    → 目标放电 {a[1]} → {b[1]}，全脑 {a[2]:,} → {b[2]:,}")
        print("      ⇒ **改写生效**：方向对了")
    print("=" * 88)


if __name__ == "__main__":
    main()
