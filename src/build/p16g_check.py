"""P16g：FlyBrain 用 sparse.load_npz 读权重——检查它到底读到了什么

线索（brain.py:104）：
    W = sparse.load_npz(data / "weights.npz")
    self.indptr, self.indices, self.weights = W.indptr, W.indices, W.data

我用 zipfile 重新打包过 weights.npz。若打包方式与 scipy 的约定不符，
load_npz 可能读到旧内容或异常内容，而行为上不易察觉。

本脚本用**同一个加载器**打开 patched 文件，直接读那条边的值。
若读出来不是 1000，说明我的重打包破坏了文件。
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy import sparse

ROOT = r"C:\Users\luojie\projects\fly-reasoning"
ORIG = os.path.join(ROOT, "data", "fly-data", "weights.npz")
PATCHED = os.path.join(ROOT, "data", "fly-data-patched", "weights.npz")

IDX = 17876126      # P16f 改的那条边在 data 中的下标
SRC, DST = 105716, 26056


def inspect(path, label):
    print(f"\n[{label}] {path}")
    if not os.path.exists(path):
        print("    文件不存在")
        return None
    print(f"    大小 {os.path.getsize(path)/1e6:.1f} MB")

    # 先看 zip 内部成员
    import zipfile
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        print(f"    zip 成员: {names}")
        for n in names:
            info = z.getinfo(n)
            print(f"      {n:14s} {info.file_size/1e6:8.2f} MB  "
                  f"compress={info.compress_type}")

    try:
        W = sparse.load_npz(path)
        print(f"    load_npz OK: shape={W.shape} nnz={W.nnz} dtype={W.dtype}")
    except Exception as exc:
        print(f"    load_npz 失败: {type(exc).__name__}: {exc}")
        return None

    v = float(W.data[IDX])
    print(f"    W.data[{IDX}] = {v:.6f}   ← 期望 patched 为 1000.0")

    # 顺带核对这条边是否存在于 src 的行段里
    s, e = int(W.indptr[SRC]), int(W.indptr[SRC + 1])
    seg_ix = W.indices[s:e]
    seg_w = W.data[s:e]
    hit = np.where(seg_ix == DST)[0]
    if len(hit):
        k = int(hit[0])
        print(f"    在 #{SRC} 的出边里定位到 #{DST}: "
              f"index={s+k if s+k == IDX else f'{s+k}（与 IDX {IDX} 不符！）'}  "
              f"权重={float(seg_w[k]):.6f}")
    else:
        print(f"    ⚠ #{SRC} 的出边里找不到 #{DST}")
    return W


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 88)
    print("P16g：sparse.load_npz 读到的到底是什么")
    print("=" * 88)

    a = inspect(ORIG, "原版")
    b = inspect(PATCHED, "改版")

    print("\n" + "=" * 88)
    print("[结论]")
    if a is None or b is None:
        print("    有一边加载失败，见上")
    else:
        va, vb = float(a.data[IDX]), float(b.data[IDX])
        print(f"    原版 W.data[{IDX}] = {va:.6f}")
        print(f"    改版 W.data[{IDX}] = {vb:.6f}")
        print(f"    nnz 对比: {a.nnz:,} vs {b.nnz:,}")
        print()
        if abs(vb - 1000.0) < 1e-3:
            print("    → 文件里确实是 1000，sparse.load_npz 读得到")
            print("      ⇒ 问题在 FlyBrain 内部（可能用了别的字段或缓存）")
        elif abs(vb - va) < 1e-9:
            print("    → 文件里仍是旧值，我的重打包没生效")
            print("      ⇒ 问题在写入侧的 zipfile 打包方式")
        else:
            print("    → 读到了意外的值，需进一步查")
    print("=" * 88)


if __name__ == "__main__":
    main()
