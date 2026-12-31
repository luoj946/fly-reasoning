"""P16f：诊断——改了权重但行为逐位相同，是效应太小还是没读到新文件

P16e 结果：原版和改版 150/21/251 完全一致。两种可能，修法相反：
    A 效应太小      → 加权重要边、改更多边
    B 没读新文件    → 修加载路径（模块缓存 / 路径解析）

判别方法：把这条边改成**极端值 +1000**（强兴奋，生理上不可能），再跑。
    A 若仍无变化 ⇒ 必然没读到新文件（一条 +1000 的边不可能毫无痕迹）
    B 若剧变     ⇒ 原来的 ×20 抑制确实被下游淹没

同时打印：加载时实际读的是哪个文件、mtime、以及该边的当前值。
"""
from __future__ import annotations

import gc
import os
import sys
import time

import numpy as np

ROOT = r"C:\Users\luojie\projects\fly-reasoning"
ORIG = os.path.join(ROOT, "data", "fly-data")
PATCHED = os.path.join(ROOT, "data", "fly-data-patched")

SRC = 105716
DST = 26056
STEPS = 300
DRIVE = 25.0
EXTREME = 1000.0


def find_edge_index(dir_path, src, dst):
    """在指定目录的 CSR 里定位 src→dst 这条边在 data 中的下标。"""
    ip = np.load(os.path.join(dir_path, "indptr.npy"), mmap_mode="r")
    ix = np.load(os.path.join(dir_path, "indices.npy"), mmap_mode="r")
    s, e = int(ip[src]), int(ip[src + 1])
    seg = np.asarray(ix[s:e])
    hits = np.where(seg == dst)[0]
    if len(hits) == 0:
        return None
    return s + int(hits[0])


def set_edge(dir_path, idx, value):
    dt = np.load(os.path.join(dir_path, "data.npy"), mmap_mode="r+")
    old = float(dt[idx])
    dt[idx] = np.float32(value)
    dt.flush()
    del dt
    gc.collect()
    return old


def repack(dir_path):
    import zipfile
    npz = os.path.join(dir_path, "weights.npz")
    tmp = npz + ".tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for n in ("indices", "indptr", "data", "shape", "format"):
            p = os.path.join(dir_path, f"{n}.npy")
            if os.path.exists(p):
                z.write(p, arcname=f"{n}.npy")
    os.replace(tmp, npz)
    return npz


def load(dir_path):
    os.environ["FLY_DATA"] = dir_path
    for m in [k for k in list(sys.modules) if k.startswith("flybrain")]:
        del sys.modules[m]
    gc.collect()
    import flybrain
    print(f"    flybrain.__file__ = {flybrain.__file__}")
    # 模块级 DATA 常量是关键：它决定读哪个目录
    data_const = getattr(flybrain, "DATA", None)
    print(f"    flybrain.DATA     = {data_const}")
    fb = flybrain.FlyBrain(device="cpu")
    fb.noise_amp = 0.0
    fb.noise_hz = 0.0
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
    print("P16f：诊断加载路径")
    print("=" * 88)

    # ── 1. 定位并设置极端值 ──────────────────────────────
    idx = find_edge_index(PATCHED, SRC, DST)
    if idx is None:
        print(f"\n[!] 在 patched 副本里找不到边 {SRC}→{DST}")
        return
    old = set_edge(PATCHED, idx, EXTREME)
    print(f"\n[1] 边的位置与改值")
    print(f"    data 下标   = {idx}")
    print(f"    当前值      = {old:.6f}   ← 上一轮 ×20 的结果")
    print(f"    改为        = {EXTREME}   （极端兴奋）")

    npz = repack(PATCHED)
    st = os.stat(npz)
    print(f"\n[2] 重新打包")
    print(f"    {npz}")
    print(f"    大小 {st.st_size/1e6:.1f} MB   mtime {time.strftime('%H:%M:%S', time.localtime(st.st_mtime))}")

    print(f"\n[3] 加载原版")
    fa = load(ORIG)
    a = run(fa)

    print(f"\n[4] 加载改版（边权 {EXTREME}）")
    fbx = load(PATCHED)
    b = run(fbx)

    print("\n" + "=" * 88)
    print("[5] 对比")
    print(f"    {'':12s}{'源放电':>8}{'目标放电':>10}{'全脑放电':>10}")
    print(f"    {'原版':12s}{a[0]:>8}{a[1]:>10}{a[2]:>10,}")
    print(f"    {'改版':12s}{b[0]:>8}{b[1]:>10}{b[2]:>10,}")
    print()
    if a == b:
        print("    → 完全一致，连 +1000 的边都没留下痕迹")
        print("      ⇒ **FlyBrain 没有读取改后的文件**")
        print("        查 flybrain.DATA 是否指向 patched 目录、是否有别处的缓存")
    else:
        print("    → 有差异 ⇒ 加载路径正常，之前 ×20 的效应只是被下游淹没了")
    print("=" * 88)


if __name__ == "__main__":
    main()
