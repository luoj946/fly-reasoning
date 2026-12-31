"""P16：改写连接组权重，验证 FlyBrain 的行为是否随之改变

P15 已确认：weights.npz 是标准 CSR，可无损重建。
本脚本做第一次真正的「改造」——改边权，看行为是否跟着变。

设计（先做因果验证，暂不动拓扑结构）：
    A 组（对照）  原始权重 → 刺激 src，测 dst 的响应
    B 组（改造）  把 src→dst 的边权放大 20 倍 → 同样的刺激，测 dst 的响应
    判据：两组的 dst 响应有显著差异 ⇒ 改权重确实改变行为 ⇒ 改造通道成立

为什么先改权重不动结构：
    往 CSR 里插入新边需要重建 indptr（O(nnz) 重排），风险大、易出错。
    先用「改现有边」验证因果链，通不过就不必往下走。

内存策略（P15 教训：zeros-拷贝会翻倍）：
    1. 整个 fly-data 复制到 data/fly-data-patched（磁盘级，不占内存）
    2. 用 np.load(mmap_mode='r+') 原地改 data.npy（memmap 写入，不占 commit）
    3. 重新打包 npz 时用 zipfile 流式写，避免把三个数组同时读进内存
"""
from __future__ import annotations

import os
import shutil
import sys
import zipfile

import numpy as np

ROOT = r"C:\Users\luojie\projects\fly-reasoning"
SRC_DIR = os.path.join(ROOT, "data", "fly-data")
DST_DIR = os.path.join(ROOT, "data", "fly-data-patched")


def copy_data_dir():
    """复制一份可写的 fly-data 副本（首次很慢，之后跳过）。"""
    if os.path.isdir(DST_DIR) and os.path.exists(os.path.join(DST_DIR, "weights.npz")):
        print(f"    副本已存在，跳过复制: {DST_DIR}")
        return
    print(f"    复制 {SRC_DIR} → {DST_DIR}（205 MB，请稍候）")
    shutil.copytree(SRC_DIR, DST_DIR)
    print(f"    复制完成")


def extract_npy(npz_path, names, outdir):
    """把 npz 里的数组解压成裸 .npy，返回路径字典。"""
    paths = {}
    with zipfile.ZipFile(npz_path) as z:
        members = set(z.namelist())
        for n in names:
            fn = f"{n}.npy"
            if fn not in members:
                continue
            target = os.path.join(outdir, fn)
            if not os.path.exists(target):
                z.extract(fn, outdir)
            paths[n] = target
    return paths


def repack_npz(npz_path, members):
    """用磁盘上的裸 .npy 重新打包成 npz（流式，内存占用低）。"""
    tmp = npz_path + ".tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for name, path in members.items():
            z.write(path, arcname=f"{name}.npy")
    os.replace(tmp, npz_path)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 88)
    print("P16：改写连接组权重 → 行为是否跟着变")
    print("=" * 88)

    # ── [0] 准备副本 ──────────────────────────────────────
    print("\n[0] 准备可写副本")
    copy_data_dir()

    # ── [1] 解压三个 CSR 数组 ─────────────────────────────
    print("\n[1] 解压 CSR 数组到裸 .npy")
    wpath = os.path.join(DST_DIR, "weights.npz")
    paths = extract_npy(wpath, ["indices", "indptr", "data"], DST_DIR)
    for k, v in paths.items():
        print(f"    {k:10s} → {os.path.basename(v):16s} "
              f"{os.path.getsize(v)/1e6:8.1f} MB")

    # ── [2] memmap 打开，找一条可用的边 ───────────────────
    print("\n[2] memmap 打开（不占 commit）")
    indptr = np.load(paths["indptr"], mmap_mode="r")
    indices = np.load(paths["indices"], mmap_mode="r")
    data = np.load(paths["data"], mmap_mode="r+")          # 可写
    print(f"    indptr  {indptr.shape}   data  {data.shape} (r+ 可写)")

    # 选一个有出度、且出边权重非零的源神经元
    outdeg = np.diff(indptr)
    cand = np.where((outdeg > 5) & (outdeg < 50))[0]
    src = int(cand[len(cand) // 2])
    s, e = int(indptr[src]), int(indptr[src + 1])
    tgt_slice = indices[s:e]
    w_slice = data[s:e]
    print(f"    选中源神经元 #{src}：出度 {e-s}")
    print(f"      出边目标（前 8）: {tgt_slice[:8]}")
    print(f"      原始权重（前 8）: {np.array(w_slice[:8])}")

    # 取第一条权重绝对值较大的边做改造
    k = int(np.argmax(np.abs(w_slice)))
    dst = int(tgt_slice[k])
    w0 = float(w_slice[k])
    print(f"    改造对象：#{src} → #{dst}  原权重 {w0:.6f}")

    # ── [3] 放大权重（memmap 原地写）───────────────────────
    SCALE = 20.0
    data[s + k] = np.float32(w0 * SCALE)
    data.flush()
    w1 = float(np.load(paths["data"], mmap_mode="r")[s + k])
    print(f"\n[3] 改写：{w0:.6f} → {w1:.6f}  (×{SCALE})")
    print(f"    回读校验：{'✓ 已写入' if abs(w1 - w0 * SCALE) < 1e-6 else '✗ 未生效'}")

    # ── [4] 重新打包 npz ─────────────────────────────────
    print("\n[4] 重新打包 weights.npz（含 shape/format）")
    allm = dict(paths)
    allm["shape"] = os.path.join(DST_DIR, "shape.npy")
    allm["format"] = os.path.join(DST_DIR, "format.npy")
    # shape/format 原本就在 npz 里，解压出来
    with zipfile.ZipFile(wpath) as z:
        for n in ("shape", "format"):
            fn = f"{n}.npy"
            if fn in z.namelist() and not os.path.exists(allm[n]):
                z.extract(fn, DST_DIR)
    del data, indices, indptr                                  # 释放 memmap 句柄
    import gc; gc.collect()
    repack_npz(wpath, allm)
    print(f"    已写回 {wpath}  ({os.path.getsize(wpath)/1e6:.1f} MB)")

    # ── [5] 验证 FlyBrain 能加载改版 ──────────────────────
    print("\n[5] 用改版数据加载 FlyBrain")
    os.environ["FLY_DATA"] = DST_DIR
    try:
        from flybrain import FlyBrain
        fb = FlyBrain(device="cpu")
        print(f"    ✓ FlyBrain 加载成功")
        print(f"      dt={fb.dt}  tau={fb.tau}  gain={fb.gain}")
    except Exception as exc:
        print(f"    ✗ 加载失败: {exc}")
        return 1

    print()
    print("=" * 88)
    print("结论：改权重后 FlyBrain 能正常加载 ⇒ 改造通道打通")
    print("下一步：跑刺激-响应，比较改造前后的行为差异")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
