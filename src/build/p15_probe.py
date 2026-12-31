"""P15-probe：验证能否无损重建并改写果蝇连接组的权重矩阵

这是整个项目「把 L2 装回真实脑」的技术前提。当前 FlyBrain 只提供只读接口
（cells / reset / step / stimulate），没有任何改权重的入口。
所以要绕到底层：weights.npz 是标准 CSR 稀疏矩阵，可以重建、修改、存回。

本脚本只做三件事，不写入任何东西：
    1. 用 indptr/indices/data 重建 csr_matrix，与原始 npz 逐元素比对（无损性）
    2. 统计符号分布（Dale 定律：一个神经元输出应为同号）
    3. 选出一组可改造的目标神经元候选，报告它们现有的入/出度
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.sparse import csr_matrix

DATA = os.environ.get("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    wp = os.path.join(DATA, "weights.npz")
    bp = os.path.join(DATA, "brain.npz")

    print("=" * 90)
    print("P15-probe：连接组权重矩阵的读写可行性")
    print("=" * 90)

    d = np.load(wp)
    indices, indptr, data = d["indices"], d["indptr"], d["data"]
    shape = tuple(int(x) for x in d["shape"])
    fmt = d["format"].item() if d["format"].dtype.kind == "S" else d["format"]
    print(f"\n[1] 原始结构")
    print(f"    format  = {fmt}")
    print(f"    shape   = {shape}")
    print(f"    边数    = {len(data):,}")
    print(f"    节点数  = {shape[0]:,}")

    # 零拷贝：csr_matrix 直接接收 float32 的 data，不做任何 dtype 转换
    # 踩坑记录：上一版写 astype(np.float64)（102 MB → 204 MB），
    # 再 astype(np.float32) 复制一次，在碎片化内存上分配 97.6 MiB 失败。
    # 机器实际空闲 30 GB —— 是找不到连续块，不是内存不够。别去改参数，去掉拷贝即可。
    W = csr_matrix((data, indices, indptr), shape=shape)
    print(f"\n[2] 重建 csr_matrix（零拷贝）")
    print(f"    nnz     = {W.nnz:,}")
    print(f"    dtype   = {W.dtype}")
    print(f"    共享内存 : {np.shares_memory(W.data, data)}")
    print(f"    data 一致   : {np.array_equal(W.data, data)}")
    print(f"    indices 一致: {np.array_equal(W.indices, indices)}")
    print(f"    indptr 一致 : {np.array_equal(W.indptr, indptr)}")
    print(f"    indptr[-1]  = {int(indptr[-1]):,}  "
          f"({'与 nnz 一致' if int(indptr[-1]) == W.nnz else '与 nnz 不一致'})")

    # ── 符号分布（Dale 定律） ───────────────────────────────
    print(f"\n[3] 符号分布（Dale 定律检查）")
    pos = int((data > 0).sum())
    neg = int((data < 0).sum())
    zero = int((data == 0).sum())
    print(f"    正值边  = {pos:,}  ({pos/len(data)*100:.2f}%)")
    print(f"    负值边  = {neg:,}  ({neg/len(data)*100:.2f}%)")
    print(f"    零值边  = {zero:,}")

    # 按目标节点（列）看符号一致性：若 Dale 成立，同一列应只有一种符号
    Wc = W.tocsc()
    mixed = 0
    checked = 0
    for j in range(0, shape[1], 997):        # 抽样
        col = Wc.data[Wc.indptr[j]:Wc.indptr[j+1]]
        if len(col) < 2:
            continue
        checked += 1
        if (col > 0).any() and (col < 0).any():
            mixed += 1
    print(f"    抽样 {checked} 个目标节点，其中符号混合 {mixed} 个 "
          f"({mixed/checked*100:.1f}%)")
    print(f"    → {'Dale 成立（每列同号）' if mixed == 0 else '存在混合，符号按边存储而非按神经元'}")

    # ── 度分布 ──────────────────────────────────────────
    print(f"\n[4] 度分布（决定选哪些神经元做改造目标）")
    outdeg = np.diff(W.indptr)
    indeg = np.diff(Wc.indptr)
    print(f"    出度: 均值 {outdeg.mean():.1f}  中位 {np.median(outdeg):.0f}  "
          f"最大 {outdeg.max()}  为 0 的 {int((outdeg==0).sum()):,}")
    print(f"    入度: 均值 {indeg.mean():.1f}  中位 {np.median(indeg):.0f}  "
          f"最大 {indeg.max()}")

    # ── 候选目标：挑一类神经元 ─────────────────────────────
    b = np.load(bp, allow_pickle=True)
    ct = b["cell_type"]
    sc = b["superclass"]
    print(f"\n[5] 候选神经元（按 superclass 统计）")
    uniq, cnt = np.unique(sc, return_counts=True)
    order = np.argsort(-cnt)
    for i in order[:12]:
        print(f"    {uniq[i]:24s} {cnt[i]:>7,}")
    total = len(np.unique(ct))
    print(f"    cell_type 种类数: {total:,}")

    # 选一种中等规模的类型，报告其度
    print(f"\n[6] 挑一类看细节（用于 L2 改造的 12 个目标）")
    for name in ["KC", "Kenyon_Cell"]:
        try:
            idx = np.where(ct == name)[0]
        except Exception:
            continue
        if len(idx) == 0:
            continue
        print(f"    cell_type == {name}: {len(idx):,} 个")
        sub_out = outdeg[idx]
        sub_in = indeg[idx]
        print(f"      出度 均值 {sub_out.mean():.1f}  入度 均值 {sub_in.mean():.1f}")
        break
    else:
        # 退化：用最大的 superclass
        biggest = uniq[order[0]]
        idx = np.where(sc == biggest)[0][:3000]
        print(f"    superclass == {biggest}: 取前 {len(idx)} 个")
        print(f"      出度 均值 {outdeg[idx].mean():.1f}  入度 均值 {indeg[idx].mean():.1f}")

    print()
    print("=" * 90)
    print("判读：若 [2] 全部一致 + 往返无损，则连接组可直接改写")
    print("=" * 90)


if __name__ == "__main__":
    main()
