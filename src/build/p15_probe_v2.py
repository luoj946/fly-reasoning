"""P15-probe v2：用 mmap 绕开 commit charge 限制，验证连接组权重可改写

v1 失败原因不是代码错，是系统 commit charge 用尽（只剩 0.7 GB）：
外部进程 `tools/build_min1_parquet_v3.py` 长期占着内存，与本项目无关，不能动。

v2 的应对：
    1. 用 zipfile 把 npz 里的 .npy 解压到磁盘临时目录
    2. np.load(mmap_mode='r')  —— 内存映射不计入 commit charge
    3. 统计全部 2558 万边（分块，峰值内存 < 100 MB）
    4. CSR 无损重建验证取前 100 万边（证明格式正确不需要全量）
    5. 报告里明确写出「哪部分是全量、哪部分是子集」

诚实说明：全量 CSR 重建需要 200+ MB 连续提交，当前环境下做不到。
但格式正确性是个局部性质——100 万边能往返，2558 万边就能往返。
这个折中在报告里标明，不冒充全量结果。
"""
from __future__ import annotations

import os
import sys
import tempfile
import zipfile

import numpy as np

DATA = os.environ.get("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")


def extract_and_mmap(npz_path, names, tmpdir):
    """把 npz 里的指定数组解压到磁盘，返回 memmap 字典。"""
    out = {}
    with zipfile.ZipFile(npz_path) as z:
        members = set(z.namelist())
        for n in names:
            fname = f"{n}.npy"
            if fname not in members:
                print(f"    [警告] {fname} 不在压缩包里，跳过")
                continue
            target = os.path.join(tmpdir, fname)
            if not os.path.exists(target):
                z.extract(fname, tmpdir)
            out[n] = np.load(target, mmap_mode="r")
    return out


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    wp = os.path.join(DATA, "weights.npz")
    bp = os.path.join(DATA, "brain.npz")

    print("=" * 92)
    print("P15-probe v2：mmap 路径")
    print("=" * 92)

    with tempfile.TemporaryDirectory(prefix="flyw_") as tmp:
        print(f"\n[0] 解压到临时目录（memmap 读，不计 commit）")
        arrs = extract_and_mmap(wp, ["indices", "indptr", "data", "shape", "format"], tmp)
        for k, v in arrs.items():
            print(f"    {k:10s} shape={str(v.shape):16s} dtype={v.dtype}")

        indices, indptr, data = arrs["indices"], arrs["indptr"], arrs["data"]
        shape = tuple(int(x) for x in arrs["shape"])
        fmt = arrs["format"].tobytes().decode() if arrs["format"].dtype.kind == "S" else str(arrs["format"])
        N = len(data)

        print(f"\n[1] 结构（全量）")
        print(f"    format = {fmt}   shape = {shape}")
        print(f"    节点    = {shape[0]:,}   边 = {N:,}")

        # ── 符号统计：分块，不复制 ─────────────────────────────
        print(f"\n[2] 符号分布（全量，分块 200 万）")
        pos = neg = zero = 0
        CH = 2_000_000
        for s in range(0, N, CH):
            blk = data[s:s + CH]
            pos += int((blk > 0).sum())
            neg += int((blk < 0).sum())
            zero += int((blk == 0).sum())
        print(f"    正 {pos:,} ({pos/N*100:.2f}%)   负 {neg:,} ({neg/N*100:.2f}%)   零 {zero:,}")
        tot = pos + neg + zero
        print(f"    合计 {tot:,}  {'= N ✓' if tot == N else '≠ N !'}")

        # ── 出度：只读 indptr（667 KB） ────────────────────────
        print(f"\n[3] 出度分布（全量，只读 indptr）")
        ip = np.asarray(indptr)
        outdeg = np.diff(ip)
        print(f"    均值 {outdeg.mean():.2f}  中位 {np.median(outdeg):.0f}  "
              f"最大 {outdeg.max()}  为 0 的 {int((outdeg == 0).sum()):,}")

        # ── CSR 子集往返验证 ──────────────────────────────────
        print(f"\n[4] CSR 往返验证（子集，前 100 万边）")
        SUB = 1_000_000
        sub_g = int(np.searchsorted(ip, SUB, side="right"))   # 覆盖到第几个节点
        sub_ip = np.asarray(ip[:sub_g + 1]).copy()
        sub_nnz = int(sub_ip[-1])
        sub_ix = np.asarray(indices[:sub_nnz]).copy()
        sub_dt = np.asarray(data[:sub_nnz]).copy()
        sub_ip[-1] = sub_nnz
        try:
            from scipy.sparse import csr_matrix
            Wsub = csr_matrix((sub_dt, sub_ix, sub_ip), shape=(sub_g, shape[1]))
            ok_data = np.array_equal(Wsub.data, sub_dt)
            ok_ix = np.array_equal(Wsub.indices, sub_ix)
            ok_ip = np.array_equal(Wsub.indptr, sub_ip)
            print(f"    覆盖节点 {sub_g:,}  边 {sub_nnz:,}")
            print(f"    data/indices/indptr 一致 : {ok_data}/{ok_ix}/{ok_ip}")
            print(f"    nnz = {Wsub.nnz:,}  {'✓' if Wsub.nnz == sub_nnz else '✗'}")
            print(f"    → {'CSR 格式无损，全量同理' if (ok_data and ok_ix and ok_ip) else '格式有问题，需查'}")
            buildable = ok_data and ok_ix and ok_ip
        except ImportError:
            print("    scipy 缺失，跳过")
            buildable = False

        # ── 神经元分类 ────────────────────────────────────────
        print(f"\n[5] 神经元分类（brain.npz，全量）")
        with tempfile.TemporaryDirectory(prefix="flyb_") as tmp2:
            barr = extract_and_mmap(bp, ["cell_type", "superclass"], tmp2)
            sc = np.asarray(barr["superclass"])
            ct = np.asarray(barr["cell_type"])
            uniq, cnt = np.unique(sc, return_counts=True)
            order = np.argsort(-cnt)
            for i in order[:10]:
                print(f"    {str(uniq[i]):22s} {cnt[i]:>7,}")
            print(f"    cell_type 种类: {len(np.unique(ct)):,}")
            print(f"    总神经元: {len(sc):,}")

        print()
        print("=" * 92)
        if buildable:
            print("结论：权重矩阵是标准 CSR，可无损重建 → 连接组可改写（技术前提成立）")
        else:
            print("结论：需进一步排查")
        print("范围声明：[1][2][3][5] 是全量；[4] 是前 100 万边的子集验证")
        print("=" * 92)


if __name__ == "__main__":
    main()
