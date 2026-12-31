"""诊断：① 类型名匹配方式 ② 噪声/点燃 ③ 预热后的真实速度"""
import os
import time

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")

import numpy as np  # noqa: E402
from flybrain import FlyBrain  # noqa: E402

brain = FlyBrain(device="cpu")

print("=== 元信息 ===")
print("n =", brain.n)
print("dt =", brain.dt)
print("batch =", brain.batch)
for a in ("noise_amp", "noise_hz", "gain", "tonic", "decay", "tau", "sensory_input"):
    try:
        v = getattr(brain, a)
        print(f"{a} = {v if not isinstance(v, np.ndarray) else v.shape}")
    except Exception as e:
        print(f"{a}: ERR {e}")

print("\n=== cell_type 结构 ===")
ct = brain.cell_type
print("type:", type(ct))
if isinstance(ct, np.ndarray):
    print("shape:", ct.shape, "dtype:", ct.dtype)
    uniq, cnt = np.unique(ct, return_counts=True)
    print("unique types:", len(uniq))
    order = np.argsort(-cnt)
    print("top20 by count:")
    for i in order[:20]:
        print(f"   {uniq[i]!r:<28} {cnt[i]}")
    # 找包含 KC / ALPN / MBON 的类型名
    print("\n名字含关键词的类型:")
    for kw in ("KC", "ALPN", "MBON", "DAN", "ORN", "PN"):
        hits = [u for u in uniq if kw in str(u)]
        print(f"  {kw}: {len(hits)} 种, 例: {hits[:6]}")
else:
    print("not ndarray:", ct)

print("\n=== cells() 匹配规则测试 ===")
for q in ["KC", "Kenyon", "ALPN", "ORN_DA1", "DNa02"]:
    try:
        c = brain.cells([q])
        print(f"  cells([{q!r}]) -> {len(c)}")
    except Exception as e:
        print(f"  cells([{q!r}]) ERR {type(e).__name__}: {e}")

print("\n=== 关噪声 + 预热后测速 ===")
try:
    brain.noise_amp = 0.0
    print("noise_amp set to 0")
except Exception as e:
    print("set noise_amp ERR:", e)
try:
    brain.noise_hz = 0.0
    print("noise_hz set to 0")
except Exception as e:
    print("set noise_hz ERR:", e)

brain.reset()
t0 = time.time()
pre = [len(brain.step(inject=[])) for _ in range(30)]
print(f"warmup 30 steps: {time.time()-t0:.2f}s  fired: {pre[:5]} ... {pre[-5:]}")

brain.reset()
t0 = time.time()
n = 20
post = [len(brain.step(inject=[])) for _ in range(n)]
el = (time.time() - t0) / n * 1000
print(f"steady {n} steps: {el:.1f} ms/step  fired: {post}")
