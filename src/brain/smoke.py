"""探测 flybrain API：神经元规模、可用细胞类型、单步耗时。"""
import os
import time

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")

from flybrain import FlyBrain  # noqa: E402

print("=== 加载 ===")
t0 = time.time()
brain = FlyBrain(device="cpu")
print(f"load: {time.time() - t0:.2f}s")
print("attrs:", [a for a in dir(brain) if not a.startswith("_")])
print("dt:", brain.dt)

# 探测规模：用 cells() 能拿到的最大索引 + 1 估计
print("\n=== 细胞类型探测 ===")
probe = [
    "ORN_DA1", "ORN_DM1", "ORN_VA1", "ORN",
    "ALPN", "KC", "MBON", "DAN",
    "DNp01", "DNp15", "DNa02", "LC4", "LPLC2", "LC10a",
    "descending_neuron", "sensory",
]
found = {}
for t in probe:
    try:
        c = brain.cells([t])
        found[t] = len(c)
        print(f"  {t:<20} {len(c):>7}")
    except Exception as e:
        print(f"  {t:<20} ERR {type(e).__name__}: {e}")

print("\n=== 总神经元数推断 ===")
try:
    allc = brain.cells([t for t in found if found[t] > 0])
    print("union of found types:", len(allc), "max idx:", int(allc.max()) + 1)
except Exception as e:
    print("ERR", e)

print("\n=== 单步耗时 ===")
try:
    target = brain.cells(["LC4"], side="L")
    print("LC4 L:", len(target))
    brain.reset()
    n = 10
    t0 = time.time()
    fired_counts = []
    for _ in range(n):
        f = brain.step(inject=[(target, 0.8)])
        fired_counts.append(len(f))
    dt = (time.time() - t0) / n * 1000
    print(f"per step: {dt:.1f} ms   fired/step: {fired_counts}")
except Exception as e:
    print("ERR", type(e).__name__, e)

print("\n=== 静息自发活动 ===")
try:
    brain.reset()
    fired = []
    for _ in range(30):
        f = brain.step(inject=[])
        fired.append(len(f))
    print("no-input fired/step:", fired)
    print("mean:", sum(fired) / len(fired))
except Exception as e:
    print("ERR", type(e).__name__, e)
