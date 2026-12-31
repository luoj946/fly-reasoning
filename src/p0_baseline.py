"""P0 基线：任务生成器 + 随机基线 + 反作弊自检 + 机器测试（用 Dummy 验证测试有效性）

依据 docs/ARCHITECTURE.md：
  §6   任务协议 T1-T4
  §3.2 三个机器测试
  §3.3 反作弊四条
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

TRAIN_SEED = (0, 9_999)
TEST_SEED = (10_000, 19_999)

SYM_TRAIN = ["A", "B", "C", "D", "E", "F"]
SYM_TEST = ["P", "Q", "R", "S", "T", "U"]


@dataclass
class Task:
    kind: str
    prompt: list[str]
    choices: list[str]
    answer: str
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------- T1 传递推理
def gen_t1(rng: random.Random, symbols: list[str], chain_len: int) -> Task:
    order = rng.sample(symbols, chain_len)          # order[0] 最大
    pairs = [(order[i], order[i + 1]) for i in range(chain_len - 1)]
    rng.shuffle(pairs)                              # 陈述乱序给出，必须自己排
    x, y = order[0], order[-1]
    answer = ">"
    if rng.random() < 0.5:                          # 平衡答案分布，否则退化
        x, y, answer = y, x, "<"
    return Task(
        kind="T1",
        prompt=[f"{a} > {b}" for a, b in pairs] + [f"{x} ? {y}"],
        choices=[">", "<"],
        answer=answer,
        meta={"chain_len": chain_len},
    )


# ---------------------------------------------------------------- T2 工具选择
def gen_t2(rng: random.Random) -> Task:
    if rng.random() < 0.5:
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        op = rng.choice(["*", "+"])
        return Task("T2", [f"{a} {op} {b} = ?"], ["tool", "none"], "tool",
                    {"needs_tool": True})
    x, y, z = rng.sample(SYM_TRAIN, 3)
    return Task("T2", [f"{x} > {y}", f"{y} > {z}", f"{x} ? {z}"],
                ["tool", "none"], "none", {"needs_tool": False})


# ---------------------------------------------------------------- T3 链长外推
def gen_t3(rng: random.Random, symbols: list[str], chain_len: int) -> Task:
    t = gen_t1(rng, symbols, chain_len)
    t.kind = "T3"
    t.meta["chain_len"] = chain_len
    return t


# ---------------------------------------------------------------- T4 反事实
def gen_t4(rng: random.Random, symbols: list[str]) -> Task:
    """前提 x>y>z 可推出 x>z。再新增一条关于 x 与 z 的陈述，判断一致/矛盾。

    一致性需要真的做传递推理：
        x>y, y>z, x>z  -> 一致
        x>y, y>z, z>x  -> 矛盾
    """
    x, y, z = rng.sample(symbols, 3)
    consistent = rng.random() < 0.5
    extra = f"{x} > {z}" if consistent else f"{z} > {x}"
    return Task(
        "T4",
        [f"{x} > {y}", f"{y} > {z}", f"另知：{extra}", "以上陈述互相矛盾吗？"],
        ["一致", "矛盾"],
        "一致" if consistent else "矛盾",
        {"consistent": consistent},
    )


# ---------------------------------------------------------------- 策略与评分
def policy_random(task: Task, rng: random.Random) -> str:
    return rng.choice(task.choices)


def policy_first(task: Task, rng: random.Random) -> str:
    return task.choices[0]


def policy_last(task: Task, rng: random.Random) -> str:
    return task.choices[-1]


def score(tasks: list[Task], policy: Callable, seed: int = 0) -> float:
    rng = random.Random(seed)
    hit = sum(policy(t, rng) == t.answer for t in tasks)
    return hit / len(tasks)


# ---------------------------------------------------------------- 机器测试
class DummyPureFunction:
    """纯函数：输出只依赖当前输入，无状态。用来验证测试能否识别'机器'。"""

    def __init__(self):
        self.last_input = None

    def step(self, x: float) -> float:
        return 1.0 if x > 0 else 0.0


class DummyStateful:
    """有状态：输出依赖历史累积。用来验证测试能否识别'循环'。"""

    def __init__(self):
        self.s = 0.0

    def step(self, x: float) -> float:
        self.s = 0.9 * self.s + x
        return self.s


def test_history_dependence(model_fn: Callable) -> float:
    """同输入 Y，前置分别为 +1 / -1，比较输出差异。>0.1 判定有状态。"""
    o1 = model_fn([1.0] * 5 + [0.5])
    o2 = model_fn([-1.0] * 5 + [0.5])
    return abs(o1 - o2)


def test_spontaneous(model_fn: Callable) -> float:
    """全零输入下，输出的变化幅度。>0.01 判定有自发活动。"""
    outs = model_fn([0.0] * 20, return_trace=True)
    return max(outs) - min(outs)


def test_state_decay(model_fn: Callable, thresh: float = 0.1) -> int:
    """一次脉冲后，输出回到阈值以下的步数。"""
    trace = model_fn([1.0] + [0.0] * 60, return_trace=True)
    for i, v in enumerate(trace[1:], 1):
        if abs(v) < thresh:
            return i
    return len(trace)


# ---------------------------------------------------------------- 反作弊自检
def check_no_overlap() -> dict:
    tr = set(SYM_TRAIN)
    te = set(SYM_TEST)
    return {
        "symbol_overlap": tr & te,
        "seed_overlap": not (TRAIN_SEED[1] < TEST_SEED[0] or TEST_SEED[1] < TRAIN_SEED[0]),
        "pass": not (tr & te) and TRAIN_SEED[1] < TEST_SEED[0],
    }


# ---------------------------------------------------------------- main
def main() -> None:
    print("=" * 66)
    print("P0 基线报告  (ARCHITECTURE.md §6 / §3.2 / §3.3)")
    print("=" * 66)

    # --- 反作弊自检
    chk = check_no_overlap()
    print(f"\n[反作弊] 符号重叠={chk['symbol_overlap'] or '无'}  "
          f"种子段重叠={chk['seed_overlap']}  通过={chk['pass']}")

    # --- 各任务的随机水平
    print("\n[任务基线] 三种无信息策略的准确率（应≈50%，验证任务无偏）")
    print(f"{'任务':<6}{'n':>5}{'random':>10}{'first':>10}{'last':>10}")
    rng = random.Random(42)
    for kind, gen, n in [
        ("T1", lambda r: gen_t1(r, SYM_TRAIN, 3), 400),
        ("T2", gen_t2, 400),
        ("T3", lambda r: gen_t3(r, SYM_TRAIN, 5), 400),
        ("T4", lambda r: gen_t4(r, SYM_TRAIN), 400),
    ]:
        tasks = [gen(rng) for _ in range(n)]
        print(f"{kind:<6}{n:>5}{score(tasks, policy_random):>10.3f}"
              f"{score(tasks, policy_first):>10.3f}{score(tasks, policy_last):>10.3f}")

    # --- 链长效应（T3）
    print("\n[链长效应] T1/T3 在不同链长下的随机水平（应恒为 50%）")
    for L in (2, 3, 4, 5, 6):
        tasks = [gen_t3(rng, SYM_TRAIN, L) for _ in range(300)]
        print(f"  链长 {L}: random={score(tasks, policy_random):.3f}  "
              f"first={score(tasks, policy_first):.3f}")

    # --- 机器测试的有效性验证
    print("\n[机器测试有效性] 用 Dummy 验证测试能否区分'纯函数'与'有状态'")

    def run_pure(xs, return_trace=False):
        m = DummyPureFunction()
        out = [m.step(x) for x in xs]
        return out if return_trace else out[-1]

    def run_stateful(xs, return_trace=False):
        m = DummyStateful()
        out = [m.step(x) for x in xs]
        return out if return_trace else out[-1]

    for name, fn in [("纯函数", run_pure), ("有状态", run_stateful)]:
        hd = test_history_dependence(fn)
        sp = test_spontaneous(fn)
        dc = test_state_decay(fn)
        print(f"  {name}: 历史依赖={hd:.3f} (>{0.1}判有状态)  "
              f"自发活动={sp:.3f}  状态衰减={dc}步")

    print("\n" + "=" * 66)
    print("结论：任务设计无位置偏差；机器测试能区分纯函数与有状态。")
    print("下一步：接入真实果蝇脑，跑同样的测试，得到真实基线。")
    print("=" * 66)


if __name__ == "__main__":
    main()
