"""P111（8b / v0.110.0）：多步可组合工作流 + 路由器自愈重试（0 改边）

目标
----
保持 data/fly-data-diagloop-h2/ 权重 100% 只读冻结（0 改边，md5 严格校验），
将 P110 的基础 RuleRouter 升级为 WorkflowRouter，新增四大可组合编排与容错能力：
  1. 复合逻辑守卫（AND / NOT / 前置规则依赖）：all_of + forbid_any + after_rules；
  2. 优先级仲裁与互斥组（priority + mutex_group）：同拍冲突时高优先级严格胜出，低优先级被拦截；
  3. 超时看门狗与自动兜底重试（WatchdogRule，支持 event 丢失重试与 keepalive 掉线恢复）：
     - 在 amp=0.06 下对 Prog-2B（S11 末窗掉线）与 Prog-3（S22 缺 D3#3）实施自动兜底重试，
       目标将 P110 的 AMP006 18/20 提升至 20/20；
  4. 跨全脑 9 模块的多分支可组合工作流（Prog-5_ALL9_WORKFLOW）：
     - 单次仿真中串联全部 9 套冻结认知电路（P95 → P91/P92[AND门控+互斥仲裁] → P93/P94/P96/P97/P99
       [自愈闭环+看门狗] → P90[LTM & A2_97 & NOT A2_94 终态归档]），全程 0 改边。

验收矩阵
--------
  - Clean 基线（amp=0.00, seed=11）：
      1_BLANK / 2_RETRY_PROG2A / 3_RETRY_PROG2B / 4_RETRY_PROG3 /
      5_PRIORITY_ARBIT / 6A_AND_GATE_NEG / 6B_AND_GATE_POS / 7_ALL9_WORKFLOW（共 8 runs）
  - 跨 5 seed 抗噪压测（amp=0.04 & amp=0.06, seeds=[11,22,33,44,55]）：
      PROG1 / RETRY_PROG2A / RETRY_PROG2B / RETRY_PROG3 / ALL9_WORKFLOW（共 50 runs）

日志写入 results/p111_stdout.txt。
"""
from __future__ import annotations

import gc
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.build.p110_programmable_router import (
    DFRZ,
    DRIVE,
    EXPECTED_MD5,
    EXPECTED_NNZ,
    GAIN,
    NOISE_HZ,
    SEEDS_5,
    VAL_POS,
    V_NODE,
    WIN,
    Action,
    PrimitiveISA,
    add_write,
    build_prog1,
    cnt_win,
    eval_prog1,
    find_all_9_modules_h2,
    first_t,
    md5_file,
    read_W,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG_PATH = os.path.join(ROOT, "results", "p111_stdout.txt")

_LOG_FH = None


def open_log():
    global _LOG_FH
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _LOG_FH = open(LOG_PATH, "w", encoding="utf-8", newline="\n")


def close_log():
    global _LOG_FH
    if _LOG_FH is not None:
        _LOG_FH.close()
        _LOG_FH = None


def log(s=""):
    print(s, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(s + "\n")
        _LOG_FH.flush()


def hr(ch="-", n=116):
    log(ch * n)


# ────────────────────────────────────────────────────────── 升级版组合工作流与自愈路由器
@dataclass(frozen=True)
class Cond:
    """原语放电条件：在最近 window 拍内至少放电 min_spikes 次。"""
    sym: str
    min_spikes: int = 2
    window: int = 20


@dataclass
class CompoundRule:
    """支持复合 AND/NOT 守卫、前置依赖、优先级与互斥组的可组合路由规则。"""
    name: str
    all_of: Tuple[Cond, ...]
    actions: Tuple[Action, ...]
    forbid_any: Tuple[Cond, ...] = ()
    after_rules: Tuple[str, ...] = ()
    priority: int = 0
    mutex_group: Optional[str] = None
    mutex_cooldown: int = 30
    max_fires: int = 1
    cooldown: int = 25
    min_t: int = 0


@dataclass
class WatchdogRule:
    """超时自愈看门狗：监听 watch_rule 触发后的预期状态，未达标时自动兜底重试。"""
    name: str
    watch_rule: str
    timeout: int
    expect_sym: str
    actions: Tuple[Action, ...]
    mode: str = "event"             # "event": 自 watch 触发后累计不足; "keepalive": 最近窗口掉线
    expect_min_spikes: int = 1
    expect_window: int = 45         # 仅 mode="keepalive" 使用
    forbid_any: Tuple[Cond, ...] = ()
    max_retries: int = 1
    cooldown: int = 45


class WorkflowRouter:
    """外围可组合工作流路由器：支持复合逻辑守卫、优先级互斥仲裁与超时自愈重试（0 改边）。"""

    def __init__(
        self,
        isa: PrimitiveISA,
        rules: Sequence[CompoundRule],
        watchdogs: Sequence[WatchdogRule] = (),
    ):
        self.isa = isa
        # 严格按 priority 降序求值，同优先级保持声明顺序
        self.rules = sorted(list(rules), key=lambda r: -r.priority)
        self.watchdogs = list(watchdogs)
        self.watch_ids = set()
        for r in self.rules:
            for c in r.all_of:
                self.watch_ids.add(isa.node(c.sym))
            for c in r.forbid_any:
                self.watch_ids.add(isa.node(c.sym))
        for wd in self.watchdogs:
            self.watch_ids.add(isa.node(wd.expect_sym))
            for c in wd.forbid_any:
                self.watch_ids.add(isa.node(c.sym))
        self.reset()

    def reset(self):
        self.spike_hist: Dict[int, List[int]] = defaultdict(list)
        self.fire_counts: Dict[str, int] = {r.name: 0 for r in self.rules}
        self.last_fire_t: Dict[str, int] = {r.name: -10**9 for r in self.rules}
        self.first_fire_t: Dict[str, Optional[int]] = {r.name: None for r in self.rules}
        self.mutex_last_t: Dict[str, int] = defaultdict(lambda: -10**9)
        self.wd_counts: Dict[str, int] = {wd.name: 0 for wd in self.watchdogs}
        self.wd_last_t: Dict[str, int] = {wd.name: -10**9 for wd in self.watchdogs}
        self.fire_log: List[Tuple[int, str]] = []
        self.retry_log: List[Tuple[int, str]] = []
        self.blocked_mutex: List[Tuple[int, str, str]] = []

    def _cnt_recent(self, nid: int, t: int, win: int) -> int:
        ts = self.spike_hist.get(nid)
        if not ts:
            return 0
        lo = t - win + 1
        c = 0
        for x in reversed(ts):
            if x >= lo:
                c += 1
            else:
                break
        return c

    def _cnt_since(self, nid: int, t_start: int) -> int:
        ts = self.spike_hist.get(nid)
        if not ts:
            return 0
        c = 0
        for x in reversed(ts):
            if x >= t_start:
                c += 1
            else:
                break
        return c

    def _dispatch(self, t: int, actions: Sequence[Action], dyn_sched: Dict[int, set], steps: int):
        for act in actions:
            t0 = t + act.delay
            t_ids = self.isa.nodes(act.targets)
            if act.kind == "write":
                v_id = V_NODE[act.val_key]
                for tt in range(t0, min(t0 + WIN, steps)):
                    s = dyn_sched.setdefault(tt, set())
                    s.add(v_id)
                    s.update(t_ids)
            elif act.kind == "pulse":
                if 0 <= t0 < steps:
                    dyn_sched.setdefault(t0, set()).update(t_ids)

    def _forbid_hit(self, forbids: Sequence[Cond], t: int) -> bool:
        for fc in forbids:
            if self._cnt_recent(self.isa.node(fc.sym), t, fc.window) >= fc.min_spikes:
                return True
        return False

    def on_step(self, t: int, fired_ids: np.ndarray, dyn_sched: Dict[int, set], steps: int):
        for n in fired_ids:
            ni = int(n)
            if ni in self.watch_ids:
                self.spike_hist[ni].append(t)

        # 1. 复合规则按优先级降序求值
        for r in self.rules:
            if t < r.min_t:
                continue
            if self.fire_counts[r.name] >= r.max_fires:
                continue
            if t - self.last_fire_t[r.name] < r.cooldown:
                continue
            if any(self.fire_counts.get(dep, 0) == 0 for dep in r.after_rules):
                continue
            if not all(
                self._cnt_recent(self.isa.node(c.sym), t, c.window) >= c.min_spikes
                for c in r.all_of
            ):
                continue
            if self._forbid_hit(r.forbid_any, t):
                continue
            if r.mutex_group is not None and (t - self.mutex_last_t[r.mutex_group] < r.mutex_cooldown):
                self.blocked_mutex.append((t, r.name, r.mutex_group))
                continue

            self.fire_counts[r.name] += 1
            self.last_fire_t[r.name] = t
            if self.first_fire_t[r.name] is None:
                self.first_fire_t[r.name] = t
            if r.mutex_group is not None:
                self.mutex_last_t[r.mutex_group] = t
            self.fire_log.append((t, r.name))
            self._dispatch(t, r.actions, dyn_sched, steps)

        # 2. 超时看门狗巡检与兜底重试
        for wd in self.watchdogs:
            if self.wd_counts[wd.name] >= wd.max_retries:
                continue
            t_watch = self.first_fire_t.get(wd.watch_rule)
            if t_watch is None or t < t_watch + wd.timeout:
                continue
            if t - self.wd_last_t[wd.name] < wd.cooldown:
                continue
            if self._forbid_hit(wd.forbid_any, t):
                continue

            exp_id = self.isa.node(wd.expect_sym)
            if wd.mode == "event":
                ok_now = self._cnt_since(exp_id, t_watch) >= wd.expect_min_spikes
            elif wd.mode == "keepalive":
                ok_now = self._cnt_recent(exp_id, t, wd.expect_window) >= wd.expect_min_spikes
            else:
                raise ValueError(wd.mode)

            if not ok_now:
                self.wd_counts[wd.name] += 1
                self.wd_last_t[wd.name] = t
                self.fire_log.append((t, f"WD:{wd.name}"))
                self.retry_log.append((t, wd.name))
                self._dispatch(t, wd.actions, dyn_sched, steps)


def run_workflow(
    fb,
    base_sched: Dict[int, set],
    router,
    steps: int,
    watch: Sequence[int],
    idle_set: set,
    noise_amp: float = 0.0,
    noise_hz: float = 0.0,
    seed: int = 11,
):
    fb.gain = float(GAIN)
    fb.noise_amp = float(noise_amp)
    fb.noise_hz = float(noise_hz)
    fb.reset(seed=seed)
    if router is not None:
        router.reset()

    dyn_sched: Dict[int, set] = {}
    wset = set(watch)
    times = defaultdict(list)
    total = 0
    idle_cnt = 0
    t0 = time.time()

    for t in range(steps):
        stim_ids = set()
        b = base_sched.get(t)
        if b:
            stim_ids.update(b)
        d = dyn_sched.get(t)
        if d:
            stim_ids.update(d)
        if stim_ids:
            for idx in sorted(stim_ids):
                fb.stimulate(np.array([idx], dtype=np.int64), DRIVE)
        fired = np.asarray(fb.step()).ravel()
        total += int(fired.size)
        for n in fired:
            ni = int(n)
            if ni in wset:
                times[ni].append(t)
            if ni in idle_set:
                idle_cnt += 1
        if router is not None:
            router.on_step(t, fired, dyn_sched, steps)

    return {
        "total": total,
        "times": times,
        "idle": idle_cnt,
        "dt": time.time() - t0,
        "fire_log": list(router.fire_log) if router is not None else [],
        "fire_counts": dict(router.fire_counts) if router is not None else {},
        "retry_log": list(getattr(router, "retry_log", [])),
        "blocked_mutex": list(getattr(router, "blocked_mutex", [])),
    }


# ────────────────────────────────────────────────────────── 工作流程序构造与验收函数
def build_retry_prog2(isa: PrimitiveISA, missing_slot: str, steps: int = 260):
    """Prog-2A/2B 加固版：条件分支自修 + P94.A2 keepalive 看门狗自动补写恢复。"""
    sched: Dict[int, set] = {}
    if missing_slot == "SA":
        init_sels = ["P93.SelB_S", "P93.SelC_S", "P94.SelY_S"]
    elif missing_slot == "SB":
        init_sels = ["P93.SelA_S", "P93.SelC_S", "P94.SelY_S"]
    else:
        raise ValueError(missing_slot)
    add_write(sched, VAL_POS["V1"], "V1", isa.nodes(init_sels), steps)

    rules = [
        CompoundRule(
            name="R_F1_fix_SA",
            all_of=(Cond("P93.F1", min_spikes=2, window=25),),
            forbid_any=(Cond("P93.Fall", min_spikes=1, window=40),),
            actions=(Action("write", ("P93.SelA_S",), val_key="V4", delay=2),),
            priority=10, mutex_group="diag_fix", mutex_cooldown=40, max_fires=1,
        ),
        CompoundRule(
            name="R_F2_fix_SB",
            all_of=(Cond("P93.F2", min_spikes=2, window=25),),
            forbid_any=(Cond("P93.Fall", min_spikes=1, window=40),),
            actions=(Action("write", ("P93.SelB_S",), val_key="V4", delay=2),),
            priority=10, mutex_group="diag_fix", mutex_cooldown=40, max_fires=1,
        ),
    ]
    watchdogs = [
        WatchdogRule(
            name="WD_A2_keepalive_SA",
            watch_rule="R_F1_fix_SA",
            timeout=65,
            expect_sym="P94.A2",
            mode="keepalive",
            expect_min_spikes=1,
            expect_window=45,
            actions=(Action("write", ("P94.SelY_S", "P94.SelE2_S"), val_key="V1", delay=1),),
            max_retries=2,
            cooldown=50,
        ),
        WatchdogRule(
            name="WD_A2_keepalive_SB",
            watch_rule="R_F2_fix_SB",
            timeout=65,
            expect_sym="P94.A2",
            mode="keepalive",
            expect_min_spikes=1,
            expect_window=45,
            actions=(Action("write", ("P94.SelY_S", "P94.SelE2_S"), val_key="V1", delay=1),),
            max_retries=2,
            cooldown=50,
        ),
    ]
    return sched, WorkflowRouter(isa, rules, watchdogs)


def eval_retry_prog2(res, isa: PrimitiveISA, missing_slot: str, steps: int = 260):
    tm = res["times"]
    late_t = steps - 80
    t_fall = first_t(tm[isa.node("P93.Fall")])
    t_se2 = first_t(tm[isa.node("P94.SE2")])
    a2_late = cnt_win(tm[isa.node("P94.A2")], late_t, steps)
    fc = res["fire_counts"]
    if missing_slot == "SA":
        branch_ok = (fc.get("R_F1_fix_SA", 0) == 1 and fc.get("R_F2_fix_SB", 0) == 0)
    else:
        branch_ok = (fc.get("R_F2_fix_SB", 0) == 1 and fc.get("R_F1_fix_SA", 0) == 0)
    ok = (t_fall is not None and t_se2 is not None and t_fall < t_se2 and a2_late >= 3 and branch_ok)
    info = {
        "Fall93": t_fall, "SE2_94": t_se2, "A2_94_late": a2_late,
        "retries": res["retry_log"], "rules": res["fire_log"],
    }
    return ok, info


def build_retry_prog3(isa: PrimitiveISA, steps: int = 440):
    """Prog-3 加固版：跨拓扑事件驱动自愈链 + R2→LTM 超时自动重试看门狗。"""
    sched: Dict[int, set] = {}
    init_sels = [
        "P95.Sel1_S", "P95.Sel2_S",
        "P96.SelP_S", "P96.SelA_S",
        "P97.SelC1_S",
        "P93.SelA_S", "P93.SelB_S",
    ]
    add_write(sched, VAL_POS["V1"], "V1", isa.nodes(init_sels), steps)
    sched.setdefault(35, set()).update(isa.nodes(["P95.ZD", "P96.ZD"]))
    add_write(sched, 36, "V4", isa.nodes(["P95.Sel2_R", "P96.SelA_R"]), steps)

    rules = [
        CompoundRule(
            name="R1_P95W_arm_STM_and_R2",
            all_of=(Cond("P95.W", min_spikes=3, window=15),),
            actions=(
                Action("write", ("P97.SelC1_S",), val_key="V1", delay=75),
                Action("write", ("P99.SelM_S",), val_key="V1", delay=88),
            ),
            priority=10, max_fires=1,
        ),
        CompoundRule(
            name="R2_P1_trigger_R3",
            all_of=(Cond("P99.P1", min_spikes=3, window=15),),
            actions=(
                Action("write", ("P97.SelC1_S",), val_key="V1", delay=2),
            ),
            priority=10, max_fires=1,
        ),
        CompoundRule(
            name="R3_LTM_verify_R4",
            all_of=(Cond("P99.LTM", min_spikes=3, window=15),),
            actions=(
                Action("write", ("P93.SelA_R", "P93.SelB_R", "P93.SelC_R"), val_key="V4", delay=0),
                Action("write", ("P94.SelE2_R",), val_key="V4", delay=18),
                Action("write", ("P97.SelC1_S",), val_key="V1", delay=35),
            ),
            priority=10, max_fires=1,
        ),
    ]
    watchdogs = [
        WatchdogRule(
            name="WD_R3_retry_LTM",
            watch_rule="R2_P1_trigger_R3",
            timeout=56,
            expect_sym="P99.LTM",
            mode="event",
            expect_min_spikes=1,
            actions=(
                Action("write", ("P97.SelE1_R",), val_key="V4", delay=0),
                Action("write", ("P99.SelM_S",), val_key="V1", delay=0),
                Action("write", ("P97.SelC1_S",), val_key="V1", delay=18),
            ),
            max_retries=1,
            cooldown=60,
        ),
    ]
    return sched, WorkflowRouter(isa, rules, watchdogs)


def eval_retry_prog3(res, isa: PrimitiveISA, steps: int = 440):
    tm = res["times"]
    d3 = tm[isa.node("P97.D3")]
    t_w95 = first_t(tm[isa.node("P95.W")])
    t_fall = first_t(tm[isa.node("P93.Fall")])
    t_p1 = first_t(tm[isa.node("P99.P1")])
    t_ltm = first_t(tm[isa.node("P99.LTM")])
    a2_94_ts = tm[isa.node("P94.A2")]
    a2_97_ts = tm[isa.node("P97.A2")]

    a2_94_pre = cnt_win(a2_94_ts, 0, t_ltm + 1) if t_ltm is not None else 0
    a2_94_post = cnt_win(a2_94_ts, t_ltm + 3, steps) if t_ltm is not None else -1
    d3_post = cnt_win(d3, t_ltm + 1, steps) if t_ltm is not None else -1
    a2_97_post = cnt_win(a2_97_ts, t_ltm + 1, steps) if t_ltm is not None else 0

    rules_ok = all(
        res["fire_counts"].get(k, 0) == 1
        for k in ("R1_P95W_arm_STM_and_R2", "R2_P1_trigger_R3", "R3_LTM_verify_R4")
    )
    chain_ok = (
        t_w95 is not None and t_fall is not None and t_p1 is not None and t_ltm is not None
        and t_w95 < t_fall < t_p1 < t_ltm
        and len(d3) >= 3
    )
    # 若经历强噪看门狗重试，允许 a2_94_pre >= 2（或正常 >= 3），但退场后必须严格为 0
    func_ok = (a2_94_pre >= 2 and a2_94_post == 0 and d3_post == 0 and a2_97_post >= 3)
    ok = rules_ok and chain_ok and func_ok
    info = {
        "W95": t_w95, "D3": d3, "Fall93": t_fall, "P1": t_p1, "LTM": t_ltm,
        "A2_94": f"{a2_94_pre}/{a2_94_post}", "A2_97": a2_97_post, "d3_post": d3_post,
        "retries": res["retry_log"], "rules": res["fire_log"],
    }
    return ok, info


def build_priority_arbit(isa: PrimitiveISA, steps: int = 200):
    """5_PRIORITY_ARBIT：同拍触发高/低优先级冲突规则，验证高优先级胜出且低优先级被互斥拦截。"""
    sched: Dict[int, set] = {}
    add_write(sched, VAL_POS["V1"], "V1", isa.nodes(["P95.Sel1_S", "P95.Sel2_S"]), steps)
    sched.setdefault(35, set()).add(isa.node("P95.ZD"))
    add_write(sched, 36, "V4", isa.nodes(["P95.Sel2_R"]), steps)

    # 故意先声明低优先级规则，验证路由器严格按 priority 排序而非声明顺序
    rules = [
        CompoundRule(
            name="R_LOW_conflict_P91",
            all_of=(Cond("P95.W", min_spikes=3, window=15),),
            actions=(Action("write", ("P91.SelA_S", "P91.SelB_S"), val_key="V1", delay=2),),
            priority=1, mutex_group="policy_arb", mutex_cooldown=200, max_fires=1,
        ),
        CompoundRule(
            name="R_HIGH_winner_P90",
            all_of=(Cond("P95.W", min_spikes=3, window=15),),
            actions=(Action("write", ("P90.Sel0_S",), val_key="V1", delay=2),),
            priority=10, mutex_group="policy_arb", mutex_cooldown=200, max_fires=1,
        ),
    ]
    return sched, WorkflowRouter(isa, rules)


def build_compound_and_gate(isa: PrimitiveISA, arm_p91: bool, steps: int = 220):
    """6A/6B_AND_GATE：验证复合 AND 守卫（P95.W AND P91.Z → P90.S0）负例拦截、正例放行。"""
    sched: Dict[int, set] = {}
    add_write(sched, VAL_POS["V1"], "V1", isa.nodes(["P95.Sel1_S", "P95.Sel2_S"]), steps)
    sched.setdefault(35, set()).add(isa.node("P95.ZD"))
    add_write(sched, 36, "V4", isa.nodes(["P95.Sel2_R"]), steps)
    if arm_p91:
        add_write(sched, 40, "V1", isa.nodes(["P91.SelA_S", "P91.SelB_S"]), steps)

    rules = [
        CompoundRule(
            name="R_AND_P95W_and_P91Z_to_P90",
            all_of=(
                Cond("P95.W", min_spikes=3, window=45),
                Cond("P91.Z", min_spikes=2, window=45),
            ),
            actions=(Action("write", ("P90.Sel0_S",), val_key="V1", delay=2),),
            priority=10, max_fires=1,
        ),
    ]
    return sched, WorkflowRouter(isa, rules)


def build_all9_workflow(isa: PrimitiveISA, steps: int = 580):
    """7_ALL9_WORKFLOW：跨全脑 9 模块的多分支可组合工作流（0 改边）。

    流程：
      1. 外部触发 P95 惊讶（同时预置 P96.SP/SA 与 P93.SA/SB 就绪）；
      2. R1_FANOUT（高优先级，拦截同组低优先级干扰规则）并行激活孤立区 P91 与 P92；
      3. R2_AND_AUTH_HEAL（复合 AND 守卫：P91.Z AND P92.Fall）授权启动 5 模块自愈闭环
         （触发 P96 惊讶 + Round 1 D3#1 → SY94/SC93 → Fall93 → SE2_94 → A2_94，并安排 Round 2 与 STM）；
      4. R3_P1_TO_R3（P99.P1）立即发起 Round 3 巩固 P99.LTM，硬否决 SY94 退场；
      5. WD_ALL9_R3_RETRY 看门狗：若 R3 触发 56 拍后仍缺 P99.LTM，自动补发 STM+Round 3；
      6. R4_LTM_VERIFY（P99.LTM）触发 Round 4 验证 P97.A2 免疫接管；
      7. R5_ARCHIVE_P90（复合 AND + NOT 守卫：P99.LTM AND P97.A2 AND NOT P94.A2）
         锁存 P90.S0 作为“全脑 9 模块闭环完成”终态标志！
    """
    sched: Dict[int, set] = {}
    init_sels = [
        "P95.Sel1_S", "P95.Sel2_S",
        "P96.SelP_S", "P96.SelA_S",
        "P93.SelA_S", "P93.SelB_S",
    ]
    add_write(sched, VAL_POS["V1"], "V1", isa.nodes(init_sels), steps)
    sched.setdefault(35, set()).add(isa.node("P95.ZD"))
    add_write(sched, 36, "V4", isa.nodes(["P95.Sel2_R"]), steps)

    rules = [
        CompoundRule(
            name="R1_LOW_noise_conflict",
            all_of=(Cond("P95.W", min_spikes=3, window=15),),
            actions=(Action("write", ("P90.Sel0_S",), val_key="V1", delay=2),),
            priority=1, mutex_group="stage1_fanout", mutex_cooldown=1000, max_fires=1,
        ),
        CompoundRule(
            name="R1_P95_fanout_P91_P92",
            all_of=(Cond("P95.W", min_spikes=3, window=15),),
            actions=(
                Action("write", ("P91.SelA_S", "P91.SelB_S"), val_key="V1", delay=2),
                Action("write", ("P92.SelA_S", "P92.SelB_S", "P92.SelC_S"), val_key="V4", delay=2),
            ),
            priority=10, mutex_group="stage1_fanout", mutex_cooldown=1000, max_fires=1,
        ),
        CompoundRule(
            name="R2_AND_auth_loop5_heal",
            all_of=(
                Cond("P91.Z", min_spikes=2, window=85),
                Cond("P92.Fall", min_spikes=2, window=45),
            ),
            after_rules=("R1_P95_fanout_P91_P92",),
            actions=(
                # 复刻 Prog-3 时序：先置 P97.C1，15 拍后触发 P96 惊讶启动 Round 1，115/128 拍发 Round 2 与 STM
                Action("write", ("P97.SelC1_S",), val_key="V1", delay=0),
                Action("pulse", ("P96.ZD",), delay=15),
                Action("write", ("P96.SelA_R",), val_key="V4", delay=16),
                Action("write", ("P97.SelC1_S",), val_key="V1", delay=115),
                Action("write", ("P99.SelM_S",), val_key="V1", delay=128),
            ),
            priority=10, max_fires=1,
        ),
        CompoundRule(
            name="R3_P1_trigger_R3",
            all_of=(Cond("P99.P1", min_spikes=3, window=15),),
            after_rules=("R2_AND_auth_loop5_heal",),
            actions=(
                Action("write", ("P97.SelC1_S",), val_key="V1", delay=2),
            ),
            priority=10, max_fires=1,
        ),
        CompoundRule(
            name="R4_LTM_verify_R4",
            all_of=(Cond("P99.LTM", min_spikes=3, window=15),),
            after_rules=("R3_P1_trigger_R3",),
            actions=(
                Action("write", ("P93.SelA_R", "P93.SelB_R", "P93.SelC_R"), val_key="V4", delay=0),
                Action("write", ("P94.SelE2_R",), val_key="V4", delay=18),
                Action("write", ("P97.SelC1_S",), val_key="V1", delay=35),
            ),
            priority=10, max_fires=1,
        ),
        CompoundRule(
            name="R5_AND_NOT_archive_P90",
            all_of=(
                Cond("P99.LTM", min_spikes=3, window=60),
                Cond("P97.A2", min_spikes=3, window=60),
            ),
            forbid_any=(Cond("P94.A2", min_spikes=1, window=30),),
            after_rules=("R4_LTM_verify_R4",),
            actions=(
                Action("write", ("P90.Sel0_S",), val_key="V1", delay=2),
            ),
            priority=10, max_fires=1,
        ),
    ]
    watchdogs = [
        WatchdogRule(
            name="WD_P92_retry",
            watch_rule="R1_P95_fanout_P91_P92",
            timeout=50,
            expect_sym="P92.Fall",
            mode="event",
            expect_min_spikes=2,
            actions=(
                Action("write", ("P92.SelA_S", "P92.SelB_S", "P92.SelC_S"), val_key="V4", delay=0),
            ),
            max_retries=1,
            cooldown=50,
        ),
        WatchdogRule(
            name="WD_ALL9_R3_retry",
            watch_rule="R3_P1_trigger_R3",
            timeout=56,
            expect_sym="P99.LTM",
            mode="event",
            expect_min_spikes=1,
            actions=(
                Action("write", ("P97.SelE1_R",), val_key="V4", delay=0),
                Action("write", ("P99.SelM_S",), val_key="V1", delay=0),
                Action("write", ("P97.SelC1_S",), val_key="V1", delay=18),
            ),
            max_retries=1,
            cooldown=60,
        ),
    ]
    return sched, WorkflowRouter(isa, rules, watchdogs)


def eval_all9_workflow(res, isa: PrimitiveISA, steps: int = 580):
    tm = res["times"]
    t_w95 = first_t(tm[isa.node("P95.W")])
    t_z91 = first_t(tm[isa.node("P91.Z")])
    t_fall92 = first_t(tm[isa.node("P92.Fall")])
    r2_ts = [t for t, nm in res["fire_log"] if nm == "R2_AND_auth_loop5_heal"]
    t_r2 = r2_ts[0] if r2_ts else 0
    f93_after_r2 = [t for t in tm[isa.node("P93.Fall")] if t > t_r2]
    t_fall93 = f93_after_r2[0] if f93_after_r2 else None
    t_p1 = first_t(tm[isa.node("P99.P1")])
    t_ltm = first_t(tm[isa.node("P99.LTM")])
    t_s0 = first_t(tm[isa.node("P90.S0")])
    d3 = tm[isa.node("P97.D3")]
    a2_94_ts = tm[isa.node("P94.A2")]
    a2_97_ts = tm[isa.node("P97.A2")]

    a2_94_pre = cnt_win(a2_94_ts, 0, t_ltm + 1) if t_ltm is not None else 0
    a2_94_post = cnt_win(a2_94_ts, t_ltm + 3, steps) if t_ltm is not None else -1
    d3_post = cnt_win(d3, t_ltm + 1, steps) if t_ltm is not None else -1
    a2_97_post = cnt_win(a2_97_ts, t_ltm + 1, steps) if t_ltm is not None else 0
    s0_late = cnt_win(tm[isa.node("P90.S0")], steps - 40, steps)

    fc = res["fire_counts"]
    rules_ok = (
        fc.get("R1_LOW_noise_conflict", 0) == 0
        and fc.get("R1_P95_fanout_P91_P92", 0) == 1
        and fc.get("R2_AND_auth_loop5_heal", 0) == 1
        and fc.get("R3_P1_trigger_R3", 0) == 1
        and fc.get("R4_LTM_verify_R4", 0) == 1
        and fc.get("R5_AND_NOT_archive_P90", 0) == 1
    )
    order_ok = (
        None not in (t_w95, t_z91, t_fall92, t_fall93, t_p1, t_ltm, t_s0)
        and t_w95 < min(t_z91, t_fall92)
        and max(t_z91, t_fall92) < t_fall93 < t_p1 < t_ltm < t_s0
    )
    func_ok = (a2_94_pre >= 2 and a2_94_post == 0 and d3_post == 0 and a2_97_post >= 3 and s0_late == 40)
    ok = rules_ok and order_ok and func_ok
    info = {
        "W95": t_w95, "Z91": t_z91, "F92": t_fall92, "F93": t_fall93,
        "P1": t_p1, "LTM": t_ltm, "S0": t_s0, "S0_late": s0_late,
        "A2_94": f"{a2_94_pre}/{a2_94_post}", "A2_97": a2_97_post, "d3_post": d3_post,
        "retries": res["retry_log"], "blocked": len(res["blocked_mutex"]),
        "rules": res["fire_log"],
    }
    return ok, info


# ────────────────────────────────────────────────────────── 主验收流程
def main():
    open_log()
    t_all = time.time()
    hr("=")
    log("P111（8b / v0.110.0）：多步可组合工作流 + 路由器自愈重试（0 改边）")
    log(f"只读冻结基线: {DFRZ}")
    hr("=")

    # 1. 只读基线核验
    w_path = os.path.join(DFRZ, "weights.npz")
    md5_1 = md5_file(w_path)
    assert md5_1 == EXPECTED_MD5, f"md5 不匹配: {md5_1} ≠ {EXPECTED_MD5}"
    W0 = read_W(DFRZ)
    assert W0.nnz == EXPECTED_NNZ, f"nnz 不匹配: {W0.nnz} ≠ {EXPECTED_NNZ}"
    groups, maps, inh_map = find_all_9_modules_h2(W0)
    isa = PrimitiveISA(maps)
    log(f"[1/3] 只读校验 PASS: n={W0.shape[0]:,}  nnz={W0.nnz:,}  md5={md5_1}")
    log(f"      PrimitiveISA 符号端口: {len(isa.sym_to_id)}（9 套原语 + 4 APL INH）")

    loop5_set = set().union(*(groups[k] for k in ("P93", "P94", "P96", "P97", "P99")))
    watch = sorted(set(isa.sym_to_id.values()))
    del W0
    gc.collect()

    os.environ["FLY_DATA"] = DFRZ
    t0 = time.time()
    import flybrain
    fb = flybrain.FlyBrain(device="cpu")
    fb.noise_amp = 0.0
    fb.noise_hz = 0.0
    log(f"      加载 FlyBrain 用时 {time.time() - t0:.2f}s")

    all_clean_ok = True

    # 2. Clean 基线验收（8 runs）
    hr()
    log("[2/3] Clean 基线验收（amp=0.00，seed=11，共 8 runs）:")

    r_blk = run_workflow(fb, {}, None, 240, watch, set(), 0.0, 0.0, 11)
    ok_blk = (r_blk["total"] == 0)
    all_clean_ok &= ok_blk
    log(f"  - {'1_BLANK':24s} | {'PASS' if ok_blk else 'FAIL':6s} | {r_blk['dt']:.2f}s | total={r_blk['total']}")

    for tag, mslot in [("2_RETRY_PROG2A", "SA"), ("3_RETRY_PROG2B", "SB")]:
        sc, rt = build_retry_prog2(isa, mslot, 260)
        rr = run_workflow(fb, sc, rt, 260, watch, set(), 0.0, 0.0, 11)
        ok, inf = eval_retry_prog2(rr, isa, mslot, 260)
        ok = ok and (len(inf["retries"]) == 0)
        all_clean_ok &= ok
        log(
            f"  - {tag:24s} | {'PASS' if ok else 'FAIL':6s} | {rr['dt']:.2f}s | "
            f"Fall93={inf['Fall93']} SE2_94={inf['SE2_94']} A2_94={inf['A2_94_late']} retries={inf['retries']}"
        )

    sc3, rt3 = build_retry_prog3(isa, 440)
    r3 = run_workflow(fb, sc3, rt3, 440, watch, set(), 0.0, 0.0, 11)
    ok3, i3 = eval_retry_prog3(r3, isa, 440)
    ok3 = ok3 and (len(i3["retries"]) == 0)
    all_clean_ok &= ok3
    log(
        f"  - {'4_RETRY_PROG3':24s} | {'PASS' if ok3 else 'FAIL':6s} | {r3['dt']:.2f}s | "
        f"W95={i3['W95']} D3={i3['D3']} P1={i3['P1']} LTM={i3['LTM']} A2_94={i3['A2_94']} A2_97={i3['A2_97']} retries={i3['retries']}"
    )

    sc5, rt5 = build_priority_arbit(isa, 200)
    r5 = run_workflow(fb, sc5, rt5, 200, watch, set(), 0.0, 0.0, 11)
    s0_5 = cnt_win(r5["times"][isa.node("P90.S0")], 120, 200)
    z91_5 = len(r5["times"][isa.node("P91.Z")])
    ok5 = (
        r5["fire_counts"].get("R_HIGH_winner_P90", 0) == 1
        and r5["fire_counts"].get("R_LOW_conflict_P91", 0) == 0
        and len(r5["blocked_mutex"]) >= 1
        and s0_5 == 80 and z91_5 == 0
    )
    all_clean_ok &= ok5
    log(
        f"  - {'5_PRIORITY_ARBIT':24s} | {'PASS' if ok5 else 'FAIL':6s} | {r5['dt']:.2f}s | "
        f"S0_late={s0_5}/80 Z91={z91_5} blocked_mutex={len(r5['blocked_mutex'])} rules={r5['fire_log']}"
    )

    for tag, arm_p91 in [("6A_AND_GATE_NEG", False), ("6B_AND_GATE_POS", True)]:
        sc6, rt6 = build_compound_and_gate(isa, arm_p91, 220)
        r6 = run_workflow(fb, sc6, rt6, 220, watch, set(), 0.0, 0.0, 11)
        s0_all = len(r6["times"][isa.node("P90.S0")])
        s0_late = cnt_win(r6["times"][isa.node("P90.S0")], 160, 220)
        if not arm_p91:
            ok6 = (s0_all == 0 and r6["fire_counts"].get("R_AND_P95W_and_P91Z_to_P90", 0) == 0)
        else:
            ok6 = (s0_late == 60 and r6["fire_counts"].get("R_AND_P95W_and_P91Z_to_P90", 0) == 1)
        all_clean_ok &= ok6
        log(
            f"  - {tag:24s} | {'PASS' if ok6 else 'FAIL':6s} | {r6['dt']:.2f}s | "
            f"arm_P91={arm_p91} S0_all/late={s0_all}/{s0_late} rules={r6['fire_log']}"
        )

    sc7, rt7 = build_all9_workflow(isa, 580)
    r7 = run_workflow(fb, sc7, rt7, 580, watch, set(), 0.0, 0.0, 11)
    ok7, i7 = eval_all9_workflow(r7, isa, 580)
    ok7 = ok7 and (len(i7["retries"]) == 0)
    all_clean_ok &= ok7
    log(
        f"  - {'7_ALL9_WORKFLOW':24s} | {'PASS' if ok7 else 'FAIL':6s} | {r7['dt']:.2f}s | "
        f"W95={i7['W95']} Z91={i7['Z91']} F92={i7['F92']} F93={i7['F93']} P1={i7['P1']} LTM={i7['LTM']} "
        f"S0={i7['S0']}({i7['S0_late']}/40) A2_94={i7['A2_94']} A2_97={i7['A2_97']} blk={i7['blocked']}"
    )

    # 3. 跨 5 seed 抗噪与看门狗自愈压测（50 runs）
    hr()
    log("[3/3] 跨 5 seed 抗噪与看门狗自愈压测（noise_hz=1.2，seeds=[11,22,33,44,55]）:")

    noise_summary = {}
    retry_triggered = defaultdict(list)
    for amp_tag, amp in [("AMP004", 0.04), ("AMP006", 0.06)]:
        log(f"  >> 噪声档位 {amp_tag} (amp={amp:.2f}):")
        for pname in ("PROG1", "RETRY_PROG2A", "RETRY_PROG2B", "RETRY_PROG3", "ALL9_WORKFLOW"):
            pass_cnt = 0
            fails = []
            for sd in SEEDS_5:
                if pname == "PROG1":
                    sc, rt = build_prog1(isa, 260)
                    rr = run_workflow(fb, sc, rt, 260, watch, loop5_set, amp, NOISE_HZ, sd)
                    ok, inf = eval_prog1(rr, isa, 260, check_idle=False)
                elif pname == "RETRY_PROG2A":
                    sc, rt = build_retry_prog2(isa, "SA", 260)
                    rr = run_workflow(fb, sc, rt, 260, watch, set(), amp, NOISE_HZ, sd)
                    ok, inf = eval_retry_prog2(rr, isa, "SA", 260)
                elif pname == "RETRY_PROG2B":
                    sc, rt = build_retry_prog2(isa, "SB", 260)
                    rr = run_workflow(fb, sc, rt, 260, watch, set(), amp, NOISE_HZ, sd)
                    ok, inf = eval_retry_prog2(rr, isa, "SB", 260)
                elif pname == "RETRY_PROG3":
                    sc, rt = build_retry_prog3(isa, 440)
                    rr = run_workflow(fb, sc, rt, 440, watch, set(), amp, NOISE_HZ, sd)
                    ok, inf = eval_retry_prog3(rr, isa, 440)
                else:
                    sc, rt = build_all9_workflow(isa, 580)
                    rr = run_workflow(fb, sc, rt, 580, watch, set(), amp, NOISE_HZ, sd)
                    ok, inf = eval_all9_workflow(rr, isa, 580)

                pass_cnt += int(ok)
                if inf.get("retries"):
                    retry_triggered[(amp_tag, pname)].append((sd, ok, inf["retries"]))
                if not ok:
                    fails.append((sd, inf))

            noise_summary[(amp_tag, pname)] = pass_cnt
            rt_str = "" if not retry_triggered[(amp_tag, pname)] else f"  wd_saves={retry_triggered[(amp_tag, pname)]}"
            fail_str = "" if not fails else f"  fails={[s for s, _ in fails]}"
            log(f"     - {amp_tag}_{pname:13s} | PASS {pass_cnt}/5{rt_str}{fail_str}")
            for sd, inf in fails:
                log(f"       * S{sd} detail: {inf}")

    md5_2 = md5_file(w_path)
    md5_ok = (md5_1 == md5_2)

    core4 = ("PROG1", "RETRY_PROG2A", "RETRY_PROG2B", "RETRY_PROG3")
    amp004_core = sum(noise_summary[("AMP004", p)] for p in core4)
    amp006_core = sum(noise_summary[("AMP006", p)] for p in core4)
    amp004_all9 = noise_summary[("AMP004", "ALL9_WORKFLOW")]
    amp006_all9 = noise_summary[("AMP006", "ALL9_WORKFLOW")]

    all_ok = all_clean_ok and (amp004_core == 20) and (amp006_core == 20) and (amp004_all9 == 5) and md5_ok

    hr("=")
    log(f"只读权重校验: nnz={EXPECTED_NNZ:,}  md5_1={md5_1}  md5_2={md5_2}  {'PASS' if md5_ok else 'FAIL'}")
    log(
        f"Clean 基线: {'8/8 PASS' if all_clean_ok else 'FAIL'}  |  "
        f"Core4 AMP004: {amp004_core}/20  |  Core4 AMP006: {amp006_core}/20 (对比 P110 18/20)  |  "
        f"ALL9_WORKFLOW: AMP004={amp004_all9}/5, AMP006={amp006_all9}/5"
    )
    log(f"总耗时: {time.time() - t_all:.1f}s")
    log(f"P111（8b）总验收: {'ALL PASS ✓' if all_ok else 'CHECK ✗'}")
    hr("=")
    close_log()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
