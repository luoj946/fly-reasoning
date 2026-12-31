"""端到端认知任务闭环环境桥接器（P114 / 8e / v0.113.0，0 改边）。

严格遵循「笨感官 + 笨执行器（Dumb Sensor / Dumb Actuator）」原则：
- Encoder 仅将外部子系统状态 (A, B, C) 与修复回执机械编码为冻结大脑物理槽位的写/擦刺激；
  不替大脑判断哪个子系统故障，也不替大脑选择动作。
- 冻结大脑（P92 诊断 / P95 惊讶预测误差 / P93 常规运动缓冲 / P91 升级运动核 / P90 提交核）
  与声明式 WorkflowRouter 负责全部感知表征、故障推理、异常升级与动作仲裁。
- Decoder 仅监听物理运动端口的脉冲放电，机械解码为外部动作并回清运动缓冲槽，驱动外部环境演化。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.runtime.primitive_router import PrimitiveISA, add_write


# ────────────────────────────────────────────────────────── 环境规格数据结构
@dataclass(frozen=True)
class EnvPerturbation:
    """运行中突发外部扰动规格。"""
    subsystem: str                  # "A" | "B" | "C"
    new_value: int                  # 0 (突发故障) | 1 (外部恢复)
    trigger: str = "after_action"   # "time" | "after_action"
    at_t: int = 0                   # trigger == "time" 时生效
    after_action: str = ""          # trigger == "after_action" 时生效，如 "ACT_REPAIR_A"
    delay: int = 16                 # 动作触发后延迟多少拍生效

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subsystem": self.subsystem,
            "new_value": int(self.new_value),
            "trigger": self.trigger,
            "at_t": int(self.at_t),
            "after_action": self.after_action,
            "delay": int(self.delay),
        }


@dataclass(frozen=True)
class WorkOrder:
    """单个闭环诊断与修复工单。"""
    order_id: str
    init_state: Tuple[Tuple[str, int], ...]
    stubborn: Tuple[str, ...] = ()
    perturbations: Tuple[EnvPerturbation, ...] = ()
    prerequisites: Tuple[Tuple[str, str], ...] = ()

    def state_dict(self) -> Dict[str, int]:
        return {k: int(v) for k, v in self.init_state}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "order_id": self.order_id,
            "init_state": self.state_dict(),
            "stubborn": list(self.stubborn),
            "perturbations": [p.to_dict() for p in self.perturbations],
            "prerequisites": [list(p) for p in self.prerequisites],
        }


# ────────────────────────────────────────────────────────── 外部符号状态机环境
class SubSystemPlantEnv:
    """三子系统 (A, B, C) 隐蔽故障诊断与自主修复环境（支持多工单连续流）。"""

    SUBSYSTEMS = ("A", "B", "C")

    def __init__(self, orders: Sequence[WorkOrder]):
        if not orders:
            raise ValueError("WorkOrder 列表不能为空")
        self.orders: List[WorkOrder] = list(orders)
        self.reset()

    def reset(self) -> None:
        self.order_idx: int = 0
        self.state: Dict[str, int] = {}
        self.stubborn_remaining: Set[str] = set()
        self.pending_hard_reset: Optional[str] = None
        self.pending_perturbations: List[Dict[str, Any]] = []
        self.order_results: List[Dict[str, Any]] = []
        self.action_history: List[Dict[str, Any]] = []
        self.all_done: bool = False
        self._load_order(0, t_start=0)

    def _load_order(self, idx: int, t_start: int) -> None:
        od = self.orders[idx]
        self.order_idx = idx
        self.state = od.state_dict()
        for k in self.SUBSYSTEMS:
            self.state.setdefault(k, 1)
        self.stubborn_remaining = set(od.stubborn)
        self.pending_hard_reset = None
        self.pending_perturbations = [
            {
                "spec": p,
                "fired": False,
                "scheduled_t": (p.at_t if p.trigger == "time" else None),
            }
            for p in od.perturbations
        ]
        self.order_results.append({
            "order_id": od.order_id,
            "init_state": dict(self.state),
            "stubborn": sorted(self.stubborn_remaining),
            "t_start": int(t_start),
            "t_solved": None,
            "solved": False,
            "final_state": dict(self.state),
            "actions": [],
            "invalid_commits": 0,
            "perturbations_fired": 0,
        })

    @property
    def current_order(self) -> WorkOrder:
        return self.orders[self.order_idx]

    @property
    def current_result(self) -> Dict[str, Any]:
        return self.order_results[self.order_idx]

    def all_healthy(self) -> bool:
        return all(self.state[k] == 1 for k in self.SUBSYSTEMS)

    def has_unfired_perturbations(self) -> bool:
        return any(not p["fired"] for p in self.pending_perturbations)

    def poll_perturbations(self, t: int) -> List[Tuple[str, int]]:
        """检查当前拍是否有到期外部扰动，返回 [(subsystem, new_value), ...]。"""
        if self.all_done:
            return []
        triggered: List[Tuple[str, int]] = []
        for item in self.pending_perturbations:
            if item["fired"]:
                continue
            sched_t = item["scheduled_t"]
            if sched_t is not None and t >= sched_t:
                sp: EnvPerturbation = item["spec"]
                item["fired"] = True
                self.state[sp.subsystem] = int(sp.new_value)
                self.current_result["perturbations_fired"] += 1
                triggered.append((sp.subsystem, int(sp.new_value)))
        return triggered

    def apply_action(self, t: int, action: str) -> Dict[str, Any]:
        """执行大脑解码输出的外部动作，返回环境物理演化结果字典。"""
        if self.all_done:
            return {"action": action, "outcome": "ignored_done", "state": dict(self.state)}

        res = self.current_result
        res["actions"].append({"t": int(t), "action": action})

        # 检查是否有绑定在本次动作后的延迟扰动
        for item in self.pending_perturbations:
            if not item["fired"] and item["scheduled_t"] is None:
                sp: EnvPerturbation = item["spec"]
                if sp.trigger == "after_action" and sp.after_action == action:
                    item["scheduled_t"] = int(t + sp.delay)

        outcome: Dict[str, Any] = {
            "t": int(t),
            "order_id": self.current_order.order_id,
            "action": action,
            "state_before": dict(self.state),
        }

        if action in ("ACT_REPAIR_A", "ACT_REPAIR_B", "ACT_REPAIR_C"):
            sub = action[-1]
            unmet = [
                req for dep, req in self.current_order.prerequisites
                if dep == sub and self.state.get(req, 1) == 0
            ]
            if self.state[sub] == 1:
                outcome["outcome"] = "redundant_already_ok"
            elif unmet:
                # 因果前置依赖未满足：物理修复失败（不设 pending_hard_reset，仅通过盲感官返回预测误差）
                outcome["outcome"] = "repair_failed_prereq"
                outcome["target"] = sub
                outcome["unmet_prerequisites"] = unmet
            elif sub in self.stubborn_remaining:
                # 顽固故障：常规修复失败，需大脑感知惊讶并升级强力重置
                self.pending_hard_reset = sub
                outcome["outcome"] = "repair_failed_stubborn"
                outcome["target"] = sub
            else:
                self.state[sub] = 1
                outcome["outcome"] = "repaired_ok"
                outcome["target"] = sub

        elif action == "ACT_HARD_RESET":
            target = self.pending_hard_reset
            if target is None:
                # 兜底：指向当前处于故障状态的子系统
                for k in self.SUBSYSTEMS:
                    if self.state[k] == 0:
                        target = k
                        break
            if target is not None:
                unmet = [
                    req for dep, req in self.current_order.prerequisites
                    if dep == target and self.state.get(req, 1) == 0
                ]
                if unmet:
                    outcome["outcome"] = "hard_reset_failed_prereq"
                    outcome["target"] = target
                    outcome["unmet_prerequisites"] = unmet
                else:
                    self.state[target] = 1
                    self.stubborn_remaining.discard(target)
                    self.pending_hard_reset = None
                    outcome["outcome"] = "hard_reset_ok"
                    outcome["target"] = target
            else:
                outcome["outcome"] = "hard_reset_noop"

        elif action == "ACT_COMMIT":
            if self.all_healthy() and not self.has_unfired_perturbations():
                res["solved"] = True
                res["t_solved"] = int(t)
                res["final_state"] = dict(self.state)
                outcome["outcome"] = "order_solved"
                if self.order_idx + 1 < len(self.orders):
                    outcome["has_next_order"] = True
                else:
                    self.all_done = True
                    outcome["has_next_order"] = False
            elif self.all_healthy() and self.has_unfired_perturbations():
                # 若仍有预定延迟扰动未到达，标记为提前提交（不结束工单）
                res["invalid_commits"] += 1
                outcome["outcome"] = "commit_deferred_pending_perturbation"
            else:
                res["invalid_commits"] += 1
                outcome["outcome"] = "commit_rejected_unhealthy"
        else:
            outcome["outcome"] = "unknown_action"

        outcome["state_after"] = dict(self.state)
        self.action_history.append(outcome)
        return outcome

    def advance_next_order(self, t_start: int) -> Optional[Dict[str, int]]:
        """切换到队列中的下一个工单，返回其初始状态字典。"""
        if self.order_idx + 1 >= len(self.orders):
            self.all_done = True
            return None
        self._load_order(self.order_idx + 1, t_start=t_start)
        return dict(self.state)

    def summary(self) -> Dict[str, Any]:
        for idx, res in enumerate(self.order_results):
            if idx == self.order_idx and not res["solved"]:
                res["final_state"] = dict(self.state)
        solved_cnt = sum(1 for r in self.order_results if r["solved"])
        return {
            "total_orders": len(self.orders),
            "solved_orders": solved_cnt,
            "all_solved": solved_cnt == len(self.orders),
            "total_actions": len(self.action_history),
            "invalid_commits": sum(r["invalid_commits"] for r in self.order_results),
            "orders": [dict(r) for r in self.order_results],
        }


# ────────────────────────────────────────────────────────── 神经闭环桥接器
class PlantEnvBridge:
    """将 SubSystemPlantEnv 挂载到 BrainRuntime.run(..., env_bridge=...) 的非侵入闭环桥接器。

    物理端口映射（0 改边）：
    - 感官输入（Encoder -> 冻结大脑）：
        A -> P92.SelA_S / P92.SelA_R
        B -> P92.SelB_S / P92.SelB_R
        C -> P92.SelC_S / P92.SelC_R
        repair_failed -> P95.Sel1_S (预期=1, 观测 S2=0) + P95.ZD (触发物理 SUR -> W 惊讶)
    - 运动输出（冻结大脑 -> Decoder）：
        P90.S0 -> ACT_COMMIT       (priority 100)
        P91.Z  -> ACT_HARD_RESET   (priority 60)
        P93.SA -> ACT_REPAIR_A     (priority 20)
        P93.SB -> ACT_REPAIR_B     (priority 20)
        P93.SC -> ACT_REPAIR_C     (priority 20)
    """

    SENSOR_SET = {"A": "P92.SelA_S", "B": "P92.SelB_S", "C": "P92.SelC_S"}
    SENSOR_RST = {"A": "P92.SelA_R", "B": "P92.SelB_R", "C": "P92.SelC_R"}

    MOTOR_SPECS: Tuple[Tuple[str, str, int, int, Tuple[str, ...]], ...] = (
        # (action_name, motor_sym, min_spikes, window, reset_syms)
        ("ACT_COMMIT",     "P90.S0", 3, 14, ("P90.Sel0_R",)),
        ("ACT_HARD_RESET", "P91.Z",  2, 36, ("P91.SelA_R", "P91.SelB_R")),
        ("ACT_REPAIR_A",   "P93.SA", 3, 14, ("P93.SelA_R",)),
        ("ACT_REPAIR_B",   "P93.SB", 3, 14, ("P93.SelB_R",)),
        ("ACT_REPAIR_C",   "P93.SC", 3, 14, ("P93.SelC_R",)),
    )

    ALL_CLEAR_SELS: Tuple[str, ...] = (
        "P92.SelA_R", "P92.SelB_R", "P92.SelC_R",
        "P90.Sel0_R",
        "P93.SelA_R", "P93.SelB_R", "P93.SelC_R",
        "P91.SelA_R", "P91.SelB_R",
        "P95.Sel1_R", "P95.Sel2_R",
    )

    def __init__(
        self,
        env: SubSystemPlantEnv,
        t_init: int = 12,
        sensor_delay: int = 4,
        action_cooldown: int = 24,
        inter_order_gap: int = 28,
    ):
        self.env = env
        self.t_init = int(t_init)
        self.sensor_delay = int(sensor_delay)
        self.action_cooldown = int(action_cooldown)
        self.inter_order_gap = int(inter_order_gap)

        self._isa: Optional[PrimitiveISA] = None
        self._steps: int = 0
        self._motor_ids: Dict[str, int] = {}
        self._watch_ids: Set[int] = set()
        self._spike_hist: Dict[int, List[int]] = defaultdict(list)
        self._last_action_t: Dict[str, int] = defaultdict(lambda: -10**9)
        self._decode_mute_until: int = 0
        self._pending_next_order_t: Optional[int] = None
        self.events: List[Dict[str, Any]] = []

    def reset(self, isa: PrimitiveISA, steps: int, dyn_sched: Dict[int, set]) -> None:
        self._isa = isa
        self._steps = int(steps)
        self.env.reset()
        self._motor_ids = {act: isa.node(sym) for act, sym, _, _, _ in self.MOTOR_SPECS}
        self._watch_ids = set(self._motor_ids.values())
        self._spike_hist = defaultdict(list)
        self._last_action_t = defaultdict(lambda: -10**9)
        self._decode_mute_until = self.t_init + 8
        self._pending_next_order_t = None
        self.events = []

        # 机械编码初始工单传感器状态
        self._encode_full_state(self.t_init, self.env.state, dyn_sched, reason="init_order")

    def _cnt_recent(self, nid: int, t: int, win: int) -> int:
        ts = self._spike_hist.get(nid)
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

    def _encode_full_state(
        self,
        t0: int,
        state: Dict[str, int],
        dyn_sched: Dict[int, set],
        reason: str,
    ) -> None:
        assert self._isa is not None
        set_syms = [self.SENSOR_SET[k] for k in SubSystemPlantEnv.SUBSYSTEMS if state.get(k, 0) == 1]
        if set_syms:
            add_write(dyn_sched, t0, "V1", self._isa.nodes(set_syms), self._steps)
        self.events.append({
            "t": int(t0),
            "type": "sensor_encode",
            "reason": reason,
            "order_id": self.env.current_order.order_id,
            "state": dict(state),
            "written_ports": set_syms,
        })

    def _encode_single_sub(
        self,
        t0: int,
        sub: str,
        val: int,
        dyn_sched: Dict[int, set],
        reason: str,
    ) -> None:
        assert self._isa is not None
        if val == 1:
            port = self.SENSOR_SET[sub]
            add_write(dyn_sched, t0, "V1", [self._isa.node(port)], self._steps)
        else:
            port = self.SENSOR_RST[sub]
            add_write(dyn_sched, t0, "V4", [self._isa.node(port)], self._steps)
        self.events.append({
            "t": int(t0),
            "type": "sensor_delta",
            "reason": reason,
            "order_id": self.env.current_order.order_id,
            "subsystem": sub,
            "value": int(val),
            "port": port,
        })

    def _encode_surprise_mismatch(self, t: int, target: str, dyn_sched: Dict[int, set]) -> None:
        """将「修复预期=1 vs 实际观测=0」编码进 P95，由冻结大脑物理电路算出预测误差 SUR->W。"""
        assert self._isa is not None
        t_set = t + self.sensor_delay
        t_zd = t_set + 12
        add_write(dyn_sched, t_set, "V1", [self._isa.node("P95.Sel1_S")], self._steps)
        if 0 <= t_zd < self._steps:
            dyn_sched.setdefault(t_zd, set()).add(self._isa.node("P95.ZD"))
        self.events.append({
            "t": int(t_set),
            "type": "sensor_surprise",
            "order_id": self.env.current_order.order_id,
            "target": target,
            "ports": ["P95.Sel1_S", f"P95.ZD@{t_zd}"],
        })

    def on_step(self, t: int, fired_ids: np.ndarray, dyn_sched: Dict[int, set], steps: int) -> None:
        assert self._isa is not None
        for n in fired_ids:
            ni = int(n)
            if ni in self._watch_ids:
                self._spike_hist[ni].append(t)

        # 1. 多工单切换：等待清场静默期结束后注入下一工单观测
        if self._pending_next_order_t is not None and t >= self._pending_next_order_t:
            self._pending_next_order_t = None
            nxt_state = self.env.advance_next_order(t_start=t)
            if nxt_state is not None:
                self._encode_full_state(t, nxt_state, dyn_sched, reason="next_order")
                self._decode_mute_until = t + 14

        if self.env.all_done:
            return

        # 2. 检查运行中外部突发扰动
        perts = self.env.poll_perturbations(t)
        for sub, new_val in perts:
            self._encode_single_sub(t + 1, sub, new_val, dyn_sched, reason="external_perturbation")
            # 突发扰动后短暂静默解码 10 拍，等待擦除窗生效并让大脑重新收敛
            self._decode_mute_until = max(self._decode_mute_until, t + 12)

        # 3. 运动皮层解码（按优先级顺序：COMMIT > HARD_RESET > REPAIR_*）
        if t < self._decode_mute_until or self._pending_next_order_t is not None:
            return

        for act_name, sym, min_spk, win, rst_syms in self.MOTOR_SPECS:
            if t - self._last_action_t[act_name] < self.action_cooldown:
                continue
            nid = self._motor_ids[act_name]
            if self._cnt_recent(nid, t, win) < min_spk:
                continue

            # 解码命中：立即清空运动槽并向外部环境递交动作
            self._last_action_t[act_name] = t
            add_write(dyn_sched, t + 1, "V4", self._isa.nodes(rst_syms), steps)

            outcome = self.env.apply_action(t, act_name)
            self.events.append({
                "t": int(t),
                "type": "motor_action",
                "motor_sym": sym,
                **outcome,
            })

            code = outcome.get("outcome")
            if code == "repaired_ok":
                self._encode_single_sub(
                    t + self.sensor_delay,
                    outcome["target"],
                    1,
                    dyn_sched,
                    reason="repair_feedback",
                )
                # 修复成功后清除 P95 预期槽（若有残留的因果前置失败惊讶），恢复正常单故障通路
                add_write(dyn_sched, t + self.sensor_delay, "V4", [self._isa.node("P95.Sel1_R")], steps)
            elif code in ("repair_failed_stubborn", "repair_failed_prereq"):
                self._encode_surprise_mismatch(t, outcome["target"], dyn_sched)
            elif code == "hard_reset_ok":
                self._encode_single_sub(
                    t + self.sensor_delay,
                    outcome["target"],
                    1,
                    dyn_sched,
                    reason="hard_reset_feedback",
                )
            elif code == "order_solved" and outcome.get("has_next_order"):
                # 工单完成且有后续工单：全工作记忆槽位清场，延迟注入下一工单
                add_write(dyn_sched, t + 2, "V4", self._isa.nodes(self.ALL_CLEAR_SELS), steps)
                self._pending_next_order_t = t + self.inter_order_gap
                self._decode_mute_until = self._pending_next_order_t + 14
            break

    def finalize_events(self) -> List[Dict[str, Any]]:
        return list(self.events)

    def summary(self) -> Dict[str, Any]:
        return self.env.summary()
