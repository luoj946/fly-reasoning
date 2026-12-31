"""v0.5a / v0.6 / v0.7 稀疏三因子可塑突触覆盖层（SparsePlasticOverlay / ΔW_mb）。

严格遵守只读冻结连接组与戴尔定律（Dale's Law）：
- 不修改磁盘 `weights.npz`（MD5 100% 保持不变），所有增量突触电流通过 `fb.stimulate` 在步进前注入。
- 严格 E→E 兴奋性非负约束：`0.0 <= w <= w_max`（`<= 256` 条边，100% Dale-safe，0 符号翻转）。
- 使用 `np.add.at` 按唯一 `post_id` 聚合电流，规避 `flybrain 0.1.1` 中 `self.v[idx] += amount` 的重复索引覆盖问题。
- v0.7 纯化：彻底移除全部离散整数时间戳计时器（`last_*_t`），全部反馈抑制、不应期门控与惊讶记忆均由
  连续指数衰减神经化学迹（GABAergic / PPL1 / PAM 受体占空比 ODE：`x(t) = λ * x(t-1)`）驱动。
- 支持两种生物学三因子模式：
  1. `rpe_ltm`（v0.5a / v0.6）：跨工单选择性 LTM（PPL1 `DA_neg` LTP + PAM/DAMB `DA_pos` LTD 在线反转）。
  2. `causal_wta`（v0.7）：多故障因果前置发现与在线极性反转（动作门控 Hebbian 资格迹 `pre_trace * post_motor`
     + 侧抑制竞争 + PPL1 厌恶 LTD / 拮抗反弹 LTP）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


_TRACE_THRESH = math.exp(-3.0)  # ≈ 0.049787，对应 τ = win / 3.0 下的连续指数衰减门限


@dataclass(frozen=True)
class PlasticEdgeSpec:
    """单条稀疏可塑 E→E 边规格。

    支持单源（`pre_inhib_sym`）或多源（`pre_inhib_syms`）局域突触前分流抑制，
    以及可选的动作门控突触后监视节点（`post_monitor_sym`）与侧抑制竞争组（`group_id`）。
    """
    pre_sym: str
    post_id: int
    post_label: str
    w_init: float = 0.0
    pre_inhib_sym: str = ""
    pre_inhib_syms: Tuple[str, ...] = ()
    post_monitor_sym: str = ""
    group_id: int = 0


class SparsePlasticOverlay:
    """挂载在冻结 FlyWire 连接组之上的稀疏 E→E 三因子可塑突触覆盖层。"""

    MAX_EDGES = 256

    def __init__(
        self,
        edge_specs: Sequence[PlasticEdgeSpec],
        da_neg_sym: str = "P95.W",
        da_gate_sym: str = "P95.S1",
        da_pos_sym: str = "P92.Fall",
        da_inhib_syms: Sequence[str] = ("P91.Z", "P92.Fall", "P90.S0"),
        inhib_win: int = 45,
        inject_inhib_syms: Sequence[str] = ("P91.Z", "P90.S0"),
        inject_inhib_win: int = 32,
        surprise_win: int = 40,
        tau_e: float = 50.0,
        tau_pre: float = 25.0,
        lr: float = 0.20,
        lr_ltd: float = 0.0,
        lr_punish: float = 0.0,
        lr_rebound: float = 0.0,
        lr_reward: float = 0.0,
        lateral_beta: float = 0.0,
        da_adapt_win: int = 36,
        w_max: float = 2.4,
        e_gate: float = 1.05,
        e_max: float = 3.0,
        mode: str = "rpe_ltm",
        plasticity_enabled: bool = True,
    ):
        if len(edge_specs) > self.MAX_EDGES:
            raise ValueError(f"Plastic overlay edge count {len(edge_specs)} exceeds MAX_EDGES={self.MAX_EDGES}")
        if w_max < 0.0 or lr < 0.0 or lr_ltd < 0.0 or lr_punish < 0.0 or lr_rebound < 0.0 or lr_reward < 0.0:
            raise ValueError("Dale-safe E->E overlay requires non-negative weights and learning rates")
        if mode not in ("rpe_ltm", "causal_wta"):
            raise ValueError(f"Unknown overlay mode: {mode}")

        self.edge_specs = tuple(edge_specs)
        self.mode = mode
        self.da_neg_sym = da_neg_sym
        self.da_gate_sym = da_gate_sym
        self.da_pos_sym = da_pos_sym
        self.da_inhib_syms = tuple(da_inhib_syms)
        self.inhib_win = int(inhib_win)
        self.inject_inhib_syms = tuple(inject_inhib_syms)
        self.inject_inhib_win = int(inject_inhib_win)
        self.surprise_win = int(surprise_win)
        self.da_adapt_win = int(da_adapt_win)

        # 连续指数衰减常数（零离散整数时钟）
        self.decay_inhib = math.exp(-3.0 / max(1.0, float(self.inhib_win)))
        self.decay_inject_inhib = math.exp(-3.0 / max(1.0, float(self.inject_inhib_win)))
        self.decay_surprise = math.exp(-3.0 / max(1.0, float(self.surprise_win)))
        self.decay_da_adapt = math.exp(-3.0 / max(1.0, float(self.da_adapt_win)))

        self.tau_e = float(tau_e)
        self.decay_e = math.exp(-1.0 / max(1.0, self.tau_e))
        self.tau_pre = float(tau_pre)
        self.decay_pre = math.exp(-1.0 / max(1.0, self.tau_pre))

        self.lr = float(lr)
        self.lr_ltd = float(lr_ltd)
        self.lr_punish = float(lr_punish)
        self.lr_rebound = float(lr_rebound)
        self.lr_reward = float(lr_reward)
        self.lateral_beta = float(lateral_beta)
        self.w_max = float(w_max)
        self.e_gate = float(e_gate)
        self.e_max = float(e_max)
        self.plasticity_enabled = bool(plasticity_enabled)

        self.n_edges = len(self.edge_specs)
        self.pre_ids = np.zeros(self.n_edges, dtype=np.int64)
        self.pre_inhib_id_lists: List[Tuple[int, ...]] = [() for _ in range(self.n_edges)]
        self.post_monitor_ids = np.full(self.n_edges, -1, dtype=np.int64)
        self.group_ids = np.array([int(e.group_id) for e in self.edge_specs], dtype=np.int64)
        self.post_ids = np.array([e.post_id for e in self.edge_specs], dtype=np.int64)
        uniq_posts, inv_idx = np.unique(self.post_ids, return_inverse=True)
        self.uniq_post_ids = uniq_posts.astype(np.int64)
        self.post_inv_idx = inv_idx.astype(np.int64)

        self.da_neg_id: int = -1
        self.da_gate_id: int = -1
        self.da_pos_id: int = -1
        self.da_inhib_ids: Tuple[int, ...] = ()
        self.inject_inhib_ids: Tuple[int, ...] = ()

        # 连续神经化学衰减迹（0.0 = 静息，1.0 = 饱和）
        self.inhib_trace: float = 0.0
        self.inject_inhib_trace: float = 0.0
        self.surprise_trace: float = 0.0
        self.da_neg_adapt_trace: float = 0.0

        self.w = np.array([max(0.0, min(self.w_max, float(e.w_init))) for e in self.edge_specs], dtype=np.float64)
        self.e = np.zeros(self.n_edges, dtype=np.float64)
        self.pre_trace = np.zeros(self.n_edges, dtype=np.float64)
        self.prev_pre_fired = np.zeros(self.n_edges, dtype=np.float64)
        self.total_inject_events = 0
        self.total_plastic_updates = 0
        self.total_ltd_updates = 0
        self.dale_violations = 0
        self.w_history: List[Tuple[int, List[float]]] = []

    def reset(self, isa: Any) -> None:
        self.pre_ids = np.array([isa.node(e.pre_sym) for e in self.edge_specs], dtype=np.int64)
        self.pre_inhib_id_lists = []
        for e in self.edge_specs:
            syms = list(e.pre_inhib_syms)
            if e.pre_inhib_sym and e.pre_inhib_sym not in syms:
                syms.append(e.pre_inhib_sym)
            self.pre_inhib_id_lists.append(tuple(int(isa.node(s)) for s in syms))
        self.post_monitor_ids = np.array(
            [isa.node(e.post_monitor_sym) if e.post_monitor_sym else -1 for e in self.edge_specs],
            dtype=np.int64,
        )
        self.da_neg_id = int(isa.node(self.da_neg_sym))
        self.da_gate_id = int(isa.node(self.da_gate_sym))
        self.da_pos_id = int(isa.node(self.da_pos_sym)) if self.da_pos_sym else -1
        self.da_inhib_ids = tuple(int(isa.node(s)) for s in self.da_inhib_syms)
        self.inject_inhib_ids = tuple(int(isa.node(s)) for s in self.inject_inhib_syms)

        self.inhib_trace = 0.0
        self.inject_inhib_trace = 0.0
        self.surprise_trace = 0.0
        self.da_neg_adapt_trace = 0.0

        self.w = np.array([max(0.0, min(self.w_max, float(e.w_init))) for e in self.edge_specs], dtype=np.float64)
        self.e = np.zeros(self.n_edges, dtype=np.float64)
        self.pre_trace = np.zeros(self.n_edges, dtype=np.float64)
        self.prev_pre_fired = np.zeros(self.n_edges, dtype=np.float64)
        self.total_inject_events = 0
        self.total_plastic_updates = 0
        self.total_ltd_updates = 0
        self.dale_violations = 0
        self.w_history = []

    def _effective_weights(self) -> np.ndarray:
        """若启用侧抑制（lateral_beta > 0），在同一竞争组内施加局域 GABAergic 减法侧抑制。"""
        if self.lateral_beta <= 0.0 or self.n_edges <= 1:
            return self.w
        w_eff = self.w.copy()
        for k in range(self.n_edges):
            g = self.group_ids[k]
            others = [self.w[j] for j in range(self.n_edges) if j != k and self.group_ids[j] == g]
            if others:
                w_eff[k] = max(0.0, self.w[k] - self.lateral_beta * max(others))
        return w_eff

    def inject_before_step(self, t: int, fb: Any, gain: float) -> None:
        """在 fb.step() 前按 1-tick 轴突延迟聚合注入增量突触电流（去重安全，受连续抑制迹门控）。"""
        if self.n_edges == 0:
            return
        if self.inject_inhib_trace >= _TRACE_THRESH:
            return
        w_eff = self._effective_weights()
        edge_cur = self.prev_pre_fired * w_eff * float(gain)
        if not np.any(edge_cur > 0.0):
            return
        agg = np.zeros(self.uniq_post_ids.size, dtype=np.float64)
        np.add.at(agg, self.post_inv_idx, edge_cur)
        for pid, cur in zip(self.uniq_post_ids, agg):
            if cur > 0.0:
                fb.stimulate(np.array([int(pid)], dtype=np.int64), float(cur))
                self.total_inject_events += 1

    def on_step(self, t: int, fired_ids: np.ndarray) -> None:
        """在 fb.step() 后更新连续神经化学衰减迹、资格迹与三因子可塑权重。"""
        if self.n_edges == 0:
            return
        fired_set = set(int(x) for x in fired_ids) if fired_ids.size > 0 else set()

        # 0. 连续神经化学抑制迹与适应迹衰减 + 脉冲饱和（零离散时钟）
        self.inhib_trace *= self.decay_inhib
        self.inject_inhib_trace *= self.decay_inject_inhib
        self.surprise_trace *= self.decay_surprise
        self.da_neg_adapt_trace *= self.decay_da_adapt

        if any(iid in fired_set for iid in self.da_inhib_ids):
            self.inhib_trace = 1.0
        if any(iid in fired_set for iid in self.inject_inhib_ids):
            self.inject_inhib_trace = 1.0
        if self.da_gate_id in fired_set:
            self.surprise_trace = 1.0

        # 1. 记录突触前发放（受单源/多源局域健康锁存器分流抑制）并更新资格迹
        self.e *= self.decay_e
        self.pre_trace *= self.decay_pre
        for k in range(self.n_edges):
            shunted = any(nid in fired_set for nid in self.pre_inhib_id_lists[k])
            pre_active = (int(self.pre_ids[k]) in fired_set) and not shunted
            if pre_active:
                self.prev_pre_fired[k] = 1.0
                self.pre_trace[k] = min(self.e_max, self.pre_trace[k] + 1.0)
            else:
                self.prev_pre_fired[k] = 0.0

            if self.mode == "rpe_ltm":
                if pre_active:
                    self.e[k] = min(self.e_max, self.e[k] + 1.0)
            else:
                # causal_wta: 动作门控 Hebbian 资格迹（仅在双故障语境活跃且对应运动核实际发放时累积）
                pm_id = int(self.post_monitor_ids[k])
                if pm_id >= 0 and (pm_id in fired_set) and self.pre_trace[k] > 0.2:
                    self.e[k] = min(self.e_max, self.e[k] + 1.0)

        # 2. 戴尔定律实时审计
        if np.any(self.w < 0.0):
            self.dale_violations += int(np.sum(self.w < 0.0))

        if not self.plasticity_enabled:
            return

        # 3. 三因子可塑性更新
        if self.mode == "rpe_ltm":
            # (a) PPL1 DA_neg (P95.W & P95.S1) -> LTP
            if self.lr > 0.0 and self.inhib_trace < _TRACE_THRESH:
                if (self.da_neg_id in fired_set) and (self.da_gate_id in fired_set):
                    eff_e = np.maximum(0.0, self.e - self.e_gate)
                    if np.any(eff_e > 0.0):
                        w_before = self.w.copy()
                        self.w = np.clip(self.w + self.lr * eff_e, 0.0, self.w_max)
                        if not np.allclose(self.w, w_before):
                            self.total_plastic_updates += 1
                            self.w_history.append((int(t), [round(float(x), 4) for x in self.w]))

            # (b) PAM/DAMB DA_pos (P92.Fall 且 surprise_trace 已衰减) -> LTD 主动遗忘/反转
            if self.lr_ltd > 0.0 and self.da_pos_id >= 0 and (self.da_pos_id in fired_set):
                if self.surprise_trace < _TRACE_THRESH and np.any((self.w > 0.0) & (self.e > 0.22)):
                    w_before = self.w.copy()
                    eff_ltd = np.where(self.e > 0.22, self.e, 0.0)
                    self.w = np.clip(self.w - self.lr_ltd * eff_ltd, 0.0, self.w_max)
                    if not np.allclose(self.w, w_before):
                        self.total_ltd_updates += 1
                        self.w_history.append((int(t), [round(float(x), 4) for x in self.w]))
        else:
            # causal_wta 模式：相位适应 PPL1 DA_neg（仅在持续信号上升沿触发一次脉冲，持续态保持适应不误惩罚新动作）
            da_neg_active = (self.da_neg_id in fired_set) and (self.da_gate_id in fired_set)
            if (
                da_neg_active
                and (self.lr_punish > 0.0 or self.lr_rebound > 0.0)
                and self.inhib_trace < _TRACE_THRESH
                and self.da_neg_adapt_trace < _TRACE_THRESH
            ):
                active_groups = set(
                    int(self.group_ids[k]) for k in range(self.n_edges) if self.e[k] > self.e_gate
                )
                if active_groups:
                    w_before = self.w.copy()
                    for k in range(self.n_edges):
                        if int(self.group_ids[k]) not in active_groups:
                            continue
                        if self.e[k] > self.e_gate:
                            # 尝试且失败的动作通道：厌恶 LTD
                            self.w[k] = float(np.clip(self.w[k] - self.lr_punish * self.e[k], 0.0, self.w_max))
                        elif self.pre_trace[k] > 0.2:
                            # 同语境未尝试竞争通道：拮抗反弹 LTP
                            self.w[k] = float(np.clip(self.w[k] + self.lr_rebound, 0.0, self.w_max))
                    # 相位多巴胺爆发消耗已归因资格迹
                    for k in range(self.n_edges):
                        if int(self.group_ids[k]) in active_groups:
                            self.e[k] = 0.0
                    if not np.allclose(self.w, w_before):
                        self.total_ltd_updates += 1
                        self.total_plastic_updates += 1
                        self.w_history.append((int(t), [round(float(x), 4) for x in self.w]))
            if da_neg_active:
                self.da_neg_adapt_trace = 1.0

            # 可选奖励巩固：当工单无惊讶完成（P92.Fall）且存在残余成功资格迹时巩固胜出通路
            if (
                self.lr_reward > 0.0
                and self.da_pos_id >= 0
                and (self.da_pos_id in fired_set)
                and self.surprise_trace < _TRACE_THRESH
            ):
                eff_r = np.where(self.e > self.e_gate, self.e, 0.0)
                if np.any(eff_r > 0.0):
                    w_before = self.w.copy()
                    self.w = np.clip(self.w + self.lr_reward * eff_r, 0.0, self.w_max)
                    if not np.allclose(self.w, w_before):
                        self.total_plastic_updates += 1
                        self.w_history.append((int(t), [round(float(x), 4) for x in self.w]))

    def l1_norm(self) -> float:
        return float(np.sum(np.abs(self.w)))

    def summary(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "n_edges": self.n_edges,
            "plasticity_enabled": self.plasticity_enabled,
            "continuous_traces_only": True,
            "lr": self.lr,
            "lr_ltd": self.lr_ltd,
            "lr_punish": self.lr_punish,
            "lr_rebound": self.lr_rebound,
            "lr_reward": self.lr_reward,
            "lateral_beta": self.lateral_beta,
            "tau_e": self.tau_e,
            "w_max": self.w_max,
            "e_gate": self.e_gate,
            "inhib_win": self.inhib_win,
            "l1_norm": round(self.l1_norm(), 4),
            "dale_violations": self.dale_violations,
            "total_inject_events": self.total_inject_events,
            "total_plastic_updates": self.total_plastic_updates,
            "total_ltd_updates": self.total_ltd_updates,
            "final_weights": {
                f"{e.pre_sym}->{e.post_label}": round(float(wv), 4)
                for e, wv in zip(self.edge_specs, self.w)
            },
        }


def _find_unique_set_node(W_csr: Any, isa: Any, slot_sym: str) -> int:
    slot_nid = isa.node(slot_sym)
    a, b = int(W_csr.indptr[slot_nid]), int(W_csr.indptr[slot_nid + 1])
    cands = [int(W_csr.indices[k]) for k in range(a, b) if abs(float(W_csr.data[k]) - 60.0) < 1e-6]
    if len(cands) != 1:
        raise RuntimeError(f"Expected 1 Set node for {slot_sym}, got {cands}")
    return cands[0]


def build_p92_to_p91_overlay(
    W_csr: Any,
    isa: Any,
    lr: float = 0.20,
    lr_ltd: float = 0.0,
    tau_e: float = 50.0,
    w_max: float = 2.4,
    e_gate: float = 1.05,
    inhib_win: int = 45,
    plasticity_enabled: bool = True,
) -> SparsePlasticOverlay:
    """构建标准 6 边 P92.F{1,2,3} -> P91.Set{A,B} 稀疏三因子可塑覆盖层（支持双向 LTP/LTD）。"""
    set_a = _find_unique_set_node(W_csr, isa, "P91.SA")
    set_b = _find_unique_set_node(W_csr, isa, "P91.SB")
    specs = [
        PlasticEdgeSpec("P92.F1", set_a, "P91.SetA", pre_inhib_sym="P92.SA"),
        PlasticEdgeSpec("P92.F1", set_b, "P91.SetB", pre_inhib_sym="P92.SA"),
        PlasticEdgeSpec("P92.F2", set_a, "P91.SetA", pre_inhib_sym="P92.SB"),
        PlasticEdgeSpec("P92.F2", set_b, "P91.SetB", pre_inhib_sym="P92.SB"),
        PlasticEdgeSpec("P92.F3", set_a, "P91.SetA", pre_inhib_sym="P92.SC"),
        PlasticEdgeSpec("P92.F3", set_b, "P91.SetB", pre_inhib_sym="P92.SC"),
    ]
    return SparsePlasticOverlay(
        edge_specs=specs,
        lr=lr,
        lr_ltd=lr_ltd,
        tau_e=tau_e,
        w_max=w_max,
        e_gate=e_gate,
        inhib_win=inhib_win,
        mode="rpe_ltm",
        plasticity_enabled=plasticity_enabled,
    )


def build_causal_dual_fault_overlay(
    W_csr: Any,
    isa: Any,
    w_init_pair: Tuple[float, float] = (1.50, 1.00),
    lr_punish: float = 2.00,
    lr_rebound: float = 1.60,
    lr_reward: float = 0.0,
    lateral_beta: float = 1.00,
    tau_e: float = 45.0,
    tau_pre: float = 25.0,
    w_max: float = 2.0,
    e_gate: float = 0.50,
    inject_inhib_win: int = 34,
    da_adapt_win: int = 36,
    plasticity_enabled: bool = True,
) -> SparsePlasticOverlay:
    """构建 v0.7 因果前置发现与在线极性反转稀疏覆盖层（2 边 Dale-safe E→E：P92.SC -> P93.SetA/SetB）。

    物理机制：
    - 双故障 (A=0, B=0, C=1) 时 P92.F1/F2/F3 全静默，仅 P92.SC 发放且不被 (P92.SA, P92.SB) 分流抑制。
    - 两条竞争 E→E 边通过局域侧抑制（lateral_beta）确保每次仅驱动一个运动核（P93.SA 或 P93.SB）。
    - 动作门控 Hebbian 资格迹仅归因于实际执行的动作通道；若触发 P95 盲预测误差（repair_failed_prereq），
      相位 PPL1 DA_neg 立即压低失败通路并反弹抬升替代通路，在同工单内自愈并跨工单 1-shot 固化；
      隐藏因果极性反转时同样 1-shot 在线翻转。
    """
    set_a = _find_unique_set_node(W_csr, isa, "P93.SA")
    set_b = _find_unique_set_node(W_csr, isa, "P93.SB")
    specs = [
        PlasticEdgeSpec(
            pre_sym="P92.SC",
            post_id=set_a,
            post_label="P93.SetA",
            w_init=float(w_init_pair[0]),
            pre_inhib_syms=("P92.SA", "P92.SB"),
            post_monitor_sym="P93.SA",
            group_id=0,
        ),
        PlasticEdgeSpec(
            pre_sym="P92.SC",
            post_id=set_b,
            post_label="P93.SetB",
            w_init=float(w_init_pair[1]),
            pre_inhib_syms=("P92.SA", "P92.SB"),
            post_monitor_sym="P93.SB",
            group_id=0,
        ),
    ]
    return SparsePlasticOverlay(
        edge_specs=specs,
        da_neg_sym="P95.W",
        da_gate_sym="P95.S1",
        da_pos_sym="P92.Fall",
        da_inhib_syms=("P92.Fall", "P90.S0"),
        inhib_win=30,
        inject_inhib_syms=("P93.SA", "P93.SB", "P93.SC", "P91.Z", "P90.S0"),
        inject_inhib_win=inject_inhib_win,
        surprise_win=40,
        tau_e=tau_e,
        tau_pre=tau_pre,
        lr=0.0,
        lr_ltd=0.0,
        lr_punish=lr_punish,
        lr_rebound=lr_rebound,
        lr_reward=lr_reward,
        lateral_beta=lateral_beta,
        da_adapt_win=da_adapt_win,
        w_max=w_max,
        e_gate=e_gate,
        e_max=3.0,
        mode="causal_wta",
        plasticity_enabled=plasticity_enabled,
    )
