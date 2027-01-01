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

    支持单源（`pre_inhib_sym`）或多源（`pre_inhib_syms`）局域突触前分流抑制、
    可选的突触前 NMDA/轴突-轴突易化门控（`pre_gate_syms`，连续衰减迹），
    以及可选的动作门控突触后监视节点（`post_monitor_sym`）与侧抑制竞争组（`group_id`）。
    """
    pre_sym: str
    post_id: int
    post_label: str
    w_init: float = 0.0
    pre_inhib_sym: str = ""
    pre_inhib_syms: Tuple[str, ...] = ()
    pre_gate_syms: Tuple[str, ...] = ()
    pre_any_gate_syms: Tuple[str, ...] = ()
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
        w_min: float = 0.0,
        w_max: float = 2.4,
        w_decay: float = 0.0,
        w_homeo: float = 0.0,
        syn_noise_std: float = 0.0,
        syn_noise_seed: int = 0,
        meta_gain: float = 0.0,
        tau_meta_u: float = 1500.0,
        meta_u_inc: float = 0.45,
        meta_u_rew_decay: float = 0.70,
        meta_u_thresh: float = 0.30,
        e_gate: float = 1.05,
        e_max: float = 3.0,
        pre_trace_gate: float = 0.0,
        tau_any_gate: float = 55.0,
        any_gate_thresh: float = 1.10,
        tau_pre_inhib: float = 0.0,
        mode: str = "rpe_ltm",
        plasticity_enabled: bool = True,
    ):
        if len(edge_specs) > self.MAX_EDGES:
            raise ValueError(f"Plastic overlay edge count {len(edge_specs)} exceeds MAX_EDGES={self.MAX_EDGES}")
        if w_min < 0.0 or w_max < w_min or lr < 0.0 or lr_ltd < 0.0 or lr_punish < 0.0 or lr_rebound < 0.0 or lr_reward < 0.0:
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
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.w_decay = float(w_decay)
        self.w_homeo = float(w_homeo)
        self.syn_noise_std = float(syn_noise_std)
        self.syn_noise_seed = int(syn_noise_seed)
        self._syn_rng = np.random.default_rng(self.syn_noise_seed)
        self.meta_gain = float(meta_gain)
        self.tau_meta_u = float(tau_meta_u)
        self.decay_meta_u = math.exp(-1.0 / max(1.0, self.tau_meta_u))
        self.meta_u_inc = float(meta_u_inc)
        self.meta_u_rew_decay = float(meta_u_rew_decay)
        self.meta_u_thresh = float(meta_u_thresh)
        self.e_gate = float(e_gate)
        self.e_max = float(e_max)
        self.pre_trace_gate = float(pre_trace_gate)
        self.tau_any_gate = float(tau_any_gate)
        self.decay_any_gate = math.exp(-1.0 / max(1.0, self.tau_any_gate))
        self.any_gate_thresh = float(any_gate_thresh)
        self.tau_pre_inhib = float(tau_pre_inhib)
        self.decay_pre_inhib = math.exp(-1.0 / max(1.0, self.tau_pre_inhib)) if self.tau_pre_inhib > 0.0 else 0.0
        self.plasticity_enabled = bool(plasticity_enabled)

        self.n_edges = len(self.edge_specs)
        self.pre_ids = np.zeros(self.n_edges, dtype=np.int64)
        self.pre_inhib_id_lists: List[Tuple[int, ...]] = [() for _ in range(self.n_edges)]
        self.pre_gate_id_lists: List[Tuple[int, ...]] = [() for _ in range(self.n_edges)]
        self.pre_any_gate_id_lists: List[Tuple[int, ...]] = [() for _ in range(self.n_edges)]
        self.gate_traces: Dict[int, float] = {}
        self.any_gate_traces: Dict[int, float] = {}
        self.pre_inhib_traces: Dict[int, float] = {}
        self.decay_gate = math.exp(-1.0 / 6.0)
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
        self.da_pos_adapt_trace: float = 0.0
        self.meta_u: float = 0.0
        self.meta_u_history: List[Tuple[int, float]] = []

        self.w = np.array([max(self.w_min, min(self.w_max, float(e.w_init))) for e in self.edge_specs], dtype=np.float64)
        self.e = np.zeros(self.n_edges, dtype=np.float64)
        self.pre_trace = np.zeros(self.n_edges, dtype=np.float64)
        self.prev_pre_fired = np.zeros(self.n_edges, dtype=np.float64)
        self.ou_noise = np.zeros(self.n_edges, dtype=np.float64)
        self.ou_noise = np.zeros(self.n_edges, dtype=np.float64)
        self.ou_decay = math.exp(-1.0 / 20.0)
        self.ou_scale = math.sqrt(max(0.0, 1.0 - self.ou_decay * self.ou_decay))
        self.total_inject_events = 0
        self.total_plastic_updates = 0
        self.total_ltd_updates = 0
        self.dale_violations = 0
        self.w_history: List[Tuple[int, List[float]]] = []

    def reset(self, isa: Any) -> None:
        self.pre_ids = np.array([isa.node(e.pre_sym) for e in self.edge_specs], dtype=np.int64)
        self.pre_inhib_id_lists = []
        self.pre_gate_id_lists = []
        self.pre_any_gate_id_lists = []
        self.gate_traces = {}
        self.any_gate_traces = {}
        self.pre_inhib_traces = {}
        for e in self.edge_specs:
            syms = list(e.pre_inhib_syms)
            if e.pre_inhib_sym and e.pre_inhib_sym not in syms:
                syms.append(e.pre_inhib_sym)
            pids = tuple(int(isa.node(s)) for s in syms)
            self.pre_inhib_id_lists.append(pids)
            for pid in pids:
                self.pre_inhib_traces[pid] = 0.0
            gids = tuple(int(isa.node(s)) for s in e.pre_gate_syms)
            self.pre_gate_id_lists.append(gids)
            for gid in gids:
                self.gate_traces[gid] = 0.0
            agids = tuple(int(isa.node(s)) for s in e.pre_any_gate_syms)
            self.pre_any_gate_id_lists.append(agids)
            for agid in agids:
                self.any_gate_traces[agid] = 0.0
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
        self.da_pos_adapt_trace = 0.0
        self.meta_u = 0.0
        self.meta_u_history = []
        self._syn_rng = np.random.default_rng(self.syn_noise_seed)

        self.w = np.array([max(self.w_min, min(self.w_max, float(e.w_init))) for e in self.edge_specs], dtype=np.float64)
        self.e = np.zeros(self.n_edges, dtype=np.float64)
        self.pre_trace = np.zeros(self.n_edges, dtype=np.float64)
        self.prev_pre_fired = np.zeros(self.n_edges, dtype=np.float64)
        self.total_inject_events = 0
        self.total_plastic_updates = 0
        self.total_ltd_updates = 0
        self.dale_violations = 0
        self.w_history = []

    def _effective_weights(self) -> np.ndarray:
        """若启用侧抑制（lateral_beta > 0），在突触前连续 OU 电导涨落后于同竞争组内施加局域 GABAergic 减法侧抑制。"""
        base = self.w.copy()
        if self.syn_noise_std > 0.0:
            self.ou_noise = (
                self.ou_decay * self.ou_noise
                + self.ou_scale * self._syn_rng.normal(0.0, self.syn_noise_std, size=self.n_edges)
            )
            base = np.maximum(0.0, base + self.ou_noise)
        if self.lateral_beta <= 0.0 or self.n_edges <= 1:
            return base
        w_eff = base.copy()
        for k in range(self.n_edges):
            g = self.group_ids[k]
            others = [base[j] for j in range(self.n_edges) if j != k and self.group_ids[j] == g]
            if others:
                w_eff[k] = max(0.0, base[k] - self.lateral_beta * max(others))
        return w_eff

    def inject_before_step(self, t: int, fb: Any, gain: float) -> None:
        """在 fb.step() 前按 1-tick 轴突延迟聚合注入增量突触电流（去重安全，受连续抑制迹门控）。"""
        if self.n_edges == 0:
            return
        if self.inject_inhib_trace >= _TRACE_THRESH:
            return
        w_eff = self._effective_weights()
        if self.pre_trace_gate > 0.0:
            facil_mask = (self.pre_trace >= self.pre_trace_gate).astype(np.float64)
            edge_cur = self.prev_pre_fired * facil_mask * w_eff * float(gain)
        else:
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
        self.da_pos_adapt_trace *= self.decay_da_adapt
        if self.meta_gain > 0.0:
            self.meta_u *= self.decay_meta_u

        if any(iid in fired_set for iid in self.da_inhib_ids):
            self.inhib_trace = 1.0
        if any(iid in fired_set for iid in self.inject_inhib_ids):
            self.inject_inhib_trace = 1.0
        if self.da_gate_id in fired_set:
            self.surprise_trace = 1.0

        # 0.5 更新突触前易化门控连续衰减迹（用于零规则纯神经 NMDA 巧合检测与慢速语境易化）
        for gid in self.gate_traces:
            self.gate_traces[gid] *= self.decay_gate
            if gid in fired_set:
                self.gate_traces[gid] = 1.0
        for agid in self.any_gate_traces:
            self.any_gate_traces[agid] *= self.decay_any_gate
            if agid in fired_set:
                self.any_gate_traces[agid] = min(3.0, self.any_gate_traces[agid] + 1.0)
        if self.tau_pre_inhib > 0.0:
            for pid in self.pre_inhib_traces:
                self.pre_inhib_traces[pid] *= self.decay_pre_inhib
                if pid in fired_set:
                    self.pre_inhib_traces[pid] = min(3.0, self.pre_inhib_traces[pid] + 1.0)

        # 1. 记录突触前发放（受单源/多源局域健康锁存器分流抑制 + 可选易化门控）并更新资格迹
        self.e *= self.decay_e
        self.pre_trace *= self.decay_pre
        for k in range(self.n_edges):
            if self.tau_pre_inhib > 0.0:
                shunted = any(self.pre_inhib_traces.get(nid, 0.0) >= 1.65 for nid in self.pre_inhib_id_lists[k])
            else:
                shunted = any(nid in fired_set for nid in self.pre_inhib_id_lists[k])
            gated_ok = all(self.gate_traces.get(gid, 0.0) >= 0.25 for gid in self.pre_gate_id_lists[k])
            any_gated_ok = (not self.pre_any_gate_id_lists[k]) or any(
                self.any_gate_traces.get(agid, 0.0) >= self.any_gate_thresh
                for agid in self.pre_any_gate_id_lists[k]
            )
            pre_active = (int(self.pre_ids[k]) in fired_set) and (not shunted) and gated_ok and any_gated_ok
            if pre_active:
                self.prev_pre_fired[k] = 1.0
                self.pre_trace[k] = min(self.e_max, self.pre_trace[k] + 1.0)
            else:
                self.prev_pre_fired[k] = 0.0

            if self.mode == "rpe_ltm":
                if pre_active:
                    self.e[k] = min(self.e_max, self.e[k] + 1.0)
            else:
                # causal_wta: 动作门控 Hebbian 资格迹（仅在双故障语境活跃且对应运动核实际发放时累积；
                # 一旦局域健康锁存器分流抑制激活——即双故障已成功坍缩为单故障——立即分流清零资格迹，
                # 彻底杜绝后续单故障顽固惊讶反向误惩罚已成功的双故障通路！）
                if shunted:
                    self.e[k] = 0.0
                else:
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

            # (b) PAM/DAMB DA_pos (P92.Fall 且 surprise_trace 已衰减、非工单切换不应期) -> LTD 主动遗忘/反转
            if (
                self.lr_ltd > 0.0
                and self.da_pos_id >= 0
                and (self.da_pos_id in fired_set)
                and self.inject_inhib_trace < _TRACE_THRESH
            ):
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
                    meta_mult = (
                        1.0 + self.meta_gain * max(0.0, self.meta_u - self.meta_u_thresh)
                        if self.meta_gain > 0.0
                        else 1.0
                    )
                    for k in range(self.n_edges):
                        if int(self.group_ids[k]) not in active_groups:
                            continue
                        if self.e[k] > self.e_gate:
                            # 尝试且失败的动作通道：厌恶 LTD（受章鱼胺不确定性元可塑性调制）
                            self.w[k] = float(np.clip(self.w[k] - self.lr_punish * meta_mult * self.e[k], self.w_min, self.w_max))
                        elif self.pre_trace[k] > 0.2:
                            # 同语境未尝试竞争通道：拮抗反弹 LTP
                            self.w[k] = float(np.clip(self.w[k] + self.lr_rebound * meta_mult, self.w_min, self.w_max))
                    if self.w_decay > 0.0:
                        self.w = np.clip(self.w + self.w_decay * (self.w_homeo - self.w), self.w_min, self.w_max)
                    if self.meta_gain > 0.0:
                        self.meta_u_history.append((int(t), round(float(self.meta_u), 4)))
                        self.meta_u = min(1.0, self.meta_u + self.meta_u_inc)
                    fired_ks = [k for k in range(self.n_edges) if int(self.group_ids[k]) in active_groups and self.e[k] > self.e_gate]
                    self._on_plastic_event(t, "da_neg", fired_ks, meta_mult)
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

            # 相位 PAM 奖赏 / 惩罚豁免巩固（DA_pos 上升沿触发一次，并消耗已归因资格迹）
            da_pos_active = (
                self.da_pos_id >= 0
                and (self.da_pos_id in fired_set)
                and self.surprise_trace < _TRACE_THRESH
            )
            if (
                da_pos_active
                and self.lr_reward > 0.0
                and self.da_pos_adapt_trace < _TRACE_THRESH
            ):
                active_groups = set(
                    int(self.group_ids[k]) for k in range(self.n_edges) if self.e[k] > self.e_gate
                )
                if active_groups:
                    w_before = self.w.copy()
                    meta_mult = (
                        1.0 + self.meta_gain * max(0.0, self.meta_u - self.meta_u_thresh)
                        if self.meta_gain > 0.0
                        else 1.0
                    )
                    for k in range(self.n_edges):
                        if int(self.group_ids[k]) not in active_groups:
                            continue
                        if self.e[k] > self.e_gate:
                            self.w[k] = float(np.clip(self.w[k] + self.lr_reward * meta_mult * self.e[k], self.w_min, self.w_max))
                    if self.w_decay > 0.0:
                        self.w = np.clip(self.w + self.w_decay * (self.w_homeo - self.w), self.w_min, self.w_max)
                    if self.meta_gain > 0.0:
                        self.meta_u_history.append((int(t), round(float(self.meta_u), 4)))
                        self.meta_u *= self.meta_u_rew_decay
                    fired_ks = [k for k in range(self.n_edges) if int(self.group_ids[k]) in active_groups and self.e[k] > self.e_gate]
                    self._on_plastic_event(t, "da_pos", fired_ks, meta_mult)
                    for k in range(self.n_edges):
                        if int(self.group_ids[k]) in active_groups:
                            self.e[k] = 0.0
                    if not np.allclose(self.w, w_before):
                        self.total_plastic_updates += 1
                        self.w_history.append((int(t), [round(float(x), 4) for x in self.w]))
            if da_pos_active:
                self.da_pos_adapt_trace = 1.0

    def _on_plastic_event(self, t: int, kind: str, active_ks: Sequence[int], meta_mult: float) -> None:
        """子类扩展钩子（v0.13 HRM+CTM 慢层同步巩固使用，基类为空操作）。"""
        return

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
    p97_d3 = isa.node("P97.D3")
    cands = [
        int(W_csr.indices[k])
        for k in range(a, b)
        if abs(float(W_csr.data[k]) - 60.0) < 1e-6 and int(W_csr.indices[k]) != p97_d3
    ]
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


def build_prl3_vol_v11_overlay(
    W_csr: Any,
    isa: Any,
    w_init: float = 5.00,
    w_min: float = 1.50,
    w_max: float = 8.50,
    w_decay: float = 0.04,
    w_homeo: float = 4.50,
    lr_punish: float = 0.42,
    lr_rebound: float = 0.08,
    lr_reward: float = 0.35,
    lateral_beta: float = 0.90,
    syn_noise_std: float = 0.65,
    syn_noise_seed: int = 0,
    meta_gain: float = 6.0,
    tau_meta_u: float = 1500.0,
    meta_u_inc: float = 0.45,
    meta_u_rew_decay: float = 0.70,
    meta_u_thresh: float = 0.30,
    plasticity_enabled: bool = True,
) -> SparsePlasticOverlay:
    """构建 v0.11 非平稳波动率自适应章鱼胺（OA）元可塑性 3 边覆盖层（router=None, rules=[]）。"""
    set_a = _find_unique_set_node(W_csr, isa, "P93.SA")
    set_b = _find_unique_set_node(W_csr, isa, "P93.SB")
    set_c = _find_unique_set_node(W_csr, isa, "P93.SC")
    specs = [
        PlasticEdgeSpec("P90.S0", set_a, "P93.SetA(PRLV)", w_init=w_init, post_monitor_sym="P93.SA", group_id=0),
        PlasticEdgeSpec("P90.S0", set_b, "P93.SetB(PRLV)", w_init=w_init, post_monitor_sym="P93.SB", group_id=0),
        PlasticEdgeSpec("P90.S0", set_c, "P93.SetC(PRLV)", w_init=w_init, post_monitor_sym="P93.SC", group_id=0),
    ]
    return SparsePlasticOverlay(
        edge_specs=specs,
        da_neg_sym="P95.W",
        da_gate_sym="P95.S1",
        da_pos_sym="P92.Fall",
        da_inhib_syms=("P92.Fall",),
        inhib_win=22,
        inject_inhib_syms=("P93.SA", "P93.SB", "P93.SC", "P92.Fall"),
        inject_inhib_win=34,
        surprise_win=24,
        tau_e=45.0,
        tau_pre=25.0,
        lr=0.0,
        lr_ltd=0.0,
        lr_punish=lr_punish,
        lr_rebound=lr_rebound,
        lr_reward=lr_reward,
        lateral_beta=lateral_beta,
        da_adapt_win=26,
        w_min=w_min,
        w_max=w_max,
        w_decay=w_decay,
        w_homeo=w_homeo,
        syn_noise_std=syn_noise_std,
        syn_noise_seed=syn_noise_seed,
        meta_gain=meta_gain,
        tau_meta_u=tau_meta_u,
        meta_u_inc=meta_u_inc,
        meta_u_rew_decay=meta_u_rew_decay,
        meta_u_thresh=meta_u_thresh,
        e_gate=0.45,
        e_max=3.0,
        mode="causal_wta",
        plasticity_enabled=plasticity_enabled,
    )


class HRMCTMPlasticOverlay(SparsePlasticOverlay):
    """v0.13 HRM 双时间尺度层级（f_L 快 γ-lobe + f_H 慢 α/β-lobe）+ CTM 连续共发放同步覆盖层。

    生物学同构（移植自 evo-mind v0.6–v1.0）：
    - 快通路 `w` (f_L, 3 条 E→E 边): 高学习率 + 章鱼胺波动率调制，负责快速试错与易变期敏捷切换。
    - 慢通路 `w_slow` (f_H, 3 条平行 E→E 边, 严格 >= 0 符合 Dale 定律): ~5x 慢速巩固先验，
      仅由 CTM 连续共发放同步迹 `sync_pos` / `sync_neg`（连续指数 ODE，τ_sync=240 ticks ≈ 4 试次，
      零离散时钟）门控：
        * 单次 25% 噪声误惩罚仅产生 `sync_neg ≈ 1.0 < 1.35`，不破坏慢层先验 → 大幅压低噪声误切率；
        * 真实反转期连续 ≥2 次惩罚使 `sync_neg ≈ 1.78 >= 1.35`，快速清空旧慢先验；
        * 稳定期连续 ≥2 次奖赏使 `sync_pos ≈ 1.78 >= 1.35`，锁固真实最优臂；
        * 易变期高章鱼胺 `meta_u` 生理性衰减慢先验相对权重 `1/(1 + slow_vol_attenuation * excess)`，
          将控制权无缝交还快层 f_L。
    """

    def __init__(
        self,
        *args: Any,
        enable_slow_hrm: bool = True,
        enable_ctm_sync: bool = True,
        tau_sync: float = 240.0,
        sync_pos_thresh: float = 1.35,
        sync_neg_thresh: float = 1.35,
        lr_slow_pos: float = 1.20,
        lr_slow_neg: float = 1.60,
        lr_slow_other_decay: float = 0.65,
        w_slow_max: float = 2.40,
        slow_vol_attenuation: float = 4.0,
        tau_w_slow: float = 4000.0,
        damb_vol_gain: float = 10.0,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.enable_slow_hrm = bool(enable_slow_hrm)
        self.enable_ctm_sync = bool(enable_ctm_sync)
        self.tau_sync = float(tau_sync)
        self.decay_sync = math.exp(-1.0 / max(1.0, self.tau_sync))
        self.sync_pos_thresh = float(sync_pos_thresh)
        self.sync_neg_thresh = float(sync_neg_thresh)
        self.lr_slow_pos = float(lr_slow_pos)
        self.lr_slow_neg = float(lr_slow_neg)
        self.lr_slow_other_decay = float(lr_slow_other_decay)
        self.w_slow_max = float(w_slow_max)
        self.slow_vol_attenuation = float(slow_vol_attenuation)
        self.tau_w_slow = float(tau_w_slow)
        self.damb_vol_gain = float(damb_vol_gain)

        self.w_slow = np.zeros(self.n_edges, dtype=np.float64)
        self.sync_pos = np.zeros(self.n_edges, dtype=np.float64)
        self.sync_neg = np.zeros(self.n_edges, dtype=np.float64)
        self.total_slow_updates = 0

    @property
    def biological_n_edges(self) -> int:
        return self.n_edges * 2 if self.enable_slow_hrm else self.n_edges

    def reset(self, isa: Any) -> None:
        super().reset(isa)
        self.w_slow = np.zeros(self.n_edges, dtype=np.float64)
        self.sync_pos = np.zeros(self.n_edges, dtype=np.float64)
        self.sync_neg = np.zeros(self.n_edges, dtype=np.float64)
        self.total_slow_updates = 0

    def _effective_weights(self) -> np.ndarray:
        base = self.w.copy()
        if self.enable_slow_hrm:
            vol_excess = max(0.0, self.meta_u - self.meta_u_thresh) if self.meta_gain > 0.0 else 0.0
            slow_gate = 1.0 / (1.0 + self.slow_vol_attenuation * vol_excess)
            base = base + slow_gate * self.w_slow
        if self.syn_noise_std > 0.0:
            self.ou_noise = (
                self.ou_decay * self.ou_noise
                + self.ou_scale * self._syn_rng.normal(0.0, self.syn_noise_std, size=self.n_edges)
            )
            base = np.maximum(0.0, base + self.ou_noise)
        if self.lateral_beta <= 0.0 or self.n_edges <= 1:
            return base
        w_eff = base.copy()
        for k in range(self.n_edges):
            g = self.group_ids[k]
            others = [base[j] for j in range(self.n_edges) if j != k and self.group_ids[j] == g]
            if others:
                w_eff[k] = max(0.0, base[k] - self.lateral_beta * max(others))
        return w_eff

    def on_step(self, t: int, fired_ids: np.ndarray) -> None:
        self.sync_pos *= self.decay_sync
        self.sync_neg *= self.decay_sync
        if self.enable_slow_hrm and np.any(self.w_slow > 0.0):
            # 连续 DAMB/章鱼胺主动遗忘 ODE：稳定期极慢保持（τ=4000 ticks），易变期加速清除陈旧慢先验，防止跨阶段僵尸复活
            vol_excess = max(0.0, self.meta_u - self.meta_u_thresh) if self.meta_gain > 0.0 else 0.0
            decay_slow = math.exp(-(1.0 + self.damb_vol_gain * vol_excess) / max(1.0, self.tau_w_slow))
            self.w_slow *= decay_slow
        super().on_step(t, fired_ids)
        if np.any(self.w_slow < 0.0):
            self.dale_violations += int(np.sum(self.w_slow < 0.0))

    def _on_plastic_event(self, t: int, kind: str, active_ks: Sequence[int], meta_mult: float) -> None:
        if not active_ks:
            return
        w_slow_before = self.w_slow.copy()
        vol_excess = max(0.0, self.meta_u - self.meta_u_thresh) if self.meta_gain > 0.0 else 0.0
        slow_gate = 1.0 / (1.0 + self.slow_vol_attenuation * vol_excess)
        if kind == "da_pos":
            for k in active_ks:
                self.sync_pos[k] = min(3.0, self.sync_pos[k] + 1.0)
                self.sync_neg[k] *= 0.35
                if self.enable_slow_hrm:
                    raw_drive = (self.sync_pos[k] - self.sync_pos_thresh) if self.enable_ctm_sync else 0.70
                    pos_drive = raw_drive * slow_gate
                    if pos_drive > 0.0:
                        self.w_slow[k] = float(np.clip(self.w_slow[k] + self.lr_slow_pos * pos_drive, 0.0, self.w_slow_max))
                        g = int(self.group_ids[k])
                        for j in range(self.n_edges):
                            if j != k and int(self.group_ids[j]) == g:
                                self.w_slow[j] = float(
                                    np.clip(self.w_slow[j] - self.lr_slow_other_decay * pos_drive, 0.0, self.w_slow_max)
                                )
        elif kind == "da_neg":
            for k in active_ks:
                self.sync_neg[k] = min(3.0, self.sync_neg[k] + 1.0)
                self.sync_pos[k] *= 0.65
                if self.enable_slow_hrm:
                    neg_drive = (self.sync_neg[k] - self.sync_neg_thresh) if self.enable_ctm_sync else 0.70
                    if neg_drive > 0.0:
                        self.w_slow[k] = float(
                            np.clip(self.w_slow[k] - self.lr_slow_neg * meta_mult * neg_drive, 0.0, self.w_slow_max)
                        )
        if not np.allclose(self.w_slow, w_slow_before):
            self.total_slow_updates += 1

    def l1_norm(self) -> float:
        return float(np.sum(np.abs(self.w)) + np.sum(np.abs(self.w_slow)))

    def summary(self) -> Dict[str, Any]:
        s = super().summary()
        s.update({
            "hrm_ctm": True,
            "enable_slow_hrm": self.enable_slow_hrm,
            "enable_ctm_sync": self.enable_ctm_sync,
            "biological_n_edges": self.biological_n_edges,
            "total_slow_updates": self.total_slow_updates,
            "final_w_slow": {
                f"{e.pre_sym}->{e.post_label}[HRM_Slow]": round(float(wv), 4)
                for e, wv in zip(self.edge_specs, self.w_slow)
            },
        })
        return s


def build_unified_v13_hrm_ctm_overlay(
    W_csr: Any,
    isa: Any,
    syn_noise_seed: int = 0,
    enable_slow_hrm: bool = True,
    enable_ctm_sync: bool = True,
    enable_commit_context_gate: bool = True,
    enable_prl_fault_shunt: bool = True,
    ltm_enabled: bool = True,
    causal_enabled: bool = True,
    prl_plasticity_enabled: bool = True,
) -> CompositePlasticOverlay:
    """构建 v0.13 统一多任务 HRM+CTM 28 边纯神经覆盖层（22 边 Diag + 3 边快 f_L + 3 边慢 f_H）。"""
    v12 = build_unified_v12_multitask_overlay(
        W_csr,
        isa,
        syn_noise_seed=syn_noise_seed,
        enable_commit_context_gate=enable_commit_context_gate,
        enable_prl_fault_shunt=enable_prl_fault_shunt,
        ltm_enabled=ltm_enabled,
        causal_enabled=causal_enabled,
        prl_plasticity_enabled=prl_plasticity_enabled,
    )
    set_a = _find_unique_set_node(W_csr, isa, "P93.SA")
    set_b = _find_unique_set_node(W_csr, isa, "P93.SB")
    set_c = _find_unique_set_node(W_csr, isa, "P93.SC")
    fault_shunts = ("P92.F1", "P92.F2", "P92.F3") if enable_prl_fault_shunt else ()
    inject_shunts = ("P93.SA", "P93.SB", "P93.SC", "P92.Fall")
    prl_specs = [
        PlasticEdgeSpec("P90.S0", set_a, "P93.SetA(PRL)", w_init=5.00, pre_inhib_syms=fault_shunts, post_monitor_sym="P93.SA", group_id=0),
        PlasticEdgeSpec("P90.S0", set_b, "P93.SetB(PRL)", w_init=5.00, pre_inhib_syms=fault_shunts, post_monitor_sym="P93.SB", group_id=0),
        PlasticEdgeSpec("P90.S0", set_c, "P93.SetC(PRL)", w_init=5.00, pre_inhib_syms=fault_shunts, post_monitor_sym="P93.SC", group_id=0),
    ]
    prl3_hrm = HRMCTMPlasticOverlay(
        edge_specs=prl_specs,
        da_neg_sym="P95.W",
        da_gate_sym="P95.S1",
        da_pos_sym="P92.Fall",
        da_inhib_syms=("P92.Fall",),
        inhib_win=22,
        inject_inhib_syms=inject_shunts,
        inject_inhib_win=34,
        surprise_win=24,
        tau_e=45.0,
        tau_pre=25.0,
        lr=0.0,
        lr_ltd=0.0,
        lr_punish=0.42,
        lr_rebound=0.08,
        lr_reward=0.35,
        lateral_beta=0.90,
        da_adapt_win=26,
        w_min=1.50,
        w_max=8.50,
        w_decay=0.04,
        w_homeo=4.50,
        syn_noise_std=0.65,
        syn_noise_seed=syn_noise_seed,
        meta_gain=6.0,
        tau_meta_u=1500.0,
        meta_u_inc=0.45,
        meta_u_rew_decay=0.70,
        meta_u_thresh=0.30,
        e_gate=0.45,
        e_max=3.0,
        tau_pre_inhib=60.0 if enable_prl_fault_shunt else 0.0,
        mode="causal_wta",
        plasticity_enabled=prl_plasticity_enabled,
        enable_slow_hrm=enable_slow_hrm,
        enable_ctm_sync=enable_ctm_sync,
    )
    return CompositePlasticOverlay([
        ("reflex_commit", v12.get("reflex_commit")),
        ("reflex_repair", v12.get("reflex_repair")),
        ("reflex_escalate", v12.get("reflex_escalate")),
        ("rpe_ltm", v12.get("rpe_ltm")),
        ("causal_wta", v12.get("causal_wta")),
        ("prl3_meta", prl3_hrm),
    ])



def build_unified_v12_multitask_overlay(
    W_csr: Any,
    isa: Any,
    syn_noise_seed: int = 0,
    enable_commit_context_gate: bool = True,
    enable_prl_fault_shunt: bool = True,
    ltm_enabled: bool = True,
    causal_enabled: bool = True,
    prl_plasticity_enabled: bool = True,
) -> CompositePlasticOverlay:
    """构建 v0.12 统一多任务纯神经 25 边覆盖层（router=None, rules=[], watchdogs=[]）。

    在同一只读 166k FlyWire 连接组（MD5 锁定不变）上无任务开关、无参数切换地同时挂载：
      - v0.9 零规则多故障诊断 + 因果发现与双反转通路（22 边）：
          `reflex_commit` (1 边，慢速故障语境易化门控 `P92.F1|F2|F3`，τ=55ms 漏积分阈值 1.10)
          `reflex_repair` (3 边) + `reflex_escalate` (6 边) + `rpe_ltm` (6 边) + `causal_wta` (6 边)
      - v0.11 非平稳波动率自适应章鱼胺元可塑性通路 `prl3_meta`（3 边）：
          `P90.S0 -> P93.SetA/B/C`，受故障感官 `P92.F1/F2/F3` 与 `P92.Fall` 局域突触前分流抑制。
    总计 25 条严格 Dale-safe E→E 边（远低于 256 上限），全连续神经化学衰减迹，零离散时钟。
    """
    v09 = build_zero_rule_v09_overlay(
        W_csr,
        isa,
        ltm_enabled=ltm_enabled,
        causal_enabled=causal_enabled,
    )
    set_p90 = _find_unique_set_node(W_csr, isa, "P90.S0")
    if enable_commit_context_gate:
        reflex_commit = SparsePlasticOverlay(
            edge_specs=[
                PlasticEdgeSpec(
                    "P92.Fall",
                    set_p90,
                    "P90.Set0",
                    w_init=2.0,
                    pre_inhib_syms=("P90.S0",),
                    pre_any_gate_syms=("P92.F1", "P92.F2", "P92.F3"),
                ),
            ],
            inject_inhib_syms=("P90.S0",),
            inject_inhib_win=36,
            tau_any_gate=55.0,
            any_gate_thresh=1.10,
            plasticity_enabled=False,
        )
    else:
        reflex_commit = v09.get("reflex_commit")

    set_a = _find_unique_set_node(W_csr, isa, "P93.SA")
    set_b = _find_unique_set_node(W_csr, isa, "P93.SB")
    set_c = _find_unique_set_node(W_csr, isa, "P93.SC")
    fault_shunts = ("P92.F1", "P92.F2", "P92.F3") if enable_prl_fault_shunt else ()
    inject_shunts = ("P93.SA", "P93.SB", "P93.SC", "P92.Fall")
    prl_specs = [
        PlasticEdgeSpec("P90.S0", set_a, "P93.SetA(PRL)", w_init=5.00, pre_inhib_syms=fault_shunts, post_monitor_sym="P93.SA", group_id=0),
        PlasticEdgeSpec("P90.S0", set_b, "P93.SetB(PRL)", w_init=5.00, pre_inhib_syms=fault_shunts, post_monitor_sym="P93.SB", group_id=0),
        PlasticEdgeSpec("P90.S0", set_c, "P93.SetC(PRL)", w_init=5.00, pre_inhib_syms=fault_shunts, post_monitor_sym="P93.SC", group_id=0),
    ]
    prl3_meta = SparsePlasticOverlay(
        edge_specs=prl_specs,
        da_neg_sym="P95.W",
        da_gate_sym="P95.S1",
        da_pos_sym="P92.Fall",
        da_inhib_syms=("P92.Fall",),
        inhib_win=22,
        inject_inhib_syms=inject_shunts,
        inject_inhib_win=34,
        surprise_win=24,
        tau_e=45.0,
        tau_pre=25.0,
        lr=0.0,
        lr_ltd=0.0,
        lr_punish=0.42,
        lr_rebound=0.08,
        lr_reward=0.35,
        lateral_beta=0.90,
        da_adapt_win=26,
        w_min=1.50,
        w_max=8.50,
        w_decay=0.04,
        w_homeo=4.50,
        syn_noise_std=0.65,
        syn_noise_seed=syn_noise_seed,
        meta_gain=6.0,
        tau_meta_u=1500.0,
        meta_u_inc=0.45,
        meta_u_rew_decay=0.70,
        meta_u_thresh=0.30,
        e_gate=0.45,
        e_max=3.0,
        tau_pre_inhib=60.0 if enable_prl_fault_shunt else 0.0,
        mode="causal_wta",
        plasticity_enabled=prl_plasticity_enabled,
    )
    return CompositePlasticOverlay([
        ("reflex_commit", reflex_commit),
        ("reflex_repair", v09.get("reflex_repair")),
        ("reflex_escalate", v09.get("reflex_escalate")),
        ("rpe_ltm", v09.get("rpe_ltm")),
        ("causal_wta", v09.get("causal_wta")),
        ("prl3_meta", prl3_meta),
    ])


class CompositePlasticOverlay:
    """v0.8 复合稀疏三因子覆盖层：在同一只读 166k 连接组上正交挂载多个 Dale-safe E→E 子覆盖层。

    总边数严格受限于 MAX_EDGES=256（v0.8 仅用 6 + 6 = 12 条边），所有子覆盖层均使用连续神经化学衰减迹。
    """

    MAX_EDGES = 256

    def __init__(self, overlays: Sequence[Tuple[str, SparsePlasticOverlay]]):
        self.overlays: Tuple[Tuple[str, SparsePlasticOverlay], ...] = tuple(overlays)
        total_edges = sum(ov.n_edges for _, ov in self.overlays)
        if total_edges > self.MAX_EDGES:
            raise ValueError(f"Composite overlay edge count {total_edges} exceeds MAX_EDGES={self.MAX_EDGES}")
        self.n_edges = total_edges

    @property
    def dale_violations(self) -> int:
        return sum(ov.dale_violations for _, ov in self.overlays)

    @property
    def total_plastic_updates(self) -> int:
        return sum(ov.total_plastic_updates for _, ov in self.overlays)

    @property
    def total_ltd_updates(self) -> int:
        return sum(ov.total_ltd_updates for _, ov in self.overlays)

    def reset(self, isa: Any) -> None:
        for _, ov in self.overlays:
            ov.reset(isa)

    def inject_before_step(self, t: int, fb: Any, gain: float) -> None:
        for _, ov in self.overlays:
            ov.inject_before_step(t, fb, gain)

    def on_step(self, t: int, fired_ids: np.ndarray) -> None:
        for _, ov in self.overlays:
            ov.on_step(t, fired_ids)

    def l1_norm(self) -> float:
        return float(sum(ov.l1_norm() for _, ov in self.overlays))

    def get(self, name: str) -> SparsePlasticOverlay:
        for n, ov in self.overlays:
            if n == name:
                return ov
        raise KeyError(name)

    def summary(self) -> Dict[str, Any]:
        return {
            "composite": True,
            "n_edges": self.n_edges,
            "continuous_traces_only": True,
            "l1_norm": round(self.l1_norm(), 4),
            "dale_violations": self.dale_violations,
            "total_plastic_updates": self.total_plastic_updates,
            "total_ltd_updates": self.total_ltd_updates,
            "sub_overlays": {name: ov.summary() for name, ov in self.overlays},
        }


def build_unified_v08_overlay(
    W_csr: Any,
    isa: Any,
    w_init_ab: Tuple[float, float] = (1.50, 1.00),
    w_init_ac: Tuple[float, float] = (1.50, 1.00),
    w_init_bc: Tuple[float, float] = (1.50, 1.00),
    lr_ltm: float = 0.20,
    lr_ltd: float = 2.60,
    lr_punish: float = 2.00,
    lr_rebound: float = 1.60,
    lateral_beta: float = 1.00,
    ltm_enabled: bool = True,
    causal_enabled: bool = True,
) -> CompositePlasticOverlay:
    """构建 v0.8 统一 12 边 Dale-safe 覆盖层（6 边单故障选择性 LTM/遗忘 + 6 边全三对双故障因果仲裁）。

    物理正交性：
    - `rpe_ltm`（6 边）：`P92.F{1,2,3} -> P91.Set{A,B}`，仅在单故障态活跃（双故障态 P92.F* 全静默）。
    - `causal_wta`（6 边，3 竞争组）：
        * Group 0 (AB 双故障): `P92.SC [shunted by SA|SB] -> P93.SetA / P93.SetB`
        * Group 1 (AC 双故障): `P92.SB [shunted by SA|SC] -> P93.SetA / P93.SetC`
        * Group 2 (BC 双故障): `P92.SA [shunted by SB|SC] -> P93.SetB / P93.SetC`
      仅在对应双故障态活跃（单故障或全健康态被局域分流抑制关闭）。
    """
    rpe_ltm = build_p92_to_p91_overlay(
        W_csr,
        isa,
        lr=lr_ltm,
        lr_ltd=lr_ltd,
        plasticity_enabled=ltm_enabled,
    )

    set_a = _find_unique_set_node(W_csr, isa, "P93.SA")
    set_b = _find_unique_set_node(W_csr, isa, "P93.SB")
    set_c = _find_unique_set_node(W_csr, isa, "P93.SC")

    causal_specs = [
        # Group 0: AB dual fault (A=0, B=0, C=1)
        PlasticEdgeSpec("P92.SC", set_a, "P93.SetA(AB)", w_init=float(w_init_ab[0]), pre_inhib_syms=("P92.SA", "P92.SB"), post_monitor_sym="P93.SA", group_id=0),
        PlasticEdgeSpec("P92.SC", set_b, "P93.SetB(AB)", w_init=float(w_init_ab[1]), pre_inhib_syms=("P92.SA", "P92.SB"), post_monitor_sym="P93.SB", group_id=0),
        # Group 1: AC dual fault (A=0, C=0, B=1)
        PlasticEdgeSpec("P92.SB", set_a, "P93.SetA(AC)", w_init=float(w_init_ac[0]), pre_inhib_syms=("P92.SA", "P92.SC"), post_monitor_sym="P93.SA", group_id=1),
        PlasticEdgeSpec("P92.SB", set_c, "P93.SetC(AC)", w_init=float(w_init_ac[1]), pre_inhib_syms=("P92.SA", "P92.SC"), post_monitor_sym="P93.SC", group_id=1),
        # Group 2: BC dual fault (B=0, C=0, A=1)
        PlasticEdgeSpec("P92.SA", set_b, "P93.SetB(BC)", w_init=float(w_init_bc[0]), pre_inhib_syms=("P92.SB", "P92.SC"), post_monitor_sym="P93.SB", group_id=2),
        PlasticEdgeSpec("P92.SA", set_c, "P93.SetC(BC)", w_init=float(w_init_bc[1]), pre_inhib_syms=("P92.SB", "P92.SC"), post_monitor_sym="P93.SC", group_id=2),
    ]
    causal_wta = SparsePlasticOverlay(
        edge_specs=causal_specs,
        da_neg_sym="P95.W",
        da_gate_sym="P95.S1",
        da_pos_sym="P92.Fall",
        da_inhib_syms=("P92.Fall", "P90.S0"),
        inhib_win=30,
        inject_inhib_syms=("P93.SA", "P93.SB", "P93.SC", "P91.Z", "P90.S0"),
        inject_inhib_win=34,
        surprise_win=40,
        tau_e=45.0,
        tau_pre=25.0,
        lr=0.0,
        lr_ltd=0.0,
        lr_punish=lr_punish,
        lr_rebound=lr_rebound,
        lr_reward=0.0,
        lateral_beta=lateral_beta,
        da_adapt_win=36,
        w_max=2.0,
        e_gate=0.50,
        e_max=3.0,
        mode="causal_wta",
        plasticity_enabled=causal_enabled,
    )
    return CompositePlasticOverlay([("rpe_ltm", rpe_ltm), ("causal_wta", causal_wta)])


def build_zero_rule_v09_overlay(
    W_csr: Any,
    isa: Any,
    w_init_ab: Tuple[float, float] = (1.50, 1.00),
    w_init_ac: Tuple[float, float] = (1.50, 1.00),
    w_init_bc: Tuple[float, float] = (1.50, 1.00),
    lr_ltm: float = 0.20,
    lr_ltd: float = 2.60,
    lr_punish: float = 2.00,
    lr_rebound: float = 1.60,
    lateral_beta: float = 1.00,
    ltm_enabled: bool = True,
    causal_enabled: bool = True,
) -> CompositePlasticOverlay:
    """构建 v0.9 零规则纯神经闭环覆盖层（router=None, rules=[], watchdogs=[]）。

    总计仅 22 条严格 Dale-safe E→E 边（远低于 256 上限），彻底删除全部 7 条 WorkflowRouter 规则与 WD_COMMIT：
    - `reflex_commit` (1 边): `P92.Fall -> P90.Set0`
    - `reflex_repair` (3 边): `P92.F{1,2,3} [局域分流抑制] -> P93.Set{A,B,C}`
    - `reflex_escalate` (6 边): `P92.F{1,2,3} [P95.W & P95.S1 易化门控] -> P91.Set{A,B}`
    - `rpe_ltm` (6 边): 单故障选择性 LTM + DAMB 主动遗忘
    - `causal_wta` (6 边): 全三对双故障（AB/AC/BC）因果前置发现与在线极性反转
    """
    set_p90 = _find_unique_set_node(W_csr, isa, "P90.S0")
    set_p91_a = _find_unique_set_node(W_csr, isa, "P91.SA")
    set_p91_b = _find_unique_set_node(W_csr, isa, "P91.SB")
    set_p93_a = _find_unique_set_node(W_csr, isa, "P93.SA")
    set_p93_b = _find_unique_set_node(W_csr, isa, "P93.SB")
    set_p93_c = _find_unique_set_node(W_csr, isa, "P93.SC")

    reflex_commit = SparsePlasticOverlay(
        edge_specs=[
            PlasticEdgeSpec("P92.Fall", set_p90, "P90.Set0", w_init=2.0, pre_inhib_syms=("P90.S0",)),
        ],
        inject_inhib_syms=("P90.S0",),
        inject_inhib_win=36,
        plasticity_enabled=False,
    )
    reflex_repair = SparsePlasticOverlay(
        edge_specs=[
            PlasticEdgeSpec("P92.F1", set_p93_a, "P93.SetA(F1)", w_init=1.6, pre_inhib_syms=("P92.SA", "P92.Fall", "P95.S1", "P91.Z", "P93.SA", "P90.S0")),
            PlasticEdgeSpec("P92.F2", set_p93_b, "P93.SetB(F2)", w_init=1.6, pre_inhib_syms=("P92.SB", "P92.Fall", "P95.S1", "P91.Z", "P93.SB", "P90.S0")),
            PlasticEdgeSpec("P92.F3", set_p93_c, "P93.SetC(F3)", w_init=1.6, pre_inhib_syms=("P92.SC", "P92.Fall", "P95.S1", "P91.Z", "P93.SC", "P90.S0")),
        ],
        inject_inhib_syms=("P93.SA", "P93.SB", "P93.SC", "P91.Z", "P90.S0"),
        inject_inhib_win=34,
        tau_pre=25.0,
        pre_trace_gate=1.55,
        plasticity_enabled=False,
    )
    reflex_escalate = SparsePlasticOverlay(
        edge_specs=[
            PlasticEdgeSpec("P92.F1", set_p91_a, "P91.SetA(ESC1)", w_init=2.0, pre_inhib_syms=("P92.SA", "P92.Fall", "P91.Z", "P90.S0"), pre_gate_syms=("P95.W", "P95.S1")),
            PlasticEdgeSpec("P92.F1", set_p91_b, "P91.SetB(ESC1)", w_init=2.0, pre_inhib_syms=("P92.SA", "P92.Fall", "P91.Z", "P90.S0"), pre_gate_syms=("P95.W", "P95.S1")),
            PlasticEdgeSpec("P92.F2", set_p91_a, "P91.SetA(ESC2)", w_init=2.0, pre_inhib_syms=("P92.SB", "P92.Fall", "P91.Z", "P90.S0"), pre_gate_syms=("P95.W", "P95.S1")),
            PlasticEdgeSpec("P92.F2", set_p91_b, "P91.SetB(ESC2)", w_init=2.0, pre_inhib_syms=("P92.SB", "P92.Fall", "P91.Z", "P90.S0"), pre_gate_syms=("P95.W", "P95.S1")),
            PlasticEdgeSpec("P92.F3", set_p91_a, "P91.SetA(ESC3)", w_init=2.0, pre_inhib_syms=("P92.SC", "P92.Fall", "P91.Z", "P90.S0"), pre_gate_syms=("P95.W", "P95.S1")),
            PlasticEdgeSpec("P92.F3", set_p91_b, "P91.SetB(ESC3)", w_init=2.0, pre_inhib_syms=("P92.SC", "P92.Fall", "P91.Z", "P90.S0"), pre_gate_syms=("P95.W", "P95.S1")),
        ],
        inject_inhib_syms=("P93.SA", "P93.SB", "P93.SC", "P91.Z", "P90.S0"),
        inject_inhib_win=34,
        plasticity_enabled=False,
    )

    v08 = build_unified_v08_overlay(
        W_csr,
        isa,
        w_init_ab=w_init_ab,
        w_init_ac=w_init_ac,
        w_init_bc=w_init_bc,
        lr_ltm=lr_ltm,
        lr_ltd=lr_ltd,
        lr_punish=lr_punish,
        lr_rebound=lr_rebound,
        lateral_beta=lateral_beta,
        ltm_enabled=ltm_enabled,
        causal_enabled=causal_enabled,
    )
    rpe_ltm = v08.get("rpe_ltm")
    # 零规则模式下用 P90.S0（工单提交不应期）与 P91.Z（强力重置成功不应误触发 DAMB 遗忘）连续抑制迹保护 rpe_ltm
    rpe_ltm.inject_inhib_syms = ("P90.S0", "P91.Z")
    rpe_ltm.inject_inhib_ids = (int(isa.node("P90.S0")), int(isa.node("P91.Z")))
    rpe_ltm.inject_inhib_win = 32
    rpe_ltm.decay_inject_inhib = float(np.exp(np.log(_TRACE_THRESH) / 32.0))
    return CompositePlasticOverlay([
        ("reflex_commit", reflex_commit),
        ("reflex_repair", reflex_repair),
        ("reflex_escalate", reflex_escalate),
        ("rpe_ltm", rpe_ltm),
        ("causal_wta", v08.get("causal_wta")),
    ])


def build_prl3_v10_overlay(
    W_csr: Any,
    isa: Any,
    w_init: float = 5.00,
    w_min: float = 1.50,
    w_max: float = 8.50,
    w_decay: float = 0.04,
    w_homeo: float = 4.50,
    lr_punish: float = 0.65,
    lr_rebound: float = 0.15,
    lr_reward: float = 0.45,
    lateral_beta: float = 0.90,
    syn_noise_std: float = 0.80,
    syn_noise_seed: int = 0,
    plasticity_enabled: bool = True,
) -> SparsePlasticOverlay:
    """构建 v0.10 外部三臂概率反转学习（PRL-3）纯神经 3 边覆盖层（router=None, rules=[]）。

    仅 3 条严格 Dale-safe E→E 边（全对称初始权重 w_init）：
      - `P90.S0 (中性试次启动线索) -> P93.SetA / P93.SetB / P93.SetC`
    全部竞争由局域减法侧抑制（lateral_beta）+ 生理突触囊泡释放抖动（syn_noise_std）驱动；
    全部学习由相位 PPL1 温和厌恶 LTD（P95.W & P95.S1）+ 相位 PAM 惩罚豁免奖赏 LTP（P92.Fall）驱动。
    """
    set_a = _find_unique_set_node(W_csr, isa, "P93.SA")
    set_b = _find_unique_set_node(W_csr, isa, "P93.SB")
    set_c = _find_unique_set_node(W_csr, isa, "P93.SC")
    specs = [
        PlasticEdgeSpec("P90.S0", set_a, "P93.SetA(PRL)", w_init=w_init, post_monitor_sym="P93.SA", group_id=0),
        PlasticEdgeSpec("P90.S0", set_b, "P93.SetB(PRL)", w_init=w_init, post_monitor_sym="P93.SB", group_id=0),
        PlasticEdgeSpec("P90.S0", set_c, "P93.SetC(PRL)", w_init=w_init, post_monitor_sym="P93.SC", group_id=0),
    ]
    return SparsePlasticOverlay(
        edge_specs=specs,
        da_neg_sym="P95.W",
        da_gate_sym="P95.S1",
        da_pos_sym="P92.Fall",
        da_inhib_syms=("P92.Fall",),
        inhib_win=22,
        inject_inhib_syms=("P93.SA", "P93.SB", "P93.SC", "P92.Fall"),
        inject_inhib_win=34,
        surprise_win=24,
        tau_e=45.0,
        tau_pre=25.0,
        lr=0.0,
        lr_ltd=0.0,
        lr_punish=lr_punish,
        lr_rebound=lr_rebound,
        lr_reward=lr_reward,
        lateral_beta=lateral_beta,
        da_adapt_win=26,
        w_min=w_min,
        w_max=w_max,
        w_decay=w_decay,
        w_homeo=w_homeo,
        syn_noise_std=syn_noise_std,
        syn_noise_seed=syn_noise_seed,
        e_gate=0.45,
        e_max=3.0,
        mode="causal_wta",
        plasticity_enabled=plasticity_enabled,
    )



