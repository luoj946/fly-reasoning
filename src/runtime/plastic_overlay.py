"""v0.5a 稀疏三因子可塑突触覆盖层（SparsePlasticOverlay / ΔW_mb）。

严格遵守只读冻结连接组与戴尔定律（Dale's Law）：
- 不修改磁盘 `weights.npz`（MD5 100% 保持不变），所有增量突触电流通过 `fb.stimulate` 在步进前注入。
- 严格 E→E 兴奋性非负约束：`0.0 <= w <= w_max`（`<= 256` 条边，100% Dale-safe，0 符号翻转）。
- 使用 `np.add.at` 按唯一 `post_id` 聚合电流，规避 `flybrain 0.1.1` 中 `self.v[idx] += amount` 的重复索引覆盖问题。
- 离散时间三因子相位 RPE 可塑性：
    e_k(t) = exp(-1 / tau_e) * e_k(t-1) + pre_fired_k(t)        （突触前资格迹，带突发门控 e_gate 防单拍噪声误增强）
    DA_neg(t) = 1.0 iff (P95.W & P95.S1 同拍激活) 且未受校正/健康反馈抑制（P91.Z / P92.Fall / P90.S0）
    w_k(t) = clip(w_k(t-1) + lr * DA_neg(t) * max(0, e_k(t) - e_gate), 0.0, w_max)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PlasticEdgeSpec:
    """单条稀疏可塑 E→E 边规格（含可选局域突触前健康门控抑制源，如 P92.SA 抑制 P92.F1 通道）。"""
    pre_sym: str
    post_id: int
    post_label: str
    w_init: float = 0.0
    pre_inhib_sym: str = ""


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
        tau_e: float = 50.0,
        lr: float = 0.20,
        lr_ltd: float = 0.0,
        w_max: float = 2.4,
        e_gate: float = 1.05,
        e_max: float = 3.0,
        plasticity_enabled: bool = True,
    ):
        if len(edge_specs) > self.MAX_EDGES:
            raise ValueError(f"Plastic overlay edge count {len(edge_specs)} exceeds MAX_EDGES={self.MAX_EDGES}")
        if w_max < 0.0 or lr < 0.0 or lr_ltd < 0.0:
            raise ValueError("Dale-safe E->E overlay requires w_max >= 0, lr >= 0, lr_ltd >= 0")

        self.edge_specs = tuple(edge_specs)
        self.da_neg_sym = da_neg_sym
        self.da_gate_sym = da_gate_sym
        self.da_pos_sym = da_pos_sym
        self.da_inhib_syms = tuple(da_inhib_syms)
        self.inhib_win = int(inhib_win)
        self.inject_inhib_syms = tuple(inject_inhib_syms)
        self.inject_inhib_win = int(inject_inhib_win)
        self.tau_e = float(tau_e)
        self.decay_e = math.exp(-1.0 / max(1.0, self.tau_e))
        self.lr = float(lr)
        self.lr_ltd = float(lr_ltd)
        self.w_max = float(w_max)
        self.e_gate = float(e_gate)
        self.e_max = float(e_max)
        self.plasticity_enabled = bool(plasticity_enabled)

        self.n_edges = len(self.edge_specs)
        self.pre_ids = np.zeros(self.n_edges, dtype=np.int64)
        self.pre_inhib_ids = np.full(self.n_edges, -1, dtype=np.int64)
        self.post_ids = np.array([e.post_id for e in self.edge_specs], dtype=np.int64)
        uniq_posts, inv_idx = np.unique(self.post_ids, return_inverse=True)
        self.uniq_post_ids = uniq_posts.astype(np.int64)
        self.post_inv_idx = inv_idx.astype(np.int64)

        self.da_neg_id: int = -1
        self.da_gate_id: int = -1
        self.da_pos_id: int = -1
        self.da_inhib_ids: Tuple[int, ...] = ()
        self.inject_inhib_ids: Tuple[int, ...] = ()
        self.last_inhib_t: int = -10**9
        self.last_inject_inhib_t: int = -10**9
        self.last_surprise_t: int = -10**9

        self.w = np.array([max(0.0, min(self.w_max, float(e.w_init))) for e in self.edge_specs], dtype=np.float64)
        self.e = np.zeros(self.n_edges, dtype=np.float64)
        self.prev_pre_fired = np.zeros(self.n_edges, dtype=np.float64)
        self.total_inject_events = 0
        self.total_plastic_updates = 0
        self.total_ltd_updates = 0
        self.dale_violations = 0
        self.w_history: List[Tuple[int, List[float]]] = []

    def reset(self, isa: Any) -> None:
        self.pre_ids = np.array([isa.node(e.pre_sym) for e in self.edge_specs], dtype=np.int64)
        self.pre_inhib_ids = np.array(
            [isa.node(e.pre_inhib_sym) if e.pre_inhib_sym else -1 for e in self.edge_specs],
            dtype=np.int64,
        )
        self.da_neg_id = int(isa.node(self.da_neg_sym))
        self.da_gate_id = int(isa.node(self.da_gate_sym))
        self.da_pos_id = int(isa.node(self.da_pos_sym)) if self.da_pos_sym else -1
        self.da_inhib_ids = tuple(int(isa.node(s)) for s in self.da_inhib_syms)
        self.inject_inhib_ids = tuple(int(isa.node(s)) for s in self.inject_inhib_syms)
        self.last_inhib_t = -10**9
        self.last_inject_inhib_t = -10**9
        self.last_surprise_t = -10**9
        self.w = np.array([max(0.0, min(self.w_max, float(e.w_init))) for e in self.edge_specs], dtype=np.float64)
        self.e = np.zeros(self.n_edges, dtype=np.float64)
        self.prev_pre_fired = np.zeros(self.n_edges, dtype=np.float64)
        self.total_inject_events = 0
        self.total_plastic_updates = 0
        self.total_ltd_updates = 0
        self.dale_violations = 0
        self.w_history = []

    def inject_before_step(self, t: int, fb: Any, gain: float) -> None:
        """在 fb.step() 前按 1-tick 轴突延迟聚合注入增量突触电流（去重安全，受提交/重置不应期门控）。"""
        if self.n_edges == 0:
            return
        if (t - self.last_inject_inhib_t) <= self.inject_inhib_win:
            return
        edge_cur = self.prev_pre_fired * self.w * float(gain)
        if not np.any(edge_cur > 0.0):
            return
        agg = np.zeros(self.uniq_post_ids.size, dtype=np.float64)
        np.add.at(agg, self.post_inv_idx, edge_cur)
        for pid, cur in zip(self.uniq_post_ids, agg):
            if cur > 0.0:
                fb.stimulate(np.array([int(pid)], dtype=np.int64), float(cur))
                self.total_inject_events += 1

    def on_step(self, t: int, fired_ids: np.ndarray) -> None:
        """在 fb.step() 后更新资格迹与三因子相位 RPE 权重。"""
        if self.n_edges == 0:
            return
        fired_set = set(int(x) for x in fired_ids) if fired_ids.size > 0 else set()

        # 0. 相位反馈抑制（一旦校正动作 P91.Z 或健康确认 P92.Fall/P90.S0 触发，关闭惊讶可塑窗与交接期注入）
        if any(iid in fired_set for iid in self.da_inhib_ids):
            self.last_inhib_t = int(t)
        if any(iid in fired_set for iid in self.inject_inhib_ids):
            self.last_inject_inhib_t = int(t)

        # 1. 记录本拍突触前发放（受对应通道健康锁存器局域突触前分流抑制）并更新资格迹
        self.e *= self.decay_e
        for k in range(self.n_edges):
            inhib_nid = int(self.pre_inhib_ids[k])
            shunted = (inhib_nid >= 0) and (inhib_nid in fired_set)
            if (int(self.pre_ids[k]) in fired_set) and not shunted:
                self.prev_pre_fired[k] = 1.0
                self.e[k] = min(self.e_max, self.e[k] + 1.0)
            else:
                self.prev_pre_fired[k] = 0.0

        # 2. 戴尔定律实时审计
        if np.any(self.w < 0.0):
            self.dale_violations += int(np.sum(self.w < 0.0))

        # 3. 双向三因子相位 RPE 更新：
        #    (a) PPL1 DA_neg (P95.W & P95.S1) -> LTP 增强
        #    (b) PAM/DAMB DA_pos (P92.Fall 且近期无 P95.S1 惊讶) -> LTD 稳态遗忘/消退
        if not self.plasticity_enabled:
            return
        if self.da_gate_id in fired_set:
            self.last_surprise_t = int(t)

        # (a) LTP
        if self.lr > 0.0 and (t - self.last_inhib_t) > self.inhib_win:
            if (self.da_neg_id in fired_set) and (self.da_gate_id in fired_set):
                eff_e = np.maximum(0.0, self.e - self.e_gate)
                if np.any(eff_e > 0.0):
                    w_before = self.w.copy()
                    self.w = np.clip(self.w + self.lr * eff_e, 0.0, self.w_max)
                    if not np.allclose(self.w, w_before):
                        self.total_plastic_updates += 1
                        self.w_history.append((int(t), [round(float(x), 4) for x in self.w]))

        # (b) DAMB DA_pos LTD：当工单在无惊讶状态下健康解决（P92.Fall 发放且 P95.S1 近期静默），
        # 对带资格迹的已增强突触施加受控 LTD，实现生物学主动遗忘与在线反转探测
        if self.lr_ltd > 0.0 and self.da_pos_id >= 0 and (self.da_pos_id in fired_set):
            if (t - self.last_surprise_t) > 40 and np.any((self.w > 0.0) & (self.e > 0.22)):
                w_before = self.w.copy()
                eff_ltd = np.where(self.e > 0.22, self.e, 0.0)
                self.w = np.clip(self.w - self.lr_ltd * eff_ltd, 0.0, self.w_max)
                if not np.allclose(self.w, w_before):
                    self.total_ltd_updates += 1
                    self.w_history.append((int(t), [round(float(x), 4) for x in self.w]))

    def l1_norm(self) -> float:
        return float(np.sum(np.abs(self.w)))

    def summary(self) -> Dict[str, Any]:
        return {
            "n_edges": self.n_edges,
            "plasticity_enabled": self.plasticity_enabled,
            "lr": self.lr,
            "lr_ltd": self.lr_ltd,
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
    def _find_set_node(slot_sym: str) -> int:
        slot_nid = isa.node(slot_sym)
        a, b = int(W_csr.indptr[slot_nid]), int(W_csr.indptr[slot_nid + 1])
        cands = [int(W_csr.indices[k]) for k in range(a, b) if abs(float(W_csr.data[k]) - 60.0) < 1e-6]
        if len(cands) != 1:
            raise RuntimeError(f"Expected 1 Set node for {slot_sym}, got {cands}")
        return cands[0]

    set_a = _find_set_node("P91.SA")
    set_b = _find_set_node("P91.SB")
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
        da_neg_sym="P95.W",
        da_gate_sym="P95.S1",
        da_pos_sym="P92.Fall",
        da_inhib_syms=("P91.Z", "P92.Fall", "P90.S0"),
        inhib_win=inhib_win,
        tau_e=tau_e,
        lr=lr,
        lr_ltd=lr_ltd,
        w_max=w_max,
        e_gate=e_gate,
        plasticity_enabled=plasticity_enabled,
    )
