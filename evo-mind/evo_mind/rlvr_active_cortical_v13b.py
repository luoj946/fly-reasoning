"""evo-mind v1.3b: Stage 1b — Active-Conflict-Gated 96-Neuron Dale-Safe Cortical Sheet
+ PLSB Phase-Leading Momentum Lookahead + RWTA Post-Inhibitory Rebound.

直接针对 v1.3a (cdebcd8) 暴露的两大物理瓶颈做精准升级（严格 dale_violations == 0，零离散时钟，零外挂求解器）：
1. 活跃冲突门控图耦合（Active-Conflict-Gated Coupling）：
   - 替换 v1.3a 的静态全图邻接，仅沿当前处于报错/冲突状态的约束边（未满足子句 / 同色冲突边）传播
     非负行归一化 E/I 邻域电流，彻底消除已满足邻居在稠密多色图（queen8_8 / le450_5b）上的背景串扰。
2. 96 神经元双尺度皮层片（~95 KB）：f_L = 64 (48E / 16I) + f_H = 32 (24E / 8I)。
3. PLSB 一阶相位超前动量（Phase-Leading Lookahead）：
   - h_lead = clamp(h + tau_lead * (h - h_prev), 0, 1.5)，保持严格非负发放率（守恒 Dale 极性）同时加速越过鞍点。
4. RWTA 抑制后反跳内源迹（Post-Inhibitory Rebound）：
   - 由抑制性群体连续驱动缓慢反跳迹 u_reb（零离散计时器），形成内源性不应期与反跳逃逸。

统一零样本盲测（仅在合成 N=20 3-SAT 训练 180 轮，0 外部泄露）：
  1) 官方 UBC SATLIB uf50-218 (200) & uf100-430 (100)
  2) 官方 DIMACS COLOR02 9 张困难真实图（含 queen5..8, le450_5a/5b，精确 χ(G)，conflicts == 0）
  3) 红队 3-XORSAT 奇偶陷阱（N=20, N=30）
  4) 双因果消融（拔掉活跃图耦合 / 拔掉 PLSB+RWTA）+ 变异注入防作弊审计。
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlvr_external_dimacs_color_v11 import (
    graph_kcolor_verifier,
    load_dimacs_col,
    mutation_injection_audit as dimacs_mutation_audit,
)
from rlvr_graph_coupled_v13a import (
    GraphCoupledDaleHRMCTMSATBrain,
    generate_planted_3xorsat,
    rollout_3xorsat,
    rollout_kcolor_graph,
    rollout_sat_graph,
    xorsat_mutation_audit,
    xorsat_verifier_features,
)
from rlvr_sat import eval_classical_baselines, generate_hard_planted_3sat, verifier_step_features
from rlvr_sat_v06_hrm_ctm import DaleHRMCTMSATBrain, rollout_v06
from rlvr_sat_v07_goedel_selfplay import load_satlib_dimacs


class ActiveCorticalDaleBrain96(nn.Module):
    """96 神经元活跃冲突门控 + PLSB 超前动量 + RWTA 反跳严格戴尔定律皮层微脑。"""

    def __init__(
        self,
        n_in: int = 7,
        n_e_l: int = 48,
        n_i_l: int = 16,
        n_e_h: int = 24,
        n_i_h: int = 8,
        k_ticks: int = 3,
    ):
        super().__init__()
        self.n_in = n_in
        self.n_e_l = n_e_l
        self.n_i_l = n_i_l
        self.n_l = n_e_l + n_i_l  # 64

        self.n_e_h = n_e_h
        self.n_i_h = n_i_h
        self.n_h = n_e_h + n_i_h  # 32

        self.k_ticks = k_ticks
        self.n_sync_e = n_e_l // 2  # 24
        self.n_sync_i = n_i_l // 2  # 8

        def _ei_init(n_e: int, n_i: int, out_dim: int, base_e: float = -2.3, base_i: float = -1.2) -> torch.Tensor:
            w_e = torch.randn(n_e, out_dim) * 0.22 + base_e
            w_i = torch.randn(n_i, out_dim) * 0.22 + base_i
            return torch.cat([w_e, w_i], dim=0)

        # --- 快环 f_L 突触（严格 Dale） ---
        self.raw_w_in_l = nn.Parameter(torch.randn(n_in, self.n_l) * 0.30 - 0.85)
        self.raw_w_rec_l = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_l, -2.5, -1.3))
        self.raw_w_act_l = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_l, -2.5, -1.3))  # 活跃冲突门控邻域突触
        self.raw_w_glob_l = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_l, -2.9, -1.7))
        self.raw_w_h2l = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_l, -2.6, -1.5))
        self.raw_w_reb_l = nn.Parameter(torch.randn(n_i_l, self.n_l) * 0.25 - 2.4)    # RWTA 抑制后反跳突触 (>=0)
        self.bias_l = nn.Parameter(torch.zeros(self.n_l))

        # --- 慢环 f_H 突触（严格 Dale） ---
        self.raw_w_in_h = nn.Parameter(torch.randn(n_in, self.n_h) * 0.28 - 1.0)
        self.raw_w_l2h = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_h, -2.5, -1.3))
        self.raw_w_rec_h = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_h, -2.6, -1.4))
        self.raw_w_act_h = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_h, -2.7, -1.5))
        self.raw_w_glob_h = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_h, -2.9, -1.7))
        self.bias_h = nn.Parameter(torch.zeros(self.n_h))

        # --- PLSB 相位超前时间常数（可学习，通过 sigmoid 严格约束在 (0, 1)） ---
        self.raw_tau_lead_l = nn.Parameter(torch.full((self.n_l,), -0.6))  # ~0.35 初始超前动量
        self.raw_tau_lead_h = nn.Parameter(torch.full((self.n_h,), -1.0))  # ~0.27 初始超前动量

        # --- 读出层（快环 + 慢环 + CTM 共发放同步 + RWTA 反跳，全部严格 Dale） ---
        self.raw_w_out_l = nn.Parameter(torch.cat([torch.randn(n_e_l) * 0.25 - 1.2, torch.randn(n_i_l) * 0.25 - 0.4]))
        self.raw_w_out_h = nn.Parameter(torch.cat([torch.randn(n_e_h) * 0.25 - 1.6, torch.randn(n_i_h) * 0.25 - 0.8]))
        self.raw_w_sync_e = nn.Parameter(torch.randn(self.n_sync_e) * 0.25 - 1.6)
        self.raw_w_sync_i = nn.Parameter(torch.randn(self.n_sync_i) * 0.25 - 0.8)
        self.raw_w_out_reb = nn.Parameter(torch.randn(n_i_l) * 0.25 - 1.8)  # >= 0 post-inhibitory rebound readout
        self.raw_gain = nn.Parameter(torch.tensor(1.0))

        # 生物时间常数（连续无时钟）
        alpha_l = torch.cat([torch.full((n_e_l,), 0.50), torch.full((n_i_l,), 0.85)])
        alpha_h = torch.cat([torch.full((n_e_h,), 0.08), torch.full((n_i_h,), 0.18)])
        self.register_buffer("alpha_l", alpha_l)
        self.register_buffer("alpha_h", alpha_h)

        sign_l = torch.cat([torch.ones(n_e_l), -torch.ones(n_i_l)])
        sign_h = torch.cat([torch.ones(n_e_h), -torch.ones(n_i_h)])
        self.register_buffer("sign_l", sign_l)
        self.register_buffer("sign_h", sign_h)

    def dale_weights(self) -> Dict[str, torch.Tensor]:
        inv_l = 1.0 / (self.n_l ** 0.5)
        inv_h = 1.0 / (self.n_h ** 0.5)
        inv_i = 1.0 / (self.n_i_l ** 0.5)
        return {
            "w_in_l": F.softplus(self.raw_w_in_l),
            "w_rec_l": F.softplus(self.raw_w_rec_l) * self.sign_l.unsqueeze(1) * inv_l,
            "w_act_l": F.softplus(self.raw_w_act_l) * self.sign_l.unsqueeze(1) * inv_l,
            "w_glob_l": F.softplus(self.raw_w_glob_l) * self.sign_l.unsqueeze(1) * inv_l,
            "w_h2l": F.softplus(self.raw_w_h2l) * self.sign_h.unsqueeze(1) * inv_h,
            "w_reb_l": F.softplus(self.raw_w_reb_l) * inv_i,  # >= 0 rebound depolarization
            "w_in_h": F.softplus(self.raw_w_in_h),
            "w_l2h": F.softplus(self.raw_w_l2h) * self.sign_l.unsqueeze(1) * inv_l,
            "w_rec_h": F.softplus(self.raw_w_rec_h) * self.sign_h.unsqueeze(1) * inv_h,
            "w_act_h": F.softplus(self.raw_w_act_h) * self.sign_h.unsqueeze(1) * inv_h,
            "w_glob_h": F.softplus(self.raw_w_glob_h) * self.sign_h.unsqueeze(1) * inv_h,
            "w_out_l": F.softplus(self.raw_w_out_l) * self.sign_l,
            "w_out_h": F.softplus(self.raw_w_out_h) * self.sign_h,
            "w_sync_e": F.softplus(self.raw_w_sync_e),
            "w_sync_i": -F.softplus(self.raw_w_sync_i),
            "w_out_reb": F.softplus(self.raw_w_out_reb) * inv_i,
            "tau_lead_l": torch.sigmoid(self.raw_tau_lead_l),
            "tau_lead_h": torch.sigmoid(self.raw_tau_lead_h),
        }

    def count_dale_violations(self) -> int:
        w = self.dale_weights()
        v = 0
        v += int((w["w_in_l"] < 0).sum().item()) + int((w["w_in_h"] < 0).sum().item())
        v += int((w["w_reb_l"] < 0).sum().item()) + int((w["w_out_reb"] < 0).sum().item())
        for k in ("w_rec_l", "w_act_l", "w_glob_l", "w_l2h"):
            v += int((w[k][: self.n_e_l] < 0).sum().item()) + int((w[k][self.n_e_l :] > 0).sum().item())
        for k in ("w_h2l", "w_rec_h", "w_act_h", "w_glob_h"):
            v += int((w[k][: self.n_e_h] < 0).sum().item()) + int((w[k][self.n_e_h :] > 0).sum().item())
        v += int((w["w_out_l"][: self.n_e_l] < 0).sum().item()) + int((w["w_out_l"][self.n_e_l :] > 0).sum().item())
        v += int((w["w_out_h"][: self.n_e_h] < 0).sum().item()) + int((w["w_out_h"][self.n_e_h :] > 0).sum().item())
        v += int((w["w_sync_e"] < 0).sum().item()) + int((w["w_sync_i"] > 0).sum().item())
        return v

    def step(
        self,
        x: torch.Tensor,            # [B, A, 7] >= 0
        h_l: torch.Tensor,          # [B, A, 64] >= 0
        h_h: torch.Tensor,          # [B, A, 32] >= 0
        h_l_prev: torch.Tensor,     # [B, A, 64] >= 0
        h_h_prev: torch.Tensor,     # [B, A, 32] >= 0
        sync_e: torch.Tensor,       # [B, A, 24] >= 0
        sync_i: torch.Tensor,       # [B, A, 8] >= 0
        u_reb: torch.Tensor,        # [B, A, 16] >= 0 (RWTA post-inhibitory rebound trace)
        propagate_fn=None,          # callable(h) -> active-conflict neighbor average [B, A, H] >= 0
        ablate_active_graph: bool = False,
        ablate_plsb_rwta: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.dale_weights()
        use_graph = (propagate_fn is not None) and (not ablate_active_graph)
        use_plsb_rwta = not ablate_plsb_rwta

        in_l = torch.matmul(x, w["w_in_l"]) + self.bias_l
        in_h = torch.matmul(x, w["w_in_h"]) + self.bias_h

        for tick_i in range(self.k_ticks):
            if self.k_ticks > 2 and tick_i == self.k_ticks - 2:
                h_l = h_l.detach()
                h_h = h_h.detach()
                h_l_prev = h_l_prev.detach()
                h_h_prev = h_h_prev.detach()
                sync_e = sync_e.detach()
                sync_i = sync_i.detach()
                u_reb = u_reb.detach()

            # PLSB 一阶相位超前动量（严格非负以守恒 Dale 极性）
            if use_plsb_rwta:
                h_l_eff = torch.clamp(h_l + w["tau_lead_l"] * (h_l - h_l_prev), 0.0, 1.5)
                h_h_eff = torch.clamp(h_h + w["tau_lead_h"] * (h_h - h_h_prev), 0.0, 1.5)
            else:
                h_l_eff = h_l
                h_h_eff = h_h

            h_l_mean = h_l_eff.mean(dim=1, keepdim=True)
            cur_l = (
                in_l
                + torch.matmul(h_l_eff, w["w_rec_l"])
                + torch.matmul(h_l_mean, w["w_glob_l"])
                + torch.matmul(h_h_eff, w["w_h2l"])
            )
            if use_graph:
                h_l_act = propagate_fn(h_l_eff)
                cur_l = cur_l + torch.matmul(h_l_act, w["w_act_l"])
            if use_plsb_rwta:
                # 抑制撤退时产生反跳去极化：relu(u_reb - h_I) >= 0
                rebound_drive = F.relu(u_reb - h_l[..., self.n_e_l :])
                cur_l = cur_l + torch.matmul(rebound_drive, w["w_reb_l"])

            r_l = F.relu(cur_l)
            r_l_sat = r_l / (1.0 + r_l)
            h_l_new = (1.0 - self.alpha_l) * h_l + self.alpha_l * r_l_sat

            h_h_mean = h_h_eff.mean(dim=1, keepdim=True)
            cur_h = (
                in_h
                + torch.matmul(h_l_eff, w["w_l2h"])
                + torch.matmul(h_h_eff, w["w_rec_h"])
                + torch.matmul(h_h_mean, w["w_glob_h"])
            )
            if use_graph:
                h_h_act = propagate_fn(h_h_eff)
                cur_h = cur_h + torch.matmul(h_h_act, w["w_act_h"])
            r_h = F.relu(cur_h)
            r_h_sat = r_h / (1.0 + r_h)
            h_h_new = (1.0 - self.alpha_h) * h_h + self.alpha_h * r_h_sat

            h_l_prev = h_l
            h_h_prev = h_h
            h_l = h_l_new
            h_h = h_h_new

            # CTM 共发放同步迹 + RWTA 抑制迹连续更新
            e_a = h_l[..., : self.n_sync_e]
            e_b = h_l[..., self.n_sync_e : self.n_e_l]
            i_a = h_l[..., self.n_e_l : self.n_e_l + self.n_sync_i]
            i_b = h_l[..., self.n_e_l + self.n_sync_i : self.n_l]
            sync_e = 0.70 * sync_e + 0.30 * (e_a * e_b)
            sync_i = 0.70 * sync_i + 0.30 * (i_a * i_b)
            u_reb = 0.85 * u_reb + 0.15 * h_l[..., self.n_e_l :]

        raw_logit = (
            torch.matmul(h_l, w["w_out_l"])
            + torch.matmul(h_h, w["w_out_h"])
            + torch.matmul(sync_e, w["w_sync_e"])
            + torch.matmul(sync_i, w["w_sync_i"])
        )
        if use_plsb_rwta:
            raw_logit = raw_logit + torch.matmul(F.relu(u_reb - h_l[..., self.n_e_l :]), w["w_out_reb"])

        gain = F.softplus(self.raw_gain) + 0.5
        logits = torch.clamp(gain * raw_logit, -15.0, 15.0)
        return logits, h_l, h_h, h_l_prev, h_h_prev, sync_e, sync_i, u_reb


def make_clause_active_propagator(
    vars_idx: torch.Tensor,   # [B, M, 3]
    unsat_mask: torch.Tensor, # [B, M] bool
    make_cnt: torch.Tensor,   # [B, N] float
):
    """活跃报错子句邻域传播器：在 no_grad 下构造行归一化活跃邻接矩阵，k_ticks 内用纯 GEMM bmm 加速反传。"""
    with torch.no_grad():
        B, M, _ = vars_idx.shape
        N = make_cnt.shape[1]
        device = vars_idx.device
        adj = torch.zeros((B, N, N), dtype=torch.float32, device=device)
        b_idx = torch.arange(B, device=device).view(B, 1).expand(B, M)
        um = unsat_mask.to(torch.float32)
        for a, b in ((0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)):
            adj.index_put_((b_idx, vars_idx[:, :, a], vars_idx[:, :, b]), um, accumulate=True)
        eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
        adj = adj.masked_fill(eye, 0.0)
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        adj_norm = adj / deg

    def _prop(h: torch.Tensor) -> torch.Tensor:
        return torch.bmm(adj_norm, h)

    return _prop


def make_edge_active_propagator(
    edge_u: torch.Tensor,     # [B, E]
    edge_v: torch.Tensor,     # [B, E]
    conf_mask: torch.Tensor,  # [B, E] bool (cu == cv)
    cur_conf: torch.Tensor,   # [B, N] float
    n_nodes: int,
    k_colors: int,
):
    """活跃同色冲突边邻域传播器：构造行归一化活跃冲突邻接矩阵，k_ticks 内用纯 GEMM bmm 极速传播。"""
    with torch.no_grad():
        B, E = edge_u.shape
        device = edge_u.device
        adj = torch.zeros((B, n_nodes, n_nodes), dtype=torch.float32, device=device)
        b_idx = torch.arange(B, device=device).view(B, 1).expand(B, E)
        cm = conf_mask.to(torch.float32)
        adj.index_put_((b_idx, edge_u, edge_v), cm, accumulate=True)
        adj.index_put_((b_idx, edge_v, edge_u), cm, accumulate=True)
        denom = cur_conf.clamp(min=1.0).unsqueeze(-1)
        adj_norm = adj / denom

    def _prop(h: torch.Tensor) -> torch.Tensor:
        B, A, H = h.shape
        h_n = h.view(B, n_nodes, k_colors * H)
        return torch.bmm(adj_norm, h_n).view(B, A, H)

    return _prop


def rollout_sat_v13b(
    brain: ActiveCorticalDaleBrain96,
    vars_idx: torch.Tensor,
    signs: torch.Tensor,
    max_steps: int,
    seed: int = 0,
    ablate_active_graph: bool = False,
    ablate_plsb_rwta: bool = False,
    record_logprobs: bool = False,
) -> Dict[str, Any]:
    B, M, _ = vars_idx.shape
    N = int(vars_idx.max().item()) + 1
    device = vars_idx.device

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    assign = torch.rand((B, N), generator=gen, device=device) < 0.5
    h_l = torch.zeros((B, N, brain.n_l), device=device)
    h_h = torch.zeros((B, N, brain.n_h), device=device)
    h_l_prev = torch.zeros_like(h_l)
    h_h_prev = torch.zeros_like(h_h)
    sync_e = torch.zeros((B, N, brain.n_sync_e), device=device)
    sync_i = torch.zeros((B, N, brain.n_sync_i), device=device)
    u_reb = torch.zeros((B, N, brain.n_i_l), device=device)
    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)

    n_unsat, make_cnt, break_cnt, clause_sat = verifier_step_features(assign, vars_idx, signs)
    best_unsat = n_unsat.clone()
    solved = (n_unsat == 0)

    step_logps, step_ents, step_rews, step_actives = [], [], [], []
    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break
        if record_logprobs and (t % 12 == 1):
            h_l, h_h = h_l.detach(), h_h.detach()
            h_l_prev, h_h_prev = h_l_prev.detach(), h_h_prev.detach()
            sync_e, sync_i, u_reb = sync_e.detach(), sync_i.detach(), u_reb.detach()

        f_in_err = (make_cnt > 0).to(torch.float32)
        f_make = torch.clamp(make_cnt / 4.0, 0.0, 2.5)
        f_break = torch.clamp(break_cnt / 4.0, 0.0, 2.5)
        f_net_pos = torch.clamp((make_cnt - break_cnt) / 4.0, 0.0, 2.5)
        f_rec = torch.clamp(recency, 0.0, 2.0)
        f_glob = (n_unsat.to(torch.float32) / float(M)).unsqueeze(1).expand(B, N)
        f_stag = stagnation.unsqueeze(1).expand(B, N)
        x = torch.stack([f_in_err, f_make, f_break, f_net_pos, f_rec, f_glob, f_stag], dim=-1)

        lit_vals = torch.gather(assign.unsqueeze(1).expand(B, M, N), dim=2, index=vars_idx)
        unsat_mask = (lit_vals == signs).sum(dim=-1) == 0
        prop_fn = make_clause_active_propagator(vars_idx, unsat_mask, make_cnt)
        logits, h_l_n, h_h_n, h_lp_n, h_hp_n, se_n, si_n, ur_n = brain.step(
            x, h_l, h_h, h_l_prev, h_h_prev, sync_e, sync_i, u_reb,
            propagate_fn=prop_fn,
            ablate_active_graph=ablate_active_graph,
            ablate_plsb_rwta=ablate_plsb_rwta,
        )

        in_err = make_cnt > 0
        has_err = in_err.any(dim=-1, keepdim=True)
        eff_logits = torch.where(in_err | (~has_err), logits, torch.full_like(logits, -1e9))
        probs = F.softmax(eff_logits, dim=-1)
        action = torch.multinomial(probs, num_samples=1).squeeze(-1)

        prev_unsat = n_unsat
        flip_mask = F.one_hot(action, num_classes=N).bool() & active.unsqueeze(1)
        assign = assign ^ flip_mask
        m3 = active.unsqueeze(-1).unsqueeze(-1)
        h_l = torch.where(m3, h_l_n, h_l)
        h_h = torch.where(m3, h_h_n, h_h)
        h_l_prev = torch.where(m3, h_lp_n, h_l_prev)
        h_h_prev = torch.where(m3, h_hp_n, h_h_prev)
        sync_e = torch.where(m3, se_n, sync_e)
        sync_i = torch.where(m3, si_n, sync_i)
        u_reb = torch.where(m3, ur_n, u_reb)
        recency = 0.82 * recency + flip_mask.to(torch.float32)

        n_unsat, make_cnt, break_cnt, clause_sat = verifier_step_features(assign, vars_idx, signs)
        improved = n_unsat < best_unsat
        best_unsat = torch.minimum(best_unsat, n_unsat)
        stagnation = torch.where(improved, 0.35 * stagnation, torch.clamp(0.92 * stagnation + 0.12, 0.0, 2.0))

        newly_solved = active & (n_unsat == 0)
        solved = solved | newly_solved
        act_f = active.to(torch.float32)
        if record_logprobs:
            logp = F.log_softmax(eff_logits, dim=-1)
            act_lp = logp.gather(1, action.unsqueeze(1)).squeeze(1)
            ent = -(probs * torch.where(probs > 1e-12, logp, torch.zeros_like(logp))).sum(dim=-1)
            r_t = (0.15 * (prev_unsat - n_unsat).to(torch.float32) + 3.0 * newly_solved.to(torch.float32) - 0.01) * act_f
            step_logps.append(act_lp)
            step_ents.append(ent)
            step_rews.append(r_t)
            step_actives.append(act_f)

    return {
        "solved": solved,
        "best_unsat": best_unsat,
        "step_logps": step_logps,
        "step_ents": step_ents,
        "step_rews": step_rews,
        "step_actives": step_actives,
    }


@torch.no_grad()
def rollout_kcolor_v13b(
    brain: ActiveCorticalDaleBrain96,
    edge_u: torch.Tensor,
    edge_v: torch.Tensor,
    n_nodes: int,
    k_colors: int,
    max_steps: int,
    seed: int = 0,
    ablate_active_graph: bool = False,
    ablate_plsb_rwta: bool = False,
) -> Dict[str, Any]:
    B, E = edge_u.shape
    N, K = n_nodes, k_colors
    A = N * K
    device = edge_u.device

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    colors = torch.randint(0, K, (B, N), generator=gen, device=device)

    h_l = torch.zeros((B, A, brain.n_l), device=device)
    h_h = torch.zeros((B, A, brain.n_h), device=device)
    h_l_prev = torch.zeros_like(h_l)
    h_h_prev = torch.zeros_like(h_h)
    sync_e = torch.zeros((B, A, brain.n_sync_e), device=device)
    sync_i = torch.zeros((B, A, brain.n_sync_i), device=device)
    u_reb = torch.zeros((B, A, brain.n_i_l), device=device)
    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)

    n_conf, cur_conf, nbr_cnt = graph_kcolor_verifier(colors, edge_u, edge_v, K)
    best_conf = n_conf.clone()
    solved = (n_conf == 0)
    c_grid = torch.arange(K, device=device).view(1, 1, K)
    batch_idx = torch.arange(B, device=device)

    for _ in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        cu = torch.gather(colors, 1, edge_u)
        cv = torch.gather(colors, 1, edge_v)
        conf_mask = (cu == cv)

        is_diff_color = c_grid != colors.unsqueeze(-1)
        in_conf_node = (cur_conf > 0).unsqueeze(-1)
        valid_act = (in_conf_node & is_diff_color).reshape(B, A)

        make_k = cur_conf.unsqueeze(-1).expand(B, N, K)
        break_k = nbr_cnt

        f0 = valid_act.to(torch.float32)
        f1 = torch.clamp(make_k.reshape(B, A) / 4.0, 0.0, 2.5)
        f2 = torch.clamp(break_k.reshape(B, A) / 4.0, 0.0, 2.5)
        f3 = torch.clamp((make_k - break_k).reshape(B, A) / 4.0, 0.0, 2.5)
        f4 = torch.clamp(recency.unsqueeze(-1).expand(B, N, K).reshape(B, A), 0.0, 2.0)
        f5 = (n_conf.to(torch.float32) / float(max(1, E))).unsqueeze(1).expand(B, A)
        f6 = stagnation.unsqueeze(1).expand(B, A)
        x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)

        prop_fn = make_edge_active_propagator(edge_u, edge_v, conf_mask, cur_conf, N, K)
        logits, h_l_n, h_h_n, h_lp_n, h_hp_n, se_n, si_n, ur_n = brain.step(
            x, h_l, h_h, h_l_prev, h_h_prev, sync_e, sync_i, u_reb,
            propagate_fn=prop_fn,
            ablate_active_graph=ablate_active_graph,
            ablate_plsb_rwta=ablate_plsb_rwta,
        )

        has_valid = valid_act.any(dim=-1, keepdim=True)
        eff_logits = torch.where(valid_act | (~has_valid), logits, torch.full_like(logits, -1e9))
        probs = F.softmax(eff_logits, dim=-1)
        action = torch.multinomial(probs, num_samples=1).squeeze(-1)

        node_act = action // K
        col_act = action % K
        new_colors = colors.clone()
        new_colors[batch_idx[active], node_act[active]] = col_act[active]
        colors = new_colors

        recency = recency * 0.85
        recency[batch_idx[active], node_act[active]] = 1.0

        n_conf, cur_conf, nbr_cnt = graph_kcolor_verifier(colors, edge_u, edge_v, K)
        improved = active & (n_conf < best_conf)
        best_conf = torch.minimum(best_conf, n_conf)
        stagnation = torch.where(
            active,
            torch.where(improved, torch.zeros_like(stagnation), torch.clamp(stagnation + 0.05, 0.0, 2.0)),
            stagnation,
        )

        m3 = active.view(B, 1, 1)
        h_l = torch.where(m3, h_l_n, h_l)
        h_h = torch.where(m3, h_h_n, h_h)
        h_l_prev = torch.where(m3, h_lp_n, h_l_prev)
        h_h_prev = torch.where(m3, h_hp_n, h_h_prev)
        sync_e = torch.where(m3, se_n, sync_e)
        sync_i = torch.where(m3, si_n, sync_i)
        u_reb = torch.where(m3, ur_n, u_reb)
        solved = solved | (active & (n_conf == 0))

    return {
        "solve_rate": round(float(solved.float().mean().item()), 4),
        "any_solved": bool(solved.any().item()),
        "min_conflicts": int(best_conf.min().item()),
        "mean_best_conflicts": round(float(best_conf.float().mean().item()), 3),
    }


@torch.no_grad()
def rollout_3xorsat_v13b(
    brain: ActiveCorticalDaleBrain96,
    vars_idx: torch.Tensor,
    rhs: torch.Tensor,
    max_steps: int,
    seed: int = 0,
    ablate_active_graph: bool = False,
    ablate_plsb_rwta: bool = False,
) -> Dict[str, Any]:
    B, M, _ = vars_idx.shape
    N = int(vars_idx.max().item()) + 1
    device = vars_idx.device

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    assign = torch.rand((B, N), generator=gen, device=device) < 0.5

    h_l = torch.zeros((B, N, brain.n_l), device=device)
    h_h = torch.zeros((B, N, brain.n_h), device=device)
    h_l_prev = torch.zeros_like(h_l)
    h_h_prev = torch.zeros_like(h_h)
    sync_e = torch.zeros((B, N, brain.n_sync_e), device=device)
    sync_i = torch.zeros((B, N, brain.n_sync_i), device=device)
    u_reb = torch.zeros((B, N, brain.n_i_l), device=device)
    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)

    n_unsat, make_cnt, break_cnt = xorsat_verifier_features(assign, vars_idx, rhs)
    best_unsat = n_unsat.clone()
    solved = (n_unsat == 0)

    for _ in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        v0 = torch.gather(assign, 1, vars_idx[:, :, 0])
        v1 = torch.gather(assign, 1, vars_idx[:, :, 1])
        v2 = torch.gather(assign, 1, vars_idx[:, :, 2])
        unsat_mask = (v0 ^ v1 ^ v2) != rhs

        in_err = make_cnt > 0
        has_err = in_err.any(dim=-1, keepdim=True)
        valid = in_err | (~has_err)

        f_in_err = in_err.to(torch.float32)
        f_make = torch.clamp(make_cnt / 4.0, 0.0, 2.5)
        f_break = torch.clamp(break_cnt / 4.0, 0.0, 2.5)
        f_net_pos = torch.clamp((make_cnt - break_cnt) / 4.0, 0.0, 2.5)
        f_rec = torch.clamp(recency, 0.0, 2.0)
        f_glob = (n_unsat.to(torch.float32) / float(M)).unsqueeze(1).expand(B, N)
        f_stag = stagnation.unsqueeze(1).expand(B, N)
        x = torch.stack([f_in_err, f_make, f_break, f_net_pos, f_rec, f_glob, f_stag], dim=-1)

        prop_fn = make_clause_active_propagator(vars_idx, unsat_mask, make_cnt)
        logits, h_l_n, h_h_n, h_lp_n, h_hp_n, se_n, si_n, ur_n = brain.step(
            x, h_l, h_h, h_l_prev, h_h_prev, sync_e, sync_i, u_reb,
            propagate_fn=prop_fn,
            ablate_active_graph=ablate_active_graph,
            ablate_plsb_rwta=ablate_plsb_rwta,
        )

        eff_logits = torch.where(valid, logits, torch.full_like(logits, -1e9))
        probs = F.softmax(eff_logits, dim=-1)
        action = torch.multinomial(probs, num_samples=1).squeeze(-1)

        flip_mask = F.one_hot(action, num_classes=N).bool() & active.unsqueeze(1)
        assign = assign ^ flip_mask
        m3 = active.unsqueeze(-1).unsqueeze(-1)
        h_l = torch.where(m3, h_l_n, h_l)
        h_h = torch.where(m3, h_h_n, h_h)
        h_l_prev = torch.where(m3, h_lp_n, h_l_prev)
        h_h_prev = torch.where(m3, h_hp_n, h_h_prev)
        sync_e = torch.where(m3, se_n, sync_e)
        sync_i = torch.where(m3, si_n, sync_i)
        u_reb = torch.where(m3, ur_n, u_reb)
        recency = 0.82 * recency + flip_mask.to(torch.float32)

        n_unsat, make_cnt, break_cnt = xorsat_verifier_features(assign, vars_idx, rhs)
        improved = n_unsat < best_unsat
        best_unsat = torch.minimum(best_unsat, n_unsat)
        stagnation = torch.where(improved, 0.35 * stagnation, torch.clamp(0.92 * stagnation + 0.12, 0.0, 2.0))
        solved = solved | (active & (n_unsat == 0))

    return {
        "solve_rate": round(float(solved.float().mean().item()), 4),
        "mean_best_unsat": round(float(best_unsat.float().mean().item()), 3),
    }


def train_v13b_grpo(
    device: torch.device,
    n_iters: int = 180,
    n_formulas: int = 64,
    group_size: int = 8,
    n_vars: int = 20,
    n_clauses: int = 85,
    max_steps: int = 120,
    lr: float = 0.012,
) -> Tuple[ActiveCorticalDaleBrain96, Dict[str, Any]]:
    torch.manual_seed(42)
    brain = ActiveCorticalDaleBrain96().to(device)
    assert brain.count_dale_violations() == 0
    opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.08)

    val_v, val_s = generate_hard_planted_3sat(128, n_vars, n_clauses, device, seed=80000)
    best_val_sr = -1.0
    best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}

    t0 = time.time()
    history = []
    gamma = 0.92

    for it in range(1, n_iters + 1):
        v_idx, sgn = generate_hard_planted_3sat(n_formulas, n_vars, n_clauses, device, seed=10000 + it)
        v_rep = v_idx.repeat_interleave(group_size, dim=0)
        s_rep = sgn.repeat_interleave(group_size, dim=0)

        out = rollout_sat_v13b(brain, v_rep, s_rep, max_steps=max_steps, seed=20000 + it * 17, record_logprobs=True)
        T_run = len(out["step_rews"])
        rews = torch.stack(out["step_rews"], dim=0)
        lps = torch.stack(out["step_logps"], dim=0)
        ents = torch.stack(out["step_ents"], dim=0)
        acts = torch.stack(out["step_actives"], dim=0)

        returns = torch.zeros_like(rews)
        g_acc = torch.zeros((n_formulas * group_size,), device=device)
        for t in range(T_run - 1, -1, -1):
            g_acc = rews[t] + gamma * g_acc
            returns[t] = g_acc

        r_grp = returns.view(T_run, n_formulas, group_size)
        adv = (r_grp - r_grp.mean(dim=2, keepdim=True)) / (r_grp.std(dim=2, keepdim=True) + 1e-4)
        adv_flat = adv.reshape(T_run, -1).detach()

        denom = acts.sum().clamp(min=1.0)
        pg_loss = -(adv_flat * lps * acts).sum() / denom
        ent_bonus = (ents * acts).sum() / denom
        loss = pg_loss - 0.015 * ent_bonus

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
        opt.step()
        sched.step()

        if it % 15 == 0 or it == n_iters:
            with torch.no_grad():
                v_out = rollout_sat_v13b(brain, val_v, val_s, max_steps=max_steps, seed=90000 + it)
                val_sr = float(v_out["solved"].float().mean().item())
            if val_sr >= best_val_sr:
                best_val_sr = val_sr
                best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}
            elapsed = time.time() - t0
            history.append({"iter": it, "val_sr": round(val_sr, 4), "best_val_sr": round(best_val_sr, 4), "elapsed_s": round(elapsed, 1)})
            print(f"[v1.3b Train] iter={it:3d}/{n_iters} val_sr={val_sr:.4f} best={best_val_sr:.4f} t={elapsed:.1f}s", flush=True)

    brain.load_state_dict(best_state)
    assert brain.count_dale_violations() == 0
    return brain, {"best_val_sr": round(best_val_sr, 4), "train_time_s": round(time.time() - t0, 2), "history": history}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== evo-mind v1.3b Active-Conflict-Gated 96-Neuron Cortical Sheet + PLSB + RWTA on {device} ===", flush=True)

    assert dimacs_mutation_audit(device), "DIMACS audit failed!"
    assert xorsat_mutation_audit(device), "3-XORSAT audit failed!"
    print("[Audit] DIMACS & 3-XORSAT Mutation-Injection Anti-Cheat PASSED.", flush=True)

    os.makedirs("results", exist_ok=True)
    w_path = "results/v13b_active_cortical_96_weights.pt"
    if "--eval-only" in sys.argv and os.path.exists(w_path):
        brain_v13b = ActiveCorticalDaleBrain96().to(device)
        brain_v13b.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
        train_info = {"loaded_checkpoint": w_path}
    else:
        brain_v13b, train_info = train_v13b_grpo(device, n_iters=180)
        torch.save(brain_v13b.state_dict(), w_path)

    w_bytes = os.path.getsize(w_path)
    assert brain_v13b.count_dale_violations() == 0
    print(f"[Ready] {w_path} ({w_bytes} bytes, dale_violations=0)", flush=True)

    # Load frozen 48-neuron baselines (v1.3a & v0.9)
    brain_v13a = GraphCoupledDaleHRMCTMSATBrain().to(device)
    brain_v13a.load_state_dict(torch.load("results/v13a_graph_coupled_48_weights.pt", map_location=device, weights_only=True))
    brain_v09 = DaleHRMCTMSATBrain().to(device)
    brain_v09.load_state_dict(torch.load("results/v09_universal_weights.pt", map_location=device, weights_only=True))

    results: Dict[str, Any] = {
        "version": "evo-mind v1.3b (96-neuron Active-Conflict-Gated + PLSB + RWTA)",
        "device": str(device),
        "weights_bytes": w_bytes,
        "dale_violations": brain_v13b.count_dale_violations(),
        "mutation_audit_passed": True,
        "train_info": train_info,
        "satlib": {},
        "dimacs": {},
        "xorsat": {},
    }

    # 1. Official UBC SATLIB
    print("\n--- Benchmark 1: Official UBC SATLIB (Zero-Shot) ---", flush=True)
    with torch.no_grad():
        for name, folder, count, max_s in (
            ("uf50-218", "data/satlib/uf50-218", 200, 400),
            ("uf100-430", "data/satlib/uf100-430", 100, 800),
        ):
            v_idx, sgn, _, _ = load_satlib_dimacs(folder, count, device)
            r_full = rollout_sat_v13b(brain_v13b, v_idx, sgn, max_steps=max_s, seed=777)
            r_no_g = rollout_sat_v13b(brain_v13b, v_idx, sgn, max_steps=max_s, seed=777, ablate_active_graph=True)
            r_no_p = rollout_sat_v13b(brain_v13b, v_idx, sgn, max_steps=max_s, seed=777, ablate_plsb_rwta=True)
            r_13a = rollout_sat_graph(brain_v13a, v_idx, sgn, max_steps=max_s, seed=777)
            r_09 = rollout_v06(brain_v09, v_idx, sgn, max_steps=max_s, seed=777)
            entry = {
                "v13b_ActiveCortical_96": round(float(r_full["solved"].float().mean().item()), 4),
                "v13b_Abl_NoActiveGraph": round(float(r_no_g["solved"].float().mean().item()), 4),
                "v13b_Abl_NoPLSB_RWTA": round(float(r_no_p["solved"].float().mean().item()), 4),
                "v13a_StaticGraph_48": round(float(r_13a["solved"].float().mean().item()), 4),
                "v09_Universal_48": round(float(r_09["solved"].float().mean().item()), 4),
            }
            results["satlib"][name] = entry
            print(f"[SATLIB {name}] {entry}", flush=True)

    # 2. Official DIMACS COLOR02 Hard Subset (9 real graphs, B=32, zero-shot)
    print("\n--- Benchmark 2: Official DIMACS COLOR02 Hard Subset (Zero-Shot, B=32) ---", flush=True)
    hard_dimacs = [
        ("myciel5.col", 6, 500),
        ("queen5_5.col", 5, 500),
        ("queen6_6.col", 7, 600),
        ("queen7_7.col", 7, 800),
        ("queen8_8.col", 9, 1000),
        ("games120.col", 9, 600),
        ("miles250.col", 8, 600),
        ("le450_5a.col", 5, 1000),
        ("le450_5b.col", 5, 1000),
    ]
    B_col = 32
    for fname, chi, max_s in hard_dimacs:
        fpath = os.path.join("data/dimacs_color", fname)
        n_nodes, edges = load_dimacs_col(fpath)
        eu = torch.tensor([e[0] for e in edges], dtype=torch.long, device=device).unsqueeze(0).expand(B_col, -1)
        ev = torch.tensor([e[1] for e in edges], dtype=torch.long, device=device).unsqueeze(0).expand(B_col, -1)

        r_full = rollout_kcolor_v13b(brain_v13b, eu, ev, n_nodes, chi, max_s, seed=123)
        r_no_g = rollout_kcolor_v13b(brain_v13b, eu, ev, n_nodes, chi, max_s, seed=123, ablate_active_graph=True)
        r_13a = rollout_kcolor_graph(brain_v13a, eu, ev, n_nodes, chi, max_s, seed=123)
        r_09 = rollout_kcolor_graph(brain_v09, eu, ev, n_nodes, chi, max_s, seed=123)
        results["dimacs"][fname] = {
            "chi": chi,
            "v13b_ActiveCortical_96": r_full,
            "v13b_Abl_NoActiveGraph": r_no_g,
            "v13a_StaticGraph_48": r_13a,
            "v09_Universal_48": r_09,
        }
        print(
            f"[DIMACS {fname:12s} χ={chi}] v13b={r_full['solve_rate']:.2f}(minE={r_full['min_conflicts']:2d}) | "
            f"noAG={r_no_g['solve_rate']:.2f}(minE={r_no_g['min_conflicts']:2d}) | "
            f"v13a={r_13a['solve_rate']:.2f}(minE={r_13a['min_conflicts']:2d}) | "
            f"v09={r_09['solve_rate']:.2f}(minE={r_09['min_conflicts']:2d})",
            flush=True,
        )

    # 3. Red-Team 3-XORSAT Parity Trap
    print("\n--- Benchmark 3: Red-Team 3-XORSAT Parity Trap (Zero-Shot, B=64) ---", flush=True)
    for n_v, n_c in ((20, 20), (30, 30)):
        xv, xrhs, _ = generate_planted_3xorsat(64, n_v, n_c, device, seed=5000 + n_v)
        r_full = rollout_3xorsat_v13b(brain_v13b, xv, xrhs, 400, seed=321)
        r_no_g = rollout_3xorsat_v13b(brain_v13b, xv, xrhs, 400, seed=321, ablate_active_graph=True)
        r_no_p = rollout_3xorsat_v13b(brain_v13b, xv, xrhs, 400, seed=321, ablate_plsb_rwta=True)
        r_13a = rollout_3xorsat(brain_v13a, xv, xrhs, 400, mode="brain", seed=321)
        key = f"3xorsat_N{n_v}_M{n_c}"
        results["xorsat"][key] = {
            "v13b_ActiveCortical_96": r_full,
            "v13b_Abl_NoActiveGraph": r_no_g,
            "v13b_Abl_NoPLSB_RWTA": r_no_p,
            "v13a_StaticGraph_48": r_13a,
        }
        print(f"[{key}] v13b={r_full} | noAG={r_no_g} | noPR={r_no_p} | v13a={r_13a}", flush=True)

    out_path = "results/v13b_active_cortical_96.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved full report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
